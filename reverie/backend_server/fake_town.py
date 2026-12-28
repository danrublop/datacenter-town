"""The real run loop on the Stony Brook town with every model faked, in a temporary folder. For tests."""
import contextlib
import copy
import io
import json
import os
import re
import shutil
import tempfile
import zlib
from types import SimpleNamespace as NS

import dashboard_bridge
import reverie
import run_settings
from llm import client, usage
from persona.prompt_template import gpt_structure

BASE = "base_stony_brook_n8"
STORAGE = os.path.join(run_settings.ROOT, "environment", "frontend_server", "storage")
TRACED = {"cognitive_trace_enabled": True, "cognitive_trace_capture_prompts": True}


def fits(schema):
  """A small answer that a JSON schema accepts."""
  if "enum" in schema:
    return schema["enum"][0]
  if "const" in schema:
    return schema["const"]
  kind = schema.get("type")
  if kind == "object":
    return {k: fits(v) for k, v in schema.get("properties", {}).items()}
  if kind == "array":
    return [fits(schema["items"]) for _ in range(schema.get("minItems", 0))]
  return {"boolean": False, "integer": 0, "number": 0.0}.get(kind, "I see.")


def clock(minutes):
  return f"{minutes // 60 % 24:02d}:{minutes % 60:02d}"


def routine_answer(prompt):
  """What a chat model writes to the prompts for schedules, places and events: whole, with headings, bold and dashes; None for any other prompt."""
  end = prompt.strip().rsplit("\n", 1)[-1]
  if end.endswith("wake up hour:"):
    return f"{end[:-1]} is **6:00 am**."
  hour = re.search(r"^(\[.* -- (\d+:\d+ \w+)\] Activity: \w+ is)$", end)
  if hour:
    return f"{hour[1]} **reading the {hour[2]} news, on schedule for the day**. It looks like a calm hour."
  span = re.search(r"when (\w+) is .* from (?:(\d+):(\d+)\w\w ~ .*)?\(total duration in minutes (\d+)\)", prompt)
  if span and end.endswith(" is"):
    total = int(span[4])
    if not span[2]:
      return f"1. **{span[1]} is reading a page.** (5 min, left: {total - 5})\n2. **{span[1]} is reading the rest.** ({total - 5} min, left: 0)"
    start = int(span[2]) * 60 + int(span[3])
    return f"**{span[1]}'s Subtasks**\n\n" + "\n".join(f"{k + 1}. **{clock(start + at)} - {clock(start + min(at + 15, total))}** – {span[1]} reads page {k + 1}." for k, at in enumerate(range(0, total, 15)))
  options = re.findall(r"(?:Area options: |pick one of )\{(.*?)\}", prompt)
  if options and end.endswith("{"):
    return f"They should go to the following area: **{options[-1].split(', ')[0]}**"
  subject = re.search(r"^Output: \((.*),$", end)
  if subject:
    return f"({subject[1]}, be used, )" if subject[1][0].islower() else f"({subject[1]}, read, the paper, slowly)"
  shift = re.search(r"originally planned schedule from (\d+:\d+) \w\w to (\d+:\d+)", prompt)
  if shift and end.endswith("~"):
    given = prompt.rsplit("The revised schedule:", 1)[1].strip().split("\n")[:-1]
    return "Here is the **revised schedule**:\n\n---\n\n" + "\n".join(f"**{line.replace(' ~ ', ' – ').replace(' -- ', '** – ', 1)}  " for line in [*given, f"{end[:-2]} ~ {shift[2]} -- reading on"])
  return None


def resident(prompt, format=None):
  """The simplest resident: talks to whoever it meets, says a line, leaves on the fourth, and else writes as a chat model does or gives the prompt's own example."""
  if format:
    return json.dumps(fits(format))
  routine = routine_answer(prompt)
  if routine:
    return routine
  met = re.search(r"(\w+ \w+) is right here with you now", prompt)
  if met:
    return f"talk {met[1]}"
  speaker = re.search(r'"Does (.+?) keep talking or leave\?"', prompt)
  if speaker:
    said = prompt.count("\nMe: ")
    return json.dumps({f"{speaker[1]}'s private thought": "I wonder.", speaker[1]: f"Line {said + 1}: the noise worries me, and I have thought about little else since the letter came.",
                       f"Does {speaker[1]} keep talking or leave?": "leave" if said else "keep talking"})
  _, shown, example = prompt.rpartition("Example output json:\n")
  return example if shown else "I see."


def embed(text):
  """Texts that share words come out alike."""
  vec = [0.1] * 256
  for word in re.findall(r"\w+", text.lower()):
    vec[zlib.crc32(word.encode()) % 256] += 1.0
  return vec


class Town:
  """answer(prompt, format) is the residents' model, judge(prompt, schema) the judge; both may raise."""

  def __init__(self, answer=None, judge=None, people=("Tom Whitaker", "Maya Okonkwo"), at="February 13, 2023, 09:00:00", sec_per_step=10):
    self.folder = tempfile.mkdtemp(prefix="fake_town_")
    self.storage = f"{self.folder}/storage"
    self.answer = answer or resident
    self.judge = judge or (lambda prompt, schema: fits(schema))
    self.prompts = []
    base = f"{self.storage}/base"
    shutil.copytree(f"{STORAGE}/{BASE}", base)
    with open(f"{base}/reverie/meta.json") as f:
      meta = json.load(f)
    meta.update(persona_names=list(people), curr_time=at, sec_per_step=sec_per_step)
    with open(f"{base}/reverie/meta.json", "w") as f:
      json.dump(meta, f)
    with open(f"{base}/environment/0.json") as f:
      places = json.load(f)
    for k, name in enumerate(people):
      places[name].update(x=places[people[0]]["x"] + k, y=places[people[0]]["y"])
    with open(f"{base}/environment/0.json", "w") as f:
      json.dump(places, f)

  def _chat(self, messages, model, temperature, max_tokens, stop, think, format=None):
    prompt = "\n".join(m["content"] for m in messages)
    self.prompts.append(prompt)
    return self.answer(prompt, format), (0, 0, 0)

  def _judge(self, prompt, schema, model):
    return self.judge(prompt, schema), model, (0, 0, 0)

  @contextlib.contextmanager
  def models(self):
    embeddings = NS(create=lambda input, **_: NS(data=[NS(embedding=embed(input[0]))], usage=NS(prompt_tokens=0)))
    fakes = [(client, "_ollama_chat", self._chat), (client, "_claude_json", self._judge), (client, "_openai_client", lambda **_: NS(embeddings=embeddings)),
             (gpt_structure, "temp_sleep", lambda *_: None), (usage, "USAGE_FILE", f"{self.folder}/usage.jsonl"),
             (reverie, "fs_storage", self.storage), (reverie, "fs_temp_storage", self.folder), (reverie, "time", NS(time=reverie.time.time, sleep=lambda _: None)),
             *((reverie, name, value) for name, value in TRACED.items()),
             *((dashboard_bridge, name, f"{self.folder}/{name}") for name in ("DASH_DIR", "CMD_FILE", "RESULT_FILE", "STATE_FILE", "SETTINGS_FILE"))]
    real, settings = [(module, name, getattr(module, name, None)) for module, name, _ in fakes], copy.deepcopy(run_settings.current)
    for module, name, fake in fakes:
      setattr(module, name, fake)
    try:
      with contextlib.redirect_stdout(io.StringIO()):
        yield self
    finally:
      for module, name, was in real:
        setattr(module, name, was)
      run_settings.use(settings)

  def start(self, origin="base", name="run"):
    return reverie.ReverieServer(origin, name, {}, None)

  def path(self, run, *parts):
    return os.path.join(self.storage, run, *parts)

  def rows(self, run, *parts):
    with open(self.path(run, *parts)) as f:
      return [json.loads(line) for line in f]
