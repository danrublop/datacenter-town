"""The real run loop on the Stony Brook town with every model faked, in a temporary folder. For tests."""
import contextlib
import copy
import io
import json
import os
import shutil
import tempfile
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


def plain_answer(prompt, format=None):
  """What the simplest model would say: the answer the prompt itself shows as its example."""
  if format:
    return json.dumps(fits(format))
  _, shown, example = prompt.rpartition("Example output json:\n")
  return example if shown else "I see."


def embed(text):
  return [float(text.lower().count(letter)) for letter in "abcdefghijklmnopqrstuvwxyz"] + [1.0]


class Town:
  """answer(prompt, format) is the residents' model, judge(prompt, schema) the judge; both may raise."""

  def __init__(self, answer=None, judge=None, people=("Tom Whitaker", "Maya Okonkwo"), at=None):
    self.folder = tempfile.mkdtemp(prefix="fake_town_")
    self.storage = f"{self.folder}/storage"
    self.answer = answer or plain_answer
    self.judge = judge or (lambda prompt, schema: fits(schema))
    self.prompts = []
    base = f"{self.storage}/base"
    shutil.copytree(f"{STORAGE}/{BASE}", base)
    with open(f"{base}/reverie/meta.json") as f:
      meta = json.load(f)
    meta["persona_names"] = list(people)
    if at:
      meta["curr_time"] = at
    with open(f"{base}/reverie/meta.json", "w") as f:
      json.dump(meta, f)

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
