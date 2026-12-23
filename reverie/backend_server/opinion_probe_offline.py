"""
Scores the stance probe after a run instead of during it.

  python -m opinion_probe_offline ../../environment/frontend_server/storage/<sim> \
      [--every-hours 1] [--scorer claude|mistral] [--model haiku|sonnet]

Run from reverie/backend_server (utils.py and the prompt templates are read from there).

For each resident at each probe time t it rebuilds what that resident knew at t from the
saved memory (only nodes created <= t, the clock set to t) and runs opinion_probe.probe
unchanged: the same selection, the same prompt and the same strict rubric parser. Only the
transport differs -- gpt_structure.ChatGPT_request is pointed at the scorer. Rows go to
experiment/opinions_offline.jsonl in log_opinions' shape plus "scorer"; the in-sim
opinions.jsonl is left alone, and the dashboard reads the offline file when it exists.

The asleep gate uses is_asleep's rule (asleep only if every task in the hour is a sleep
task), read off the run's agent_snapshots.jsonl, because the saved scratch only holds the
last day's schedule.
"""
import argparse
import copy
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from types import SimpleNamespace as NS

import opinion_probe
from experiment_logger import ExperimentLogger
from persona.prompt_template import gpt_structure, run_gpt_prompt
from persona.prompt_template.run_gpt_prompt import STANCE_BANDS, STANCE_SCALE

CLAUDE = os.environ.get("CLAUDE_BIN", os.path.expanduser("~/.local/bin/claude"))
TIME_FMT = "%B %d, %Y, %H:%M:%S"
POOL = 6

# A neutral, empty cwd: the CLI tells the model its working directory, and the repo path
# carries the user's name. With no tools, no settings, no CLAUDE.md, no memory and no MCP,
# the only thing Claude sees is the probe prompt (residents' sim memories).
_CLEAN_DIR = tempfile.mkdtemp(prefix="probe-")
_MODEL_SEEN = {}
CALLS = []   # one entry per scorer call, retries included

# The wrapper ChatGPT_safe_generate_response asks for: {"output": {rubric fields}}. One branch
# per band ties the score to its category: without it mistral answered moderate_opposition 45,
# which parse_rubric_stance rightly rejects, and at temperature 0 every retry repeats it.
def _rubric(category, score):
  return {"type": "object", "required": ["category", "score", "rationale", "conditions"],
          "properties": {"category": category, "score": score, "rationale": {"type": "string"},
                         "conditions": {"type": "array", "items": {"type": "string"}}}}

RUBRIC_SCHEMA = {
  "type": "object", "required": ["output"],
  "properties": {"output": {"anyOf": [
    _rubric({"const": name}, {"type": "integer", "minimum": low, "maximum": high})
    for name, low, high in STANCE_BANDS] + [_rubric({"type": "null"}, {"type": "null"})]}}}


def claude_request(model):
  def request(prompt, temperature=None, think=False):
    CALLS.append(1)
    # ponytail: the CLI has no temperature flag, so repeat readings can differ slightly.
    cmd = [CLAUDE, "-p", "--model", model, "--output-format", "json", "--tools", "",
           "--system-prompt", "You rate stance evidence. Answer with the JSON object only.",
           "--safe-mode", "--setting-sources", "", "--strict-mcp-config",
           "--no-session-persistence", "--disable-slash-commands"]
    try:
      out = subprocess.run(cmd, input=prompt, capture_output=True, text=True,
                           timeout=300, cwd=_CLEAN_DIR)
      reply = json.loads(out.stdout)
    except (subprocess.SubprocessError, ValueError) as e:
      print(f"claude call failed: {e}", file=sys.stderr)
      return ""   # the safe wrapper retries, then uses the evaluator_invalid fail-safe
    if reply.get("is_error"):
      print(f"claude error: {reply.get('result')}", file=sys.stderr)
      return ""
    _MODEL_SEEN.update(dict.fromkeys(reply.get("modelUsage") or {}))
    return reply.get("result") or ""
  return request


def mistral_request(model):
  base = (getattr(gpt_structure, "ollama_base_url", None) or "http://localhost:11434").rstrip("/")

  def request(prompt, temperature=None, think=False):
    CALLS.append(1)
    body = {"model": model, "stream": False, "format": RUBRIC_SCHEMA, "keep_alive": "30m",
            "messages": [{"role": "user", "content": prompt}],
            "options": {"temperature": 0, "num_ctx": 8192}}
    req = urllib.request.Request(base + "/api/chat", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    try:
      return json.load(urllib.request.urlopen(req, timeout=600))["message"]["content"]
    except Exception as e:
      print(f"ollama call failed: {e}", file=sys.stderr)
      return ""
  _MODEL_SEEN[model] = None
  return request


def as_of(persona, t, asleep):
  """A read-only view of <persona> as it stood at <t>: nothing created after t."""
  view = copy.copy(persona)
  view.a_mem = copy.copy(persona.a_mem)
  for seq in ("seq_event", "seq_thought", "seq_chat"):
    setattr(view.a_mem, seq, [n for n in getattr(persona.a_mem, seq) if n.created <= t])
  view.scratch = copy.copy(persona.scratch)
  view.scratch.curr_time = t
  # The saved schedule is the last day's, so is_asleep falls back to act_description,
  # which carries the verdict asleep_in_hour already reached for t.
  view.scratch.f_daily_schedule = None
  view.scratch.act_description = "sleeping" if asleep else ""
  return view


def asleep_in_hour(acts):
  """is_asleep's rule over the actions logged in the hour: every one a sleep task.
  An hour with no snapshot counts as awake, so it is scored rather than silently dropped."""
  def sleeping(act):
    return opinion_probe.is_asleep(NS(scratch=NS(f_daily_schedule=None, act_description=act)))
  return bool(acts) and all(sleeping(a) for a in acts)


def main(argv=None):
  ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
  ap.add_argument("sim_folder")
  ap.add_argument("--every-hours", type=int, default=1)
  ap.add_argument("--scorer", choices=("claude", "mistral"), default="claude")
  ap.add_argument("--model", help="claude: haiku (default) or sonnet; mistral: mistral:latest")
  args = ap.parse_args(argv)
  sim = args.sim_folder.rstrip("/")
  model = args.model or ("haiku" if args.scorer == "claude" else "mistral:latest")
  run_gpt_prompt.debug = False   # utils' debug prints every prompt
  gpt_structure.ChatGPT_request = (claude_request if args.scorer == "claude"
                                   else mistral_request)(model)

  from persona.persona import Persona
  meta = json.load(open(f"{sim}/reverie/meta.json"))
  manifest = json.load(open(f"{sim}/experiment/run_manifest.json"))
  start = datetime.strptime(manifest["start_time"], TIME_FMT)
  end = datetime.strptime(meta["curr_time"], TIME_FMT)
  sec_per_step = meta.get("sec_per_step", 10)
  start_step = manifest.get("start_step", 0)

  acts = {}
  for line in open(f"{sim}/experiment/agent_snapshots.jsonl"):
    r = json.loads(line)
    acts.setdefault(r["name"], []).append(
      (datetime.strptime(r["time"], TIME_FMT), r.get("act_description")))

  times = []
  t = start + timedelta(hours=args.every_hours)
  while t <= end:
    times.append(t)
    t += timedelta(hours=args.every_hours)

  personas = {n: Persona(n, f"{sim}/personas/{n}") for n in meta["persona_names"]}
  jobs = [(name, t) for t in times for name in personas]

  def run(job):
    name, t = job
    hour = [a for at, a in acts.get(name, []) if t <= at < t + timedelta(hours=1)]
    return opinion_probe.probe(as_of(personas[name], t, asleep_in_hour(hour)),
                               with_metadata=True)

  t0 = time.time()
  with ThreadPoolExecutor(POOL) as pool:
    readings = list(pool.map(run, jobs))
  elapsed = time.time() - t0

  scored = sum(r["withheld"] in (None, "abstained", "evaluator_invalid") for r in readings)
  model_id = ",".join(_MODEL_SEEN) or model
  rows = []
  writer = NS(_append_jsonl=lambda _name, row: rows.append(row))
  for (name, t), reading in zip(jobs, readings):
    step = start_step + int((t - start).total_seconds() // sec_per_step)
    ExperimentLogger.log_opinions(writer, step, t, [
      {"name": name, "scale": STANCE_SCALE, **reading, "model": model_id,
       "run_env": manifest.get("run_env"), "scorer": args.scorer}])
  out = f"{sim}/experiment/opinions_offline.jsonl"
  with open(out, "w", encoding="utf-8") as f:
    f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
  print(f"{len(rows)} readings, {scored} sent to {args.scorer}:{model_id} in "
        f"{len(CALLS)} calls, {elapsed:.0f}s -> {out}")
  for r in rows:
    print(r["time"], r["name"], r["score"] if r["score"] is not None else r["withheld"])


if __name__ == "__main__":
  main()
