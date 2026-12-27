"""What one run's model calls were spent on: per agent, purpose and game hour."""
import collections
import json
import os
import threading

from django.http import JsonResponse

from translator.context import KINDS, _prompt_text, prompt_kind, speaker
from translator.dashboard import SIM_NAME, USAGE_FILE, _read_json, _read_jsonl, judge_rows

GROUPS = {
  "talk": ("Talking", ("look", "turn", "closing")),
  "choice": ("Choosing", ("meet", "free", "goals", "morning", "think_over")),
  "after": ("After chats", ("review_points", "news_facts", "review", "review_trust", "summarize_conversation", "planning_thought_on_convo", "memo_on_convo")),
  "night": ("Night", ("reflect", "ledger", "conceded", "topics", "day")),
  "daily": ("Daily", ()),
  "judge": ("Judge", ("datacenter_stance", "point_judge", "thought_judge", "whisper_mention", "whisper_mention_check")),
  "embed": ("Embeddings", ("embedding",)),
}
UPKEEP = ("judge", "embed")
LABELS = {**KINDS, "embedding": "Embeddings", "whisper_mention": "Whisper tracing", "whisper_mention_check": "Whisper tracing"}
GROUP_OF = {kind: group for group, (_, kinds) in GROUPS.items() for kind in kinds}
SOURCES = {"desk": ("choice", "Free-time, chat and night choices"), "mind_review": ("after", "After-chat review"),
           "opinion_probe": ("judge", "Stance check by a judge"), "point_judge": ("judge", LABELS["point_judge"]), "whisper_trace": ("judge", "Whisper tracing")}
JUDGED = (KINDS["datacenter_stance"], SOURCES["opinion_probe"][1])
RUNS_KEPT = 4
_runs = collections.OrderedDict()
_lock = threading.Lock()


def _count(cells, agent, group, label, model, step, steps_an_hour, usage):
  if group == "judge" and label in JUDGED:
    label = f"Judge, during run: {model}"
  cell = cells.setdefault((agent, group, label, int((step or 0) // steps_an_hour), model), [0, 0, 0.0])
  for i, amount in enumerate(usage):
    cell[i] += amount


def _from_calls(path, sim, names, steps_an_hour):
  hit = _runs.get(path)
  if not hit or hit["end"] > os.path.getsize(path):
    hit = _runs[path] = {"end": 0, "cells": {}}
  with open(path, "rb") as f:
    f.seek(hit["end"])
    for line in f:
      if not line.endswith(b"\n"):
        break
      hit["end"] += len(line)
      try:
        row = json.loads(line)
      except ValueError:
        continue
      if row.get("run") != sim:
        continue
      text = _prompt_text(row)
      kind = "embedding" if row.get("kind") == "embedding" else prompt_kind(row.get("source"), row.get("operation"), text)
      used = row.get("usage") or {}
      label = LABELS.get(kind, kind.replace("_", " ").capitalize())
      _count(hit["cells"], speaker(names, row.get("agent"), kind, text), GROUP_OF.get(kind, "daily"), label, row.get("model"), row.get("step"), steps_an_hour,
             ((used.get("input_tokens") or 0) + (used.get("output_tokens") or 0), 1, used.get("seconds") or 0))
  _runs.move_to_end(path)
  while len(_runs) > RUNS_KEPT:
    _runs.popitem(last=False)
  return dict(hit["cells"])


def _from_log(sim, steps_an_hour):
  cells = {}
  for row in _read_jsonl(USAGE_FILE):
    if row.get("sim") != sim:
      continue
    group, label = ("embed", "Embeddings") if row.get("kind") == "embedding" else SOURCES.get(row.get("source"), ("daily", "Daily life, chats and nights"))
    _count(cells, row.get("persona"), group, label, row.get("model"), row.get("step"), steps_an_hour,
           ((row.get("in") or 0) + (row.get("out") or 0), 1, row.get("secs") or 0))
  return cells


def run_usage(request, sim):
  meta = _read_json(f"storage/{sim}/reverie/meta.json") if SIM_NAME.match(sim) else None
  known, meta = bool(meta), meta or {}
  sec_per_step = meta.get("sec_per_step") or 10
  folder, steps_an_hour = f"storage/{sim}/experiment", 3600 / sec_per_step
  calls = f"{folder}/llm_calls.jsonl"
  with _lock:
    split = known and os.path.exists(calls)
    cells = _from_calls(calls, sim, meta.get("persona_names", []), steps_an_hour) if split else _from_log(sim, steps_an_hour)
  if not known and not cells:
    return JsonResponse({"error": f"No run named {sim}."}, status=404)
  for row in judge_rows(sim) if known else ():
    label = f"Judge, after run{' (est.)' if row.get('estimated') else ''}: {(row.get('model') or '').removeprefix('claude-')}"
    _count(cells, row.get("name"), "judge", label, row.get("model"), row.get("step"), steps_an_hour,
           (row.get("in", 0) + row.get("out", 0), 1, row.get("secs", 0)))
  people = meta.get("persona_names") or sorted({key[0] for key in cells if key[0]})
  step = meta.get("step") or int((max((key[3] for key in cells), default=0) + 1) * steps_an_hour)
  return JsonResponse({
    "sim": sim, "people": people, "clock": {"step": step, "curr_time": meta.get("curr_time"), "sec_per_step": sec_per_step}, "split": split, "groups": [{"key": k, "label": label, "upkeep": k in UPKEEP} for k, (label, _) in GROUPS.items()],
    "cells": [[*key, tokens, n, round(secs, 2)] for key, (tokens, n, secs) in cells.items()]})
