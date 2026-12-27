"""A run's saved state on disk: a save lands whole or not at all, and a run that goes on from a save holds nothing written after it."""
import contextlib
import glob
import json
import os
import re
import shutil

import whisper_plan

SAVED = os.path.join("reverie", "saved.json")
CHECKPOINTS = os.path.join("experiment", "checkpoints")
REWRITTEN = ("beliefs.jsonl", "causal.jsonl", "graph.jsonl", "knowledge.jsonl")


def _files(folder):
  return [os.path.relpath(os.path.join(root, name), folder) for root, _, names in os.walk(folder) for name in names]


def _logs(run):
  """The files that only ever grow; each save rewrites the others."""
  found = [path for level in ("", "experiment/", "minds/", "minds/*/") for path in glob.glob(f"{glob.escape(run)}/{level}*.jsonl")]
  return [os.path.relpath(path, run) for path in found if os.path.basename(path) not in REWRITTEN]


def _notes(run):
  return glob.glob(f"{glob.escape(run)}/minds/*/notes/**/*.md", recursive=True)


@contextlib.contextmanager
def saving(run):
  """A folder to write a save into, laid out like the run. Its files replace the run's own only once all are written."""
  finish(run)
  draft = f"{run}/saving.tmp"
  shutil.rmtree(draft, ignore_errors=True)
  os.makedirs(draft)
  yield draft
  os.replace(draft, f"{run}/saving")
  finish(run)


def finish(run):
  """Moves a completely written save into place, including one that a crash interrupted there."""
  ready = f"{run}/saving"
  if not os.path.isdir(ready):
    return
  for name in _files(ready):
    os.makedirs(os.path.dirname(f"{run}/{name}"), exist_ok=True)
    os.replace(f"{ready}/{name}", f"{run}/{name}")
  shutil.rmtree(ready)


def mark(run):
  """Where every log of the run ends now, and the residents' notes, which are written as they go."""
  notes = {}
  for path in _notes(run):
    with open(path, encoding="utf-8") as f:
      notes[os.path.relpath(path, run)] = f.read()
  return {"logs": {name: os.path.getsize(f"{run}/{name}") for name in _logs(run)}, "notes": notes}


def write_mark(run, folder):
  with open(f"{folder}/{SAVED}", "w", encoding="utf-8") as f:
    json.dump(mark(run), f)


def rewind(run):
  """Takes a copied run back to its last save."""
  finish(run)
  shutil.rmtree(f"{run}/saving.tmp", ignore_errors=True)
  with open(f"{run}/reverie/meta.json") as f:
    step = json.load(f)["step"]
  marked = None
  if os.path.exists(f"{run}/{SAVED}"):
    with open(f"{run}/{SAVED}", encoding="utf-8") as f:
      marked = json.load(f)
  go_back(run, step, marked)


def use_checkpoint(run, step):
  """Puts a checkpoint's state in place of a copied run's last save."""
  kept = f"{run}/{CHECKPOINTS}/step_{step:08d}"
  if not os.path.isdir(kept):
    raise FileNotFoundError(f"{os.path.basename(run)} has no checkpoint at step {step}")
  finish(run)
  shutil.copytree(kept, run, dirs_exist_ok=True, ignore=shutil.ignore_patterns("checkpoint.json"))


def go_back(run, step, marked):
  """Removes what was written since the start of <step>: step files and checkpoints, and logs and notes past the mark."""
  for path in glob.glob(f"{glob.escape(run)}/movement/*.json") + glob.glob(f"{glob.escape(run)}/environment/*.json"):
    number, first_gone = os.path.basename(path)[:-5], step + (os.path.basename(os.path.dirname(path)) == "environment")
    if number.isdigit() and int(number) >= first_gone:
      os.remove(path)
  for path in glob.glob(f"{glob.escape(run)}/{CHECKPOINTS}/step_*"):
    number = path.rsplit("_", 1)[1]
    if not number.isdigit() or int(number) > step:
      shutil.rmtree(path)
  if marked is None:
    return
  plan = os.path.relpath(whisper_plan.path_for(run), run)
  whisper_plan.forget_unsaved(f"{run}/{plan}", marked["logs"].get(plan, 0))
  for name in _logs(run):
    if name == plan:
      continue
    if name in marked["logs"]:
      os.truncate(f"{run}/{name}", min(marked["logs"][name], os.path.getsize(f"{run}/{name}")))
    else:
      os.remove(f"{run}/{name}")
  for path in _notes(run):
    if os.path.relpath(path, run) not in marked["notes"]:
      os.remove(path)
  for name, text in marked["notes"].items():
    home = os.path.realpath(os.path.join(run, *name.split("/")[:3]))
    if not re.fullmatch(r"minds/[^/]+/notes/.+\.md", name) or not os.path.realpath(f"{run}/{name}").startswith(home + os.sep) or not home.startswith(os.path.realpath(run) + os.sep):
      raise ValueError(f"saved.json names a file outside the residents' notes: {name}")
    os.makedirs(os.path.dirname(f"{run}/{name}"), exist_ok=True)
    with open(f"{run}/{name}", "w", encoding="utf-8") as f:
      f.write(text)
