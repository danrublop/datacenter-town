"""A run's saved state on disk: a save lands whole or not at all, and a run that goes on from a save holds nothing written after it."""
import contextlib
import glob
import json
import os
import shutil

import whisper_plan

SAVED = os.path.join("reverie", "saved.json")
CHECKPOINTS = os.path.join("experiment", "checkpoints")
REWRITTEN = ("beliefs.jsonl", "causal.jsonl", "graph.jsonl", "knowledge.jsonl")


def _files(folder, ending=""):
  for root, dirs, names in os.walk(folder):
    dirs[:] = [d for d in dirs if os.path.relpath(os.path.join(root, d), folder) != CHECKPOINTS]
    for name in names:
      if name.endswith(ending):
        yield os.path.relpath(os.path.join(root, name), folder)


def _logs(run):
  """The files that only ever grow; each save rewrites the others."""
  return [name for name in _files(run, ".jsonl") if os.path.basename(name) not in REWRITTEN]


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
  for name in list(_files(ready)):
    os.makedirs(os.path.dirname(f"{run}/{name}"), exist_ok=True)
    os.replace(f"{ready}/{name}", f"{run}/{name}")
  shutil.rmtree(ready)


def mark(run, save):
  """Records in a save where every log of the run ended, and the residents' notes, which are written as they go."""
  notes = {}
  for path in glob.glob(f"{glob.escape(run)}/minds/*/notes/**/*.md", recursive=True):
    with open(path, encoding="utf-8") as f:
      notes[os.path.relpath(path, run)] = f.read()
  logs = {name: os.path.getsize(f"{run}/{name}") for name in _logs(run)}
  with open(f"{save}/{SAVED}", "w", encoding="utf-8") as f:
    json.dump({"logs": logs, "notes": notes}, f)


def rewind(run):
  """Takes a copied run back to its last save: logs, notes, step files and checkpoints."""
  finish(run)
  shutil.rmtree(f"{run}/saving.tmp", ignore_errors=True)
  with open(f"{run}/reverie/meta.json") as f:
    step = json.load(f)["step"]
  for path in glob.glob(f"{glob.escape(run)}/movement/*.json") + glob.glob(f"{glob.escape(run)}/environment/*.json"):
    number, first_gone = os.path.basename(path)[:-5], step + (os.path.basename(os.path.dirname(path)) == "environment")
    if number.isdigit() and int(number) >= first_gone:
      os.remove(path)
  for path in glob.glob(f"{glob.escape(run)}/{CHECKPOINTS}/step_*"):
    number = path.rsplit("_", 1)[1]
    if not number.isdigit() or int(number) > step:
      shutil.rmtree(path)
  if not os.path.exists(f"{run}/{SAVED}"):
    return
  with open(f"{run}/{SAVED}", encoding="utf-8") as f:
    saved = json.load(f)
  plan = os.path.relpath(whisper_plan.path_for(run), run)
  whisper_plan.forget_unsaved(f"{run}/{plan}", saved["logs"].get(plan, 0))
  for name in _logs(run):
    if name == plan:
      continue
    if name in saved["logs"]:
      os.truncate(f"{run}/{name}", min(saved["logs"][name], os.path.getsize(f"{run}/{name}")))
    else:
      os.remove(f"{run}/{name}")
  for path in glob.glob(f"{glob.escape(run)}/minds/*/notes"):
    shutil.rmtree(path)
  for name, text in saved["notes"].items():
    os.makedirs(os.path.dirname(f"{run}/{name}"), exist_ok=True)
    with open(f"{run}/{name}", "w", encoding="utf-8") as f:
      f.write(text)
