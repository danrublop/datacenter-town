"""python test_run_settings.py: one settings file, recorded in the manifest, and no other settings when a run continues."""
import copy
import json
import os
import tempfile

import run_settings
from experiment_logger import ExperimentLogger
from run_settings import DEFAULT, SettingsError, for_run

HERE = tempfile.mkdtemp()


def refused(*args, **kwargs):
  try:
    for_run(*args, **kwargs)
  except SettingsError as error:
    return str(error)
  raise AssertionError("not refused")


def settings_file(*changes, extra=""):
  with open(DEFAULT) as f:
    text = f.read()
  for before, after in changes:
    assert text.count(before) == 1, before
    text = text.replace(before, after)
  path = os.path.join(tempfile.mkdtemp(dir=HERE), "settings.toml")
  with open(path, "w") as f:
    f.write(text + extra)
  return path


def run(step=0, manifest=None):
  folder = tempfile.mkdtemp(dir=HERE)
  for part in ("reverie", "experiment"):
    os.makedirs(f"{folder}/{part}")
  with open(f"{folder}/reverie/meta.json", "w") as f:
    json.dump({"step": step}, f)
  if manifest is not None:
    with open(f"{folder}/experiment/run_manifest.json", "w") as f:
      json.dump(manifest, f)
  return folder


def recorded(**more):
  return {"settings": run_settings.read(), "news_sha256": None, "agent_models": {}, **more}


def test_research_defaults():
  s = run_settings.read()
  assert s["mind"] == {"prompts": "v2", "emotion": False, "persona_strength": 1, "draw_seed": 0}
  assert s["models"]["judge"] == "haiku" and s["run"]["dev_replay"] is False


def test_a_file_with_a_missing_unknown_or_mistyped_setting_is_refused():
  base = run()
  assert "mind.emotion is missing" in refused(base, settings_file(("emotion = false\n", "")))
  assert "run.speed is not a setting" in refused(base, settings_file(extra="speed = 3\n"))
  assert "mind.emotion must be bool" in refused(base, settings_file(("emotion = false", 'emotion = "off"')))
  assert "persona_strength must be one of" in refused(base, settings_file(("persona_strength = 1", "persona_strength = 2")))
  assert "news_file" in refused(base, settings_file(('news_file = ""', 'news_file = "gone.jsonl"')))
  assert for_run(base, settings_file(("emotion = false", "emotion = true")))["mind"]["emotion"] is True


def test_the_manifest_records_every_setting():
  folder = run()
  ExperimentLogger(folder, "new", "base", ["Tom"]).write_manifest()
  with open(f"{folder}/experiment/run_manifest.json") as f:
    assert json.load(f)["settings"] == run_settings.read()


def test_a_continued_run_keeps_its_settings_and_refuses_others():
  was = recorded()
  was["settings"]["mind"]["emotion"] = True
  saved = run(120, was)
  assert for_run(saved)["mind"]["emotion"] is True and for_run(saved, agent_models={})
  assert "mind.emotion was True, now False" in refused(saved, DEFAULT)
  assert "agent models" in refused(saved, agent_models={"Tom": "small"})
  assert for_run(saved, settings_file(("emotion = false", "emotion = true")))


def test_a_run_from_before_or_from_other_code_cannot_continue():
  assert "viewed but not continued" in refused(run(120))
  older = recorded()
  older["settings"] = copy.deepcopy(older["settings"])
  del older["settings"]["chat"]["per_day"]
  assert "chat.per_day" in refused(run(120, older))


def test_changed_news_stops_a_continued_run():
  news = os.path.join(HERE, "news.jsonl")
  with open(news, "w") as f:
    f.write("{}\n")
  was = recorded()
  was["settings"]["run"]["news_file"] = news
  was["news_sha256"] = run_settings.news_hash(was["settings"])
  saved = run(120, was)
  assert for_run(saved)
  with open(news, "a") as f:
    f.write("{}\n")
  assert "news was" in refused(saved)
  os.remove(news)
  assert "news was" in refused(saved)


if __name__ == "__main__":
  tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
  for t in tests:
    t()
  print(f"{len(tests)} passed")
