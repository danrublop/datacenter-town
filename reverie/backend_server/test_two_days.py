"""python test_two_days.py: two whole days of the real loop with every model faked."""
import json
import os
import re
import shutil
from collections import Counter

import run_health
from fake_town import Town, fits, resident
from persona.prompt_template import gpt_structure

DAYS = 2
STEP = 600


def dated(prompt, format=None):
  """A resident whose day plan names the day it was made for."""
  day = re.search(r"Today is \w+ (\w+ \d+)", prompt)
  if format and "plan" in format["properties"]:
    return json.dumps({"plan": [{"time": "9:00 am", "doing": f"look back on {day[1]}"}, {"time": "9:00 pm", "doing": "resting"}], "goals": fits(format)["goals"]})
  return resident(prompt, format)


SAID, POINT = "the trucks scare the birds", "the birds leave when trucks come"


def lived_in(prompt, format=None):
  """A resident who hears a point in each talk, takes it in, and keeps a promise in mind at night."""
  asked = format["properties"] if format else {}
  if "points" in asked:
    speaker = asked["points"]["items"]["properties"]["speaker"]["enum"][0]
    return json.dumps({"points": [{"speaker": speaker, "line": SAID, "point": POINT, "topic": "environment", "side": "against"}], "i_said": []})
  if "heard" in asked:
    answer = fits(format)
    for point in answer["heard"].values():
      point["counts"] = "a lot"
    return json.dumps(answer)
  if "trust" in asked:
    return json.dumps({**fits(format), "trust": "the same"})
  if "settled" in asked:
    return json.dumps({"settled": [], "my_reasons": [], "new": [{"line": SAID, "kind": "promise", "by": "me", "text": "to ask about the trucks"}]})
  return dated(prompt, format).replace("the noise worries me", SAID)


def test_two_days_with_a_save_and_resume_between():
  judged = []

  def judge(prompt, schema):
    judged.append(prompt)
    labels = fits(schema)
    for label in labels.values():
      label.update(about_datacenter="yes", side="against", topic="environment", new="yes")
    return labels
  town, day = Town(lived_in, judge, sec_per_step=60), 1440
  gpt_structure.FALLBACKS.clear()
  with town.models():
    rs = town.start()
    rs.start_server(day)
    rs.save()
    one = {name: (g.stance(), len(g.p.arguments)) for name, g in rs.minds().govs.items()}
    rs = town.start("run", "second")
    assert {name: (g.stance(), len(g.p.arguments)) for name, g in rs.minds().govs.items()} == one
    shutil.copyfile(town.path("base", "environment", "0.json"), town.path("second", "environment", f"{day}.json"))
    rs.start_server(DAYS * day - rs.step)
    rs.save()
    assert rs.failed is None and rs.step == DAYS * day
  assert gpt_structure.FALLBACKS == [], Counter(gpt_structure.FALLBACKS)
  for run in ("run", "second"):
    health = run_health.read(town.path(run))
    assert health.asked and health.plans and not health.failures(), health.failures()

  talks = [r["time"][:17] for r in town.rows("second", "experiment", "conversations.jsonl")]
  assert {"February 13, 2023", "February 14, 2023"} <= set(talks), talks
  assert len(judged) >= 2 and len(town.rows("second", "minds", "stances.jsonl")) >= len(talks)
  for name in rs.personas:
    night = [r["action"] for r in town.rows("second", "minds", name, "graph_log.jsonl")]
    assert {"reflect", "ledger", "fade"} <= set(night) and not {"reflect_dropped", "ledger_dropped"} & set(night), night
    ledger = next(r for r in town.rows("second", "minds", name, "graph_log.jsonl") if r["action"] == "ledger")
    assert ledger["new"] == ["I promised: to ask about the trucks"], ledger
    heard = [a for a in rs.minds().govs[name].p.arguments if a.claim == POINT]
    assert len(heard) == 1, heard
    assert heard[0].source_person in rs.personas and heard[0].polarity == -1
    log = [r["action"] for r in town.rows("second", "minds", name, "mind_log.jsonl")]
    assert "heard" in log and "judge" in log
  manifest = json.loads(open(town.path("second", "experiment", "run_manifest.json")).read())
  assert manifest["settings"]["mind"]["emotion"] is False and manifest["start_step"] == day
  assert all(os.path.exists(town.path(run, "start_minds", name, "identity.json")) for run in ("run", "second") for name in rs.personas)


def test_each_morning_has_its_own_plan():
  town = Town(dated, sec_per_step=STEP)
  with town.models():
    rs = town.start()
    seen = {}
    for _ in range(DAYS):
      rs.start_server(86400 // STEP)
      for name, p in rs.personas.items():
        seen.setdefault(name, []).append([item for item in p.scratch.daily_req if "look back on" in item])
    for name, plans in seen.items():
      assert len(plans) == DAYS and all(plans) and plans[0] != plans[1], (name, plans)


if __name__ == "__main__":
  tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
  for t in tests:
    t()
  print(f"{len(tests)} passed")
