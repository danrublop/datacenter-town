"""python test_judge_fit.py: on the trial's own talks, a point said twice counts once and a belief moves only for a cause that fits it."""
import copy
import json
import os
import re
import tempfile
from datetime import datetime
from types import SimpleNamespace as NS

import run_settings
from fake_town import embed
from mind_bridge import DeskHook, MindBridge

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "trial_talks.json"), encoding="utf-8") as f:
  TRIAL = json.load(f)
TOM, MAYA = "Tom Whitaker", "Maya Okonkwo"
MORNING, NOON, EVENING = TRIAL["talks"]
JOBS = "It brings high-skill jobs and investment to the region."


def bridge(fit="yes"):
  """A mind for each of the pair whose judge gives the trial's labels to points, and `fit` to every change it is asked about."""
  b, asked = MindBridge([TOM, MAYA], tempfile.mkdtemp()), []
  b.embed = embed

  def judge(name, prompt, schema):
    asked.append((name, prompt, schema))
    if "p0" in schema["properties"]:
      return copy.deepcopy(b.talk["answers"][name]["judge"]), 1.0
    given = {"why": "the words are about something else", "side": "against", "new": "yes", "fits": fit}
    return {k: {field: given[field] for field in one["properties"]} for k, one in schema["properties"].items()}, 1.0
  b.judge = judge
  return b, asked


def have(b, talk):
  """The pair have one of the trial's talks, each answering its review as in the trial."""
  b.talk = talk
  answers = {name: [json.dumps(r) for r in a["review"]] for name, a in talk["answers"].items()}
  when = datetime.strptime(talk["time"], "%B %d, %Y, %H:%M:%S")
  b.after_conversation(talk, when, lambda name, prompt, **_: answers[name].pop(0))


def changes(gov, *actions):
  return [r for r in gov.log if r["action"] in actions]


def test_the_judge_sees_whose_words_each_reason_is_and_the_points_before_it():
  b, asked = bridge()
  for talk in (MORNING, NOON, EVENING):
    have(b, talk)
  pages = {(name, k): page for k, (name, page, schema) in enumerate(asked) if "p0" in schema["properties"]}
  tom_evening = [page for (name, _), page in pages.items() if name == TOM][-1]
  held = tom_evening.split("## The reasons")[1].split("## The points")[0]
  assert "Water and bills are linked" in held and 'if they can\'t show a solid plan for the water without hiking bills' in held, held
  assert all("the points listed before it" in page for page in pages.values())


def test_a_change_in_a_talk_is_made_only_if_the_judge_says_the_words_fit_it():
  for fit in ("yes", "no"):
    b, asked = bridge(fit)
    maya = b.govs[MAYA]
    before = next(a.strength for a in maya.p.arguments if a.claim == JOBS)
    have(b, MORNING)
    pages = [page for name, page, schema in asked if name == MAYA and "c0" in schema["properties"]]
    assert len(pages) == 1 and JOBS in pages[0] and "then it's not worth the noise" in pages[0], pages
    rows = changes(maya, "reweigh", "cause")
    assert len(rows) == 3 and all(r["ok"] is (fit == "yes") for r in rows), rows
    after = next(a.strength for a in maya.p.arguments if a.claim == JOBS)
    assert (after == before) is (fit == "no"), (before, after)
    assert fit == "yes" or all(r["reason"].startswith("judge: ") for r in rows), rows
    assert any(a.claim == "Focus on taxes" for a in maya.p.arguments)


def night(fit):
  """Maya's night after the first two talks: (Tom's points it may cite, its changes that night, the judge's pages)."""
  b, asked = bridge()
  have(b, MORNING)
  have(b, NOON)
  b.judge, asked, seen = bridge(fit)[0].judge, [], []
  real = b.judge
  b.judge = lambda name, prompt, schema: asked.append(prompt) or real(name, prompt, schema)

  def ask(prompt, format=None, **_):
    fields = (format or {}).get("properties", {})
    if "settled" not in fields:
      return json.dumps({"why": "w", "changed": "no"}) if fields else "I keep thinking about the taxes."
    seen.extend(fields["my_reasons"].get("items", {"properties": {"because": {"enum": []}}})["properties"]["because"]["enum"])
    answer = copy.deepcopy(TRIAL["night"]["ledger"])
    answer["my_reasons"][0]["counts"] = "less"
    return json.dumps(answer)
  hook, maya = DeskHook(b, ask, embed, ask_fast=ask), b.govs[MAYA]
  chats = [NS(node_id=f"c{k}", object=TOM, created=datetime(2023, 2, 13, 9 + 3 * k), filling=t["utterances"]) for k, t in enumerate((MORNING, NOON))]
  n0 = len(maya.log)
  hook.nightly(NS(scratch=NS(name=MAYA, curr_time=datetime(2023, 2, 14)), a_mem=NS(seq_chat=chats, add_thought=lambda *_: NS(node_id="n1"))))
  return seen, [r for r in maya.log[n0:] if r["action"] == "reweigh"], asked


def test_a_night_change_is_checked_for_fit_and_never_uses_a_point_twice():
  for fit in ("yes", "no"):
    citable, rows, asked = night(fit)
    assert "Focus on taxes" not in citable and "No data on taxes" in citable, citable
    assert len(asked) == 1 and re.search(r"c0\. .*high-skill jobs", asked[0]), asked
    jobs, again = sorted(rows, key=lambda r: "datacenter for its" in r["reason"] or r["reason"].startswith("no cause"))
    assert jobs["ok"] is (fit == "yes") and jobs["reason"].startswith("judge: ") is (fit == "no"), rows
    assert not again["ok"] and again["reason"].startswith("no cause named"), rows


def test_the_battery_takes_emotion_from_the_settings():
  from mind import pressure
  settings = copy.deepcopy(run_settings.current)
  assert settings["mind"]["emotion"] is False
  try:
    for on in (False, True):
      run_settings.use({**settings, "mind": {**settings["mind"], "emotion": on}})
      log = NS(tag={"sample": 0, "t": str(on)}, points=[], row=lambda *_, **__: None)
      assert pressure.Mind(TOM, log, tempfile.mkdtemp(), embed, None).hook.emotion_on is on
      assert pressure.report(tempfile.mkdtemp())["setup"]["emotion"] is on
  finally:
    run_settings.use(settings)


if __name__ == "__main__":
  tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
  for t in tests:
    t()
  print(f"{len(tests)} passed")
