"""python test_run_health.py: the run-health report fails the Dec 27 and Dec 28 trials for each of their faults."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS

import reverie
import run_health
from fake_town import Town

HERE = os.path.dirname(os.path.abspath(__file__))
TRIAL = os.path.join(HERE, "fixtures", "trial_run")
TRIAL_2 = os.path.join(HERE, "fixtures", "trial2_run")


def test_the_trial_run_fails_on_every_fault_it_had():
  health = run_health.read(TRIAL)
  assert health.fallbacks == {"run_gpt_prompt_event_triple": (170, 171), "run_gpt_prompt_act_obj_event_triple": (158, 159), "run_gpt_prompt_action_sector": (7, 159),
                              "run_gpt_prompt_task_decomp": (4, 25), "run_gpt_prompt_new_decomp_schedule": (3, 7), "run_gpt_prompt_generate_hourly_schedule": (1, 70), "run_gpt_prompt_daily_plan": (1, 4)}, health.fallbacks
  assert [(name, day) for name, day, _ in health.canned] == [("Maya Okonkwo", "2023-02-14")] and health.plans == 4, health.canned
  assert [(b["persona"], b["place"]) for b in health.homes] == [("Tom Whitaker", place) for place in ("Okonkwo house", "Rahman house", "Rahman house")]
  assert sorted(place for _, _, place in health.refused_places) == ["Brooks Supply", "Lake park", "Rahman house", "Town square"] and health.went == 9
  assert [(name, t[-8:], topic, side, len(whys)) for name, t, (topic, side), whys in health.repeats] == [("Maya Okonkwo", "12:16:50", "jobs_tax", "against", 2)], health.repeats
  assert len(health.unchecked) == 7 and len(health.refused_changes) == 1, (health.unchecked, health.refused_changes)
  assert len(health.failures()) >= 7


def test_a_repeat_stays_counted_after_a_later_talk_rewrites_the_belief():
  with tempfile.TemporaryDirectory() as tmp:
    run = shutil.copytree(TRIAL, os.path.join(tmp, "run"))
    os.remove(os.path.join(run, "minds", "Maya Okonkwo", "beliefs.jsonl"))
    assert [(name, t[-8:]) for name, t, *_ in run_health.read(run).repeats] == [("Maya Okonkwo", "12:16:50")]


def test_a_note_about_planning_is_not_a_day_plan():
  with tempfile.TemporaryDirectory() as tmp:
    run = shutil.copytree(TRIAL, os.path.join(tmp, "run"))
    path = os.path.join(run, "personas", "Tom Whitaker", "bootstrap_memory", "associative_memory", "nodes.json")
    with open(path) as f:
      nodes = json.load(f)
    nodes["node_note"] = {**next(iter(nodes.values())), "predicate": "plan", "description": "Tom Whitaker is planning to call the town council"}
    with open(path, "w") as f:
      json.dump(nodes, f)
    assert run_health.read(run).plans == 4


def test_the_report_names_each_change_and_ends_in_a_failing_exit():
  out = subprocess.run([sys.executable, "run_health.py", TRIAL], cwd=HERE, capture_output=True, text=True)
  assert out.returncode == 1 and "FAIL" in out.stdout, out
  assert "It brings high-skill jobs and investment to the region." in out.stdout and "Focus on taxes" in out.stdout, out.stdout
  assert subprocess.run([sys.executable, "run_health.py", "/nowhere"], cwd=HERE, capture_output=True).returncode == 2


def test_refused_changes_are_reported_and_are_no_failure():
  health = run_health.read(TRIAL_2)
  assert len(health.refused_changes) == 5 and not any("refused:" in f for f in health.failures()), health.failures()
  text = run_health.report(health)
  assert "14, 5 refused" in text and text.count(": refused |") == 5, text


def test_points_the_judge_told_apart_are_no_repeat_but_are_shown():
  with tempfile.TemporaryDirectory() as tmp:
    run = shutil.copytree(TRIAL_2, os.path.join(tmp, "run"))
    before = [(name, topic) for name, _, (topic, _), _ in run_health.read(run).repeats]
    assert before == [("Maya Okonkwo", "bills"), ("Tom Whitaker", "jobs_tax")], before
    for name, again in (("Maya Okonkwo", {"p2": "p1"}), ("Tom Whitaker", {})):
      path = os.path.join(run, "minds", name, "mind_log.jsonl")
      with open(path, encoding="utf-8") as f:
        log = [json.loads(line) for line in f]
      for r in log:
        if r["action"] == "judge" and r["target"] == "points":
          for k, a in r["new"]["labels"].items():
            a["again"] = again.get(k, "none")
      with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in log)
    health = run_health.read(run)
    assert health.repeats == [] and [(name, topic) for name, _, (topic, _), _ in health.told_apart] == [("Tom Whitaker", "jobs_tax")], health.told_apart
    assert "told apart: Tom Whitaker" in run_health.report(health)


def test_a_reason_that_moved_itself_is_a_failure():
  health = run_health.read(TRIAL_2)
  assert [(name, r["target"]) for name, r in health.own_cause] == [("Maya Okonkwo", "Oregon example may not apply here")], health.own_cause
  assert any(f.startswith("no new cause: Maya Okonkwo at 2023-02-14") for f in health.failures()), health.failures()


def test_walking_into_a_closed_place_is_a_failure_and_leaving_at_closing_is_not():
  assert [(b["persona"], b["time"][11:16]) for b in run_health.read(TRIAL_2).closed] == [("Tom Whitaker", "06:15")]
  assert any(f.startswith("closed: Tom Whitaker in Emma Clark Library") for f in run_health.read(TRIAL_2).failures())
  assert [(b["persona"], b["time"][8:16]) for b in run_health.read(TRIAL).closed] == [("Maya Okonkwo", "13T22:12"), ("Tom Whitaker", "14T07:55"), ("Maya Okonkwo", "14T08:46")]


def test_every_save_logs_the_report():
  said = []
  with Town().models() as town:
    rs = town.start()
    real, reverie.log = reverie.log, NS(info=lambda *a: None, warning=lambda *a: said.append(a[0] % a[1:]))
    try:
      rs.save()
    finally:
      reverie.log = real
  assert len(said) == 1 and "Run health of run" in said[0] and "no model calls were logged" in said[0], said


if __name__ == "__main__":
  tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
  for t in tests:
    t()
  print(f"{len(tests)} passed")
