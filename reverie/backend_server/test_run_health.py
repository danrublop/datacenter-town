"""python test_run_health.py: the run-health report fails the Dec 27 trial for each of its faults."""
import os
import subprocess
import sys

import run_health

HERE = os.path.dirname(os.path.abspath(__file__))
TRIAL = os.path.join(HERE, "fixtures", "trial_run")


def test_the_trial_run_fails_on_every_fault_it_had():
  health = run_health.read(TRIAL)
  assert health.fallbacks == {"run_gpt_prompt_event_triple": (170, 171), "run_gpt_prompt_act_obj_event_triple": (158, 159), "run_gpt_prompt_action_sector": (7, 159),
                              "run_gpt_prompt_task_decomp": (4, 28), "run_gpt_prompt_new_decomp_schedule": (3, 8), "run_gpt_prompt_generate_hourly_schedule": (1, 71), "run_gpt_prompt_daily_plan": (1, 4)}, health.fallbacks
  assert [(name, day) for name, day, _ in health.canned] == [("Maya Okonkwo", "2023-02-14")] and health.plans == 4, health.canned
  assert [(b["persona"], b["place"]) for b in health.homes] == [("Tom Whitaker", place) for place in ("Okonkwo house", "Rahman house", "Rahman house")]
  assert sorted(place for _, _, place in health.refused_places) == ["Brooks Supply", "Lake park", "Rahman house", "Town square"] and health.went == 9
  assert [(name, claims) for name, _, claims in health.repeats] == [("Maya Okonkwo", ["No data on taxes", "No tax numbers"])], health.repeats
  assert len(health.unchecked) == 7 and len(health.refused_changes) == 1, (health.unchecked, health.refused_changes)
  assert len(health.failures()) >= 7


def test_the_report_names_each_change_and_ends_in_a_failing_exit():
  out = subprocess.run([sys.executable, "run_health.py", TRIAL], cwd=HERE, capture_output=True, text=True)
  assert out.returncode == 1 and "FAIL" in out.stdout, out
  assert "It brings high-skill jobs and investment to the region." in out.stdout and "Focus on taxes" in out.stdout, out.stdout
  assert subprocess.run([sys.executable, "run_health.py", "/nowhere"], cwd=HERE, capture_output=True).returncode == 2


if __name__ == "__main__":
  tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
  for t in tests:
    t()
  print(f"{len(tests)} passed")
