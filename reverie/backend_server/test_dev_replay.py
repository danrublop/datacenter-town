"""python test_dev_replay.py: routine answers are replayed per resident, across restarts."""
import os, tempfile
from types import SimpleNamespace as NS
from dev_replay import ROUTINE, install

def test_replays_per_resident_and_across_runs():
  calls = []
  def fake(name):
    return lambda *a, **k: (calls.append(name), [f"answer {len(calls)}", "debug"])[1]
  ns = {n: fake(n) for n in ROUTINE}
  path = os.path.join(tempfile.mkdtemp(), "r.json")
  tom = NS(scratch=NS(name="Tom", living_area="Stony Brook:Whitaker house:bedroom"))
  maya = NS(scratch=NS(name="Maya", living_area="Stony Brook:Okonkwo house:bedroom"))
  install(ns, path)
  a = ns["run_gpt_prompt_task_decomp"](tom, "brewing coffee", 15)[0]
  assert ns["run_gpt_prompt_task_decomp"](tom, "brewing coffee", 15)[0] == a      # replayed
  assert ns["run_gpt_prompt_task_decomp"](maya, "brewing coffee", 15)[0] != a     # her own routine
  assert ns["run_gpt_prompt_event_triple"]("is reading", tom)[0]                   # persona not first arg
  assert len(calls) == 3
  ns2 = {n: fake(n) for n in ROUTINE}
  install(ns2, path)                                                               # next run
  assert ns2["run_gpt_prompt_task_decomp"](tom, "brewing coffee", 15)[0] == a and len(calls) == 3
  # a fallback default is never kept; a remembered place the resident doesn't know is asked again
  ns2["run_gpt_prompt_wake_up_hour"] = install.__globals__["Replay"](path).wrap(
    "run_gpt_prompt_wake_up_hour", lambda p: (8, [8, "p", {}, [], 8]))
  ns2["run_gpt_prompt_wake_up_hour"](tom); assert '"run_gpt_prompt_wake_up_hour"' not in open(path).read()
  tom.s_mem = NS(tree={"Stony Brook": {"Lake park": {}}})
  r = install.__globals__["Replay"](path)
  sector = r.wrap("run_gpt_prompt_action_sector", lambda act, p, maze: (calls.append(1), ["Hobbs Cafe", "x"])[1])
  sector("drinking coffee", tom, None); sector("drinking coffee", tom, None)
  assert r.hits == 0 and r.misses == 2      # stored "Hobbs Cafe" isn't on his map: never replayed

def test_a_daily_plan_that_fell_back_is_asked_again():
  from persona.prompt_template import gpt_structure as gs
  path = os.path.join(tempfile.mkdtemp(), "r.json")
  r = install.__globals__["Replay"](path)
  maya = NS(scratch=NS(name="Maya", living_area="Stony Brook:Okonkwo house:bedroom"))
  generic = ["read a book from 8:00 am to 12:00 pm"]
  plan = r.wrap("run_gpt_prompt_daily_plan", lambda p, hour: (gs.fell_back("plan?", generic), [generic]))
  assert plan(maya, 7)[0] == generic and gs.FALLBACKS[-1] == "unknown"   # said, not swallowed
  assert r.store == {}                                                    # not kept: asked again tomorrow
  ok = r.wrap("run_gpt_prompt_daily_plan", lambda p, hour: (["work on startup"], []))
  ok(maya, 7); assert ok(maya, 7)[0] == ["work on startup"] and r.hits == 1

if __name__ == "__main__":
  test_replays_per_resident_and_across_runs(); test_a_daily_plan_that_fell_back_is_asked_again(); print("2 passed")
