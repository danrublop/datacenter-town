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

if __name__ == "__main__":
  test_replays_per_resident_and_across_runs(); print("1 passed")
