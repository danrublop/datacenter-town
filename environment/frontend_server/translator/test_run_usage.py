import json
import os
import tempfile
from pathlib import Path
from unittest import mock

from django.test import SimpleTestCase

from translator import dashboard
from translator import run_usage as usage


class RunUsageTests(SimpleTestCase):
  def setUp(self):
    temp = tempfile.TemporaryDirectory()
    self.addCleanup(temp.cleanup)
    self.addCleanup(os.chdir, os.getcwd())
    os.chdir(temp.name)
    usage._runs.clear()
    self.folder = Path("storage/stg-a/experiment")
    self.folder.mkdir(parents=True)
    Path("storage/stg-a/reverie").mkdir()
    Path("storage/stg-a/reverie/meta.json").write_text(json.dumps({"sec_per_step": 10, "persona_names": ["Tom Whitaker", "Maya Okonkwo"]}))

  def call(self, operation, text="", step=0, tokens=10, run="stg-a", kind="chat", source="step", agent="Tom Whitaker"):
    with open(self.folder / "llm_calls.jsonl", "a") as f:
      f.write(json.dumps({"kind": kind, "run": run, "agent": agent, "source": source, "operation": operation, "step": step,
                          "request": {"messages": [{"role": "user", "content": text}]}, "usage": {"input_tokens": tokens, "seconds": 1}}) + "\n")

  def cells(self):
    reply = json.loads(usage.run_usage(None, "stg-a").content)
    return {(agent, group, hour): tokens for agent, group, _, hour, _, tokens, _, _ in reply["cells"]}

  def test_calls_are_split_by_who_what_and_hour(self):
    self.call("run_gpt_generate_iterative_chat_utt", "Here is a brief description of Maya Okonkwo.", step=400)
    self.call("desk", "Choose what to do next.", source="desk")
    self.call("run_gpt_prompt_datacenter_stance", source="opinion_probe")
    self.call("point_judge", source="point_judge", agent="Maya Okonkwo")
    self.call("embedding", kind="embedding", agent=None)
    self.call("desk", "Choose what to do next.", run="stg-parent")
    self.assertEqual(self.cells(), {("Maya Okonkwo", "talk", 1): 10, ("Tom Whitaker", "choice", 0): 10,
                                    ("Tom Whitaker", "judge", 0): 10, ("Maya Okonkwo", "judge", 0): 10, (None, "embed", 0): 10})

  def test_a_run_brings_its_own_people_and_clock(self):
    self.call("run_gpt_prompt_event_poignancy", step=400)
    reply = json.loads(usage.run_usage(None, "stg-a").content)
    self.assertEqual((reply["people"], reply["clock"]["step"]), (["Tom Whitaker", "Maya Okonkwo"], 720))

  def test_a_run_whose_folder_is_gone_is_read_from_the_log(self):
    row = {"sim": "stg-gone", "persona": "Tom Whitaker", "model": "m", "step": 0, "in": 3, "out": 2, "secs": 1}
    with mock.patch.object(usage, "_read_jsonl", return_value=[row]):
      reply = json.loads(usage.run_usage(None, "stg-gone").content)
    self.assertEqual((reply["people"], reply["split"], len(reply["cells"])), (["Tom Whitaker"], False, 1))
    with mock.patch.object(usage, "_read_jsonl", return_value=[]):
      self.assertEqual(usage.run_usage(None, "stg-gone").status_code, 404)

  def test_a_growing_log_is_added_once(self):
    self.call("run_gpt_prompt_event_poignancy")
    self.cells()
    self.call("run_gpt_prompt_event_poignancy", tokens=5)
    self.assertEqual(self.cells(), {("Tom Whitaker", "daily", 0): 15})
    self.assertEqual(self.cells(), {("Tom Whitaker", "daily", 0): 15})

  def test_scoring_after_the_run_is_counted_and_real_counts_beat_an_estimate(self):
    def write(path, tokens, **more):
      path.parent.mkdir(parents=True, exist_ok=True)
      path.write_text(json.dumps({"name": "Tom Whitaker", "step": 0, "model": "haiku", "in": tokens, "out": 2, "secs": 1, **more}) + "\n")
    write(Path(dashboard.DASH_DIR, "judge_calls/stg-a.jsonl"), 7, estimated=True)
    self.assertEqual(self.cells(), {("Tom Whitaker", "judge", 0): 9})
    write(self.folder / "judge_calls.jsonl", 20)
    self.assertEqual(self.cells(), {("Tom Whitaker", "judge", 0): 22})

  def test_every_hour_model_and_purpose_adds_up_and_estimates_stay_apart(self):
    (self.folder / "judge_calls.jsonl").write_text(json.dumps({"name": "Tom Whitaker", "step": 0, "model": "claude-haiku", "in": 20, "out": 2, "secs": 1, "estimated": True}) + "\n")
    offline = self.folder / "opinions_offline.jsonl"
    offline.write_text("{}\n")
    os.utime(offline, (7300, 7300))
    run = dashboard._UsageTotals()
    call = {"ts": 5.0, "model": "qwen", "in": 10, "out": 1, "cost": 0, "secs": 2, "source": "step", "step": 0, "persona": "Tom Whitaker"}
    for more in ({}, {"ok": False}, {"kind": "embedding"}, {"ts": 3700.0}):
      run.add({**call, **more})
    row = dashboard._run_summary("stg-a", run, dashboard.judge_rows("stg-a"))
    self.assertCountEqual(row["cells"], [
      [0, "qwen", "step", False, 4, 20, 2, 2, 1], [0, "qwen", "embedding", False, 2, 10, 1, 1, 0],
      [3600, "qwen", "step", False, 2, 10, 1, 1, 0], [7200, "claude-haiku", "opinion_probe", True, 1, 20, 2, 1, 0]])
    self.assertEqual((row["saved"], row["agents"], len(run.cells)), (True, 1, 3))
    self.assertFalse(dashboard._run_summary("stg-gone", run, [])["saved"])
