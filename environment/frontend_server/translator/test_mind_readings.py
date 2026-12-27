import json
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

from django.test import SimpleTestCase

from translator import dashboard, social_network as social

TOM, MAYA = "Tom", "Maya"


class MindReadingTests(SimpleTestCase):
  def setUp(self):
    temp = tempfile.TemporaryDirectory()
    self.addCleanup(temp.cleanup)
    self.addCleanup(os.chdir, os.getcwd())
    os.chdir(temp.name)
    dashboard._jsonl_cache.clear()
    dashboard._nodes_cache.clear()
    social._cache.clear()
    self.write("reverie/meta.json", {"step": 5000, "curr_time": "February 14, 2023, 15:00:00", "sec_per_step": 10,
                                     "persona_names": [TOM, MAYA]})
    self.write("experiment/conversations.jsonl",
               {"step": 60, "time": "February 13, 2023, 09:10:00", "speakers": [TOM, MAYA], "utterances": [[TOM, "Hi"], [MAYA, "Hi"]]})
    self.write("experiment/opinions.jsonl",
               {"step": 100, "time": "February 13, 2023, 09:16:40", "name": TOM, "scale": 100, "score": 35,
                "category": "moderate_opposition", "scoring_version": "rubric_v1", "evidence": ["node_1"]})
    self.write("personas/Tom/bootstrap_memory/associative_memory/nodes.json",
               {"node_1": {"node_count": 1, "type": "event", "created": "2023-02-13 09:00:00", "description": "x"}})

  def write(self, name, *rows):
    path = Path("storage/run") / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))

  def minds(self):
    self.write("minds/stances.jsonl",
               {"time": "February 13, 2023, 09:10:00", "stance": {TOM: -.7741, MAYA: .6535}, "reading": {TOM: {"felt": "strongly against"}}},
               {"time": "2023-02-14 14:00:00", "stance": {TOM: -.12, MAYA: .7038}})

  def served(self):
    Path("temp_storage/dashboard").mkdir(parents=True, exist_ok=True)
    Path("temp_storage/dashboard/state.json").write_text(json.dumps(
      {"step": 5000, "sim_code": "run", "persona_order": [TOM, MAYA], "pid": os.getpid(), "status": "idle",
       "personas": {n: {"name": n} for n in (TOM, MAYA)}}))
    with patch.object(dashboard, "_run_env", return_value="staging"):
      return [self.client.get(url + "?agent=Tom").json() for url in ("/dashboard/state/", "/dashboard/run/run/")]

  def test_a_row_has_the_shape_of_a_judge_reading(self):
    self.minds()
    self.assertEqual(dashboard._mind_rows("run")[0], {
      "step": 60, "time": "February 13, 2023, 09:10:00", "name": TOM, "scale": 100, "score": 11,
      "category": "very_strong_opposition", "scoring_version": "rubric_v1", "rationale": "Felt strongly against.", "evidence": []})

  def test_steps_count_from_the_nearest_logged_time_across_a_clock_jump(self):
    self.minds()
    self.assertEqual([(r["name"], r["step"], r["time"], r["rationale"]) for r in dashboard._mind_rows("run")[2:]],
                     [(TOM, 4640, "February 14, 2023, 14:00:00", ""), (MAYA, 4640, "February 14, 2023, 14:00:00", "")])

  def test_stances_become_scores_in_the_judges_bands(self):
    stances = {-1: (0, "very_strong_opposition"), -.5: (25, "moderate_opposition"), -.12: (44, "slight_opposition"),
               0: (50, "neutral_mixed"), .1: (55, "slight_support"), .5: (75, "moderate_support"), 1: (100, "very_strong_support")}
    self.write("minds/stances.jsonl", *({"time": "February 13, 2023, 09:10:00", "stance": {TOM: s}} for s in stances))
    self.assertEqual([(r["score"], r["category"]) for r in dashboard._mind_rows("run")], list(stances.values()))

  def test_live_and_saved_runs_show_the_mind_and_keep_the_judge(self):
    self.minds()
    for data in self.served():
      self.assertEqual([(r["name"], r["score"]) for r in data["opinions"]], [(TOM, 11), (MAYA, 83), (TOM, 44), (MAYA, 85)])
      self.assertEqual([r["score"] for r in data["judge"]], [35])
      self.assertEqual([n["score"] for n in data["network"]["nodes"]], [44, 85])
      self.assertEqual(data["sim"]["agent"]["evidence"], [])
    self.assertEqual(dashboard.agent_memory("run", TOM)["readings"], [])

  def test_the_network_stops_at_the_step_and_follows_new_stances(self):
    self.minds()
    at = lambda step: [n["score"] for n in social.network_summary("run", [TOM, MAYA], step, dashboard._mind_rows("run"))["nodes"]]
    self.assertEqual([at(59), at(60), at(5000)], [[None, None], [11, 83], [44, 85]])
    with open("storage/run/minds/stances.jsonl", "a") as f:
      f.write(json.dumps({"time": "2023-02-14 14:00:00", "stance": {TOM: 0}}) + "\n")
    self.assertEqual(at(5000), [50, 85])

  def test_a_run_without_minds_still_shows_the_judge(self):
    for data in self.served():
      self.assertEqual([(r["name"], r["score"]) for r in data["opinions"]], [(TOM, 35)])
      self.assertEqual(data["judge"], data["opinions"])
      self.assertEqual([n["score"] for n in data["network"]["nodes"]], [35, None])
      self.assertEqual([e["id"] for e in data["sim"]["agent"]["evidence"]], ["node_1"])
    self.assertEqual([r["step"] for r in dashboard.agent_memory("run", TOM)["readings"]], [100])
