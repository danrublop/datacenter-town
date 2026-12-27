import json
import os
import tempfile
from pathlib import Path
from unittest import skipUnless
from unittest.mock import patch

from django.test import SimpleTestCase

from translator import dashboard, social_network as social

TOM, MAYA = "Tom", "Maya"


REAL = Path("storage/stg-tom-maya-3d")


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
      "step": 61, "time": "February 13, 2023, 09:10:10", "name": TOM, "scale": 100, "score": 11,
      "category": "very_strong_opposition", "scoring_version": "rubric_v1", "rationale": "Felt strongly against.", "evidence": [],
      "selection": {"memories": []}})

  def test_steps_count_from_the_nearest_logged_time_across_a_clock_jump(self):
    self.minds()
    self.assertEqual([(r["name"], r["step"], r["time"], r["rationale"]) for r in dashboard._mind_rows("run")[2:]],
                     [(TOM, 4640, "February 14, 2023, 14:00:00", ""), (MAYA, 4640, "February 14, 2023, 14:00:00", "")])

  def test_stances_become_scores_in_the_judges_bands(self):
    stances = {-1: (0, "very_strong_opposition"), -.5: (25, "moderate_opposition"), -.12: (44, "slight_opposition"),
               0: (50, "neutral_mixed"), .1: (55, "slight_support"), .5: (75, "moderate_support"), 1: (100, "very_strong_support")}
    self.write("minds/stances.jsonl", *({"time": f"February 13, 2023, 09:1{i}:00", "stance": {TOM: s}} for i, s in enumerate(stances)))
    self.assertEqual([(r["score"], r["category"]) for r in dashboard._mind_rows("run")], list(stances.values()))

  def test_live_and_saved_runs_show_the_mind_and_keep_the_judge(self):
    self.minds()
    for data in self.served():
      self.assertEqual([(r["name"], r["score"]) for r in data["opinions"]], [(TOM, 11), (MAYA, 83), (TOM, 44), (MAYA, 85)])
      self.assertEqual([r["score"] for r in data["judge"]], [35])
      self.assertEqual([n["score"] for n in data["network"]["nodes"]], [44, 85])
      self.assertEqual(data["sim"]["agent"]["evidence"], [])
    self.assertEqual(dashboard.agent_memory("run", TOM)["readings"], [])

  def chat(self, step, time, speakers, minutes):
    return {"step": step, "time": f"February 13, 2023, {time}", "speakers": speakers, "utterances": [], "duration_min": minutes}

  def test_a_chats_change_shows_after_that_chat_and_before_the_next(self):
    self.write("experiment/conversations.jsonl", self.chat(60, "09:10:00", [TOM, MAYA], 5), self.chat(120, "09:20:00", [TOM, MAYA], 2))
    self.write("minds/stances.jsonl", {"time": "February 13, 2023, 09:10:00", "stance": {TOM: -.5}},
               {"time": "February 13, 2023, 09:20:00", "stance": {TOM: 0}})
    self.assertEqual([(r["step"], r["time"], r["score"]) for r in dashboard._mind_rows("run")],
                     [(91, "February 13, 2023, 09:15:10", 25), (133, "February 13, 2023, 09:22:10", 50)])

  def test_overlapping_chats_each_move_only_their_own_speakers(self):
    self.write("experiment/conversations.jsonl", self.chat(60, "09:10:00", [TOM, "Al"], 15), self.chat(90, "09:15:00", [MAYA, "Bo"], 2))
    self.write("minds/stances.jsonl", {"time": "February 13, 2023, 09:10:00", "stance": {TOM: -.5, MAYA: 0}},
               {"time": "February 13, 2023, 09:15:00", "stance": {TOM: -.5, MAYA: .5}})
    self.assertEqual([(r["name"], r["step"], r["score"]) for r in dashboard._mind_rows("run")],
                     [(MAYA, 60, 50), (MAYA, 103, 75), (TOM, 151, 25)])

  def test_evidence_is_the_chats_the_minds_log_names(self):
    self.write("experiment/conversations.jsonl", self.chat(60, "09:10:00", [TOM, MAYA], 5))
    self.write("personas/Tom/bootstrap_memory/associative_memory/nodes.json",
               {"node_2": {"type": "chat", "created": "2023-02-13 09:10:10", "object": MAYA},
                "node_1": {"type": "chat", "created": "2023-02-12 09:10:10", "object": MAYA},
                "node_3": {"type": "chat", "created": "2023-02-13 09:10:10", "object": "Al"},
                "node_4": {"type": "thought", "created": "2023-02-14 00:00:00", "object": MAYA}})
    self.write("minds/Tom/mind_log.jsonl", {"t": "February 13, 2023, 09:10:00", "causes": ["conversation@February 13, 2023, 09:10:00"]},
               {"t": "2023-02-14 00:00:00", "causes": ["reflection:Maya:2023-02-13"]})
    self.write("minds/stances.jsonl", *({"time": t, "stance": {TOM: s, MAYA: s}} for t, s in (
      ("February 13, 2023, 09:10:00", -.5), ("2023-02-14 00:00:00", -.4), ("2023-02-14 00:00:00", -.3), ("2023-02-14 09:00:00", -.3))))
    rows = {n: [(r["score"], r["evidence"]) for r in dashboard._mind_rows("run") if r["name"] == n] for n in (TOM, MAYA)}
    self.assertEqual(rows[TOM], [(25, ["node_2"]), (35, ["node_2"]), (35, [])])
    self.assertEqual([e for _, e in rows[MAYA]], [[], [], []])
    self.assertEqual([(r["evidence"], r["cos"]) for r in dashboard.agent_memory("run", TOM)["readings"]],
                     [(["node_2"], {"node_2": None})] * 2)

  def test_a_nights_change_cites_its_saved_reflection_not_the_chats(self):
    self.write("personas/Tom/bootstrap_memory/associative_memory/nodes.json",
               {"node_1": {"type": "chat", "created": "2023-02-13 09:10:10", "object": MAYA},
                "node_2": {"type": "chat", "created": "2023-02-13 09:10:10", "object": "Al"},
                "node_3": {"type": "thought", "predicate": "reflected on", "created": "2023-02-14 00:00:00", "object": MAYA, "filling": ["node_1"]}})
    self.write("minds/Tom/mind_log.jsonl", {"t": "2023-02-14 00:00:00", "causes": ["reflection:Maya:2023-02-13"]},
               {"t": "2023-02-14 00:00:00", "causes": ["reflection:Al:2023-02-13"]})
    self.write("minds/stances.jsonl", {"time": "2023-02-14 00:00:00", "stance": {TOM: -.4}})
    self.assertEqual([r["evidence"] for r in dashboard._mind_rows("run")], [["node_2", "node_3"]])

  def test_the_network_stops_at_the_step_and_follows_new_stances(self):
    self.minds()
    at = lambda step: [n["score"] for n in social.network_summary("run", [TOM, MAYA], step, dashboard._mind_rows("run"))["nodes"]]
    self.assertEqual([at(60), at(61), at(5000)], [[None, None], [11, 83], [44, 85]])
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


@skipUnless(REAL.exists(), "needs the saved run stg-tom-maya-3d")
class SavedRunMindTests(SimpleTestCase):
  def test_every_reading_whose_log_has_causes_opens_on_saved_memories(self):
    rows = dashboard._mind_rows(REAL.name)
    for name in ("Tom Whitaker", "Maya Okonkwo"):
      nodes = json.loads((REAL / f"personas/{name}/bootstrap_memory/associative_memory/nodes.json").read_text())
      log = [json.loads(x) for x in (REAL / f"minds/{name}/mind_log.jsonl").read_text().splitlines()]
      changed = {dashboard._when(r["t"]) for r in log if r["causes"]}
      mine = [r for r in rows if r["name"] == name]
      self.assertEqual(len([r for r in mine if r["evidence"]]), len(changed))
      self.assertLessEqual({i for r in mine for i in r["evidence"]}, {i for i, n in nodes.items() if n["type"] == "chat"})

  def test_each_chat_is_followed_by_its_own_reading_before_the_next(self):
    rows = dashboard._mind_rows(REAL.name)
    chats = dashboard._read_jsonl(REAL / "experiment/conversations.jsonl")
    for chat, following in zip(chats, chats[1:]):
      end = chat["step"] + chat["duration_min"] * 6
      for name in chat["speakers"]:
        first = next(r for r in rows if r["name"] == name and r["step"] > end)
        self.assertLess(first["step"], following["step"])
        self.assertEqual(first["step"], end + 1)
