"""python test_opinion_probe_offline.py: a reading at t never sees a memory created after t,
and offline rows have log_opinions' shape plus "scorer"."""
import json, os, tempfile
from datetime import datetime
from types import SimpleNamespace as NS

import opinion_probe
import opinion_probe_offline as off

T = datetime(2023, 2, 14, 12)

def node(i, created, text):
  return NS(node_id=f"node_{i}", created=created, embedding_key=text)

def persona():
  past = node(1, datetime(2023, 2, 14, 11), "Tom says the datacenter will ruin the lake")
  future = node(2, datetime(2023, 2, 14, 13), "FUTURE Tom now backs the datacenter")
  chats = [NS(created=datetime(2023, 2, 14, 13), filling=[["Tom", "FUTURE I support it"]]),
           NS(created=datetime(2023, 2, 14, 10), filling=[["Tom", "I am against it"]])]
  return NS(scratch=NS(name="Tom", age=60, curr_time=datetime(2023, 2, 16), act_description="x",
                       f_daily_schedule=[["sleeping", 1440]]),
            a_mem=NS(seq_event=[future, past], seq_thought=[], seq_chat=chats))

def test_time_filter_and_row_shape():
  seen = []
  opinion_probe.embed = lambda text: [1.0]
  opinion_probe.cos_sim = lambda a, b: 0.9
  opinion_probe.extract_relevance = lambda p, nodes, q: {n.node_id: 0.9 for n in nodes}
  opinion_probe.run_gpt_prompt_datacenter_stance = lambda p, statements, with_metadata: (
    seen.append(statements) or [{"score": 30, "rationale": "r", "withheld": None,
                                 "category": "moderate_opposition", "conditions": []}])
  p = persona()
  reading = opinion_probe.probe(off.as_of(p, T, asleep=False), with_metadata=True)
  assert reading["evidence"] == ["node_1"], reading["evidence"]
  assert "FUTURE" not in seen[0] and "lake" in seen[0] and "against it" in seen[0]
  assert p.a_mem.seq_event[0].node_id == "node_2" and p.scratch.curr_time.day == 16
  assert opinion_probe.probe(off.as_of(p, T, asleep=True), with_metadata=True)["withheld"] == "asleep_daytime"
  assert off.asleep_in_hour(["sleeping", "sleeping"]) and not off.asleep_in_hour(["sleeping", "eating"])
  assert not off.asleep_in_hour([])

  sim = tempfile.mkdtemp()
  os.makedirs(f"{sim}/reverie"); os.makedirs(f"{sim}/experiment")
  json.dump({"curr_time": "February 14, 2023, 12:00:00", "sec_per_step": 10,
             "persona_names": ["Tom"]}, open(f"{sim}/reverie/meta.json", "w"))
  json.dump({"start_time": "February 14, 2023, 11:00:00", "start_step": 0, "run_env": "staging"},
            open(f"{sim}/experiment/run_manifest.json", "w"))
  open(f"{sim}/experiment/agent_snapshots.jsonl", "w").close()
  import persona.persona as pp
  pp.Persona = lambda name, folder: persona()
  real_request, off.claude_request = off.claude_request, lambda model: None
  off.main([sim])
  row = json.loads(open(f"{sim}/experiment/opinions_offline.jsonl").readline())
  insim = {"step", "time", "name", "scale", "model", "run_env"} | set(reading)
  assert set(row) == insim | {"scorer"}, set(row) ^ (insim | {"scorer"})
  off.CALLS.clear()
  off.JOB.row = {"name": "Tom", "step": 360}
  off.subprocess.run = lambda *a, **k: NS(stdout=json.dumps({"result": "{}", "modelUsage": {"haiku-x": {}}, "usage": {
    "input_tokens": 2, "cache_creation_input_tokens": 3, "cache_read_input_tokens": 4, "output_tokens": 5}}))
  real_request("haiku")("prompt")
  assert {k: off.CALLS[0][k] for k in ("name", "step", "model", "in", "out")} == {"name": "Tom", "step": 360, "model": "haiku-x", "in": 9, "out": 5}
  assert row["step"] == 360 and row["time"] == "February 14, 2023, 12:00:00"

if __name__ == "__main__":
  test_time_filter_and_row_shape()
  print("ok")
