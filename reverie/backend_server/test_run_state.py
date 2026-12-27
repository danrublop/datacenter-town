"""python test_run_state.py: saves are whole or absent, and a run that goes on from a save has nothing written after it. All models are faked."""
import json
import os

import reverie
import run_state
import whisper_plan
from fake_town import Town

TOM, MAYA = "Tom Whitaker", "Maya Okonkwo"
LOGS = ("encounters.jsonl", "rule_breaks.jsonl", "minds/stances.jsonl", "minds/news.jsonl",
        *(f"experiment/{n}.jsonl" for n in ("conversations", "opinions", "events", "outcomes", "agent_snapshots", "cognition", "llm_calls", "whisper_mentions")),
        *(f"minds/{who}/{n}.jsonl" for who in (TOM, MAYA) for n in ("desk", "turns", "graph_log", "mind_log")))
OWN = ("reverie/meta.json", "reverie/saved.json", "experiment/run_manifest.json", "experiment/whispers.jsonl")


def tree(folder):
  out = {}
  for name in run_state._files(folder):
    with open(f"{folder}/{name}", "rb") as f:
      out[name] = f.read()
  return out


def write_everywhere(folder, word):
  for name in LOGS:
    os.makedirs(os.path.dirname(f"{folder}/{name}"), exist_ok=True)
    with open(f"{folder}/{name}", "a") as f:
      f.write(json.dumps({"name": word, "time": word, "text": word}) + "\n")
  os.makedirs(f"{folder}/minds/{TOM}/notes/diary", exist_ok=True)
  for name in ("plans", "diary/day", f"diary/{word}"):
    with open(f"{folder}/minds/{TOM}/notes/{name}.md", "a") as f:
      f.write(word)


def test_going_on_from_a_crashed_run_starts_at_its_last_save():
  town = Town(at="February 13, 2023, 08:00:00")
  with town.models():
    rs, run = town.start(), town.path("run")
    rs.start_server(3)
    write_everywhere(run, "before")
    rs.save()
    saved = tree(run)
    whisper_plan.append(rs.whispers.path, [{"op": "add", "id": "w", "text": "The vote is on Friday.", "targets": [TOM], "at": None}])
    write_everywhere(run, "after")
    with open(f"{run}/experiment/later.jsonl", "w") as f:
      f.write("{}\n")
    rs.start_server(3)
    assert whisper_plan.summarize(whisper_plan.read(rs.whispers.path))[0]["status"] == "sent"
    assert set(tree(run)) > set(saved)
    child = town.start("run", "child")
    now = tree(town.path("child"))
    assert set(now) ^ set(saved) == {"experiment/whispers.jsonl"}, set(now) ^ set(saved)
    trace, cut = saved.pop("experiment/cognition.jsonl"), now["experiment/cognition.jsonl"]
    assert trace.startswith(cut) and [json.loads(line)["phase"] for line in trace[len(cut):].splitlines()] == ["checkpoint"]
    differ = [n for n in saved if n not in OWN and now[n] != saved[n]]
    assert not differ, differ
    assert whisper_plan.summarize(child.whispers.whispers() and whisper_plan.read(child.whispers.path))[0]["status"] == "scheduled"
    assert child.step == 3 and child.personas[TOM].scratch.curr_time == rs.personas[TOM].scratch.curr_time.replace(second=20)
    child.start_server(2)
    child.save()
    assert sorted(os.listdir(town.path("child", "experiment", "checkpoints"))) == ["step_00000003", "step_00000005"]
    assert os.path.exists(town.path("child", "experiment", "checkpoints", "step_00000005", "minds", TOM, "identity.json"))


def test_a_run_that_never_saved_goes_on_from_its_start():
  town = Town(at="February 13, 2023, 08:00:00")
  with town.models():
    town.start().start_server(2)
    write_everywhere(town.path("run"), "after")
    child = town.start("run", "child")
    left = tree(town.path("child"))
    assert child.step == 0 and not [n for n in left if n in LOGS or "/notes/" in n or n.startswith("movement/") or n == "environment/1.json"], left.keys()


def test_a_save_that_fails_or_stops_halfway_is_never_mixed():
  town = Town(at="February 13, 2023, 08:00:00")
  with town.models():
    rs, run = town.start(), town.path("run")
    rs.start_server(2)
    rs.save()
    rs.start_server(2)
    maya, rs.personas[MAYA].save = rs.personas[MAYA].save, None
    try:
      rs.save()
      raise AssertionError("the save should have failed")
    except TypeError:
      rs.personas[MAYA].save = maya
    assert town.start("run", "from_failed").step == 2

    real, moved = os.replace, []

    def crash(src, dst):
      if "/saving/" in str(src):
        moved.append(dst)
        if len(moved) > 3:
          raise KeyboardInterrupt
      real(src, dst)
    os.replace = crash
    try:
      rs.save()
      raise AssertionError("the save should have been interrupted")
    except KeyboardInterrupt:
      pass
    finally:
      os.replace = real
    assert os.path.isdir(f"{run}/saving")
    child = town.start("run", "from_half")
    steps = {p.scratch.curr_time for p in child.personas.values()}
    assert child.step == 4 and len(steps) == 1 and not os.path.exists(town.path("from_half", "saving"))


def test_notes_are_only_written_inside_the_runs_notes():
  town = Town()
  with town.models():
    town.start()
    path = town.path("run", "reverie", "saved.json")
    for name in ("minds/Tom/notes/../../../../out.md", "minds/../../notes/x.md", "/tmp/clean2/out.md", "reverie/meta.json"):
      with open(path, "w") as f:
        json.dump({"logs": {}, "notes": {name: "x"}}, f)
      try:
        run_state.rewind(town.path("run"))
        raise AssertionError(name)
      except ValueError:
        pass


def test_a_checkpoint_has_no_vectors_and_a_run_can_go_on_from_it():
  town = Town()
  with town.models():
    rs = town.start()
    rs.start_server(3)
    rs.save()
    saved = tree(town.path("run"))
    rs.start_server(3)
    rs.save()
    checkpoint = tree(town.path("run", "experiment", "checkpoints", "step_00000003"))
    assert not [n for n in checkpoint if n.endswith(("embeddings.json", ".npz"))]
    child = reverie.ReverieServer("run", "child", {}, None, 3)
    now = tree(town.path("child"))
    assert child.step == 3 and not [n for n in saved if n not in OWN + ("experiment/cognition.jsonl",) and not n.endswith(("embeddings.json", ".npz")) and now[n] != saved[n]]
    for name, p in child.personas.items():
      assert all(n.embedding_key in p.a_mem.embeddings for n in p.a_mem.id_to_node.values())
      assert all(n["vec"] for n in child.minds().graphs[name].nodes.values() if n["kind"] == "memory")
    child.start_server(1)
    assert child.failed is None


def test_only_steps_that_recalled_something_log_a_recall():
  town = Town()
  with town.models():
    town.start().start_server(10)
    phases = [(r["phase"], bool(r["outputs"].get("retrieved"))) for r in town.rows("run", "experiment", "cognition.jsonl") if r["phase"] in ("perceive", "retrieve")]
    assert ("retrieve", True) in phases and ("retrieve", False) not in phases and len(phases) > 20


def test_what_was_going_on_is_remembered():
  town = Town(at="February 13, 2023, 08:00:00")
  with town.models():
    rs = town.start()
    rs.start_server(1)
    rs.encounter_log.active[(MAYA, TOM)] = {"since": "8", "place": "Lake park", "talked": True}
    rs.rule_log.active[TOM] = {("closed", "Library"): {"rule": "closed", "place": "Library", "detail": "x"}}
    rs.personas[TOM].scratch.desk_go, rs.personas[TOM].scratch.desk_free_at = "Lake park", rs.curr_time
    rs.save()
    child = town.start("run", "child")
    assert child.encounter_log.active == rs.encounter_log.active and child.rule_log.active == rs.rule_log.active
    was = child.personas[TOM].scratch
    assert (was.desk_go, was.desk_free_at) == ("Lake park", rs.curr_time)


if __name__ == "__main__":
  tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
  for t in tests:
    t()
  print(f"{len(tests)} passed")
