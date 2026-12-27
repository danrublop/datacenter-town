"""python test_failures.py: a call that fails three times takes the run back to the start of the step, saves and stops it. All models are faked."""
import json
import os

import run_state
from fake_town import Town, resident

SAID = "the noise worries me"
OWN = ("cognition.jsonl", "llm_calls.jsonl", "run_manifest.json", "checkpoint.json")


def with_points(prompt, format=None):
  if format and "points" in format["properties"]:
    speaker = format["properties"]["points"]["items"]["properties"]["speaker"]["enum"][0]
    return json.dumps({"points": [{"speaker": speaker, "line": SAID, "point": "the noise is a worry", "topic": "noise_property", "side": "against"}], "i_said": []})
  return resident(prompt, format)


def state(town, run):
  folder = town.path(run)
  out = {}
  for name in run_state._files(folder):
    if os.path.basename(name) not in OWN and "saved.json" not in name:
      with open(f"{folder}/{name}", "rb") as f:
        out[name] = f.read()
  return out


def stops(broken, at_step=0, answer=with_points, judge=None, **kw):
  """A run whose calls matching broken(prompt) fail from at_step on stops there, saved exactly like one that was only run that far."""
  tried, now = [], [0]

  def failing(prompt, format=None):
    if now[0] is None or now[0].step >= at_step and broken(prompt, format):
      tried.append(prompt)
      raise TimeoutError("model down")
    return answer(prompt, format)
  town, good = Town(failing, judge, **kw), Town(answer, **kw)
  with good.models():
    reference = good.start()
    reference.start_server(at_step)
    reference.save()
  with town.models():
    now[0] = rs = town.start()
    rs.start_server(at_step + 5)
    assert rs.failed and rs.step == at_step, (rs.failed, rs.step)
    want, got = state(good, "run"), state(town, "run")
    assert set(want) == set(got), set(want) ^ set(got)
    differ = [n for n in want if want[n] != got[n]]
    assert not differ, differ
  town.answer = answer
  town.judge = good.judge
  with town.models():
    again = town.start("run", "again")
    again.start_server(5)
    assert not again.failed and again.step == at_step + 5 and town.rows("again", "experiment", "conversations.jsonl")
  return tried, rs.failed


def test_a_failed_chat_turn_stops_the_run():
  tried, why = stops(lambda prompt, format: "## Your turn" in prompt and "Output format" in prompt)
  assert len(tried) == 3 and "line to" in why


def test_a_failed_review_stops_the_run():
  tried, why = stops(lambda prompt, format: format and "my_reasons" in format["properties"])
  assert len(tried) == 3 and "review of a talk" in why


def test_an_unreadable_review_stops_the_run():
  answer = lambda prompt, format=None: "I'd rather not." if format and "trust" in format["properties"] else with_points(prompt, format)
  town = Town(answer)
  with town.models():
    rs = town.start()
    rs.start_server(2)
    assert rs.step == 0 and "trust in" in rs.failed and not os.path.exists(town.path("run", "experiment", "conversations.jsonl"))


def test_a_failed_judge_call_stops_the_run():
  asked = []

  def down(prompt, schema):
    asked.append(prompt)
    raise TimeoutError("claude")
  _, why = stops(lambda *_: False, judge=down)
  assert len(asked) == 3 and "judge" in why


def test_a_failed_night_stops_the_run():
  tried, why = stops(lambda prompt, format: "What do you want to say or ask next time?" in prompt, at_step=90, sec_per_step=600)
  assert len(tried) == 3 and "Tom Whitaker" in why


def test_the_server_ends_and_leaves_later_commands_undone():
  def down(prompt, format=None):
    if "## Your turn" in prompt:
      raise TimeoutError("model down")
    return resident(prompt, format)
  town = Town(down)
  with town.models():
    rs = town.start()
    rs.open_server(["run 5", "run 5", "fin"])
    with open(f"{town.folder}/RESULT_FILE") as f:
      results = [json.loads(line) for line in f]
    assert [(r["cmd"], r["ok"]) for r in results] == [("run 5", False)] and "saved as it was before this step" in results[0]["output"]
    assert rs.failed and town.start("run", "again").step == 0


if __name__ == "__main__":
  tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
  for t in tests:
    t()
  print(f"{len(tests)} passed")
