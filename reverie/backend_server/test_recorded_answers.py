"""python test_recorded_answers.py: real qwen3:8b answers from the Dec 27 trial go through the whole prompt functions, and none falls back."""
import datetime
import json
import os
from collections import Counter

from fake_town import Town
from persona.prompt_template import gpt_structure
from persona.prompt_template import run_gpt_prompt as prompts

HERE = os.path.dirname(os.path.abspath(__file__))
HOURS = [f"{h:02d}:00 AM" for h in range(12)] + ["12:00 PM"] + [f"{h:02d}:00 PM" for h in range(1, 12)]


def recorded(name):
  with open(os.path.join(HERE, "fixtures", name), encoding="utf-8") as f:
    return json.load(f)


def at(hour):
  return datetime.datetime(2022, 10, 31) + datetime.timedelta(hours=hour)


def replay(rs, row):
  """The prompt function's result for one recorded prompt."""
  person, args, offered = rs.personas[row["agent"]], row["args"], row.get("options")
  person.scratch.curr_time, person.scratch.curr_tile = rs.curr_time, rs.personas_tile[person.name]
  person.scratch.f_daily_schedule_hourly_org = [["sleeping", 1440]]
  remembers = person.s_mem
  if row["op"] == "event_triple":
    return prompts.run_gpt_prompt_event_triple(*args, person)[0]
  if row["op"] == "act_obj_event_triple":
    return prompts.run_gpt_prompt_act_obj_event_triple(*args, person)[0]
  if row["op"] == "action_sector":
    remembers.get_str_accessible_sectors = lambda world: offered
    remembers.get_str_accessible_sector_arenas = lambda sector: "living room, bedroom"
    return prompts.run_gpt_prompt_action_sector(*args, person, rs.maze)[0]
  if row["op"] == "action_arena":
    remembers.get_str_accessible_sector_arenas = lambda sector: offered
    return prompts.run_gpt_prompt_action_arena(args[0], person, rs.maze, "Stony Brook", args[1])[0]
  if row["op"] == "action_game_object":
    remembers.get_str_accessible_arena_game_objects = lambda arena: offered
    return prompts.run_gpt_prompt_action_game_object(*args, person, rs.maze, "")[0]
  if row["op"] == "generate_hourly_schedule":
    return prompts.run_gpt_prompt_generate_hourly_schedule(person, *args, [], HOURS)[0]
  if row["op"] == "task_decomp":
    return prompts.run_gpt_prompt_task_decomp(person, *args)[0]
  main, cut, start, end, act, minutes = args
  return prompts.run_gpt_prompt_new_decomp_schedule(person, main, cut, at(start), at(end), act, minutes)[0]


def usable(row, result):
  """Whether a result is what the answer said, in the shape the planner needs."""
  if row["op"].endswith("event_triple"):
    subject = row["agent"] if row["op"] == "event_triple" else row["args"][0]
    return len(result) == 3 and result[0] == subject and result[1].lower() != subject.lower() and all(result)
  if "options" in row:
    return result in row["options"].split(", ")
  if row["op"] == "task_decomp":
    return sum(minutes for _, minutes in result) == row["args"][1] and (len(result) > 1 or row["args"][1] < 30)
  if row["op"] == "new_decomp_schedule":
    return sum(minutes for _, minutes in result) == (row["args"][3] - row["args"][2]) * 60
  return bool(result)


def test_no_recorded_answer_falls_back():
  answers = []
  town = Town(lambda prompt, format=None: answers.pop(0) if answers else "")
  customs, prompts.open_to = prompts.open_to, lambda *_: lambda place: True
  fell, wrong, rows = Counter(), [], recorded("trial_answers.json")
  with town.models():
    rs = town.start()
    for row in rows:
      answers[:] = row["answers"]
      gpt_structure.FALLBACKS.clear()
      result = replay(rs, row)
      if gpt_structure.FALLBACKS:
        fell[row["op"]] += 1
      elif not usable(row, result):
        wrong.append((row["seq"], row["op"], result))
  prompts.open_to = customs
  asked = Counter(row["op"] for row in rows)
  assert not fell, "real answers that fell back: " + ", ".join(f"{op} {n} of {asked[op]}" for op, n in fell.items())
  assert not wrong, f"{len(wrong)} real answers misread: {wrong[:8]}"


def test_a_triple_nobody_could_read_says_idle():
  with Town(lambda prompt, format=None: "no idea").models() as town:
    tom = town.start().personas["Tom Whitaker"]
    assert prompts.run_gpt_prompt_event_triple("sipping coffee", tom)[0] == ("Tom Whitaker", "is", "idle")
    assert prompts.run_gpt_prompt_act_obj_event_triple("desk", "covered in paper", tom)[0] == ("desk", "is", "idle")


def test_an_object_that_is_not_there_is_a_logged_fallback():
  with Town(lambda prompt, format=None: "None of the objects are relevant.").models() as town:
    rs = town.start()
    gpt_structure.FALLBACKS.clear()
    home = "Stony Brook:Whitaker house:bedroom"
    tom = rs.personas["Tom Whitaker"]
    used = prompts.run_gpt_prompt_action_game_object("reflecting", tom, rs.maze, home)[0]
    assert used in tom.s_mem.get_str_accessible_arena_game_objects(home).split(", ")
    assert gpt_structure.FALLBACKS == ["run_gpt_prompt_action_game_object"]


if __name__ == "__main__":
  tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
  for t in tests:
    t()
  print(f"{len(tests)} passed")
