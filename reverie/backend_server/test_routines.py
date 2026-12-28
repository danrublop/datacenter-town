"""python test_routines.py: Tom and Maya's daily routines share real places at the same hours, so a faked day brings them together."""
import json
import re

from fake_town import BASE, STORAGE, Town, resident
from town_rules import TownRules

PAIR = ("Tom Whitaker", "Maya Okonkwo")
STOP = re.compile(r"(?:^\w+ \w+|,) ([^,]*? (?:at|in|in the) ([A-Z][\w ]+?)) from (\d+)(am|pm) to")
HOME = "tidying up at home"


def stops(text):
  """{hour: (what they do, where)} read off a routine."""
  return {int(hour) % 12 + 12 * (half == "pm"): (act, place) for act, place, hour, half in STOP.findall(text)}


def routine(name):
  with open(f"{STORAGE}/{BASE}/personas/{name}/bootstrap_memory/scratch.json") as f:
    return json.load(f)


def follows_routine(prompt, format=None):
  """A resident who does what its routine says at the hour it says, and stays home the rest of the day."""
  day = stops((re.search(r"Daily plan requirement: (.*)", prompt) or ["", ""])[1])
  hour = re.search(r"-- (\d+):00 (AM|PM)\] Activity: \w+ is$", prompt)
  if format is None and hour:
    at = int(hour[1]) % 12 + 12 * (hour[2] == "PM")
    return "sleeping" if at > 21 else day.get(at, (HOME,))[0]
  going = re.search(r"\n\w+ \w+ is ([^\n]*)\. For [^\n]*, \w+ \w+ should go to the following area: \{$", prompt)
  if format is None and going:
    options = re.findall(r"Area options: \{(.*?)\}", prompt)[-1].split(", ")
    return next((o for o in options if o in going[1]), re.findall(r"lives in \{(.*?)\}", prompt)[-1]) + "}"
  using = re.search(r"Current activity: ([^\n]*)\nObjects available: \{([^\n]*)\}\n[^\n]*:$", prompt.strip())
  if using:
    return next((o for o in using[2].split(", ") if o in using[1]), using[2].split(", ")[0])
  return resident(prompt, format)


def test_routines_share_real_places_while_they_are_open():
  tom, maya = (stops(routine(name)["daily_plan_req"]) for name in PAIR)
  assert {h: place for h, (_, place) in tom.items()} == {h: place for h, (_, place) in maya.items()} and len(tom) >= 4, (tom, maya)
  rules = TownRules.for_maze("stony_brook")
  with open(f"{STORAGE}/{BASE}/personas/{PAIR[0]}/bootstrap_memory/spatial_memory.json") as f:
    known = json.load(f)["Stony Brook"]
  for hour, (_, place) in tom.items():
    a, b = (int(v) for v in rules.places[place].get("hours").replace("always", "0-24").split("-"))
    assert place in known and a <= hour < b, (hour, place)
    for name in PAIR:
      assert re.search(rf"{place} at {(hour - 1) % 12 + 1}{'am' if hour < 12 else 'pm'}", routine(name)["lifestyle"]), (name, place)


def test_they_meet_at_least_four_times_a_day():
  town = Town(follows_routine)
  with town.models():
    rs = town.start()
    rs.start_server(86400 // rs.sec_per_step)
    assert rs.failed is None
  met = [r for r in town.rows("run", "encounters.jsonl") if r["event"] == "start"]
  assert len(met) >= 4, met
  for name, p in rs.personas.items():
    assert sum(minutes for _, minutes in p.scratch.f_daily_schedule) == 1440, name


def test_a_spot_with_a_tree_trunk_on_it_is_never_the_way_to_go():
  with Town().models() as town:
    rs = town.start()
    tom, tree = rs.personas[PAIR[0]], "Stony Brook:Lake park:park:tree"
    for _ in range(20):
      tom.scratch.curr_tile, tom.scratch.act_path_set = rs.personas_tile[tom.name], False
      tom.execute(rs.maze, rs.personas, tree)
      assert tom.scratch.planned_path and tom.scratch.planned_path[-1] in rs.maze.address_tiles[tree]


if __name__ == "__main__":
  tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
  for t in tests:
    t()
  print(f"{len(tests)} passed")
