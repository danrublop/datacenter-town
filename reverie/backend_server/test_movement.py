"""python test_movement.py: residents walk only where they chose, by what the trial's residents really answered."""
import datetime
import json
import os

import fake_town
from fake_town import Town
from mind.desk import parse
from persona.cognitive_modules import plan
from persona.prompt_template import run_gpt_prompt as prompts

TOM, MAYA = "Tom Whitaker", "Maya Okonkwo"
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "trial2.json"), encoding="utf-8") as f:
  TRIAL_2 = json.load(f)
KNOWN = "Town square, Whitaker house, Okonkwo house, Rahman house, Emma Clark Library, Lake park"


def resident(town, name, *when):
  rs = town.start()
  rs.minds()
  person = rs.personas[name]
  person.scratch.curr_time, person.scratch.curr_tile = datetime.datetime(2023, 2, *when), rs.personas_tile[name]
  return rs, person


def test_going_to_and_talking_to_name_the_place_and_the_person():
  for said, means in (("go to Lake park", ("go", "Lake park")), ("go to Brooks Supply", ("go", "Brooks Supply")), ("go to Town square", ("go", "Town square")),
                      ("go to Rahman house", ("go", "Rahman house")), ("go Lake park", ("go", "Lake park")), ("go to the Town square", ("go", "Town square")),
                      ("go to the town councilor's office", ("go", "town councilor's office")), ("go Seawolf Cafe (open 07-18)", ("go", "Seawolf Cafe")),
                      ("talk to Maya Okonkwo", ("talk", "Maya Okonkwo")), ("talk with Maya", ("talk", "Maya")), ("continue", ("continue", ""))):
    assert parse(said) == means, (said, parse(said))


def test_only_open_places_and_the_own_home_are_chosen_for_an_activity():
  offered = []

  def answer(prompt, format=None):
    offered.append(prompt.rsplit("Area options: {", 1)[1].split("}")[0].split(", "))
    return "Rahman house}"
  with Town(answer).models() as town:
    rs, tom = resident(town, TOM, 13, 21, 22)
    tom.s_mem.get_str_accessible_sectors = lambda world: KNOWN
    tom.s_mem.get_str_accessible_sector_arenas = lambda sector: "living room"
    assert prompts.run_gpt_prompt_action_sector("walking home (planning his next steps)", tom, rs.maze)[0] == "Whitaker house"
    tom.scratch.curr_time = datetime.datetime(2023, 2, 13, 10)
    prompts.run_gpt_prompt_action_sector("reading", tom, rs.maze)
  assert offered[0] == ["Town square", "Whitaker house", "Lake park"], offered[0]
  assert offered[-1] == ["Town square", "Whitaker house", "Emma Clark Library", "Lake park"], offered[-1]


def test_a_go_chosen_at_midnight_waits_until_waking():
  with Town().models() as town:
    _, tom = resident(town, TOM, 14, 0)
    tom.scratch.f_daily_schedule = [["sleeping", 360], ["waking up", 60], ["resting", 1020]]
    tom.scratch.act_description, tom.scratch.act_event = "walking home (planning to talk to his neighbors)", (TOM, "is", "walking home")
    tom.scratch.desk_go, went = "Lake park", []
    real, plan._go_react = plan._go_react, lambda person, place, *_: went.append(place)
    try:
      plan.desk_go(tom)
      assert went == [] and tom.scratch.desk_go == "Lake park"
      tom.scratch.curr_time = datetime.datetime(2023, 2, 14, 6)
      plan.desk_go(tom)
      assert went == ["Lake park"] and tom.scratch.desk_go is None
    finally:
      plan._go_react = real


def goes(tom, place, *when):
  """Where Tom walks at each (day, hour, minute), and for how long, after choosing `place` at his desk."""
  went, real = [], plan._go_react
  tom.scratch.f_daily_schedule, tom.scratch.desk_go = [["sleeping", 360], ["resting", 1080]], place
  tom.scratch.act_description, tom.scratch.act_event = "resting", (TOM, "is", "resting")
  plan._go_react = lambda person, there, minutes=30: went.append((there, f"{person.scratch.curr_time:%d %H:%M}", minutes))
  try:
    for day, hour, minute in when:
      tom.scratch.curr_time = datetime.datetime(2023, 2, day, hour, minute)
      plan.desk_go(tom)
  finally:
    plan._go_react = real
  return went


def test_a_place_chosen_before_it_opens_is_walked_to_once_it_is_open():
  library = TRIAL_2["day"]["go"]
  with Town().models() as town:
    _, tom = resident(town, TOM, 14, 6)
    assert library == "Emma Clark Library"
    assert goes(tom, library, (14, 6, 0), (14, 8, 59), (14, 9, 0), (14, 9, 1)) == [(library, "14 09:00", 30)]
    assert goes(tom, library, (14, 19, 45)) == [(library, "14 19:45", 15)]
    assert goes(tom, library, (14, 20, 5), (15, 9, 0)) == []
    assert goes(tom, "Lake park", (14, 6, 0)) == [("Lake park", "14 06:00", 30)]
    assert goes(tom, "Whitaker house", (14, 6, 0)) == [("Whitaker house", "14 06:00", 30)]
    assert goes(tom, "Okonkwo house", (14, 7, 0)) == [("Okonkwo house", "14 07:00", 30)]


def test_an_activity_in_a_shop_ends_when_it_closes():
  def answer(prompt, format=None):
    said = fake_town.resident(prompt, format)
    return "Emma Clark Library}" if "Emma Clark Library" in prompt.rsplit("Area options: {", 1)[-1].split("}")[0] and said.startswith("They should go") else said
  with Town(answer).models() as town:
    rs, tom = resident(town, TOM, 13, 19, 40)
    tom.s_mem.get_str_accessible_sectors = lambda world: KNOWN
    tom.scratch.f_daily_schedule = [["resting", 1180], ["reading the paper", 55], ["sleeping", 205]]
    plan._determine_action(tom, rs.maze)
    assert (tom.scratch.act_address.split(":")[1], tom.scratch.act_duration) == ("Emma Clark Library", 20), tom.scratch.act_address


def test_an_evening_of_walking_home_is_one_walk_then_home_then_bed():
  walking = "walking back from the Town Square to his home, still thinking about the datacenter proposal"
  with Town(lambda prompt, format=None: walking).models() as town:
    _, tom = resident(town, TOM, 13, 0)
    day = plan.generate_hourly_schedule(tom, 6)
  assert day == [["sleeping", 360], [walking, 60], ["spending time at home", 900], ["sleeping", 120]], day


if __name__ == "__main__":
  tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
  for t in tests:
    t()
  print(f"{len(tests)} passed")
