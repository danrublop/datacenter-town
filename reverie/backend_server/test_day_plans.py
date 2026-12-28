"""python test_day_plans.py: the trial's real day plan answers become the residents' own plans, with their goals in them, and never a canned day."""
import datetime
import json
import os
import re

from fake_town import Town, embed
from persona.cognitive_modules import plan
from persona.prompt_template import gpt_structure
from persona.prompt_template import run_gpt_prompt as prompts

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "day_plans.json"), encoding="utf-8") as f:
  TRIAL = json.load(f)
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "trial2.json"), encoding="utf-8") as f:
  TRIAL_2 = json.load(f)["day"]
STOPS = ("Seawolf Cafe", "Setauket Market", "Lake Park", "Town square")
CANNED = ("take a nap", "read a book", "watch tv")
NEXT_DAY = datetime.datetime(2023, 2, 14)


def day_plan(name, answer):
  """The resident's plan for the second day of the trial when its model gives `answer`, and whether it fell back."""
  with Town(answer).models() as town:
    rs = town.start()
    hook, person = rs.minds() and rs.personas[name].desk_hook, rs.personas[name]
    person.scratch.curr_time = NEXT_DAY
    hook.goals_today = lambda *_: TRIAL["goals"][name]
    gpt_structure.FALLBACKS.clear()
    return prompts.run_gpt_prompt_daily_plan(person, 7)[0], list(gpt_structure.FALLBACKS)


def has(plan, *words):
  return all(any(w.lower() in item.lower() for item in plan) for w in words)


def test_real_plans_written_as_text_are_read_whole():
  for name, sequence in (("Maya Okonkwo", "46256"), ("Maya Okonkwo", "46257"), ("Maya Okonkwo", "46258"), ("Maya Okonkwo", "94"), ("Tom Whitaker", "46205"), ("Tom Whitaker", "34")):
    plan, fell = day_plan(name, lambda prompt, format=None, sequence=sequence: TRIAL["answers"][sequence])
    assert not fell and has(plan, *STOPS), (sequence, fell, plan)
    assert all(len(item) < 160 for item in plan), plan
    if sequence == "46205":
      assert has(plan, "town councilor"), plan


def test_a_plan_is_asked_for_in_a_set_form_with_a_time_for_every_goal():
  asked = []
  slots = [{"time": "9:00 am to 10:00 am", "doing": "working at Seawolf Cafe"}, {"time": "12:00 pm", "doing": "buying lunch at Setauket Market"}]

  def answer(prompt, format=None):
    asked.append((prompt, format))
    times = format["properties"]["goals"]["properties"]
    return json.dumps({"plan": slots, "goals": {goal: rule["enum"][k] for k, (goal, rule) in enumerate(times.items())}})
  plan, fell = day_plan("Maya Okonkwo", answer)
  (prompt, schema), = asked
  goals = TRIAL["goals"]["Maya Okonkwo"]
  assert not fell and "working at Seawolf Cafe from 9:00 am to 10:00 am" in plan and "buying lunch at Setauket Market at 12:00 pm" in plan, plan
  assert all(any(re.search(rf"^{re.escape(goal)} at \d+:00 [ap]m$", item) for item in plan) for goal in goals), plan
  free = schema["properties"]["goals"]["properties"][goals[0]]["enum"]
  assert "11:00 am" in free and not {"6:00 am", "9:00 am", "12:00 pm"} & set(free), free
  assert all(goal in prompt for goal in goals)


def test_bed_is_at_the_residents_bedtime_and_every_goal_is_before_it():
  asked = []
  with Town(lambda prompt, format=None: asked.append(prompt) or TRIAL_2["plan"]).models() as town:
    rs = town.start()
    hook, tom = rs.minds() and rs.personas["Tom Whitaker"].desk_hook, rs.personas["Tom Whitaker"]
    tom.scratch.curr_time, hook.goals_today = NEXT_DAY, lambda *_: TRIAL_2["goals"]
    day = prompts.run_gpt_prompt_daily_plan(tom, 6)[0]
  hours = {item: min(prompts.hours_in(item)) for item in day}
  bed = next(hour for item, hour in hours.items() if "bed" in item.lower())
  assert bed == 22 and day[-1] == "Go to bed at 10:00 pm", day
  assert all(any(item.startswith(goal) and 6 < hour < bed for item, hour in hours.items()) for goal in TRIAL_2["goals"]), day
  assert "until going to bed at 10:00 pm" in asked[0], asked[0][-900:]


def test_nobody_goes_to_bed_and_then_makes_a_call():
  def answer(prompt, format=None):
    hour = re.search(r"-- (\d\d:00 [AP]M)\] Activity: \w+ is$", prompt)[1]
    return {"08:00 PM": "going to bed", "09:00 PM": "calling the county assessor"}.get(hour, f"busy at {hour}")
  with Town(answer).models() as town:
    tom = town.start().personas["Tom Whitaker"]
    tom.scratch.curr_time, tom.scratch.daily_req = NEXT_DAY, ["rest at 3:00 pm"]
    evening = plan.generate_hourly_schedule(tom, 6)[-3:]
  assert evening == [["spending time at home", 60], ["calling the county assessor", 60], ["sleeping", 120]], evening


def test_a_plan_nobody_could_read_is_the_residents_own_routine():
  for name in TRIAL["goals"]:
    plan, fell = day_plan(name, lambda prompt, format=None: "I'd rather not say.")
    assert fell == ["run_gpt_prompt_daily_plan"] and has(plan, *STOPS, *TRIAL["goals"][name]), plan
    assert not any(canned in item.lower() for item in plan for canned in CANNED), plan


def test_the_morning_goals_are_asked_with_yesterday_in_view():
  name, asked = "Maya Okonkwo", []

  def answer(prompt, format=None):
    asked.append(prompt)
    return json.dumps({"goals": [{"from": format["properties"]["goals"]["items"]["properties"]["from"]["enum"][0], "goal": "see the plan"}]})
  told, said = TRIAL["yesterday"][name]
  with Town(answer).models() as town:
    rs = town.start()
    hook, person = rs.minds() and rs.personas[name].desk_hook, rs.personas[name]
    graph = hook.bridge.graphs[name]
    person.scratch.curr_time = NEXT_DAY - datetime.timedelta(days=1)
    hook.goals(person)
    noon = NEXT_DAY - datetime.timedelta(hours=12)
    graph.add_memory(f"told:{noon}:Tom Whitaker:0", told, embed(told), noon, 6, ["Tom Whitaker"], (), "told")
    graph.add_memory(f"said:{noon}:0", f"I told Tom Whitaker: {said}", embed(said), noon, 5, ["Tom Whitaker"], (), "told")
    graph.add_memory("reflection:Tom Whitaker:2023-02-13", TRIAL["reflection"], embed(TRIAL["reflection"]), NEXT_DAY, 8, ["Tom Whitaker"], (), "inferred")
    graph.nodes["reflection:Tom Whitaker:2023-02-13"].update(reflects_on="Tom Whitaker")
    person.scratch.curr_time = NEXT_DAY
    hook.goals(person)
  first, second = asked
  assert all(text in second and text not in first for text in (told, said, TRIAL["reflection"], "My goal for Monday: see the plan")), second


def test_each_hour_is_asked_with_what_the_plan_says_for_it():
  goal, asked = TRIAL["goals"]["Maya Okonkwo"][1], []

  def answer(prompt, format=None):
    asked.append(prompt)
    return "doing it"
  with Town(answer).models() as town:
    person = town.start().personas["Maya Okonkwo"]
    person.scratch.curr_time = NEXT_DAY
    person.scratch.daily_req = ["wake up and complete the morning routine at 7:00 am", "Work from home from 4:00 pm to 6:00 pm", f"{goal} at 4:00 pm", "Meet neighbors under the big tree in the Town square from 6:00 pm to 7:00 pm"]
    plan.generate_hourly_schedule(person, 7)
  says = {re.search(r"-- (\d\d:00 [AP]M)\] Activity: \w+ is$", p)[1]: re.findall(r"plan for this hour: (.*)", p) for p in asked}
  assert says["04:00 PM"] == [goal] and says["05:00 PM"] == ["Work from home"] and says["06:00 PM"] == ["Meet neighbors under the big tree in the Town square"] and says["08:00 PM"] == [], says


if __name__ == "__main__":
  tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
  for t in tests:
    t()
  print(f"{len(tests)} passed")
