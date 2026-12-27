"""python test_two_days.py: two whole days of the real loop with every model faked."""
import re

from fake_town import Town, resident

DAYS = 2
STEP = 600


def dated(prompt, format=None):
  """A resident whose day plan names the day it was made for."""
  day = re.search(r"Today is \w+ (\w+ \d+)", prompt)
  if format is None and "in broad-strokes" in prompt and day and "status above" not in prompt:
    return f" wake up at 7:00 am, 2) look back on {day[1]} at 9:00 am, 3) rest at 9:00 pm"
  return resident(prompt, format)


def test_each_morning_has_its_own_plan():
  town = Town(dated, sec_per_step=STEP)
  with town.models():
    rs = town.start()
    seen = {}
    for _ in range(DAYS):
      rs.start_server(86400 // STEP)
      for name, p in rs.personas.items():
        seen.setdefault(name, []).append([item for item in p.scratch.daily_req if "look back on" in item])
    for name, plans in seen.items():
      assert len(plans) == DAYS and all(plans) and plans[0] != plans[1], (name, plans)


if __name__ == "__main__":
  tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
  for t in tests:
    t()
  print(f"{len(tests)} passed")
