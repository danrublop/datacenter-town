"""python3 test_town_rules.py"""
import json, os, tempfile
from datetime import datetime
from town_rules import TownRules, RuleLog

PLACES = {"Whitaker house": {"kind": "home", "owner": "Tom Whitaker"},
          "Seawolf Cafe": {"kind": "shared", "hours": "07-18"},
          "Brooks Supply": {"kind": "workplace", "owner": "Denise Brooks", "hours": "09-18"},
          "Town square": {"kind": "public", "hours": "always"}}
R = TownRules("rules", PLACES)
day, night = datetime(2026, 3, 2, 12), datetime(2026, 3, 2, 23)

def test_own_home_is_fine():        assert R.breaks("Tom Whitaker", "Whitaker house", night) == []
def test_someone_elses_home():      assert [b["rule"] for b in R.breaks("Maya Okonkwo", "Whitaker house", day)] == ["private home"]
def test_invited_is_fine():         assert R.breaks("Maya Okonkwo", "Whitaker house", day, invited={"Whitaker house"}) == []
def test_closed_cafe():             assert [b["rule"] for b in R.breaks("Maya Okonkwo", "Seawolf Cafe", night)] == ["closed"]
def test_open_cafe():               assert R.breaks("Maya Okonkwo", "Seawolf Cafe", day) == []
def test_owner_after_hours():       assert R.breaks("Denise Brooks", "Brooks Supply", night) == []
def test_square_always_open():      assert R.breaks("Maya Okonkwo", "Town square", night) == []
def test_unknown_place():           assert R.breaks("Maya Okonkwo", "nowhere", night) == []

def test_log_start_and_end():
  path = os.path.join(tempfile.mkdtemp(), "breaks.jsonl")
  log = RuleLog(path)
  assert [l["event"] for l in log.update("Maya Okonkwo", "Seawolf Cafe", night, R)] == ["start"]
  assert log.update("Maya Okonkwo", "Seawolf Cafe", night, R) == []          # still breaking: no new line
  assert [l["event"] for l in log.update("Maya Okonkwo", "Town square", night, R)] == ["end"]
  assert len(open(path).read().splitlines()) == 2

def test_real_map_files():
  assets = os.path.join(os.path.dirname(__file__), "../../environment/frontend_server/static_dirs/assets")
  r = TownRules.load(assets, "stony_brook")
  assert "Opening hours" in r.text and r.places["Chen house"]["owner"] == "Elena Chen"

def test_encounter_log():
  import tempfile, json as _json
  from datetime import datetime, timedelta
  from town_rules import EncounterLog
  path = os.path.join(tempfile.mkdtemp(), "e.jsonl")
  log, t = EncounterLog(path), datetime(2023, 2, 13, 9)
  log.update({"Tom": ((10, 10), "Town square", None), "Maya": ((30, 30), "Lake park", None)}, t)
  assert not os.path.exists(path)                                                    # far apart
  log.update({"Tom": ((10, 10), "Town square", "Maya"), "Maya": ((12, 11), "Town square", "Tom")}, t)
  log.update({"Tom": ((10, 10), "Town square", None), "Maya": ((40, 40), "Lake park", None)}, t + timedelta(minutes=5))
  rows = [_json.loads(l) for l in open(path)]
  assert [r["event"] for r in rows] == ["start", "end"] and rows[1]["talked"] and rows[1]["place"] == "Town square"


if __name__ == "__main__":
  tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
  for t in tests: t()
  print(f"{len(tests)} passed")
