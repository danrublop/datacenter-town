"""Town rules for the v2 (Stony Brook) map.

Two layers:
  laws   - what the engine makes impossible (walls, water, one tile per step,
           talking only to people nearby). They live in maze.py / path_finder.py
           and nobody can break them.
  rules  - the town's customs in <map>/rules.txt (opening hours, private homes,
           quiet hours...). They are handed to the residents as text and are NOT
           enforced: a resident can choose to break one. This module only notices
           when that happens, so breaks can be logged and studied.

  rules = TownRules.load(assets_dir, "stony_brook")
  rules.text                                   # given to the agents (see with_town_rules
                                               # in persona/prompt_template/run_gpt_prompt.py)
  rules.breaks("Tom Whitaker", "Setauket Market", when)   # -> [{"rule": "closed", ...}]
  log = RuleLog(path); log.update(name, sector, when, rules)   # writes a line when a break starts
"""
import json, os


def _assets_dir():
  from utils import maze_assets_loc
  return maze_assets_loc


_maps = {}
def map_for_world(world):
  """Folder name of the map whose world is `world` (e.g. "the Ville" -> "the_ville"), or None."""
  if world not in _maps:
    _maps[world] = None
    assets = _assets_dir()
    for name in sorted(os.listdir(assets)):
      meta = os.path.join(assets, name, "matrix/maze_meta_info.json")
      if os.path.exists(meta) and json.load(open(meta)).get("world_name") == world:
        _maps[world] = name
  return _maps[world]


def rules_for_world(world):
  """rules.txt of the map whose world is `world`, or None when that map has no rules (the old map)."""
  name = map_for_world(world)
  path = name and os.path.join(_assets_dir(), name, "rules.txt")
  return open(path).read() if path and os.path.exists(path) else None


def open_to(world, name, when):
  """A test of whether `name` may be in a place at `when` by the town's customs; everywhere passes on a map without rules."""
  map_name = map_for_world(world)
  rules = map_name and TownRules.for_maze(map_name)
  return lambda place: not (rules and rules.breaks(name, place, when))


def open_hours(world, name, place):
  """(the hour `place` opens, the hour it closes) to `name`; (0, 24) for a place that never closes, its owner, or a map without rules."""
  map_name = map_for_world(world)
  rules = map_name and TownRules.for_maze(map_name)
  return rules.hours(place, name) if rules else (0, 24)


def facts_for_maze(map_name):
  """facts.txt of a map: what is actually known about the datacenter, or "" if the map has none."""
  path = os.path.join(_assets_dir(), map_name, "facts.txt")
  return open(path).read().strip() if os.path.exists(path) else ""


class TownRules:
  def __init__(self, text, places):
    self.text, self.places = text, places

  @classmethod
  def load(cls, assets_dir, map_name):
    base = os.path.join(assets_dir, map_name)
    return cls(open(os.path.join(base, "rules.txt")).read(), json.load(open(os.path.join(base, "places.json"))))

  @classmethod
  def for_maze(cls, map_name):
    """The rules of a map, or None for a map without rules.txt."""
    if not os.path.exists(os.path.join(_assets_dir(), map_name, "rules.txt")): return None
    return cls.load(_assets_dir(), map_name)

  def hours(self, place, name=None):
    p = self.places.get(place, {})
    hours = p.get("hours", "always")
    return (0, 24) if hours == "always" or name and p.get("owner") == name else tuple(int(v) for v in hours.split("-"))

  def is_open(self, place, when, name=None):
    opens, closes = self.hours(place, name)
    return opens <= when.hour < closes

  def breaks(self, name, sector, when, invited=()):
    """The rules `name` is breaking by being in `sector` at `when`. `invited` lists homes they were invited into."""
    p = self.places.get(sector)
    if not p: return []
    out, owner = [], p.get("owner")
    if p.get("kind") == "home" and owner != name and sector not in invited:
      out.append({"rule": "private home", "place": sector, "detail": f"in {owner}'s home without an invitation"})
    if not self.is_open(sector, when, name):
      out.append({"rule": "closed", "place": sector, "detail": f"inside {sector} outside its hours ({p['hours']})"})
    return out


class RuleLog:
  """Writes one JSON line when a resident starts breaking a rule, and one when they stop."""
  def __init__(self, path):
    self.path, self.active = path, {}

  def going_on(self):
    return {name: list(now.values()) for name, now in self.active.items()}

  def go_on(self, saved):
    self.active = {name: {(b["rule"], b["place"]): b for b in now} for name, now in saved.items()}

  def update(self, name, sector, when, rules, invited=()):
    now = {(b["rule"], b["place"]): b for b in rules.breaks(name, sector, when, invited)}
    was = self.active.get(name, {})
    lines = [{"time": when.isoformat(), "persona": name, "event": "start", **b} for k, b in now.items() if k not in was]
    lines += [{"time": when.isoformat(), "persona": name, "event": "end", **b} for k, b in was.items() if k not in now]
    self.active[name] = now
    if lines:
      with open(self.path, "a") as f:
        for l in lines: f.write(json.dumps(l) + "\n")
    return lines


class EncounterLog:
  """Who met whom: one line when two residents come within `near` tiles of each other
  ("start", with the place), one when they part ("end", with whether they talked)."""
  def __init__(self, path, near=4):
    self.path, self.near, self.active = path, near, {}

  def going_on(self):
    return [[*pair, e] for pair, e in self.active.items()]

  def go_on(self, saved):
    self.active = {(a, b): e for a, b, e in saved}

  def update(self, where, when):
    """where: {name: (tile, sector, chatting_with)} for this step."""
    lines, names = [], sorted(where)
    for i, a in enumerate(names):
      for b in names[i + 1:]:
        (ta, sa, ca), (tb, _, cb) = where[a], where[b]
        pair, close = (a, b), max(abs(ta[0] - tb[0]), abs(ta[1] - tb[1])) <= self.near
        talking = ca == b or cb == a
        if close and pair not in self.active:
          self.active[pair] = {"since": when.isoformat(), "place": sa, "talked": talking}
          lines.append({"time": when.isoformat(), "event": "start", "people": list(pair), "place": sa})
        elif close:
          self.active[pair]["talked"] |= talking
        elif pair in self.active:
          e = self.active.pop(pair)
          lines.append({"time": when.isoformat(), "event": "end", "people": list(pair), "place": e["place"],
                        "since": e["since"], "talked": e["talked"]})
    if lines:
      with open(self.path, "a") as f:
        for l in lines: f.write(json.dumps(l) + "\n")
    return lines
