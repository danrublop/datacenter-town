"""The dashboard's Context page: the town, one resident's mind with a stance playground, and the prompts a run sent. Reads only."""
import collections
import copy
import functools
import importlib
import importlib.util
import json
import math
import os
import re
import sys
import threading
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from django.http import JsonResponse

from translator.dashboard import BACKEND_DIR, GAME_TIME, SIM_NAME, _read_json, _read_jsonl, _when
from translator.loop_prompts import loop_prompts
from translator.mind_layout import feeds, places

MIND_DIR = Path(BACKEND_DIR, "mind").resolve()
CALLS_KEPT = 4
MIND_FILES = ("identity.json", "relations.json", "beliefs.jsonl", "causal.jsonl", "mind_log.jsonl")


class Unavailable(Exception):
  pass


def _load(name, path, **spec):
  if name not in sys.modules:
    found = importlib.util.spec_from_file_location(name, path, **spec)
    module = importlib.util.module_from_spec(found)
    sys.modules[name] = module
    found.loader.exec_module(module)


def _mind(part):
  if not (MIND_DIR / "engine.py").exists():
    raise Unavailable("The simulation's mind code isn't in this copy, so nothing can be computed.")
  _load("run_settings", MIND_DIR.parent / "run_settings.py")
  _load("mind", MIND_DIR / "__init__.py", submodule_search_locations=[str(MIND_DIR)])
  return importlib.import_module(f"mind.{part}")


def _meta(sim):
  return _read_json(f"storage/{sim}/reverie/meta.json") if SIM_NAME.match(sim) else None


def _error(text, status=404, **more):
  return JsonResponse({"error": text, **more}, status=status)


def _text(path):
  try:
    return Path(path).read_text(encoding="utf-8")
  except OSError:
    return ""


def context_town(request, sim):
  meta = _meta(sim)
  if not meta:
    return _error(f"No saved run named {sim}.")
  maze = str(meta.get("maze_name") or "")
  assets = f"static_dirs/assets/{maze}" if SIM_NAME.match(maze) else ""
  return JsonResponse({
    "maze": maze, "facts": _text(f"{assets}/facts.txt"), "rules": _text(f"{assets}/rules.txt"),
    "places": [{"name": name, **place} for name, place in (_read_json(f"{assets}/places.json") or {}).items()],
    "news": _read_jsonl(f"storage/{sim}/minds/news.jsonl")})


def _evidence_groups(args):
  other = _mind("layers").OTHER
  groups = {}
  for i, a in enumerate(args):
    heard = a.source_role == other and a.source_person
    groups.setdefault((a.source_person, tuple(a.memory_ids), a.polarity) if heard else i, []).append(i)
  return [{"heard": isinstance(key, tuple), "members": members} for key, members in groups.items()]


def _controls(p):
  heard = [g for g in _evidence_groups(p.arguments) if g["heard"]]
  trust = {f"trust.{g['members'][0]}": p.arguments[g["members"][0]].trust for g in heard}
  return {**{f"big_five.{k}": v for k, v in p.disposition.big_five.items()},
          **{f"stakes.{k}": v for k, v in p.weights.stakes_weight.items()},
          **{f"reason.{i}": a.strength for i, a in enumerate(p.arguments)},
          **{k: 1.0 if v is None else v for k, v in trust.items()},
          **{f"values.{k}": v for k, v in p.disposition.values.items()},
          **{f"cause.{i}": link.confidence for i, link in enumerate(p.causal.links.values())}}


def parse_changes(raw, controls):
  try:
    changes = json.loads(raw or "{}")
  except ValueError:
    raise ValueError("The changes aren't readable.") from None
  if not isinstance(changes, dict):
    raise ValueError("The changes must be a list of names and numbers.")
  out = {}
  for key, value in changes.items():
    if key not in controls:
      raise ValueError(f"There is nothing called {str(key)[:60]} to change here.")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not -1e9 < value < 1e9:
      raise ValueError(f"{key} needs a number from 0 to 1.")
    out[key] = max(0.0, min(1.0, float(value)))
  return out


def _fork(p):
  """A copy whose numbers can be changed, much quicker than a deep copy."""
  q = copy.copy(p)
  q.disposition, q.weights, q.causal = copy.copy(p.disposition), copy.copy(p.weights), copy.copy(p.causal)
  q.disposition.big_five, q.disposition.values = dict(p.disposition.big_five), dict(p.disposition.values)
  q.weights.stakes_weight = dict(p.weights.stakes_weight)
  q.arguments = [copy.copy(a) for a in p.arguments]
  q.causal.links = {k: copy.copy(link) for k, link in p.causal.links.items()}
  return q


def changed_persona(p, changes):
  p = _fork(p)
  if not changes:
    return p
  derive = _mind("engine").starting_weights
  weights = lambda: vars(derive(p.disposition.big_five, p.weights.stakes_weight, p.weights.prior))
  before = weights()
  members = {g["members"][0]: g["members"] for g in _evidence_groups(p.arguments)}
  links = list(p.causal.links.values())
  for key, value in changes.items():
    kind, _, name = key.partition(".")
    if kind == "reason":
      p.arguments[int(name)].strength = value
    elif kind == "trust":
      for i in members[int(name)]:
        p.arguments[i].trust = value
    elif kind == "cause":
      links[int(name)].confidence = value
    else:
      {"big_five": p.disposition.big_five, "values": p.disposition.values, "stakes": p.weights.stakes_weight}[kind][name] = value
  for name, value in weights().items():
    if value != before[name] and name != "stakes_weight":
      setattr(p.weights, name, value)
  return p


def _numbers(weights):
  return {k: v for k, v in vars(weights).items() if isinstance(v, (int, float))}


def stance_parts(p):
  causal, engine, governor = _mind("causal"), _mind("engine"), _mind("governor")
  w = p.weights
  evidence = [{**g, "push": sum(engine.evidence([p.arguments[i] for i in g["members"]], w, w.stakes_weight))}
              for g in _evidence_groups(p.arguments)]
  expected = causal.causal_log_odds(p.causal, w.stakes_weight)
  stance = governor.Governor(p).stance()
  return {"stance": stance, "word": governor.stance_word(stance), "evidence": evidence, "expected": expected,
          "outcomes": [{"name": name, "effect": effect, "care": cares, "push": push}
                       for name, (effect, cares, push) in causal.expected_impact(p.causal, w.stakes_weight).items() if effect],
          "care": w.stakes_weight, "weights": _numbers(w)}


def moves_stance(p):
  stance = lambda q: _mind("governor").Governor(q).stance()
  base = stance(p)
  out = {key: any(stance(changed_persona(p, {key: end})) != base for end in (0.0, 1.0)) for key in _controls(p)}
  for name, value in _numbers(p.weights).items():
    q = copy.deepcopy(p)
    setattr(q.weights, name, value + 0.5)
    out[f"weights.{name}"] = stance(q) != base
  return out


def _first_strengths(folder):
  first = {}
  for row in _read_jsonl(f"{folder}/mind_log.jsonl"):
    if row.get("action") == "reweigh" and row.get("ok") and row.get("old") is not None:
      first.setdefault(row.get("target"), row["old"])
  return first


def _profile(p, folder):
  d, layers, first = p.disposition, _mind("layers"), _first_strengths(folder)
  return {"identity": vars(p.identity), "people": p.relations.people,
          "knowledge": [{"fact": k.fact, "source": k.source, "trust": k.trust} for k in p.knowledge], "grounding": d.grounding, "note": p.note,
          "reasons": [{"claim": a.claim, "polarity": a.polarity, "topic": a.topic, "strength": a.strength,
                       "start": first.get(a.claim[:80], a.strength)} for a in p.arguments if a.source_role == layers.SEED]}


def _written(p, log_rows=()):
  return _mind("folder").render(_mind("governor").Governor(p), log_rows)


RUN_VALUES = {
  "aquifer level": {"green": .4, "harmony": .2, "compassion": .2, "tradition": .2},
  "electric bills": {"wealth": .6, "loyalty": .4},
  "permanent jobs": {"wealth": .3, "ambition": .3, "altruism": .4},
  "tax revenue": {"influence": .3, "altruism": .3, "equality": .4},
  "local business": {"wealth": .4, "loyalty": .3, "ambition": .3},
  "noise": {"pleasure": .4, "harmony": .4, "tradition": .2},
  "property values": {"wealth": .7, "status": .3},
  "community benefits": {"altruism": .4, "equality": .3, "trust": .3},
  "emissions": {"green": .7, "compassion": .3},
  "open land": {"green": .5, "tradition": .3, "harmony": .2},
}
FORMULAS = ("today", "run")


def _cares(p, formula):
  """(topic care, outcome care). "run" is the formula before 22 Dec: half stake, half value ratings, no care on reasons, two outcomes fewer."""
  causal, stakes, v = _mind("causal"), p.weights.stakes_weight, p.disposition.values
  stake = lambda n: stakes.get(causal.OUTCOMES[n].topic, 0.0)
  if formula == "today":
    return stakes, {n: stake(n) for n in causal.OUTCOMES}
  rated = any(k in v for k in causal.VALUE_KEYS)
  return None, {n: 0.5 * stake(n) + 0.5 * sum(x * v.get(k, 0.0) for k, x in shares.items()) if rated else stake(n)
                for n, shares in RUN_VALUES.items()}


def stance_points(p, formula="today", cares=None):
  """Every reason, heard point and expected effect with its log-odds push; a chat's push is shared by -ln(1 - strength * care)."""
  causal, engine = _mind("causal"), _mind("engine")
  care, outcomes = cares or _cares(p, formula)
  out, links = [], list(p.causal.links.values())
  for g in _evidence_groups(p.arguments):
    points = [p.arguments[i] for i in g["members"]]
    term = sum(engine.evidence(points, p.weights, care))
    parts = [-math.log(max(1e-12, 1 - a.strength * (1.0 if care is None else care.get(a.topic, 1.0)))) for a in points]
    for i, a, x in zip(g["members"], points, parts):
      share = (x / sum(parts) if sum(parts) else 1 / len(points)) if g["heard"] else 1
      out.append({"part": "heard" if g["heard"] else "reasons", "topic": a.topic, "text": a.claim, "push": term * share,
                  "strength": a.strength, "who": a.source_person if g["heard"] else None, "trust": a.trust, "t": a.t,
                  "keys": [f"reason.{i}", *([f"trust.{g['members'][0]}"] if g["heard"] else [])]})
  for n, c in outcomes.items():
    o, effect = causal.OUTCOMES[n], p.causal.effect(causal.ROOT, n)
    out.append({"part": "causes", "topic": o.topic, "text": n, "push": round(o.valence * effect * c, 4), "effect": effect,
                "keys": sorted({f"cause.{links.index(link)}" for path in p.causal.paths(causal.ROOT, n) for link in path})})
  return out


def topic_pushes(p, formula="today"):
  """topic -> log-odds pushes from reasons, heard points and effects."""
  out = {t: {"reasons": 0.0, "heard": 0.0, "causes": 0.0} for t in _mind("layers").TOPICS}
  for x in stance_points(p, formula):
    out[x["topic"]][x["part"]] += x["push"]
  return out


def _stance(pushes):
  return math.tanh(sum(sum(x.values()) for x in pushes.values()) / 2)


def mind_sum(p, formula):
  """One mind and how it adds up to a stance, in one formula."""
  stance = _stance(topic_pushes(p, formula))
  return {"big_five": p.disposition.big_five, "weights": _numbers(p.weights),
          "stance": stance, "word": _mind("governor").stance_word(stance)}


SWEEP = (0.0, 0.25, 0.5, 0.75, 1.0)


def mind_dots(p, formula):
  """Every part of one mind that the formula reads, for the map: place, value, how far it can move the stance alone, and its push now (for a part that only feeds others, theirs)."""
  causal, derive = _mind("causal"), _mind("engine").starting_weights
  cares = _cares(p, formula)
  points, controls = stance_points(p, formula, cares), _controls(p)
  now, heard = sum(x["push"] for x in points), [k for k in controls if k.startswith("trust.")]
  effects, engine = {x["text"]: x["effect"] for x in points if x["part"] == "causes"}, _mind("engine")

  def total(q, c=None):
    care, outcomes = c or _cares(q, formula)
    return sum(engine.evidence(q.arguments, q.weights, care)) + sum(round(causal.OUTCOMES[n].valence * effects[n] * x, 4) for n, x in outcomes.items())

  sweep = lambda keys, c=cares: [total(changed_persona(p, dict.fromkeys(keys, x)), c) for x in SWEEP] if keys else [now]
  dots, spread = {}, [derive({"O": o, "N": 0}, {"any": s}, prior=p.weights.prior) for o in (0, 1) for s in (0, 1)]

  topics = dict.fromkeys(_mind("layers").TOPICS, 0.0)
  for x in points:
    topics[x["topic"]] += x["push"]
  reasons, told = (sum(x["push"] for x in points if x["part"] == part) for part in ("reasons", "heard"))
  fed = {"big_five.O": reasons + told, "anchoring": reasons, "uptake": told, "trust": told,
         **{f"stakes.{t}": x for t, x in topics.items()}}

  def add(key, value, sums=(), push=None, **more):
    ends = [math.tanh(x / 2) for x in (*sums, now)]
    dots[key] = {"id": key, "value": value, "swing": round(max(ends) - min(ends), 6),
                 "push": fed.get(key, 0.0) if push is None else push, **more}

  def weighed(name, x):
    q = copy.copy(p)
    q.weights = copy.copy(p.weights)
    setattr(q.weights, name, x)
    return q

  for key, value in controls.items():
    if key == "big_five.O" or key.startswith("stakes."):
      add(key, value, sweep([key], cares if key == "big_five.O" else None))
  for name in ("uptake",) if p.weights.prior else ("anchoring", "uptake"):
    low, high = (end(getattr(w, name) for w in spread) for end in (min, max))
    add(name, getattr(p.weights, name), [total(weighed(name, low + (high - low) * x), cares) for x in SWEEP])
  for topic, push in topics.items():
    add(f"topic.{topic}", None, [now - push], push, topic=topic)
  people = [controls[k] for k in heard] or [r.get("trust", 0.5) for r in p.relations.people.values()]
  add("trust", sum(people) / len(people) if people else None, sweep(heard))
  for x in points:
    if x["part"] == "causes":
      side, care = causal.OUTCOMES[x["text"]].valence, cares[1][x["text"]]
      sure = lambda v, x=x: changed_persona(p, dict.fromkeys(x["keys"], v)).causal.effect(causal.ROOT, x["text"])
      sums = [now - x["push"] + side * care * sure(v) for v in SWEEP] if x["keys"] else [now]
      add(f"effect.{x['text']}", x["effect"], sums, x["push"], topic=x["topic"])
    else:
      add(x["keys"][0], x["strength"], sweep(x["keys"][:1]), x["push"], topic=x["topic"], text=x["text"], who=x["who"], t=x["t"])
  add("stance", math.tanh(now / 2), push=now)
  own = {k: x for k, x in dots.items() if k.startswith("reason.")}
  at = places(causal, {k: own[k]["topic"] for k in sorted(own, key=lambda k: int(k[7:]))})
  links = feeds(causal, cares[1])
  for k, x in own.items():
    links += [[a, k] for a in (("uptake", "trust") if x["who"] else ("anchoring",))] + ([] if cares[0] is None else [[f"stakes.{x['topic']}", k]]) + [[k, f"topic.{x['topic']}"]]
  return {"dots": [{**x, "at": at[k]} for k, x in dots.items()], "feeds": [e for e in links if e[0] in dots and e[1] in dots]}


def _same_mind(p, q):
  trust = lambda x: {n: r["trust"] for n, r in x.relations.people.items()}
  return (p.arguments, p.causal, p.weights, p.disposition, trust(p)) == (q.arguments, q.causal, q.weights, q.disposition, trust(q))


def _replay(start, end, rows):
  """(place in the log, time, the mind right after) for every logged change, a tie settled by the saved mind; ValueError if the log doesn't rebuild it."""
  causal, other, seeds = _mind("causal"), _mind("layers").OTHER, len(start.arguments)
  p = _fork(start)
  p.relations = copy.deepcopy(start.relations)
  heard = iter(end.arguments[seeds:])
  for place, row in enumerate(rows):
    action, target, old, new, now = (row.get(k) for k in ("action", "target", "old", "new", "t"))
    if not row.get("ok") or action not in ("trust", "heard", "reweigh", "cause") or action == "heard" and new == 0 and old is None:
      continue
    if action == "trust":
      p.relations.people.setdefault(target, {"trust": 0.5})["trust"] = new
    elif action == "cause":
      src, dst = target.split(" -> ")
      link = p.causal.links.get((src, dst))
      p.causal.add(causal.Link(src, dst, new[0], link.strength if link else 0.5, new[1], "self", tuple(row["causes"])))
    elif action == "heard" and old is None:
      a = next(heard, None)
      if a is None:
        raise ValueError("The log doesn't rebuild this mind.")
      p.arguments.append(replace(a, strength=new, t=now, trust=p.relations.people.get(a.source_person, {}).get("trust", 0.5)))
    else:
      hits = [i for i, a in enumerate(p.arguments) if a.strength == old and
              (a.claim[:80] == target if action == "reweigh" else a.topic == target and a.source_role == other)]
      if len(hits) > 1:
        hits = [i for i in hits if end.arguments[i].strength == new]
      if len(hits) != 1:
        raise ValueError("The log doesn't rebuild this mind.")
      a = p.arguments[hits[0]]
      p.arguments[hits[0]] = replace(a, strength=new) if action == "reweigh" else replace(
        a, strength=new, t=now, trust=p.relations.people.get(a.source_person, {}).get("trust", 0.5))
    when = _when(now)
    if when is None:
      raise ValueError("The log doesn't rebuild this mind.")
    q = _fork(p)
    q.relations = copy.deepcopy(p.relations)
    yield place, when, q
  if not _same_mind(p, end):
    raise ValueError("The log doesn't rebuild this mind.")


def mind_steps(start, end, rows):
  """[(time, mind)] from the starting mind through every logged change; None if the log doesn't rebuild it."""
  try:
    return list({datetime.min: start, **{when: p for _, when, p in _replay(start, end, rows)}}.items())
  except ValueError:
    return None


def _starts(sim):
  """The persona files the run started from: its own copy, or the repo's for a run from before copies."""
  kept = Path(f"storage/{sim}/start_minds")
  return kept.resolve() if kept.is_dir() else MIND_DIR / "personas"


def _first_mind(sim, name, prior):
  seed = _mind("layers").Persona.load(str(_starts(sim) / name))
  return _mind("priors").seeded(seed, prior, str(_starts(sim))) if prior else seed


@functools.lru_cache(maxsize=8)
def _run_minds(sim, folders, start, stamp):
  """(minds, their steps, the stances the run recorded, its formula, whether that matches)."""
  load = _mind("layers").Persona.load
  minds, steps, recorded = {n: load(folder) for n, folder in folders}, {}, []
  if not start:
    recorded = [(_when(r.get("time")), r.get("stance") or {}) for r in _read_jsonl(f"storage/{sim}/minds/stances.jsonl")]
    for n, folder in folders:
      first, rows = _starts(sim) / n, _read_jsonl(f"{folder}/mind_log.jsonl")
      if rows and (first / "identity.json").exists():
        steps[n] = mind_steps(_first_mind(sim, n, minds[n].weights.prior), minds[n], rows)
  last = {n: s for _, stances in recorded for n, s in stances.items() if n in minds}
  matches = lambda f: all(abs(_stance(topic_pushes(minds[n], f)) - s) < 2e-4 for n, s in last.items())
  formula = next((f for f in FORMULAS if last and matches(f)), "today")
  return minds, steps, recorded, formula, not last or matches(formula)


@functools.lru_cache(maxsize=256)
def _minds_reply(sim, folders, start, stamp, names, at):
  minds, steps, recorded, formula, matches = _run_minds(sim, folders, start, stamp)
  known = {n: s for t, stances in recorded if not at or t and t <= at for n, s in stances.items()}
  agents = []
  for n, p in minds.items():
    past = at and steps.get(n)
    if past:
      p = _mind_at(past, at)
    agents.append({"name": n, "at": None if not past else "start" if at == datetime.min else at.strftime(GAME_TIME),
                   "times": [t.strftime(GAME_TIME) for t, _ in steps[n][1:]] if steps.get(n) else None,
                   "trust": {o: r.get("trust", 0.5) for o, r in p.relations.people.items() if o in names},
                   "recorded": known.get(n), **mind_sum(p, formula)})
  return {"formula": formula, "matches": matches, "agents": agents}


@functools.lru_cache(maxsize=64)
def _peaks(sim, folders, start, stamp, name, formula):
  minds, steps = _run_minds(sim, folders, start, stamp)[:2]
  out = {}
  for p in [*(q for _, q in steps.get(name) or ()), minds[name]]:
    for x in mind_dots(p, formula)["dots"]:
      old = out.setdefault(x["id"], {k: x[k] for k in ("id", "at", "swing")})
      old["swing"] = max(old["swing"], x["swing"])
  return list(out.values())


def _mind_at(steps, at):
  return next(p for t, p in reversed(steps) if t <= at)


def _asked_time(request):
  if "at" not in request.GET:
    return None
  at = datetime.min if request.GET["at"] == "start" else _when(request.GET["at"])
  if not at:
    raise ValueError("That isn't a game time.")
  return at


def _saved_minds(sim, names, start):
  folders = tuple((n, str(_starts(sim) / n if start else Path(f"storage/{sim}/minds/{n}"))) for n in names)
  folders = tuple((n, f) for n, f in folders if os.path.exists(f"{f}/identity.json"))
  files = [f"storage/{sim}/minds/stances.jsonl", *(f"{folder}/{f}" for _, folder in folders for f in MIND_FILES)]
  return folders, tuple((os.stat(f).st_mtime_ns, os.stat(f).st_size) if os.path.exists(f) else None for f in files)


@functools.lru_cache(maxsize=64)
def _change_pushes(sim, folders, stamp, name):
  minds, steps, _, formula, _ = _run_minds(sim, folders, False, stamp)
  if not steps.get(name):
    return {}
  score = lambda p: 50 * _stance(topic_pushes(p, formula))
  first = _first_mind(sim, name, minds[name].weights.prior)
  before, out = score(first), {}
  for place, _, p in _replay(first, minds[name], _read_jsonl(f"{dict(folders)[name]}/mind_log.jsonl")):
    now = score(p)
    out[place], before = round(now - before, 4), now
  return out


def change_pushes(sim, names, name):
  """{place in their log: points out of 100 that change moved the stance}; empty if the run's files can't rebuild it."""
  try:
    folders, stamp = _saved_minds(sim, tuple(names), False)
    return _change_pushes(sim, folders, stamp, name)
  except (Unavailable, OSError, ValueError):
    return {}


def context_minds(request, sim):
  """Every resident's mind at the end of the run, at a game time (at=, or "start") or as the starting personas are now, in the formula that gives what the run recorded."""
  meta = _meta(sim)
  if not meta:
    return _error(f"No saved run named {sim}.")
  start, names = request.GET.get("from") == "start", tuple(meta.get("persona_names", []))
  try:
    at = _asked_time(request)
  except ValueError as e:
    return _error(str(e), 400)
  folders, stamp = _saved_minds(sim, names, start)
  if not folders:
    return _error("This run saved no minds." if not start else "There are no starting personas for this run.")
  try:
    return JsonResponse(_minds_reply(sim, folders, start, stamp, names, at))
  except Unavailable as e:
    return _error(str(e), 503)


def _linked(folder):
  rows = _read_jsonl(f"{folder}/graph.jsonl")
  keep = ("kind", "text", "name", "created", "importance", "source", "side", "topic", "retired", "superseded", "cluster")
  return {"nodes": {r["node"]: {k: r[k] for k in keep if r.get(k) is not None} for r in rows if "node" in r},
          "links": [[*r["link"], r["w"]] for r in rows if "link" in r and r["w"] > 0]}


def context_mind(request, sim):
  meta, name = _meta(sim), request.GET.get("agent", "")
  if not meta or name not in meta.get("persona_names", []):
    return _error("That resident isn't in this run.")
  start = request.GET.get("from") == "start"
  saved, first = Path(f"storage/{sim}/minds/{name}"), _starts(sim) / name
  has = {"run": (saved / "identity.json").exists(), "start": (first / "identity.json").exists()}
  if not has["start" if start else "run"]:
    return _error("There is no starting persona for this resident." if start else "This run saved no minds, so there is nothing of theirs to show.", has=has)
  folder = first if start else saved
  if "graph" in request.GET:
    return JsonResponse(_linked(folder))
  try:
    notes = _mind("folder").MindFolder(str(folder / "notes"), None)
    if "file" in request.GET:
      try:
        return JsonResponse({"text": notes.read(request.GET["file"])})
      except (ValueError, OSError):
        return _error("That file isn't in their notes.")
    p, at = _mind("layers").Persona.load(str(folder)), _asked_time(request)
    folders, stamp = _saved_minds(sim, tuple(meta["persona_names"]), start)
    run = (sim, folders, start, stamp)
    steps = at and _run_minds(*run)[1].get(name)
    if steps:
      p = _mind_at(steps, at)
    formula = request.GET.get("formula")
    if formula in FORMULAS:
      return JsonResponse({**mind_sum(p, formula), **mind_dots(p, formula), "peaks": _peaks(*run, name, formula)})
    controls = _controls(p)
    changes = parse_changes(request.GET.get("set"), controls)
  except Unavailable as e:
    return _error(str(e), 503, has=has)
  except ValueError as e:
    return _error(str(e), 400, has=has)
  recorded = [] if start else [(r["stance"][name], r.get("time")) for r in _read_jsonl(f"storage/{sim}/minds/stances.jsonl")
                               if name in (r.get("stance") or {})]
  changed = changed_persona(p, changes)
  reply = {"has": has, "controls": controls, "changes": changes, "now": stance_parts(changed)}
  if "set" in request.GET:
    before = _written(p)
    reply["written"] = {path: text for path, text in _written(changed).items() if text != before[path]}
  else:
    derived = _numbers(_mind("engine").starting_weights(p.disposition.big_five, p.weights.stakes_weight, p.weights.prior))
    reply.update(files=notes.files(), written=_written(p, _read_jsonl(f"{folder}/mind_log.jsonl")),
                 moves=moves_stance(p), profile=_profile(p, folder),
                 older_weights=[k for k, v in _numbers(p.weights).items() if v != derived[k]],
                 prior=p.weights.prior,
                 recorded={"stance": recorded[-1][0], "time": recorded[-1][1]} if recorded else None,
                 arguments=[{k: getattr(a, k) for k in ("claim", "topic", "polarity", "source_role", "source_person", "t", "trust")}
                            for a in p.arguments])
  return JsonResponse(reply)


KINDS = {
  "meet": "Meeting someone: talk or not", "look": "Looking in memory before answering", "turn": "Saying the next line",
  "closing": "Last line as the other leaves", "review_points": "After a chat: listing their points",
  "review": "After a chat: private review", "review_trust": "After a chat: trust in the other", "reflect": "Night: thinking someone over", "ledger": "Night: promises and reasons",
  "topics": "Night: naming memory trends", "day": "Night: new status and plan", "morning": "Morning: planning the day", "goals": "Morning: goals for the day",
  "free": "Free time: where to go", "think_over": "Alone: what a thought changes", "summarize_conversation": "Summing up the chat",
  "news_facts": "Listing the facts in the news", "point_judge": "Labelling the points made in a talk", "thought_judge": "Checking the changes a thought makes",
  "conceded": "Checking whether someone gave ground",
  "planning_thought_on_convo": "What to plan after a chat", "memo_on_convo": "What stood out in a chat",
  "event_poignancy": "Scoring how much an event matters", "chat_poignancy": "Scoring how much a chat matters",
  "event_triple": "Turning an event into a memory entry", "decide_to_react": "Wait or carry on near someone",
  "action_sector": "Picking a building", "action_arena": "Picking a room", "action_game_object": "Picking an object",
  "pronunciatio": "Picking an emoji", "act_obj_desc": "Describing an object in use",
  "act_obj_event_triple": "Turning an object into a memory entry", "task_decomp": "Splitting a task into steps",
  "wake_up_hour": "Morning: picking a wake-up time", "daily_plan": "Morning: the day in broad strokes",
  "generate_hourly_schedule": "Morning: filling in the hours", "datacenter_stance": "Stance check by a judge"}
OWN = list(KINDS)[:15]
OPERATION = re.compile(r"^run_gpt_(?:prompt_|generate_)?")
EVENT = re.compile(r"^You see: .*\n(.*)", re.M)
ASKED = (("review_points", "## Your task\nGo through what "), ("review_trust", "## Your task\nAfter this talk, do you trust "),
         ("think_over", "## Your task\nYou are alone, thinking this over "), ("news_facts", "List each fact in it that speaks for or against the datacenter."),
         ("goals", "Set yourself one or two goals for today"), ("conceded", "In these words, does "), ("ledger", "onight you thought this over about "), ("topics", "These memories of yours seem to go together:"),
         ("reflect", " is over. Today you talked with "), ("reflect", " that you didn't expect?"))


def prompt_kind(source, operation, text):
  name = OPERATION.sub("", operation or "")
  if name == "iterative_chat_utt":
    return "look" if source == "desk" else "closing" if " is leaving now: this is " in text else "turn"
  if name == "point_judge":
    return "thought_judge" if "\n## The changes\n" in text else name
  if name == "mind_review":
    return next((kind for kind, words in ASKED if words in text), "review")
  if name == "desk":
    if "Choose what to do next." in text:
      event = (EVENT.search(text) or ["", ""])[1]
      return "morning" if event.startswith("A new day is starting") else "free" if event.startswith("You have some free time") else "meet"
    return next((kind for kind, words in ASKED if words in text), "desk")
  return "day" if name == "step" else name


def speaker(names, agent, kind, text):
  if kind not in ("look", "turn", "closing") or not names:
    return agent
  found = re.search(rf"(?:brief description of|^You are) ({'|'.join(map(re.escape, names))})\.", text, re.M)
  return found[1] if found else agent


def _prompt_text(row):
  request = row.get("request") or {}
  return "\n\n".join(m["content"] for m in request.get("messages") or [] if isinstance(m.get("content"), str))


_calls = collections.OrderedDict()
_calls_lock = threading.Lock()


def calls_index(path, names):
  with _calls_lock:
    size = os.path.getsize(path)
    hit = _calls.get(path)
    if not hit or hit["end"] > size:
      hit = _calls[path] = {"end": 0, "rows": []}
    with open(path, "rb") as f:
      f.seek(hit["end"])
      for line in f:
        if not line.endswith(b"\n"):
          break
        at, hit["end"] = hit["end"], hit["end"] + len(line)
        if b'"kind": "chat"' not in line[:600]:
          continue
        try:
          row = json.loads(line)
        except ValueError:
          continue
        text = _prompt_text(row)
        if text:
          kind = prompt_kind(row.get("source"), row.get("operation"), text)
          hit["rows"].append({"at": at, "agent": speaker(names, row.get("agent"), kind, text), "kind": kind,
                              "time": row.get("simulation_time")})
    _calls.move_to_end(path)
    while len(_calls) > CALLS_KEPT:
      _calls.popitem(last=False)
    return list(hit["rows"])


HEADING = re.compile(r"^(?:## .+|PART \d+\.\s*|\[[A-Z][\w ]+\]\s*|[A-Z][^.?!\"“”\n]{2,150}:\s*|(?:Task|Output format)\b.*|<<<end of system>>>)$")


def sections(text):
  out = [{"title": "", "text": ""}]
  for line in text.splitlines(keepends=True):
    if HEADING.match(line.rstrip("\n")):
      out.append({"title": line, "text": ""})
    else:
      out[-1]["text"] += line
  return [s for s in out if s["title"] or s["text"]]


def context_prompts(request, sim):
  meta = _meta(sim)
  if not meta:
    return _error(f"No saved run named {sim}.")
  path = f"storage/{sim}/experiment/llm_calls.jsonl"
  if not os.path.exists(path):
    return _error("This run kept no prompts.")
  rows, at = calls_index(path, meta.get("persona_names", [])), request.GET.get("at")
  if at is not None:
    row = next((r for r in rows if str(r["at"]) == at), None)
    if not row:
      return _error("That prompt isn't in this run.")
    with open(path, "rb") as f:
      f.seek(row["at"])
      call = json.loads(f.readline())
    return JsonResponse({**row, "label": KINDS.get(row["kind"], row["kind"]), "model": call.get("model"),
                         "sections": sections(_prompt_text(call)), "answer": (call.get("result") or {}).get("response")})
  agent, kind = request.GET.get("agent"), request.GET.get("kind")
  people = collections.Counter(r["agent"] for r in rows if r["agent"])
  rows = [r for r in rows if (r["agent"] == agent if agent else r["agent"])]
  if kind:
    return JsonResponse({"calls": [r for r in rows if r["kind"] == kind]})
  counts = collections.Counter(r["kind"] for r in rows)
  return JsonResponse({"agents": people, "kinds": [{"kind": k, "label": KINDS.get(k, k.replace("_", " ").capitalize()), "own": k in OWN, "n": counts[k]}
                                 for k in [*KINDS, *sorted(set(counts) - set(KINDS))] if counts[k]]})


def context_loops(request):
  return JsonResponse({step: prompts and [{"title": title, "sections": sections(text)} for title, text in prompts.items()]
                       for step, prompts in loop_prompts().items()})
