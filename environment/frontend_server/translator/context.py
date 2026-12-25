"""The dashboard's Context page: the town, one resident's mind with a stance playground, and the prompts a run sent. Reads only."""
import collections
import copy
import importlib
import importlib.util
import json
import math
import os
import re
import sys
import threading
import zlib
from pathlib import Path

from django.http import JsonResponse

from translator.dashboard import BACKEND_DIR, SIM_NAME, _read_json, _read_jsonl
from translator.loop_prompts import loop_prompts

MIND_DIR = Path(BACKEND_DIR, "mind").resolve()
CALLS_KEPT = 4


class Unavailable(Exception):
  pass


def _mind(part):
  if "mind" not in sys.modules:
    spec = importlib.util.spec_from_file_location("mind", MIND_DIR / "__init__.py", submodule_search_locations=[str(MIND_DIR)])
    if not (MIND_DIR / "engine.py").exists():
      raise Unavailable("The simulation's mind code isn't in this copy, so nothing can be computed.")
    module = importlib.util.module_from_spec(spec)
    sys.modules["mind"] = module
    spec.loader.exec_module(module)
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


def changed_persona(p, changes):
  p = copy.deepcopy(p)
  if not changes:
    return p
  derive = _mind("engine").starting_weights
  weights = lambda: vars(derive(p.disposition.big_five, p.weights.stakes_weight, p.weights.messenger_trust, p.weights.drift_cap))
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
  w, values = p.weights, p.disposition.values
  care = causal.topic_care(w.stakes_weight, values)
  evidence = [{**g, "push": sum(engine.evidence([p.arguments[i] for i in g["members"]], w, care))}
              for g in _evidence_groups(p.arguments)]
  expected = causal.causal_log_odds(p.causal, w.stakes_weight, values)
  stance = governor.Governor(p).stance()
  return {"stance": stance, "word": governor.stance_word(stance), "evidence": evidence, "expected": expected,
          "outcomes": [{"name": name, "effect": effect, "care": cares, "push": push}
                       for name, (effect, cares, push) in causal.expected_impact(p.causal, w.stakes_weight, values).items() if effect],
          "care": care, "weights": _numbers(w)}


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
  return {"identity": vars(p.identity), "kahan": d.kahan,
          "institutional_trust": d.institutional_trust, "messengers": p.relations.messengers, "people": p.relations.people,
          "knowledge": [{"fact": k.fact, "source": k.source, "trust": k.trust} for k in p.knowledge], "grounding": d.grounding, "note": p.note,
          "reasons": [{"claim": a.claim, "polarity": a.polarity, "topic": a.topic, "strength": a.strength,
                       "start": first.get(a.claim[:80], a.strength)} for a in p.arguments if a.source_role == layers.SEED]}


def _written(p, log_rows=()):
  return _mind("folder").render(_mind("governor").Governor(p), log_rows)


RUN_OUTCOMES = {"permanent jobs": {"wealth": .3, "ambition": .3, "altruism": .4}}
RUN_LATER = ("developer transparency", "local control")
FORMULAS = ("today", "run")


def _cares(p, formula):
  """(topic care, outcome care). "run" is the formula before 22 Dec: raw value ratings, no care on reasons, two outcomes fewer."""
  causal, w, v = _mind("causal"), p.weights, p.disposition.values
  if formula == "today":
    return causal.topic_care(w.stakes_weight, v), {n: causal.care(n, w.stakes_weight, v) for n in causal.OUTCOMES}
  rated = any(k in v for k in causal.VALUE_KEYS)
  out = {}
  for n, o in causal.OUTCOMES.items():
    if n not in RUN_LATER:
      stake = w.stakes_weight.get(o.topic, 0.0)
      out[n] = 0.5 * stake + 0.5 * sum(x * v.get(k, 0.0) for k, x in RUN_OUTCOMES.get(n, o.values).items()) if rated else stake
  return None, out


def stance_points(p, formula="today"):
  """Every reason, heard point and expected effect with its log-odds push; a chat's push is shared by -ln(1 - strength * care)."""
  causal, engine = _mind("causal"), _mind("engine")
  care, outcomes = _cares(p, formula)
  out = []
  for g in _evidence_groups(p.arguments):
    points = [p.arguments[i] for i in g["members"]]
    term = sum(engine.evidence(points, p.weights, care))
    parts = [-math.log(max(1e-12, 1 - a.strength * (1.0 if care is None else care.get(a.topic, 1.0)))) for a in points]
    for a, x in zip(points, parts):
      share = (x / sum(parts) if sum(parts) else 1 / len(points)) if g["heard"] else 1
      out.append({"part": "heard" if g["heard"] else "reasons", "topic": a.topic, "text": a.claim, "push": term * share,
                  "strength": a.strength, "who": a.source_person if g["heard"] else None, "trust": a.trust})
  for n, c in outcomes.items():
    o, effect = causal.OUTCOMES[n], p.causal.effect(causal.ROOT, n)
    out.append({"part": "causes", "topic": o.topic, "text": n, "push": round(o.valence * effect * c, 4), "effect": effect})
  return out


def topic_pushes(p, formula="today"):
  """topic -> log-odds pushes from reasons, heard points and effects."""
  out = {t: {"reasons": 0.0, "heard": 0.0, "causes": 0.0} for t in _mind("layers").TOPICS}
  for x in stance_points(p, formula):
    out[x["topic"]][x["part"]] += x["push"]
  return out


def _stance(pushes):
  return math.tanh(sum(sum(x.values()) for x in pushes.values()) / 2)


def _topic_care(p, formula):
  care, outcomes = _cares(p, formula)
  if care is not None:
    return care
  causal, layers = _mind("causal"), _mind("layers")
  mine = lambda t: [c for n, c in outcomes.items() if causal.OUTCOMES[n].topic == t]
  return {t: sum(mine(t)) / len(mine(t)) if mine(t) else p.weights.stakes_weight.get(t, 0.0) for t in layers.TOPICS}


def context_minds(request, sim):
  """Every resident's mind at the end of the run (or at the start), in the formula that gives what the run recorded."""
  meta = _meta(sim)
  if not meta:
    return _error(f"No saved run named {sim}.")
  start = request.GET.get("from") == "start"
  names = meta.get("persona_names", [])
  folders = {n: MIND_DIR / "personas" / n if start else Path(f"storage/{sim}/minds/{n}") for n in names}
  folders = {n: f for n, f in folders.items() if (f / "identity.json").exists()}
  if not folders:
    return _error("This run saved no minds." if not start else "There are no starting personas for this run.")
  try:
    minds = {n: _mind("layers").Persona.load(str(f)) for n, f in folders.items()}
    recorded = {} if start else {n: s for r in _read_jsonl(f"storage/{sim}/minds/stances.jsonl") for n, s in (r.get("stance") or {}).items()}
    pushes = {f: {n: topic_pushes(p, f) for n, p in minds.items()} for f in FORMULAS}
  except Unavailable as e:
    return _error(str(e), 503)
  matches = lambda f: all(abs(_stance(pushes[f][n]) - s) < 2e-4 for n, s in recorded.items() if n in minds)
  formula = next((f for f in FORMULAS if recorded and matches(f)), "today")
  word = _mind("governor").stance_word
  return JsonResponse({"formula": formula, "matches": not recorded or matches(formula),
                       "quiet_values": sorted(_mind("causal").UNMAPPED_VALUES), "agents": [{
    "name": n, "big_five": p.disposition.big_five, "trust": {o: r.get("trust", 0.5) for o, r in p.relations.people.items() if o in names},
    "values": p.disposition.values, "weights": _numbers(p.weights), "topic_weights": p.weights.stakes_weight,
    "points": stance_points(p, formula), "care": _topic_care(p, formula), "pushes": pushes[formula][n], "stance": _stance(pushes[formula][n]),
    "word": word(_stance(pushes[formula][n])), "recorded": recorded.get(n)} for n, p in minds.items()]})


MAP_MEMORIES = 400


def _by_meaning(vecs, fit):
  """Positions on the two principal axes of the first `fit` vectors (the reasons), the rest projected onto them, in -1..1."""
  import numpy as np
  base = vecs[:fit] if fit >= 3 else vecs
  mean = base.mean(0)
  axes = np.linalg.svd(base - mean, full_matrices=False)[2][:2]
  xy = np.pad((vecs - mean) @ axes.T, ((0, 0), (0, 2 - len(axes))))
  top = np.abs(xy[:fit] if fit >= 3 else xy).max(0)
  return np.clip(xy / np.where(top > 0, top, 1), -1, 1).round(4).tolist()


def _by_links(reasons, memories, links):
  """Reasons on a ring; each memory at the weighted middle of the reasons it bears on, nudged so they don't stack."""
  ring = lambda k: [math.cos(2 * math.pi * k / len(reasons) - math.pi / 2) * .85, math.sin(2 * math.pi * k / len(reasons) - math.pi / 2) * .85]
  pos = {r: ring(k) for k, r in enumerate(reasons)}
  for m in memories:
    near = [(pos[r], w) for a, r, w in links if a == m]
    angle, step = zlib.crc32(m.encode()) % 360 * math.pi / 180, .06 + zlib.crc32(m[::-1].encode()) % 100 / 1000
    mid = [sum(p[i] * w for p, w in near) / sum(w for _, w in near) * .7 for i in (0, 1)] if near else [0.0, 0.0]
    pos[m] = [mid[0] + math.cos(angle) * step, mid[1] + math.sin(angle) * step]
  return {k: [round(v, 4) for v in xy] for k, xy in pos.items()}


def context_mindmap(request, sim):
  """One resident's reasons and the memories that bear on them, laid out by meaning (or by their links when unsaved)."""
  meta, name = _meta(sim), request.GET.get("agent", "")
  if not meta or name not in meta.get("persona_names", []):
    return _error("That resident isn't in this run.")
  folder = MIND_DIR / "personas" / name if request.GET.get("from") == "start" else Path(f"storage/{sim}/minds/{name}")
  if not (folder / "identity.json").exists():
    return _error("No mind saved for this resident.")
  formula = request.GET.get("formula") if request.GET.get("formula") in FORMULAS else "today"
  try:
    points = stance_points(_mind("layers").Persona.load(str(folder)), formula)
  except Unavailable as e:
    return _error(str(e), 503)
  reasons = {f"reason:{x['text'].strip().lower()}": x for x in points if x["part"] != "causes"}
  rows = _read_jsonl(f"{folder}/graph.jsonl")
  nodes = {r["node"]: r for r in rows if "node" in r}
  memories = sorted((k for k, v in nodes.items() if v.get("kind") == "memory"), key=lambda k: -(nodes[k].get("importance") or 0))[:MAP_MEMORIES]
  saved, vecs = {}, folder / "graph_vecs.npz"
  if vecs.exists():
    import numpy as np
    with np.load(vecs) as z:
      for key in (k for k in z.files if k.startswith("ids")):
        saved.update(zip(z[key].tolist(), z["vecs" + key[3:]]))
  meaning = len(reasons) > 1 and all(r in saved for r in reasons)
  if meaning:
    memories = [m for m in memories if m in saved]
  keep = set(memories)
  links = [(r["link"][0], r["link"][1], r["w"]) for r in rows
           if "link" in r and r["link"][2] == "bears_on" and r["w"] > 0 and r["link"][0] in keep and r["link"][1] in reasons]
  if meaning:
    import numpy as np
    order = [*reasons, *memories]
    pos = dict(zip(order, _by_meaning(np.array([saved[k] for k in order], dtype=float), len(reasons))))
  else:
    pos = _by_links(list(reasons), memories, links)
  show = ("text", "created", "source", "importance")
  return JsonResponse({"by": "meaning" if meaning else "links",
                       "reasons": [{"id": k, **x, "xy": pos[k]} for k, x in reasons.items()],
                       "memories": [{"id": m, **{f: nodes[m].get(f) for f in show}, "xy": pos[m]} for m in memories],
                       "links": [[a, b, round(w, 3)] for a, b, w in links]})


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
  saved, first = Path(f"storage/{sim}/minds/{name}"), MIND_DIR / "personas" / name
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
    p = _mind("layers").Persona.load(str(folder))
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
    derived = _numbers(_mind("engine").starting_weights(p.disposition.big_five, p.weights.stakes_weight, {}, p.weights.drift_cap))
    mapped = {v for o in _mind("causal").OUTCOMES.values() for v in o.values}
    reply.update(files=notes.files(), written=_written(p, _read_jsonl(f"{folder}/mind_log.jsonl")),
                 moves=moves_stance(p), profile=_profile(p, folder), rank_only=sorted(set(p.disposition.values) - mapped),
                 older_weights=[k for k, v in _numbers(p.weights).items() if v != derived[k]],
                 recorded={"stance": recorded[-1][0], "time": recorded[-1][1]} if recorded else None,
                 arguments=[{k: getattr(a, k) for k in ("claim", "topic", "polarity", "source_role", "source_person", "t", "trust")}
                            for a in p.arguments])
  return JsonResponse(reply)


KINDS = {
  "meet": "Meeting someone: talk or not", "look": "Looking in memory before answering", "turn": "Saying the next line",
  "closing": "Last line as the other leaves", "review_points": "After a chat: listing their points",
  "review": "After a chat: private review", "reflect": "Night: thinking someone over", "ledger": "Night: promises and reasons",
  "topics": "Night: naming memory topics", "day": "Night: new status and plan", "morning": "Morning: planning the day",
  "free": "Free time: where to go", "summarize_conversation": "Summing up the chat",
  "planning_thought_on_convo": "What to plan after a chat", "memo_on_convo": "What stood out in a chat",
  "event_poignancy": "Scoring how much an event matters", "chat_poignancy": "Scoring how much a chat matters",
  "event_triple": "Turning an event into a memory entry", "decide_to_react": "Wait or carry on near someone",
  "action_sector": "Picking a building", "action_arena": "Picking a room", "action_game_object": "Picking an object",
  "pronunciatio": "Picking an emoji", "act_obj_desc": "Describing an object in use",
  "act_obj_event_triple": "Turning an object into a memory entry", "task_decomp": "Splitting a task into steps",
  "wake_up_hour": "Morning: picking a wake-up time", "daily_plan": "Morning: planning the first day",
  "generate_hourly_schedule": "Morning: filling in the hours", "datacenter_stance": "Stance check by a judge"}
OWN = list(KINDS)[:12]
OPERATION = re.compile(r"^run_gpt_(?:prompt_|generate_)?")
EVENT = re.compile(r"^You see: .*\n(.*)", re.M)
NIGHT = (("ledger", "onight you thought this over about "), ("topics", "These memories of yours seem to go together:"),
         ("reflect", " is over. Today you talked with "), ("reflect", " that you didn't expect?"))


def prompt_kind(source, operation, text):
  name = OPERATION.sub("", operation or "")
  if name == "iterative_chat_utt":
    return "look" if source == "desk" else "closing" if " is leaving now: this is " in text else "turn"
  if name == "mind_review":
    return "review_points" if "## Your task\nGo through what " in text else "review"
  if name == "desk":
    if "Choose what to do next." in text:
      event = (EVENT.search(text) or ["", ""])[1]
      return "morning" if event.startswith("A new day is starting") else "free" if event.startswith("You have some free time") else "meet"
    return next((kind for kind, words in NIGHT if words in text), "desk")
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
