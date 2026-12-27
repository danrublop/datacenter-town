"""What a resident did over a run, one event at a time, each with its steps and how far it moved their stance."""
import re

from translator.dashboard import GAME_TIME, _mentions, _read_json, _read_jsonl, _when, _whispers
from translator.activity_timeline import place_of
from translator.mind_changes import BECAUSE, TOPICS, TRUST_WORD, _first, belief_changes, level

TOLD = re.compile(r'told me (.*): ".*"(?: I didn\'t buy it\.)?$', re.S)
AGAIN = re.compile(r"^(?:dismissed|heard again(?:, [^:]+)?|heard before, nothing new): ")
HALVED = re.compile(r" \[x([\d.]+): (.*)\]$")
LEDGER_LEFT = (("settled", "settled"), ("lapsed", "lapsed"))
DID = {"read": "Read notes on", "open": "Opened", "search": "Searched for", "reflect": "Thought", "plan": "Planned", "write": "Wrote", "note": "Noted",
       "go": "Chose to go to", "talk": "Chose to talk with"}
KIND = {"reflect": "thought", "plan": "plan", "write": "plan", "note": "plan"}
ORDER = ("night", "thought", "plan", "go", "paper", "whisper", "chat")


def _names(who):
  return " and ".join(map(_first, who))


def _cap(text):
  return text[:1].upper() + text[1:]


def _line(text, tag="", note="", push=None, quote="", at=None):
  return {"text": text, "tag": tag, "note": note, "push": push, "quote": quote, **({"at": at.strftime(GAME_TIME)} if at else {})}


def _event(at, kind, what, who=(), causes=(), steps=(), **more):
  return {"at": at, "kind": kind, "what": what, "who": list(who), "causes": set(causes), "steps": list(steps), "push": None, **more}


def _step(title, lines):
  return [{"title": title, "lines": lines}] if lines else []


def _mine(event, row):
  cause = (row.get("causes") or [None])[0]
  if cause:
    return cause in event["causes"]
  return row["action"] == "trust" and event["at"] == _when(row.get("t")) and row["target"] in event["who"]


def _points(rows, claims, moved):
  """Every point they went over after a talk: how much it counts for them now, or why it was set aside."""
  thought = max((i for i, (_, r) in enumerate(rows) if r["action"] == "think"), default=-1)
  before, after = ([(p, r) for p, r in part if r["action"] == "heard"] for part in (rows[:thought + 1], rows[thought + 1:]))
  out = []
  for _, r in before:
    why, _, point = (r.get("reason") or "").rpartition(": ")
    out.append(_line(_cap(point), "set aside", _cap(why)))
  for i, (place, r) in enumerate(after):
    reason, claim = r.get("reason") or "", claims.get(i) or TOPICS.get(r["target"], r["target"])
    halved = HALVED.search(reason)
    why = AGAIN.sub("", HALVED.sub("", reason))
    if halved:
      why = f"{why.rstrip('.')}. Counted ×{halved[1]}: {halved[2]}."
    out.append(_line(_cap(claim), "set aside" if not r["ok"] else "not at all" if not r["new"] else level(r["new"]), _cap(why),
                     moved[place]["push"] if place in moved else None))
  return out


def _beliefs(rows, moved):
  out = []
  for place, r in rows:
    if r["action"] not in ("reweigh", "cause"):
      continue
    c = moved.get(place)
    if c:
      cause = c["cause"]
      out.append(_line(c["belief"] + (f" ({c['source']})" if c["source"] else ""), c["change"], "" if cause["quote"] else cause["lead"],
                       c["push"], f"{cause['lead']}: “{cause['quote']}”" if cause["quote"] else ""))
    elif not r["ok"]:
      out.append(_line(_cap(r["target"]), "refused", _cap(r.get("reason") or "")))
  return out


def _trust(rows, moved, who=()):
  out, seen = [], set()
  for place, r in rows:
    if r["action"] != "trust":
      continue
    seen.add(r["target"])
    c, reason = moved.get(place), r.get("reason") or ""
    said = BECAUSE.search(reason)
    note = TRUST_WORD.sub("", BECAUSE.sub("", reason)).strip()
    out.append(_line(f"In {_first(r['target'])}", c["change"] if c else "refused", _cap(note or said[1]), quote=f"“{said[1]}”" if said and note else ""))
  return out + [_line(f"In {_first(n)}", "no change") for n in who if n not in seen]


def _judged(rows):
  labels = [x for _, r in rows if r["action"] == "judge" for x in ((r.get("new") or {}).get("labels") or {}).values()]
  return [_line(_cap(TOPICS.get(x.get("topic"), x.get("topic") or "a change")), x.get("side") or "", _cap(x.get("why") or "")) for x in labels]


def _stance(rows):
  score = lambda s: round((s + 1) * 50)
  return [_line(f"{score(r['old'])} → {score(r['new'])}", "", _cap(r.get("reason") or ""), round(50 * (r["new"] - r["old"]), 4)) for _, r in rows if r["action"] == "stance"]


def _reviewed(event, rows, moved, claims):
  """The event's own rows of the log as steps, and how far they moved the stance."""
  chat, reviewed = event["kind"] == "chat", any(r["action"] == "think" for _, r in rows)
  stance = _stance(rows)
  event["push"] = round(sum(x["push"] for x in stance), 4) if stance else None
  event["steps"] += [
    *_step("Thought", [_line(r["new"]) for _, r in rows if r["action"] == "think"]),
    *_step("Went over", [_line(x) for _, r in rows if r["action"] == "reflect_review" for x in r["new"].get("items") or []]),
    *_step("Points heard", _points(rows, claims, moved)), *_step("Judge's labels", _judged(rows)),
    *_step("Beliefs", _beliefs(rows, moved)), *_step("Trust", _trust(rows, moved, event["who"] if chat and reviewed else ())),
    *_step("Stance", stance)]


def _chats(name, talks):
  for c in talks:
    if name not in c.get("speakers", ()):
      continue
    who, place, turns = [s for s in c["speakers"] if s != name], place_of(c.get("location")), c.get("utterances") or []
    parts = [f"Talked with {_names(who)}" + (f" at {place}" if place else ""), f"{len(turns)} line{'' if len(turns) == 1 else 's'}",
             *([f"{c['duration_min']} min"] if c.get("duration_min") else [])]
    yield _event(_when(c.get("time")), "chat", ", ".join(parts), who, [f"conversation@{c.get('time')}"], turns=turns)


def _nights(log, nodes):
  text = lambda i: nodes.get(i, {}).get("text", i)
  for r in log:
    if r.get("action") != "reflect":
      continue
    ledger = next((x for x in log if x.get("action") == "ledger" and (x.get("t"), x.get("on")) == (r.get("t"), r.get("on"))), {})
    items = [_line(x, "new") for x in ledger.get("new") or []] + [_line(text(i), word) for key, word in LEDGER_LEFT for i in ledger.get(key) or []]
    yield _event(_when(r.get("t")), "night", f"Thought over yesterday's talks with {_first(r['on'])}", [r["on"]], [r.get("id")],
                 _step("Reflection", [_line(r.get("text") or "")]) + _step("Between them", items))


def _choices(desk):
  """What they did at their desk: a thought, a plan or where to go; a moment they let pass is left out."""
  for r in desk:
    trace = [(k, s) for k, s in enumerate(r.get("trace") or []) if s.get("verb") in DID and not s.get("rejected")]
    verb, arg = (r.get("action") or ["", ""])[:2]
    main = next((s for want in ("reflect", "plan", "write", "note") for _, s in trace if s["verb"] == want), None) or ({"verb": "go", "arg": arg} if verb == "go" else None)
    if not main:
      continue
    lines = [_line(f"{DID[s['verb']]} {s['arg'].removeprefix('people/').removesuffix('.md')}" if s["verb"] in ("read", "open", "search", "go", "talk") else _cap(s["arg"])) for _, s in trace if s.get("arg")]
    yield _event(_when(r["t"]), KIND.get(main["verb"], "go"), f"{DID[main['verb']]}{' ' if main['verb'] == 'go' else ': '}{main['arg']}", [],
                 [f"note:{r['t']}:{k}" for k, _ in trace], _step("Steps", lines))


def _brought_up(name, whisper, mentions):
  return [_line(f"With {_names(s for s in m['speakers'] if s != name)}", quote=f"“{x['quote']}”", at=_when(m.get("time")))
          for m in mentions for x in m.get("mentions") or [] if x.get("whisper_id") == whisper.get("id") and x.get("speaker") == name]


def _news(name, news, whispers, mentions, changes, log):
  for r in news:
    lead, _, item = r["text"].partition(": ")
    if not item:
      lead, item = "", r["text"]
    verb = lead.split()[1] if lead.startswith("You ") else "read"
    whisper = next((w for w in whispers if w.get("text") == r["text"]), {})
    made = [_line(c["full"], push=c["push"], at=_when(log[c["place"]].get("t"))) for c in changes if c["cause"]["paper"] == r["text"]]
    yield _event(_when(r.get("time")), "paper", f"{_cap(verb)}: {item}", [], [],
                 _step("The item", [_line(r["text"])]) + _step("What it changed", made) + _step("Brought it up", _brought_up(name, whisper, mentions)))


def _heard_whispers(name, news, whispers, mentions):
  read = {r["text"] for r in news}
  for w in whispers:
    if w.get("text") in read:
      continue
    given = {n: _when(x.get("time")) for n, x in (w.get("received") or {}).items()}
    told = {n: (m, x) for m in reversed(mentions) for x in m.get("mentions") or [] if x.get("whisper_id") == w.get("id") for n in x.get("new_hearers") or []}
    if name not in given and name not in told:
      continue
    way, at_whom, seen = [], name, set()
    while at_whom in told and at_whom not in given and at_whom not in seen:
      seen.add(at_whom)
      m, x = told[at_whom]
      way.insert(0, _line(f"{_first(x['speaker'])} told {_first(at_whom)}", note=x.get("how") or "", quote=f"“{x['quote']}”", at=_when(m.get("time"))))
      at_whom = x["speaker"]
    if at_whom in given:
      way.insert(0, _line(f"Whispered to {_first(at_whom)}", at=given[at_whom]))
    by = [] if name in given else [told[name][1]["speaker"]]
    yield _event(given.get(name) or _when(told[name][0].get("time")), "whisper", f"Heard {f'from {_names(by)}' if by else 'a whisper'}: {w['text']}", by, [],
                 _step("The whisper", [_line(w["text"])]) + _step("How it reached them", way) + _step("Passed it on", _brought_up(name, w, mentions)))


def happened(sim, name):
  """Every event of a resident's run in time order; None if the run kept no log of their mind."""
  folder = f"storage/{sim}/minds/{name}"
  log = _read_jsonl(f"{folder}/mind_log.jsonl")
  if not log:
    return None
  from translator.context import change_pushes
  args = [r for r in _read_jsonl(f"{folder}/beliefs.jsonl") if r.get("kind") == "argument"]
  nodes = {r["node"]: r for r in _read_jsonl(f"{folder}/graph.jsonl") if "node" in r}
  news = [r for r in _read_jsonl(f"storage/{sim}/minds/news.jsonl") if r.get("name") == name]
  talks, whispers, mentions = _read_jsonl(f"storage/{sim}/experiment/conversations.jsonl"), _whispers(sim), _mentions(sim, 0)
  pushes = change_pushes(sim, _read_json(f"storage/{sim}/reverie/meta.json", {}).get("persona_names", []), name)
  changes = belief_changes(name, log, args, [r["text"] for r in news], talks, pushes)
  events = [*_nights(_read_jsonl(f"{folder}/graph_log.jsonl"), nodes), *_choices(_read_jsonl(f"{folder}/desk.jsonl")),
            *_news(name, news, whispers, mentions, changes, log), *_heard_whispers(name, news, whispers, mentions), *_chats(name, talks)]
  moved, out = {c["place"]: c for c in changes}, []
  for e in sorted((e for e in events if e["at"]), key=lambda e: (e["at"], ORDER.index(e["kind"]))):
    claims = {int(i.rpartition(":")[2]): m[1] for i, n in nodes.items() if e["kind"] == "chat" and i.startswith(f"told:{e['at']}:") and (m := TOLD.search(n.get("text") or ""))}
    _reviewed(e, [(p, r) for p, r in enumerate(log) if _mine(e, r)], moved, claims)
    out.append({**{k: v for k, v in e.items() if k != "causes"}, "at": e["at"].strftime(GAME_TIME)})
  return out
