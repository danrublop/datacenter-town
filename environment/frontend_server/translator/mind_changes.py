"""A resident's logged belief changes in plain words, each with what caused it and how far it moved the stance."""
import re

PAPER = "the local paper"
TOPICS = {"water": "water", "bills": "bills", "jobs_tax": "jobs and taxes", "noise_property": "noise and property",
          "developer": "the developer", "environment": "the environment"}
LEVELS = ((.35, "a little"), (.65, "somewhat"), (2, "a lot"))
BECAUSE = re.compile(r"\[because: (.*?)\](?: \[asked [^\]]*\])?$", re.S)
NOTE = re.compile(r"(?: \[[^\[\]]*\]| \((?:for|against), from [^)]*\))+$")
TRUST_WORD = re.compile(r"((?:much|a bit) (?:more|less)): ")
IDLE_DAYS = re.compile(r"\d+ days since they last talked$")


def _first(name):
  return name.split()[0] if name else ""


def _more(old, new):
  return "more" if new > old else "less"


def _end(node, up):
  low, high = ("lower", "higher") if re.search("level|bills|values", node) else ("less", "more")
  return f"{high if up else low} {node}"


def _link(target, old, new):
  """(the belief, how it changed) for a link between two things."""
  src, dst = target.split(" -> ")
  sign, sure = new
  belief = f"{_end(src, True)} means {_end(dst, sign > 0)}".capitalize()
  return belief, "new" if old is None else "changed" if old[0] != sign else f"{_more(old[1], sure)} sure"


def _from(who):
  return f"from {'the paper' if who == PAPER else _first(who)}" if who else ""


class _Heard:
  """Every reason they hold, at the strength it had when each row was logged."""

  def __init__(self, args):
    self.told = iter([a for a in args if a.get("source_role") == "other"])
    self.held = [{"arg": a, "strength": None} for a in args if a.get("source_role") != "other"]

  def add(self, strength):
    arg = next(self.told, None)
    if arg:
      self.held.append({"arg": arg, "strength": strength})
    return arg or {}

  def move(self, old, new, at, fits):
    hits = [h for h in self.held if fits(h["arg"]) and h["strength"] in (None, old)]
    hit = max(hits, key=lambda h: h["arg"].get("t") == at, default=None)
    if hit:
      hit["strength"] = new
    return hit["arg"] if hit else {}


def _said_by(quote, args, news):
  """(who said it, the line) for a cause the log names in words."""
  arg = next((a for a in args if a.get("source_role") == "other" and quote in (a.get("claim"), a.get("line"))), None)
  if arg:
    return arg.get("source_person"), arg.get("line") or arg["claim"]
  return (PAPER, quote) if any(quote in text for text in news) else (None, quote)


def _cause(row, who, line, args, news, chats):
  """What set a change off: kind person, paper, night or thought, and a key that every change from the same cause shares."""
  cause, reason = (row.get("causes") or [""])[0], row.get("reason") or ""
  named, night = BECAUSE.search(reason), cause.startswith("reflection:")
  if named and IDLE_DAYS.match(named[1]):
    return {"key": f"idle:{named[1]}", "kind": "thought", "who": None, "lead": named[1], "quote": ""}
  if row["action"] == "trust" and named:
    who, line = row["target"], named[1]
  elif named or night:
    who, line = _said_by(named[1] if named else NOTE.sub("", reason), args, news)
  line = (line or "").strip()
  if who == PAPER and line:
    item = next((text for text in news if line in text), line)
    return {"key": f"paper:{item}", "kind": "paper", "who": None, "lead": "The paper said", "quote": line}
  if who and line:
    return {"key": f"said:{who}:{line}", "kind": "person", "who": who, "lead": f"{_first(who)} said", "quote": line}
  line = line or NOTE.sub("", reason).strip()
  if night:
    return {"key": f"night:{cause.rpartition(':')[2]}", "kind": "night", "who": None, "lead": "Thinking it over at night", "quote": line}
  met = chats.get(cause.partition("@")[2]) if cause.startswith("conversation@") else None
  lead = f"After talking with {met}" if met else "After a chat" if cause.startswith("conversation@") else "Thinking it over"
  return {"key": f"thought:{cause}", "kind": "thought", "who": None, "lead": lead, "quote": line}


def belief_changes(name, log, args, news=(), talks=(), pushes=None):
  """Every change that took hold, with its push in points out of 100 (pushes: {place in the log: points}); dismissed points and refused changes are left out."""
  chats = {c.get("time"): " and ".join(_first(s) for s in c["speakers"] if s != name) for c in talks if name in c.get("speakers", ())}
  heard, out = _Heard(args), []
  for place, row in enumerate(log):
    action, target, old, new = (row.get(k) for k in ("action", "target", "old", "new"))
    if not row.get("ok") or action not in ("heard", "reweigh", "cause", "trust"):
      continue
    who = line = None
    source = ""
    if action == "heard":
      if old is None and str(row.get("reason")).startswith("dismissed: "):
        continue
      arg = heard.add(new) if old is None else heard.move(old, new, row.get("t"), lambda a, target=target: a.get("source_role") == "other" and a.get("topic") == target)
      who, line = arg.get("source_person"), arg.get("line") or arg.get("claim")
      topic, source = TOPICS.get(target, target), _from(who)
      belief, change = topic[:1].upper() + topic[1:], "new" if old is None else _more(old, new)
      lead = "Read in the paper" if who == PAPER else f"Heard {source}".strip()
      full = f"{lead}: {topic}, " + (f"counts {next(word for top, word in LEVELS if new < top)}" if old is None else f"now counts {change}")
    elif action == "reweigh":
      arg = heard.move(old, new, row.get("t"), lambda a, target=target: a.get("claim", "")[:80] == target)
      claim = arg.get("claim", target).strip().rstrip(".")
      source = _from(arg.get("source_person")) if arg.get("source_role") == "other" else ""
      belief, change = claim[:1].upper() + claim[1:], _more(old, new)
      full = f"{belief}{f' ({source})' if source else ''}: counts {change}"
    elif action == "cause":
      belief, change = _link(target, old, new)
      full = f"{belief}: {({'new': 'a new belief', 'changed': 'changed their mind'}).get(change, change)}"
    else:
      word = TRUST_WORD.match(row.get("reason") or "")
      belief, change = _first(target), word[1] if word else ("a bit " if abs(new - old) < .1 else "") + _more(old, new)
      full = f"Trust in {belief}: {change}"
    if (old or 0) != new:
      out.append({"t": row.get("t"), "belief": belief, "source": source, "change": change, "full": full, "trust": action == "trust",
                  "push": (pushes or {}).get(place), "cause": _cause(row, who, line, args, news, chats)})
  return out
