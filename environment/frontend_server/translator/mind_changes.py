"""A resident's logged belief changes in plain words, each with what caused it."""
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


def _cause_text(target, old, new):
  src, dst = target.split(" -> ")
  sign, sure = new
  belief = f"{_end(src, True)} means {_end(dst, sign > 0)}".capitalize()
  if old is None:
    return f"{belief}: a new belief"
  return f"{belief}: {'changed their mind' if old[0] != sign else f'{_more(old[1], sure)} sure'}"


def _quote(text):
  return f"“{text.strip()}”"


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


def _why(row, who, line, args, news, chats):
  cause, reason = (row.get("causes") or [""])[0], row.get("reason") or ""
  named, night = BECAUSE.search(reason), cause.startswith("reflection:")
  if named and IDLE_DAYS.match(named[1]):
    return f"as it had been {named[1]}"
  if row["action"] == "trust" and named:
    who, line = row["target"], named[1]
  elif named or night:
    who, line = _said_by(named[1] if named else NOTE.sub("", reason), args, news)
  if who and line:
    return f"because {'the paper' if who == PAPER else _first(who)} said: {_quote(line)}"
  if cause.startswith("conversation@"):
    met = chats.get(cause.partition("@")[2])
    lead, line = f"after talking with {met}" if met else "after a chat", line or NOTE.sub("", reason)
    return f"{lead}, they thought: {_quote(line)}" if line else lead
  return f"thinking it over{' at night' if night else ''}{f': {_quote(line)}' if line else ''}"


def belief_changes(name, log, args, news=(), talks=()):
  """[{t, what, why}] for every change that took hold; points they dismissed and refused changes are left out."""
  chats = {c.get("time"): " and ".join(_first(s) for s in c["speakers"] if s != name) for c in talks if name in c.get("speakers", ())}
  heard, out = _Heard(args), []
  for row in log:
    action, target, old, new = (row.get(k) for k in ("action", "target", "old", "new"))
    if not row.get("ok") or action not in ("heard", "reweigh", "cause", "trust"):
      continue
    who = line = None
    if action == "heard":
      if old is None and str(row.get("reason")).startswith("dismissed: "):
        continue
      arg = heard.add(new) if old is None else heard.move(old, new, row.get("t"), lambda a, target=target: a.get("source_role") == "other" and a.get("topic") == target)
      who, line = arg.get("source_person"), arg.get("line") or arg.get("claim")
      source = "Read in the paper" if who == PAPER else f"Heard from {_first(who)}" if who else "Heard"
      counts = f"counts {next(word for top, word in LEVELS if new < top)}" if old is None else f"now counts {_more(old, new)}"
      what = f"{source}: {TOPICS.get(target, target)}, {counts}"
    elif action == "reweigh":
      arg = heard.move(old, new, row.get("t"), lambda a, target=target: a.get("claim", "")[:80] == target)
      claim = arg.get("claim", target).strip().rstrip(".")
      whose = f" (from {'the paper' if arg['source_person'] == PAPER else _first(arg['source_person'])})" if arg.get("source_role") == "other" and arg.get("source_person") else ""
      what = f"{claim[:1].upper()}{claim[1:]}{whose}: counts {_more(old, new)}"
    elif action == "cause":
      what = _cause_text(target, old, new)
    else:
      word = TRUST_WORD.match(row.get("reason") or "")
      what = f"Trust in {_first(target)}: {word[1] if word else ('a bit ' if abs(new - old) < .1 else '') + _more(old, new)}"
    if (old or 0) != new:
      out.append({"t": row.get("t"), "what": what, "why": _why(row, who, line, args, news, chats)})
  return out
