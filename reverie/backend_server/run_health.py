"""python run_health.py <run folder>: what went wrong in a run without stopping it; exits 1 if anything did."""
import glob
import json
import os
import re
import sys
from collections import defaultdict
from types import SimpleNamespace as NS

from mind.v2 import says_again

MOST_FALLBACKS = 0.02
MINUTES_TO_LEAVE = 15
NEVER_FALLS_BACK = ("run_gpt_prompt_daily_plan",)
CANNED = ("read a book from 8:00 am to 12:00 pm", "take a nap from 1:00 pm to 4:00 pm", "relax and watch TV from 7:00 pm to 8:00 pm")
CHANGES = ("reweigh", "cause", "trust")
FIT_CHECKED = ("reweigh", "cause")


def rows(*path):
  """The rows of a JSON-lines file; none if the run has no such file."""
  path = os.path.join(*path)
  if not os.path.exists(path):
    return []
  with open(path, encoding="utf-8") as f:
    return [json.loads(line) for line in f if line.strip()]


def fallbacks(folder):
  """({prompt type: (times code answered instead of the model, times asked)}, times asked in all)."""
  asked, fell = defaultdict(set), defaultdict(int)
  for r in rows(folder, "experiment", "llm_calls.jsonl"):
    if r.get("kind") == "chat":
      asked[r["operation"]].add((r["step"], r["agent"], r["request"]["sha256"]))
      fell[r["operation"]] += r["provider"] == "fail_safe"
  return {op: (n, len(asked[op])) for op, n in fell.items() if n}, sum(map(len, asked.values()))


def day_plans(folder):
  """[(resident, day, plan)] of every day planned."""
  found = []
  for path in sorted(glob.glob(os.path.join(glob.escape(folder), "personas", "*", "bootstrap_memory", "associative_memory", "nodes.json"))):
    with open(path, encoding="utf-8") as f:
      found += [(n["subject"], n["created"][:10], n["description"]) for n in json.load(f).values() if n["predicate"] == "plan" and n["description"].startswith(f"This is {n['subject']}'s plan for ")]
  return found


def shut_in(folder):
  """Each time someone was inside a closed place, but for those who left within MINUTES_TO_LEAVE of its closing."""
  breaks, found = [b for b in rows(folder, "rule_breaks.jsonl") if b["rule"] == "closed"], []
  for k, b in enumerate(breaks):
    if b["event"] == "start":
      left = next((e["time"] for e in breaks[k + 1:] if e["event"] == "end" and (e["persona"], e["place"]) == (b["persona"], b["place"])), "never")
      closes = f"{b['time'][:11]}{b['detail'].rsplit('-', 1)[1].rstrip(')')}"
      if not f"{closes}:00:00" <= b["time"] <= left <= f"{closes}:{MINUTES_TO_LEAVE}:00":
        found.append(b)
  return found


def read(folder):
  """Everything the report counts, read from a run's own files."""
  fell, asked = fallbacks(folder)
  plans = day_plans(folder)
  h = NS(folder=folder, fallbacks=fell, asked=asked, plans=len(plans), canned=[p for p in plans if any(c in p[2] for c in CANNED)],
         went=0, refused_places=[], repeats=[], told_apart=[], refused_changes=[], own_cause=[], unchecked=[], changes=[])
  chosen = set()
  for name in sorted(os.listdir(os.path.join(folder, "minds"))) if os.path.isdir(os.path.join(folder, "minds")) else ():
    for moment in rows(folder, "minds", name, "desk.jsonl"):
      if (moment.get("action") or [None])[0] == "go":
        chosen.add((name, moment["t"][:10], moment["action"][1].lower()))
      for row in moment.get("trace") or ():
        h.went += row.get("verb") == "go"
        known = re.search(r"Places: (.*?)\.?$", row.get("result") or "") if row.get("verb") == "go" and row.get("rejected") else None
        h.refused_places += [(name, moment["t"], place) for place in (known[1].split(", ") if known else ()) if place and place.lower() in row["answer"].lower()]
    log = rows(folder, "minds", name, "mind_log.jsonl")
    for r in (r for r in log if r["action"] == "judge" and r["target"] == "points"):
      kept = defaultdict(list)
      for k, a in r["new"]["labels"].items():
        if (a["about_datacenter"], a["new"]) == ("yes", "yes") and a["side"] != "neither" and a["topic"] != "none" and not says_again(r["new"]["labels"], k):
          kept[a["topic"], a["side"]].append(a)
      for key, same in kept.items():
        if len(same) > 1:
          (h.told_apart if all("again" in a for a in same) else h.repeats).append((name, r["t"], key, [a["why"] for a in same]))
    checked = {r["t"] for r in log if r["action"] == "judge" and r["target"] in ("changes", "reflection")}
    for r in (r for r in log if r["action"] in CHANGES):
      h.changes.append((name, r))
      if not r["ok"]:
        h.refused_changes.append((name, r))
        continue
      if r["action"] == "reweigh" and r["reason"].partition(" [because: ")[2].rstrip("]")[:80] == r["target"]:
        h.own_cause.append((name, r))
      if r["action"] in FIT_CHECKED and r["t"] not in checked:
        h.unchecked.append((name, r))
  h.homes = [b for b in rows(folder, "rule_breaks.jsonl") if b["event"] == "start" and b["rule"] == "private home"
             and (b["persona"], b["time"][:10], b["place"].lower()) not in chosen]
  h.closed = shut_in(folder)
  h.failures = lambda: failures(h)
  return h


def failures(h):
  """One line for each fault found."""
  out = [f"{op}: code answered {n} of {asked} times" for op, (n, asked) in h.fallbacks.items() if op in NEVER_FALLS_BACK or n > MOST_FALLBACKS * asked]
  out += ["no model calls were logged, so fallbacks cannot be counted"] if not h.asked else []
  out += [f"canned plan: {name} on {day}" for name, day, _ in h.canned]
  out += [f"uninvited: {b['persona']} in {b['place']} at {b['time']}, not chosen at the desk" for b in h.homes]
  out += [f"closed: {b['persona']} in {b['place']} at {b['time']}, {b['detail']}" for b in h.closed]
  out += [f"refused a real place: {name} asked for {place} at {t}" for name, t, place in h.refused_places]
  out += [f"counted twice in one talk: {name} at {t}, {side} on {topic}: {' / '.join(whys)}" for name, t, (topic, side), whys in h.repeats]
  out += [f"no new cause: {name} at {r['t']}, {r['target']} moved because of itself" for name, r in h.own_cause]
  return out + [f"change made without a check that it fits: {name} at {r['t']}, {r['target']}" for name, r in h.unchecked]


def report(h):
  """The report as text: the counts, every change with its cause, then each failure."""
  lines = [f"Run health of {os.path.basename(os.path.normpath(h.folder))}",
           f"fallbacks: {sum(n for n, _ in h.fallbacks.values())} of {h.asked} asks" + "".join(f"\n  {op}: {n} of {asked}" for op, (n, asked) in sorted(h.fallbacks.items())),
           f"day plans: {h.plans}, {len(h.canned)} canned",
           f"others' homes: {len(h.homes)} entered uninvited and unchosen",
           f"closed places: entered or stayed in {len(h.closed)} times",
           f"go: {h.went} asked, {len(h.refused_places)} refused though the place is real",
           f"belief changes: {len(h.changes)}, {len(h.refused_changes)} refused, {len(h.unchecked)} unchecked; {len(h.repeats)} repeats counted twice"]
  lines += [f"told apart: {name} at {t}, {side} on {topic}: {' / '.join(whys)}" for name, t, (topic, side), whys in h.told_apart]
  for name, r in h.changes:
    why, _, cited = r["reason"].partition(" [because: ")
    lines.append(f"  {name} {r['t']} {r['action']} {r['target']}: " + (f"{r['old']} -> {r['new']}" if r["ok"] else "refused") + f' | "{cited.rstrip("]")}" | {why[:200]}')
  failed = h.failures()
  return "\n".join(lines + [f"FAIL {f}" for f in failed] + [f"{len(failed)} failures" if failed else "healthy"])


if __name__ == "__main__":
  if len(sys.argv) != 2 or not os.path.isdir(sys.argv[1]):
    print(__doc__)
    sys.exit(2)
  health = read(sys.argv[1])
  print(report(health))
  sys.exit(bool(health.failures()))
