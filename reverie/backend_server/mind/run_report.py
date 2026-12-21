"""After a run: what the minds did, and the run's model calls as training data.

  python -m mind.run_report report <storage/stg-run> [<storage/stg-other> ...]   one column per run
  python -m mind.run_report export <storage/stg-run> [out.jsonl]                  chat-format JSONL

report reads the run's minds/ and experiment/ files: conversations (length, how much each repeats
earlier talks), stances (start, end), turns (what was offered, which inner steps ran), the memory graphs
(kinds, duplicates seen, reflections, ledger items open and settled) and the nightly log (reflections
and ledger answers dropped as ungrounded, reasons reweighed overnight).

export needs the run's model calls with prompts (utils.py cognitive_trace_enabled and
cognitive_trace_capture_prompts both True): experiment/llm_calls.jsonl. Each call becomes
{"messages": [..., {"role": "assistant", ...}], "kind", "agent", "time"}, kind read from the prompt.
Routine planner calls are left out unless --all.
"""
import json
import os
import re
import sys
from collections import Counter

KINDS = [("inner", "can look into what comes to mind, or just answer"),   # before "turn": its page holds the turn
         ("turn", "Here is the memory that is in"),
         ("review", "Go over it privately and honestly"),
         ("reflect", "Think it over honestly, in your own words"),
         ("ledger", "\"settled\":"),
         ("desk", "Answer with exactly ONE line, one of:")]


def rows(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def trigrams(text):
    w = re.findall(r"[a-z']+", text.lower())
    return {tuple(w[i:i + 3]) for i in range(len(w) - 2)}


def repetition(convs):
    """Per conversation: the share of its word trigrams already said in an earlier conversation."""
    seen, out = set(), []
    for c in convs:
        t = set().union(*[trigrams(u[1]) for u in c.get("utterances") or [] if len(u) >= 2] or [set()])
        out.append(round(len(t & seen) / len(t), 3) if t else 0.0)
        seen |= t
    return out


def mean(xs):
    return round(sum(xs) / len(xs), 3) if xs else None


def summarize(sim):
    m, ex = os.path.join(sim, "minds"), os.path.join(sim, "experiment")
    convs = rows(os.path.join(ex, "conversations.jsonl"))
    rep = repetition(convs)
    half = len(rep) // 2
    out = {"conversations": len(convs),
           "lines per conversation": mean([len(c.get("utterances") or []) for c in convs]),
           "repeats earlier talk (first half)": mean(rep[:half]),
           "repeats earlier talk (second half)": mean(rep[half:])}
    st = rows(os.path.join(m, "stances.jsonl"))
    people = sorted(d for d in os.listdir(m) if os.path.isdir(os.path.join(m, d))) if os.path.isdir(m) else []
    for p in people:
        path = [r["stance"][p] for r in st if p in (r.get("stance") or {})]
        out[f"{p}: stance start -> end"] = f"{path[0]:+.3f} -> {path[-1]:+.3f}" if path else None
        turns = rows(os.path.join(m, p, "turns.jsonl"))
        steps = Counter(t["verb"] or "?" for r in turns for t in r.get("trace") or [])
        offered = sum(bool(r.get("cues")) for r in turns)
        out[f"{p}: turns, offered something"] = f"{len(turns)}, {offered}"
        out[f"{p}: inner steps"] = dict(steps) or {}
        out[f"{p}: valid inner steps"] = mean([t["valid"] for r in turns for t in r.get("trace") or []])
        nodes = [r for r in rows(os.path.join(m, p, "graph.jsonl")) if "node" in r]
        out[f"{p}: memory graph"] = dict(Counter(n.get("kind") for n in nodes))
        ledger = [n for n in nodes if n.get("ledger_with")]
        out[f"{p}: ledger items (settled)"] = f"{len(ledger)} ({sum(bool(n.get('settled')) for n in ledger)})"
        out[f"{p}: memories opened"] = sum(len(n.get("opened") or []) for n in nodes)
        log = Counter(r.get("action") for r in rows(os.path.join(m, p, "graph_log.jsonl")))
        out[f"{p}: reflections (dropped)"] = f"{log['reflect']} ({log['reflect_dropped']})"
        out[f"{p}: ledger nights (dropped)"] = f"{log['ledger']} ({log['ledger_dropped']})"
        out[f"{p}: reasons reweighed overnight"] = sum(len(r.get("my_reasons") or [])
                                                      for r in rows(os.path.join(m, p, "graph_log.jsonl"))
                                                      if r.get("action") == "ledger")
    return out


def report(sims):
    cols = [summarize(s) for s in sims]
    keys = list(dict.fromkeys(k for c in cols for k in c))
    names = [os.path.basename(s.rstrip("/")) for s in sims]
    lines = ["| | " + " | ".join(names) + " |", "|---" * (len(sims) + 1) + "|"]
    lines += [f"| {k} | " + " | ".join(str(c.get(k, "")) for c in cols) + " |" for k in keys]
    return "\n".join(lines)


def kind(messages):
    text = "\n".join(str(m.get("content") or "") for m in messages)
    return next((k for k, marker in KINDS if marker in text), "routine")


def export(sim, out, everything=False):
    calls = rows(os.path.join(sim, "experiment", "llm_calls.jsonl"))
    n = 0
    with open(out, "w") as f:
        for c in calls:
            msgs, resp = (c.get("request") or {}).get("messages"), (c.get("result") or {}).get("response")
            if c.get("kind") != "chat" or c.get("status") != "ok" or not msgs or not resp:
                continue
            k = kind(msgs)
            if k == "routine" and not everything:
                continue
            f.write(json.dumps({"messages": msgs + [{"role": "assistant", "content": resp}], "kind": k,
                                "agent": c.get("agent"), "time": c.get("simulation_time")}) + "\n")
            n += 1
    return n


def demo():
    convs = [{"utterances": [["A", "the noise will be fine"]]}, {"utterances": [["B", "the noise will be fine honestly"]]}]
    assert repetition(convs) == [0.0, 0.75]
    assert kind([{"content": "Go over it privately and honestly"}]) == "review"
    assert kind([{"content": "Here is the memory that is in Tom's head ... can look into what comes to mind, or just answer"}]) == "inner"
    assert kind([{"content": "Plan the hour"}]) == "routine"
    print("ok")


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a or a[0] == "demo":
        demo()
    elif a[0] == "report":
        print(report(a[1:]))
    elif a[0] == "export":
        sim = a[1]
        out = next((x for x in a[2:] if not x.startswith("--")), os.path.join(sim, "experiment", "training.jsonl"))
        print(export(sim, out, "--all" in a), "calls ->", out)
