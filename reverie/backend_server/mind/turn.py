"""Cues and choices inside a conversation turn (step 3 of reports/Memory graph and emotion plan.md).

Each line a resident hears lights up its memory graph (graph.py activate). Every turn, whatever is
active enough (POINTER_AT) is shown as pointers, not contents (CUE_AT is only logged, as "fired"),

    Comes to mind: [1. Will this mean real jobs for us? · 5 memories] [2. Luis said the union ...]

and before it answers it may take a few inner steps, one plain line each, in the desk's style:

    open <number>    search <words>    reflect: <thought>    note: <text>    say: <line>    leave

Answering straight away is always allowed. Inner steps run with thinking off; the turn's own line
(the usual JSON turn, chat_turn) is then written with thinking on, seeing what it looked at.
With nothing active enough the turn is exactly the old one-shot turn. The harness only offers; what the
resident opens, thinks and says is its own.
"""
import json
import re

from .desk import strip_thinking

# ponytail: the top memory a heard line ("search_query: ") cues runs median 0.85, p90 0.91 in datacenter talk
# (unprefixed 0.83 / 0.89; graph.py's Dec 20 measurement). 0.72 was p12 of that unprefixed, so p12 prefixed:
# in all-datacenter talk the cue fires on most lines. Refit with step 7's runs, which have mundane talk too.
CUE_AT = 0.77
POINTER_AT = CUE_AT / 2   # a memory must be at least this active to be offered (one strong hop from a cue)
OFFER_AT = 0.05   # ponytail: once a line brings anything up, what one hop reaches (~0.1 in v6) is offered too; refit on runs
MAX_CUES = 3
INNER, FINAL = ("open", "search", "read", "reflect", "note"), ("say", "leave")
COMMANDS = """open <number>          look at what that brings back (a number that came to mind, or a lead)
search <words>         try to remember something else
read <file>            look at one of your notes (on someone: people/<their name>.md)
reflect: <thought>     think it through, once (private, never said; to answer, use say)
note: <text>           write it down for later
say: <what you'll say> answer now
leave: <last words>    say a last line and end the conversation"""
# A command only in its exact form, so ordinary sentences aren't read as one ("Note that I disagree",
# "Leave it, Pat"): open and a number; search and words; reflect, note and say with a colon; leave alone
# (or "leave: <why>").
VERB = re.compile(r"^[-*>`\s]*(?:(open)\s+\[?(\d+)\b.*|(search)(?:\s*:\s*|\s+)(\S.*)|(read)(?:\s*:\s*|\s+)(\S+)\s*"
                  r"|(reflect|note|say)\s*:\s*(\S.*)|(leave)(?:\s*:\s*(.*)|\W*))$", re.I)
LINE_KEYS = ("say", "utterance", "line", "answer", "response")


def parse(answer, name=None):
    """(verb, argument) from the first line that is a command, or (None, answer). A JSON answer (the
    model sometimes answers in the turn's own format) is read for a command, else for a line, as say."""
    text = strip_thinking(answer)
    start, end = text.find("{"), text.rfind("}")
    try:
        data = json.loads(text[start:end + 1]) if 0 <= start < end else None
    except ValueError:
        data = None
    if isinstance(data, dict):
        cmd = next((v for k, v in data.items() if k.lower() in ("command", "action") and isinstance(v, str)), "")
        line = next((v for k, v in data.items() if (k == name or k.lower() in LINE_KEYS)
                     and isinstance(v, str) and v.strip()), None)
        verb, arg = parse(cmd) if cmd else (None, "")
        if verb:
            return verb, arg
        if line:
            return "say", line.strip()
    for line in text.splitlines():
        m = VERB.match(line.strip())
        if m:
            i = next(i for i in range(0, 10, 2) if m.group(i + 1))   # groups come in (verb, argument) pairs
            return m.group(i + 1).lower(), (m.group(i + 2) or "").strip().strip("`\"* ").strip()
    return None, text[:200]


def pointers(graph, act, n=MAX_CUES, first=(), at=POINTER_AT):
    """Active memories grouped under their topic cluster (step 4), or standing alone if they have none.
    first: ids whose pointers go to the front (stake-linked ones, step 6).
    Returns [{"label", "ids" (best first), "top"}], at most n."""
    groups = {}
    for nid, a in sorted(act.items(), key=lambda kv: -kv[1]):
        if graph.nodes[nid]["kind"] != "memory" or a < at:
            continue
        home = graph.cluster_of(nid)
        g = groups.setdefault(home or nid, {"ids": [], "top": a, "home": home})
        g["ids"].append(nid)
    out = []
    for key, g in groups.items():
        name = g["home"] and graph.nodes[g["home"]].get("name")
        label = name or graph.nodes[g["ids"][0]]["text"]
        out.append({"label": label if len(label) <= 80 else label[:77] + "...", "ids": g["ids"], "top": g["top"]})
    first = set(first)
    out.sort(key=lambda p: (not first.intersection(p["ids"]), -p["top"]))
    return out[:n]


def relabel(graph, p):
    """A pointer's label: its topic, whose words and when, never the words themselves: those take opening it
    (shown the text, the residents answered off the label and never opened one)."""
    home = graph.cluster_of(p["ids"][0])
    name = home and graph.nodes[home].get("name")
    n = graph.nodes[p["ids"][0]]
    t, when = n.get("text", ""), str(n.get("created") or "")[:10]
    who = re.match(r"(.+?) told me", t)
    owed = re.match(r"(.+?) (promised|gave ground|still has to answer)", t)
    whose = ("what I said" if t.startswith("I told ") else f"what {who.group(1)} said" if who
             else f"what {owed.group(1)} {owed.group(2)}" if owed
             else "the local paper" if "the local paper" in t else "a talk" if t.startswith("A talk I had")
             else "my own thought" if n.get("source") == "inferred" else "something I noticed")
    # no topic named yet (clusters are named overnight): its first words, enough to tell what it is about
    topic = name or " ".join(re.sub(r"^(I told \S+ \S+: |.+? told me |A talk I had: |\S+ \S+ read in the local paper[^:]*: |.+? (promised|gave ground|still has to answer): )", "", t).split()[:5]) + "..."
    return dict(p, label=f"{topic}: {whose}" + f", {when}" * bool(when))


def cue_line(ptrs):
    count = lambda p: f" · {len(p['ids'])} memories" if len(p["ids"]) > 1 else ""
    return "Comes to mind: " + " ".join(f"[{i}. {p['label']}{count(p)}]" for i, p in enumerate(ptrs, 1))


def page(head, cues, done, name, allowed=INNER):
    lines = [head.rstrip(), "", cues, ""]
    if done:
        lines += ["What you have done so far, just now:"]
        for cmd, result in done:
            lines += [f"> {cmd}", result.strip()[:1200], ""]
    lines += [f"Before {name} answers, {name} can look into what comes to mind, or just answer.",
              "What comes to mind is only where a memory is: its details (numbers, dates, what was said) are "
              "inside. Open it before relying on them.",
              "Answer with exactly ONE line, one of:",
              "\n".join(l for l in COMMANDS.splitlines() if l.split()[0].rstrip(":") in allowed + FINAL)]
    return "\n".join(lines)


def inner_loop(ask_fast, head, cues, do, max_inner, name, allowed=INNER):
    """Up to max_inner inner steps. do(verb, arg) runs open/search/reflect/note and returns what the
    resident gets back (ValueError: couldn't). allowed: the inner commands offered (arousal can take
    search away). Returns {"done", "verb" (say/leave/None), "draft", "trace"}."""
    done, trace = [], []
    for _ in range(max_inner):
        answer = ask_fast(page(head, cues, done, name, allowed))
        verb, arg = parse(answer, name)
        row = {"answer": strip_thinking(answer)[:300], "verb": verb, "arg": arg, "valid": verb is not None}
        trace.append(row)
        if verb in FINAL:
            return {"done": done, "verb": verb, "draft": arg or None, "trace": trace}
        cmd = f"{verb or '?'} {arg}".strip()
        # ponytail: anything unusable (not a command, a repeat, not offered) ends the looking; the turn prompt
        # answers from what it did. Told "you already did that", Qwen copied its own line again (29 of 29 in a run).
        if verb is None or verb not in allowed or any(c.lower() == cmd.lower() for c, _ in done):
            row["valid"] = False
            break
        try:
            result = do(verb, arg)
        except ValueError as e:
            row.update(valid=False, result=f"Couldn't: {e}"[:300])
            break
        row["result"] = result[:300]
        done.append((cmd, result))
        if verb == "reflect":   # once a turn: a second one only restates the first
            allowed = tuple(v for v in allowed if v != "reflect")
    return {"done": done, "verb": None, "draft": None, "trace": trace, "ran_out": bool(trace)}


def final_prompt(prompt, cues, out, name):
    """The usual turn prompt, with what came to mind and what the resident did about it put just
    before its output format, so the JSON turn (chat_turn) is unchanged."""
    lines = ["", cues]
    if out["done"]:
        lines.append(f"What {name} just did in their head:")
    for cmd, result in out["done"]:
        lines += [f"> {cmd}", result.strip()[:1200]]
    if out["verb"] == "say" and out["draft"]:
        lines.append(f"{name} was about to say: {out['draft']}")
    elif out["verb"] == "leave":
        lines.append(f"{name} had decided to leave.")
    return insert(prompt, "\n".join(lines))


def task_at(prompt):
    """Where the turn prompt's task starts: its output format, or the MIND_PROMPTS=v2 "## Your turn" before it (task last)."""
    return prompt.rfind("## Your turn") if "## Your turn" in prompt else prompt.rfind("Output format:")


def insert(prompt, text):
    """text into the turn prompt just before its task and output format (or at the end if it has none)."""
    at = task_at(prompt)
    return prompt[:at] + text + "\n\n" + prompt[at:] if at >= 0 else prompt + "\n" + text
