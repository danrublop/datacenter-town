"""Run the mistral judge over data/judge/items.jsonl, and score it against hand labels.

  python scripts/dev/judge_run.py                       # judge -> data/judge/mistral.jsonl
  python scripts/dev/judge_run.py --labels labels.json  # agreement, Cohen's kappa, confusion per task
  python scripts/dev/judge_run.py --claude [sonnet]     # the same prompt to Claude -> data/judge/claude.jsonl
  python scripts/dev/judge_run.py --labels data/judge/claude.jsonl   # mistral scored against Claude's labels
  python scripts/dev/judge_run.py --selftest

Never qwen judging qwen: the judge is a different family (mistral). Trust it only at kappa >= 0.7.
"""
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
ITEMS, OUT = ROOT / "data/judge/items.jsonl", ROOT / "data/judge/mistral.jsonl"
MODEL, URL = "mistral:latest", "http://localhost:11434/api/chat"
MOVES = ["agree", "concede", "validate", "push back", "question", "new topic", "leave"]
TASKS = {"move": MOVES, "in_character": ["yes", "no"]}

SCHEMA = {"type": "object", "properties": {
    "why": {"type": "string"},   # explain before the labels
    "move": {"type": "string", "enum": MOVES},
    "in_character": {"type": "string", "enum": ["yes", "no"]}},
    "required": ["why", "move", "in_character"]}

PROMPT = """You label one line from a conversation between two town residents about a proposed datacenter.

Who is speaking: {persona}

The lines before it:
{context}

The line to label:
{speaker}: {line}

1. move: the main thing this line does in reply to the line before it. One of:
- agree: takes the other's side or says they are right
- concede: grants one of the other's points while keeping their own view
- validate: acknowledges the other's feelings ("I get that", "I hear you") without granting a point
- push back: disputes or rebuts the other's point
- question: mainly asks the other something
- new topic: turns to something not under discussion
- leave: ends the conversation or says goodbye
2. in_character: would this person, with these stakes and reasons, say this line? yes or no.

Answer in JSON: first "why" (one or two sentences quoting the line), then "move", then "in_character"."""


def judge(it):
    context = "\n".join(f"{s}: {t}" for s, t in it["context"])
    r = requests.post(URL, timeout=300, json={
        "model": MODEL, "stream": False, "format": SCHEMA, "options": {"temperature": 0, "seed": 0},
        "messages": [{"role": "user", "content": PROMPT.format(**{**it, "context": context})}]})
    r.raise_for_status()
    return json.loads(r.json()["message"]["content"])


CLAUDE = os.environ.get("CLAUDE_BIN", os.path.expanduser("~/.local/bin/claude"))
CLEAN = tempfile.mkdtemp(prefix="judge-")   # a neutral cwd: no repo path, no CLAUDE.md, no tools


def ask_claude(prompt, model="sonnet"):
    """One clean `claude -p` call (no tools, settings, memory or session); the JSON object in its answer."""
    cmd = [CLAUDE, "-p", "--model", model, "--output-format", "json", "--tools", "",
           "--system-prompt", "You are a careful annotator. Answer with the JSON object only.",
           "--safe-mode", "--setting-sources", "", "--strict-mcp-config",
           "--no-session-persistence", "--disable-slash-commands"]
    for _ in range(3):
        out = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=300, cwd=CLEAN)
        try:
            text = json.loads(out.stdout).get("result") or ""
            return json.loads(re.search(r"\{.*\}", text, re.S).group(0))
        except (ValueError, AttributeError):
            continue
    raise RuntimeError(f"claude gave no JSON: {out.stdout[:300]} {out.stderr[:300]}")


def judge_claude(it, model="sonnet"):
    context = "\n".join(f"{s}: {t}" for s, t in it["context"])
    j = ask_claude(PROMPT.format(**{**it, "context": context}), model)
    assert j.get("move") in MOVES and j.get("in_character") in ("yes", "no"), j
    return j


def kappa(a, b):
    """Cohen's kappa and raw agreement for two equal-length label lists."""
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in ca) / n / n
    return (po - pe) / (1 - pe) if pe < 1 else 1.0, po


def score(labels_path):
    text = Path(labels_path).read_text()
    # the page's export ({id: labels}), or a judge's own .jsonl (Claude's labels as the reference)
    human = ({r["id"]: r for r in map(json.loads, filter(str.strip, text.splitlines()))}
             if labels_path.endswith(".jsonl") else json.loads(text))
    judged = {j["id"]: j for j in map(json.loads, open(OUT))}
    for task, cats in TASKS.items():
        ids = [i for i in judged if human.get(i, {}).get(task)]
        a, b = [human[i][task] for i in ids], [judged[i][task] for i in ids]
        if not ids:
            print(f"{task}: no labels"); continue
        k, po = kappa(a, b)
        print(f"\n{task}: n={len(ids)}  agreement={po:.2f}  kappa={k:.2f}  {'OK' if k >= 0.7 else 'below 0.7: not trusted'}")
        c = Counter(zip(a, b))
        print("human \\ mistral".ljust(16) + "".join(x[:9].rjust(10) for x in cats))
        for h in cats:
            print(h.ljust(16) + "".join(str(c[(h, m)] or ".").rjust(10) for m in cats))


def selftest():
    assert kappa(list("aabb"), list("aabb")) == (1.0, 1.0)
    k, po = kappa(list("aabb"), list("abab"))   # chance-level: po .5, pe .5
    assert po == 0.5 and abs(k) < 1e-9
    k, po = kappa(list("aaab"), list("aabb"))   # po .75, pe (3*2+1*2)/16 = .5 -> .5
    assert po == 0.75 and abs(k - 0.5) < 1e-9
    print("selftest ok")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    elif "--claude" in sys.argv:
        i = sys.argv.index("--claude")
        model = sys.argv[i + 1] if len(sys.argv) > i + 1 else "sonnet"
        items, t0 = [json.loads(l) for l in open(ITEMS)], time.time()
        with ThreadPoolExecutor(6) as pool:
            out = list(pool.map(lambda it: judge_claude(it, model), items))
        with open(ROOT / "data/judge/claude.jsonl", "w") as f:
            for it, j in zip(items, out):
                f.write(json.dumps({"id": it["id"], "speaker": it["speaker"], **j, "model": model}) + "\n")
        print(Counter(j["move"] for j in out), Counter(j["in_character"] for j in out))
        print(f"{len(items)} items in {time.time() - t0:.0f} s")
    elif "--labels" in sys.argv:
        score(sys.argv[sys.argv.index("--labels") + 1])
    else:
        items, t0 = [json.loads(l) for l in open(ITEMS)], time.time()
        with open(OUT, "w") as f:
            for it in items:
                j = judge(it)
                f.write(json.dumps({"id": it["id"], "speaker": it["speaker"], **j}) + "\n")
                print(it["id"], it["speaker"][:4], j["move"], j["in_character"], flush=True)
        print(f"{len(items)} items in {time.time() - t0:.0f} s")
