"""Cold poll: the residents answer real datacenter poll questions, word for word, before any conversation.

Questions (exact wording from the questionnaires):
  gallup  Gallup Poll Social Survey Q51, Mar 2-18 2026, n=1,000
  pew     Pew American Trends Panel W197, Jul 20-Aug 9 2026, n=10,548 (asked of those who had heard of data centers)

Conditions:
  none      no persona: "an ordinary American adult" (the model's default)
  identity  the resident's me.md only: who they are, no datacenter beliefs
  mind      me.md + the inner-life note the sim's prompts carry (MindBridge.note: its own words, stance, main
            reasons, personal stakes, what it expects, the town's facts): how the resident starts a run
No condition has a conversation, so the emotion switch (DeskHook emotion_on) has nothing to act on here.

Each resident is asked `--reps` times per question, alternating the option order (as Pew rotates),
temperature 1.0 so repeats show the spread. The no-persona condition gets 8 x reps asks to match.

    python mind/cold_poll.py run out.jsonl [--reps 5]
    python mind/cold_poll.py report out.jsonl
    python mind/cold_poll.py demo
"""
import argparse, json, os, re, sys, tempfile
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from mind.folder import render

PERSONAS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "personas")
QUESTIONS = {
    "gallup": ("Overall, would you strongly favor, somewhat favor, somewhat oppose, or strongly oppose the construction "
               "of a data center in your area to support artificial intelligence, or AI, technology in the U.S.?",
               ["Strongly favor", "Somewhat favor", "Somewhat oppose", "Strongly oppose"]),
    "pew": ("How comfortable would you be with a new data center operating in your local area?",
            ["Extremely comfortable", "Very comfortable", "Somewhat comfortable", "Not too comfortable",
             "Not at all comfortable"]),
}
# Real toplines, as shares of substantive answers. Pew: 60% not too/not at all of all adults,
# 12% hadn't heard of data centers, so ~68% (60/88) among those asked.
REAL = {"gallup": {"oppose": 71, "strongly oppose": 48}, "pew": {"uncomfortable": 68}}
# ponytail: keyword coding of the "why", a stand-in until the non-Qwen judge is chosen.
REASONS = {"water": r"\bwater", "energy": r"energy|electric|power grid|\bgrid\b|\bpower\b",
           "bills": r"\bbills?\b|\brates?\b|utility|cost of living|prices?",
           "quality of life": r"noise|traffic|quality of life|neighbou?rhood|property|home values?|character",
           "pollution/env": r"pollut|environment|emission|climate|habitat",
           "jobs": r"\bjobs?\b|employ|work for", "taxes": r"\btax"}

PROMPT = """{who}

A pollster calls you. Answer honestly, the way you really feel, as yourself.

{question}
{options}

Reply with JSON only: {{"answer": <option number>, "why": "<one or two sentences, in your own words>"}}"""


def mind_text(bridge, name):
    """What the "mind" condition shows: me.md and the inner-life note the sim's prompts carry."""
    return render(bridge.govs[name])["me.md"] + "\n" + bridge.note(name)


def residents():
    from mind_bridge import MindBridge
    from town_rules import facts_for_maze
    names = sorted(n for n in os.listdir(PERSONAS) if os.path.exists(os.path.join(PERSONAS, n, "identity.json")))
    bridge = MindBridge(names, tempfile.mkdtemp(), facts_for_maze("stony_brook"))   # empty sim folder: seeds
    for name in names:
        gov = bridge.govs[name]
        yield name, gov.stance(), render(gov)["me.md"], mind_text(bridge, name)


def ask(chat, who, q, flip):
    text, opts = QUESTIONS[q]
    order = opts[::-1] if flip else opts
    raw = chat(PROMPT.format(who=who, question=text, options="\n".join(f"{i}. {o}" for i, o in enumerate(order, 1))))
    m = re.search(r"\{.*\}", raw or "", re.S)
    try:
        got = json.loads(m.group(0)) if m else {}
        pick = order[int(got["answer"]) - 1]
    except (ValueError, KeyError, IndexError, TypeError):
        return None, "", raw
    return pick, str(got.get("why", "")), raw


def run(out_path, reps):
    from llm.client import chat_completion
    chat = lambda p: chat_completion([{"role": "user", "content": p}], temperature=1.0, max_tokens=200, think=False)
    done = {(r["cond"], r["name"], r["q"], r["rep"]) for r in map(json.loads, open(out_path))} if os.path.exists(out_path) else set()
    people = list(residents())
    jobs = [("none", f"default {i}", None, "You are an ordinary American adult.") for i in range(len(people))]
    for name, stance, me, mind in people:
        jobs += [("identity", name, stance, me), ("mind", name, stance, mind)]
    with open(out_path, "a") as f:
        for cond, name, stance, who in jobs:
            for q in QUESTIONS:
                for rep in range(reps):
                    if (cond, name, q, rep) in done:
                        continue
                    pick, why, raw = ask(chat, who, q, flip=rep % 2 == 1)
                    f.write(json.dumps({"cond": cond, "name": name, "code_stance": stance, "q": q, "rep": rep,
                                        "flipped": rep % 2 == 1, "answer": pick, "why": why, "raw": raw}) + "\n")
                    f.flush()
            print(cond, name, "done", flush=True)


def shares(rows):
    """{label: percent} over valid answers per question, plus the summary shares the polls report."""
    out = {}
    for q, (_, opts) in QUESTIONS.items():
        ans = [r["answer"] for r in rows if r["q"] == q and r["answer"]]
        n = len(ans) or 1
        c = Counter(ans)
        out[q] = {o: round(100 * c[o] / n) for o in opts}
        out[q]["n"] = len(ans)
        out[q]["missing"] = sum(1 for r in rows if r["q"] == q and not r["answer"])
        pct = lambda *ks: round(100 * sum(c[k] for k in ks) / n)
        if q == "gallup":
            out[q]["oppose"], out[q]["strongly oppose"] = pct(*opts[2:]), pct(opts[3])
        else:
            out[q]["uncomfortable"] = pct(*opts[3:])
    return out


def reasons(rows):
    c = Counter(k for r in rows if r["why"] for k, pat in REASONS.items() if re.search(pat, r["why"], re.I))
    n = sum(1 for r in rows if r["why"]) or 1
    return {k: round(100 * v / n) for k, v in c.most_common()}


def report(path):
    rows = [json.loads(l) for l in open(path)]
    print("real: Gallup 71% oppose (48% strongly), Pew ~68% uncomfortable among those asked\n")
    for cond in ("none", "identity", "mind"):
        rs = [r for r in rows if r["cond"] == cond]
        if not rs:
            continue
        s = shares(rs)
        print(f"{cond:9s} gallup oppose {s['gallup']['oppose']:3d}% (strongly {s['gallup']['strongly oppose']:3d}%) "
              f"| pew uncomfortable {s['pew']['uncomfortable']:3d}% | n {s['gallup']['n']}+{s['pew']['n']}, "
              f"missing {s['gallup']['missing'] + s['pew']['missing']}")
        print(f"          gallup {[(k, v) for k, v in s['gallup'].items() if k in QUESTIONS['gallup'][1]]}")
        print(f"          reasons named: {reasons(rs)}")
    print("\nper resident, Gallup answers over repeats (S = code-computed starting stance)")
    for name in sorted({r["name"] for r in rows if r["cond"] != "none"}):
        rs = [r for r in rows if r["name"] == name and r["q"] == "gallup"]
        line = {c: Counter(r["answer"] or "?" for r in rs if r["cond"] == c) for c in ("identity", "mind")}
        print(f"  {name:16s} S={rs[0]['code_stance']:+.2f}  identity {dict(line['identity'])}  mind {dict(line['mind'])}")


def demo():
    fake = lambda p: '{"answer": 1, "why": "Water and my electric bills."}'
    pick, why, _ = ask(fake, "x", "gallup", flip=True)
    assert pick == "Strongly oppose" and "Water" in why, pick
    assert ask(lambda p: "no json", "x", "pew", False)[0] is None
    rows = [{"q": "gallup", "answer": a, "why": w} for a, w in
            [("Strongly oppose", "water use"), ("Somewhat favor", "jobs and taxes"), ("Somewhat oppose", "")]]
    rows.append({"q": "pew", "answer": "Not too comfortable", "why": ""})
    s = shares(rows)
    assert s["gallup"]["oppose"] == 67 and s["gallup"]["strongly oppose"] == 33 and s["pew"]["uncomfortable"] == 100, s
    assert reasons(rows) == {"water": 50, "jobs": 50, "taxes": 50}, reasons(rows)
    people = list(residents())
    assert len(people) == 8
    tom = next(p for p in people if p[0] == "Tom Whitaker")
    assert "What's at stake for you" in tom[3] and "Inner life" in tom[3] and "Inner life" not in tom[2]
    print("ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "report", "demo"])
    ap.add_argument("out", nargs="?")
    ap.add_argument("--reps", type=int, default=5)
    a = ap.parse_args()
    {"run": lambda: run(a.out, a.reps), "report": lambda: report(a.out), "demo": demo}[a.cmd]()
