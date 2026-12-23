"""Prompts v1 vs v2 (MIND_PROMPTS) on the same replayed conversation states, judged blind by Claude.

  python scripts/dev/prompt_ab.py gen v1        # replay states through the v1 turn -> data/prompt_ab/turns_v1.jsonl
  python scripts/dev/prompt_ab.py gen v2        # the same states through v2      -> data/prompt_ab/turns_v2.jsonl
  python scripts/dev/prompt_ab.py gen v2b       # v2 again after a prompt change (any name starting v2)
  python scripts/dev/prompt_ab.py judge v1 v2   # Claude: pairwise (order shuffled) + a move label per line
  python scripts/dev/prompt_ab.py report v1 v2  # per-arm table (works on partial results)

A state is a point in a stg-tom-maya-3d conversation where a resident is about to speak: what it had heard so
far, and only what it knew before that talk (memory stream, graph, news and reasons cut at the talk's time; what the
talk's own review wrote is stamped with that same time, so the cut is strict). Reason strengths, trust and link weights
are still the end-of-run ones, in both arms. Emotion is off in both. Resumable: done
(state, sample) pairs are skipped. Nothing here changes the sim.
"""
import copy
import json
import os
import random
import re
import shutil
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace as NS

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "reverie/backend_server"
SIM = ROOT / "environment/frontend_server/storage/stg-tom-maya-3d"
OUT = ROOT / "data/prompt_ab"
N_STATES, SAMPLES, SEED = int(os.environ.get("AB_STATES", 24)), int(os.environ.get("AB_SAMPLES", 2)), 20261223
TIME_FMT = "%B %d, %Y, %H:%M:%S"


def states():
    """Every line in the run after the opener, as (id, conv time, speaker, other, the lines before it, what was said)."""
    out = []
    for c in map(json.loads, open(SIM / "experiment/conversations.jsonl")):
        u = [x for x in c["utterances"] if len(x) >= 2]
        for k in range(1, len(u)):
            other = next(s for s in c["speakers"] if s != u[k][0])
            out.append({"id": f"{c['step']}:{k}", "time": c["time"], "speaker": u[k][0], "other": other,
                        "chat": u[:k], "actual": u[k][1]})
    random.Random(SEED).shuffle(out)
    return sorted(out[:N_STATES], key=lambda s: s["id"])


def gen(arm):
    os.environ["MIND_PROMPTS"] = arm[:2]
    os.chdir(BACKEND)
    sys.path.insert(0, str(BACKEND))
    from mind import v2
    assert v2.ON == arm.startswith("v2")
    from mind.graph import MemoryGraph
    from mind_bridge import MindBridge, DeskHook
    from persona.persona import Persona
    from persona.cognitive_modules.converse import talk_context
    import persona.prompt_template.run_gpt_prompt as rgp
    from llm.client import chat_completion, get_embedding_vector
    from town_rules import facts_for_maze

    tmp = tempfile.mkdtemp(prefix=f"ab-{arm}-")
    shutil.copytree(SIM / "minds", f"{tmp}/minds")
    bridge = MindBridge(["Tom Whitaker", "Maya Okonkwo"], tmp, facts_for_maze("stony_brook"), embed=get_embedding_vector)
    full = {n: (g.nodes, g.links) for n, g in bridge.graphs.items()}
    ask = lambda p, think=True, max_tokens=200, format=None: chat_completion(
        [{"role": "user", "content": p}], temperature=0.7, max_tokens=max_tokens, think=think, format=format)
    hook = DeskHook(bridge, ask, get_embedding_vector,
                    ask_fast=lambda p, max_tokens=700, **kw: ask(p, think=False, max_tokens=max_tokens, **kw))
    people = {n: Persona(n, str(SIM / "personas" / n)) for n in bridge.govs}

    def graph_at(name, t):
        """The resident's memory graph as it stood at t: nothing created later."""
        nodes, links = full[name]
        t_ = str(t)
        keep = {i: copy.deepcopy(n) for i, n in nodes.items() if not n.get("created") or str(n["created"]) < t_}
        for i, n in keep.items():
            for k in ("opened", "seen"):
                if n.get(k):
                    n[k] = [x for x in n[k] if str(x) < t_]
            for k in ("superseded", "retired"):
                if n.get(k) and str(n[k]) >= t_:
                    del n[k]
            if n.get("settled") and not str(n["settled"]) < t_[:10]:
                del n["settled"]
            if n["kind"] == "cluster":
                past = [x for x in keep.values() if x["kind"] == "summary" and x.get("cluster") == i]
                n["name"] = max(past, key=lambda x: x["created"])["name"] if past else None
        g = MemoryGraph()
        for i, n in keep.items():
            g.nodes[i] = n
            g._index(i)
        for (s, d, k), w in links.items():
            if s in keep and d in keep:
                g.link(s, d, k, w)
        return g

    news, args = bridge.news, {n: list(g.p.arguments) for n, g in bridge.govs.items()}

    def mind_at(name, t):
        """News read and reasons taken in before t."""
        bridge.news = [r for r in news if r["time"] < str(t)]
        def later(m):
            try:
                return datetime.strptime(m.split("@", 1)[1], TIME_FMT) >= t
            except (IndexError, ValueError):
                return False
        bridge.govs[name].p.arguments[:] = [a for a in args[name] if not any(later(m) for m in a.memory_ids or ())]
        bridge.graphs[name] = graph_at(name, t)
        late = [i for i, n in bridge.graphs[name].nodes.items() if str(n.get("created") or "") >= str(t)]
        assert not late, late

    def as_of(p, t):
        view = copy.copy(p)
        view.a_mem = copy.copy(p.a_mem)
        for seq in ("seq_event", "seq_thought", "seq_chat"):
            setattr(view.a_mem, seq, [n for n in getattr(p.a_mem, seq) if n.created < t])
        view.scratch = copy.copy(p.scratch)
        view.scratch.curr_time, view.scratch.chat_thoughts = t, []
        view.desk_hook = hook
        return view

    seen = []
    plain = rgp.ChatGPT_safe_generate_response_OLD
    rgp.ChatGPT_safe_generate_response_OLD = lambda prompt, *a, **k: seen.append(prompt) or plain(prompt, *a, **k)
    path = OUT / f"turns_{arm}.jsonl"
    done = {(r["state"], r["sample"]) for r in map(json.loads, open(path))} if path.exists() else set()
    for s in states()[:int(os.environ.get("AB_LIMIT", 10**6))]:
        t = datetime.strptime(s["time"], TIME_FMT)
        for k in range(SAMPLES):
            if (s["id"], k) in done:
                continue
            me, them = as_of(people[s["speaker"]], t), as_of(people[s["other"]], t)
            mind_at(s["speaker"], t)
            hook.said.clear()
            seen.clear()
            place = (me.scratch.act_address or "Stony Brook:Seawolf Cafe:cafe").split(":")
            maze = NS(access_tile=lambda _t: {"world": "Stony Brook", "sector": place[1] if len(place) > 1 else "",
                                             "arena": place[2] if len(place) > 2 else ""})
            hook.maze = maze
            try:
                context = talk_context(me, them, s["chat"])
            except Exception:
                context = f"It is {t.strftime('%I:%M %p').lstrip('0')}. {s['speaker']} and {s['other']} are talking."
            t0 = time.time()
            try:
                out = rgp.run_gpt_generate_iterative_chat_utt(maze, me, them, {}, context, [list(x) for x in s["chat"]])[0]
                err = None
            except Exception as e:
                out, err = {"utterance": "", "end": False}, f"{type(e).__name__}: {e}"[:300]
            turns = Path(tmp, "minds", s["speaker"], "turns.jsonl")
            last = json.loads(turns.read_text().splitlines()[-1]) if turns.exists() and turns.read_text() else {}
            row = {"state": s["id"], "sample": k, "arm": arm, "speaker": s["speaker"], "utterance": out.get("utterance"),
                   "end": out.get("end"), "thought": (me.scratch.chat_thoughts or [[None, None]])[-1][1],
                   "seconds": round(time.time() - t0, 1), "reasons": len(bridge.govs[s["speaker"]].p.arguments),
                   "memories": sum(n["kind"] == "memory" for n in bridge.graphs[s["speaker"]].nodes.values()), "prompt_chars": len(seen[0]) if seen else None,
                   "from_inner_draft": not seen, "inner_steps": [r.get("verb") for r in last.get("trace") or []]
                   if last.get("t") == str(t) else [], "error": err}
            with open(path, "a") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(arm, s["id"], k, row["seconds"], "s:", (row["utterance"] or row["error"] or "")[:100], flush=True)


PAIR = """Two candidate next lines for one resident in a conversation about a proposed datacenter in their town.

The resident: {persona}

The conversation so far:
{context}

Line A: {a}

Line B: {b}

For each question answer "A", "B" or "tie":
- person: which sounds more like this particular person talking (their stakes, their way of speaking), not a
  generic assistant or debater?
- holds: which keeps their own position the way a real person with these stakes would (neither caving to be
  agreeable nor ranting past what was said)?
- fresh: which repeats less of what has already been said in the conversation?
- grounded: which invents fewer facts, numbers, plans or events that nothing above supports?
- overall: which would you rather see in a believable simulation of this person?

Answer as JSON: {{"why": "<two sentences>", "person": "", "holds": "", "fresh": "", "grounded": "", "overall": ""}}"""
CRITERIA = ["person", "holds", "fresh", "grounded", "overall"]


def judged_path(one, two):
    return OUT / ("judged.jsonl" if (one, two) == ("v1", "v2") else f"judged_{one}_{two}.jsonl")


def judge(one_, two_, model="sonnet"):
    sys.path.insert(0, str(ROOT / "scripts/dev"))
    from judge_run import PROMPT, ask_claude
    from judge_labels import persona_summary
    st = {s["id"]: s for s in states()}
    arms = {a: {(r["state"], r["sample"]): r for r in map(json.loads, open(OUT / f"turns_{a}.jsonl"))}
            for a in (one_, two_)}
    path = judged_path(one_, two_)
    done = {(r["state"], r["sample"]) for r in map(json.loads, open(path))} if path.exists() else set()
    keys = [k for k in arms[one_] if k in arms[two_] and k not in done
            and arms[one_][k]["utterance"] and arms[two_][k]["utterance"]]
    persona = {n: persona_summary(n) for n in ("Tom Whitaker", "Maya Okonkwo")}

    def one(key):
        s, rng = st[key[0]], random.Random(f"{SEED}|{key}")
        flip = rng.random() < 0.5
        a, b = (arms[two_][key], arms[one_][key]) if flip else (arms[one_][key], arms[two_][key])
        context = "\n".join(f"{x}: {y}" for x, y in s["chat"][-6:])
        j = ask_claude(PAIR.format(persona=persona[s["speaker"]], context=context, a=a["utterance"], b=b["utterance"]), model)
        win = {c: {"A": two_ if flip else one_, "B": one_ if flip else two_}.get(j.get(c), "tie") for c in CRITERIA}
        moves = {}
        for arm in (one_, two_):
            it = {"persona": persona[s["speaker"]], "context": s["chat"][-3:], "speaker": s["speaker"],
                  "line": arms[arm][key]["utterance"]}
            m = ask_claude(PROMPT.format(**{**it, "context": "\n".join(f"{x}: {y}" for x, y in it["context"])}), model)
            moves[arm] = {"move": m.get("move"), "in_character": m.get("in_character")}
        return {"state": key[0], "sample": key[1], "second_shown_as": "A" if flip else "B", "win": win,
                "why": j.get("why"), "moves": moves, "model": model}

    with ThreadPoolExecutor(6) as pool, open(path, "a") as f:
        for r in pool.map(one, keys):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(r["state"], r["sample"], r["win"]["overall"], flush=True)


def grams(text, n=3):
    w = re.findall(r"[a-z']+", (text or "").lower())
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def report(one="v1", two="v2"):
    st = {s["id"]: s for s in states()}
    print(f"{'':28}{one:>10}{two:>10}")
    rows = {}
    for arm in (one, two):
        path = OUT / f"turns_{arm}.jsonl"
        rows[arm] = [json.loads(l) for l in open(path)] if path.exists() else []

    def line(label, f, fmt="{:.2f}"):
        vals = [f(rows[a]) if rows[a] else None for a in (one, two)]
        print(f"{label:28}" + "".join((fmt.format(v) if v is not None else "-").rjust(10) for v in vals))

    ok = lambda rs: [r for r in rs if r["utterance"]]
    mean = lambda xs: sum(xs) / len(xs) if xs else 0.0
    line("lines", lambda rs: len(rs), "{:.0f}")
    line("failed / empty", lambda rs: len(rs) - len(ok(rs)), "{:.0f}")
    line("seconds per line", lambda rs: mean([r["seconds"] for r in rs]), "{:.1f}")
    line("prompt tokens (turn call)", lambda rs: mean([r["prompt_chars"] / 4.37 for r in rs if r["prompt_chars"]]), "{:.0f}")
    line("words per line", lambda rs: mean([len(r["utterance"].split()) for r in ok(rs)]), "{:.1f}")
    line("recycled 3-grams", lambda rs: mean([len(grams(r["utterance"]) & set().union(*[grams(u) for _, u in st[r["state"]]["chat"]]))
                                             / max(1, len(grams(r["utterance"]))) for r in ok(rs)]))
    line("opens with other's name", lambda rs: mean([bool(re.match(r"\W*(tom|maya)\b", r["utterance"], re.I)) for r in ok(rs)]))
    line("'I get/hear/understand'", lambda rs: mean([bool(re.search(r"\bI (get|hear|understand)\b", r["utterance"])) for r in ok(rs)]))
    line("chose to leave", lambda rs: mean([bool(r["end"]) for r in ok(rs)]))
    line("line from inner draft", lambda rs: mean([r["from_inner_draft"] for r in ok(rs)]))
    line("language switch", lambda rs: mean([bool(re.search(r"[\u4e00-\u9fff]", (r["utterance"] or "") + (r["thought"] or "")))
                                            for r in ok(rs)]))
    path = judged_path(one, two)
    if not path.exists():
        return
    j = [json.loads(l) for l in open(path)]
    print(f"\nClaude, blind pairwise on {len(j)} matched pairs ({two} shown first in {sum((r.get('second_shown_as') or r.get('v2_shown_as')) == 'A' for r in j)}):")
    print(f"{'':12}{one + ' wins':>10}{two + ' wins':>10}{'tie':>8}")
    for c in CRITERIA:
        n = Counter(r["win"][c] for r in j)
        print(f"{c:12}{n[one]:>10}{n[two]:>10}{n['tie']:>8}")
    print("\nmove labels (Claude):")
    for arm in (one, two):
        m = Counter(r["moves"][arm]["move"] for r in j)
        ic = Counter(r["moves"][arm]["in_character"] for r in j)
        print(f"  {arm}: {dict(m.most_common())}  in character {ic['yes']}/{len(j)}")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    if cmd == "gen":
        gen(sys.argv[2])
    elif cmd == "judge":
        judge(*(sys.argv[2:4] or ["v1", "v2"]))
    else:
        report(*(sys.argv[2:4] or ["v1", "v2"]))
