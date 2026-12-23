"""Prompts v1 vs v2 (MIND_PROMPTS) on the same replayed conversation states, judged blind by Claude.

  python scripts/dev/prompt_ab.py gen v1        # replay states through the v1 turn -> data/prompt_ab/turns_v1.jsonl
  python scripts/dev/prompt_ab.py gen v2        # the same states through v2      -> data/prompt_ab/turns_v2.jsonl
  python scripts/dev/prompt_ab.py judge         # Claude: pairwise (order shuffled) + a move label per line
  python scripts/dev/prompt_ab.py report        # per-arm table (works on partial results)

A state is a point in a stg-tom-maya-3d conversation where a resident is about to speak: what it had heard so
far, and its memories as of that moment (memory stream and graph cut at the conversation's time). Its beliefs are
the end-of-run ones in both arms, so the arms differ only in the prompts. Emotion is off in both. Resumable: done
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


# --- generate ------------------------------------------------------------------------------------------------
def gen(arm):
    os.environ["MIND_PROMPTS"] = arm
    os.chdir(BACKEND)
    sys.path.insert(0, str(BACKEND))
    from mind import v2
    assert v2.ON == (arm == "v2")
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
        keep = {i: copy.deepcopy(n) for i, n in nodes.items() if str(n.get("created") or "") <= str(t)}
        g = MemoryGraph()
        for i, n in keep.items():
            g.nodes[i] = n
            g._index(i)
        for (s, d, k), w in links.items():
            if s in keep and d in keep:
                g.link(s, d, k, w)
        return g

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
    for s in states()[:int(os.environ.get("AB_LIMIT", 10**6))]:   # AB_LIMIT: a pilot on the first few states
        t = datetime.strptime(s["time"], TIME_FMT)
        for k in range(SAMPLES):
            if (s["id"], k) in done:
                continue
            me, them = as_of(people[s["speaker"]], t), as_of(people[s["other"]], t)
            bridge.graphs[s["speaker"]] = graph_at(s["speaker"], t)
            hook.said.clear()
            seen.clear()
            place = (me.scratch.act_address or "Stony Brook:Seawolf Cafe:cafe").split(":")
            maze = NS(access_tile=lambda _t: {"world": "Stony Brook", "sector": place[1] if len(place) > 1 else "",
                                             "arena": place[2] if len(place) > 2 else ""})
            hook.maze = maze
            try:
                context = talk_context(me, them, s["chat"])
            except Exception:   # the saved schedule is the last day's: the clock alone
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
                   "seconds": round(time.time() - t0, 1), "prompt_chars": len(seen[0]) if seen else None,
                   "from_inner_draft": not seen, "inner_steps": [r.get("verb") for r in last.get("trace") or []]
                   if last.get("t") == str(t) else [], "error": err}
            with open(path, "a") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(arm, s["id"], k, row["seconds"], "s:", (row["utterance"] or row["error"] or "")[:100], flush=True)


# --- judge ---------------------------------------------------------------------------------------------------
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


def judge(model="sonnet"):
    sys.path.insert(0, str(ROOT / "scripts/dev"))
    from judge_run import PROMPT, ask_claude
    from judge_labels import persona_summary
    st = {s["id"]: s for s in states()}
    arms = {a: {(r["state"], r["sample"]): r for r in map(json.loads, open(OUT / f"turns_{a}.jsonl"))}
            for a in ("v1", "v2")}
    path = OUT / "judged.jsonl"
    done = {(r["state"], r["sample"]) for r in map(json.loads, open(path))} if path.exists() else set()
    keys = [k for k in arms["v1"] if k in arms["v2"] and k not in done
            and arms["v1"][k]["utterance"] and arms["v2"][k]["utterance"]]
    persona = {n: persona_summary(n) for n in ("Tom Whitaker", "Maya Okonkwo")}

    def one(key):
        s, rng = st[key[0]], random.Random(f"{SEED}|{key}")
        flip = rng.random() < 0.5   # v2 shown as A half the time
        a, b = (arms["v2"][key], arms["v1"][key]) if flip else (arms["v1"][key], arms["v2"][key])
        context = "\n".join(f"{x}: {y}" for x, y in s["chat"][-6:])
        j = ask_claude(PAIR.format(persona=persona[s["speaker"]], context=context, a=a["utterance"], b=b["utterance"]), model)
        win = {c: {"A": "v2" if flip else "v1", "B": "v1" if flip else "v2"}.get(j.get(c), "tie") for c in CRITERIA}
        moves = {}
        for arm in ("v1", "v2"):
            it = {"persona": persona[s["speaker"]], "context": s["chat"][-3:], "speaker": s["speaker"],
                  "line": arms[arm][key]["utterance"]}
            m = ask_claude(PROMPT.format(**{**it, "context": "\n".join(f"{x}: {y}" for x, y in it["context"])}), model)
            moves[arm] = {"move": m.get("move"), "in_character": m.get("in_character")}
        return {"state": key[0], "sample": key[1], "v2_shown_as": "A" if flip else "B", "win": win,
                "why": j.get("why"), "moves": moves, "model": model}

    with ThreadPoolExecutor(6) as pool, open(path, "a") as f:
        for r in pool.map(one, keys):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(r["state"], r["sample"], r["win"]["overall"], flush=True)


# --- report --------------------------------------------------------------------------------------------------
def grams(text, n=3):
    w = re.findall(r"[a-z']+", (text or "").lower())
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def report():
    st = {s["id"]: s for s in states()}
    print(f"{'':28}{'v1':>10}{'v2':>10}")
    for arm in ("v1", "v2"):
        path = OUT / f"turns_{arm}.jsonl"
        globals()[arm] = [json.loads(l) for l in open(path)] if path.exists() else []
    rows = {"v1": globals()["v1"], "v2": globals()["v2"]}

    def line(label, f, fmt="{:.2f}"):
        vals = [f(rows[a]) if rows[a] else None for a in ("v1", "v2")]
        print(f"{label:28}" + "".join((fmt.format(v) if v is not None else "-").rjust(10) for v in vals))

    ok = lambda rs: [r for r in rs if r["utterance"]]
    mean = lambda xs: sum(xs) / len(xs) if xs else 0.0
    line("lines", lambda rs: len(rs), "{:.0f}")
    line("failed / empty", lambda rs: len(rs) - len(ok(rs)), "{:.0f}")
    line("seconds per line", lambda rs: mean([r["seconds"] for r in rs]), "{:.1f}")
    line("prompt tokens (turn call)", lambda rs: mean([r["prompt_chars"] / 4.37 for r in rs if r["prompt_chars"]]), "{:.0f}")
    line("words per line", lambda rs: mean([len(r["utterance"].split()) for r in ok(rs)]), "{:.1f}")
    # 3-word phrases already in the talk so far (either speaker): how much of the line is recycled
    line("recycled 3-grams", lambda rs: mean([len(grams(r["utterance"]) & set().union(*[grams(u) for _, u in st[r["state"]]["chat"]]))
                                             / max(1, len(grams(r["utterance"]))) for r in ok(rs)]))
    line("opens with other's name", lambda rs: mean([bool(re.match(r"\W*(tom|maya)\b", r["utterance"], re.I)) for r in ok(rs)]))
    line("'I get/hear/understand'", lambda rs: mean([bool(re.search(r"\bI (get|hear|understand)\b", r["utterance"])) for r in ok(rs)]))
    line("chose to leave", lambda rs: mean([bool(r["end"]) for r in ok(rs)]))
    line("line from inner draft", lambda rs: mean([r["from_inner_draft"] for r in ok(rs)]))
    # Qwen3's known failure: a switch into Chinese mid-answer (line or private thought)
    line("language switch", lambda rs: mean([bool(re.search(r"[\u4e00-\u9fff]", (r["utterance"] or "") + (r["thought"] or "")))
                                            for r in ok(rs)]))
    path = OUT / "judged.jsonl"
    if not path.exists():
        return
    j = [json.loads(l) for l in open(path)]
    print(f"\nClaude, blind pairwise on {len(j)} matched pairs (v2 shown first in {sum(r['v2_shown_as'] == 'A' for r in j)}):")
    print(f"{'':12}{'v1 wins':>10}{'v2 wins':>10}{'tie':>8}")
    for c in CRITERIA:
        n = Counter(r["win"][c] for r in j)
        print(f"{c:12}{n['v1']:>10}{n['v2']:>10}{n['tie']:>8}")
    print("\nmove labels (Claude):")
    for arm in ("v1", "v2"):
        m = Counter(r["moves"][arm]["move"] for r in j)
        ic = Counter(r["moves"][arm]["in_character"] for r in j)
        print(f"  {arm}: {dict(m.most_common())}  in character {ic['yes']}/{len(j)}")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    if cmd == "gen":
        gen(sys.argv[2])
    elif cmd == "judge":
        judge(sys.argv[2] if len(sys.argv) > 2 else "sonnet")
    else:
        report()
