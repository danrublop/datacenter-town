"""Live scenario checks: each part of the mind run once on the real model (Ollama) from a seeded state, with
evidence printed and saved, before a long run. Not unit tests: the model's answers vary, so each check says what
it saw. Takes ~10-20 minutes on a Mac.

    python -m mind.scenarios [out.jsonl]

1. review   - a scripted talk (a promise, a question, a concession) reviewed by both: readable JSON, "told"
              memories only from lines really said, their own words kept as "I told ..." memories.
2. night    - the next night: reflection grounded, ledger readable with each item quoting the person it's put on,
              the question owed by the one who didn't ask, overnight reason changes each quoting a ground.
3. turns    - four lines heard on a seeded graph: memories offered, inner steps valid, opened or not, copies.
"""
import json
import os
import sys
import tempfile
from datetime import datetime
from types import SimpleNamespace as NS

from llm import chat_completion, get_embedding_vector
from mind.governor import quoted
from mind_bridge import DeskHook, MindBridge

TOM, MAYA = "Tom Whitaker", "Maya Okonkwo"
TALK = [
    [MAYA, "Morning, Tom. I know you're worried about the noise from the datacenter."],
    [TOM, "Worried? It's my house. Who pays for the grid upgrades when our bills go up?"],
    [MAYA, "You're right that the noise study isn't done yet, I'll give you that."],
    [TOM, "Then why push it before the study is out?"],
    [MAYA, "I'll send you the developer's water numbers by Friday, so you can see them yourself."],
    [TOM, "Fine. Send them. I've got to open up the post office."],
]
NEWS = "You read in the local paper this morning: the utility has asked for a 6% rate increase, pointing to new large customers."
TURN_PROMPT = ("{me} and {other} are talking at the cafe.\n{chat}\n---\nTask: what does {me} say next?\n\n"
               "Output format: {{\"{me}\": \"<line>\"}}")
HEARD = ["The datacenter would bring 40 permanent jobs, Tom.",
         "Your rates are going up 6% anyway, with or without it.",
         "I'll have those water numbers for you by Friday.",
         "Lovely weather today, isn't it?"]


def ask_review(name, prompt):
    return chat_completion([{"role": "user", "content": prompt}], temperature=0.7, max_tokens=900, think=True)


def ask(prompt, think=True, max_tokens=200):
    return chat_completion([{"role": "user", "content": prompt}], temperature=0.7, max_tokens=max_tokens, think=think)


def run(out_path):
    folder = tempfile.mkdtemp()
    b = MindBridge([TOM, MAYA], folder, embed=get_embedding_vector)
    hook = DeskHook(b, ask, get_embedding_vector, ask_fast=lambda p: ask(p, think=False, max_tokens=700))
    b.hook = hook
    results = []

    def check(scenario, name, ok, evidence):
        results.append({"scenario": scenario, "check": name, "ok": bool(ok), "evidence": evidence})
        print(f"[{'PASS' if ok else 'FAIL'}] {scenario}: {name}\n        {str(evidence)[:400]}")

    # 1. review ------------------------------------------------------------------------------------------------
    day1 = datetime(2023, 2, 13, 10, 0)
    conv = {"time": str(day1), "speakers": [TOM, MAYA], "utterances": TALK}
    reviews = b.after_conversation(conv, day1, ask_review, {})
    for n in (TOM, MAYA):
        check("review", f"{n}'s review readable", reviews.get(n), list((reviews.get(n) or {}).keys()))
        g = b.graphs[n]
        told = [x["text"] for i, x in g.nodes.items() if i.startswith("told:")]
        others = [u for a, u in TALK if a != n]
        fake = [t for t in told if not quoted(t.split(': "', 1)[-1].rstrip('" I didn\'t buy it.'), others)]
        check("review", f"{n}'s told memories quote real lines", told and not fake,
              {"told": told, "not quoted": fake, "heard": (reviews.get(n) or {}).get("heard")})
        said = [x["text"] for i, x in g.nodes.items() if i.startswith("said:")]
        check("review", f"{n} remembers its own words", said, said)

    # 2. night -------------------------------------------------------------------------------------------------
    night = datetime(2023, 2, 14, 0, 0)
    chat = NS(node_id="c1", object=MAYA, created=day1, filling=TALK, description="conversing about the datacenter")
    tom = NS(scratch=NS(name=TOM, curr_time=night, chat_thoughts=[]), a_mem=NS(seq_chat=[chat]))
    b.add_news(TOM, str(day1.replace(hour=8)), NEWS)
    before = [a.strength for a in b.govs[TOM].p.arguments]
    hook.nightly(tom)
    log = [json.loads(l) for l in open(os.path.join(b.folder, TOM, "graph_log.jsonl"))]
    refl = next((r for r in log if r["action"] == "reflect"), None)
    check("night", "reflection kept (grounded)", refl and not any(r["action"] == "reflect_dropped" for r in log),
          refl and refl["text"])
    led = next((r for r in log if r["action"] == "ledger"), None)
    check("night", "ledger readable", led, next((r for r in log if r["action"].startswith("ledger")), None))
    if led:
        check("night", "ledger caught Maya's promise", any("promised" in x and MAYA in x for x in led["new"]), led["new"])
        check("night", "question owed by Maya (Tom asked)",
              not any("still has to answer" in x and TOM in x for x in led["new"]), led["new"])
        check("night", "reason changes each quote a ground",
              all(m.get("why") for m in led["reweighed"]), {"asked": led["my_reasons"], "applied": led["reweighed"]})
    after = [a.strength for a in b.govs[TOM].p.arguments]
    check("night", "each reason moved at most 0.1",
          all(abs(x - y) <= 0.1001 for x, y in zip(before, after)),
          [(i + 1, round(x, 2), round(y, 2)) for i, (x, y) in enumerate(zip(before, after)) if x != y])

    # 3. turns -------------------------------------------------------------------------------------------------
    g = b.graphs[TOM]
    vec = get_embedding_vector
    for i, t in enumerate(["The trucks at the old mill site kept me up all night",
                           "Property values on Elm Street dropped after the mill opened",
                           "My summer electric bill was $310",
                           "I told Maya the noise study has to come first"]):
        g.add_memory(f"seed:{i}", t, vec(t), night.replace(hour=1), 6, [MAYA], (), "inferred")
    offered = 0
    for k, line in enumerate(HEARD):
        tom.scratch.curr_time = night.replace(hour=10, minute=k)
        cc = [[MAYA, line]]
        prompt = TURN_PROMPT.format(me=TOM, other=MAYA, chat=f"{MAYA}: {line}")
        hook.turn(tom, MAYA, cc, prompt, max_inner=3)
        row = [json.loads(l) for l in open(os.path.join(b.folder, TOM, "turns.jsonl"))][-1]
        offered += bool(row.get("cues"))
        check("turns", f"heard: {line[:40]}", True,
              {"top": row.get("top"), "cues": row.get("cues"), "steps": [(s["verb"], s["valid"]) for s in row.get("trace", [])],
               "copied": row.get("copied"), "said": hook.said.pop(TOM, None)})
    check("turns", "memories offered on the datacenter lines", offered >= 2, f"{offered} of {len(HEARD)} turns")
    rows = [json.loads(l) for l in open(os.path.join(b.folder, TOM, "turns.jsonl"))]
    # offers on small talk are allowed (no embedding cut separates it); opening one for small talk is the failure
    check("turns", "small talk opens no memory", not any(s["verb"] == "open" for s in rows[-1].get("trace", [])),
          rows[-1].get("trace"))
    steps = [s for r in rows for s in r.get("trace", [])]
    check("turns", "inner steps valid", steps and all(s["valid"] for s in steps), [(s["verb"], s["valid"]) for s in steps])

    with open(out_path, "w") as f:
        for r in results:
            f.write(json.dumps(r, default=str) + "\n")
    print(f"\n{sum(r['ok'] for r in results)} of {len(results)} passed; saved to {out_path} (graphs in {folder})")


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else os.path.join("..", "..", "data", "scenarios.jsonl"))
