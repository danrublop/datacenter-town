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
from mind.recall import cosine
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
         "Nobody's power bill went up when the mill opened, Tom. Check your own.",   # a memory answers it: open it
         "Lovely weather today, isn't it?"]
TRIES = 3   # each line heard this many times: one try said little (opens went 1/4, 4/5, 0/5 across runs)
# Tom's own past, linked (each drawn from the one before) so opening one leads to the next
PAST = [("past:0", "When the old mill opened in 2009 the trucks ran all night past our house", ()),
        ("past:1", "Our electric bill went from $140 to $210 the first summer the mill ran", ("past:0",)),
        ("past:2", "Ellen and I paid off the house in 2019; it's all we're leaving the kids", ()),
        ("past:3", "Dad sold the farm the year the mill came, for less than it was worth", ("past:0",))]


def ask_review(name, prompt):
    return chat_completion([{"role": "user", "content": prompt}], temperature=0.7, max_tokens=900, think=True, model=MODEL)


MODEL = os.environ.get("SCENARIO_MODEL")   # e.g. qwen3.5:9b; unset: the sim's model (utils.chat_model)
if MODEL:   # staging sends every call to its own model (run_env.chat_model)
    import run_env
    run_env.STAGING_CHAT_MODEL = MODEL


def ask(prompt, think=True, max_tokens=200):
    return chat_completion([{"role": "user", "content": prompt}], temperature=0.7, max_tokens=max_tokens, think=think,
                           model=MODEL)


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
    for mid, t, src in PAST:
        g.add_memory(mid, t, vec(t), night.replace(year=2019), 8, (), src, "inferred")
    b.nightly(TOM, lambda p: ask(p, think=False, max_tokens=700), night.replace(hour=2))   # topics named, as by day 2
    offered = 0
    for k, line in [(t * len(HEARD) + i, l) for t in range(TRIES) for i, l in enumerate(HEARD)]:
        tom.scratch.curr_time = night.replace(hour=10 + k // 60, minute=k % 60)
        cc = [[MAYA, line]]
        prompt = TURN_PROMPT.format(me=TOM, other=MAYA, chat=f"{MAYA}: {line}")
        final, _ = hook.turn(tom, MAYA, cc, prompt, max_inner=3)
        row = [json.loads(l) for l in open(os.path.join(b.folder, TOM, "turns.jsonl"))][-1]
        if not hook.said.get(TOM):   # no line of its own: the turn prompt writes it, as in the sim
            hook.said[TOM] = {"utterance": ask(final, think=False, max_tokens=200).strip()[:300], "from": "turn prompt"}
        offered += bool(row.get("cues"))
        check("turns", f"heard: {line[:40]}", True,
              {"top": row.get("top"), "cues": row.get("cues"), "steps": [(s["verb"], s["valid"]) for s in row.get("trace", [])],
               "copied": row.get("copied"), "said": hook.said.pop(TOM, None)})
    check("turns", "memories offered on the datacenter lines", offered >= 2 * TRIES, f"{offered} of {TRIES * len(HEARD)} turns")
    turns_rows = [json.loads(l) for l in open(os.path.join(b.folder, TOM, "turns.jsonl"))]
    opened = [s for r in turns_rows for s in r.get("trace", []) if s["verb"] == "open"]
    bills = [r["evidence"]["said"]["utterance"] for r in results if r["check"] == f"heard: {HEARD[3][:40]}"]
    # his memory: $140 -> $210. A dollar figure that isn't one of those is made up
    made_up = [u for u in bills if any(m not in ("140", "210") for m in __import__("re").findall(r"\$(\d+)", u))]
    check("turns", "the bill line uses his real numbers, or none", not made_up, bills)
    rate = {l[:30]: sum(any(s["verb"] == "open" for s in r.get("trace", [])) for r in turns_rows if r["heard"] == l) / TRIES
            for l in HEARD}
    check("turns", "a memory opened on the line a memory answers", rate[HEARD[3][:30]] > 0, rate)
    # the same point again, reworded: dropped and nudged to move on
    said = [[MAYA, "The jobs matter, Tom."], [TOM, "My house is my retirement, and I won't gamble it."],
            [MAYA, "It's not a gamble, it's growth."]]
    tom.scratch.curr_time = night.replace(hour=11)
    p, _ = hook.turn(tom, MAYA, said, TURN_PROMPT.format(me=TOM, other=MAYA, chat="\n".join(f"{a}: {u}" for a, u in said)), max_inner=3)
    row = [json.loads(l) for l in open(os.path.join(b.folder, TOM, "turns.jsonl"))][-1]
    out = (hook.said.pop(TOM, None) or {}).get("utterance")
    sim = out and cosine(vec(out), vec(said[1][1]))
    check("turns", "a reworded point is not said again", not out or sim < 0.9,
          {"draft kept": out, "cosine to his earlier line": sim, "nudged": "already made this point" in p})
    rows = [json.loads(l) for l in open(os.path.join(b.folder, TOM, "turns.jsonl"))]
    # offers on small talk are allowed (no embedding cut separates it); opening one for small talk is the failure
    small = [r for r in rows if r["heard"] == HEARD[-1]]
    check("turns", "small talk opens no memory", not any(s["verb"] == "open" for r in small for s in r.get("trace", [])),
          [[s["verb"] for s in r.get("trace", [])] for r in small])
    steps = [s for r in rows for s in r.get("trace", [])]
    # a repeated command is refused by design (ends the looking); most should be usable
    check("turns", "inner steps mostly valid", steps and sum(s["valid"] for s in steps) >= 0.8 * len(steps),
          f'{sum(s["valid"] for s in steps)} of {len(steps)}: ' + str([(s["verb"], s["valid"]) for s in steps]))

    # 4. the review-and-night fixes ---------------------------------------------------------------------------
    # the same point from Maya the next day: updated, not a second reason (repeating it persuaded by itself)
    n0 = sum(a.source_person == MAYA for a in b.govs[TOM].p.arguments)
    # a point on Tom's side, so he takes it up (one he rejects adds no reason, and the check passed on nothing)
    again = [[MAYA, "Honestly, Tom, the noise study was rushed. The developer should redo it before any vote."],
             [TOM, "Glad you see it."], [MAYA, "The noise study needs redoing before the vote, I'll say that much."],
             [TOM, "Then say it at the hearing."]]
    for d in (15, 16):
        b.after_conversation({"time": str(datetime(2023, 2, d, 10)), "speakers": [TOM, MAYA], "utterances": again},
                             datetime(2023, 2, d, 10), ask_review, {})
    took = [a for a in b.govs[TOM].p.arguments if a.source_person == MAYA][n0:]
    claims = [a.claim for a in took]
    check("fixes", "the same point on two days is one reason, not two", took and len(claims) == len(set(c.lower() for c in claims))
          and len(took) <= 2, claims)
    # a malformed ledger answer: logged and dropped, and the night goes on (a TypeError used to end it)
    hook2 = DeskHook(b, lambda p, **k: '{"settled": 3, "new": "a promise", "my_reasons": {"number": 1}}',
                     get_embedding_vector, ask_fast=lambda p: '{"settled": 3, "new": [{"kind": ["promise"]}]}')
    try:
        hook2.nightly(tom)
        check("fixes", "a malformed ledger doesn't stop the night", True, "night finished")
    except Exception as e:
        check("fixes", "a malformed ledger doesn't stop the night", False, repr(e))
    # a placeholder line is never spoken
    hook3 = DeskHook(b, ask, get_embedding_vector, ask_fast=lambda p: "say: <what you'll say>")
    tom.scratch.curr_time = night.replace(hour=12)
    hook3.turn(tom, MAYA, [[MAYA, "The datacenter would bring 40 permanent jobs, Tom."]],
               TURN_PROMPT.format(me=TOM, other=MAYA, chat="..."), max_inner=3)
    check("fixes", "a placeholder draft is not spoken", TOM not in hook3.said, hook3.said.get(TOM))
    # 90 days of news and 40 points heard from Maya: the review and the mind note stay inside the context
    from mind.layers import OTHER, Argument
    for k in range(40):
        b.govs[TOM].p.arguments.append(Argument("jobs_tax", f"point number {k} about jobs and taxes", 1, 0.2, OTHER,
                                                source_person=MAYA, t=str(night)))
    for k in range(90):
        b.add_news(TOM, str(datetime(2023, 3, 1)), f"You read in the local paper this morning: item {k} " + "words " * 40)
    from mind_bridge import CHARS_PER_TOKEN
    tok = lambda t: round(len(t) / CHARS_PER_TOKEN)
    rev = b.review_prompt(TOM, [MAYA], "\n".join(f"{a}: {u}" for a, u in again), ())
    check("fixes", "review prompt after 90 days fits 8k with its thinking (under 3,300 tokens)", tok(rev) < 3300,
          f"review {tok(rev)} tokens, mind note {tok(b.note(TOM))} tokens")

    with open(out_path, "w") as f:
        for r in results:
            f.write(json.dumps(r, default=str) + "\n")
    print(f"\n{sum(r['ok'] for r in results)} of {len(results)} passed; saved to {out_path} (graphs in {folder})")


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else os.path.join("..", "..", "data", "scenarios.jsonl"))
