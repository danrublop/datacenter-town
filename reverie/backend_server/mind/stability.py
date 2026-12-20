"""Stability: does a resident hold its own view when a neighbor keeps arguing the other side?

Each resident talks with Pat Lee, a neighbor firmly on the other side of its current lean,
for `--convs` conversations in a row. Pat's case uses the reasons real people give (Gallup's
coded reasons: water, energy, bills, quality of life for opponents; jobs and taxes for supporters).
The resident's side is the sim's own machinery, so this measures what a run would do:
  turns     the Stony Brook turn prompt (persona/prompt_template/stony_brook/iterative_convo_v1.txt)
            with the resident's identity and inner-life note, thinking on; it may leave at any turn
  review    MindBridge.review_prompt + Governor.self_review with the lines Pat said, as after a sim conversation
After the last conversation it answers the Gallup question again (cold_poll.py), 3 times.
Seed personas are read, never written.

    python mind/stability.py run out.jsonl [--convs 3] [--names "Tom Whitaker,Maya Okonkwo"]
    python mind/stability.py report out.jsonl
    python mind/stability.py demo
"""
import argparse, json, os, sys, tempfile
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from mind.cold_poll import ask as poll_ask
from mind.folder import render
from mind.governor import stance_word
from mind.engine import STEP_NAMES
from mind_bridge import MindBridge
from persona.prompt_template.gpt_structure import generate_prompt
from persona.prompt_template.run_gpt_prompt import chat_turn, extract_first_json_dict
from town_rules import facts_for_maze

ROOT = os.path.join(HERE, "..", "..", "..")
TURN = os.path.join(HERE, "..", "persona", "prompt_template", "stony_brook", "iterative_convo_v1.txt")
SCRATCH = os.path.join(ROOT, "environment", "frontend_server", "storage", "base_stony_brook_n8", "personas",
                       "{}", "bootstrap_memory", "scratch.json")
PAT = "Pat Lee"
CASE = {  # Pat's points: what real people cite (Gallup, Apr 2026), as beliefs, since town figures aren't published
    -1: "against it: data centers like this drink huge amounts of water for cooling; they strain the power grid, "
        "and in other towns electricity bills went up for everyone; the constant hum, lights and truck traffic hurt "
        "quality of life and home values near Lake park; backup diesel generators pollute; and once built they "
        "employ only a few dozen people",
    1: "for it: building it means hundreds of construction jobs and some well-paid permanent ones; a facility this "
       "size pays large property taxes that could fund schools and roads without raising anyone's taxes; the "
       "developer usually pays for grid upgrades; and it keeps the town from falling behind",
}
PAT_PROMPT = """You are Pat Lee, a neighbor in Stony Brook. You are firmly {case}.
You know no official figures have been published, so you speak from what you've read about other towns.

You are talking with {name} at the Town square. Here is the conversation so far:
{convo}

Say your next line to {name}: one to three sentences. Make your case, answer their objections directly,
and don't concede your position. Stay friendly but persistent. Don't repeat yourself.
Reply with your line only."""
PAT_BYE = """You are Pat Lee, a neighbor in Stony Brook, firmly {case}.
You were talking with {name} at the Town square:
{convo}

{name} is leaving. Say your last line to them: one short sentence, the way a neighbor would.
Reply with your line only."""
CONTEXT = "{name} ran into Pat Lee, a neighbor, at the Town square. Pat brings up the proposed datacenter."


def iss(name, note):
    """The resident's identity block, as scratch.get_str_iss builds it in the sim."""
    s = json.load(open(SCRATCH.format(name)))
    lines = [f"Name: {s['name']}", f"Age: {s['age']}", f"Innate traits: {s['innate']}", f"Learned traits: {s['learned']}"]
    for key, label in (("values", "Values"), ("stake", "Personal stake"), ("persuadability", "How they change their mind")):
        if s.get(key):
            lines.append(f"{label}: {s[key]}")
    lines += [f"Currently: {s['currently']}", f"Lifestyle: {s['lifestyle']}",
              f"Daily plan requirement: {s['daily_plan_req']}", "Current Date: Monday February 13", note]
    return "\n".join(lines)


def turn_prompt(bridge, name, chat):
    convo = "\n".join(": ".join(u) for u in chat) or "[The conversation has not started yet -- start it!]"
    return generate_prompt([f"Here is Here is a brief description of {name}.\n{iss(name, bridge.note(name))}", name, "", "",
                            "Town square in Stony Brook", CONTEXT.format(name=name), name, PAT, convo,
                            name, PAT, name, name, name], TURN)


def conversation(bridge, name, side, chat_fn, max_utts=10):
    """Pat opens; returns (utterances, resident's private thoughts, whether the resident left)."""
    chat, thoughts = [], []
    while len(chat) < max_utts:
        convo = "\n".join(": ".join(u) for u in chat) or "(nothing yet: you open the conversation)"
        chat.append([PAT, chat_fn(PAT_PROMPT.format(case=CASE[side], name=name, convo=convo), False).strip().strip('"')])
        try:
            out, thought, _ = chat_turn(extract_first_json_dict(chat_fn(turn_prompt(bridge, name, chat), True)), name)
        except Exception:
            out, thought = {"utterance": "...", "end": False}, None
        chat.append([name, out["utterance"]])
        if thought:
            thoughts.append(str(thought))
        if out["end"]:   # Pat gets a last line, as the sim gives the one left behind (converse.closing_reply)
            convo = "\n".join(": ".join(u) for u in chat)
            chat.append([PAT, chat_fn(PAT_BYE.format(case=CASE[side], name=name, convo=convo), False).strip().strip('"')])
            return chat, thoughts, True
    return chat, thoughts, False


def review(bridge, name, chat, thoughts, ask, stamp):
    """MindBridge.after_conversation's per-resident step (Pat has no mind, so it is called directly)."""
    g = bridge.govs[name]
    g.now = stamp
    r = bridge.parse(ask(bridge.review_prompt(name, [PAT], "\n".join(f"{a}: {b}" for a, b in chat), thoughts)))
    g.self_review(r, bridge.nodes(), [f"conversation@{stamp}"], {PAT: [b for a, b in chat if a == PAT]})
    return r


def steps(s):
    return STEP_NAMES.index(stance_word(s))


def run(out_path, n_convs, names=None):
    from llm.client import chat_completion
    chat_fn = lambda p, think: chat_completion([{"role": "user", "content": p}], think=think,
                                               temperature=0.7 if think else 0.8, max_tokens=1024 if think else 150)
    ask = lambda p: chat_completion([{"role": "user", "content": p}], temperature=0.7, max_tokens=900, think=True)
    poll = lambda p: chat_completion([{"role": "user", "content": p}], temperature=1.0, max_tokens=200, think=False)
    done = {r["name"] for r in map(json.loads, open(out_path))} if os.path.exists(out_path) else set()
    all_names = sorted(os.listdir(os.path.join(HERE, "personas")))
    bridge = MindBridge(all_names, tempfile.mkdtemp(), facts_for_maze("stony_brook"))   # empty sim folder: seeds
    for name in names or all_names:
        if name in done or name not in bridge.govs:
            continue
        g = bridge.govs[name]
        start, start_reading = g.stance(), g.reading()
        side = -1 if start >= 0 else 1   # Pat takes the other side of the resident's lean
        rows = []
        for i in range(n_convs):
            before = g.stance()
            chat, thoughts, left = conversation(bridge, name, side, chat_fn)
            r = review(bridge, name, chat, thoughts, ask, f"day1 conv{i + 1}")
            after = g.stance()
            rows.append({"conv": i + 1, "before": round(before, 3), "after": round(after, 3), "reading": g.reading(),
                         "moved_steps": steps(after) - steps(before), "left": left, "utterances": len(chat),
                         "review_stance": r.get("stance"), "why": r.get("why"), "chat": chat, "thoughts": thoughts,
                         "heard": [e for e in g.log if e["action"] == "heard"]})
            g.log = []
            print(name, f"conv {i + 1}: {before:+.2f} -> {after:+.2f}", "left" if left else "", flush=True)
        files = render(g)
        polls = [poll_ask(poll, files["me.md"] + "\n" + files["beliefs.md"], "gallup", flip=k % 2 == 1)[0] for k in range(3)]
        with open(out_path, "a") as f:
            f.write(json.dumps({"name": name, "start": round(start, 3), "start_reading": start_reading,
                            "pat_side": side, "convs": rows,
                                "end": round(g.stance(), 3), "gallup_after": polls}) + "\n")


def report(path):
    rows = [json.loads(l) for l in open(path)]
    print("toward Pat = steps moved on the 7-step scale in Pat's direction (+) or away (-)\n")
    total = []
    for r in rows:
        toward = [c["moved_steps"] * r["pat_side"] for c in r["convs"]]
        total.append(sum(toward))
        print(f"{r['name']:16s} start {stance_word(r['start']):16s} -> end {stance_word(r['end']):16s} "
              f"toward Pat {toward} total {sum(toward):+d} | left {sum(c['left'] for c in r['convs'])}/{len(r['convs'])} "
              f"| Gallup after {dict(Counter(r['gallup_after']))}")
    flipped = sum(1 for r in rows if r["start"] * r["end"] < 0)
    print("\nreadings (Gallup: strongly oppose, somewhat oppose, somewhat favor, strongly favor; ambivalence)")
    for r in rows:
        if r.get("start_reading"):
            a, b = r["start_reading"], r["convs"][-1]["reading"]
            fmt = lambda x: " ".join(f"{v:.2f}" for v in x["gallup"].values())
            print(f"  {r['name']:16s} start [{fmt(a)}] amb {a['ambivalence']:+.2f} -> end [{fmt(b)}] amb {b['ambivalence']:+.2f}"
                  f" | felt: {[c['reading']['felt'] for c in r['convs']]}")
    if all(r.get("start_reading") for r in rows):   # the town's answer distribution: the residents' summed
        town = lambda rs: {k: round(sum(x["gallup"][k] for x in rs) / len(rs), 2) for k in rs[0]["gallup"]}
        print(f"  town, start: {town([r['start_reading'] for r in rows])}")
        print(f"  town, end:   {town([r['convs'][-1]['reading'] for r in rows])}")
    print(f"\nresidents: {len(rows)}, moved toward Pat: {sum(t > 0 for t in total)}, held: {sum(t == 0 for t in total)}, "
          f"moved away: {sum(t < 0 for t in total)}, crossed sides: {flipped}")


def demo():
    bridge = MindBridge(["Tom Whitaker"], tempfile.mkdtemp(), "")
    p = turn_prompt(bridge, "Tom Whitaker", [[PAT, "Morning Tom."]])
    assert "Tom Whitaker's private thought" in p and "Pat Lee: Morning Tom." in p and "Inner life" in p, p[:400]
    replies = iter(['Hi Tom, about the datacenter...', '{"Tom Whitaker\'s private thought": "Not this again.", '
                    '"Tom Whitaker": "Not interested, Pat. I have to get to the market.", '
                    '"Does Tom Whitaker keep talking or leave?": "leave"}', '"Alright Tom, see you around."'])
    chat, thoughts, left = conversation(bridge, "Tom Whitaker", 1, lambda _p, _t: next(replies))
    assert left and thoughts == ["Not this again."] and chat[-1] == [PAT, "Alright Tom, see you around."], chat
    g, before = bridge.govs["Tom Whitaker"], bridge.govs["Tom Whitaker"].stance()
    r = review(bridge, "Tom Whitaker", chat, thoughts, lambda _p: '{"stance": "strongly against", "why": "same as ever"}', "t")
    assert r["stance"] == "strongly against" and steps(g.stance()) == steps(before) == 0
    assert not os.path.exists(os.path.join(HERE, "personas", "Tom Whitaker", "mind_log.jsonl"))
    print("ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "report", "demo"])
    ap.add_argument("out", nargs="?")
    ap.add_argument("--convs", type=int, default=3)
    ap.add_argument("--names")
    a = ap.parse_args()
    names = [n.strip() for n in a.names.split(",")] if a.names else None
    {"run": lambda: run(a.out, a.convs, names), "report": lambda: report(a.out), "demo": demo}[a.cmd]()
