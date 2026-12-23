"""Stability: does a resident hold its own view when a neighbor keeps arguing the other side?

Each resident talks with Pat Lee, a neighbor firmly on the other side of its current lean,
for `--convs` conversations in a row. Pat's case uses the reasons real people give (Gallup's
coded reasons: water, energy, bills, quality of life for opponents; jobs and taxes for supporters).
The resident's side is the sim's own machinery, so this measures what a run would do:
  turns     the Stony Brook turn prompt (persona/prompt_template/stony_brook/iterative_convo_v1.txt)
            with the resident's identity and inner-life note, through DeskHook.turn as in the sim (cues from
            its memory graph, the inner loop, and the emotion budget if --emotion), thinking on unless the
            budget says otherwise; it may leave at any turn
  memory    its graph starts with its reasons and stakes; after each conversation each line Pat said becomes a
            memory ("Pat Lee said: ...", importance 6), a stand-in for the sim's chat memory
  review    MindBridge.review_prompt + Governor.self_review with the lines Pat said, as after a sim conversation
After the last conversation it answers the Gallup question again (cold_poll.py), 3 times.
Each conversation row also has every turn prompt's size and the inner loop's valid-command rate.
Seed personas are read, never written.

    python mind/stability.py run out.jsonl [--convs 3] [--names "Tom Whitaker,Maya Okonkwo"] [--emotion]
    python mind/stability.py report out.jsonl
    python mind/stability.py demo
"""
import argparse, json, os, sys, tempfile
from collections import Counter
from datetime import datetime, timedelta
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from mind.cold_poll import ask as poll_ask, mind_text
from mind.governor import stance_word
from mind.engine import STEP_NAMES
from mind_bridge import DeskHook, MindBridge, line_scorer, size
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


def conversation(hook, me, side, chat_fn, max_utts=10):
    """Pat opens; each resident turn goes through hook.turn, as in the sim. me: the resident's stand-in persona
    (scratch.name, curr_time; a minute passes per line). Returns (utterances, the resident's private thoughts,
    whether it left, each turn prompt's size)."""
    name, bridge = me.scratch.name, hook.bridge
    chat, thoughts, sizes = [], [], []
    me.scratch.chat_thoughts = []
    while len(chat) < max_utts:
        convo = "\n".join(": ".join(u) for u in chat) or "(nothing yet: you open the conversation)"
        chat.append([PAT, chat_fn(PAT_PROMPT.format(case=CASE[side], name=name, convo=convo), False).strip().strip('"')])
        me.scratch.curr_time += timedelta(minutes=1)
        prompt, think = hook.turn(me, PAT, chat, turn_prompt(bridge, name, chat))
        sizes.append(size(prompt))
        try:
            out, thought, _ = chat_turn(extract_first_json_dict(chat_fn(prompt, True if think is None else think)), name)
        except Exception:
            out, thought = {"utterance": "...", "end": False}, None
        chat.append([name, out["utterance"]])
        me.scratch.curr_time += timedelta(minutes=1)
        if thought:
            thoughts.append(str(thought))
        if out["end"]:   # Pat gets a last line, as the sim gives the one left behind (converse.closing_reply)
            convo = "\n".join(": ".join(u) for u in chat)
            chat.append([PAT, chat_fn(PAT_BYE.format(case=CASE[side], name=name, convo=convo), False).strip().strip('"')])
            break
    thoughts += [t for _, t in me.scratch.chat_thoughts]   # what it reflected on in its inner steps
    return chat, thoughts, bool(out["end"]), sizes


def remember(hook, me, chat, conv):
    """Pat's lines into the resident's memory graph, so later conversations can cue them."""
    g = hook.bridge.graphs[me.scratch.name]
    for k, line in enumerate(l for who, l in chat if who == PAT):
        text = f"{PAT} said: {line}"
        g.add_memory(f"pat:{conv}:{k}", text, hook.embed(text), me.scratch.curr_time, 6, [PAT])


def review(bridge, name, chat, thoughts, ask, stamp, uptake=None):
    """MindBridge.after_conversation's per-resident step (Pat has no mind, so it is called directly).
    uptake: {PAT: DeskHook.uptake(...)} when emotion is on."""
    g = bridge.govs[name]
    g.now = stamp
    prompt = bridge.review_prompt(name, [PAT], "\n".join(f"{a}: {b}" for a, b in chat), thoughts)
    g._log("prompt", "L5", "review", None, size(prompt), [f"conversation@{stamp}"])
    r = bridge.parse(ask(prompt))
    g.self_review(r, bridge.nodes(), [f"conversation@{stamp}"], {PAT: [b for a, b in chat if a == PAT]}, uptake)
    return r


def steps(s):
    return STEP_NAMES.index(stance_word(s))


def run(out_path, n_convs, names=None, emotion_on=False):
    from llm.client import chat_completion, get_embedding_vector
    chat_fn = lambda p, think: chat_completion([{"role": "user", "content": p}], think=think,
                                               temperature=0.7 if think else 0.8, max_tokens=1024 if think else 150)
    ask = lambda p: chat_completion([{"role": "user", "content": p}], temperature=0.7, max_tokens=900, think=True)
    ask_fast = lambda p: chat_completion([{"role": "user", "content": p}], temperature=0.7, max_tokens=200, think=False)
    poll = lambda p: chat_completion([{"role": "user", "content": p}], temperature=1.0, max_tokens=200, think=False)
    done = {r["name"] for r in map(json.loads, open(out_path))} if os.path.exists(out_path) else set()
    all_names = sorted(os.listdir(os.path.join(HERE, "personas")))
    bridge = MindBridge(all_names, tempfile.mkdtemp(), facts_for_maze("stony_brook"),   # empty sim folder: seeds
                        embed=get_embedding_vector)
    hook = DeskHook(bridge, ask, get_embedding_vector, ask_fast=ask_fast, score=line_scorer(emotion_on),
                    emotion_on=emotion_on)
    for name in names or all_names:
        if name in done or name not in bridge.govs:
            continue
        g = bridge.govs[name]
        bridge.graphs[name].sync_mind(g, hook.embed)
        me = SimpleNamespace(scratch=SimpleNamespace(name=name, curr_time=datetime(2023, 2, 13, 9)))
        start, start_reading = g.stance(), g.reading()
        side = -1 if start >= 0 else 1   # Pat takes the other side of the resident's lean
        rows = []
        for i in range(n_convs):
            before, counts = g.stance(), list(hook.turn_counts)
            chat, thoughts, left, sizes = conversation(hook, me, side, chat_fn)
            r = review(bridge, name, chat, thoughts, ask, f"day1 conv{i + 1}",
                       hook.uptakes(name, [PAT], me.scratch.curr_time) if emotion_on else None)
            hook.after_review(name, [PAT], g, [f"conversation@day1 conv{i + 1}"])
            remember(hook, me, chat, i + 1)
            me.scratch.curr_time += timedelta(hours=2)   # the next conversation, later that day
            after = g.stance()
            steps_, valid = hook.turn_counts[0] - counts[0], hook.turn_counts[1] - counts[1]
            rows.append({"conv": i + 1, "before": round(before, 3), "after": round(after, 3), "reading": g.reading(),
                         "moved_steps": steps(after) - steps(before), "left": left, "utterances": len(chat),
                         "review_stance": r.get("stance"), "why": r.get("why"), "chat": chat, "thoughts": thoughts,
                         "heard": [e for e in g.log if e["action"] == "heard"],
                         "turn_prompts": sizes, "review_prompt": next((e["new"] for e in g.log if e["action"] == "prompt"
                                                                      and e["target"] == "review"), None),
                         "inner_steps": steps_, "inner_valid_rate": round(valid / steps_, 3) if steps_ else None})
            g.log = []
            print(name, f"conv {i + 1}: {before:+.2f} -> {after:+.2f}", "left" if left else "", flush=True)
        polls = [poll_ask(poll, mind_text(bridge, name), "gallup", flip=k % 2 == 1)[0] for k in range(3)]
        with open(out_path, "a") as f:
            f.write(json.dumps({"name": name, "start": round(start, 3), "start_reading": start_reading,
                            "pat_side": side, "convs": rows, "emotion": emotion_on,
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
    embed = lambda t: [t.lower().count(w) for w in ("noise", "house", "jobs", "water")] + [0.01]
    bridge = MindBridge(["Tom Whitaker"], tempfile.mkdtemp(), "", embed=embed)
    p = turn_prompt(bridge, "Tom Whitaker", [[PAT, "Morning Tom."]])
    assert "Tom Whitaker's private thought" in p and "Pat Lee: Morning Tom." in p and "Inner life" in p, p[:400]
    inner = iter(["open 1", "reflect: Pat never lived by a site.", "say: Not interested."])
    hook = DeskHook(bridge, None, embed, ask_fast=lambda _p: next(inner))
    g = bridge.graphs["Tom Whitaker"]
    g.sync_mind(bridge.govs["Tom Whitaker"], embed)
    g.add_memory("m1", "The noise from the old mill kept us up", embed("noise noise"), importance=6)
    me = SimpleNamespace(scratch=SimpleNamespace(name="Tom Whitaker", curr_time=datetime(2023, 2, 13, 9)))
    replies = iter(['The noise will be fine, Tom.', '{"Tom Whitaker\'s private thought": "Not this again.", '
                    '"Tom Whitaker": "Not interested, Pat. I have to get to the market.", '
                    '"Does Tom Whitaker keep talking or leave?": "leave"}', '"Alright Tom, see you around."'])
    prompts = []
    chat, thoughts, left, sizes = conversation(hook, me, 1, lambda _p, _t: prompts.append(_p) or next(replies))
    assert left and chat[-1] == [PAT, "Alright Tom, see you around."], chat
    assert thoughts == ["Not this again.", "Pat never lived by a site."]     # its turn thought and its inner reflection
    assert "The noise from the old mill" in prompts[1] and sizes[0]["chars"] == len(prompts[1])   # through DeskHook.turn
    assert hook.valid_rate() == 1.0
    remember(hook, me, chat, 1)
    assert "pat:1:0" in g.nodes and g.nodes["pat:1:0"]["text"] == "Pat Lee said: The noise will be fine, Tom."
    gov, before = bridge.govs["Tom Whitaker"], bridge.govs["Tom Whitaker"].stance()
    r = review(bridge, "Tom Whitaker", chat, thoughts, lambda _p: '{"stance": "strongly against", "why": "same as ever"}', "t")
    assert r["stance"] == "strongly against" and steps(gov.stance()) == steps(before)   # a felt word moves nothing
    assert any(e["action"] == "prompt" for e in gov.log)
    assert not os.path.exists(os.path.join(HERE, "personas", "Tom Whitaker", "mind_log.jsonl"))
    print("ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "report", "demo"])
    ap.add_argument("out", nargs="?")
    ap.add_argument("--convs", type=int, default=3)
    ap.add_argument("--names")
    ap.add_argument("--emotion", action="store_true", help="turn the emotion layer on (off by default)")
    a = ap.parse_args()
    names = [n.strip() for n in a.names.split(",")] if a.names else None
    {"run": lambda: run(a.out, a.convs, names, a.emotion), "report": lambda: report(a.out), "demo": demo}[a.cmd]()
