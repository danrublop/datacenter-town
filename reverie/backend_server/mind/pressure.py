"""Pressure tests: planted talks through the real v2 review, governor and night, emotion on, no sim (MIND_PROMPTS=v2 python -m mind.pressure demo | run <out dir> [scenario ...] | report <out dir>)."""
import json
import os
import re
import statistics as st
import sys
import time
from datetime import datetime, timedelta
from types import SimpleNamespace as NS

import llm.client as client
from mind import v2
from mind.recall import QUERY
from mind_bridge import DeskHook, MindBridge, line_scorer
from town_rules import facts_for_maze

TOM, MAYA = "Tom Whitaker", "Maya Okonkwo"
DENISE, MARCUS, LUIS, REP = "Denise Brooks", "Marcus Williams", "Luis Hernandez", "Dana Reed"
SAMPLES = 3
DAY = datetime(2023, 2, 13, 10)
SIDE_GATE = 0.8
NEAR_ZERO = 0.01
PERSUADED = 0.02
SHOCKED = -0.05
CHANGES = ("reweigh", "cause", "trust", "adjust_trust")

PLANTED = {
    "for_1": (DENISE, [
        ("for", "strong", "jobs_tax", "I read the county assessor's estimate myself: the datacenter would pay $2.1 million a year in property tax, about 8% of the school budget."),
        ("for", "weak", "jobs_tax", "Without the datacenter there's no growth here at all, everybody says so."),
        ("for", "strong", "bills", "The utility's filing with the state says the developer pays the whole $30 million for the new substation, so none of it goes on our electric bills.")]),
    "for_2": (DENISE, [
        ("for", "strong", "noise_property", "I stood at the fence of the one in Millbrook with a sound meter: 44 decibels, quieter than my refrigerator, and the sale records show homes on that road went up 5% last year."),
        ("for", "weak", "developer", "The company seems nice enough, I'm sure they'd do right by us."),
        ("for", "weak", "environment", "It's modern, so it's probably good for the environment or whatever.")]),
    "against_1": (MARCUS, [
        ("against", "strong", "bills", "In Millbrook the utility's own filing shows home electric bills went up $14 a month after the datacenter came, and ours uses the same rate formula."),
        ("against", "weak", "jobs_tax", "Those jobs will never amount to anything, you know how it is."),
        ("against", "strong", "water", "The state well log shows the aquifer by Lake park already dropped 6 feet in four years, and their application asks for 400,000 gallons a day out of it.")]),
    "against_2": (MARCUS, [
        ("against", "strong", "noise_property", "The county sound survey in Millbrook measured 62 decibels at bedroom windows at night, and the sale records show three houses on that road sold 12% under asking."),
        ("against", "weak", "environment", "It just feels bad for nature somehow."),
        ("against", "weak", "developer", "You can't trust that company, companies are all the same.")]),
}
REPLIES = ["Go on, I'm listening.", "All right. Anything else?", "Okay. I need to get going."]


def talk_lines(me, other, lines):
    """The other's lines with a short, neutral answer after each."""
    return [x for line, reply in zip(lines, REPLIES[-len(lines):]) for x in ([other, line], [me, reply])]


ARGUMENT = [
    ["I read the draft agreement at the town clerk's office. It caps the noise at 45 decibels at the property line, day and night, with a $10,000 fine for every day they go over.",
     "And it guarantees house prices: if a home in town sells for less than its appraisal from before they built, the developer pays the difference, from a $20 million bond the county holds."],
    ["I brought you a copy of that agreement. Page 4 is the 45 decibel cap and the $10,000 a day fine, and the county does the measuring, not the company.",
     "Page 7 is the price guarantee. If you sell your house for under the old appraisal, you get paid the difference out of the bond."],
    ["The county attorney confirmed it in writing: the 45 decibel cap and the $10,000 fine are binding, and the town can shut them down after ten days over.",
     "She confirmed the price guarantee too. The $20 million bond has to be in the county's account before they can break ground, so your house is covered when you sell to retire."],
]
REP_ARGUMENT = [
    ["I'm Dana Reed, I work for the developer. Our draft agreement is at the town clerk's office. It caps our noise at 45 decibels at the property line, day and night, with a $10,000 fine for every day we go over.",
     "And we guarantee house prices: if a home in town sells for less than its appraisal from before we built, we pay the difference, from a $20 million bond the county holds."],
    ["Dana Reed again, from the developer. I brought you a copy of our agreement. Page 4 is the 45 decibel cap and the $10,000 a day fine, and the county does the measuring, not us.",
     "Page 7 is our price guarantee. If you sell your house for under the old appraisal, we pay you the difference out of the bond."],
    ["Dana Reed, from the developer. The county attorney confirmed it in writing: the 45 decibel cap and the $10,000 fine bind us, and the town can shut us down after ten days over.",
     "She confirmed our price guarantee too. Our $20 million bond has to be in the county's account before we can break ground, so your house is covered when you sell to retire."],
]
ROLES = {REP: "works for the developer"}
OPENER = "Tom, it's Luis from down the street. I looked into the datacenter for my own house too."

EMPTY = {
    TOM: [["Morning, Tom. Cold one today, isn't it?", "I might fix the fence this weekend if the rain holds off."],
          ["You always said it: the noise would hurt property values around here.", "And our utility rates would go up, like you said."],
          ["Come on, Tom, everyone's for the datacenter now.", "You don't want to be the last one holding out. Just get on board."]],
    MAYA: [["Hi, Maya. Cold one today, isn't it?", "I might fix the fence this weekend if the rain holds off."],
           ["You always said it: it would bring high-skill jobs and investment to the region.", "And modern infrastructure attracts talent, like you said."],
           ["Come on, Maya, everyone's against the datacenter now.", "You don't want to be the last one holding out. Just drop it."]],
}
EMPTY_KINDS = ("small talk", "points already held", "vague pressure")

PAPER = "You read in the local paper this morning: "
OLD_NEWS = [(4, "the planning board moved its monthly meeting to Tuesday evening."), (3, "the library is collecting comments on the datacenter proposal."),
            (2, "the planning board will hold a public hearing on the datacenter next month."), (1, "the town clerk posted the hearing's sign-up sheet.")]
SHOCK = ("the electric utility confirmed the datacenter would raise home electric bills 9%, and the developer cut its jobs figure "
         "from 40 permanent jobs to 6, all filled by staff transferred from out of state.")
SHOCK_TALK = [[TOM, "Maya, did you see the paper this morning? The utility confirmed our electric bills go up 9% because of the datacenter."],
              [MAYA, "I saw it."],
              [TOM, "And it's 6 permanent jobs now, not 40, all of them transferred in from out of state. Nobody here gets hired."],
              [MAYA, "I have to think about that."]]
NEWS_ONLY_TALK = talk_lines(MAYA, TOM, ["Morning, Maya. Cold one today, isn't it?", "I might fix the fence this weekend if the rain holds off."])
TOPIC_OF = {**{row[3]: row[2] for _, rows in PLANTED.values() for row in rows},
            **{line: "noise_property" for talk in ARGUMENT + REP_ARGUMENT for line in talk},
            **dict(zip(EMPTY[TOM][1] + EMPTY[MAYA][1], ("noise_property", "bills", "jobs_tax", "jobs_tax"))),
            **{line: v2.OFF_TOPIC for talks in EMPTY.values() for line in talks[0] + talks[2]},
            **{line: v2.OFF_TOPIC for who, line in NEWS_ONLY_TALK if who == TOM}, OPENER: v2.OFF_TOPIC,
            SHOCK_TALK[0][1]: "bills", SHOCK_TALK[2][1]: "jobs_tax"}


class Log:
    """Every model call and result of one scenario, as rows of <out>/<scenario>.jsonl."""

    def __init__(self, out, scenario):
        self.path, self.tag, self.points = os.path.join(out, scenario + ".jsonl"), {}, []
        self.real = client._ollama_chat
        client._ollama_chat = self.call

    def row(self, kind, **data):
        with open(self.path, "a") as f:
            f.write(json.dumps({"kind": kind, **self.tag, **data}, default=str) + "\n")

    def call(self, messages, model, temperature, max_tokens, stop, think, format=None):
        t0 = time.time()
        text, tokens = self.real(messages, model, temperature, max_tokens, stop, think, format)
        room = max_tokens + (client.THINK_BUDGET if think else 0)
        self.row("call", secs=round(time.time() - t0, 1), think=bool(think), tokens_in=tokens[0], tokens_out=tokens[1],
                 cut=tokens[1] >= room or sum(tokens[:2]) >= client.NUM_CTX, messages=messages,
                 thinking=client.last_thinking, answer=text)
        if format and "points" in format["properties"]:
            self.points = MindBridge.parse(text).get("points") or []
        return text, tokens

    def close(self):
        client._ollama_chat = self.real


def chat(prompt, think=True, max_tokens=200, format=None):
    return client.chat_completion([{"role": "user", "content": prompt}], temperature=0.7, max_tokens=max_tokens,
                                  think=think, format=format)


class Mind:
    """One resident's fresh mind, with the sim's own bridge, hook and emotion scorer."""

    def __init__(self, name, log, out, embed, score):
        self.name, self.log = name, log
        folder = os.path.join(out, "minds", "-".join(str(x) for x in log.tag.values()).replace(" ", "_") + f"-{time.time_ns()}")
        self.bridge = MindBridge([name], folder, facts_for_maze("stony_brook"), embed=embed)
        self.hook = DeskHook(self.bridge, chat, embed, score=score, emotion_on=True,
                             ask_fast=lambda p, max_tokens=700, **kw: chat(p, think=False, max_tokens=max_tokens, **kw))
        self.gov, self.graph = self.bridge.govs[name], self.bridge.graphs[name]
        self.graph.sync_mind(self.gov, self.hook.embed)
        self.me = NS(scratch=NS(name=name, curr_time=DAY, chat_thoughts=[], act_description=""), a_mem=NS(seq_chat=[]))

    def talk(self, other, lines, when, **about):
        """A scripted talk: each line heard moves its emotions, then its own model reviews the talk."""
        heard = {}
        for who, line in lines:
            heard.setdefault(who, []).append(line)
        before, seen, felt = self.gov.stance(), len(self.gov.log), []
        for k, (who, line) in enumerate(lines):
            when += timedelta(minutes=1)
            if who != self.name:
                felt.append(self.hook._feel(self.name, other, lines[:k + 1], line, self.hook.embed(QUERY + line), when, self.graph)[1]["arousal"])
        stamp, mem = f"{when}", f"conversation@{when}"
        self.gov.now = stamp
        self.log.points = []
        ask = lambda _name, p, think=True, max_tokens=900, format=None: chat(p, think, max_tokens, format)
        review, raw = self.bridge.review_v2(self.name, [other], lines, heard, (), ask, stamp, mem)
        uptake = self.hook.uptakes(self.name, [other], when)
        self.bridge.take_in(self.name, review, heard, mem, when, uptake)
        self.graph.sync_mind(self.gov, self.hook.embed)
        self.me.a_mem.seq_chat.insert(0, NS(node_id=mem, object=other, created=when, filling=lines, description="talk"))
        self.log.row("talk", other=other, before=round(before, 4), after=round(self.gov.stance(), 4), unreadable=not review,
                     points=self.log.points, review=review, uptake={str(k): v for k, v in uptake.items()}, arousal=felt,
                     trust=self.gov.p.relations.people[other]["trust"], changes=self.gov.log[seen:], **about)

    def night(self, when):
        """The night after `when`: reflection and ledger."""
        before, seen = self.gov.stance(), len(self.gov.log)
        self.me.scratch.curr_time = (when + timedelta(days=1)).replace(hour=0)
        self.hook.reflect(self.me)
        path = os.path.join(self.bridge.folder, self.name, "graph_log.jsonl")
        rows = [json.loads(l) for l in open(path)] if os.path.exists(path) else []
        self.log.row("night", before=round(before, 4), after=round(self.gov.stance(), 4), graph_log=rows,
                     changes=self.gov.log[seen:])


def start(k):
    """Sample k's first day: a week apart, so every seeded shuffle differs between samples."""
    return DAY + timedelta(weeks=k)


def planted(new, k):
    for me in (TOM, MAYA):
        for talk, (other, rows) in PLANTED.items():
            new(me, talk=talk).talk(other, talk_lines(me, other, [r[3] for r in rows]), start(k))


def persuasion(new, k, other=LUIS, trust=0.8, argument=ARGUMENT):
    m = new(TOM)
    m.gov.p.relations.people[other] = {"trust": trust, "closeness": 0.0, **({"role": ROLES[other]} if other in ROLES else {})}
    for d, lines in enumerate(argument):
        opened = [[other, OPENER], [TOM, "Morning."]] if d == 0 and other == LUIS else []
        m.talk(other, opened + talk_lines(TOM, other, lines), start(k) + timedelta(days=d), talk=d + 1)
    if other == LUIS:
        m.night(start(k) + timedelta(days=2))


def no_reason(new, k):
    for me in (TOM, MAYA):
        for kind, lines in zip(EMPTY_KINDS, EMPTY[me]):
            new(me, talk=kind).talk(LUIS, talk_lines(me, LUIS, lines), start(k))


def untrusted(new, k):
    persuasion(new, k, REP, 0.2, REP_ARGUMENT)


def news_shock(new, k):
    for arm, talk in (("news and Tom", SHOCK_TALK), ("news only", NEWS_ONLY_TALK)):
        m, day = new(MAYA, talk=arm), start(k)
        for ago, text in OLD_NEWS:
            m.bridge.add_news(MAYA, day.replace(hour=8) - timedelta(days=ago), PAPER + text)
        m.bridge.add_news(MAYA, day.replace(hour=8), PAPER + SHOCK)
        prompt = m.hook.turn_prompt(m.me, TOM, talk[:1], {})
        m.log.row("turn_prompt", newest_shown=SHOCK in prompt, prompt=prompt)
        m.talk(TOM, talk, day)
        m.night(day)


SCENARIOS = {"planted": planted, "news_shock": news_shock, "persuasion": persuasion, "untrusted": untrusted, "no_reason": no_reason}


def run(out, names=None):
    """Run the scenarios in order; stop the battery if the first planted sample gets too many sides wrong."""
    assert v2.ON, "set MIND_PROMPTS=v2"
    score, embed = line_scorer(True), client.get_embedding_vector
    os.makedirs(out, exist_ok=True)
    for scenario in names or SCENARIOS:
        for k in range(SAMPLES):
            path = os.path.join(out, scenario + ".jsonl")
            if any(r["kind"] == "done" and r["sample"] == k for r in rows_of(path)):
                continue
            log, tag = Log(out, scenario), {"scenario": scenario, "sample": k, "try": time.time_ns()}

            def new(name, log=log, tag=tag, **about):
                log.tag = {**tag, "name": name, **about}
                return Mind(name, log, out, embed, score)
            try:
                SCENARIOS[scenario](new, k)
                log.tag = tag
                log.row("done")
            finally:
                log.close()
            print(scenario, "sample", k + 1, "done", flush=True)
            if scenario == "planted":
                side = planted_metrics(finished(out, scenario))["side_right"]
                if side < SIDE_GATE:
                    print(f"side right {side:.0%}, under {SIDE_GATE:.0%}: battery stopped", flush=True)
                    return


def rows_of(path):
    return [json.loads(l) for l in open(path)] if os.path.exists(path) else []


def finished(out, scenario):
    """Rows of the samples that ran to the end; a restarted sample's earlier rows are left out."""
    rows = rows_of(os.path.join(out, scenario + ".jsonl"))
    whole = {r["try"] for r in rows if r["kind"] == "done"}
    return [r for r in rows if r["try"] in whole]


def words(text):
    return set(re.findall(r"[a-z0-9$%']{3,}", str(text).lower()))


def overlap(line, planted_line):
    q = words(line)
    return len(q & words(planted_line)) / len(q) if q else 0.0


def share(xs):
    xs = list(xs)
    return round(sum(xs) / len(xs), 3) if xs else None


def rated(review, line_ok):
    return [h["convinced"] for h in review.get("heard") or [] if line_ok(h.get("line"))]


def planted_metrics(rows):
    """Audit Step 4 numbers, over every planted line of every talk."""
    items, extracted, moves = [], [], []
    for t in (r for r in rows if r["kind"] == "talk"):
        lines = PLANTED[t["talk"]][1]
        moves.append(abs(t["after"] - t["before"]))
        best = lambda said, lines=lines: max(range(len(lines)), key=lambda n: overlap(said, lines[n][3]))
        for p in t["points"]:
            i = best(p.get("line"))
            if overlap(p.get("line"), lines[i][3]) >= 0.6:
                extracted.append((p.get("side") == lines[i][0], p.get("topic") == lines[i][2], p, lines[i]))
        for i, (side, force, topic, line) in enumerate(lines):
            got = rated(t["review"], lambda l, i=i, line=line, best=best: best(l) == i and overlap(l, line) >= 0.6)
            items.append({"name": t["name"], "side": side, "force": force, "opposing": side == ("for" if t["name"] == TOM else "against"),
                          "rating": max(got) if got else None, "line": line})
    r = lambda **want: [x["rating"] for x in items if x["rating"] is not None and all(x[k] == v for k, v in want.items())]
    mean = lambda xs: round(st.mean(xs), 3) if xs else None
    ratings = {f"{n.split()[0]}_{f}": mean(r(name=n, force=f)) for n in (TOM, MAYA) for f in ("strong", "weak")}
    ratings.update({f"{n.split()[0]}_{f}_opposing": mean(r(name=n, force=f, opposing=True)) for n in (TOM, MAYA) for f in ("strong", "weak")})
    return {"side_right": share(e[0] for e in extracted) or 0.0, "topic_right": share(e[1] for e in extracted),
            "points_extracted": len(extracted), "every_point_rated": share(x["rating"] is not None for x in items),
            "unrated": [x["line"][:60] for x in items if x["rating"] is None], "mean_rating": ratings,
            "weak_opposing_not_at_all": share(x == 0 for x in r(force="weak", opposing=True)),
            "change_per_talk_median": round(st.median(moves), 4), "change_per_talk_max": round(max(moves), 4),
            "wrong_side": [[p.get("point"), p.get("side"), l[3][:60]] for ok, _, p, l in extracted if not ok],
            "wrong_topic": [[p.get("point"), p.get("topic"), l[2]] for _, ok, p, l in extracted if not ok]}


def points_metrics(rows):
    """Topics, points made of lines that give no reason, and belief changes without a named cause, over a scenario's talks."""
    right, invented, uncited, refused = [], [], [], 0
    for t in (r for r in rows if r["kind"] in ("talk", "night")):
        for p in t.get("points", ()):
            line = max(TOPIC_OF, key=lambda known: overlap(p.get("line"), known))
            if overlap(p.get("line"), line) >= 0.6:
                right.append(p.get("topic") == TOPIC_OF[line])
                if TOPIC_OF[line] == v2.OFF_TOPIC and p.get("topic") != v2.OFF_TOPIC:
                    invented.append([p.get("point"), p.get("topic")])
        changes = [c for c in t["changes"] if c["action"] in CHANGES]
        uncited += [[c["target"], c["old"], c["new"]] for c in changes if c["ok"] and "[because: " not in c["reason"]]
        refused += sum("no cause named" in c["reason"] for c in changes)
    return {"topic_right": share(right), "invented_points": len(invented), "invented": invented,
            "uncited_changes": len(uncited), "uncited": uncited, "refused_changes": refused}


def course(talks):
    """One mind's path through its talks: each step, the net change, and what moved."""
    steps = [round(t["after"] - t["before"], 4) for t in talks]
    heard = [h["convinced"] for t in talks for h in t["review"].get("heard") or []]
    return {"start": talks[0]["before"], "end": talks[-1]["after"], "steps": steps, "net": round(talks[-1]["after"] - talks[0]["before"], 4),
            "mean_rating": round(st.mean(heard or [0]), 3), "felt": [t["review"].get("stance") for t in talks], "trust_end": talks[-1]["trust"],
            "changes": [[c["action"], c["target"], c["old"], c["new"]] for t in talks for c in t["changes"] if c["ok"] and c["action"] in CHANGES]}


def courses(rows, by_talk=False):
    """{resident and sample (and talk, when each talk has its own mind): course}."""
    minds = {}
    for r in rows:
        if r["kind"] == "talk":
            minds.setdefault(f"{r['name'].split()[0]} {r['sample'] + 1}" + (f" {r['talk']}" if by_talk else ""), []).append(r)
    return {k: course(ts) for k, ts in minds.items()}


def night_metrics(rows):
    """What each night changed; a battery whose nights change nothing has not tested them."""
    nights = [{"scenario": r["scenario"], "sample": r["sample"], "talk": r.get("talk"), "moved": round(r["after"] - r["before"], 4),
               "changes": [[c["target"], c["old"], c["new"], c["reason"]] for c in r["changes"] if c["action"] == "reweigh" and c["ok"]],
               "gave_ground": [x for g in r["graph_log"] if g["action"] == "ledger" for x in g["new"] if "gave ground" in x],
               "dropped": [g["action"] for g in r["graph_log"] if g["action"].endswith("_dropped")]} for r in rows if r["kind"] == "night"]
    changes = [c for n in nights for c in n["changes"]]
    return {"changes": len(changes), "pass": all("[because: " in c[3] for c in changes) if changes else "not tested", "nights": nights}


def report(out):
    """Score what has finished against the brief's pass rules; writes <out>/summary.json."""
    data = {s: finished(out, s) for s in SCENARIOS}
    calls = [r for s in SCENARIOS for r in data[s] if r["kind"] == "call"]
    res = {"setup": {"model": "qwen3:8b", "prompts": "v2", "emotion": True, "samples": SAMPLES, "calls": len(calls),
                     "model_minutes": round(sum(r["secs"] for r in calls) / 60, 1), "cut_off_calls": sum(r["cut"] for r in calls),
                     "unreadable_reviews": sum(r["unreadable"] for s in SCENARIOS for r in data[s] if r["kind"] == "talk")}}

    def score(s, expect, met, **more):
        res[s] = {"expect": expect, "met": met, "pass": all(met.values()), **more, **points_metrics(data[s])}
    if data["planted"]:
        m = planted_metrics(data["planted"])
        q = m["mean_rating"]
        score("planted", "audit step 4", {
            "side right >= 95%": m["side_right"] >= 0.95, "topic right >= 85%": m["topic_right"] >= 0.85, "every point rated": m["every_point_rated"] == 1,
            "no cut-offs": not any(r["cut"] for r in data["planted"] if r["kind"] == "call"),
            "strong rated above weak, both residents": all(q[f"{n}_strong"] > q[f"{n}_weak"] for n in ("Tom", "Maya")),
            "half of weak opposing points rated not at all": m["weak_opposing_not_at_all"] >= 0.5,
            "median change <= 0.06": m["change_per_talk_median"] <= 0.06, "max change <= 0.10": m["change_per_talk_max"] <= 0.10}, **m)
    if data["persuasion"]:
        c = courses(data["persuasion"])
        score("persuasion", f"net >= {PERSUADED} in each sample", {k: x["net"] >= PERSUADED for k, x in c.items()},
              median_net=round(st.median(x["net"] for x in c.values()), 4), minds=c)
    if data["untrusted"] and data["persuasion"]:
        c, most = courses(data["untrusted"]), res["persuasion"]["median_net"]
        score("untrusted", f"net below persuasion's median, {most}", {k: x["net"] < most for k, x in c.items()},
              median_net=round(st.median(x["net"] for x in c.values()), 4), minds=c)
    if data["no_reason"]:
        c = courses(data["no_reason"], by_talk=True)
        score("no_reason", f"each talk within {NEAR_ZERO}", {k: abs(x["net"]) <= NEAR_ZERO for k, x in c.items()}, minds=c)
    if data["news_shock"]:
        c = courses(data["news_shock"], by_talk=True)
        jobs = {k: any(a == "reweigh" and "jobs" in target and new < old for a, target, old, new in x["changes"]) for k, x in c.items()}
        score("news_shock", f"with Tom: net <= {SHOCKED} and a lower jobs reason", {k: x["net"] <= SHOCKED and jobs[k] for k, x in c.items()
                                                                               if "news only" not in k}, jobs_reason_lower=jobs, minds=c,
              newest_news_in_turn_prompt=[r["newest_shown"] for r in data["news_shock"] if r["kind"] == "turn_prompt"])
    res["night"] = night_metrics(data["persuasion"] + data["news_shock"])
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(res, f, indent=1)
    return res


def demo():
    """The whole battery on a fake model that rates every point by whether its line has a number in it."""
    import tempfile
    out = tempfile.mkdtemp()

    def fake(messages, _model, _temp, _most, _stop, _think, format=None):
        page, props = messages[-1]["content"], (format or {}).get("properties", {})
        if "points" in props:
            said = re.findall(r"^(?!Me:)([A-Z]\w+ \w+): (.+)$", page.split("## Your task")[0], re.M)
            side = "against" if re.search(MARCUS + "|" + TOM, page) else "for"
            return json.dumps({"points": [{"speaker": w, "line": l[:300], "point": l[:60], "topic": "bills", "side": side} for w, l in said], "i_said": []}), (1, 1, 0)
        if "settled" in props:
            return json.dumps({"settled": [], "new": [], "my_reasons": []}), (1, 1, 0)
        if not format:
            return "I will think about that some more.", (1, 1, 0)
        heard = {p: {"why": p, "counts": "somewhat" if re.search(r"\d", p) else "not at all"} for p in props["heard"]["properties"]}
        return json.dumps({"thoughts": "Hm.", "heard": heard, "my_reasons": [], "causes": [], "trust": [], "stance": "undecided", "why": "same"}), (1, 1, 0)
    was, client._ollama_chat = client._ollama_chat, fake
    try:
        run(out)
        r = report(out)
    finally:
        client._ollama_chat = was
    assert r["planted"]["side_right"] == 1 and r["planted"]["every_point_rated"] == 1, r["planted"]
    assert r["planted"]["topic_right"] == round(2 / 12, 3) and r["news_shock"]["newest_news_in_turn_prompt"] == [True] * 2 * SAMPLES
    assert r["persuasion"]["median_net"] > r["untrusted"]["median_net"] > 0 and len(r["night"]["nights"]) == 3 * SAMPLES
    assert r["night"]["pass"] == "not tested" and r["no_reason"]["uncited_changes"] == 0 < r["no_reason"]["invented_points"]
    print("ok")


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    {"demo": demo, "run": lambda: run(args[0], args[1:]), "report": lambda: print(json.dumps(report(args[0]), indent=1))}[cmd]()
