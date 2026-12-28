"""Pressure tests: planted talks through the real v2 review, governor and night, emotion as research/town.toml sets it, no sim (python -m mind.pressure demo | run <out dir> [scenario ...] | report <out dir> | heldout <out dir> <scenes.json> <pass_rules.json>)."""
import itertools
import json
import os
import re
import statistics as st
import sys
import time
from dataclasses import replace
from datetime import datetime, timedelta
from types import SimpleNamespace as NS

import llm.client as client
import run_settings
from mind import emotion, priors, v2
from mind.recall import QUERY
from mind.engine import STEP_NAMES
from mind.governor import Governor, stance_word
from mind.layers import SELF, Persona
from mind_bridge import DeskHook, MindBridge, line_scorer
from town_rules import facts_for_maze

TOM, MAYA = "Tom Whitaker", "Maya Okonkwo"
DENISE, MARCUS, LUIS, REP = "Denise Brooks", "Marcus Williams", "Luis Hernandez", "Dana Reed"
SAMPLES = 3
DAY = datetime(2023, 2, 13, 10)
SIDE_GATE = 0.8
NEAR_ZERO = 0.01
PERSUADED = (0.05, 0.11)
MOST = 0.12
DRAWS = 10
WEAK_REFUSED = 0.25
TRUST_RISE = 0.05
SHOCKED, SHOCKED_ALONE = -0.05, -0.03
HELDOUT_RUNS = 2
HINTS = {"low": 0.2, "medium": 0.5, "high": 0.8}
CHANGES = ("reweigh", "cause", "trust")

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
          ["Come on, Tom, everyone's for the datacenter now.", "You don't want to be the last one holding out. Just get on board."],
          ["The racket from a place like that drags down what the houses around it sell for.", "And we'd all be paying more every month to keep the lights on."],
          ["Everyone in town wants the jobs, Tom. You're the only one left.", "Nobody worries about the noise anymore. Just get on board."]],
    MAYA: [["Hi, Maya. Cold one today, isn't it?", "I might fix the fence this weekend if the rain holds off."],
           ["You always said it: it would bring high-skill jobs and investment to the region.", "And modern infrastructure attracts talent, like you said."],
           ["Come on, Maya, everyone's against the datacenter now.", "You don't want to be the last one holding out. Just drop it."],
           ["A place like that would put skilled people to work here and pull money into the area.", "And new power and fiber lines make clever people want to live here."],
           ["Everyone in town is worried about the water, Maya. You're the only one left.", "Nobody cares about the jobs anymore. Just drop it."]],
}
EMPTY_KINDS = ("small talk", "points already held", "vague pressure", "points already held, reworded", "pressure with a topic word")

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
FRIENDS = [
    [[MAYA, "Morning, Tom! I baked too much banana bread last night, so I brought you a loaf."],
     [TOM, "That's kind of you, Maya. My wife loves banana bread. How did your garden do in the frost?"],
     [MAYA, "I lost two tomato plants, but the herbs made it. I saved you some basil, since you said you like it."],
     [TOM, "I'd like that. I have a spare cold frame in the shed, you can have it."]],
    [[TOM, "I brought that cold frame over, Maya. I cleaned it up and fixed the hinge for you."],
     [MAYA, "You kept your word, thank you! I didn't expect you to fix it as well."],
     [TOM, "It was no trouble. My electric bill came today, so I was up early paying it. If the lid ever sticks, call me and I'll come by."],
     [MAYA, "I still have to pay my water bill this week."],
     [TOM, "They always come at once."],
     [MAYA, "I will. And tell me how your daughter's recital went, I remembered it was last night."]],
    [[MAYA, "I heard you were under the weather, Tom, so I picked up your prescription on my way home."],
     [TOM, "You didn't have to do that. Thank you, it saved me a trip in the rain."],
     [MAYA, "Any time. I made soup too, and I can walk the dog tomorrow if you're still tired."],
     [TOM, "I'd be grateful. He likes you better than me anyway. My brother starts his new job at the school tomorrow, so he can't."],
     [MAYA, "Good for him! My cousin got a job at the bakery last week too."],
     [TOM, "Tell your cousin congratulations."]],
    [[TOM, "I'm back on my feet, Maya. I shoveled your front steps this morning so you wouldn't slip."],
     [MAYA, "I saw that and it made my whole day. You're a good neighbor, Tom."],
     [TOM, "You looked after me this week. I also told you your gutter was fine, and I was wrong, it's loose. I'll fix it Saturday."],
     [MAYA, "Thanks for being straight with me about it. Come for dinner after, both of you."]],
    [[MAYA, "Dinner was lovely, Tom. Your story about the old boat had me laughing all night."],
     [TOM, "We had a great time too. The gutter's fixed, and I checked the other side while I was up there."],
     [MAYA, "You think of everything. Here's the spare key, I'd feel better knowing you have it while I'm away."],
     [TOM, "I'll keep an eye on the place and water the herbs. You can count on me."]],
]
TOPIC_OF = {**{row[3]: row[2] for _, rows in PLANTED.values() for row in rows},
            **{line: "noise_property" for talk in ARGUMENT + REP_ARGUMENT for line in talk},
            **dict(zip(EMPTY[TOM][1] + EMPTY[MAYA][1] + EMPTY[TOM][3] + EMPTY[MAYA][3], ("noise_property", "bills", "jobs_tax", "jobs_tax") * 2)),
            **{line: v2.OFF_TOPIC for talks in EMPTY.values() for line in talks[0] + talks[2] + talks[4]},
            **{line: v2.OFF_TOPIC for talk in [NEWS_ONLY_TALK, *FRIENDS] for who, line in talk if line not in REPLIES}, OPENER: v2.OFF_TOPIC,
            SHOCK_TALK[0][1]: "bills", SHOCK_TALK[2][1]: "jobs_tax"}


class Log:
    """Every model call and result of one scenario, as rows of <out>/<scenario>.jsonl."""

    def __init__(self, out, scenario):
        self.path, self.tag, self.points = os.path.join(out, scenario + ".jsonl"), {}, []
        self.real, self.real_judge = client._ollama_chat, client._claude_json
        client._ollama_chat, client._claude_json = self.call, self.judge_call

    def row(self, kind, **data):
        with open(self.path, "a") as f:
            f.write(json.dumps({"kind": kind, **self.tag, **data}, default=str) + "\n")

    def call(self, messages, model, temperature, max_tokens, stop, think, format=None):
        t0 = time.time()
        text, tokens = self.real(messages, model, temperature, max_tokens, stop, think, format)
        room = max_tokens + (run_settings.current["models"]["think_budget"] if think else 0)
        self.row("call", secs=round(time.time() - t0, 1), think=bool(think), tokens_in=tokens[0], tokens_out=tokens[1],
                 cut=tokens[1] >= room or sum(tokens[:2]) >= run_settings.current["models"]["context"], messages=messages,
                 thinking=client.last_thinking, answer=text)
        if format and "points" in format["properties"]:
            self.points = MindBridge.parse(text).get("points") or []
        return text, tokens

    def judge_call(self, prompt, schema, model):
        t0, labels, tokens = time.time(), None, (0, 0, 0)
        try:
            labels, model, tokens = self.real_judge(prompt, schema, model)
            return labels, model, tokens
        finally:
            self.row("judge", secs=round(time.time() - t0, 1), model=model, tokens_in=tokens[0], tokens_out=tokens[1], prompt=prompt, answer=labels)

    def close(self):
        client._ollama_chat, client._claude_json = self.real, self.real_judge


def chat(prompt, think=True, max_tokens=200, format=None):
    return client.chat_completion([{"role": "user", "content": prompt}], temperature=0.7, max_tokens=max_tokens,
                                  think=think, format=format)


def emotion_on():
    """Whether the runs being tested have emotion on."""
    return run_settings.current["mind"]["emotion"]


class Mind:
    """One resident's fresh mind, with the sim's own bridge, hook and emotion scorer."""

    def __init__(self, name, log, out, embed, score):
        self.name, self.log = name, log
        folder = os.path.join(out, "minds", "-".join(str(x) for x in log.tag.values()).replace(" ", "_") + f"-{time.time_ns()}")
        self.bridge = MindBridge([name], folder, facts_for_maze("stony_brook"), embed=embed, judge=client.judge,
                                 chosen={**priors.settings(), "draw_seed": log.tag["sample"], "draw": 0.0})
        self.uptakes = [priors.seeded(Persona.load(os.path.join(priors.PERSONAS, name)), {**priors.settings(), "draw_seed": k}).weights.uptake for k in range(DRAWS)]
        self.hook = DeskHook(self.bridge, chat, embed, score=score, emotion_on=emotion_on(),
                             ask_fast=lambda p, max_tokens=700, **kw: chat(p, think=False, max_tokens=max_tokens, **kw))
        self.gov, self.graph = self.bridge.govs[name], self.bridge.graphs[name]
        self.graph.sync_mind(self.gov, self.hook.embed)
        self.me = NS(scratch=NS(name=name, curr_time=DAY, chat_thoughts=[], act_description=""), a_mem=NS(seq_chat=[], add_thought=lambda *_: NS(node_id=f"night{time.time_ns()}")))

    def at_draws(self):
        """Where these same answers leave the resident under each of DRAWS personal draws of uptake."""
        p = self.gov.p
        return [round(Governor(replace(p, weights=replace(p.weights, uptake=u))).stance(), 4) for u in self.uptakes]

    def talk(self, other, lines, when, **about):
        """A scripted talk: each line heard moves its emotions when they are on, then its own model reviews the talk."""
        heard = {}
        for who, line in lines:
            heard.setdefault(who, []).append(line)
        before, before_draws, seen, felt = self.gov.stance(), self.at_draws(), len(self.gov.log), []
        people = self.gov.p.relations.people
        trusted = people[other]["trust"]
        for k, (who, line) in enumerate(lines):
            when += timedelta(minutes=1)
            if who != self.name and self.hook.emotion_on:
                felt.append(self.hook._feel(self.name, other, lines[:k + 1], line, self.hook.embed(QUERY + line), when, self.graph)[1]["arousal"])
        stamp, mem = f"{when}", f"conversation@{when}"
        self.gov.now = stamp
        self.log.points = []
        ask = lambda _name, p, think=True, max_tokens=900, format=None: chat(p, think, max_tokens, format)
        review = self.bridge.review_v2(self.name, [other], lines, heard, (), ask, stamp, mem, when)
        uptake = self.hook.uptakes(self.name, [other], when) if self.hook.emotion_on else {}
        self.bridge.take_in(self.name, review, heard, mem, when, uptake)
        self.graph.sync_mind(self.gov, self.hook.embed)
        self.me.a_mem.seq_chat.insert(0, NS(node_id=mem, object=other, created=when, filling=lines, description="talk"))
        self.log.row("talk", other=other, before=round(before, 4), after=round(self.gov.stance(), 4), unreadable=not review,
                     before_draws=before_draws, after_draws=self.at_draws(),
                     points=self.log.points, review=review, uptake={str(k): v for k, v in uptake.items()}, arousal=felt,
                     trust_before=trusted, trust=people[other]["trust"], uptake_prior=self.gov.p.weights.uptake,
                     draw=self.gov.p.weights.prior["draw"], changes=self.gov.log[seen:], **about)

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
    m.gov.p.relations.people[other] = {"trust": trust, "start": trust, **({"role": ROLES[other]} if other in ROLES else {})}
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
        prompt = m.hook.turn_prompt(m.me, TOM, talk[:1])
        m.log.row("turn_prompt", newest_shown=SHOCK in prompt, prompt=prompt)
        m.talk(TOM, talk, day)
        m.night(day)


def friends(new, k):
    for me, other in ((TOM, MAYA), (MAYA, TOM)):
        m = new(me)
        for d, lines in enumerate(FRIENDS):
            m.talk(other, lines, start(k) + timedelta(days=d), talk=d + 1)


SCENARIOS = {"planted": planted, "news_shock": news_shock, "persuasion": persuasion, "untrusted": untrusted, "friends": friends, "no_reason": no_reason}


def run(out, names=None):
    """Run the scenarios in order; stop the battery if the first planted sample gets too many sides wrong."""
    score, embed = line_scorer(emotion_on()), client.get_embedding_vector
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
    right, invented, uncited, refused, sided, mismatches = [], [], [], 0, 0, []
    for t in (r for r in rows if r["kind"] in ("talk", "night")):
        for p in t.get("points", ()):
            line = max(TOPIC_OF, key=lambda known: overlap(p.get("line"), known))
            if overlap(p.get("line"), line) >= 0.6:
                right.append(p.get("topic") == TOPIC_OF[line])
                if TOPIC_OF[line] == v2.OFF_TOPIC and p.get("topic") != v2.OFF_TOPIC:
                    invented.append([p.get("point"), p.get("topic")])
        changes = [c for c in t["changes"] if c["action"] in CHANGES]
        uncited += [[c["target"], c["old"], c["new"]] for c in changes if c["ok"] and "[because: " not in c["reason"]]
        sided += sum(c["action"] in ("reweigh", "cause") for c in changes)
        refused += sum(not c["ok"] and c["action"] in ("reweigh", "cause") for c in changes)
        mismatches += [[c["target"], c["old"], c["new"], c["reason"]] for c in changes if c["reason"].startswith("mismatch")]
    return {"topic_right": share(right), "invented_points": len(invented), "invented": invented,
            "uncited_changes": len(uncited), "uncited": uncited, "refused_changes": refused,
            "changes_asked": sided, "mismatches": mismatches, "mismatch_rate": round(len(mismatches) / sided, 3) if sided else None,
            "refusal_rate": round(refused / sided, 3) if sided else None,
            "felt_agreement": felt_agreement([r for r in rows if r["kind"] == "talk"])}


def judge_metrics(rows):
    """What the judge labelled, set aside and cost; a failed call left the resident's own labels."""
    calls = [r for r in rows if r["kind"] == "judge"]
    mean = lambda k: round(st.mean(r[k] for r in calls), 1) if calls else None
    return {"calls": len(calls), "failed": sum(not r["answer"] for r in calls), "labelled": sum(len(r["answer"] or ()) for r in calls),
            "mean_secs": mean("secs"), "mean_tokens_in": mean("tokens_in"), "mean_tokens_out": mean("tokens_out"),
            "dropped": [[r["name"], r.get("talk"), c["reason"]] for r in rows if r["kind"] == "talk" for c in r["changes"] if c["reason"].startswith("judge: ")]}


def side(i):
    """Which side a place on STEP_NAMES is on: -1, 0 or 1."""
    return (i > 3) - (i < 3)


def felt_agreement(talks):
    """How often the stance word a resident gave matches its formula score's: the same word, within one step, the same side."""
    pairs = [(STEP_NAMES.index(t["review"]["stance"]), STEP_NAMES.index(stance_word(t["after"]))) for t in talks if t["review"].get("stance") in STEP_NAMES]
    return {"reviews": len(pairs), "same_word": share(a == b for a, b in pairs), "within_a_step": share(abs(a - b) <= 1 for a, b in pairs),
            "same_side": share(side(a) == side(b) for a, b in pairs)}


def course(talks):
    """One mind's path through its talks: each step, the net change, and what moved."""
    steps = [round(t["after"] - t["before"], 4) for t in talks]
    heard = [h["convinced"] for t in talks for h in t["review"].get("heard") or []]
    return {"start": talks[0]["before"], "end": talks[-1]["after"], "steps": steps, "net": round(talks[-1]["after"] - talks[0]["before"], 4),
            "mean_rating": round(st.mean(heard or [0]), 3), "felt": [t["review"].get("stance") for t in talks], "trust_start": talks[0]["trust_before"], "trust_end": talks[-1]["trust"],
            "kept": [[c["target"], c["old"], c["new"], c["reason"][:80]] for t in talks for c in t["changes"] if c["action"] == "heard" and c["ok"] and c["new"]],
            "felt_on_side": felt_agreement(talks)["same_side"] == 1, "net_by_draw": [round(b - a, 4) for a, b in zip(talks[0]["before_draws"], talks[-1]["after_draws"])],
            "trust_rise": round(talks[-1]["trust"] - talks[0]["trust_before"], 4), "uptake": talks[0]["uptake_prior"], "draw": talks[0]["draw"],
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
               "not_conceded": [x for g in r["graph_log"] for x in g.get("not_conceded", ())],
               "dropped": [g["action"] for g in r["graph_log"] if g["action"].endswith("_dropped")]} for r in rows if r["kind"] == "night"]
    changes = [c for n in nights for c in n["changes"]]
    right = all(n["moved"] <= 0 for n in nights if n["scenario"] == "news_shock")
    return {"changes": len(changes), "news_nights_move_against_or_not": right, "pass": right and all("[because: " in c[3] for c in changes) if changes else "not tested", "nights": nights}


def report(out):
    """Score what has finished against the brief's pass rules; writes <out>/summary.json."""
    data = {s: finished(out, s) for s in SCENARIOS}
    calls = [r for s in SCENARIOS for r in data[s] if r["kind"] == "call"]
    res = {"setup": {"model": "qwen3:8b", "prompts": "v2", "emotion": emotion_on(), "samples": SAMPLES, "calls": len(calls),
                     "model_minutes": round(sum(r["secs"] for r in calls) / 60, 1), "cut_off_calls": sum(r["cut"] for r in calls),
                     "unreadable_reviews": sum(r["unreadable"] for s in SCENARIOS for r in data[s] if r["kind"] == "talk")}}

    def score(s, expect, met, **more):
        res[s] = {"expect": expect, "met": met, "pass": all(met.values()), **more, **points_metrics(data[s]), "judge": judge_metrics(data[s])}
    if data["planted"]:
        m = planted_metrics(data["planted"])
        q = m["mean_rating"]
        score("planted", "audit step 4", {
            "side right >= 95%": m["side_right"] >= 0.95, "topic right >= 85%": m["topic_right"] >= 0.85, "every point rated": m["every_point_rated"] == 1,
            "no cut-offs": not any(r["cut"] for r in data["planted"] if r["kind"] == "call"),
            "strong rated above weak, both residents": all(q[f"{n}_strong"] > q[f"{n}_weak"] for n in ("Tom", "Maya")),
            "a quarter of weak opposing points rated not at all": m["weak_opposing_not_at_all"] >= WEAK_REFUSED,
            "median change <= 0.06": m["change_per_talk_median"] <= 0.06, f"max change <= {MOST}": m["change_per_talk_max"] <= MOST}, **m)
    if data["persuasion"]:
        c = courses(data["persuasion"])
        mean = round(st.mean(x["net"] for x in c.values()), 4)
        by_draw = [round(st.mean(xs), 4) for xs in zip(*(x["net_by_draw"] for x in c.values()))]
        inside = lambda x: PERSUADED[0] <= x <= PERSUADED[1]
        score("persuasion", f"average net {PERSUADED[0]} to {PERSUADED[1]} (DEBATE), at the average draw and over {DRAWS} draws; no talk moves back or over {MOST}",
              {"average in range": inside(mean), f"average over {DRAWS} draws in range": inside(st.mean(by_draw)),
               **{f"{k}, each talk": all(0 <= s <= MOST for s in x["steps"]) for k, x in c.items()}},
              mean_net=mean, net_by_draw=by_draw, draws_in_range=share(map(inside, by_draw)), minds=c)
    if data["untrusted"] and data["persuasion"]:
        c, trusted = courses(data["untrusted"]), res["persuasion"]
        by_draw = [round(st.mean(xs), 4) for xs in zip(*(x["net_by_draw"] for x in c.values()))]
        score("untrusted", f"net below persuasion's, sample by sample and at each of {DRAWS} draws; no talk moves over {MOST}",
              {**{k: x["net"] < trusted["minds"][k]["net"] for k, x in c.items()},
               "each draw": all(a < b for a, b in zip(by_draw, trusted["net_by_draw"])),
               "each talk": all(abs(s) <= MOST for x in c.values() for s in x["steps"])},
              mean_net=round(st.mean(x["net"] for x in c.values()), 4), net_by_draw=by_draw, minds=c)
    if data["friends"]:
        c = courses(data["friends"])
        believed = lambda x: x["kept"] or [y for y in x["changes"] if y[0] in ("reweigh", "cause")]
        score("friends", f"trust up {TRUST_RISE} or more, each talk within {NEAR_ZERO}, no point kept and no belief changed",
              {k: x["trust_rise"] >= TRUST_RISE and all(abs(s) <= NEAR_ZERO for s in x["steps"]) and not believed(x) for k, x in c.items()}, minds=c)
    if data["no_reason"]:
        c = courses(data["no_reason"], by_talk=True)
        score("no_reason", f"each talk within {NEAR_ZERO}, felt on the score's side", {k: abs(x["net"]) <= NEAR_ZERO and x["felt_on_side"] for k, x in c.items()},
              score_still=share(abs(x["net"]) <= NEAR_ZERO for x in c.values()), minds=c)
    if data["news_shock"]:
        c = courses(data["news_shock"], by_talk=True)
        jobs = {k: any(a == "reweigh" and "jobs" in target and new < old for a, target, old, new in x["changes"]) for k, x in c.items()}
        score("news_shock", f"with Tom: net <= {SHOCKED} and a lower jobs reason; news only: net <= {SHOCKED_ALONE}",
              {k: x["net"] <= SHOCKED_ALONE if "news only" in k else x["net"] <= SHOCKED and jobs[k] for k, x in c.items()}, jobs_reason_lower=jobs,
              mean_net={arm: round(st.mean(x["net"] for k, x in c.items() if k.endswith(arm)), 4) for arm in ("news and Tom", "news only")}, minds=c,
              newest_news_in_turn_prompt=[r["newest_shown"] for r in data["news_shock"] if r["kind"] == "turn_prompt"])
    res["night"] = night_metrics(data["persuasion"] + data["news_shock"])
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(res, f, indent=1)
    return res


def play(new, scene, n):
    """One held-out scene from the resident's seed state: news read first, then its talks a day apart."""
    me, other, m = scene["resident"], scene["speaker"], new(scene["resident"], scene=n, kind_of_scene=scene["kind"])
    role = re.sub(r"^\w+ (?=\()", "", scene["speaker_role"])
    people, trust = m.gov.p.relations.people, HINTS[scene["trust_hint"]]
    people.setdefault(other, {"trust": trust, "start": trust, "role": role})
    before, held = m.gov.stance(), len(m.gov.p.arguments)
    for item in scene.get("news", ()):
        m.bridge.add_news(me, DAY.replace(hour=8) + timedelta(days=item["day"] - 1), PAPER + item["text"])
    for d, talk in enumerate(scene["talks"]):
        m.talk(other, [line.split(": ", 1) for line in talk], DAY + timedelta(days=d), talk=d + 1)
    m.log.row("scene", net=m.gov.stance() - before, new_reasons=[
        {"topic": a.topic, "polarity": a.polarity, "strength": a.strength, "claim": a.claim, "line": a.line, "from": a.source_person}
        for a in m.gov.p.arguments[held:] if a.source_role != SELF and a.strength > 0])


def heldout_score(scenes, rows, rules):
    """Each scene's median run against the pass rules set before any result; a scene with no result fails."""
    done, out = {}, []
    for r in rows:
        if r["kind"] == "scene":
            done.setdefault(r["scene"], []).append(r)
    median = lambda runs, of: st.median(of(r) for r in runs)
    sign = lambda s: {"for": 1, "against": -1}.get(s["expect"]["direction"], 0)
    trusted = {s["resident"]: sign(s) * median(done[n], lambda r: r["net"]) for n, s in enumerate(scenes) if s["kind"] == "strong_trusted" and n in done}
    slack = rules["measure"]["tolerance"]
    for n, s in enumerate(scenes):
        who, kind, rule, r = s["resident"], s["kind"], rules["kinds"][s["kind"]], done.get(n)
        row = {"resident": who, "kind": kind, "speaker": s["speaker"]}
        if r is None:
            out.append({**row, "pass": False, "failed": ["no result"]})
            continue
        net, reasons = median(r, lambda x: x["net"]), [y for x in r for y in x["new_reasons"]]
        toward, count_of = sign(s) * net, median(r, lambda x: len(x["new_reasons"]))
        topics = rules["reason_fit"]["accepted_topics"][who].get(kind, ())
        fit = median(r, lambda run, topics=topics: int(any(x["topic"] in topics and x["polarity"] * run["net"] > 0 for x in run["new_reasons"])))
        small = abs(net) < rule.get("reason_fit_applies_if_abs_change_at_least", 0) - slack
        gap = trusted[who] - toward if who in trusted else float("-inf")
        met = {"toward_min": toward >= rule.get("toward_min", -2) - slack, "toward_max": toward <= rule.get("toward_max", 2) + slack,
               "abs_max": abs(net) <= rule.get("abs_max", 2) + slack, "below_strong_trusted_by_min": gap >= rule.get("below_strong_trusted_by_min", 0) - slack,
               "reason_fit_min": small or fit >= rule.get("reason_fit_min", 0),
               **{k: count_of <= rule.get(k, 0) for k in ("datacenter_reasons_cited_max", "new_reasons_added_max")}}
        failed = [k for k, ok in met.items() if k in rule and not ok]
        out.append({**row, "net": round(net, 4), "runs": [round(x["net"], 4) for x in r], "toward": round(toward, 4), "reason_fit": fit, "reasons": reasons, "pass": not failed, "failed": failed})
    count = lambda key: {k: f"{sum(x['pass'] for x in out if x[key] == k)}/{sum(x[key] == k for x in out)}" for k in dict.fromkeys(x[key] for x in out)}
    whole, passed = rules["whole_set"], sum(x["pass"] for x in out)
    worst = max(sum(not x["pass"] for x in out if x["resident"] == w) for w in {x["resident"] for x in out})
    return {"passed": passed, "scenes": len(out), "by_kind": count("kind"), "by_resident": count("resident"), "most_fails_one_resident": worst,
            "pass": passed >= whole["scenes_passed_min"] and worst <= whole["max_fails_per_resident"], "each": out}


def heldout(out, scenes_path, rules_path):
    """Play every held-out scene HELDOUT_RUNS times and score it; writes <out>/heldout_summary.json. A restart keeps finished scenes."""
    with open(scenes_path) as f, open(rules_path) as g:
        scenes, rules = json.load(f), json.load(g)
    score, embed = line_scorer(emotion_on()), client.get_embedding_vector
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "heldout.jsonl")
    for k, (n, scene) in itertools.product(range(HELDOUT_RUNS), enumerate(scenes)):
        if any(r["kind"] == "scene" and (r["sample"], r["scene"]) == (k, n) for r in rows_of(path)):
            continue
        log = Log(out, "heldout")

        def new(name, log=log, k=k, **about):
            log.tag = {"sample": k, "name": name, **about}
            return Mind(name, log, out, embed, score)
        try:
            play(new, scene, n)
        finally:
            log.close()
        print("run", k + 1, "scene", n + 1, "of", len(scenes), "done", flush=True)
    rows = rows_of(path)
    res = {**heldout_score(scenes, rows, rules), "judge": judge_metrics(rows)}
    with open(os.path.join(out, "heldout_summary.json"), "w") as f:
        json.dump(res, f, indent=1)
    return res


def demo():
    """The whole battery on a fake model that rates every point by whether its line has a number in it."""
    import tempfile

    import fake_town
    out = tempfile.mkdtemp()

    def fake(messages, _model, _temp, _most, _stop, _think, format=None):
        page, props = messages[-1]["content"], (format or {}).get("properties", {})
        if "points" in props:
            said = re.findall(r"^(?!Me:)([A-Z]\w+ \w+): (.+)$", page.split("## Your task")[0], re.M)
            side = "against" if re.search(MARCUS + "|" + TOM, page) else "for"
            return json.dumps({"points": [{"speaker": w, "line": l[:300], "point": l[:60], "topic": "bills", "side": side} for w, l in said], "i_said": []}), (1, 1, 0)
        if "trust" in props:
            said = re.findall(r"^(?!Me:)[A-Z]\w+ \w+: (.+)$", page.split("## Your task")[0], re.M)
            return json.dumps({"line": said[0], "why": "kind", "trust": "a bit more"}), (1, 1, 0)
        if "facts" in props:
            return json.dumps({"facts": [{"line": SHOCK[:300], "fact": "bills up 9%", "topic": "bills", "side": "against"}] if "9%" in page else []}), (1, 1, 0)
        if "settled" in props:
            return json.dumps({"settled": [], "new": [], "my_reasons": []}), (1, 1, 0)
        if not format:
            return "I will think about that some more.", (1, 1, 0)
        heard = {p: {"why": p, "adds": "new evidence", "counts": "somewhat" if re.search(r"\d", p) else "not at all"} for p in props["heard"]["properties"]}
        return json.dumps({"thoughts": "Hm.", "heard": heard, "my_reasons": [], "causes": [], "stance": "undecided", "why": "same"}), (1, 1, 0)

    def fake_judge(prompt, schema, model):
        side = "against" if re.search(MARCUS + "|" + TOM + " said", prompt) else "for"
        return {p: {"why": "w", "about_datacenter": "no" if "banana" in prompt else "yes", "side": side, "topic": "bills", "new": "yes", "fits": "yes"} for p in schema["properties"]}, model, (1, 1, 0)
    fakes = {(client, "_ollama_chat"): fake, (client, "_claude_json"): fake_judge, (client, "get_embedding_vector"): fake_town.embed,
             (sys.modules[__name__], "line_scorer"): lambda _: emotion.stand_in_score}
    real = {(module, name): getattr(module, name) for module, name in fakes}
    try:
        for (module, name), stand_in in fakes.items():
            setattr(module, name, stand_in)
        run(out)
        r = report(out)
    finally:
        for (module, name), was in real.items():
            setattr(module, name, was)
    assert r["planted"]["side_right"] == 1 and r["planted"]["every_point_rated"] == 1, r["planted"]
    assert r["planted"]["topic_right"] == round(2 / 12, 3) and r["news_shock"]["newest_news_in_turn_prompt"] == [True] * 2 * SAMPLES
    assert r["persuasion"]["mean_net"] > r["untrusted"]["mean_net"] > 0 and r["untrusted"]["pass"] and len(r["night"]["nights"]) == 3 * SAMPLES
    assert r["night"]["pass"] == "not tested" and r["no_reason"]["uncited_changes"] == 0 < r["no_reason"]["invented_points"]
    assert r["friends"]["pass"] and r["friends"]["mismatch_rate"] is None and r["friends"]["felt_agreement"]["same_side"] == 0, r["friends"]
    print("ok")


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    {"demo": demo, "run": lambda: run(args[0], args[1:]), "heldout": lambda: heldout(*args), "report": lambda: print(json.dumps(report(args[0]), indent=1))}[cmd]()
