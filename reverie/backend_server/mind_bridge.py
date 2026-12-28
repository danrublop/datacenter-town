"""Connects each resident's mind (mind/) to the running sim: its prompts, its private review of each talk, its nights and its desk."""
import difflib
import functools
import itertools
import json
import os
import pickle
import re
import shutil
import textwrap
from collections import Counter
from datetime import datetime, timedelta

from mind.causal import OUTCOMES, ROOT, expected_impact
from mind.engine import gamma
from mind.desk import Desk, strip_thinking, talks_to
from mind.folder import MINE, NOTES, MindFolder, leaning, talk_words, who_is, who_lines
from mind.graph import REASON_AT, SOURCE, MemoryGraph, grounded
from mind.governor import SAME_MEANING, TRUST_STEPS, Governor, full_name, lines_of, quoted, side_of, stance_word, topics_in
from mind.layers import OTHER, SEED, SELF, TOPICS, Persona
from mind.recall import QUERY, cosine, search
from mind import emotion, priors, turn, v2
from mind.engine import STEP_NAMES
from llm.attempts import answered
from sim_logging import get_logger

HERE = os.path.dirname(os.path.abspath(__file__))
SEED_DIR = os.path.join(HERE, "mind", "personas")
TOWN = sorted(d for d in os.listdir(SEED_DIR) if os.path.isdir(os.path.join(SEED_DIR, d))) if os.path.isdir(SEED_DIR) else []

POINTS_V2 = """## The conversation
{transcript}

## Your task
Go through what {others} said. For each point they made, copy their words, then write the point in a few words, its
topic, and whether it is for or against the datacenter. Then write each position you took yourself, in a few words.
The topics:
{topics}"""

JUDGE_SIDE = """- side: what the words, if true, say about the datacenter. "for" if they are a reason to want it or they make a worry about
  it smaller (a limit, a guarantee, someone else paying). "against" if they are a reason not to want it or they make a
  benefit of it smaller. "neither" if they give no reason either way. Who said it, and what {name} thinks, do not matter.
"""
JUDGE_NEW = """- new: yes if the words give a reason, fact, figure or commitment that {known} do not say. No if
  they only say one of those again in other words, or only push (everyone wants it, don't be the last one,
  trust me), or give no reason."""

JUDGE_AGAIN = """
- again: the earlier point in this list that gives the same worry or the same benefit, even in other words, with another
  example or with more doubt; none if no earlier one does. New jobs and new tax money are two benefits; higher bills said
  twice is one worry."""

JUDGE_V2 = """A company has proposed building a large datacenter in a town. {name} just had this talk:

## The talk
{transcript}

## The reasons {name} already holds
{reasons}

## The points
{name} wrote these points down after the talk. The notes in brackets can be wrong, so go by the quoted words and the talk around them.
{points}

## Your task
Label each point, with why in under 15 words.
- about_datacenter: yes if the quoted words are about the proposed datacenter, the company behind it, or what it would do
  to the town, including what happened in another town with one. No for greetings, small talk and everyday life (someone's own bill, job, garden, home).
""" + JUDGE_SIDE + """- topic: the one it is mostly about:
{topics}
""" + JUDGE_NEW + JUDGE_AGAIN

JUDGE_CHANGES_V2 = """A company has proposed building a large datacenter in a town. {scene}

## The reasons {name} already holds
{reasons}

## The changes
{name} now wants to make these changes, each because of the quoted words.
{changes}

## Your task
Label each change, with why in under 15 words.
"""
JUDGE_FITS = """- fits: yes if the words are a good reason for this very change, in this direction. No if they have nothing to do with it, or
  would change it the other way."""
JUDGE_THOUGHT_V2 = JUDGE_CHANGES_V2 + JUDGE_SIDE + JUDGE_NEW + "\n" + JUDGE_FITS
JUDGE_TALK_V2 = JUDGE_CHANGES_V2 + JUDGE_FITS

REVIEW_V2 = """## Where you begin
{begin}

## Who you talked with
{who}

## The conversation
{transcript}

## Your reasons this talk or the news touches
{reasons}

## What you believe causes what, where this talk or the news touches it
{causes}
{thoughts}
## The points {sources} put to you
{claims}

## Your task
Think the talk over privately and honestly, as yourself; nobody else will see this.
For each point above, say in your own words why it does or doesn't count for you, then say how much it
counts for you now, whoever had said it: how much you trust {others} is counted separately.
Then go back over your reasons and beliefs above. For each one a point changed, name that point, say why, then answer:
does the reason count less, the same or more for you than before? Are you less sure, the same or more sure that the one
thing raises or lowers the other? A point can make a reason count less as well as more. If no point changed it, leave it
out; an empty list is fine.
Last, say where you feel you stand now, and why.

How much a point counts:
{levels}{again}
Where you stand: {steps}."""

TRUST_V2 = """## Who you talked with
{who} How much you trusted {other} before this talk: {trust}.

## The conversation
{transcript}

## Your task
After this talk, do you trust {other} much less, a bit less, the same, a bit more or much more? Quote what they said or
did. Any subject counts, and so does how they treated you: being open, kind or fair, agreeing with you or keeping their
word, or being rude, evasive or dishonest, or breaking it. If nothing in the talk changed it, say the same.
Copy {other}'s own words first, never yours, then say why, then answer."""

THINK_V2 = """## Where you begin
{begin}

## What you are thinking over
{thought}

## What you heard, read or noted
{items}

## Your reasons these touch
{reasons}

## What you believe causes what, where these touch it
{causes}

## How much you trust them
{trust}

## Your task
You are alone, thinking this over privately and honestly; nobody else will see it. Did any of the things you heard, read or
noted change something for you? For each reason, belief or person it did, copy that thing, say why, then answer: does the
reason count less or more for you than before? Are you less or more sure that the one thing raises or lowers the other? Do
you trust the person who said it less or more? Having the same thought again changes nothing. If nothing changed, leave it
out; empty lists are fine."""

NEWS_FACTS = """A news item in a town where a datacenter is proposed:
{news}

List each fact in it that speaks for or against the datacenter. Copy its words, write the fact in a few words, then give
its topic and its side. Leave out what speaks for neither, such as a meeting date; an empty list is fine.
The topics:
{topics}"""


CHARS_PER_TOKEN = 4.37
EVENT_AT = 0.72
SAME_LINE = 0.8
MAX_LINE = 400
SAME_IDEA = 0.9
CORE_REASONS = 5
NEAR_REASONS = 8
PARTNER_REASONS = 8
NEWS_SHOWN = 5
THINK_SHOWN = 8


def size(text):
    """A prompt's size, for the logs."""
    return {"chars": len(text), "tokens": round(len(text) / CHARS_PER_TOKEN)}


def _fit(text, tokens, what):
    """Hold a prompt section to its token budget, cutting at line breaks and saying so."""
    lines = text.splitlines()
    while len(lines) > 1 and size("\n".join(lines))["tokens"] > tokens:
        lines.pop()
    out = "\n".join(lines)
    if size(out)["tokens"] > tokens:
        out = out[:int(tokens * CHARS_PER_TOKEN)]
    if out != text:
        get_logger("mind").warning("turn prompt %s cut to its %s-token budget", what, tokens)
    return out


def _lean(s):
    w = stance_word(s)
    return "are undecided" if w == "undecided" else f"are {w} it"


def _schema(props):
    """A JSON object schema (Ollama `format`) with every field required, in this order."""
    return {"type": "object", "properties": props, "required": list(props)}


def _list(item, most, least=0):
    """An array schema; a list with nothing to choose from (an empty enum) must stay empty."""
    if most <= 0 or item.get("enum") == [] or any(v.get("enum") == [] for v in item.get("properties", {}).values()):
        return {"type": "array", "maxItems": 0}
    return {"type": "array", "items": item, "maxItems": most, **({"minItems": least} if least else {})}


def _one_of(xs):
    return {"type": "string", "enum": list(xs)}


def _text(most):
    return {"type": "string", "maxLength": most}


LINE, POINT, WHY, THOUGHTS, LEVEL, CHANGE = _text(300), _text(160), _text(300), _text(600), _one_of(v2.LEVELS), _one_of(v2.CHANGE)


def figures(text):
    """The numbers in a text."""
    return set(re.findall(r"\d(?:[\d,.]*\d)?", str(text)))


def link_words(link):
    """A cause as a sentence: "more noise lowers property values"."""
    return f"more {link.src} {'raises' if link.sign > 0 else 'lowers'} {link.dst}"


class MindBridge:
    def __init__(self, names, sim_folder, facts="", embed=None, chosen=None, judge=None):
        self.facts, self.judge = facts, judge
        self.embed = functools.lru_cache(4096)(embed) if embed else None
        self.folder = os.path.join(sim_folder, "minds")
        self.govs, self.facts_in, self.put = {}, {}, set()
        chosen, seeds = chosen or priors.settings(sim_folder), self.keep_personas(sim_folder)
        for name in names:
            saved, seed = os.path.join(self.folder, name), os.path.join(seeds, name)
            src = saved if os.path.exists(os.path.join(saved, "identity.json")) else seed
            if os.path.exists(os.path.join(src, "identity.json")):
                p = Persona.load(src)
                self.govs[name] = Governor(priors.seeded(p, chosen, seeds) if chosen and src == seed else p)
        self.graphs = {n: MemoryGraph.load(os.path.join(self.folder, n, "graph.jsonl")) for n in self.govs}
        self.seen = set()
        self.marks = {}
        path = os.path.join(self.folder, "bridge_state.json")
        if os.path.exists(path):
            with open(path) as f:
                state = json.load(f)
            self.put, self.facts_in, self.marks = {tuple(x) for x in state["put"]}, state["facts_in"], state["marks"]
            for n, keys in state["used"].items():
                self.graphs[n].used = {tuple(k) for k in keys}
        path = os.path.join(self.folder, "news.jsonl")
        self.news = [json.loads(l) for l in open(path)] if os.path.exists(path) else []

    def keep_personas(self, sim_folder):
        """Where the run's starting persona files are: a copy a new run takes for itself, or the repo's for a run from before copies."""
        kept = os.path.join(sim_folder, "start_minds")
        if not os.path.isdir(kept) and not os.path.isdir(self.folder):
            shutil.copytree(SEED_DIR, kept + ".tmp", dirs_exist_ok=True)
            os.rename(kept + ".tmp", kept)
        return kept if os.path.isdir(kept) else SEED_DIR

    def add_news(self, name, time, text):
        """A news item the resident just read (a DEV_NEWS whisper): from now on part of what it knows (note)."""
        row = {"name": name, "time": str(time), "text": text}
        self.news.append(row)
        os.makedirs(self.folder, exist_ok=True)
        with open(os.path.join(self.folder, "news.jsonl"), "a") as f:
            f.write(json.dumps(row) + "\n")

    def news_of(self, name, since=""):
        return [r for r in self.news if r["name"] == name and r["time"] > since]

    def note(self, name):
        g = self.govs.get(name)
        if not g:
            return ""
        p, w = g.p, g.p.weights
        lines = ["Inner life (this is who you are and what you currently believe):"]
        words = p.identity.self_description or {}
        if words.get("actual"):
            lines.append(f"In your own words: {words['actual']}")
        if words.get("aspire"):
            lines.append(f"Who you want to be: {words['aspire']}")
        lines += who_lines(p.disposition)
        lines.append(f"On the proposed datacenter you {_lean(g.stance())}.")
        reasons = sorted(p.arguments, key=lambda a: -abs(a.strength * gamma(a, w)))
        reasons = [a for a in reasons if a.source_role != SELF][:3]
        if reasons:
            lines.append("Your main reasons: " + "; ".join(
                f"{a.claim.rstrip('.')} ({'for' if a.polarity > 0 else 'against'} it"
                f"{'' if a.source_person in (None, p.identity.name) else f', heard from {a.source_person}'})"
                for a in reasons))
        if p.identity.stakes:
            lines.append("What's at stake for you: " + " ".join(st["text"] for st in p.identity.stakes))
        impact = expected_impact(p.causal, w.stakes_weight)
        top = sorted(impact.items(), key=lambda kv: -abs(kv[1][2]))[:3]
        if top:
            lines.append("What you expect it to do: " + "; ".join(
                f"{'raise' if e > 0 else 'lower'} {name_}"
                f"{' (which matters a lot to you)' if c > 0.6 else ''}" for name_, (e, c, _) in top if e))
        if self.facts:
            lines.append(self.facts)
        news = self.news_of(name)[-NEWS_SHOWN:]
        if news:
            lines.append("Reported in the local paper since (claims made in public, not checked facts):\n" + "\n".join(
                f"- {r['time'][:10]}: {re.sub(r'^You read in the local paper[^:]*: ', '', r['text'])}" for r in news))
        return "\n".join(lines)

    def system(self, name):
        """The system message, identical on every call for one resident: who it is in its own words, what is known, the bias line and the closed world."""
        p = self.govs[name].p
        words, g = p.identity.self_description or {}, p.disposition.grounding or {}
        lines = [f"You are {name}."]
        for key, label in (("actual", "In your own words"), ("aspire", "Who you want to be"),
                           ("ought", "Who you feel you ought to be")):
            if words.get(key):
                lines.append(f"{label}: {words[key].strip()}")
        survey = [f"age {p.identity.age}"] + [str(g[k]) for k in ("employment", "education", "party", "ideology")
                                               if g.get(k)] + ([f"a household of {g['household']}"] if g.get("household") else [])
        lines.append("From your survey answers: " + "; ".join(survey) + ".")
        lines.append(who_lines(p.disposition)[0].replace("What you weigh most", "What you rated as mattering most"))
        if p.identity.stakes:
            lines.append("What's at stake for you: " + " ".join(st["text"] for st in p.identity.stakes))
        if self.facts:
            lines.append(self.facts)
        return "\n".join(lines + [v2.BIAS, v2.CLOSED]) + v2.SYSTEM_END

    def begin(self, name, tokens=None):
        """Where the resident begins, in words: stance, main reasons, news. Over `tokens`, the oldest news goes first, the newest stays."""
        g = self.govs[name]
        p, w = g.p, g.p.weights
        reasons = [a for a in sorted(p.arguments, key=lambda a: -abs(a.strength * gamma(a, w))) if a.source_role != SELF][:3]
        news = self.news_of(name)[-NEWS_SHOWN:]
        while True:
            lines = [f"On the proposed datacenter you {_lean(g.stance())}. This is where you begin."]
            if reasons:
                lines.append("Your main reasons: " + "; ".join(
                    f"{a.claim.rstrip('.')} ({'for' if a.polarity > 0 else 'against'} it"
                    f"{'' if a.source_person in (None, name) else f', heard from {a.source_person}'})" for a in reasons))
            if news:
                lines.append("Reported in the local paper since (claims made in public, not checked facts):\n" + "\n".join(
                    f"- {r['time'][:10]}: {re.sub(r'^You read in the local paper[^:]*: ', '', r['text'])}" for r in news))
            text = "\n".join(lines)
            if tokens is None or size(text)["tokens"] <= tokens:
                return text
            get_logger("mind").warning("turn prompt begin for %s over its %s-token budget, trimmed", name, tokens)
            if len(news) > 1:
                news = news[1:]
            elif len(reasons) > 1:
                reasons = reasons[:-1]
            else:
                return text[:int(tokens * CHARS_PER_TOKEN)]

    def refresh_notes(self, personas):
        for name, persona in personas.items():
            persona.scratch.mind_note = self.note(name)

    def _shown(self, name, others, said):
        """(numbered reasons, the numbers a prompt shows): the seeds and the strongest, those heard from `others`, and those close to what they said."""
        p = self.govs[name].p
        args = list(enumerate(p.arguments, 1))
        strong = sorted((ia for ia in args if ia[1].source_role != SELF),
                        key=lambda ia: -abs(ia[1].strength * gamma(ia[1], p.weights)))
        theirs = [i for i, a in args if a.source_person in others]
        shown = {i for i, a in args if a.source_role == SEED} | set(theirs[-PARTNER_REASONS:])
        shown |= {i for i, _ in strong[:CORE_REASONS]}
        if self.embed and said.strip():
            g = self.graphs.get(name)
            vec = lambda a: ((g.nodes.get(f"reason:{a.claim.strip().lower()}") or {}).get("vec") if g else None) \
                or self.embed(a.claim)
            try:
                q = self.embed(QUERY + said[-1500:])
                near = sorted(((cosine(q, vec(a)), i) for i, a in args if i not in shown), reverse=True)
                shown |= {i for sim, i in near[:NEAR_REASONS] if sim >= REASON_AT}
            except Exception as e:
                self.govs[name]._log("prompt", "L5", "near reasons", None, None, ok=False, reason=repr(e)[:200])
        return args, shown

    def who_is(self, name, other):
        return who_is(self.govs[name].p, other)

    def reason_labels(self, name, others, said, seed, topics):
        """{label (the reason's own words): reason number} for the shown reasons on `topics`, shuffled by seed."""
        args, shown = self._shown(name, others, said)
        label = lambda a: a.claim.rstrip(".") + ("" if a.source_person in (None, name) else f" (from {a.source_person})")
        return dict(v2.shuffled([(label(a), i) for i, a in args if i in shown and a.topic in topics], seed))

    def reason_lines(self, name, labels, others, said, seed):
        """Reason_labels as prompt lines, each with its side and how much it counts, in words; all of them when none is touched."""
        args, every = self.govs[name].p.arguments, labels or self.reason_labels(name, others, said, seed, TOPICS)
        lines = "\n".join(f"- {l}: {'for' if args[i - 1].polarity > 0 else 'against'} it, counts "
                          f"{v2.level_word(args[i - 1].strength)} for you" for l, i in every.items())
        return lines if labels or not lines else "None of them. These are the reasons you hold:\n" + lines

    def after_conversation(self, conv, now, ask, thoughts=None):
        """conv: an experiment_logger conversation row. ask(name, prompt) -> that resident's own
        model's answer. thoughts: {name: [private thoughts during the conversation]}.
        Returns {name: the review it gave}."""
        speakers = [s for s in conv.get("speakers") or [] if s in self.govs]
        key = (conv.get("step"), tuple(sorted(conv.get("speakers") or [])),
               json.dumps(conv.get("utterances"), ensure_ascii=False))
        if len(speakers) < 2 or key in self.seen:
            return {}
        self.seen.add(key)
        heard_lines = {}
        for u in conv.get("utterances") or []:
            if len(u) >= 2:
                heard_lines.setdefault(u[0], []).append(u[1])
        if not heard_lines:
            return {}
        mem, stamp = f"conversation@{conv.get('time')}", conv.get("time") or str(now)
        reviews = {}
        for name in speakers:
            g = self.govs[name]
            g.now = stamp
            reviews[name] = self.review_v2(name, [o for o in speakers if o != name], conv.get("utterances") or [],
                                           heard_lines, (thoughts or {}).get(name, ()), ask, stamp, mem, now)
            hook = getattr(self, "hook", None)
            uptake = (hook.uptakes(name, [o for o in speakers if o != name], now)
                      if hook and hook.emotion_on and isinstance(now, datetime) else None)
            self.take_in(name, reviews[name], heard_lines, mem, now, uptake)
        self.log_stances(stamp, conv)
        return reviews

    def take_in(self, name, review, heard_lines, mem, now, uptake=None):
        """Apply a resident's review of a talk to its mind and remember what it was told."""
        grounds = {h["claim"]: (side_of(h["side"]), None) for h in review.get("heard", ()) if h["speaker"] == v2.PAPER and h["convinced"] > 0}
        heard = {**heard_lines, v2.PAPER: [r["text"] for r in self.news_of(name)[-NEWS_SHOWN:]]}
        items = {h["claim"]: h for h in review.get("heard", ()) if h["convinced"] > 0}
        review = self.fitting(name, f"{name} just talked with {' and '.join(o for o in heard_lines if o != name)}.", review, items, mem)
        fresh = self.govs[name].self_review(review, [mem], heard, uptake, self.embed, grounds)
        if getattr(self, "hook", None):
            self.hook.after_review(name, [o for o in heard_lines if o != name])
        self.remember_told(name, review, heard_lines, now, fresh)

    def asked(self, what, name, prompt, ask, read=None, **kw):
        """A resident's answer read as JSON, asked again if it can't be; a CallFailed stops the run."""
        return answered(f"{name}'s {what}", lambda _: ask(name, prompt, **kw), lambda raw: (read or (lambda r: r))(self.parse(raw)))

    def ego(self, name, utterances):
        """A transcript with the resident's own lines as "Me:" (never the other in the user role)."""
        return "\n".join(f"{'Me' if u[0] == name else u[0]}: {u[1]}" for u in utterances if len(u) >= 2)

    def review_v2(self, name, others, utterances, heard_lines, thoughts, ask, stamp, mem, now=None):
        """The review as Governor.self_review takes it, from the resident's own model: the points it heard, then its judgement of them, then its trust."""
        g, sys, seed = self.govs[name], self.system(name), f"{name}|{stamp}|review"
        found = POINTS_V2.format(transcript=self.ego(name, utterances), others=" and ".join(others),
                                 topics=v2.meanings(v2.TOPIC_MEANS))
        a = self.asked("points from a talk", name, sys + found, ask, lambda r: isinstance(r.get("points"), list) and r, think=False, max_tokens=1000, format=_schema({
            "points": _list(_schema({"speaker": _one_of(others), "line": LINE, "point": POINT, "topic": _one_of(v2.TOPIC_MEANS),
                                     "side": _one_of(("for", "against", "neither"))}), 6),
            "i_said": _list(POINT, 3)}))
        facts = [f for r in self.news_of(name)[-NEWS_SHOWN:] for f in self.news_facts(name, r, ask)]
        put = [f for f in facts if (name, f["news"], f["point"]) not in self.put and not self.from_paper(name, f)]
        quotes, points, seen = [], [], {f["point"].lower() for f in facts}
        dropped = lambda x, why: g._log("heard", "L3", x.get("topic"), None, None, [mem], ok=False,
                                        reason=f"{why}: {x.get('point')}")
        for x in a["points"]:
            if not isinstance(x, dict):
                continue
            who, claim = full_name(heard_lines, x.get("speaker"), name), str(x.get("point") or "").strip()[:200]
            if not claim or claim.lower() in seen:
                dropped(x, "same point again" if claim else "no point")
            elif not quoted(x.get("line"), lines_of(heard_lines, who, name)):
                dropped(x, "not something they said")
            else:
                seen.add(claim.lower())
                quotes.append(dict(x, speaker=who, point=claim))
        for x, why in zip(quotes + put, self.label(name, utterances, quotes + put, mem)):
            if why:
                dropped(x, why)
            elif x["speaker"] == v2.PAPER:
                points.append(x)
            elif x.get("topic") == v2.OFF_TOPIC:
                dropped(x, "not about the datacenter")
            elif side_of(x.get("side")) is None:
                dropped(x, "takes no side")
            elif any(self.same_fact(x, f) for f in facts if f in put or self.from_paper(name, f)):
                dropped(x, "already in the paper")
            else:
                points.append(x)
        points, p, new = v2.shuffled(points, seed), g.p, []
        for x in points:
            twin = g.held(x["point"], x["line"], side_of(x["side"]), (mem,), self.embed)
            if twin is None or x["speaker"] == v2.PAPER:
                new.append(x["point"])
            elif p.arguments[twin].source_person == x["speaker"]:
                x["before"] = v2.level_word(p.arguments[twin].strength)
        topics, said = {x["topic"] for x in points}, " ".join(u for w, ls in heard_lines.items() if w != name for u in ls)
        labels = self.reason_labels(name, others, said, seed, topics)
        ends = [o for o, about in OUTCOMES.items() if about.topic in topics]
        links = {link_words(l): l for o in ends for path in p.causal.paths(ROOT, o) for l in path}
        prompt = sys + REVIEW_V2.format(
            begin=self.begin(name), others=" and ".join(others), sources=" and ".join(others + [v2.PAPER] * any(x["speaker"] == v2.PAPER for x in points)),
            transcript=self.ego(name, utterances), reasons=self.reason_lines(name, labels, others, said, seed),
            causes="\n".join(f"- {words}; how sure you are: {v2.level_word(l.confidence, v2.SURE)}" for words, l in links.items()) or "(none)",
            who="\n".join(f"- {self.who_is(name, o)}" for o in others),
            levels=v2.meanings(v2.LEVEL_MEANS), steps=", ".join(STEP_NAMES),
            again="\nWhat a point you heard before adds:\n" + v2.meanings(v2.AGAIN) if any("before" in x for x in points) else "",
            thoughts="\n## What you thought during the talk\n" + "".join(f"- {t}\n" for t in thoughts) if thoughts else "",
            claims="\n".join(f"- {x['point']} ({x['side']} the datacenter; {x['speaker']} said: \"{x['line']}\")" +
                             (f" You heard this from {x['speaker']} before, and it counts {x['before']} for you." if "before" in x else "")
                             for x in points) or "(none)")
        schema = _schema({
            "thoughts": THOUGHTS,
            "heard": _schema({x["point"]: _schema({"why": WHY, **({"adds": _one_of(v2.AGAIN)} if "before" in x else {}), "counts": LEVEL}) for x in points}),
            "my_reasons": _list(_schema({"because": _one_of(new), "reason": _one_of(labels), "why": WHY, "counts": CHANGE}), 3),
            "causes": _list(_schema({"because": _one_of(new), "belief": _one_of(links), "why": WHY, "sure": _one_of(v2.SURER)}), 2),
            "stance": _one_of(STEP_NAMES), "why": WHY})
        g._log("prompt", "L5", "review", None, {"points": size(sys + found), **size(prompt), "seed": seed}, [mem])
        r = answered(f"{name}'s review of a talk", lambda n: ask(name, prompt, think=not n, max_tokens=1500 if n else 700, format=schema), self.parse)
        review = self.from_words(r, points, labels, links, a.get("i_said"))
        rated = {h["claim"] for h in review.get("heard", ())}
        self.put |= {(name, f["news"], f["point"]) for f in put if f["point"] in rated or f not in points}
        for x in points:
            if x["point"] not in rated:
                dropped(x, "no rating")
        for o in others:
            self.ask_trust(name, o, utterances, lines_of(heard_lines, o, name), ask, mem, now)
        return review

    def label(self, name, utterances, points, mem):
        """The judge's side and topic written over each point's own; returns why each is set aside, or None for each kept."""
        if not points or not self.judge:
            return [None] * len(points)
        g, yes_no = self.govs[name], _one_of(("yes", "no"))
        prompt = JUDGE_V2.format(
            name=name, known=f"the reasons {name} already holds and the points listed before it", transcript="\n".join(f"{u[0]}: {u[1]}" for u in utterances if len(u) >= 2), topics=v2.meanings(v2.TOPIC_MEANS),
            reasons=self.held_reasons(name),
            points="\n".join(f'p{k}. {x["speaker"]} said: "{x["line"]}" [{x["point"]}]' for k, x in enumerate(points)))
        one = lambda k: _schema({"why": {"type": "string"}, "about_datacenter": yes_no, "side": _one_of(("for", "against", "neither")), "topic": _one_of(v2.TOPIC_MEANS), "new": yes_no,
                                 "again": _one_of(["none", *(f"p{j}" for j in range(k))])})
        labels, secs = self.judge(name, prompt, _schema({f"p{k}": one(k) for k in range(len(points))}))
        g._log("judge", "L5", "points", None, {"prompt": size(prompt), "secs": secs, "labels": labels}, [mem])
        aside = []
        for k, x in enumerate(points):
            a, again = labels[f"p{k}"], v2.says_again(labels, f"p{k}")
            kept = not again and (a["about_datacenter"], a["new"]) == ("yes", "yes") and side_of(a["side"]) and a["topic"] != v2.OFF_TOPIC
            if kept:
                x.update(side=a["side"], topic=a["topic"])
            aside.append(None if kept else f"judge: says {again} again: {a['why']}" if again else f"judge: {a['why']}")
        return aside

    def held_reasons(self, name, but=()):
        """The reasons a resident holds, with the words each was heard in, for the judge."""
        return "\n".join(f"- {a.claim} ({'for' if a.polarity > 0 else 'against'} the datacenter" + (f"; {a.source_person} said: \"{a.line}\")" if a.line else ")")
                         for a in self.govs[name].p.arguments if a.source_role != SELF and a.strength > 0 and a.claim not in but) or "(none)"

    def past(self, name):
        """The rows of the resident's mind log the run has saved."""
        path = os.path.join(self.folder, name, "mind_log.jsonl")
        return [json.loads(l) for l in open(path)] if os.path.exists(path) else []

    def citable(self, name, notes, said, ask):
        """What a change made alone may cite: points heard, facts read and own notes quoting either, none that already caused a change."""
        news = self.news_of(name)[-NEWS_SHOWN:]
        items = [{"speaker": a.source_person, "point": a.claim, "line": a.line, "topic": a.topic, "side": "for" if a.polarity > 0 else "against",
                  "causes": list(a.memory_ids)} for a in self.govs[name].p.arguments if a.source_role == OTHER and a.line]
        items += [f for r in news for f in self.news_facts(name, r, ask) if not self.from_paper(name, f)]
        for note in notes:
            for line in re.findall(r'["\u201c]([^"\u201d]+)["\u201d]', note):
                who = next((w for w, lines in {**said, v2.PAPER: [r["text"] for r in news]}.items() if quoted(line, lines)), None)
                if who and not any(quoted(line, [x["line"]]) for x in items):
                    items.append({"speaker": who, "point": note[:200], "line": line, "topic": (topics_in(line) or [None])[0], "side": None})
        spent = self.spent(name, "reweigh", "cause", "trust")
        return [x for x in items if not any(f"[because: {x[k]}]" in spent for k in ("point", "line"))][-THINK_SHOWN:]

    def spent(self, name, *actions):
        """The words of every change of these kinds the resident has made; each ends in "[because: <what it cites>]"."""
        return " ".join(r["reason"] for r in self.past(name) + self.govs[name].log if r["ok"] and r["action"] in actions)

    def moves(self, name, words):
        """The reason and cause changes of a review as the rows judge_changes takes."""
        return ([("reweigh", "L3", self.govs[name].p.arguments[m["number"] - 1].claim[:80], m["step"], m) for m in words.get("my_reasons") or ()] +
                [("cause", "L4", f"{c['from']} -> {c['to']}", c["step"], c) for c in words.get("causes") or ()])

    def fitting(self, name, scene, review, items, mem):
        """A review with only the changes the judge finds the words they cite fit; what cites nothing is left for the governor to refuse."""
        asked = [x for x in self.moves(name, review) if x[-1].get("because") in items]
        kept = self.judge_changes(name, scene, asked, items, mem, JUDGE_TALK_V2) if self.judge else range(len(asked))
        refused = {id(x[-1]) for k, x in enumerate(asked) if k not in kept}
        return {**review, **{kind: [m for m in review.get(kind) or () if id(m) not in refused] for kind in ("my_reasons", "causes")}}

    def reflect_review(self, name, thought, notes, said, ask, now, mem):
        """A thought the resident chose to think over may move a reason, an expected effect or trust one step, only because of something citable."""
        g, seed = self.govs[name], f"{name}|{now}|think"
        g.now = str(now)
        items = {x["point"]: x for x in v2.shuffled(self.citable(name, notes, said, ask), seed)}
        n0, asked = len(g.log), []
        if items:
            topics, people = {x["topic"] for x in items.values()}, sorted({x["speaker"] for x in items.values()} - {v2.PAPER})
            labels = self.reason_labels(name, [], thought, seed, topics)
            links = {link_words(l): l for o, about in OUTCOMES.items() if about.topic in topics for path in g.p.causal.paths(ROOT, o) for l in path}
            trusted = lambda o: g.p.relations.people.get(o, {}).get("trust", 0.5)
            prompt = self.system(name) + THINK_V2.format(
                begin=self.begin(name), thought=thought, reasons=self.reason_lines(name, labels, [], thought, seed),
                items="\n".join(f"- {x['point']}" + ("" if x["line"] in x["point"] else f" ({x['speaker']} said: \"{x['line']}\")") for x in items.values()),
                causes="\n".join(f"- {words}; how sure you are: {v2.level_word(l.confidence, v2.SURE)}" for words, l in links.items()) or "(none)",
                trust="\n".join(f"- {o}: {v2.level_word(trusted(o))}" for o in people) or "(nobody)")
            because = _one_of(items)
            r = self.asked("review of a thought", name, prompt, ask, think=False, max_tokens=900, format=_schema({
                "my_reasons": _list(_schema({"because": because, "reason": _one_of(labels), "why": WHY, "counts": CHANGE}), 2),
                "causes": _list(_schema({"because": because, "belief": _one_of(links), "why": WHY, "sure": _one_of(v2.SURER)}), 2),
                "trust": _list(_schema({"because": _one_of([k for k, x in items.items() if x["speaker"] != v2.PAPER]), "why": WHY,
                                        "trust": _one_of(TRUST_STEPS)}), 1)}))
            words = self.from_words(r, [], labels, links)
            asked = self.moves(name, words)
            asked += [("trust", "L2", items[t["because"]]["speaker"], t["trust"], t) for t in r.get("trust") or []
                      if t.get("because") in items and items[t["because"]]["speaker"] != v2.PAPER and TRUST_STEPS.get(t.get("trust"))]
            for action, layer, what, _, m in asked:
                if m["because"] not in items:
                    g._log(action, layer, what, None, None, [mem], ok=False, reason=f"no cause named: {m['why']}")
            asked = [x for x in asked if x[-1]["because"] in items]
            g._log("prompt", "L5", "reflect_review", None, {**size(prompt), "seed": seed}, [mem])
            kept, sides = self.judge_changes(name, f'{name} was alone, thinking this over: "{thought}"', asked, items, mem), {}
            for k, (action, _, who, _, m) in enumerate(asked):
                x = items[m["because"]]
                if k in kept and action == "trust":
                    g.step_trust(who, {**m, "line": x["line"]}, [x["line"]], [mem])
                elif k in kept:
                    sides[m["because"]] = (kept[k], None if x["speaker"] == v2.PAPER else min(0.5, trusted(x["speaker"])))
            changes = lambda kind: [m for k, (action, *_, m) in enumerate(asked) if action == kind and k in kept]
            g.self_review({"my_reasons": changes("reweigh"), "causes": changes("cause")},
                          list(dict.fromkeys([mem, *(c for k, (*_, m) in enumerate(asked) if k in kept for c in items[m["because"]].get("causes", ()))])), grounds=sides)
        rows = [e for e in g.log[n0:] if e["action"] in ("reweigh", "cause", "trust")]
        g._log("reflect_review", "L5", thought[:300], None, {"items": list(items), "changes": [{k: e[k] for k in ("action", "target", "old", "new", "ok", "reason")} for e in rows]},
               [mem], reason="" if items else "nothing new heard, read or noted to change it")
        if any(e["action"] == "stance" for e in g.log[n0:]):
            self.log_stances(str(now))

    def judge_changes(self, name, scene, asked, items, mem, page=JUDGE_THOUGHT_V2):
        """{number of each change the judge lets through: the side of the words it cites}; the rest are logged as refused."""
        g, yes_no = self.govs[name], _one_of(("yes", "no"))
        labels = None
        if asked and self.judge:
            verb = {"reweigh": "The reason \"{}\" counts {} for {}", "cause": "\"{}\": {} sure of it than before, for {}", "trust": "Trust in {}: {}, for {}"}
            lines = [f"c{k}. {verb[action].format(what, step, name)}, because {items[m['because']]['speaker']} said: \"{items[m['because']]['line']}\""
                     for k, (action, _, what, step, m) in enumerate(asked)]
            cited = {m["because"] for *_, m in asked}
            prompt = page.format(name=name, scene=scene, known=f"the reasons {name} already holds", changes="\n".join(lines), reasons=self.held_reasons(name, cited))
            rules = {"side": _one_of(("for", "against", "neither")), "new": yes_no, "fits": yes_no}
            one = _schema({"why": {"type": "string"}, **{k: rule for k, rule in rules.items() if f"- {k}: " in page}})
            labels, secs = self.judge(name, prompt, _schema({f"c{k}": one for k in range(len(asked))}))
            g._log("judge", "L5", "changes", None, {"prompt": size(prompt), "secs": secs, "labels": labels}, [mem])
        kept = {}
        for k, (action, layer, what, _, m) in enumerate(asked):
            a = {"why": "no side given", "side": items[m["because"]]["side"], "new": "yes", "fits": "yes", **(labels[f"c{k}"] if labels else {})}
            if (a["new"], a["fits"]) == ("yes", "yes") and (side_of(a["side"]) or action == "trust"):
                kept[k] = side_of(a["side"])
            else:
                g._log(action, layer, what, None, None, [mem], ok=False, reason=f"judge: {a['why']}: {m['because']}")
        return kept

    def news_facts(self, name, row, ask):
        """The facts for or against the datacenter in a news item, asked once per item with no persona in the prompt."""
        news = row["text"].split(": ", 1)[-1]
        if news not in self.facts_in:
            r = self.asked("facts from the news", name, NEWS_FACTS.format(news=news, topics=v2.meanings(v2.TOPIC_MEANS)), ask, lambda r: isinstance(r.get("facts"), list) and r, think=False, max_tokens=700, format=_schema({
                "facts": _list(_schema({"line": LINE, "fact": POINT, "topic": _one_of(v2.TOPIC_MEANS), "side": _one_of(("for", "against", "neither"))}), 4)}))
            found = {str(f.get("fact") or "").strip(): f for f in r["facts"] if isinstance(f, dict)}
            self.facts_in[news] = [{"speaker": v2.PAPER, "point": fact, "line": f["line"], "topic": f["topic"], "side": f["side"], "news": news}
                                   for fact, f in found.items() if fact and f.get("topic") in TOPICS and side_of(f.get("side")) and quoted(f.get("line"), [news])]
        return self.facts_in[news]

    def from_paper(self, name, fact):
        """Whether the resident already holds a news fact it read."""
        return any(a.source_person == v2.PAPER and a.claim == fact["point"] for a in self.govs[name].p.arguments)

    def same_fact(self, x, fact):
        """Whether a point someone made only repeats a fact from the paper: same topic and side, and its figures, words or meaning."""
        said = figures(x["line"])
        return (x["topic"], x["side"]) == (fact["topic"], fact["side"]) and bool(
            said and said <= figures(fact["news"]) or quoted(x["line"], [fact["line"]])
            or self.embed and cosine(self.embed(x["line"]), self.embed(fact["line"])) >= SAME_MEANING)

    def ask_trust(self, name, other, utterances, said, ask, mem, now=None):
        """After any talk, on any subject, the resident says how it changed its trust in `other`, quoting them."""
        g = self.govs[name]
        if isinstance(now, datetime):
            g.drift_apart(other, now)
        if not said:
            return
        trust = g.p.relations.people.get(other, {}).get("trust", 0.5)
        prompt = self.system(name) + TRUST_V2.format(who=self.who_is(name, other), other=other, trust=v2.level_word(trust),
                                                     transcript=self.ego(name, utterances))
        g.step_trust(other, self.asked(f"trust in {other}", name, prompt, ask, think=False, max_tokens=400, format=_schema(
            {"line": LINE, "why": WHY, "trust": _one_of(TRUST_STEPS)})), said, [mem])

    @staticmethod
    def from_words(r, points, labels, links, i_said=()):
        """A review in words -> what Governor.self_review takes: levels as numbers, changes as one step."""
        L = v2.LEVELS
        listed = lambda k: [x for x in r.get(k) if isinstance(x, dict)] if isinstance(r.get(k), list) else []
        answers, heard = r.get("heard") if isinstance(r.get("heard"), dict) else {}, []
        for x in points:
            h = answers.get(x["point"])
            if isinstance(h, dict) and h.get("counts") in L:
                heard.append({"speaker": x["speaker"], "claim": x["point"], "topic": x.get("topic"),
                              "side": x.get("side"), "line": x.get("line"), "convinced": L[h["counts"]],
                              "why": h.get("why", ""), **({"adds": h.get("adds")} if "before" in x else {})})
        mine = [{"number": labels[m["reason"]], "step": m["counts"], "why": m.get("why", ""), "because": m.get("because")}
                for m in listed("my_reasons") if m.get("reason") in labels and m.get("counts") in ("less", "more")]
        causes = [{"from": links[c["belief"]].src, "to": links[c["belief"]].dst, "step": v2.SURER[c["sure"]], "why": c.get("why", ""),
                   "because": c.get("because")} for c in listed("causes") if c.get("belief") in links and c.get("sure") in ("less sure", "more sure")]
        return {"thoughts": r.get("thoughts"), "heard": heard, "my_reasons": mine, "causes": causes,
                "i_said": [x for x in (i_said or []) if isinstance(x, str)], "stance": r.get("stance"),
                "why": r.get("why", "")}

    def remember_told(self, name, review, heard_lines, now, fresh=()):
        """What the others said, as the resident heard it, taken in or dismissed: one "told" memory per point its
        review quotes from them (only lines they really said), so recall has what was said, not just that they talked."""
        g = self.graphs.get(name)
        if g is None or self.embed is None:
            return
        for i, h in enumerate(review.get("heard") or []):
            if not isinstance(h, dict):
                continue
            who, line = full_name(heard_lines, h.get("speaker"), name), h.get("line")
            claim = str(h.get("claim") or "").strip().rstrip(".")
            if not who or not claim or not quoted(line, lines_of(heard_lines, who, name)):
                continue
            try:
                took = float(h.get("convinced", 0))
            except (TypeError, ValueError):
                took = 0.0
            text = f'{who} told me {claim}: "{line}"' + (" I didn't buy it." if took == 0 else "")
            mid = f"told:{now}:{who}:{i}"
            g.add_memory(mid, text, self.embed(text), now, 6, [who], (), "told")
            if mid in g.nodes:
                g.nodes[mid]["rated"] = v2.level_word(took)
            if h.get("claim") in fresh:
                g.nodes[mid].update(new_point=h["claim"], line=line, topic=fresh[h["claim"]], point_side=side_of(h.get("side")))
        others = [o for o in heard_lines if o != name]
        for i, x in enumerate(review.get("i_said") or []):
            if isinstance(x, str) and x.strip() and others:
                text = f"I told {' and '.join(others)}: {x.strip()}"
                g.add_memory(f"said:{now}:{i}", text, self.embed(text), now, 5, others, (), "told")

    @staticmethod
    def parse(raw):
        """The first JSON object in the answer, or {} (then nothing changes)."""
        text = strip_thinking(raw or "").strip()
        start, end = text.find("{"), text.rfind("}")
        if start < 0:
            return {}
        if end < start:
            return MindBridge._closed(text[start:])
        try:
            data = json.JSONDecoder().raw_decode(text[start:])[0]
        except ValueError:
            try:
                data = json.loads(text[start:end + 1])
            except ValueError:
                data = MindBridge._closed(text[start:])
        return data if isinstance(data, dict) else {}

    @staticmethod
    def _closed(text):
        """A cut-off object closed: the open string and brackets ended, back to the last complete value.
        A review cut off after its fields was re-asked whole (2 minutes); now what was written counts."""
        stack, in_str, esc, cut = [], False, False, 0
        for i, ch in enumerate(text):
            if in_str:
                esc, in_str = (not esc and ch == "\\"), in_str and (esc or ch != '"')
                continue
            if ch == '"':
                in_str = True
            elif ch in "{[":
                stack.append("}" if ch == "{" else "]")
            elif ch in "}]" and stack:
                stack.pop()
            if ch in ',{[' and not in_str:
                cut = (i if ch == "," else i + 1, list(stack))
        if not cut:
            return {}
        try:
            return json.loads(text[:cut[0]] + "".join(reversed(cut[1])))
        except ValueError:
            return {}

    def ingest(self, personas, embed):
        """Each step: new reasons and causes, and new memories from each resident's stream, into its graph."""
        people = sorted(personas)
        for name, g in self.graphs.items():
            persona = personas.get(name)
            if persona is None:
                continue
            g.sync_mind(self.govs[name], embed)
            am, last = persona.a_mem, self.marks.get(name, 0)
            new = [n for seq in (am.seq_event, am.seq_thought, am.seq_chat)
                   for n in itertools.takewhile(lambda n: n.node_count > last, seq)]
            self.marks[name] = max([last] + [n.node_count for n in new])
            for n in sorted(new, key=lambda n: n.created):
                if n.node_id in g.nodes or n.description.startswith(f"This is {name}'s plan for"):
                    continue
                text = n.description.replace(f"{name} {name} ", f"{name} ")
                if text.startswith((f"For {name}'s planning", f"{name} found ", f"{name} might have found ")):
                    continue
                if n.type == "event" and (":" in (getattr(n, "subject", "") or "")
                                          or " is conversing about " in n.description
                                          or getattr(n, "subject", None) == name):
                    continue
                if text.startswith("conversing about "):
                    text = "A talk I had: " + text[len("conversing about "):]
                vec = embed(text)
                if vec and (n.type != "event" or g.bears_on(vec) >= EVENT_AT):
                    g.add_memory(n.node_id, text, vec, n.created, n.poignancy,
                                 [p for p in people if p != name],
                                 [x for x in (n.filling or ()) if isinstance(x, str)], SOURCE.get(n.type))

    def nightly(self, name, ask, when=None):
        """Overnight: the resident's memories are clustered afresh (names kept where clusters persist) and
        changed clusters are named by the resident's own model (ask(prompt) -> its answer); unused links fade. Logged to minds/<name>/graph_log.jsonl."""
        g = self.graphs.get(name)
        if g is None:
            return []
        log = g.nightly_clusters(lambda p: strip_thinking(ask(p)), name, when, self.embed,
                                 [p for p in TOWN if p != name])
        log.append({"action": "fade", "links": g.fade()})
        os.makedirs(os.path.join(self.folder, name), exist_ok=True)
        with open(os.path.join(self.folder, name, "graph_log.jsonl"), "a") as f:
            for e in log:
                f.write(json.dumps({"t": str(when), **e}) + "\n")
        return log

    def log_stances(self, stamp, conv=None):
        os.makedirs(self.folder, exist_ok=True)
        row = {"time": stamp, "after": conv.get("speakers") if conv else None,
               "stance": {n: round(g.stance(), 4) for n, g in self.govs.items()},
               "reading": {n: g.reading() for n, g in self.govs.items()}}
        row["felt"] = {n: r["felt"] for n, r in row["reading"].items()}
        row["mv"] = v2.MV
        with open(os.path.join(self.folder, "stances.jsonl"), "a") as f:
            f.write(json.dumps(row) + "\n")

    def undo_point(self):
        """A function that takes every mind and memory graph back to how it is now."""
        hook = getattr(self, "hook", None)
        minds = pickle.dumps({n: (g.p, g.log) for n, g in self.govs.items()})
        rest = pickle.dumps((self.put, self.facts_in, self.marks, self.news, self.seen, hook and {k: getattr(hook, k) for k in hook.LIVE}))
        graphs = {n: ({i: dict(node) for i, node in g.nodes.items()}, dict(g.links), set(g.used)) for n, g in self.graphs.items()}

        def undo():
            for n, (p, log) in pickle.loads(minds).items():
                self.govs[n].p, self.govs[n].log = p, log
            self.put, self.facts_in, self.marks, self.news, self.seen, live = pickle.loads(rest)
            for k, v in (live or {}).items():
                setattr(hook, k, v)
            for n, (nodes, links, used) in graphs.items():
                self.graphs[n].restore(nodes, links, used)
        return undo

    def save(self, to=None):
        """The minds as they are now, into `to` (default: the run's own minds folder); their logs always go on in the run's."""
        to = to or self.folder
        os.makedirs(to, exist_ok=True)
        with open(os.path.join(to, "bridge_state.json"), "w") as f:
            json.dump({"put": sorted(self.put), "facts_in": self.facts_in, "marks": self.marks,
                       "used": {n: sorted(g.used) for n, g in self.graphs.items()}}, f)
        if getattr(self, "hook", None):
            self.hook.save_state(to)
        for name, g in self.govs.items():
            g.p.save(os.path.join(to, name))
            self.graphs[name].save(os.path.join(to, name, "graph.jsonl"))
            d = os.path.join(self.folder, name)
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, "mind_log.jsonl"), "a") as f:
                for entry in g.log:
                    f.write(json.dumps(entry) + "\n")
            g.log = []


def line_scorer(emotion_on):
    """mind/classify.py's scorer when emotion is on, loaded now so a missing model or lexicon stops the run at the
    start with its install steps (not mid-run, where a failing turn falls back to the plain one); None when off,
    so an emotion-off run never needs the classifier."""
    if not emotion_on:
        return None
    from mind import classify
    classify.score("Good morning.")
    return classify.score


def memories_of(persona):
    """The resident's memory stream (events, thoughts, chats) in the shape recall.py uses."""
    am, out, seen = persona.a_mem, [], set()
    for n in am.seq_event + am.seq_thought + am.seq_chat:
        vec = am.embeddings.get(n.embedding_key)
        if vec and n.node_id not in seen:
            seen.add(n.node_id)
            out.append({"id": n.node_id, "text": n.description, "created": n.created,
                        "importance": n.poignancy or 5, "vec": vec})
    return out


def echo(text, prev):
    """Share of text's 3-word phrases that are in prev."""
    tri = lambda t: (lambda w: {tuple(w[i:i + 3]) for i in range(len(w) - 2)})(re.findall(r"[a-z']+", t.lower()))
    a = tri(text)
    return len(a & tri(prev)) / len(a) if a else 0.0


class DeskHook:
    """Called from the original cognitive loop (persona/cognitive_modules/plan.py) at the
    moments that matter, so the resident decides for itself: whether to talk to someone it
    meets, and how it means to spend its day. ask(prompt) is the resident's own model with
    thinking on, ask_fast the same model with thinking off (see Desk.moment); embed(text)
    is the sim's embedding model. Every moment is saved, with what
    the resident read, wrote and chose, to minds/<name>/desk.jsonl."""

    DECLINE_COOLDOWN = 180
    TURN_MEMORIES = 5
    SHOWN = 3
    SAME_AT = 0.92
    MORNING_STEPS = 8
    DAY_EVENTS = 10
    TURN_BUDGETS = {"begin": 200, "memories": 300, "already": 90, "conversation": 500}
    TURN_MAX = 3000
    NUDGE_CHARS = 160
    TURN_RULES = """## Your turn
Say your next line to {other}, the way you would say it. One to three sentences.
How you talk: {talk}
Say your point first, not their name. You can push back, ask, agree, change the subject or go.
Your private thought is honest and is never said aloud.
Answer what {other} said last time; don't repeat what either of you has already said.
If you leave, say how you take your leave, the way you really would."""
    TURN_FORMAT = """Output format: Output a json of the following format:
{{
"{name}'s private thought": "<what {name} honestly thinks, in a sentence or two>",
"{name}": "<{name}'s utterance>",
"Does {name} keep talking or leave?": "<keep talking or leave>"
}}"""

    def __init__(self, bridge, ask, embed, ask_fast=None, score=None, emotion_on=False):
        self.emotion_on = emotion_on
        self.bridge, self.ask, self.embed, self.ask_fast = bridge, ask, functools.lru_cache(4096)(embed), ask_fast
        self.turn_counts = [0, 0]
        self.shown = {}
        self.said = {}
        self.score, self.felt, self.angry_at = functools.lru_cache(4096)(score or emotion.stand_in_score), {}, {}
        self.heard_by, self.anxious = set(), set()
        bridge.hook = self
        self.load_state()

    def save_state(self, to):
        """Each resident's carried-over arousal, who it is angry at and the inner-step counts, so a resumed run goes on from them."""
        with open(os.path.join(to, "desk_state.json"), "w") as f:
            json.dump({"turn_counts": self.turn_counts, "angry_at": [[*who, v[0], str(v[1]), v[2]] for who, v in self.angry_at.items()],
                       "felt": {n: [v[0], str(v[1]), *v[2:]] for n, v in self.felt.items()}}, f)

    def load_state(self):
        path = os.path.join(self.bridge.folder, "desk_state.json")
        if os.path.exists(path):
            state = json.load(open(path))
            self.turn_counts = state["turn_counts"]
            self.angry_at = {(n, o): (level, datetime.fromisoformat(t), half) for n, o, level, t, half in state["angry_at"]}
            self.felt = {n: (v[0], datetime.fromisoformat(v[1]), *v[2:]) for n, v in state["felt"].items()}

    @functools.lru_cache(None)
    def places(self, world):
        """places.json of the map whose world this is (hours, owners), or {} if there is none."""
        from town_rules import _assets_dir, map_for_world
        name = map_for_world(world) if world else None
        path = name and os.path.join(_assets_dir(), name, "places.json")
        return json.load(open(path)) if path and os.path.exists(path) else {}

    def sync_notes(self, persona):
        name = persona.scratch.name
        if name in self.bridge.govs:
            self._desk(name, persona).folder.sync()

    def _folder(self, name):
        return MindFolder(os.path.join(self.bridge.folder, name, "notes"), self.bridge.govs[name], self.bridge.past(name))

    def _desk(self, name, persona):
        return Desk(self._folder(name), memories_of(persona), self.embed, graph=self.bridge.graphs.get(name))

    maze = None
    LIVE = ("turn_counts", "felt", "angry_at", "heard_by", "anxious", "shown", "said")

    def _situation(self, persona, event, people=(), sees=()):
        addr = (persona.scratch.act_address or "").split(":")
        tile = getattr(persona.scratch, "curr_tile", None)
        if self.maze is not None and tile:
            at = self.maze.access_tile(tile)
            addr = [at.get("world", ""), at.get("sector", ""), at.get("arena", "")]
        place = ", ".join(x for x in addr[1:3] if x) or "somewhere in town"
        now = persona.scratch.curr_time
        tree = getattr(getattr(persona, "s_mem", None), "tree", None) or {}
        world = (getattr(persona.scratch, "living_area", "") or "").split(":")[0]
        hours = {n: p.get("hours") for n, p in self.places(world).items()}
        places = sorted(next(iter(tree.values()), {}))
        shown = [f"{n} (open {hours[n]})" if hours.get(n) not in (None, "always") else n for n in places]
        return {"now": now, "time": now.strftime("%-I:%M %p, %A %B %-d"), "place": place,
                "sees": list(sees) or list(people), "people": list(people), "event": event, "places": places,
                "places_shown": shown, "sector": addr[1] if len(addr) > 1 else None,
                "name": persona.scratch.name, "so_far": self.so_far(persona.scratch.name, now), "goals": self.goals_today(persona.scratch.name, now),
                "system": self.bridge.system(persona.scratch.name)}

    def so_far(self, name, now):
        """One line on the desk page of what the resident has done today, read off its own logs."""
        day, looked, wrote, talks = now.strftime("%Y-%m-%d"), 0, 0, 0
        folder = os.path.join(self.bridge.folder, name)
        for fn in ("desk.jsonl", "turns.jsonl"):
            path = os.path.join(folder, fn)
            if not os.path.exists(path):
                continue
            for line in open(path):
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if not str(r.get("t", "")).startswith(day):
                    continue
                for step in r.get("trace") or []:
                    looked += step.get("verb") in ("read", "search", "open")
                    wrote += step.get("verb") in ("write", "reflect", "plan", "note")
                act = r.get("action") or []
                talks += bool(act) and act[0] == "talk"
        if not (looked or wrote or talks):
            return "So far today: nothing yet."
        return f"So far today: you looked into {looked} things, wrote {wrote} notes, started {talks} talks."

    def thought_over_at(self, name):
        """When the resident last thought something over, at its desk or at night, or None."""
        path, times = os.path.join(self.bridge.folder, name, "desk.jsonl"), []
        for r in map(json.loads, open(path)) if os.path.exists(path) else ():
            if any(step["verb"] == "reflect" and not step.get("rejected") for step in r["trace"]):
                times.append(datetime.fromisoformat(r["t"]))
        times += [datetime.fromisoformat(n["created"]) for n in self.bridge.graphs[name].nodes.values() if n.get("reflects_on")]
        return max(times, default=None)

    def nudge(self, persona):
        """What it has not yet thought over: news read (when, and its words), or a last talk that was heated or full of strong points; else None."""
        name, now = persona.scratch.name, persona.scratch.curr_time
        last = self.thought_over_at(name)
        since = lambda t: last is None or datetime.fromisoformat(str(t)) > last
        open_ = []
        read = [r for r in self.bridge.news_of(name) if since(r["time"])]
        if read:
            at = datetime.fromisoformat(read[-1]["time"])
            days, hour = (now.date() - at.date()).days, at.hour
            when = (("this morning" if hour < 12 else "this afternoon" if hour < 17 else "this evening") if days == 0
                    else "yesterday" if days == 1 else f"on {at:%B} {at.day}")
            said = textwrap.shorten(read[-1]["text"].partition(": ")[2] or read[-1]["text"], self.NUDGE_CHARS, placeholder="...").rstrip(".")
            open_.append(f'what the paper said {when} ("{said}")')
        chat = next(iter(persona.a_mem.seq_chat), None)
        if chat and since(chat.created):
            level, at = self.felt.get(name, (0.0, None))[:2]
            strong = any(n.get("rated") in ("not at all", "a lot") and since(n["created"])
                         for i, n in self.bridge.graphs[name].nodes.items() if i.startswith("told:") and f":{chat.object}:" in i)
            if strong or level >= emotion.STIRRED_AT and since(at):
                open_.append(f"your talk with {chat.object}")
        return ", or ".join(open_) or None

    def _moment(self, kind, persona, s, max_inner=None):
        name = persona.scratch.name
        if name not in self.bridge.govs:
            return None
        alone = kind in ("free", "morning")
        if alone:
            s["nudge"] = self.nudge(persona)
        out = self._desk(name, persona).moment(self.ask_fast or self.ask, s, max_inner)
        g = self.bridge.graphs.get(name)
        for k, row in enumerate(out["trace"]):
            text = {"reflect": row["arg"], "plan": f"I plan to {row['arg'][:1].lower()}{row['arg'][1:]}",
                    "write": row["arg"].split(":", 1)[-1]}.get(row["verb"], "").strip()
            if g is not None and text and not row.get("rejected") and not str(row.get("result", "")).startswith("Couldn't"):
                g.add_memory(f"note:{s['now']}:{k}", text, self.embed(text), s["now"], 5, [], (), "inferred")
            if alone and row["verb"] == "reflect" and text and not row.get("rejected"):
                self.think_over(persona, text, s["now"], f"note:{s['now']}:{k}")
        verb, arg = out["action"]
        if verb == "go":
            persona.scratch.desk_go = next((p for p in s["places"] if p.lower() == arg.strip(" .").lower()), None)
        os.makedirs(os.path.join(self.bridge.folder, name), exist_ok=True)
        with open(os.path.join(self.bridge.folder, name, "desk.jsonl"), "a") as f:
            f.write(json.dumps({"t": str(s["now"]), "kind": kind, "event": s["event"], "action": out["action"],
                                "trace": out["trace"], "mv": v2.MV,
                                **({"nudge": s["nudge"], "reflected": any(r["verb"] == "reflect" and not r.get("rejected") for r in out["trace"])}
                                   if alone else {})}, default=str) + "\n")
        return out

    def quiet(self, _name, prompt, think=False, **kw):
        """The resident's own model with thinking off, asked the way the bridge's reviews ask."""
        return (self.ask_fast or self.ask)(prompt, **kw)

    def think_over(self, persona, thought, now, mem):
        """A thought it chose to think over gets a short review (MindBridge.reflect_review), with its own notes and what people told it."""
        name, said = persona.scratch.name, {}
        for c in reversed(persona.a_mem.seq_chat):
            for who, line in c.filling or ():
                if who != name:
                    said.setdefault(who, []).append(line)
        folder = self._folder(name)
        own = [folder.read(f).partition(NOTES)[2] if f.startswith("people/") else folder.read(f) for f in folder.files() if f.startswith(MINE)]
        notes = [l[2:] for text in own for l in text.splitlines() if l.startswith("- ")]
        self.bridge.reflect_review(name, thought, notes, said, self.quiet, now, mem)

    def turn_prompt(self, persona, other, curr_chat, leaving=False):
        """The turn prompt for one resident: who it is, where it begins, now, memories, points already made, the talk, the task. Only the first is never cut."""
        name, s = persona.scratch.name, persona.scratch
        tile = getattr(s, "curr_tile", None)
        at = self.maze.access_tile(tile) if self.maze is not None and tile else {}
        place = ", ".join(x for x in (at.get("sector"), at.get("arena")) if x) or "town"
        now = (f"You are at {place}. It is {s.curr_time.strftime('%-I:%M %p')}. You were "
               f"{s.act_description or 'going about your day'} when you and {other} got talking.")
        if leaving:
            now += f" {other} is leaving now: this is your last line before they go."
        begin = self.bridge.begin(name, self.TURN_BUDGETS["begin"])
        memories = _fit(self.turn_memories(persona, other, curr_chat).strip(),
                        self.TURN_BUDGETS["memories"], "memories")
        g = self.bridge.graphs.get(name)
        self.shown[name] = {i for i in self.shown.get(name, ()) if g.nodes[i]["text"].strip() in memories}
        a_mem = getattr(persona, "a_mem", None)
        last = next((c for c in a_mem.seq_chat if c.object == other), None) if a_mem else None
        mine = [u for talk in (curr_chat or [], last.filling if last else [])
                for a, u in reversed(talk) if a == name and isinstance(u, str)][:4]
        gist = lambda u: " ".join(u.split()[:12]) + ("..." if len(u.split()) > 12 else "")
        already = _fit("\n".join(f"- {gist(u)}" for u in mine), self.TURN_BUDGETS["already"], "already")
        convo = []
        for a, u in reversed((curr_chat or [])[-8:]):
            line = f"{'Me' if a == name else other}: {u}"
            if convo and size("\n".join([line] + convo))["tokens"] > self.TURN_BUDGETS["conversation"]:
                break
            convo.insert(0, line)
        parts = [self.bridge.system(name), "## Where you begin\n" + begin, f"## Now\n{now}"]
        if memories:
            parts.append(f"## What comes to mind\n{memories}")
        if already:
            parts.append(f"## Points you have already made to {other}\n{already}")
        parts.append("## The conversation\n" + ("\n".join(convo) or
                     "[The conversation has not started yet -- start it!]"))
        parts += [self.TURN_RULES.format(other=other, talk=talk_words(self.bridge.govs[name].p.disposition.big_five)), self.TURN_FORMAT.format(name=name)]
        prompt = "\n\n".join(parts)
        if size(prompt)["tokens"] > self.TURN_MAX:
            get_logger("mind").warning("turn prompt for %s is %s tokens, over %s", name, size(prompt)["tokens"], self.TURN_MAX)
        return prompt

    def turn(self, persona, other, curr_chat, prompt, max_inner=None):
        """Before a resident answers in conversation: the line it just heard sets how stirred it is
        (room temperature, a hit on one of its stakes, provocation; mind/emotion.py) and cues its
        memory graph. Arousal narrows thinking: inner steps, thinking, how many cues, and a felt-state
        line. Whatever comes to mind (pointers, at least POINTER_AT active) is offered every turn: it may
        open, search, reflect or note before it answers (thinking off), or just answer, and the turn
        prompt it answers from then carries what it looked at. Nothing active enough: the turn is unchanged. max_inner overrides arousal's cap.
        Returns (prompt, think): think None keeps the turn's own setting, else False (no thinking).
        Each turn is logged to minds/<name>/turns.jsonl with its arousal and budget."""
        name = persona.scratch.name
        g = self.bridge.graphs.get(name)
        heard = curr_chat[-1][1] if curr_chat and curr_chat[-1][0] != name else ""
        if g is None or not heard:
            return prompt, None
        vec, now = self.embed(QUERY + heard), persona.scratch.curr_time
        if self.emotion_on:
            b, felt = self._feel(name, other, curr_chat, heard, vec, now, g)
        else:
            b, felt = emotion.budget(0.0), {"emotion": False}
        stake = felt.get("stake", "")
        if b["felt"]:
            prompt = turn.insert(prompt, b["felt"])
        act, via = g.activate(vec)
        top = max((a for nid, a in act.items() if g.nodes[nid]["kind"] == "memory"), default=0.0)
        row = {"t": str(now), "with": other, "heard": heard, **felt, "budget": b, "top": round(top, 4),
               "fired": top >= turn.CUE_AT, "mv": v2.MV}
        tied = g.stake_linked() if b["stake_first"] else set()
        shown = self.shown.get(name, set())
        skip = lambda i: i in shown or g.nodes[i].get("reflects_on") == other or (
            g.nodes[i].get("source") == "told" and not i.startswith(("told:", "said:")))
        ptrs = turn.pointers(g, {i: a for i, a in act.items() if not skip(i)}, b["max_cues"], tied,
                             at=turn.OFFER_AT) if top >= turn.POINTER_AT else []
        if b["stake_only"]:
            ptrs = [p for p in ptrs if tied.intersection(p["ids"])]
        ptrs = [turn.relabel(g, p) for p in ptrs]
        seed = f"{name}|{now}|turn|{len(curr_chat)}"
        if ptrs:
            ptrs = v2.shuffled(ptrs, seed)
            cues = turn.cue_line(ptrs) + "\nYour notes: " + ", ".join(self._folder(name).files())
            out = turn.inner_loop(self.ask_fast or self.ask, prompt[:turn.task_at(prompt)], cues,
                                  lambda verb, arg: self._turn_do(persona, other, g, ptrs, via, verb,
                                      f"{arg} {stake or heard}" if verb == "search" and b["search"] == "stake" else arg),
                                  b["max_inner"] if max_inner is None else max_inner, name,
                                  turn.INNER if b["search"] else tuple(v for v in turn.INNER if v != "search"))
            a_mem = getattr(persona, "a_mem", None)
            last = next((c for c in a_mem.seq_chat if c.object == other), None) if a_mem else None
            before = [u for _, u in curr_chat] + [u for _, u in (last.filling if last else []) if isinstance(u, str)]
            before += [l.lstrip("- ") for _, result in out["done"] for l in result.splitlines() if l.strip()]
            shown = [g.nodes[i]["text"] for p in ptrs for i in p["ids"] if i in g.nodes] + [p["label"] for p in ptrs]
            before += shown + [t.split(": ", 1)[1] for t in shown if t.startswith("I told ") and ": " in t]
            if out.get("draft") and any(difflib.SequenceMatcher(None, out["draft"].lower(), u.lower(),
                                                                autojunk=False).ratio() > SAME_LINE for u in before):
                out = dict(out, draft=None, copied=True)
            if out.get("draft") and (re.fullmatch(r"\s*<[^>]*>\s*", out["draft"]) or len(out["draft"]) > MAX_LINE):
                out = dict(out, draft=None, copied=True)
            mine = [u for s, u in curr_chat if s == name]
            if out.get("draft") and mine and self.embed:
                d = self.embed(out["draft"])
                again = max(mine, key=lambda u: cosine(d, self.embed(u)))
                if cosine(d, self.embed(again)) >= SAME_IDEA:
                    out = dict(out, draft=None, copied=True)
                    prompt = turn.insert(prompt, f'You have already made this point: "{again}". Say something new, '
                                                 f"or leave.")
            prompt = turn.final_prompt(prompt, cues, out)
            if out["draft"] and out["verb"] in ("say", "leave"):
                self.said[name] = {"utterance": out["draft"],
                                   "end": out["verb"] == "leave" and not out["draft"].rstrip().endswith("?")}
            valid = sum(r["valid"] for r in out["trace"])
            self.turn_counts[0] += len(out["trace"])
            self.turn_counts[1] += valid
            row.update(cues=[p["label"] for p in ptrs], trace=out["trace"], ended_with=out["verb"], copied=out.get("copied", False),
                       steps=len(out["trace"]), valid=valid, valid_rate_so_far=self.valid_rate(), seed=seed)
        row["prompt"] = size(prompt)
        os.makedirs(os.path.join(self.bridge.folder, name), exist_ok=True)
        with open(os.path.join(self.bridge.folder, name, "turns.jsonl"), "a") as f:
            f.write(json.dumps(row, default=str) + "\n")
        return prompt, None if b["think"] is True else b["think"]

    def _feel(self, name, other, curr_chat, heard, vec, now, g):
        """How stirred the line just heard leaves the resident (mind/emotion.py): (budget, what to log)."""
        reactivity = self.bridge.govs[name].p.weights.reactivity
        scores = [self.score(u[1]) for u in curr_chat[-6:] if u[0] != name]
        stakes = [(cosine(vec, n["vec"]), n.get("weight", 0.5), n["text"], n.get("topic")) for n in g.nodes.values()
                  if n["kind"] == "stake" and n.get("vec")]
        hit, weight, stake, topic = max([st for st in stakes if st[0] >= emotion.STAKE_AT] or [(0.0, 0.0, "", None)],
                                        key=lambda st: st[0] * st[1])
        level0, t0, half = self.felt.get(name, (0.0, now, emotion.HALF_LIFE_MIN))
        before = emotion.carried(level0, (now - t0).total_seconds() / 60, reactivity, half, lines=1)
        label, provoked = scores[-1]["label"], emotion.provocation(heard, name, scores[-1])
        aimed = emotion.aimed(heard, name)
        level, parts = emotion.arousal(reactivity, emotion.room_temperature(scores), hit, weight, provoked, before,
                                       label)
        self.felt[name] = (level, now, emotion.half_life(parts, label))
        b = emotion.budget(level, label, seed=f"{name}|{now}|{heard}")
        up = emotion.uptake(b["state"], aimed)
        if up != 1.0:
            self.angry_at[(name, other)] = (level, now, self.felt[name][2])
        if stake and not aimed and emotion.addressed(heard, name):
            self.heard_by.add((name, other))
        if stake and topic and label == "fear" and b["state"] != "calm":
            self.anxious.add((name, topic))
        return b, {"score": scores[-1], "arousal": level, "parts": parts, "carried": round(before, 3), "stake": stake,
                   "aimed": aimed, "uptake": up}

    def uptake(self, name, speaker, now):
        """emotion.ANGER_UPTAKE while `name` is still worked up at `speaker` (an angry or dismissive line from them
        aimed at it while stirred or heated, and the arousal since then, decayed, still at least STIRRED_AT), else 1.0. For the
        review to weigh that speaker's points (research report section 1.9, change 3)."""
        level, t, half = self.angry_at.get((name, speaker), (0.0, now, emotion.HALF_LIFE_MIN))
        left = emotion.carried(level, (now - t).total_seconds() / 60, self.bridge.govs[name].p.weights.reactivity, half)
        return emotion.ANGER_UPTAKE if left >= emotion.STIRRED_AT else 1.0

    def uptakes(self, name, others, now):
        """{speaker: m, (speaker, topic): m} for the review (Governor.self_review): uptake() for anger at them, x
        HEARD_UPTAKE if they spoke civilly to one of its stakes this talk, and on a stake's topic it grew afraid about
        this talk x ANXIOUS_UPTAKE for speakers it trusts more than a stranger. Kept inside emotion.UPTAKE_RANGE."""
        lo, hi = emotion.UPTAKE_RANGE
        people = self.bridge.govs[name].p.relations.people
        out = {o: self.uptake(name, o, now) * (emotion.HEARD_UPTAKE if (name, o) in self.heard_by else 1.0)
               for o in others}
        out.update({(o, t): out[o] * emotion.ANXIOUS_UPTAKE for n, t in self.anxious if n == name for o in others
                    if people.get(o, {}).get("trust", 0.5) > 0.5})
        return {k: round(min(hi, max(lo, v)), 3) for k, v in out.items()}

    def after_review(self, name, others):
        """What a talk stirred up about how to weigh its points ends with its review."""
        self.heard_by -= {(name, o) for o in others}
        self.anxious = {x for x in self.anxious if x[0] != name}

    def turn_memories(self, persona, other, curr_chat):
        """What a turn prompt carries from memory: its newest reflection on the person, what is open between them, and the few memories its graph brings up most."""
        name = persona.scratch.name
        g = self.bridge.graphs.get(name)
        heard = next((b for a, b in reversed(curr_chat) if a != name), None)
        now = persona.scratch.curr_time
        act, _ = g.activate(self.embed(QUERY + (heard or f"{other}, and what we last talked about")))
        mine = self.latest_reflection(g, other)
        last = next((c.node_id for c in persona.a_mem.seq_chat if c.object == other), None)
        ranked = [i for i in g.rank(act, now) if i != last and not g.nodes[i].get("ledger_with")
                  and g.nodes[i].get("reflects_on") != other
                  and not (g.nodes[i].get("source") == "told" and not i.startswith(("told:", "said:")))]
        told_ = own = 0
        chosen, kept = [mine["vec"]] if mine and mine.get("vec") else [], []
        for i in ranked:
            n = g.nodes[i]
            said_ = i.startswith("told:") and f":{other}:" in i
            mine_ = i.startswith("said:")
            if len(kept) == self.TURN_MEMORIES:
                break
            if (said_ and told_) or (mine_ and own) or any(cosine(n["vec"], v) >= self.SAME_AT for v in chosen if n.get("vec")):
                continue
            kept.append(i)
            told_ += said_
            own += mine_
            if n.get("vec"):
                chosen.append(n["vec"])
        out = f"- What you made of {other} when you last thought it over: {mine['text']}\n" if mine else ""
        items = self.open_items(g, other)[-self.LEDGER_SHOWN:]
        self.shown[name] = set(kept) | {n["id"] for n in items} | ({mine["id"]} if mine else set())
        if items:
            out += f"- Still open between you and {other}: " + "; ".join(
                f"{n['text']} ({(n.get('created') or '')[:10]})" for n in items) + "\n"
        out += "".join(f"- {g.nodes[i]['text']}\n" for i in kept)
        rest = [i for i in ranked if i not in kept]
        if rest:
            names = Counter(g.nodes[c]["name"] for c in (g.cluster_of(i) for i in rest) if c and g.nodes[c].get("name"))
            named = [f"{k} ({v})" for k, v in names.most_common(3)]
            out += (f"- (and {len(rest)} more memories, less close to this moment"
                    f"{', about ' + ', '.join(named) if named else ''})\n")
        return out

    def valid_rate(self):
        """Share of inner-step answers so far that were a usable command."""
        return round(self.turn_counts[1] / self.turn_counts[0], 3) if self.turn_counts[0] else None

    def _turn_do(self, persona, other, g, ptrs, via, verb, arg):
        now = persona.scratch.curr_time
        if verb == "open":
            p = ptrs[int(arg) - 1] if 0 < int(arg) <= len(ptrs) else None
            if p is None:
                raise ValueError(f"nothing numbered {arg or '?'} came to mind; open one of 1 to {len(ptrs)}")
            shown, more = p["ids"][:self.SHOWN], len(p["ids"]) - self.SHOWN
            for nid in shown:
                g.use(nid, p.get("path") or via.get(nid, ()), now)
            offered = {i for q in ptrs for i in q["ids"]}
            leads = []
            for nid, key in g.leads(shown, offered, now):
                parent = key[0] if key[1] == nid else key[1]
                ptrs.append(turn.relabel(g, {"ids": [nid], "top": 0.0,
                                             "path": list(p.get("path") or via.get(parent, ())) + [key]}))
                leads.append(f"[{len(ptrs)}. {ptrs[-1]['label']}]")
            return "\n".join([f"- {g.nodes[nid]['text']}" for nid in shown] +
                             [f"(and {more} more like these; search for something in them to bring it back)"] * (more > 0) +
                             ["Linked to these, to open next: " + " ".join(leads)] * bool(leads))
        if verb == "search":
            if not arg:
                raise ValueError("search needs words: search <words>")
            mems = [{"id": i, "text": n["text"], "vec": n["vec"]} for i, n in g.nodes.items()
                    if n["kind"] == "memory" and n.get("vec")]
            hits = search(mems, self.embed(QUERY + arg), self.SHOWN)
            for m in hits:
                ptrs.append({"label": m["text"][:80], "ids": [m["id"]], "top": 0.0, "path": []})
            return "\n".join(f"[{len(ptrs) - len(hits) + k}. {m['text']}]" for k, m in enumerate(hits, 1)) \
                or "Nothing comes back."
        if verb == "read":
            return self._folder(persona.scratch.name).read(arg)[-1500:]
        if verb == "reflect":
            if not hasattr(persona.scratch, "chat_thoughts"):
                persona.scratch.chat_thoughts = []
            persona.scratch.chat_thoughts.append((other, arg))
            return "(You think it over.)"
        if verb == "note":
            d = self._desk(persona.scratch.name, persona)
            return f"Written to {d.folder.write(f'diary/{now:%m-%d}.md', 'Note: ' + arg, f'{now:%H:%M}')}."
        raise ValueError(f"unknown command {verb}")

    START_EVERY_MIN = 30

    def _seeded(self, persona):
        """The resident's mind if it started from seeded priors, else None."""
        gov = self.bridge.govs.get(persona.scratch.name)
        return gov.p if gov and gov.p.weights.prior else None

    def walks_up(self, persona, other):
        """Whether the resident is up for starting a talk with `other` this half hour, by its Extraversion."""
        p, now = self._seeded(persona), persona.scratch.curr_time
        return not p or priors.walks_up(p, other, f"{now:%Y-%m-%d %H}:{now.minute // self.START_EVERY_MIN}")

    def chats_a_day(self, persona, other, cap):
        """The run's daily cap on talks between two people, as this resident's Extraversion moves it."""
        p = self._seeded(persona)
        return priors.chats_a_day(p, other, persona.scratch.curr_time.date(), cap) if p and cap is not None else cap

    def partner_weights(self, persona, names):
        """How likely each person in sight is to be the one it turns to, someone seen twice counting once; None: all the same."""
        p = self._seeded(persona)
        return p and [priors.partner_weight(p, n, len(persona.a_mem.kw_to_chat.get(n.lower(), ()))) / names.count(n) for n in names]

    def decide_talk(self, persona, target):
        """True if the resident, having thought it over, chooses to talk to `target`."""
        other = target.scratch.name
        doing = (target.scratch.act_description or "").replace("**", "").strip()
        s = self._situation(persona, "", people=[other])
        for place in s["places"]:
            doing = re.sub(rf"\s*\b(at|to|in|into|toward|towards|from)\s+(the\s+)?{re.escape(place)}", "", doing, flags=re.I)
        doing = doing.strip(" ,;")
        s["event"], s["show_places"] = f"{other} is right here with you now{', ' + doing if doing else ''}.", False
        out = self._moment("meet", persona, s)
        if out is None:
            return None
        verb, arg = out["action"]
        talk = verb == "talk" and talks_to(arg, other)
        if not talk:
            persona.scratch.chatting_with_buffer[other] = self.DECLINE_COOLDOWN
        return talk

    FREE = re.compile(r"\b(free time|spare time|relax\w*|leisure|take a break|taking a break|on (a|her|his) break"
                      r"|unwind\w*|stroll\w*|hang(ing)? out|wander\w*|walk(ing)? around)\b", re.I)
    FREE_EVERY_MIN = 60

    def free_time(self, persona):
        """When the day's schedule leaves open time ("relaxing", "running errands"), the resident
        decides where to spend it: a quick desk moment, thinking off. A `go` walks it there."""
        sc = persona.scratch
        if not self.FREE.search(sc.act_description or ""):
            return None
        last = getattr(sc, "desk_free_at", None)
        if last and (sc.curr_time - last).total_seconds() < self.FREE_EVERY_MIN * 60:
            return None
        sc.desk_free_at = sc.curr_time
        return self._moment("free", persona, self._situation(
            persona, f"You have some free time ({sc.act_description}). Where do you want to spend it?"),
            max_inner=2)

    REFLECT_V2 = """## What you made of {other} the last time you thought it over{when}
{prev}

## What {other} said before that stuck with you
{earlier}
{news}## Still open between you and {other}
{open}
## Today with {other}
{talks}
## Your task
{day} is over. What happened today with {other} that you didn't expect? What do you want to say or ask next time?
Write it the way you would think it, with I and me. Three to five short sentences."""

    def nightly(self, persona):
        """Called on a new day, before the morning: the resident thinks over each person it talked to
        yesterday (reflect), then its memory graph settles overnight."""
        if persona.scratch.name in self.bridge.govs:
            thoughts = self.reflect(persona)
            self.bridge.nightly(persona.scratch.name, self.ask_fast or self.ask, persona.scratch.curr_time)
            return thoughts

    ECHO_AT = 0.25
    ECHO_ASK = "\n\nLast night's words are written above already: don't say them again. What is new since then?"

    def latest_reflection(self, g, other):
        """The resident's newest reflection on a person, or None."""
        rs = [n for n in g.nodes.values() if n.get("reflects_on") == other]
        return max(rs, key=lambda n: n.get("created") or "") if rs else None

    def reflect(self, persona):
        """For each person it talked to yesterday: the resident's own first-person reflection, built on its
        last one about them and on what they said before that it remembers best (its "told" memories, by worth), so
        a long run isn't a chain of reflections on reflections. A memory in its graph (linked from those talks, that
        evidence and the last reflection), so recall finds it like any other; the turn prompt always carries the
        newest one about the person it's talking to. A reflection naming someone, a time or an address that isn't in
        what it was given is asked for once more, then dropped. Returns the night's reflections as text, for the
        day's identity revision (plan.py revise_identity)."""
        name, now = persona.scratch.name, persona.scratch.curr_time
        g = self.bridge.graphs.get(name)
        thoughts = []
        if g is None or self.embed is None:
            return thoughts
        day = now.date() - timedelta(days=1)
        talks = {}
        for n in reversed(persona.a_mem.seq_chat):
            if n.created.date() == day and n.filling:
                talks.setdefault(n.object, []).append(n)
        for other, nodes in talks.items():
            prev = self.latest_reflection(g, other)
            cited = {k[1] for o, k in g.adjacency().get(prev["id"], ()) if k[0] == prev["id"] and k[2] == "from"} if prev else set()
            told = sorted((i for i, n in g.nodes.items() if i.startswith("told:") and f":{other}:" in i
                           and n["kind"] == "memory" and n["created"][:10] < str(day) and i not in cited),
                          key=lambda i: -g.worth(i, now))[:3]
            read = self.bridge.news_of(name, prev["created"] if prev else "")
            talks = "".join(f"At {c.created.strftime('%I:%M %p').lstrip('0')}:\n" +
                            "".join(f'{"Me" if a == name else a}: "{b}"\n' for a, b in c.filling) for c in nodes)
            earlier = "".join(f"- {g.nodes[i]['text']}\n" for i in told) or "(Nothing yet.)\n"
            prompt = (self.bridge.system(name) + self.REFLECT_V2).format(
                other=other, day=day.strftime("%A %B %d"),
                when=f" ({prev['created'][:10]})" if prev else "",
                prev=prev["text"] if prev else "(You haven't thought it over before.)", earlier=earlier, talks=talks,
                open=self.open_lines(g, other) + self.own_promises(name, g, other), news="".join(f"- {r['text']}\n" for r in read).join(
                    ["What you read in the local paper since then:\n", "\n"]) if read else "")
            think = lambda p, other=other: answered(f"{name}'s night thoughts on {other}", lambda _: self.ask(p), lambda t: strip_thinking(t).strip())
            text, bad = grounded(think, prompt, prompt, [p for p in TOWN if p not in (name, other)])
            if prev and not bad and echo(text, prev["text"]) > self.ECHO_AT:
                text, bad = grounded(think, prompt + self.ECHO_ASK, prompt, [p for p in TOWN if p not in (name, other)])
            if bad:
                get_logger("mind").warning("reflection by %s on %s dropped, not grounded: %s", name, other, bad)
                self._graph_log(name, {"t": str(now), "action": "reflect_dropped", "on": other, "bad": bad})
                continue
            rid = f"reflection:{other}:{day}"
            g.add_memory(rid, text, self.embed(text), now, 8, [other],
                         [c.node_id for c in nodes] + told + ([prev["id"]] if prev else []), "inferred")
            thoughts.append(f"Last night I thought over my talks with {other}: {text}")
            if rid in g.nodes:
                g.nodes[rid].update(reflects_on=other, id=rid)
            node = persona.a_mem.add_thought(now, None, name, "reflected on", other, text, {name, other}, 8, (text, self.embed(text)), [c.node_id for c in nodes])
            g.add(node.node_id, "seen", text, None, created=str(now), same_as=rid)
            self._graph_log(name, {"t": str(now), "action": "reflect", "on": other, "id": rid, "text": text,
                                   "evidence": told})
            self.ledger(persona, g, other, text, talks, nodes, rid, day)
        return thoughts

    def _graph_log(self, name, row):
        row = {**row, "mv": v2.MV}
        os.makedirs(os.path.join(self.bridge.folder, name), exist_ok=True)
        with open(os.path.join(self.bridge.folder, name, "graph_log.jsonl"), "a") as f:
            f.write(json.dumps(row, default=str) + "\n")

    LEDGER_V2 = """## Tonight you thought this over about {other}
{reflection}

## Today with {other}
{talks}
{news}## Still open between you and {other}
{open}
## What {other} said today that was new to you
{points}
## Your reasons these points or the paper touch
{reasons}

## Your task
Settled: the open items above that today's talks dealt with (kept, broken, answered or dropped).
New: what was promised, conceded or asked today that isn't open above. Copy the line it was said in first, then say
who and what in a few words. A concession is someone changing what they themselves said they think, such as "I was wrong
about that". Agreeing with the other, passing on a fact, listening, or ending the talk is not a concession.
Telling someone what the paper says is not a concession. Most days nobody concedes anything.
Reasons: only a reason that one of the new points or the paper changed for you. Name the point or what the paper said, say
why, then whether the reason counts less, the same or more for you than before. Most nights no reason changes."""
    CONCEDED_V2 = """## The talk
{talks}
## The words
{who} said: "{line}"

## Your task
In these words, does {who} change their own mind, taking back or softening an opinion {who} held before? Agreeing with the
other person, passing on a fact or news (even news that some number or plan changed), thinking it over, being polite and
ending the talk are all no.
Say why in a few words, then answer yes or no."""
    LEDGER_WORDS = {"promise": "promised", "concession": "gave ground", "question": "still has to answer"}
    LEDGER_SHOWN = 5
    LEDGER_DAYS = 3
    LEDGER_SAME_AT = 0.9

    def open_items(self, g, other):
        """What's still open between the resident and `other` (promises, concessions, questions), oldest first."""
        return sorted((n for n in g.nodes.values() if n.get("ledger_with") == other and not n.get("settled")),
                      key=lambda n: n.get("created") or "")

    def open_lines(self, g, other):
        items = self.open_items(g, other)
        return "".join(f"{chr(65 + k)}. {n['text']} ({(n.get('created') or '')[:10]})\n" for k, n in enumerate(items)) \
            or "(Nothing.)\n"

    def own_promises(self, name, g, other):
        """A conscientious resident's reminder of what it promised `other` and has not settled."""
        if leaning(self.bridge.govs[name].p.disposition.big_five, "C") < 1:
            return ""
        owed = [n["text"].split(": ", 1)[-1] for n in self.open_items(g, other) if n["ledger_kind"] == "promise" and n["by"] == "I"]
        return f"You keep your word, and you still owe {other} this: {'; '.join(owed)}.\n" if owed else ""

    def conceded(self, who, line, nodes):
        """Whether `who` changed their own mind in the line quoted, asked with no persona in the prompt."""
        talks = "".join(f'{a}: "{b}"\n' for c in nodes for a, b in c.filling)
        said = next(b for c in nodes for a, b in c.filling if a == who and quoted(line, [b]))
        r = self.bridge.asked("check of a concession", who, self.CONCEDED_V2.format(talks=talks, who=who, line=said), self.quiet, max_tokens=250,
                              format=_schema({"why": WHY, "changed": _one_of(("yes", "no"))}))
        return r.get("changed") == "yes"

    def ledger(self, persona, g, other, reflection, talks, nodes, rid, day):
        """After the night's reflection on `other`: the resident's own model lists what was promised, conceded or
        left unanswered today, which open items are settled, and which of its reasons its thinking changed (applied
        through the governor's self_review, as a review would be, so every change is logged). Ledger items are
        memories linked to the reflection; the turn prompt shows the open ones whenever the two talk."""
        name, now = persona.scratch.name, persona.scratch.curr_time
        lapsed = []
        for n in self.open_items(g, other):
            if (n.get("created") or "")[:10] <= str(day - timedelta(days=self.LEDGER_DAYS - 1)):
                n["settled"] = "lapsed"
                lapsed.append(n["id"])
        before = self.open_items(g, other)
        said = " ".join(b for c in nodes for a, b in c.filling if a == other)
        rows = self.bridge.news_of(name, str(day))
        facts = [f for r in rows for f in self.bridge.news_facts(name, r, self.quiet)]
        read = [f"{f['point']} (\"{f['line']}\")" for f in facts] or [r["text"].split(": ", 1)[-1] for r in rows]
        news = "What you read in the local paper today:\n" + "".join(f"- {t}\n" for t in read) + "\n" if read else ""
        seed = f"{name}|{day}|ledger:{other}"
        opened = dict(v2.shuffled([(f"{n['text']} ({(n.get('created') or '')[:10]})", k) for k, n in enumerate(before)], seed))
        heard = [n for i, n in g.nodes.items() if n.get("new_point")
                 and i.startswith("told:") and f":{other}:" in i and (n.get("created") or "")[:10] == str(day)]
        spent = self.bridge.spent(name, "reweigh", "cause")
        points = {n["new_point"]: n["topic"] for n in heard if f"[because: {n['new_point']}]" not in spent}
        named = [*points, *(f["point"] for f in facts if f"[because: {f['point']}]" not in spent)]
        labels = self.bridge.reason_labels(name, [other], said, seed, {*points.values(), *(f["topic"] for f in facts)})
        prompt = self.bridge.system(name) + self.LEDGER_V2.format(
            other=other, reflection=reflection, talks=talks, news=news,
            open=("".join(f"- {t}\n" for t in opened) or "(Nothing.)\n") + self.own_promises(name, g, other),
            points="".join(f"- {t}\n" for t in points) or "(Nothing.)\n",
            reasons=self.bridge.reason_lines(name, labels, [other], said, seed))
        kw = {"max_tokens": 1000, "format": _schema({
            "settled": _list(_one_of(opened), len(opened)),
            "new": _list(_schema({"line": LINE, "kind": _one_of(self.LEDGER_WORDS), "by": _one_of(("me", other)),
                                  "text": POINT}), 3),
            "my_reasons": _list(_schema({"because": _one_of(named), "reason": _one_of(labels), "why": WHY, "counts": CHANGE}), 2)})}
        raw, bad = grounded(lambda p: answered(f"{name}'s ledger on {other}", lambda _: (self.ask_fast or self.ask)(p, **kw),
                                               lambda t: self.bridge.parse(t) and strip_thinking(t).strip()), prompt, prompt,
                            [p for p in TOWN if p not in (name, other)])
        r = self.bridge.parse(raw)
        if bad:
            self._graph_log(name, {"t": str(now), "action": "ledger_dropped", "on": other, "bad": bad,
                                   "raw": (raw or "")[:300]})
            return
        listed = lambda k: r[k] if isinstance(r.get(k), list) else []
        settled = []
        for t in listed("settled"):
            if t in opened and before[opened[t]]["id"] not in settled:
                before[opened[t]]["settled"] = str(day)
                settled.append(before[opened[t]]["id"])
        added, unconceded = [], []
        for k, it in enumerate([x for x in listed("new") if isinstance(x, dict)][:4]):
            kind, text = it.get("kind"), str(it.get("text") or "").strip().rstrip(".")
            by = other if other.split()[0].lower() in str(it.get("by") or "").lower() else "I"
            lines = [b for c in nodes for a, b in c.filling if a == (other if by == other else name)]
            if not isinstance(kind, str) or kind not in self.LEDGER_WORDS or not text or not quoted(it.get("line"), lines):
                continue
            if kind == "concession" and not self.conceded(other if by == other else name, it["line"], nodes):
                unconceded.append(f"{by}: {text}")
                continue
            if kind == "question":
                by = "I" if by == other else other
            word = "still have to answer" if kind == "question" and by == "I" else self.LEDGER_WORDS[kind]
            line = f"{by} {word}: {text}"
            vec = self.embed(line)
            if any(n.get("vec") and cosine(vec, n["vec"]) >= self.LEDGER_SAME_AT for n in g.nodes.values()
                   if n.get("ledger_with") == other and n.get("settled") != "lapsed"):
                continue
            lid = f"ledger:{other}:{day}:{k}"
            g.add_memory(lid, line, vec, now, 7, [other], [rid], "inferred")
            if lid in g.nodes:
                g.nodes[lid].update(id=lid, ledger_with=other, ledger_kind=kind, by=by)
                added.append(line)
        gov = self.bridge.govs[name]
        moved = [{"number": labels[m["reason"]], "step": m["counts"], "why": m.get("why", ""), "because": m.get("because")}
                 for m in listed("my_reasons") if isinstance(m, dict) and m.get("reason") in labels and m.get("counts") in ("less", "more")]
        if moved:
            gov.now = str(now)
            trust = gov.p.relations.people.get(other, {}).get("trust", 0.5)
            sides = {**{f["point"]: (side_of(f["side"]), None) for f in facts}, **{n["new_point"]: (n.get("point_side") or 0, trust) for n in heard}}
            items = {**{f["point"]: f for f in facts}, **{n["new_point"]: {"speaker": other, "line": n.get("line") or n["text"], "side": "for" if (n.get("point_side") or 0) > 0 else "against"} for n in heard}}
            sides, items = ({k: v for k, v in x.items() if k in named} for x in (sides, items))
            kept = self.bridge.fitting(name, f'{name} was alone at night, thinking over the day with {other}: "{reflection}"', {"my_reasons": moved}, items, rid)
            gov.self_review(kept, [rid], grounds=sides)
            self.bridge.log_stances(str(now))
        self._graph_log(name, {"t": str(now), "action": "ledger", "on": other, "settled": settled, "lapsed": lapsed,
                               "new": added, "seed": seed, "not_conceded": unconceded,
                               "my_reasons": r.get("my_reasons") or [], "reweighed": moved})

    GOALS_V2 = """## Where you begin
{begin}

## Still open between you and others
{open}{yesterday}
## Your task
It is {day}, a new day. Set yourself one or two goals for today: something you want to do, find out, or say to someone. Name
what each comes from, then write the goal in a few plain words, starting with what you will do. Keep it to things you can do
today, by yourself or by talking to someone."""

    YESTERDAY = "what happened yesterday"

    def yesterday(self, persona):
        """What the resident thought last night, meant to do, was told and said yesterday, and what it said about tomorrow, as lines; "" on its first day."""
        name, now = persona.scratch.name, persona.scratch.curr_time
        day, nodes = str(now.date() - timedelta(days=1)), self.bridge.graphs[name].nodes.items()
        thought = [n["text"] for _, n in nodes if n.get("reflects_on") and (n.get("created") or "") >= str(now.date())]
        events = [n["text"] for i, n in nodes if i.startswith(("goal:", "told:", "said:")) and (n.get("created") or "").startswith(day)][-self.DAY_EVENTS:]
        ahead = [f'I said to {c.object}: "{line}"' for c in persona.a_mem.seq_chat if str(c.created).startswith(day)
                 for who, line in c.filling or () if who == name and re.search(r"\btomorrow\b", line, re.I)]
        return "".join(f"- {t}\n" for t in thought + events + ahead[-2:])

    def goals(self, persona):
        """The one or two goals the resident sets itself for the day, each from a stake, a reason or an open promise; they change no belief."""
        name, now = persona.scratch.name, persona.scratch.curr_time
        g, p, w = self.bridge.graphs[name], self.bridge.govs[name].p, self.bridge.govs[name].p.weights
        owed = [n["text"] for n in g.nodes.values() if n.get("ledger_with") and not n.get("settled")]
        reasons = sorted((a for a in p.arguments if a.source_role != SELF), key=lambda a: -abs(a.strength * gamma(a, w)))[:3]
        yesterday = self.yesterday(persona)
        begun = v2.shuffled([st["text"] for st in p.identity.stakes] + [a.claim for a in reasons] + owed + [self.YESTERDAY] * bool(yesterday), f"{name}|{now}|goals")
        prompt = self.bridge.system(name) + self.GOALS_V2.format(
            begin=self.bridge.begin(name), open="".join(f"- {t}\n" for t in owed) or "(Nothing.)\n", day=now.strftime("%A %B %-d"),
            yesterday=f"\n## Yesterday\n{yesterday}Go on from it: do not ask again for what you already did or learned.\n" if yesterday else "")
        r = self.bridge.asked("goals for the day", name, prompt, self.quiet, lambda r: isinstance(r.get("goals"), list) and r["goals"] and r, max_tokens=400,
                              format=_schema({"goals": _list(_schema({"from": _one_of(begun), "goal": POINT}), 2, 1)}))
        folder, goals = self._folder(name), [{**x, "goal": x["goal"].strip().rstrip(".")} for x in r["goals"]]
        for k, text in enumerate(x["goal"] for x in goals):
            folder.write("plans.md", f"Goal: {text}", f"{now:%H:%M}")
            g.add_memory(f"goal:{now}:{k}", f"My goal for {now:%A}: {text}", self.embed(text), now, 5, [], (), "inferred")
        with open(os.path.join(self.bridge.folder, name, "desk.jsonl"), "a") as f:
            f.write(json.dumps({"t": str(now), "kind": "goals", "goals": goals, "trace": [], "prompt": size(prompt), "mv": v2.MV}) + "\n")
        return [x["goal"] for x in goals]

    def goals_today(self, name, now):
        path = os.path.join(self.bridge.folder, name, "desk.jsonl")
        rows = map(json.loads, open(path)) if os.path.exists(path) else ()
        return [x["goal"] for r in rows if r["kind"] == "goals" and r["t"][:10] == str(now)[:10] for x in r["goals"]]

    def morning(self, persona, wake_hour=None):
        """The resident sets its goals and thinks its day over on waking; both go into the plan requirement its schedule is built from."""
        sc = persona.scratch
        if sc.name not in self.bridge.govs:
            return
        base = sc.daily_plan_req.split(" Your own plan for today:")[0]
        notes = os.path.join(self.bridge.folder, sc.name, "notes", "plans.md")
        plans = lambda: [l[2:].split(": ", 1)[-1] for l in
                         (open(notes).read().splitlines() if os.path.exists(notes) else []) if l.startswith("- ")]
        goals = self.goals(persona)
        before = len(plans())
        s = self._situation(persona, "A new day is starting. Think about what you want to do with it.")
        if wake_hour is not None:
            s["time"] = sc.curr_time.replace(hour=int(wake_hour) % 24, minute=0).strftime("%-I:%M %p, %A %B %-d")
        self._moment("morning", persona, s, self.MORNING_STEPS)
        today = goals + plans()[before:][-2:]
        sc.daily_plan_req = base + (f" Your own plan for today: {'; '.join(today)}." if today else "")
