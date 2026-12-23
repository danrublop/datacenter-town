"""Connects each resident's v2 mind (mind/) to the running sim.

Only on maps that ship a rules.txt (the Stony Brook town); the old map runs as before.

  - Every step, each resident's prompt identity (scratch.get_str_iss) gets a short
    "inner life" note from their mind: their own words, where they stand on the
    datacenter and why, and what they expect it to cause.
  - After each conversation, every resident in it reviews it privately with its own
    model (SELF_REVIEW): what it took in or dismissed (quoting what was said), which of its
    reasons now count more or less, any cause it now believes, who it trusts more or less,
    what it said, and how it feels it stands, each with its own reason. The governor applies
    that as given (mind/governor.py self_review); the resident is in control of its own
    beliefs, and its stance is computed from them.
  - Minds are saved with the sim (<sim>/minds/<name>/) and every change is logged
    with its cause (<sim>/minds/<name>/mind_log.jsonl); stances go to
    <sim>/minds/stances.jsonl after each conversation.
"""
import difflib
import functools
import itertools
import json
import os
import re
from collections import Counter
from datetime import datetime, timedelta

from mind.causal import OUTCOMES, ROOT, expected_impact
from mind.engine import gamma
from mind.desk import Desk, strip_thinking, talks_to
from mind.folder import MindFolder, who_lines
from mind.graph import REASON_AT, SOURCE, MemoryGraph, grounded
from mind.governor import Governor, full_name, lines_of, quoted, stance_word
from mind.layers import SEED, SELF, TOPICS, Persona
from mind.recall import QUERY, cosine, search
from mind import emotion, turn, v2
from mind.engine import STEP_NAMES
from sim_logging import get_logger

HERE = os.path.dirname(os.path.abspath(__file__))
SEED_DIR = os.path.join(HERE, "mind", "personas")
# everyone in the town, for the grounding check (a summary naming a resident its memories never mention)
TOWN = sorted(d for d in os.listdir(SEED_DIR) if os.path.isdir(os.path.join(SEED_DIR, d))) if os.path.isdir(SEED_DIR) else []

SELF_REVIEW = """{note}

Your reasons that bear on this conversation, numbered, with how much each counts for you (0 to 1):
{reasons}
What you believe causes what:
{causes}
How much you trust them (0 to 1): {trust}

You, {name}, just talked with {others}.{thoughts}
The conversation:
{transcript}

Go over it privately and honestly, as yourself. Nobody else will ever see this.
You do not have to be persuaded, and you do not have to be fair or polite here.
Change a belief only if you really would. What you said yourself is not evidence for you; count only
what the other person said, and only as far as you believe it.

Answer with JSON only, in this shape (fill in each <...>):
{{"thoughts": "<what you honestly make of the talk, in your own words>",
 "heard": [{{"speaker": "<who said it>", "claim": "<their point, in a few words>", "topic": "<one of the topics>",
            "side": "<for or against>", "convinced": <0 to 1>, "line": "<their words that made the point, copied from the conversation>",
            "why": "<why it does or doesn't count for you>"}}],
 "my_reasons": [{{"number": <a reason's number>, "counts": <0 to 1>, "why": "<why>"}}],
 "causes": [{{"from": "<X>", "to": "<Y>", "effect": "<more or less>", "sure": <0 to 1>, "why": "<why>"}}],
 "trust": [{{"name": "<their name>", "trust": <0 to 1>, "why": "<why>"}}],
 "i_said": ["<a position you took>"],
 "stance": "<how you feel you stand: strongly against, against, leaning against, undecided, leaning for, for, strongly for>",
 "why": "<why you stand there>"}}
"side" is "for" or "against" the datacenter. "convinced" is 0 to 1: how much their point now counts
for you. 0 means it doesn't count for you at all. Any number above 0, even 0.1, moves you a little toward
their side, so if you reject a point, give it 0. List every point they made, the ones you reject too (at 0):
you remember what was said even when it didn't move you. Each needs "line": what they actually said,
copied from the conversation; use an empty list only if they made no point at all. "effect" is "more" if more of the first means more of the second, "less"
if it means less. topic is one of {topics}. List only reasons, causes and trust that actually changed;
use empty lists if nothing did.
In causes, X and Y must be copied from: {nodes}"""

# MIND_PROMPTS=v2 (mind/v2.py): the review in two calls, both the resident's own model. First it reads the talk and
# lists the points made (thinking off); then it judges only those points, as claims, not the lines that carried them
# (reasons in a line raise conformity, Herd 2025), in words that code turns into numbers (v2.LEVELS).
POINTS_V2 = """## The conversation
{transcript}

## Your task
Go through what {others} said. For each point they made, copy their words, then write the point in a few words, its
topic, and whether it is for or against the datacenter. Then write each position you took yourself, in a few words."""

REVIEW_V2 = """{begin}

## Your reasons now
{reasons}

## What you believe causes what
{causes}

## How much you trust them
{trust}
{thoughts}
## The points {others} put to you
{claims}

## Your task
Think the talk over privately and honestly, as yourself; nobody else will see this.
For each point above, copy the point, say in your own words why it does or doesn't count for you, then say how much it
counts for you now.
Then list only what changed: a reason that counts more or less for you now, a cause you now see differently, how much
you trust {others}.
Last, say where you feel you stand now, and why."""


CHARS_PER_TOKEN = 4.37   # measured on this sim's prompts with Qwen3's tokenizer
EVENT_AT = 0.72          # an observed event this close to a reason or stake is remembered (v5 run: routine ~0.63, datacenter ~0.74+)
SAME_LINE = 0.8          # difflib ratio at which an inner draft counts as a line already said in this talk
MAX_LINE = 400           # characters: a spoken line longer than this is a speech (a 6,000-character one was said whole)
SAME_IDEA = 0.9          # ponytail: nomic cosine for the same point reworded; refit on runs
CORE_REASONS = 5         # the strongest reasons, always in the review (with the seeds)
NEAR_REASONS = 8         # at most this many more, the ones closest to what was said
PARTNER_REASONS = 8      # the newest reasons heard from the people in the talk; older ones by closeness, as the rest
NEWS_SHOWN = 5           # newest news items in the mind note (it is in every GA prompt)


def size(text):
    """A prompt's size, for the logs."""
    return {"chars": len(text), "tokens": round(len(text) / CHARS_PER_TOKEN)}


def _fit(text, tokens, what):
    """MIND_PROMPTS=v2: hold a prompt section to its token budget, cutting at line breaks and saying so."""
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


TEXT, LEVEL = {"type": "string"}, _one_of(v2.LEVELS)


class MindBridge:
    def __init__(self, names, sim_folder, facts="", embed=None):
        self.facts = facts   # the map's facts.txt: what is actually known, so guesses aren't taken as fact
        # the sim's embedding model: finds the reasons a conversation touched (review_prompt); None shows the core only
        self.embed = functools.lru_cache(4096)(embed) if embed else None
        self.folder = os.path.join(sim_folder, "minds")
        self.govs = {}
        for name in names:
            saved, seed = os.path.join(self.folder, name), os.path.join(SEED_DIR, name)
            src = saved if os.path.exists(os.path.join(saved, "identity.json")) else seed
            if os.path.exists(os.path.join(src, "identity.json")):
                self.govs[name] = Governor(Persona.load(src))
        self.graphs = {n: MemoryGraph.load(os.path.join(self.folder, n, "graph.jsonl")) for n in self.govs}
        self.seen = set()
        self.marks = {}   # resident -> the highest memory-stream node_count already ingested
        path = os.path.join(self.folder, "news.jsonl")   # town news each resident has read (add_news)
        self.news = [json.loads(l) for l in open(path)] if os.path.exists(path) else []

    def add_news(self, name, time, text):
        """A news item the resident just read (a DEV_NEWS whisper): from now on part of what it knows (note)."""
        row = {"name": name, "time": str(time), "text": text}
        self.news.append(row)
        os.makedirs(self.folder, exist_ok=True)
        with open(os.path.join(self.folder, "news.jsonl"), "a") as f:
            f.write(json.dumps(row) + "\n")

    def news_of(self, name, since=""):
        return [r for r in self.news if r["name"] == name and r["time"] > since]

    # --- what the resident's prompts see -----------------------------------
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
            # always here, never cued: stakes (like identity) are not in the retrieval competition
            lines.append("What's at stake for you: " + " ".join(st["text"] for st in p.identity.stakes))
        impact = expected_impact(p.causal, w.stakes_weight, p.disposition.values)
        top = sorted(impact.items(), key=lambda kv: -abs(kv[1][2]))[:3]
        if top:
            lines.append("What you expect it to do: " + "; ".join(
                f"{'raise' if e > 0 else 'lower'} {name_}"
                f"{' (which matters a lot to you)' if c > 0.6 else ''}" for name_, (e, c, _) in top if e))
        if self.facts:
            lines.append(self.facts)
        news = self.news_of(name)[-NEWS_SHOWN:]
        if news:   # what it has read since: claims made in public, not checked facts
            lines.append("Reported in the local paper since (claims made in public, not checked facts):\n" + "\n".join(
                f"- {r['time'][:10]}: {re.sub(r'^You read in the local paper[^:]*: ', '', r['text'])}" for r in news))
        return "\n".join(lines)

    def system(self, name):
        """MIND_PROMPTS=v2: the system message, identical on every call for one resident. Who it is in its own words
        (its survey answers, how it described itself, its stakes), what is known, the bias line and the closed world."""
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

    def begin(self, name):
        """MIND_PROMPTS=v2: where the resident begins, in words (no numbers): its stance, its main reasons, the news."""
        g = self.govs[name]
        p, w = g.p, g.p.weights
        lines = ["## Where you begin", f"On the proposed datacenter you {_lean(g.stance())}. This is where you begin."]
        reasons = [a for a in sorted(p.arguments, key=lambda a: -abs(a.strength * gamma(a, w))) if a.source_role != SELF][:3]
        if reasons:
            lines.append("Your main reasons: " + "; ".join(
                f"{a.claim.rstrip('.')} ({'for' if a.polarity > 0 else 'against'} it"
                f"{'' if a.source_person in (None, name) else f', heard from {a.source_person}'})" for a in reasons))
        news = self.news_of(name)[-NEWS_SHOWN:]
        if news:
            lines.append("Reported in the local paper since (claims made in public, not checked facts):\n" + "\n".join(
                f"- {r['time'][:10]}: {re.sub(r'^You read in the local paper[^:]*: ', '', r['text'])}" for r in news))
        return "\n".join(lines)

    def refresh_notes(self, personas):
        for name, persona in personas.items():
            persona.scratch.mind_note = self.note(name)

    # --- conversations -----------------------------------------------------
    def nodes(self):
        return sorted({ROOT, *OUTCOMES, *(n for g in self.govs.values() for l in g.p.causal.links.values()
                                          for n in (l.src, l.dst))})

    def review_reasons(self, name, others, said, counts=True):
        """The reasons a review shows: the core (seeds and the CORE_REASONS strongest), the ones heard from
        these people, and up to NEAR_REASONS more that are close to what they said (`said`); the rest as a
        count by topic. Numbers are places in the resident's reason list, so my_reasons maps back."""
        args, shown = self._shown(name, others, said)
        lines = [f"{i}. {a.claim.rstrip('.')} ({'for' if a.polarity > 0 else 'against'}"
                 f"{f', counts {a.strength:.2f}' if counts else ''}"
                 f"{'' if a.source_person in (None, name) else ', from ' + a.source_person})"
                 for i, a in args if i in shown]
        rest = {}
        for i, a in args:
            if i not in shown:
                rest[a.topic] = rest.get(a.topic, 0) + 1
        if rest:
            lines.append("Other reasons you hold, not about this talk (their numbers stay the same): "
                         + ", ".join(f"{t} {n}" for t, n in sorted(rest.items(), key=lambda kv: -kv[1])))
        return "\n".join(lines) or "(none yet)"

    def _shown(self, name, others, said):
        """(numbered reasons, the numbers a review shows): see review_reasons."""
        p = self.govs[name].p
        args = list(enumerate(p.arguments, 1))
        strong = sorted((ia for ia in args if ia[1].source_role != SELF),
                        key=lambda ia: -abs(ia[1].strength * gamma(ia[1], p.weights)))
        # seeds, and the newest PARTNER_REASONS heard from these people (every one: 268 lines by day 90)
        theirs = [i for i, a in args if a.source_person in others]
        shown = {i for i, a in args if a.source_role == SEED} | set(theirs[-PARTNER_REASONS:])
        shown |= {i for i, _ in strong[:CORE_REASONS]}
        if self.embed and said.strip():
            # ponytail: the query is the last ~1500 characters they said; the embedding model's window is small
            g = self.graphs.get(name)
            vec = lambda a: ((g.nodes.get(f"reason:{a.claim.strip().lower()}") or {}).get("vec") if g else None) \
                or self.embed(a.claim)
            try:
                q = self.embed(QUERY + said[-1500:])
                near = sorted(((cosine(q, vec(a)), i) for i, a in args if i not in shown), reverse=True)
                shown |= {i for sim, i in near[:NEAR_REASONS] if sim >= REASON_AT}
            except Exception as e:   # embedding down: the core reasons only, and the review still runs
                self.govs[name]._log("prompt", "L5", "near reasons", None, None, ok=False, reason=repr(e)[:200])
        return args, shown

    def reason_labels(self, name, others, said, seed):
        """MIND_PROMPTS=v2: {label: reason number} for the reasons a review or ledger shows, shuffled by seed. A label is
        the reason's own words (and who it came from), never a number, so the answer names it by content."""
        args, shown = self._shown(name, others, said)
        label = lambda a: a.claim.rstrip(".") + ("" if a.source_person in (None, name) else f" (from {a.source_person})")
        return dict(v2.shuffled([(label(a), i) for i, a in args if i in shown], seed))

    def review_prompt(self, name, others, transcript, thoughts=()):
        p = self.govs[name].p
        said = "\n".join(l.split(": ", 1)[-1] for l in transcript.splitlines() if not l.startswith(name + ":"))
        reasons = self.review_reasons(name, others, said)
        causes = "\n".join(f"- more {l.src} means {'more' if l.sign > 0 else 'less'} {l.dst} (sure {l.confidence:.2f})"
                           for l in p.causal.links.values()) or "(none)"
        trust = ", ".join(f"{o} {p.relations.people.get(o, {}).get('trust', 0.5):.2f}" for o in others)
        thought = ("\nWhat you privately thought during it:\n" + "\n".join(f"- {t}" for t in thoughts)) if thoughts else ""
        return SELF_REVIEW.format(note=self.note(name), reasons=reasons, causes=causes, trust=trust, name=name,
                                  others=" and ".join(others), thoughts=thought, transcript=transcript,
                                  topics=", ".join(TOPICS), nodes=", ".join(self.nodes()))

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
        transcript = "\n".join(f"{u[0]}: {u[1]}" for u in conv.get("utterances") or [] if len(u) >= 2)
        heard_lines = {}
        for u in conv.get("utterances") or []:
            if len(u) >= 2:
                heard_lines.setdefault(u[0], []).append(u[1])
        if not transcript:
            return {}
        mem, stamp, nodes = f"conversation@{conv.get('time')}", conv.get("time") or str(now), self.nodes()
        prompts = {} if v2.ON else {
            n: self.review_prompt(n, [o for o in speakers if o != n], transcript, (thoughts or {}).get(n, ()))
            for n in speakers}   # all built first, so nobody's review sees another's
        reviews = {}
        for name in speakers:
            g = self.govs[name]
            g.now = stamp
            if v2.ON:   # each prompt reads only this resident's own mind, so building it now sees no one else's review
                reviews[name], raw = self.review_v2(name, [o for o in speakers if o != name], conv.get("utterances") or [],
                                                    heard_lines, (thoughts or {}).get(name, ()), ask, stamp, mem)
            else:
                g._log("prompt", "L5", "review", None, size(prompts[name]), [mem])
            hook = getattr(self, "hook", None)
            uptake = (hook.uptakes(name, [o for o in speakers if o != name], now)
                      if hook and hook.emotion_on and isinstance(now, datetime) else None)
            if not v2.ON:
                raw = ask(name, prompts[name])
                reviews[name] = self.parse(raw)
            if not reviews[name] and not v2.ON:   # unreadable JSON: asked once more before the talk counts for nothing
                raw = ask(name, prompts[name])
                reviews[name] = self.parse(raw)
            if not reviews[name]:
                g._log("review", "L3", "unreadable", None, (raw or "")[:800], [mem], ok=False,
                       reason="no JSON object in the answer")
            g.self_review(reviews[name], nodes, [mem], heard_lines, uptake)
            if hook:
                hook.after_review(name, [o for o in speakers if o != name], g, [mem], now)
            self.remember_told(name, reviews[name], heard_lines, now)
        self.log_stances(stamp, conv)
        return reviews

    def ego(self, name, utterances):
        """MIND_PROMPTS=v2: a transcript with the resident's own lines as "Me:" (never the other in the user role)."""
        return "\n".join(f"{'Me' if u[0] == name else u[0]}: {u[1]}" for u in utterances if len(u) >= 2)

    def review_v2(self, name, others, utterances, heard_lines, thoughts, ask, stamp, mem):
        """MIND_PROMPTS=v2: (the review in v1's shape for Governor.self_review, the raw judgement). Two calls of the
        resident's own model: the points the others made, each quoted (thinking off); then its judgement of each point
        and of what changed, in words (thinking on). Points and reasons are shuffled with a logged seed."""
        g, sys, seed = self.govs[name], self.system(name), f"{name}|{stamp}|review"
        found = POINTS_V2.format(transcript=self.ego(name, utterances), others=" and ".join(others))
        a = self.parse(ask(name, sys + found, think=False, max_tokens=600, format=_schema({
            "points": _list(_schema({"speaker": _one_of(others), "line": TEXT, "point": TEXT, "topic": _one_of(TOPICS),
                                     "side": _one_of(("for", "against"))}), 6),
            "i_said": _list(TEXT, 3)})))
        points, seen = [], set()
        for x in a.get("points") if isinstance(a.get("points"), list) else []:
            who = full_name(heard_lines, x.get("speaker"), name) if isinstance(x, dict) else None
            claim = str(x.get("point") or "").strip()[:200] if who else ""
            if claim and claim.lower() not in seen and quoted(x.get("line"), lines_of(heard_lines, who, name)):
                seen.add(claim.lower())
                points.append(dict(x, speaker=who, point=claim))
        points = v2.shuffled(points, seed)
        p, nodes = g.p, self.nodes()
        labels = self.reason_labels(name, others, " ".join(u for w, ls in heard_lines.items() if w != name for u in ls), seed)
        trust = lambda o: p.relations.people.get(o, {}).get("trust", 0.5)
        prompt = sys + REVIEW_V2.format(
            begin=self.begin(name), others=" and ".join(others),
            reasons="\n".join(f"- {l}: counts {v2.level_word(p.arguments[i - 1].strength)} for you"
                              for l, i in labels.items()) or "(none yet)",
            causes="\n".join(f"- more {l.src} means {'more' if l.sign > 0 else 'less'} {l.dst}; how sure you are: "
                             f"{v2.level_word(l.confidence)}" for l in p.causal.links.values()) or "(none)",
            trust="\n".join(f"- {o}: {v2.level_word(trust(o))}" for o in others),
            thoughts="\n## What you thought during the talk\n" + "".join(f"- {t}\n" for t in thoughts) if thoughts else "",
            claims="\n".join(f"- {x['point']}" for x in points) or "(none)")
        schema = _schema({
            "thoughts": TEXT,
            "heard": _list(_schema({"point": _one_of(x["point"] for x in points), "why": TEXT, "counts": LEVEL}),
                           len(points), len(points)),
            "my_reasons": _list(_schema({"reason": _one_of(labels), "why": TEXT, "counts": LEVEL}), 3),
            "causes": _list(_schema({"from": _one_of(nodes), "to": _one_of(nodes), "effect": _one_of(("more", "less")),
                                     "why": TEXT, "sure": LEVEL}), 2),
            "trust": _list(_schema({"name": _one_of(others), "why": TEXT, "trust": LEVEL}), len(others)),
            "stance": _one_of(STEP_NAMES), "why": TEXT})
        g._log("prompt", "L5", "review", None, {"points": size(sys + found), **size(prompt), "seed": seed}, [mem])
        raw = ask(name, prompt, think=True, max_tokens=700, format=schema)
        r = self.parse(raw)
        if not r:   # unreadable JSON: asked once more before the talk counts for nothing
            raw = ask(name, prompt, think=True, max_tokens=700, format=schema)
            r = self.parse(raw)
        return (self.from_words(name, r, points, labels, a.get("i_said")) if r else {}), raw

    def from_words(self, name, r, points, labels, i_said=()):
        """MIND_PROMPTS=v2: a review in words -> v1's shape, numbers from v2.LEVELS, so Governor.self_review and the
        stance math are unchanged. A level answered back as the word its value is shown as is no change."""
        p, L, word = self.govs[name].p, v2.LEVELS, v2.level_word
        listed = lambda k: [x for x in r.get(k) if isinstance(x, dict)] if isinstance(r.get(k), list) else []
        by_point, heard = {x["point"]: x for x in points}, {}
        for h in listed("heard"):
            x = by_point.get(h.get("point"))
            if x and h.get("counts") in L and x["point"] not in heard:
                heard[x["point"]] = {"speaker": x["speaker"], "claim": x["point"], "topic": x.get("topic"),
                                     "side": x.get("side"), "line": x.get("line"), "convinced": L[h["counts"]],
                                     "why": h.get("why", "")}
        mine = [{"number": labels[m["reason"]], "counts": L[m["counts"]], "why": m.get("why", "")}
                for m in listed("my_reasons") if m.get("reason") in labels and m.get("counts") in L
                and m["counts"] != word(p.arguments[labels[m["reason"]] - 1].strength)]
        trust = [{"name": t["name"], "trust": L[t["trust"]], "why": t.get("why", "")} for t in listed("trust")
                 if t.get("trust") in L and t["trust"] != word(p.relations.people.get(t.get("name"), {}).get("trust", 0.5))]
        causes = []
        for c in listed("causes"):
            old = p.causal.links.get((c.get("from"), c.get("to")))
            if c.get("sure") in L and not (old and old.sign == {"more": 1, "less": -1}.get(c.get("effect"))
                                           and word(old.confidence) == c["sure"]):
                causes.append(dict(c, sure=L[c["sure"]]))
        return {"thoughts": r.get("thoughts"), "heard": list(heard.values()), "my_reasons": mine, "causes": causes,
                "trust": trust, "i_said": [x for x in (i_said or []) if isinstance(x, str)], "stance": r.get("stance"),
                "why": r.get("why", "")}

    def remember_told(self, name, review, heard_lines, now):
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
            g.add_memory(f"told:{now}:{who}:{i}", text, self.embed(text), now, 6, [who], (), "told")
        others = [o for o in heard_lines if o != name]
        for i, x in enumerate(review.get("i_said") or []):   # its own positions, so it remembers what it told them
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
        if end < start:   # cut off before any object closed
            return MindBridge._closed(text[start:])
        try:   # the first whole object: Qwen sometimes adds a stray "}" after it (2 of 8 reviews were lost)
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
        try:   # drop the half-written last value, then close what's open
            return json.loads(text[:cut[0]] + "".join(reversed(cut[1])))
        except ValueError:
            return {}

    # --- memory graph (mind/graph.py) --------------------------------------
    def ingest(self, personas, embed):
        """Each step: new reasons and causes, and new memories from each resident's stream, into its graph."""
        people = sorted(personas)
        for name, g in self.graphs.items():
            persona = personas.get(name)
            if persona is None:
                continue
            g.sync_mind(self.govs[name], embed)
            am, last = persona.a_mem, self.marks.get(name, 0)
            # the stream puts new nodes first, numbered in order: only those past the mark (a resume reads all once)
            new = [n for seq in (am.seq_event, am.seq_thought, am.seq_chat)
                   for n in itertools.takewhile(lambda n: n.node_count > last, seq)]
            self.marks[name] = max([last] + [n.node_count for n in new])
            for n in sorted(new, key=lambda n: n.created):
                if n.node_id in g.nodes or n.description.startswith(f"This is {name}'s plan for"):   # plans: in scratch
                    continue
                # GA's notes on a talk ("For Tom's planning: …", "Tom found … interesting") restate the whole
                # debate, so they matched every line and filled 82% of Tom's slots; GA keeps them for its plans
                text = n.description.replace(f"{name} {name} ", f"{name} ")   # GA's doubled name in chat thoughts
                if text.startswith((f"For {name}'s planning", f"{name} found ", f"{name} might have found ")):
                    continue
                if n.type == "event" and (":" in (getattr(n, "subject", "") or "")   # an object's state ("bed is being used")
                                          or " is conversing about " in n.description   # the chat itself is a memory
                                          or getattr(n, "subject", None) == name):   # its own doings ("Tom is jotting notes")
                    continue
                if text.startswith("conversing about "):   # GA's talk summary, said as a memory of the talk
                    text = "A talk I had: " + text[len("conversing about "):]
                # embedded from its own text: GA keys an event's vector by the words in its parentheses and reuses
                # it across actions (perceive.py), so a third of one resident's memories carried another's vector
                vec = embed(text)
                # ponytail: GA's events are mostly its perception log ("Maya is going to bed"), ~65% of the graph; one
                # is kept only if it bears on a reason or stake (the datacenter, or what's at stake for the resident)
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

    # --- saving ------------------------------------------------------------
    def log_stances(self, stamp, conv=None):
        os.makedirs(self.folder, exist_ok=True)
        row = {"time": stamp, "after": conv.get("speakers") if conv else None,
               "stance": {n: round(g.stance(), 4) for n, g in self.govs.items()},
               "reading": {n: g.reading() for n, g in self.govs.items()}}   # distributions (engine.reading)
        if v2.ON:
            row["mv"] = v2.MV
        with open(os.path.join(self.folder, "stances.jsonl"), "a") as f:
            f.write(json.dumps(row) + "\n")

    def save(self):
        if getattr(self, "hook", None):   # what resuming needs from the turns (DeskHook.save_state)
            self.hook.save_state()
        for name, g in self.govs.items():
            d = os.path.join(self.folder, name)
            g.p.save(d)
            self.graphs[name].save(os.path.join(d, "graph.jsonl"))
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


# --- the desk at moments that matter (stage 2) -----------------------------------------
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

    DECLINE_COOLDOWN = 180  # steps (30 game-minutes) before it reconsiders talking to the same person (at 10, 11 of 15 asks were "no")
    TURN_MEMORIES = 5       # retrieved memories a turn prompt carries, most relevant first (the rest as pointers)
    SHOWN = 3               # memories an inner `open` or `search` brings back (the rest stay reachable)
    SAME_AT = 0.92          # a memory this like one already in the turn prompt is left out (it adds nothing)
    MORNING_STEPS = 8   # planning a day takes more thought than deciding whether to say hello
    # MIND_PROMPTS=v2: the turn prompt's section budgets, in tokens (reports/Prompt and context engineering for Qwen3 residents.md)
    TURN_BUDGETS = {"begin": 200, "memories": 300, "already": 60, "conversation": 500}
    TURN_MAX = 3000         # the whole prompt; the system block is never cut (llm/client.py then fails on overflow)
    TURN_RULES = """## Your turn
Say your next line to {other}, the way you would say it. One to three sentences.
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
        # emotion_on: the switch for mind/emotion.py, OFF by default (the sim: `emotion = True` in utils.py; stability:
        # --emotion). Off, every turn is calm: nothing scored, no felt line, no narrowing; the turn is as before step 6.
        self.emotion_on = emotion_on
        # ponytail: the same cues and claims come back every moment; cache by text, bounded
        self.bridge, self.ask, self.embed, self.ask_fast = bridge, ask, functools.lru_cache(4096)(embed), ask_fast
        self.turn_counts = [0, 0]   # inner steps taken in conversation turns, and how many were valid commands
        self.shown = {}   # resident -> ids its current turn prompt already shows (turn_memories), not offered again
        self.said = {}    # resident -> the line its inner loop chose to say, taken by the turn instead of a second call
        # emotion.py: who scores each line said (STAND-IN until a real classifier is plugged in), and each
        # resident's last arousal, when and its half-life, so it carries over and decays between conversations;
        # angry_at: (resident, speaker) -> the same, while angry at that speaker (see uptake)
        self.score, self.felt, self.angry_at = functools.lru_cache(4096)(score or emotion.stand_in_score), {}, {}
        # this talk, until after_review: (resident, speaker) uncivil to it / spoke civilly to one of its stakes;
        # (resident, stake topic) it grew afraid about
        self.uncivil, self.heard_by, self.anxious = set(), set(), set()
        self.dropped = {}   # (resident, speaker) -> the day trust last fell for incivility: at most once a day
        bridge.hook = self   # MindBridge.save saves what resuming needs from here
        self.load_state()

    def save_state(self):
        """Each resident's carried-over arousal and the inner-step counts, so a resumed run goes on from them."""
        os.makedirs(self.bridge.folder, exist_ok=True)
        with open(os.path.join(self.bridge.folder, "desk_state.json"), "w") as f:
            json.dump({"turn_counts": self.turn_counts,
                       "felt": {n: [v[0], str(v[1]), *v[2:]] for n, v in self.felt.items()}}, f)

    def load_state(self):
        path = os.path.join(self.bridge.folder, "desk_state.json")
        if os.path.exists(path):
            state = json.load(open(path))
            self.turn_counts = state["turn_counts"]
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
        g, d = self.bridge.govs[name], os.path.join(self.bridge.folder, name)
        past = os.path.join(d, "mind_log.jsonl")
        rows = [json.loads(l) for l in open(past)] if os.path.exists(past) else []
        return MindFolder(os.path.join(d, "notes"), g, rows)

    def _desk(self, name, persona):
        return Desk(self._folder(name), memories_of(persona), self.embed, graph=self.bridge.graphs.get(name))

    maze = None   # reverie.py sets it, so "where you are" is the tile you stand on

    def _situation(self, persona, event, people=(), sees=()):
        addr = (persona.scratch.act_address or "").split(":")   # where it's heading / what it's doing
        tile = getattr(persona.scratch, "curr_tile", None)
        if self.maze is not None and tile:
            at = self.maze.access_tile(tile)
            addr = [at.get("world", ""), at.get("sector", ""), at.get("arena", "")]
        place = ", ".join(x for x in addr[1:3] if x) or "somewhere in town"
        now = persona.scratch.curr_time
        tree = getattr(getattr(persona, "s_mem", None), "tree", None) or {}
        world = (getattr(persona.scratch, "living_area", "") or "").split(":")[0]
        hours = {n: p.get("hours") for n, p in self.places(world).items()}
        places = sorted(next(iter(tree.values()), {}))   # the places it knows of, for "go"
        shown = [f"{n} (open {hours[n]})" if hours.get(n) not in (None, "always") else n for n in places]
        return {"now": now, "time": now.strftime("%-I:%M %p, %A %B %-d"), "place": place,
                "sees": list(sees) or list(people), "people": list(people), "event": event, "places": places,
                "places_shown": shown, "sector": addr[1] if len(addr) > 1 else None,
                **({"name": persona.scratch.name, "so_far": self.so_far(persona.scratch.name, now),
                   "system": self.bridge.system(persona.scratch.name)} if v2.ON else {})}

    def so_far(self, name, now):
        """MIND_PROMPTS=v2: one line on the desk page of what the resident has done today, read off its own logs."""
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

    def _moment(self, kind, persona, s, max_inner=None, fast=False):
        name = persona.scratch.name
        if name not in self.bridge.govs:
            return None
        if fast and self.ask_fast:   # every call quick, thinking off
            out = self._desk(name, persona).moment(self.ask_fast, s, None, max_inner)
            for row in out["trace"]:
                row["think"] = False
        else:
            out = self._desk(name, persona).moment(self.ask, s, self.ask_fast, max_inner)
        g = self.bridge.graphs.get(name)
        for k, row in enumerate(out["trace"]):   # what it chose to write down becomes a memory it can recall
            text = {"reflect": row["arg"], "plan": f"I plan to {row['arg'][:1].lower()}{row['arg'][1:]}",
                    "write": row["arg"].split(":", 1)[-1]}.get(row["verb"], "").strip()
            if g is not None and text and not row.get("rejected") and not str(row.get("result", "")).startswith("Couldn't"):
                g.add_memory(f"note:{s['now']}:{k}", text, self.embed(text), s["now"], 5, [], (), "inferred")
        verb, arg = out["action"]
        if verb == "go":   # plan.py walks it there (_go_react)
            persona.scratch.desk_go = next((p for p in s["places"] if p.lower() == arg.strip(" .").lower()), None)
        os.makedirs(os.path.join(self.bridge.folder, name), exist_ok=True)
        with open(os.path.join(self.bridge.folder, name, "desk.jsonl"), "a") as f:
            f.write(json.dumps({"t": str(s["now"]), "kind": kind, "event": s["event"], "action": out["action"],
                                "trace": out["trace"]}, default=str) + "\n")
        return out

    # --- cues and choices inside a conversation turn (mind/turn.py, mind/emotion.py) ----
    def turn_prompt(self, persona, other, curr_chat, retrieved, leaving=False):
        """MIND_PROMPTS=v2: the turn prompt for one resident: the stable system identity (bridge.system), then
        where you begin, now, labelled memories, points already made, the talk with own lines as "Me:", and the
        task and output format last. Each section is held to a token budget; the system block is never cut."""
        name, s = persona.scratch.name, persona.scratch
        tile = getattr(s, "curr_tile", None)
        at = self.maze.access_tile(tile) if self.maze is not None and tile else {}
        place = ", ".join(x for x in (at.get("sector"), at.get("arena")) if x) or "town"
        now = (f"You are at {place}. It is {s.curr_time.strftime('%-I:%M %p')}. You were "
               f"{s.act_description or 'going about your day'} when you and {other} got talking.")
        if leaving:
            now += f" {other} is leaving now: this is your last line before they go."
        begin = _fit(self.bridge.begin(name), self.TURN_BUDGETS["begin"], "begin")
        memories = _fit(self.turn_memories(persona, retrieved, other, curr_chat).strip(),
                        self.TURN_BUDGETS["memories"], "memories")
        a_mem = getattr(persona, "a_mem", None)
        last = next((c for c in a_mem.seq_chat if c.object == other), None) if a_mem else None
        mine = [u for a, u in (last.filling if last else []) if a == name and isinstance(u, str)][-3:]
        already = _fit("\n".join(f"- {u[:160]}" for u in mine), self.TURN_BUDGETS["already"], "already")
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
        parts += [self.TURN_RULES.format(other=other), self.TURN_FORMAT.format(name=name)]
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
        else:   # emotion off (the default): every turn is calm and nothing is scored
            b, felt = emotion.budget(0.0), {"emotion": False}
        stake = felt.get("stake", "")
        if b["felt"]:
            prompt = turn.insert(prompt, b["felt"])
        act, via = g.activate(vec)
        top = max((a for nid, a in act.items() if g.nodes[nid]["kind"] == "memory"), default=0.0)
        row = {"t": str(now), "with": other, "heard": heard, **felt, "budget": b, "top": round(top, 4),
               "fired": top >= turn.CUE_AT}
        tied = g.stake_linked() if b["stake_first"] else set()
        shown = self.shown.get(name, set())   # already in the turn prompt (turn_memories): opening adds nothing
        # nor what turn_memories leaves out as there in another form: gists of talks, its reflections on them
        skip = lambda i: i in shown or g.nodes[i].get("reflects_on") == other or (
            g.nodes[i].get("source") == "told" and not i.startswith(("told:", "said:")))
        # filtered before the cut to max_cues (cut first, the 3 left were all in the prompt already: 21 of 41 turns
        # offered nothing); offered down to OFFER_AT, since one hop spreads ~0.1 (fan ~10)
        # ...but only when the line heard is close to something remembered at all. ponytail: no embedding cut separates
        # small talk from datacenter lines (weather 0.67 vs grid 0.62, Dec 21 scenarios); the resident chooses to ignore
        ptrs = turn.pointers(g, {i: a for i, a in act.items() if not skip(i)}, b["max_cues"], tied,
                             at=turn.OFFER_AT) if top >= turn.POINTER_AT else []
        if b["stake_only"]:
            ptrs = [p for p in ptrs if tied.intersection(p["ids"])]
        ptrs = [turn.relabel(g, p) for p in ptrs]
        seed = f"{name}|{now}|turn|{len(curr_chat)}"
        if v2.ON and ptrs:   # MIND_PROMPTS=v2: offered in an order fixed by a logged seed, not always the hottest first
            ptrs = v2.shuffled(ptrs, seed)
        if ptrs:
            cues = turn.cue_line(ptrs) + "\nYour notes: " + ", ".join(self._folder(name).files())
            out = turn.inner_loop(self.ask_fast or self.ask, prompt[:prompt.rfind("Output format:")], cues,
                                  # ponytail: fear's search "aimed at the threat" = the stake (or the line
                                  # heard) added to its words, a nudge not a filter
                                  lambda verb, arg: self._turn_do(persona, other, g, ptrs, via, verb,
                                      f"{arg} {stake or heard}" if verb == "search" and b["search"] == "stake" else arg),
                                  b["max_inner"] if max_inner is None else max_inner, name,
                                  turn.INNER if b["search"] else tuple(v for v in turn.INNER if v != "search"))
            # a draft that copies a line already said, in this talk or the last, is dropped and the turn prompt
            # writes the line (Qwen copied Maya's own line 3 times in one talk); dropped from that prompt too, or
            # "was about to say" is copied instead. autojunk off: on lines of 200+ characters it scored a copy 0.06
            a_mem = getattr(persona, "a_mem", None)
            last = next((c for c in a_mem.seq_chat if c.object == other), None) if a_mem else None
            before = [u for _, u in curr_chat] + [u for _, u in (last.filling if last else []) if isinstance(u, str)]
            # nor a memory it just opened, recited (Tom said his reflection's first line twice)
            before += [l.lstrip("- ") for _, result in out["done"] for l in result.splitlines() if l.strip()]
            # nor a memory only offered (Tom said "I told Maya Okonkwo: Worried? ..." off a cue's label)
            shown = [g.nodes[i]["text"] for p in ptrs for i in p["ids"] if i in g.nodes] + [p["label"] for p in ptrs]
            before += shown + [t.split(": ", 1)[1] for t in shown if t.startswith("I told ") and ": " in t]
            if out.get("draft") and any(difflib.SequenceMatcher(None, out["draft"].lower(), u.lower(),
                                                                autojunk=False).ratio() > SAME_LINE for u in before):
                out = dict(out, draft=None, copied=True)
            # a placeholder ("<what you'll say>") or a speech is not a line: the turn prompt writes it
            if out.get("draft") and (re.fullmatch(r"\s*<[^>]*>\s*", out["draft"]) or len(out["draft"]) > MAX_LINE):
                out = dict(out, draft=None, copied=True)
            # the same point in new words (Maya: "my startup dies" 4 times in one talk): one nudge to move on
            mine = [u for s, u in curr_chat if s == name]
            if out.get("draft") and mine and self.embed:
                d = self.embed(out["draft"])
                again = max(mine, key=lambda u: cosine(d, self.embed(u)))
                if cosine(d, self.embed(again)) >= SAME_IDEA:
                    out = dict(out, draft=None, copied=True)
                    prompt = turn.insert(prompt, f'{name} has already made this point: "{again}". Say something new, '
                                                 f"or leave.")
            prompt = turn.final_prompt(prompt, cues, out, name)
            # the line it chose is the line (one call, not a second turn rewriting it); a bare leave still
            # goes to the turn prompt for its last words
            if out["draft"] and out["verb"] in ("say", "leave"):
                self.said[name] = {"utterance": out["draft"],   # leaving on a question isn't leaving
                                   "end": out["verb"] == "leave" and not out["draft"].rstrip().endswith("?")}
            valid = sum(r["valid"] for r in out["trace"])
            self.turn_counts[0] += len(out["trace"])
            self.turn_counts[1] += valid
            row.update(cues=[p["label"] for p in ptrs], trace=out["trace"], ended_with=out["verb"], copied=out.get("copied", False),
                       steps=len(out["trace"]), valid=valid, valid_rate_so_far=self.valid_rate(),
                       **({"seed": seed} if v2.ON else {}))
        row["prompt"] = size(prompt)
        os.makedirs(os.path.join(self.bridge.folder, name), exist_ok=True)
        with open(os.path.join(self.bridge.folder, name, "turns.jsonl"), "a") as f:
            f.write(json.dumps(row, default=str) + "\n")
        return prompt, None if b["think"] is True else b["think"]

    def _feel(self, name, other, curr_chat, heard, vec, now, g):
        """How stirred the line just heard leaves the resident (mind/emotion.py): (budget, what to log)."""
        reactivity = self.bridge.govs[name].p.weights.reactivity
        # others' lines only: its own heated line must not heat it (report section 5.3, self-feedback ratchet)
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
        if aimed:
            self.uncivil.add((name, other))
        elif stake and emotion.addressed(heard, name):
            # ponytail: "spoke to my stake, not at me" stands in for "acknowledged it"; a review judgement if too loose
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

    def after_review(self, name, others, gov, causes, now=None):
        """After the resident's own review of a talk, once per talk: trust down emotion.TRUST_NUDGE toward anyone
        who insulted or dismissed it (at most once per speaker a game day), up toward anyone who spoke civilly to
        one of its stakes."""
        day = str(now)[:10]
        for o in others:
            if (name, o) in self.uncivil and self.dropped.get((name, o)) != day:
                self.dropped[(name, o)] = day   # ponytail: not saved, so a resume mid-day may drop once more
                gov.adjust_trust(o, -1, emotion.TRUST_NUDGE, causes=causes,
                                 reason="angry or dismissive at me this talk (Mutz & Reeves 2005)")
            if (name, o) in self.heard_by:
                self.heard_by.discard((name, o))
                gov.adjust_trust(o, 1, emotion.TRUST_NUDGE, causes=causes,
                                 reason="spoke to what's at stake for me this talk (Kalla & Broockman 2020)")
        self.uncivil -= {(name, o) for o in others}
        self.anxious = {x for x in self.anxious if x[0] != name}

    def turn_memories(self, persona, retrieved, other=None, curr_chat=None):
        """What a turn prompt carries from memory: the newest reflection on the person it's talking to, then the
        TURN_MEMORIES its graph brings up most for the line just heard (or the person, to open): memories,
        reflections and topic summaries alike, by spreading activation. The rest as pointers under their topic
        names, reachable through cues and search. Without a graph, the original retrieval (_retrieved_memories)."""
        name = persona.scratch.name
        g = self.bridge.graphs.get(name)
        if g is None or self.embed is None or not other:
            return self._retrieved_memories(persona, retrieved)
        heard = next((b for a, b in reversed(curr_chat or []) if a != name), None)
        now = persona.scratch.curr_time
        act, _ = g.activate(self.embed(QUERY + (heard or f"{other}, and what we last talked about")))
        mine = self.latest_reflection(g, other)
        # the last talk with them is in the prompt word for word (run_gpt_prompt): its gist adds nothing
        last = next((c.node_id for c in persona.a_mem.seq_chat if c.object == other), None)
        # not what's already here in another form: the ledger (shown below), its reflections on them (the newest is
        # shown), and gists of talks with them (the last talk is shown); at most one thing they said before
        ranked = [i for i in g.rank(act, now) if i != last and not g.nodes[i].get("ledger_with")
                  and g.nodes[i].get("reflects_on") != other
                  and not (g.nodes[i].get("source") == "told" and not i.startswith(("told:", "said:")))]
        told_ = own = 0
        chosen, gists, kept = [mine["vec"]] if mine and mine.get("vec") else [], 0, []
        for i in ranked:   # most relevant first, but nothing that repeats what's already there (MMR-style)
            n = g.nodes[i]
            said_ = i.startswith("told:") and f":{other}:" in i
            mine_ = i.startswith("said:")   # its own past lines: 45 of 97 shown in a run, and copied back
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

    def _retrieved_memories(self, persona, retrieved):
        """The memories a turn prompt carries. converse.py retrieves up to 15 per focal point (45 in all, with
        repeats); the prompt gets the TURN_MEMORIES most relevant, each focal point's best in turn, and the rest
        as pointers: how many, under their topic names. They stay reachable through cues and search."""
        ranked, seen = [], set()
        for row in itertools.zip_longest(*retrieved.values()):
            for n in row:
                if n is not None and n.node_id not in seen:
                    seen.add(n.node_id)
                    ranked.append(n)
        out = "".join(f"- {n.description}\n" for n in ranked[:self.TURN_MEMORIES])
        rest = ranked[self.TURN_MEMORIES:]
        if rest:
            g = self.bridge.graphs.get(persona.scratch.name)
            homes = [g.cluster_of(n.node_id) for n in rest if g and n.node_id in g.nodes]
            names = Counter(g.nodes[c]["name"] for c in homes if c and g.nodes[c].get("name"))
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
            p = ptrs[int(arg) - 1] if 0 < int(arg) <= len(ptrs) else None   # turn.parse: open takes a number
            if p is None:
                raise ValueError(f"nothing numbered {arg or '?'} came to mind; open one of 1 to {len(ptrs)}")
            shown, more = p["ids"][:self.SHOWN], len(p["ids"]) - self.SHOWN
            for nid in shown:
                g.use(nid, p.get("path") or via.get(nid, ()), now)
            # what these link to, numbered to open next: following a thread is one step per link, and the inner-step
            # budget (emotion.budget) bounds it; nothing already offered comes back, so it can't go round in circles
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
            for m in hits:   # numbered, so it can open one and follow where it leads
                ptrs.append({"label": m["text"][:80], "ids": [m["id"]], "top": 0.0, "path": []})
            return "\n".join(f"[{len(ptrs) - len(hits) + k}. {m['text']}]" for k, m in enumerate(hits, 1)) \
                or "Nothing comes back."
        if verb == "read":   # its own notes mid-talk (on this person: people/<name>.md); a missing file names near ones
            return self._folder(persona.scratch.name).read(arg)[-1500:]
        if verb == "reflect":   # private, like the turn's own thought: it goes into the review afterwards
            if not hasattr(persona.scratch, "chat_thoughts"):
                persona.scratch.chat_thoughts = []
            persona.scratch.chat_thoughts.append((other, arg))
            return "(You think it over.)"
        if verb == "note":
            d = self._desk(persona.scratch.name, persona)
            return f"Written to {d.folder.write(f'diary/{now:%m-%d}.md', 'Note: ' + arg, f'{now:%H:%M}')}."
        raise ValueError(f"unknown command {verb}")

    def decide_talk(self, persona, target):
        """True if the resident, having thought it over, chooses to talk to `target`."""
        other = target.scratch.name
        doing = (target.scratch.act_description or "").replace("**", "").strip()
        s = self._situation(persona, "", people=[other])
        # A neutral page: what they're doing, not where they're headed (a named place reads as a
        # suggestion to go there), and no list of places; `go` still works if it wants to leave.
        for place in s["places"]:
            doing = re.sub(rf"\s*\b(at|to|in|into|toward|towards|from)\s+(the\s+)?{re.escape(place)}", "", doing, flags=re.I)
        doing = doing.strip(" ,;")
        s["event"], s["show_places"] = f"{other} is right here with you now{', ' + doing if doing else ''}.", False
        out = self._moment("meet", persona, s)
        if out is None:
            return None
        verb, arg = out["action"]
        talk = verb == "talk" and talks_to(arg, other)
        if not talk:   # decided against it: the original's countdown stops it asking again every step
            persona.scratch.chatting_with_buffer[other] = self.DECLINE_COOLDOWN
        return talk

    FREE = re.compile(r"\b(free time|spare time|relax\w*|leisure|take a break|taking a break|on (a|her|his) break"
                      r"|unwind\w*|stroll\w*|hang(ing)? out|wander\w*|walk(ing)? around)\b", re.I)
    FREE_EVERY_MIN = 60   # at most one free-time choice an hour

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
            max_inner=2, fast=True)

    REFLECT_PROMPT = """You are {name}. {who}
{day} is over. Today you talked with {other}.

What you made of {other} the last time you thought it over{when}:
{prev}

Things {other} said before that stuck with you:
{earlier}
{news}Still open between you and {other}:
{open}

Today's conversations with {other}:
{talks}
Think it over honestly, in your own words, as yourself. Whatever matters most to you about today: what was new,
whether anyone gave ground, what still bothers you, how you see {other} now, what you want to say or ask next
time. Build on what you thought before; don't just restate the argument, and don't follow a set pattern.
Write as yourself, with "I" and "me"; never call yourself {name}. Three to five sentences, nothing else."""
    # MIND_PROMPTS=v2 (after the system message): concrete questions, not a menu of feelings (the therapeutic voice)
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
            try:
                thoughts = self.reflect(persona)
            except Exception:
                get_logger("mind").exception("reflect crashed for %s; clustering still runs", persona.scratch.name)
                thoughts = []
            self.bridge.nightly(persona.scratch.name, self.ask_fast or self.ask, persona.scratch.curr_time)
            return thoughts

    ECHO_AT = 0.25   # share of 3-word phrases from last night's reflection past which it's asked again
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
        for n in reversed(persona.a_mem.seq_chat):   # oldest first
            if n.created.date() == day and n.filling:
                talks.setdefault(n.object, []).append(n)
        for other, nodes in talks.items():
            prev = self.latest_reflection(g, other)
            # not what the last reflection already drew on: citing raises worth, so the same three would win every night
            cited = {k[1] for o, k in g.adjacency().get(prev["id"], ()) if k[0] == prev["id"] and k[2] == "from"} if prev else set()
            told = sorted((i for i, n in g.nodes.items() if i.startswith("told:") and f":{other}:" in i
                           and n["kind"] == "memory" and n["created"][:10] < str(day) and i not in cited),
                          key=lambda i: -g.worth(i, now))[:3]
            read = self.bridge.news_of(name, prev["created"] if prev else "")
            talks = "".join(f"At {c.created.strftime('%I:%M %p').lstrip('0')}:\n" +
                            ("".join(f'{"Me" if a == name else a}: "{b}"\n' for a, b in c.filling) if v2.ON else
                             "".join(f'{a}: "{b}"\n' for a, b in c.filling)) for c in nodes)
            earlier = "".join(f"- {g.nodes[i]['text']}\n" for i in told) or "(Nothing yet.)\n"
            prompt = (self.bridge.system(name) + self.REFLECT_V2 if v2.ON else self.REFLECT_PROMPT).format(
                name=name, other=other, day=day.strftime("%A %B %d"),
                who=" ".join(who_lines(self.bridge.govs[name].p.disposition)),
                when=f" ({prev['created'][:10]})" if prev else "",
                prev=prev["text"] if prev else "(You haven't thought it over before.)", earlier=earlier, talks=talks,
                open=self.open_lines(g, other), news="".join(f"- {r['text']}\n" for r in read).join(
                    ["What you read in the local paper since then:\n", "\n"]) if read else "")
            try:
                text, bad = grounded(lambda p: strip_thinking(self.ask(p)).strip(), prompt, prompt,
                                     [p for p in TOWN if p not in (name, other)])
            except Exception:   # a model failure never stops the run; no reflection tonight
                get_logger("mind").exception("reflect failed for %s on %s", name, other)
                continue
            # echoing last night (Tom's share of 3-word phrases from it rose 0.01 -> 0.35): asked once more
            if prev and text and not bad and echo(text, prev["text"]) > self.ECHO_AT:
                try:
                    text, bad = grounded(lambda p: strip_thinking(self.ask(p)).strip(), prompt + self.ECHO_ASK, prompt,
                                         [p for p in TOWN if p not in (name, other)])
                except Exception:
                    get_logger("mind").exception("reflect retry failed for %s on %s", name, other)
                    continue
            if bad or not text:
                get_logger("mind").warning("reflection by %s on %s dropped, not grounded: %s", name, other, bad)
                self._graph_log(name, {"t": str(now), "action": "reflect_dropped", "on": other, "bad": bad})
                continue
            rid = f"reflection:{other}:{day}"
            g.add_memory(rid, text, self.embed(text), now, 8, [other],
                         [c.node_id for c in nodes] + told + ([prev["id"]] if prev else []), "inferred")
            thoughts.append(f"Last night I thought over my talks with {other}: {text}")
            if rid in g.nodes:
                g.nodes[rid].update(reflects_on=other, id=rid)
            self._graph_log(name, {"t": str(now), "action": "reflect", "on": other, "id": rid, "text": text,
                                   "evidence": told})
            try:   # one bad ledger answer must not skip the other people, clustering and fade
                self.ledger(persona, g, other, text, talks, nodes, rid, day)
            except Exception:
                get_logger("mind").exception("ledger crashed for %s on %s; the night goes on", persona.scratch.name, other)
        return thoughts

    def _graph_log(self, name, row):
        if v2.ON:
            row = {**row, "mv": v2.MV}
        os.makedirs(os.path.join(self.bridge.folder, name), exist_ok=True)
        with open(os.path.join(self.bridge.folder, name, "graph_log.jsonl"), "a") as f:
            f.write(json.dumps(row, default=str) + "\n")

    LEDGER_PROMPT = """You are {name}. Tonight you thought this over about {other}:
{reflection}

Today's conversations with {other}:
{talks}
{news}Still open between you and {other}, lettered:
{open}
Your reasons that bear on this, numbered:
{reasons}

Answer with JSON only, in this shape (the values are only an example of the form):
{{"settled": ["<letters of open items, if any>"],
 "new": [{{"kind": "<promise, concession or question>", "by": "<{name} or {other}>", "text": "<what was promised, conceded or asked, in a few words>", "line": "<the words from today's talk where it was said>"}}],
 "my_reasons": [{{"number": <a reason's number>, "change": "<stronger or weaker>", "because": "<the words, from tonight's thinking, what {other} said today or the paper, that changed it>"}}]}}
"settled": letters of the open items above that today's talks dealt with (kept, broken, answered or dropped).
"new": only what was actually said today and isn't already open above, at most 4, each with the line it was said in. "kind" is "promise" (someone
said they would do something), "concession" (someone said the other had a point, or moved from their own position;
an accusation or a criticism is not a concession) or "question" (asked and not answered). "by" is who promised,
gave ground, or asked the question: {name} or {other}.
"my_reasons": only reasons that tonight's thinking really changed for you, and whether each now counts more
for you (stronger) or less (weaker), with the words that changed it. Saying a reason again yourself doesn't
make it stronger, and what you said yourself today doesn't change a reason.
Use an empty list for anything that didn't happen."""
    # MIND_PROMPTS=v2 (after the system message): open items and reasons by their words, shuffled; quote first;
    # a reason's level in words (v2.LEVELS), as in the review
    LEDGER_V2 = """## Tonight you thought this over about {other}
{reflection}

## Today with {other}
{talks}
{news}## Still open between you and {other}
{open}
## Your reasons now
{reasons}

## Your task
Settled: the open items above that today's talks dealt with (kept, broken, answered or dropped).
New: what was promised, conceded or asked today that isn't open above. Copy the line it was said in first, then say
who and what in a few words. A concession is someone saying the other had a point, or moving from their own position.
Reasons: only a reason that tonight's thinking, what {other} said today or the paper changed for you. Copy the words
that changed it, say why, then how much it counts for you now. Most nights no reason changes."""
    LEDGER_WORDS = {"promise": "promised", "concession": "gave ground", "question": "still has to answer"}
    LEDGER_SHOWN = 5      # open items a turn prompt shows, newest first
    LEDGER_DAYS = 3       # an item open this many days lapses (the talk moved on)
    LEDGER_SAME_AT = 0.9  # a new item this like an open one is that one again
    NIGHT_STEP = 0.1      # how far one night's thinking moves a reason (stronger or weaker)

    def open_items(self, g, other):
        """What's still open between the resident and `other` (promises, concessions, questions), oldest first."""
        return sorted((n for n in g.nodes.values() if n.get("ledger_with") == other and not n.get("settled")),
                      key=lambda n: n.get("created") or "")

    def open_lines(self, g, other):
        items = self.open_items(g, other)
        # lettered: numbered like the reasons below them, "settled" got reason numbers (14 settled of 5 open)
        return "".join(f"{chr(65 + k)}. {n['text']} ({(n.get('created') or '')[:10]})\n" for k, n in enumerate(items)) \
            or "(Nothing.)\n"

    def ledger(self, persona, g, other, reflection, talks, nodes, rid, day):
        """After the night's reflection on `other`: the resident's own model lists what was promised, conceded or
        left unanswered today, which open items are settled, and which of its reasons its thinking changed (applied
        through the governor's self_review, as a review would be, so every change is logged). Ledger items are
        memories linked to the reflection; the turn prompt shows the open ones whenever the two talk."""
        name, now = persona.scratch.name, persona.scratch.curr_time
        lapsed = []
        for n in self.open_items(g, other):   # lapsed: open LEDGER_DAYS days without coming up
            # created the night after its talk, so LEDGER_DAYS - 1 (it stayed open a 4th day)
            if (n.get("created") or "")[:10] <= str(day - timedelta(days=self.LEDGER_DAYS - 1)):
                n["settled"] = "lapsed"
                lapsed.append(n["id"])
        before = self.open_items(g, other)
        theirs = [b for c in nodes for a, b in c.filling if a == other]   # what they said today, word for word
        said = " ".join(theirs)
        read = [r["text"].split(": ", 1)[-1] for r in self.bridge.news_of(name, str(day - timedelta(days=1)))]
        news = "What you read in the local paper today:\n" + "".join(f"- {t}\n" for t in read) + "\n" if read else ""
        kw, seed, args = {}, f"{name}|{day}|ledger:{other}", self.bridge.govs[name].p.arguments
        if v2.ON:
            opened = dict(v2.shuffled([(f"{n['text']} ({(n.get('created') or '')[:10]})", k) for k, n in enumerate(before)], seed))
            labels = self.bridge.reason_labels(name, [other], said, seed)
            prompt = self.bridge.system(name) + self.LEDGER_V2.format(
                other=other, reflection=reflection, talks=talks, news=news,
                open="".join(f"- {t}\n" for t in opened) or "(Nothing.)\n",
                reasons="\n".join(f"- {l}: counts {v2.level_word(args[i - 1].strength)} for you" for l, i in labels.items())
                or "(none yet)")
            kw = {"max_tokens": 1000, "format": _schema({   # 700 cut 2 of 6 answers off mid-JSON
                "settled": _list(_one_of(opened), len(opened)),
                "new": _list(_schema({"line": TEXT, "kind": _one_of(self.LEDGER_WORDS), "by": _one_of(("me", other)),
                                      "text": TEXT}), 3),
                "my_reasons": _list(_schema({"because": TEXT, "reason": _one_of(labels), "why": TEXT, "counts": LEVEL}), 2)})}
        else:
            prompt = self.LEDGER_PROMPT.format(name=name, other=other, reflection=reflection, talks=talks, news=news,
                                               open=self.open_lines(g, other),
                                               reasons=self.bridge.review_reasons(name, [other], said, counts=False))
        try:
            # the fast model: thinking, it took up to 3 minutes a night to answer nothing
            raw, bad = grounded(lambda p: strip_thinking((self.ask_fast or self.ask)(p, **kw)).strip(), prompt, prompt,
                                [p for p in TOWN if p not in (name, other)])
        except Exception:
            get_logger("mind").exception("ledger failed for %s on %s", name, other)
            return
        r = self.bridge.parse(raw)
        if bad or not isinstance(r, dict) or not r:
            self._graph_log(name, {"t": str(now), "action": "ledger_dropped", "on": other, "bad": bad,
                                   "raw": (raw or "")[:300]})
            return
        # a number or a string where a list goes was a TypeError that skipped the rest of the night
        listed = lambda k: [x for x in r.get(k)] if isinstance(r.get(k), list) else []
        if v2.ON:   # open items by their words -> v1's letters
            r = dict(r, settled=[chr(65 + opened[t]) for t in listed("settled") if t in opened])
        settled = []
        for k in listed("settled"):
            k = str(k).strip().upper()[:1]
            i = ord(k) - 65 if k else -1
            if 0 <= i < len(before) and before[i]["id"] not in settled:
                before[i]["settled"] = str(day)
                settled.append(before[i]["id"])
        added = []
        for k, it in enumerate([x for x in listed("new") if isinstance(x, dict)][:4]):
            kind, text = it.get("kind"), str(it.get("text") or "").strip().rstrip(".")
            by = other if other.split()[0].lower() in str(it.get("by") or "").lower() else "I"
            # only what was said, by whoever it's put on: a quote of their own line today (5 of 6 "concessions"
            # weren't concessions; a "concession by Maya" quoted Tom)
            theirs = [b for c in nodes for a, b in c.filling if a == (other if by == other else name)]
            if not isinstance(kind, str) or kind not in self.LEDGER_WORDS or not text or not quoted(it.get("line"), theirs):
                continue
            if kind == "question":   # "by" asked it; the other one owes the answer
                by = "I" if by == other else other
            word = "still have to answer" if kind == "question" and by == "I" else self.LEDGER_WORDS[kind]
            line = f"{by} {word}: {text}"
            vec = self.embed(line)
            # already there: open, or settled (not lapsed); re-added, a promise was dated anew and never lapsed
            if any(n.get("vec") and cosine(vec, n["vec"]) >= self.LEDGER_SAME_AT for n in g.nodes.values()
                   if n.get("ledger_with") == other and n.get("settled") != "lapsed"):
                continue
            lid = f"ledger:{other}:{day}:{k}"
            g.add_memory(lid, line, vec, now, 7, [other], [rid], "inferred")
            if lid in g.nodes:   # not folded into an identical memory
                g.nodes[lid].update(id=lid, ledger_with=other, ledger_kind=kind, by=by)
                added.append(line)
        gov, moved = self.bridge.govs[name], []
        # its own lines aren't evidence: Maya cut two of Tom's points "because" of a claim only she had made
        grounds = re.split(r"(?<=[.!?])\s+", reflection) + theirs + read
        for m in [x for x in listed("my_reasons") if isinstance(x, dict)]:
            # only for a reason it can quote: without one, Maya strengthened her reasons the night after doubting them
            if not quoted(m.get("because"), grounds):
                continue
            if v2.ON:   # a level in words; the word its value is shown as is no change
                i, w = labels.get(m.get("reason")), m.get("counts")
                if i and w in v2.LEVELS and w != v2.level_word(args[i - 1].strength):
                    moved.append({"number": i, "counts": v2.LEVELS[w], "why": m.get("because", "")})
                continue
            # a direction, not a number: shown its numbers, the model wrote them back unchanged every night
            step = {"stronger": self.NIGHT_STEP, "weaker": -self.NIGHT_STEP}.get(str(m.get("change")).lower())
            try:
                old = args[int(m["number"]) - 1].strength
            except (KeyError, TypeError, ValueError, IndexError):
                continue
            if step and int(m["number"]) > 0:
                moved.append({"number": int(m["number"]), "counts": round(min(1.0, max(0.0, old + step)), 4),
                              "why": m.get("because", "")})
        if moved:
            gov.now = str(now)
            gov.self_review({"my_reasons": moved}, self.bridge.nodes(), [rid])
            self.bridge.log_stances(str(now))
        self._graph_log(name, {"t": str(now), "action": "ledger", "on": other, "settled": settled, "lapsed": lapsed,
                               "new": added, **({"seed": seed} if v2.ON else {}),
                               "my_reasons": r.get("my_reasons") or [], "reweighed": moved})

    def morning(self, persona, wake_hour=None):
        """The resident thinks its day over on waking; what it plans goes into the day's
        plan requirement, which the original planner builds the schedule from."""
        sc = persona.scratch
        base = sc.daily_plan_req.split(" Your own plan for today:")[0]   # yesterday's own plan out
        notes = os.path.join(self.bridge.folder, sc.name, "notes", "plans.md")
        plans = lambda: [l[2:].split(": ", 1)[-1] for l in
                         (open(notes).read().splitlines() if os.path.exists(notes) else []) if l.startswith("- ")]
        before = len(plans())
        s = self._situation(persona, "A new day is starting. Think about what you want to do with it.")
        if wake_hour is not None:   # GA plans the day at midnight; the resident sees the hour it wakes, not 12:00 AM
            s["time"] = sc.curr_time.replace(hour=int(wake_hour) % 24, minute=0).strftime("%-I:%M %p, %A %B %-d")
        out = self._moment("morning", persona, s, self.MORNING_STEPS)
        if out is None:
            return
        sc.desk_go = None   # planned at midnight: the schedule built from the plan moves it, not a walk now
        today = plans()[before:][-2:]   # only what it planned this morning
        sc.daily_plan_req = base + (f" Your own plan for today: {'; '.join(today)}." if today else "")
