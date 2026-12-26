"""The governor: the only code path that mutates a Persona (B2, B4).

The resident is in control of its own beliefs: self_review() applies what the
resident's own model decided after a conversation (what it took in, which reasons
now count more or less, causes, trust, where it stands), each with the resident's
own reason. The governor only keeps the structure sound: identity, personality and
values stay fixed, topics and causes must be ones the mind knows, numbers stay in
range, and every change is logged with its cause.

Older rule-based inputs (hear, learn_link) are kept for seeding and tests.
Mind actions: note, reconsider, seek_info, set_goal, adjust_trust.
Plus the perception inputs hear (an argument the judge extracted), learn
(a fact) and learn_link (evidence about a cause and effect), the nightly L1 drift, and write() for direct field edits (L0 and L1
refused, L5 allowed). Every call appends one entry to self.log saying what
changed, old -> new, and which memory ids caused it.
"""
import difflib
import json
import re
from dataclasses import replace
from datetime import datetime

from .causal import Link, causal_log_odds, topic_care
from .engine import reading, stance, trust_weight
from .layers import OTHER, SEED, SELF, TOPICS, Argument, Fact
from .recall import cosine
from .v2 import MV, ON as V2

MAX_TRUST_STEP = 0.1
MAX_REVIEW_STEP = 0.1
REPEAT_PUSH = 0.5
TRUST_STEPS = {"much less": -0.06, "a bit less": -0.03, "the same": 0.0, "a bit more": 0.015, "much more": 0.03}
TRUST_RANGE = (0.05, 0.95)
TRUST_HALF_LIFE_DAYS = 30
TRUST_NOISE = 0.001
GOAL_BASIS_MIN = 0.5
FLIP_AT = 0.15


TOPIC_WORDS = {"water": ("water", "aquifer", "well", "drought", "cooling"),
               "bills": ("bill", "rate", "electric", "power", "grid", "utility"),
               "jobs_tax": ("job", "tax", "wage", "invest", "econom", "business", "talent"),
               "noise_property": ("noise", "property", "home value", "traffic", "view"),
               "developer": ("company", "developer", "official", "trust", "promise", "process"),
               "environment": ("environment", "emission", "land", "wildlife", "pollut", "green")}


def topics_in(text):
    """The topics a text's words touch."""
    t = str(text or "").lower()
    return [k for k, words in TOPIC_WORDS.items() if any(w in t for w in words)]


def guess_topic(claim):
    """Topic for a point a resident named without one, from its words; None if unclear."""
    hits = topics_in(claim)
    return hits[0] if len(hits) == 1 else None


class Rejected(Exception):
    pass


MAX_HEARD = 12
SAME_CLAIM = 0.75
SAME_MEANING = 0.8


def _clamp(x, lo=0.0, hi=1.0):
    if x != x:
        raise ValueError("not a number")
    return max(lo, min(hi, x))


WORD_STANCE = {"strongly against": -0.9, "against": -0.6, "leaning against": -0.3, "undecided": 0.0,
               "leaning for": 0.3, "for": 0.6, "strongly for": 0.9}


def stance_word(s):
    """A number -> its step on the scale; text -> the step it names (longest match), or None."""
    if not isinstance(s, str):
        return min(WORD_STANCE, key=lambda w: abs(WORD_STANCE[w] - s))
    t = s.lower()
    return next((w for w in sorted(WORD_STANCE, key=len, reverse=True)
                 if re.search(rf"\b{w}\b", t)), None)


def quoted(line, said, at=0.6):
    """Whether `line` quotes one of `said`: at least `at` of its words (4+ letters) are in one line."""
    words = lambda t: set(re.findall(r"[a-z']{4,}", str(t or "").lower()))
    q = words(line)
    return bool(q) and any(len(q & words(s)) >= at * len(q) for s in said)


def full_name(heard_lines, speaker, me):
    """The name of the person in the conversation `speaker` means ("Pat" -> "Pat Lee"), else `speaker`."""
    speaker = str(speaker or "").strip()
    first = speaker.split()[:1]
    return next((who for who in (heard_lines or {}) if who != me and (who == speaker or who.split()[:1] == first)),
                speaker)


def lines_of(heard_lines, speaker, me):
    """What `speaker` said ("Tom" finds "Tom Whitaker"); never the resident's own lines."""
    who = full_name(heard_lines, speaker, me)
    return [] if who == me else list(heard_lines.get(who, ()))


SIDES = {"for": 1, "support": 1, "supports": 1, "supporting": 1, "pro": 1, "in favor": 1, "in favour": 1,
         "favor": 1, "favour": 1, "yes": 1, "1": 1, "+1": 1,
         "against": -1, "oppose": -1, "opposes": -1, "opposed": -1, "opposing": -1, "con": -1, "anti": -1,
         "no": -1, "-1": -1}


def side_of(side):
    """+1 / -1 from a side as residents write it ("for", "support", "in favor of it", "con", -1), else None."""
    t = re.sub(r"\s+(of\s+)?(it|the datacenter|the data center)$", "", str(side).strip().lower().strip(" ."))
    return SIDES.get(t)



def _step(old, new, weight=1.0):
    """One review moves a reason, a cause or a trust at most MAX_REVIEW_STEP (x the speaker's trust weight) toward what the resident asked for."""
    most = MAX_REVIEW_STEP * weight
    return round(old + max(-most, min(most, new - old)), 4)


def _held(asked, got):
    return "" if asked == got else f" [asked {asked}, limited to {MAX_REVIEW_STEP} a review]"

class Governor:
    def __init__(self, persona, now=None):
        self.p = persona
        self.now = now
        self.log = []

    def _log(self, action, layer, target, old, new, causes=(), ok=True, reason=""):
        self.log.append({"t": self.now, "action": action, "layer": layer, "target": target,
                         "old": old, "new": new, "causes": list(causes), "ok": ok, "reason": reason,
                         **({"mv": MV} if V2 else {})})

    def _reject(self, action, layer, target, reason, causes=()):
        self._log(action, layer, target, None, None, causes, ok=False, reason=reason)
        raise Rejected(reason)

    def stance(self, topic=None):
        """Where they stand, computed from their reasons and causal beliefs."""
        w, values = self.p.weights, self.p.disposition.values
        causal = causal_log_odds(self.p.causal, w.stakes_weight, values, topic)
        return stance(self.p.arguments, w, topic, causal, topic_care(w.stakes_weight, values))

    def reading(self):
        """Where they stand as a distribution (engine.reading), plus the last stance they said they felt."""
        w, values = self.p.weights, self.p.disposition.values
        out = reading(self.p.arguments, w, causal_log_odds(self.p.causal, w.stakes_weight, values),
                      topic_care(w.stakes_weight, values))
        felt = [h["word"] for h in self.p.stance_history if h["kind"] == "felt"]
        return {**out, "felt": felt[-1] if felt else None}

    def hear(self, arg):
        """Take an argument the judge extracted (layers.Argument). Returns the stored record."""
        if arg.source_role == SEED:
            self._reject("hear", "L3", arg.topic, "seed arguments are fixed at build time", arg.memory_ids)
        w, before = self.p.weights, self.stance()
        strength = arg.strength
        if arg.source_role == OTHER:
            trust = self.p.relations.people.get(arg.source_person, {}).get("trust")
            if trust is None:
                trust = self.p.relations.messengers.get(arg.source_type, 0.5)
            strength = _clamp(arg.strength * trust * w.stakes_weight.get(arg.topic, 0.0))
        rec = replace(arg, strength=round(strength, 4), t=arg.t or self.now)
        self.p.arguments.append(rec)
        self._log("hear", "L3", arg.topic, round(before, 4), round(self.stance(), 4), arg.memory_ids,
                  reason=f"strength {arg.strength} -> {rec.strength}")
        return rec

    def learn(self, fact, source, date=None, trust=0.5, memory_ids=()):
        f = Fact(fact, source, date, _clamp(trust), tuple(memory_ids))
        self.p.knowledge.append(f)
        self._log("learn", "L4", fact, None, f.trust, memory_ids)
        return f

    def learn_link(self, src, dst, sign, strength, source, trust=0.5, memory_ids=()):
        """Evidence that more `src` means more (sign +1) or less (sign -1) `dst`, from `source`
        with the resident's trust in it. A new link starts as sure as that trust and their
        openness allow; agreeing evidence firms up a link; contrary evidence weakens it, and
        flips it once it falls below FLIP_AT. Built-in prior links resist change by `anchoring`."""
        w, g, before = self.p.weights, self.p.causal, self.stance()
        old = g.links.get((src, dst))
        step = _clamp(trust * w.uptake / (w.uptake + (w.anchoring if old and old.source == "prior" else 1.0)))
        if old is None:
            new = Link(src, dst, sign, _clamp(strength), round(step, 4), source, tuple(memory_ids))
        elif old.sign == sign:
            new = replace(old, strength=round(old.strength + step * (strength - old.strength), 4),
                          confidence=round(old.confidence + step * (1 - old.confidence), 4))
        else:
            conf = old.confidence * (1 - step)
            new = (replace(old, confidence=round(conf, 4)) if conf >= FLIP_AT else
                   Link(src, dst, sign, _clamp(strength), round(step * trust, 4), source, tuple(memory_ids)))
        try:
            g.add(new)
        except ValueError as e:
            self._reject("learn_link", "L4", f"{src} -> {dst}", str(e), memory_ids)
        show = lambda l: None if l is None else [l.sign, l.strength, l.confidence]
        self._log("learn_link", "L4", f"{src} -> {dst}", show(old), show(new), memory_ids,
                  reason=f"from {source} (trust {trust}); stance {before:+.3f} -> {self.stance():+.3f}")
        return new

    def _reason_index(self, text):
        """A reason named by its words instead of its number."""
        t = str(text or "").lower().strip(" .")
        for i, a in enumerate(self.p.arguments):
            c = a.claim.lower().strip(" .")
            if t and (t in c or c in t):
                return i
        raise ValueError("no such reason")

    def held(self, claim, line, polarity, memory_ids=(), embed=None):
        """The place of a reason already held on the same side that says the same, by meaning (`embed`) or spelling, or None."""
        text, vec = str(claim)[:200].lower(), embed and line and embed(line)
        for i, a in enumerate(self.p.arguments):
            if a.source_role == SELF or a.polarity != polarity:
                continue
            if difflib.SequenceMatcher(None, a.claim.lower(), text, autojunk=False).ratio() >= SAME_CLAIM:
                return i
            if vec and a.memory_ids != tuple(memory_ids) and cosine(vec, embed(a.line or a.claim)) >= SAME_MEANING:
                return i

    def self_review(self, review, nodes, memory_ids=(), heard_lines=None, uptake=None, embed=None, grounds=None):
        """Apply a resident's private review of a conversation (its own model wrote it):
          heard:      [{speaker, claim, topic, side for/against, convinced 0..1, why}]  convinced 0 = dismissed
          my_reasons: [{number, counts 0..1, why}]   reasons as numbered in its prompt (1-based)
          causes:     [{from, to, effect more/less, sure 0..1, why}]   both ends must be in `nodes`
          trust:      [{name, trust 0..1, why}]
          i_said:     ["position taken", ...]
          stance:     a word on the 7-step scale: how it feels it stands (kept as a self-report;
                      the stance itself is computed from the reasons above)
          thoughts:   private text
        heard_lines: {speaker: [their lines]} from the conversation. Given, a point counts only if its
        "line" quotes something that speaker said (a point must have been heard to be taken in), and
        speakers are stored by the full name in the conversation ("Pat" -> "Pat Lee").
        Trust is applied first, so each point carries the resident's trust in its speaker from this same
        review; every point is kept, and the stance counts one speaker's points from one conversation as
        one piece of evidence (engine.evidence). uptake: {speaker: multiplier, (speaker, topic): multiplier} from how
        the resident feels toward that speaker (DeskHook.uptakes; none when emotion is off).
        Malformed items are skipped and logged; nothing here judges whether a change is wise."""
        r, mem = review if isinstance(review, dict) else {}, tuple(memory_ids)
        before = round(self.stance(), 4)
        items = lambda k: [x for x in (r.get(k) if isinstance(r.get(k), list) else []) if isinstance(x, dict)]
        why = lambda x: str(x.get("why", ""))[:300]
        blank = lambda v: re.fullmatch(r"\s*<[^>]*>\s*", str(v))
        real = lambda x: not blank(why(x)) and not blank(x.get("claim", ""))
        items_ = items
        items = lambda k: [x for x in items_(k) if real(x)]
        me = self.p.identity.name
        fresh, moved, sides = {}, set(), dict(grounds or {})
        because = lambda x: f" [because: {x['because']}]" if x.get("because") else ""
        def uncaused(x, action, layer, target):
            if grounds is None or x.get("because") in sides:
                return False
            self._log(action, layer, target, None, None, mem, ok=False, reason=f"no cause named: {why(x)}")
            return True
        pull = lambda x: trust_weight(sides[x["because"]][1]) if x.get("because") in sides else 1.0
        asks = lambda x, *names: {"more": 1.0, "less": 0.0}[x["step"]] if "step" in x else next((x[k] for k in names if k in x), None)
        def mismatched(x, action, layer, target, was, old, new):
            side = sides.get(x.get("because"), (0, None))[0]
            if side * (self.stance() - was) >= 0:
                return False
            self._log(action, layer, target, old, new, mem, ok=False,
                      reason=f"mismatch: {x['because']} is {'for' if side > 0 else 'against'} the datacenter, and this would move the stance the other way: {why(x)}")
            return True
        if r.get("thoughts"):
            self._log("think", "L5", "thoughts", None, str(r["thoughts"])[:600], mem)
        for t in items("trust"):
            try:
                name, val = full_name(heard_lines, t["name"], me), round(_clamp(float(t["trust"])), 4)
            except (KeyError, TypeError, ValueError):
                continue
            if not name or re.search(r"[/\\]|\.\.", name) or len(name) > 80:
                continue
            if heard_lines is not None and name not in heard_lines:
                continue
            entry = self.p.relations.people.setdefault(name, {"trust": 0.5, "closeness": 0.0})
            asked, val = val, _step(entry["trust"], val)
            if entry["trust"] == val or name in moved or uncaused(t, "trust", "L2", name):
                continue
            moved.add(name)
            old, entry["trust"] = entry["trust"], val
            self._log("trust", "L2", name, old, val, mem, reason=why(t) + because(t) + _held(asked, val))
        for h in items("heard")[:MAX_HEARD]:
            try:
                side = h.get("side", h.get("polarity"))
                pol = side_of(side)
                claim = h.get("claim") or h.get("argument") or h.get("point")
                topic = h["topic"] if h.get("topic") in TOPICS else guess_topic(claim)
                conv = _clamp(float(h.get("convinced", 0)))
                assert topic in TOPICS and pol in (1, -1) and claim
            except (KeyError, TypeError, ValueError, AssertionError):
                self._log("heard", "L3", str(h)[:80], None, None, mem, ok=False, reason="malformed")
                continue
            if conv == 0 and h.get("adds") != "now doubted":
                self._log("heard", "L3", topic, None, 0, mem, reason=f"dismissed: {why(h)}")
                continue
            who = full_name(heard_lines, h.get("speaker"), me)
            if heard_lines is not None and not quoted(h.get("line"), lines_of(heard_lines, who, me)):
                self._log("heard", "L3", topic, None, None, mem, ok=False, reason="not something they said")
                continue
            up = uptake or {}
            trust, mult = self.p.relations.people.get(who, {}).get("trust", 0.5), up.get((who, topic), up.get(who, 1.0))
            twin = self.held(claim, h.get("line"), pol, mem, embed)
            if twin is not None:
                old = self.p.arguments[twin]
                if old.source_role != OTHER or old.source_person != who:
                    self._log("heard", "L3", topic, None, None, mem, ok=False, reason=f"already held: {old.claim[:80]}")
                    continue
                new, adds = round(conv * mult, 4), h.get("adds")
                if grounds is not None:
                    new = (round(1 - (1 - old.strength) * (1 - REPEAT_PUSH * new), 4) if adds == "new evidence" else
                           _step(old.strength, min(old.strength, new)) if adds == "now doubted" else old.strength)
                    if new == old.strength or ("heard", twin) in moved:
                        self._log("heard", "L3", old.topic, None, None, mem, ok=False, reason=f"heard before, nothing new: {why(h)}")
                        continue
                    moved.add(("heard", twin))
                self.p.arguments[twin] = replace(old, strength=new, t=self.now, trust=trust)
                self._log("heard", "L3", old.topic, old.strength, new, mem, reason=f"heard again{f', {adds}' if adds else ''}: " + why(h))
                continue
            self.p.arguments.append(Argument(topic, str(claim)[:200], pol, round(conv * mult, 4), OTHER,
                                             source_person=who or None, memory_ids=mem, t=self.now, trust=trust,
                                             line=str(h["line"])[:300] if h.get("line") else None))
            fresh[str(claim)], sides[str(claim)] = topic, (pol, trust)
            self._log("heard", "L3", topic, None, round(conv * mult, 4), mem,
                      reason=why(h) + (f" [x{mult}: how it feels toward {who}]" if mult != 1.0 else ""))
        for m in items("my_reasons"):
            try:
                i = int(m["number"]) - 1 if "number" in m else self._reason_index(m.get("reason"))
                counts = _clamp(float(asks(m, "counts", "count", "weight")))
                old = self.p.arguments[i]
                assert i >= 0
            except (KeyError, TypeError, ValueError, IndexError, AssertionError):
                self._log("reweigh", "L3", str(m)[:80], None, None, mem, ok=False, reason="no such reason")
                continue
            new = _step(old.strength, round(counts, 4), pull(m))
            if new == old.strength or i in moved or uncaused(m, "reweigh", "L3", old.claim[:80]):
                continue
            was = self.stance()
            self.p.arguments[i] = replace(old, strength=new)
            if mismatched(m, "reweigh", "L3", old.claim[:80], was, old.strength, new):
                self.p.arguments[i] = old
                continue
            moved.add(i)
            self._log("reweigh", "L3", old.claim[:80], old.strength, new, mem,
                      reason=why(m) + because(m) + ("" if "step" in m else _held(round(counts, 4), new)))
        for c in items("causes"):
            try:
                src, dst = c["from"], c["to"]
                old = self.p.causal.links[src, dst] if "step" in c else self.p.causal.links.get((src, dst))
                eff = str(old.sign if "step" in c else c.get("effect", c.get("sign"))).lower()
                sign = {"more": 1, "less": -1}.get(eff, None)
                sign = sign if sign is not None else int(eff)
                sure = _clamp(float(asks(c) if "step" in c else c.get("sure", 0.5)))
                assert src in nodes and dst in nodes and sign in (1, -1)
                held, asked = old.sign * old.confidence if old else 0.0, sign * round(sure, 4)
                now = _step(held, asked, pull(c))
                now = now if held * now >= 0 else 0.0
                if now == held or (src, dst) in moved or uncaused(c, "cause", "L4", f"{src} -> {dst}"):
                    continue
                new = Link(src, dst, (1 if now > 0 else -1) if now else old.sign, old.strength if old else 0.5, abs(now),
                           "self", mem)
                was = self.stance()
                self.p.causal.add(new)
            except (KeyError, TypeError, ValueError, AssertionError) as e:
                self._log("cause", "L4", str(c)[:80], None, None, mem, ok=False,
                          reason=str(e) if isinstance(e, ValueError) else "unknown nodes or malformed")
                continue
            show = lambda l: None if l is None else [l.sign, l.confidence]
            if mismatched(c, "cause", "L4", f"{src} -> {dst}", was, show(old), show(new)):
                self.p.causal.links[src, dst] = old
                continue
            moved.add((src, dst))
            self._log("cause", "L4", f"{src} -> {dst}", show(old), show(new), mem,
                      reason=why(c) + because(c) + ("" if "step" in c else _held(asked, now)))
        said = [str(x)[:160] for x in (r.get("i_said") or []) if isinstance(x, str) and x.strip()]
        if said:
            self.p.stance_history.append({"kind": "said", "said": said, "t": self.now, "causes": list(mem)})
        felt = r.get("stance")
        felt = stance_word(felt) if isinstance(felt, (str, int, float)) and not isinstance(felt, bool) else None
        if felt:
            self.p.stance_history.append({"kind": "felt", "word": felt, "why": why(r), "t": self.now,
                                          "causes": list(mem)})
        after = round(self.stance(), 4)
        if after != before:
            self._log("stance", "L3", "datacenter", before, after, mem, reason=why(r))
        return fresh

    def note(self, memory_id, importance):
        """Importance (1-10 scale) capped by reactivity."""
        cap = 1 + 9 * self.p.weights.reactivity
        new = min(importance, cap)
        self._log("note", "memory", memory_id, importance, new, [memory_id],
                  reason="capped by reactivity" if new < importance else "")
        return new

    def reconsider(self, topic=None, causes=()):
        """Recompute the stance by formula and record it. The model never supplies the number."""
        prev = [h for h in self.p.stance_history if h["kind"] == "stance" and h["topic"] == topic]
        old = prev[-1]["private"] if prev else None
        new = round(self.stance(topic), 4)
        self.p.stance_history.append({"kind": "stance", "topic": topic, "private": new,
                                      "t": self.now, "causes": list(causes)})
        self._log("reconsider", "L3", topic, old, new, causes)
        return new

    def seek_info(self, topic, how, causes=()):
        plan = {"seek_info": topic, "how": how, "t": self.now}
        self.p.state.plans.append(plan)
        self._log("seek_info", "L5", "plans", None, plan, causes)
        return plan

    def set_goal(self, goal, because, causes=()):
        """`because` must name a value or stakes topic this person actually holds."""
        basis = max(self.p.disposition.values.get(because, 0.0), self.p.weights.stakes_weight.get(because, 0.0))
        if basis < GOAL_BASIS_MIN:
            self._reject("set_goal", "L5", goal, f"goal does not follow from a held value or stake: {because!r}", causes)
        self.p.state.goals.append({"goal": goal, "because": because, "t": self.now})
        self._log("set_goal", "L5", "goals", None, goal, causes)

    def adjust_trust(self, target, direction, step=MAX_TRUST_STEP, kind="person", causes=(), reason=""):
        """direction +1 / -1; step bounded by MAX_TRUST_STEP."""
        if direction not in (1, -1):
            self._reject("adjust_trust", "L2", target, "direction must be +1 or -1", causes)
        delta = direction * min(abs(step), MAX_TRUST_STEP)
        if kind == "person":
            entry = self.p.relations.people.setdefault(target, {"trust": 0.5, "closeness": 0.0})
            old = entry["trust"]
            entry["trust"] = new = round(_clamp(old + delta), 4)
        else:
            old = self.p.relations.messengers.get(target, 0.5)
            self.p.relations.messengers[target] = new = round(_clamp(old + delta), 4)
        self._log("adjust_trust", "L2", f"{kind}:{target}", old, new, causes, reason=reason)
        return new

    def drift_apart(self, name, now):
        """When they meet again: trust has moved back toward where it started, for the time since they last talked."""
        entry = self.p.relations.people.setdefault(name, {"trust": 0.5, "closeness": 0.0})
        met, entry["met"] = entry.get("met"), str(now)
        if not met:
            return
        days = max(0.0, (now - datetime.fromisoformat(met)).total_seconds() / 86400)
        old, start = entry["trust"], entry.get("start", 0.5)
        new = round(start + (old - start) * 0.5 ** (days / TRUST_HALF_LIFE_DAYS), 4)
        if abs(new - old) >= TRUST_NOISE:
            entry["trust"] = new
            self._log("trust", "L2", name, old, new, reason=f"[because: {days:.0f} days since they last talked]")

    def step_trust(self, name, answer, said, causes=()):
        """Apply a resident's own answer {line, why, trust} on how a talk changed its trust in `name`; it must quote `said`, that person's lines."""
        word, line = answer.get("trust"), answer.get("line")
        if not isinstance(word, str) or word not in TRUST_STEPS:
            self._log("trust", "L2", name, None, None, causes, ok=False, reason="no usable answer")
            return
        entry = self.p.relations.people.setdefault(name, {"trust": 0.5, "closeness": 0.0})
        old, step = entry["trust"], TRUST_STEPS[word]
        if not step:
            return
        if not quoted(line, said):
            self._log("trust", "L2", name, None, None, causes, ok=False, reason=f"{word}, but not something they said: {str(line)[:200]}")
            return
        new = round(_clamp(old + step, *TRUST_RANGE), 4)
        if new != old:
            entry["trust"] = new
            self._log("trust", "L2", name, old, new, causes, reason=f"{word}: {str(answer.get('why', ''))[:300]} [because: {line}]")

    def nightly_drift(self, week, changes, causes=()):
        """changes: {"big_five.O": 0.71, "values.environment": 0.6, "institutional_trust": 0.4}.
        Each number may move at most drift_cap from its value at the start of `week`."""
        d, cap = self.p.disposition, self.p.weights.drift_cap
        if week != d.week:
            d.week, d.week_start = week, {}
        applied = {}
        for path, value in changes.items():
            section, _, key = path.partition(".")
            holder = getattr(d, section, None) if key else None
            if key and isinstance(holder, dict) and key in holder:
                old = holder[key]
            elif path == "institutional_trust":
                old = d.institutional_trust
            else:
                self._reject("nightly_drift", "L1", path, "unknown L1 field", causes)
            base = d.week_start.setdefault(path, old)
            new = round(_clamp(value, base - cap, base + cap), 4)
            if key:
                holder[key] = new
            else:
                d.institutional_trust = new
            applied[path] = new
            self._log("nightly_drift", "L1", path, old, new, causes,
                      reason="capped by drift_cap" if new != round(value, 4) else "")
        return applied

    def write(self, layer, name, value, causes=()):
        if layer == "L0":
            self._reject("write", "L0", name, "L0 identity is fixed", causes)
        if layer == "L1":
            self._reject("write", "L1", name, "L1 changes only through nightly_drift", causes)
        if layer != "L5" or not hasattr(self.p.state, name):
            self._reject("write", layer, name, "only L5 state fields can be written directly", causes)
        old = getattr(self.p.state, name)
        setattr(self.p.state, name, value)
        self._log("write", "L5", name, old, value, causes)

    def flush_log(self, path):
        with open(path, "a") as f:
            for e in self.log:
                f.write(json.dumps(e) + "\n")
        self.log.clear()
