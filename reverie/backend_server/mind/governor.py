"""The only code that changes a mind: a resident's own decisions, each bounded, checked against its cause and logged."""
import difflib
import re
from dataclasses import replace
from datetime import datetime

from .causal import causal_log_odds
from .engine import reading, stance, trust_weight
from .layers import OTHER, SELF, Argument
from .recall import cosine
from .v2 import MV

MAX_REVIEW_STEP = 0.1
REPEAT_PUSH = 0.5
TRUST_STEPS = {"much less": -0.06, "a bit less": -0.03, "the same": 0.0, "a bit more": 0.015, "much more": 0.03}
TRUST_RANGE = (0.05, 0.95)
TRUST_HALF_LIFE_DAYS = 30
TRUST_NOISE = 0.001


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
    """One review moves a reason or a cause at most MAX_REVIEW_STEP (x the speaker's trust weight) toward what the resident asked for."""
    most = MAX_REVIEW_STEP * weight
    return round(old + max(-most, min(most, new - old)), 4)



class Governor:
    def __init__(self, persona, now=None):
        self.p = persona
        self.now = now
        self.log = []

    def _log(self, action, layer, target, old, new, causes=(), ok=True, reason=""):
        self.log.append({"t": self.now, "action": action, "layer": layer, "target": target,
                         "old": old, "new": new, "causes": list(causes), "ok": ok, "reason": reason, "mv": MV})

    def stance(self, topic=None):
        """Where they stand, computed from their reasons and causal beliefs."""
        w = self.p.weights
        causal = causal_log_odds(self.p.causal, w.stakes_weight, topic)
        return stance(self.p.arguments, w, topic, causal, w.stakes_weight)

    def reading(self):
        """Where they stand as a distribution (engine.reading), plus the last stance they said they felt."""
        w = self.p.weights
        out = reading(self.p.arguments, w, causal_log_odds(self.p.causal, w.stakes_weight), w.stakes_weight)
        felt = [h["word"] for h in self.p.stance_history if h["kind"] == "felt"]
        return {**out, "felt": felt[-1] if felt else None}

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

    def self_review(self, review, memory_ids=(), heard_lines=None, uptake=None, embed=None, grounds=None):
        """Apply a resident's private review (MindBridge.from_words): the points it took in, one-step changes to reasons and causes, what it said and felt."""
        mem, before, me = tuple(memory_ids), round(self.stance(), 4), self.p.identity.name
        why = lambda x: str(x.get("why", ""))[:300]
        blank = lambda v: re.fullmatch(r"\s*<[^>]*>\s*", str(v))
        items = lambda k: [x for x in review.get(k) or () if not blank(why(x)) and not blank(x.get("claim", ""))]
        fresh, moved, sides, up = {}, set(), dict(grounds or {}), uptake or {}
        reason = lambda x: why(x) + f" [because: {x['because']}]"
        toward = {"more": 1.0, "less": 0.0}
        def uncaused(x, action, layer, target):
            if x.get("because") in sides:
                return False
            self._log(action, layer, target, None, None, mem, ok=False, reason=f"no cause named: {why(x)}")
            return True
        pull = lambda x: trust_weight(sides[x["because"]][1]) if x.get("because") in sides else 1.0
        def mismatched(x, action, layer, target, was, old, new):
            side = sides[x["because"]][0]
            if side * (self.stance() - was) >= 0:
                return False
            self._log(action, layer, target, old, new, mem, ok=False,
                      reason=f"mismatch: {x['because']} is {'for' if side > 0 else 'against'} the datacenter, and this would move the stance the other way: {why(x)}")
            return True
        if review.get("thoughts"):
            self._log("think", "L5", "thoughts", None, str(review["thoughts"])[:600], mem)
        for h in items("heard")[:MAX_HEARD]:
            claim, topic, pol, conv = h["claim"], h["topic"], side_of(h["side"]), h["convinced"]
            if conv == 0 and h.get("adds") != "now doubted":
                self._log("heard", "L3", topic, None, 0, mem, reason=f"dismissed: {why(h)}")
                continue
            who = full_name(heard_lines, h["speaker"], me)
            if not quoted(h.get("line"), lines_of(heard_lines, who, me)):
                self._log("heard", "L3", topic, None, None, mem, ok=False, reason="not something they said")
                continue
            trust, mult = self.p.relations.people.get(who, {}).get("trust", 0.5), up.get((who, topic), up.get(who, 1.0))
            twin = self.held(claim, h["line"], pol, mem, embed)
            if twin is not None:
                old = self.p.arguments[twin]
                if old.source_role != OTHER or old.source_person != who:
                    self._log("heard", "L3", topic, None, None, mem, ok=False, reason=f"already held: {old.claim[:80]}")
                    continue
                new, adds = round(conv * mult, 4), h.get("adds")
                new = (round(1 - (1 - old.strength) * (1 - REPEAT_PUSH * new), 4) if adds == "new evidence" else
                       _step(old.strength, min(old.strength, new)) if adds == "now doubted" else old.strength)
                if new == old.strength or ("heard", twin) in moved:
                    self._log("heard", "L3", old.topic, None, None, mem, ok=False, reason=f"heard before, nothing new: {why(h)}")
                    continue
                moved.add(("heard", twin))
                self.p.arguments[twin] = replace(old, strength=new, t=self.now, trust=trust)
                self._log("heard", "L3", old.topic, old.strength, new, mem, reason=f"heard again, {adds}: " + why(h))
                continue
            self.p.arguments.append(Argument(topic, claim[:200], pol, round(conv * mult, 4), OTHER, source_person=who,
                                             memory_ids=mem, t=self.now, trust=trust, line=h["line"][:300]))
            fresh[claim], sides[claim] = topic, (pol, trust)
            self._log("heard", "L3", topic, None, round(conv * mult, 4), mem,
                      reason=why(h) + (f" [x{mult}: how it feels toward {who}]" if mult != 1.0 else ""))
        for m in items("my_reasons"):
            i = m["number"] - 1
            old = self.p.arguments[i]
            new = _step(old.strength, toward[m["step"]], pull(m))
            if new == old.strength or i in moved or uncaused(m, "reweigh", "L3", old.claim[:80]):
                continue
            if m["because"] == old.claim:
                self._log("reweigh", "L3", old.claim[:80], None, None, mem, ok=False, reason=f"its own cause: {why(m)}")
                continue
            was = self.stance()
            self.p.arguments[i] = replace(old, strength=new)
            if mismatched(m, "reweigh", "L3", old.claim[:80], was, old.strength, new):
                self.p.arguments[i] = old
                continue
            moved.add(i)
            self._log("reweigh", "L3", old.claim[:80], old.strength, new, mem, reason=reason(m))
        for c in items("causes"):
            link = c["from"], c["to"]
            old, target = self.p.causal.links[link], " -> ".join(link)
            sure = _step(old.confidence, toward[c["step"]], pull(c))
            if sure == old.confidence or link in moved or uncaused(c, "cause", "L4", target):
                continue
            was, new = self.stance(), replace(old, confidence=sure, source="self", memory_ids=mem)
            self.p.causal.add(new)
            show = lambda l: [l.sign, l.confidence]
            if mismatched(c, "cause", "L4", target, was, show(old), show(new)):
                self.p.causal.add(old)
                continue
            moved.add(link)
            self._log("cause", "L4", target, show(old), show(new), mem, reason=reason(c))
        said = [x[:160] for x in review.get("i_said") or () if x.strip()]
        if said:
            self.p.stance_history.append({"kind": "said", "said": said, "t": self.now, "causes": list(mem)})
        felt = stance_word(review.get("stance") or "")
        if felt:
            self.p.stance_history.append({"kind": "felt", "word": felt, "why": why(review), "t": self.now,
                                          "causes": list(mem)})
        after = round(self.stance(), 4)
        if after != before:
            self._log("stance", "L3", "datacenter", before, after, mem, reason=why(review))
        return fresh

    def drift_apart(self, name, now):
        """When they meet again: trust has moved back toward where it started, for the time since they last talked."""
        entry = self.p.relations.people.setdefault(name, {"trust": 0.5})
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
        entry = self.p.relations.people.setdefault(name, {"trust": 0.5})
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
