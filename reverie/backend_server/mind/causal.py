"""A resident's causal model of the datacenter question (part of L4 knowledge).

Nodes are things in town ("datacenter", "water use", "aquifer level", "electric
bills"...). An edge says "more of A means more (sign +1) or less (sign -1) of B",
with how strongly (`strength`, 0..1) and how sure the resident is of it
(`confidence`, 0..1), plus where the belief came from (`source`, memory ids),
like a Fact. Some nodes are outcomes the resident can care about; each has a
`valence` (+1 more is good, -1 more is bad) and a topic from layers.TOPICS.

The graph is kept acyclic. What the resident expects the datacenter to do to an
outcome is the sum over every path from "datacenter" of the product of
sign * strength * confidence along it. That expected effect, weighted by how
much they care about the outcome (their stakes and their own value ratings), is the
causal term of their stance (see causal_log_odds). The LLM never writes these
numbers: links change only through Governor.learn_link, which logs every change
with its cause.
"""
from dataclasses import asdict, dataclass, field

ROOT = "datacenter"
# Value ratings from the resident's real Twin-2K-500 respondent (mind/twin_match.py): the 24
# items of the Agentic and Communal Values scale, plus their green-consumption score, all 0..1.
VALUE_KEYS = ("wealth", "pleasure", "forgiveness", "influence", "trust", "competence", "humility",
              "achievement", "altruism", "ambition", "loyalty", "politeness", "power", "harmony",
              "excitement", "honesty", "compassion", "status", "civility", "autonomy", "equality",
              "recognition", "tradition", "superiority", "green")


@dataclass
class Outcome:
    topic: str  # one of layers.TOPICS
    valence: int  # +1 more is good, -1 more is bad
    values: dict = field(default_factory=dict)  # value (VALUE_KEYS) -> weight (sums to 1)


@dataclass
class Link:
    src: str
    dst: str
    sign: int  # +1 / -1
    strength: float  # 0..1, how much src moves dst
    confidence: float  # 0..1, how sure the resident is
    source: str = "prior"  # "prior" (built in) or who/what it was learned from
    memory_ids: tuple = ()


# Outcomes residents can care about. values: which of their value ratings make them care.
# This mapping is our judgement, not from the dataset.
# Left unmapped, no clear link to a datacenter outcome: politeness, power, humility, forgiveness, excitement,
# recognition, superiority.
OUTCOMES = {
    "aquifer level": Outcome("water", +1, {"green": .4, "harmony": .2, "compassion": .2, "tradition": .2}),
    "electric bills": Outcome("bills", -1, {"wealth": .6, "loyalty": .4}),
    # achievement, competence: getting ahead through skilled work, which permanent jobs offer
    "permanent jobs": Outcome("jobs_tax", +1, {"wealth": .25, "ambition": .2, "altruism": .3, "achievement": .15,
                                               "competence": .1}),
    "tax revenue": Outcome("jobs_tax", +1, {"influence": .3, "altruism": .3, "equality": .4}),
    "local business": Outcome("jobs_tax", +1, {"wealth": .4, "loyalty": .3, "ambition": .3}),
    "noise": Outcome("noise_property", -1, {"pleasure": .4, "harmony": .4, "tradition": .2}),
    "property values": Outcome("noise_property", +1, {"wealth": .7, "status": .3}),
    "community benefits": Outcome("developer", +1, {"altruism": .4, "equality": .3, "trust": .3}),
    # honesty: the developer telling the truth about water, power and taxes; trust and civility: dealing in good faith
    "developer transparency": Outcome("developer", +1, {"honesty": .6, "trust": .2, "civility": .2}),
    # autonomy: deciding for yourself, here the town deciding for itself; influence: having a say in it
    "local control": Outcome("developer", +1, {"autonomy": .7, "influence": .3}),
    "emissions": Outcome("environment", -1, {"green": .7, "compassion": .3}),
    "open land": Outcome("environment", +1, {"green": .5, "tradition": .3, "harmony": .2}),
}

# What most of the town takes for granted: the shared prior every resident starts from.
BASE_LINKS = [
    (ROOT, "water use", +1, .8, .6), ("water use", "aquifer level", -1, .6, .5),
    (ROOT, "power demand", +1, .9, .8), ("power demand", "grid upgrades", +1, .7, .5),
    ("grid upgrades", "electric bills", +1, .5, .4), ("power demand", "emissions", +1, .5, .5),
    (ROOT, "construction jobs", +1, .7, .7), ("construction jobs", "local business", +1, .3, .4),
    (ROOT, "permanent jobs", +1, .3, .4), (ROOT, "tax revenue", +1, .7, .6),
    (ROOT, "noise", +1, .5, .5), ("noise", "property values", -1, .4, .4),
    (ROOT, "open land", -1, .6, .7), (ROOT, "community benefits", +1, .4, .3),
]


class CausalGraph:
    def __init__(self, links=()):
        self.links = {}  # (src, dst) -> Link
        for l in links:
            self.add(l)

    def __eq__(self, other):
        return isinstance(other, CausalGraph) and self.links == other.links

    @classmethod
    def base(cls):
        return cls(Link(s, d, sg, st, c) for s, d, sg, st, c in BASE_LINKS)

    def children(self, node):
        return [l for (s, _), l in self.links.items() if s == node]

    def reaches(self, a, b):
        stack, seen = [a], set()
        while stack:
            n = stack.pop()
            if n == b:
                return True
            if n not in seen:
                seen.add(n)
                stack += [l.dst for l in self.children(n)]
        return False

    def add(self, link):
        """Add or replace a link. Refuses one that would make a loop."""
        if link.src == link.dst or ((link.src, link.dst) not in self.links and self.reaches(link.dst, link.src)):
            raise ValueError(f"{link.src} -> {link.dst} would make a loop")
        self.links[(link.src, link.dst)] = link

    def paths(self, a, b):
        """Every path a -> b as a list of links."""
        if a == b:
            return [[]]
        return [[l] + rest for l in self.children(a) for rest in self.paths(l.dst, b)]

    def effect(self, a, b):
        """Expected change in b per unit of a: sum over paths of the product of sign * strength * confidence."""
        total = 0.0
        for path in self.paths(a, b):
            prod = 1.0
            for l in path:
                prod *= l.sign * l.strength * l.confidence
            total += prod
        return total

    def to_rows(self):
        return [asdict(l) for l in self.links.values()]

    @classmethod
    def from_rows(cls, rows):
        return cls(Link(**{**r, "memory_ids": tuple(r.get("memory_ids", ()))}) for r in rows)


def normalised(values):
    """Value ratings ranked within the person, 0 (their lowest) .. 1 (their highest), ties sharing a rank: someone
    who rates everything high (Maya, mean 0.55 vs Tom's 0.39) no longer cares more about every outcome."""
    xs = [values[k] for k in VALUE_KEYS if k in values]
    if len(xs) < 2:
        return {}
    return {k: (sum(x < values[k] for x in xs) + (sum(x == values[k] for x in xs) - 1) / 2) / (len(xs) - 1)
            for k in VALUE_KEYS if k in values}


def care(outcome, stakes, values):
    """How much a resident cares about an outcome, 0..1: their stake in its topic, and,
    when they have real value ratings, how highly they rank the values behind it."""
    o = OUTCOMES[outcome]
    stake = stakes.get(o.topic, 0.0)
    ranks = normalised(values)
    if not ranks:
        return stake
    return 0.5 * stake + 0.5 * sum(w * ranks.get(v, 0.0) for v, w in o.values.items())


def topic_care(stakes, values):
    """topic -> 0..1: the mean care for that topic's outcomes (the stake alone if it has none). It scales each
    argument's weight in the stance (engine.evidence), so stakes and values decide which points count."""
    out = {}
    for t in stakes:
        cs = [care(n, stakes, values) for n, o in OUTCOMES.items() if o.topic == t]
        out[t] = sum(cs) / len(cs) if cs else stakes[t]
    return out


def expected_impact(graph, stakes, values):
    """outcome -> (effect of the datacenter on it, care, signed contribution to the stance)."""
    out = {}
    for name, o in OUTCOMES.items():
        e = graph.effect(ROOT, name)
        c = care(name, stakes, values)
        out[name] = (round(e, 4), round(c, 4), round(o.valence * e * c, 4))
    return out


def causal_log_odds(graph, stakes, values, topic=None, scale=1.0):
    """The causal term added to the stance's log-odds. scale is an UNCALIBRATED guess."""
    return scale * sum(v for name, (_, _, v) in expected_impact(graph, stakes, values).items()
                       if topic is None or OUTCOMES[name].topic == topic)
