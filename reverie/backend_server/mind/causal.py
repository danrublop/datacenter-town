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
much they care about the outcome (their stake in its topic), is the causal
term of their stance (see causal_log_odds). The LLM never writes these
numbers: links change only through Governor.self_review, which logs every change
with its cause.
"""
from dataclasses import asdict, dataclass

ROOT = "datacenter"
VALUE_KEYS = ("wealth", "pleasure", "forgiveness", "influence", "trust", "competence", "humility",
              "achievement", "altruism", "ambition", "loyalty", "politeness", "power", "harmony",
              "excitement", "honesty", "compassion", "status", "civility", "autonomy", "equality",
              "recognition", "tradition", "superiority", "green")


@dataclass
class Outcome:
    topic: str
    valence: int


@dataclass
class Link:
    src: str
    dst: str
    sign: int
    strength: float
    confidence: float
    source: str = "prior"
    memory_ids: tuple = ()


OUTCOMES = {
    "aquifer level": Outcome("water", +1),
    "electric bills": Outcome("bills", -1),
    "permanent jobs": Outcome("jobs_tax", +1),
    "tax revenue": Outcome("jobs_tax", +1),
    "local business": Outcome("jobs_tax", +1),
    "noise": Outcome("noise_property", -1),
    "property values": Outcome("noise_property", +1),
    "community benefits": Outcome("developer", +1),
    "developer transparency": Outcome("developer", +1),
    "local control": Outcome("developer", +1),
    "emissions": Outcome("environment", -1),
    "open land": Outcome("environment", +1),
}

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
        self.links = {}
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


def expected_impact(graph, stakes):
    """outcome -> (effect of the datacenter on it, care, signed contribution to the stance)."""
    out = {}
    for name, o in OUTCOMES.items():
        e = graph.effect(ROOT, name)
        c = stakes.get(o.topic, 0.0)
        out[name] = (round(e, 4), round(c, 4), round(o.valence * e * c, 4))
    return out


def causal_log_odds(graph, stakes, topic=None, scale=1.0):
    """The causal term added to the stance's log-odds. scale is an UNCALIBRATED guess."""
    return scale * sum(v for name, (_, _, v) in expected_impact(graph, stakes).items()
                       if topic is None or OUTCOMES[name].topic == topic)
