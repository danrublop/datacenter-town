"""Persona layers L0-L5 for the v2 synthetic-human mind.

Spec: reports/Town and persona architecture plan.md, Part B (B1, B3, B7).
Plain dataclasses plus JSON load/save. Nothing here mutates a persona at
runtime; that is the governor's job (governor.py).
"""
import json
import os
from dataclasses import asdict, dataclass, field

from .causal import CausalGraph

# Sub-claims of the datacenter issue. Argument polarity is always relative to
# the headline "the datacenter should be built": +1 for, -1 against.
TOPICS = ("water", "bills", "jobs_tax", "noise_property", "developer", "environment")
SEED, SELF, OTHER = "seed", "self", "other"  # argument source roles


@dataclass(frozen=True)
class Identity:  # L0: fixed. frozen=True makes any attribute write raise.
    name: str
    age: int
    occupation: str
    background: str
    traits: tuple = ()
    routine: str = ""
    home: str = None  # left neutral until the v2 town map exists
    family: str = None
    formative_experiences: tuple = ()
    self_description: dict = None  # the real respondent's own words: aspire / ought / actual self
    stakes: tuple = ()  # personal stakes, [{text, weight, topic, place, reasons, causes, grounded, guess}] (seed_personas.STAKES)


@dataclass
class Disposition:  # L1: changes only through Governor.nightly_drift
    big_five: dict  # O, C, E, A, N in [0, 1]
    values: dict  # named value weights in [0, 1]
    kahan: dict  # {"hierarchy": -1..1, "individualism": -1..1}
    institutional_trust: float = 0.5
    week: int = 0
    week_start: dict = field(default_factory=dict)  # "big_five.O" -> value at start of `week`
    grounding: dict = field(default_factory=dict)  # which real respondent the numbers come from


@dataclass
class Weights:  # B3 per-person weights
    anchoring: float  # gamma for seed arguments
    uptake: float  # gamma for new arguments from others
    confidence_gate: float  # 0 = hears everything; arguments with |p - S| > 2 - gate are dropped
    conformity: float  # 0..1, pull of public stance toward the room average
    reactivity: float  # 0..1, caps note() importance at 1 + 9 * reactivity
    drift_cap: float  # max change of any L1 number per week
    messenger_trust: dict  # starting trust by source type (live values are in Relations)
    stakes_weight: dict  # topic -> 0..1, how much that sub-claim matters


@dataclass
class Relations:  # L2
    people: dict  # name -> {"trust": 0..1, "closeness": 0..1}
    messengers: dict  # source type -> trust 0..1


@dataclass
class Argument:  # L3 record. Also the input shape the judge produces.
    topic: str
    claim: str
    polarity: int  # +1 for the datacenter, -1 against
    strength: float  # 0..1
    source_role: str  # seed / self / other
    source_person: str = None
    source_type: str = None  # messenger type, used when the person is unknown
    memory_ids: tuple = ()
    t: str = None
    trust: float = None  # the resident's trust in source_person when it took this in (engine.evidence)


@dataclass
class Fact:  # L4
    fact: str
    source: str
    date: str = None
    trust: float = 0.5
    memory_ids: tuple = ()


@dataclass
class State:  # L5
    mood: str = "neutral"
    goals: list = field(default_factory=list)
    plans: list = field(default_factory=list)


def _jsonl_read(path):
    with open(path) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return [r for r in rows if r.get("kind") != "note"]


def _jsonl_write(path, rows, note):
    with open(path, "w") as f:
        for r in ([{"kind": "note", "text": note}] if note else []) + rows:
            f.write(json.dumps(r) + "\n")


@dataclass
class Persona:
    identity: Identity
    disposition: Disposition
    weights: Weights
    relations: Relations
    arguments: list = field(default_factory=list)  # [Argument]
    stance_history: list = field(default_factory=list)  # dicts, see Governor
    knowledge: list = field(default_factory=list)  # [Fact]
    state: State = field(default_factory=State)
    note: str = ""  # provenance note written into every file
    causal: CausalGraph = field(default_factory=CausalGraph)  # L4 cause-and-effect beliefs (causal.py)

    def save(self, d):
        os.makedirs(d, exist_ok=True)
        ident = {"_note": self.note, "identity": asdict(self.identity),
                 "disposition": asdict(self.disposition), "weights": asdict(self.weights),
                 "state": asdict(self.state)}
        with open(os.path.join(d, "identity.json"), "w") as f:
            json.dump(ident, f, indent=2)
        with open(os.path.join(d, "relations.json"), "w") as f:
            json.dump({"_note": self.note, **asdict(self.relations)}, f, indent=2)
        beliefs = [{"kind": "argument", **asdict(a)} for a in self.arguments] + self.stance_history
        _jsonl_write(os.path.join(d, "beliefs.jsonl"), beliefs, self.note)
        _jsonl_write(os.path.join(d, "knowledge.jsonl"), [asdict(k) for k in self.knowledge], self.note)
        _jsonl_write(os.path.join(d, "causal.jsonl"), self.causal.to_rows(), self.note)

    @classmethod
    def load(cls, d):
        with open(os.path.join(d, "identity.json")) as f:
            ident = json.load(f)
        with open(os.path.join(d, "relations.json")) as f:
            rel = json.load(f)
        i = ident["identity"]
        for k in ("traits", "formative_experiences", "stakes"):
            i[k] = tuple(i.get(k, ()))   # stakes came later: older saves have none
        args, history = [], []
        for r in _jsonl_read(os.path.join(d, "beliefs.jsonl")):
            if r["kind"] == "argument":
                r.pop("kind")
                args.append(Argument(**{**r, "memory_ids": tuple(r["memory_ids"])}))
            else:
                history.append(r)
        facts = [Fact(**{**r, "memory_ids": tuple(r["memory_ids"])})
                 for r in _jsonl_read(os.path.join(d, "knowledge.jsonl"))]
        cpath = os.path.join(d, "causal.jsonl")
        causal = CausalGraph.from_rows(_jsonl_read(cpath)) if os.path.exists(cpath) else CausalGraph()
        return cls(Identity(**i), Disposition(**ident["disposition"]), Weights(**ident["weights"]),
                   Relations(rel["people"], rel["messengers"]), args, history, facts,
                   State(**ident["state"]), ident.get("_note", ""), causal)
