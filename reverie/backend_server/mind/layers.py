"""Persona layers L0-L5 for the v2 synthetic-human mind.

Plain dataclasses plus JSON load/save. Nothing here mutates a persona at
runtime; that is the governor's job (governor.py).
"""
import json
import os
from dataclasses import asdict, dataclass, field, fields

from .causal import CausalGraph

TOPICS = ("water", "bills", "jobs_tax", "noise_property", "developer", "environment")
SEED, SELF, OTHER = "seed", "self", "other"


@dataclass(frozen=True)
class Identity:
    name: str
    age: int
    occupation: str
    background: str
    traits: tuple = ()
    routine: str = ""
    home: str = None
    family: str = None
    formative_experiences: tuple = ()
    self_description: dict = None
    stakes: tuple = ()


@dataclass
class Disposition:
    big_five: dict
    values: dict
    kahan: dict
    institutional_trust: float = 0.5
    week: int = 0
    week_start: dict = field(default_factory=dict)
    grounding: dict = field(default_factory=dict)


@dataclass
class Weights:
    anchoring: float
    uptake: float
    reactivity: float
    drift_cap: float
    messenger_trust: dict
    stakes_weight: dict
    prior: dict = None


@dataclass
class Relations:
    people: dict
    messengers: dict


@dataclass
class Argument:
    topic: str
    claim: str
    polarity: int
    strength: float
    source_role: str
    source_person: str = None
    source_type: str = None
    memory_ids: tuple = ()
    t: str = None
    trust: float = None
    line: str = None


@dataclass
class Fact:
    fact: str
    source: str
    date: str = None
    trust: float = 0.5
    memory_ids: tuple = ()


@dataclass
class State:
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
    arguments: list = field(default_factory=list)
    stance_history: list = field(default_factory=list)
    knowledge: list = field(default_factory=list)
    state: State = field(default_factory=State)
    note: str = ""
    causal: CausalGraph = field(default_factory=CausalGraph)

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
            i[k] = tuple(i.get(k, ()))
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
        return cls(Identity(**i), Disposition(**ident["disposition"]), Weights(**{f.name: ident["weights"][f.name] for f in fields(Weights) if f.name in ident["weights"]}),
                   Relations(rel["people"], rel["messengers"]), args, history, facts,
                   State(**ident["state"]), ident.get("_note", ""), causal)
