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
    grounding: dict = field(default_factory=dict)


@dataclass
class Weights:
    anchoring: float
    uptake: float
    reactivity: float
    stakes_weight: dict
    prior: dict = None


@dataclass
class Relations:
    people: dict


@dataclass
class Argument:
    topic: str
    claim: str
    polarity: int
    strength: float
    source_role: str
    source_person: str = None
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


def _known(cls, row):
    """The saved fields `cls` still has; older saves carry others."""
    names = {f.name for f in fields(cls)}
    return {k: tuple(v) if k == "memory_ids" else v for k, v in row.items() if k in names}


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
    note: str = ""
    causal: CausalGraph = field(default_factory=CausalGraph)

    def save(self, d):
        os.makedirs(d, exist_ok=True)
        ident = {"_note": self.note, "identity": asdict(self.identity),
                 "disposition": asdict(self.disposition), "weights": asdict(self.weights)}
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
                args.append(Argument(**_known(Argument, r)))
            else:
                history.append(r)
        facts = [Fact(**_known(Fact, r)) for r in _jsonl_read(os.path.join(d, "knowledge.jsonl"))]
        cpath = os.path.join(d, "causal.jsonl")
        causal = CausalGraph.from_rows(_jsonl_read(cpath)) if os.path.exists(cpath) else CausalGraph()
        return cls(Identity(**_known(Identity, i)), Disposition(**_known(Disposition, ident["disposition"])), Weights(**_known(Weights, ident["weights"])),
                   Relations(**_known(Relations, rel)), args, history, facts, ident.get("_note", ""), causal)
