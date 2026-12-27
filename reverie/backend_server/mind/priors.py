"""MIND_PROMPTS=v2: a run's starting numbers, seeded from each persona plus a logged personal draw."""
import functools
import glob
import json
import os
import random
import statistics
from dataclasses import replace

from .engine import ANCHORING, logistic, starting_weights, z
from .layers import SEED, Persona

PERSONAS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "personas")
STRENGTHS = (0, 1, 3)
IDEOLOGY = {"Very liberal": 1, "Liberal": 2, "Moderate": 3, "Conservative": 4, "Very conservative": 5}
EDUCATION = {"College graduate/some postgrad": 0.5, "Postgraduate": 1.0}
AGE_SPAN = 15


def settings(sim_folder=None):
    """{persona_strength, draw_seed}: what the run's saved minds started with, else PERSONA_STRENGTH (0, 1 or 3) and DRAW_SEED."""
    for path in sorted(glob.glob(os.path.join(glob.escape(str(sim_folder)), "minds", "*", "identity.json"))) if sim_folder else ():
        with open(path) as f:
            prior = json.load(f)["weights"].get("prior")
        return prior and {k: prior[k] for k in ("persona_strength", "draw_seed")}
    strength, seed = int(os.environ.get("PERSONA_STRENGTH", 1)), int(os.environ.get("DRAW_SEED", 0))
    if strength not in STRENGTHS:
        raise ValueError(f"PERSONA_STRENGTH must be one of {STRENGTHS}, not {strength}")
    return {"persona_strength": strength, "draw_seed": seed}


def trust_propensity(p):
    """How far this person trusts people in general, in log-odds."""
    d = p.disposition
    return (0.18 * z("A", d.big_five["A"]) + 0.20 * EDUCATION.get(d.grounding.get("education"), -0.5)
            + 0.10 * z("trust_game", d.grounding.get("trust_game_sent")) + 0.10 * (p.identity.age - 45) / 15)


def likeness(p, q):
    """(what they value, their politics, their age): how alike two people are in each, -1..1."""
    a, b = p.disposition, q.disposition
    keys = [k for k in a.values if a.values[k] is not None and b.values.get(k) is not None]
    left, right = ([d.values[k] for k in keys] for d in (a, b))
    values = statistics.correlation(left, right) if len(set(left)) > 1 and len(set(right)) > 1 else 0.0
    sides = [IDEOLOGY.get(d.grounding.get("ideology"), 3) for d in (a, b)]
    age = max(-1.0, 1 - abs(p.identity.age - q.identity.age) / AGE_SPAN)
    return values, 1 - abs(sides[0] - sides[1]) / 2, age


def similarity(p, q):
    """-1..1: how alike two people are overall."""
    values, politics, age = likeness(p, q)
    return 0.5 * values + 0.35 * politics + 0.15 * age


def starting_trust(p, q, strength=1):
    return round(max(0.2, min(0.8, logistic(strength * (trust_propensity(p) + 0.8 * similarity(p, q))))), 4)


@functools.lru_cache(None)
def _resident(name):
    path = os.path.join(PERSONAS, name)
    return Persona.load(path) if os.path.exists(os.path.join(path, "identity.json")) else None


def seeded(p, chosen):
    """A seed persona with its starting uptake, reactivity and trust; its starting stance stays where it was."""
    w, name = p.weights, p.identity.name
    prior = {"draw": round(random.Random(f"{chosen['draw_seed']}|{name}").gauss(0, 1), 4), **chosen}
    p.weights = starting_weights(p.disposition.big_five, w.stakes_weight, w.messenger_trust, w.drift_cap, prior)
    p.arguments = [replace(a, strength=round(a.strength * w.anchoring / ANCHORING, 4)) if a.source_role == SEED else a
                   for a in p.arguments]
    for other, entry in p.relations.people.items():
        q = _resident(other)
        if q and "tie" not in entry:
            entry["trust"] = starting_trust(p, q, chosen["persona_strength"])
        entry["start"] = entry["trust"]
    return p
