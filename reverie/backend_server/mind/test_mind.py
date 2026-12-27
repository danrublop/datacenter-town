"""Tests for the v2 mind package. Run from reverie/backend_server:
    python -m pytest mind/test_mind.py     or     python mind/test_mind.py
"""
import dataclasses
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mind.engine import stance, starting_weights  # noqa: E402
from mind.governor import Governor  # noqa: E402
from mind.causal import ROOT, CausalGraph, Link, causal_log_odds  # noqa: E402
from mind.layers import OTHER, SEED, SELF, Argument, Disposition, Fact, Identity, Persona, Relations  # noqa: E402

TOPICS = {"water": 1.0, "bills": 1.0, "jobs_tax": 1.0}


def make(o=0.5, a=0.5, n=0.5, seeds=((-1, 0.6),), **w):
    big_five = {"O": o, "C": 0.5, "E": 0.5, "A": a, "N": n}
    weights = dataclasses.replace(starting_weights(big_five, TOPICS), **w)
    args = [Argument("water", "seed claim", p, s, SEED, memory_ids=("m0",)) for p, s in seeds]
    return Persona(Identity("Test Person", 40, "tester", "bg"),
                   Disposition(big_five, {"environment": 0.9}),
                   weights, Relations({"Ann": {"trust": 1.0}}), args)


def heard(polarity=+1, strength=1.0, mem="m1", role=OTHER):
    return Argument("water", "heard claim", polarity, strength, role, source_person="Ann", memory_ids=(mem,))


def test_l0_is_immutable():
    p = make()
    try:
        p.identity.name = "Someone Else"
        assert False, "frozen Identity accepted a write"
    except dataclasses.FrozenInstanceError:
        pass
    assert p.identity.name == "Test Person"


def test_reading_is_a_distribution():
    from mind.engine import reading
    w = make().weights
    torn = [Argument("water", "c", -1, 1.0, SEED), Argument("jobs_tax", "c", +1, 1.0, SEED)]
    cold = [Argument("water", "c", -1, 0.05, SEED), Argument("jobs_tax", "c", +1, 0.05, SEED)]
    firm = [Argument("water", "c", -1, 1.0, SEED), Argument("bills", "c", -1, 1.0, SEED)]
    t, c, f = reading(torn, w), reading(cold, w), reading(firm, w)
    for r in (t, c, f):
        assert abs(sum(r["steps"].values()) - 1) < 1e-3 and abs(sum(r["gallup"].values()) - 1) < 1e-3
    assert t["stance"] == c["stance"] == 0 and max(t["steps"], key=t["steps"].get) == "undecided"
    assert t["ambivalence"] > c["ambivalence"]
    assert f["p_for"] < 0.2 and f["gallup"]["Strongly oppose"] > f["gallup"]["Strongly favor"]
    assert f["stance"] == round(stance(firm, w), 4)


def test_stance_signs_and_bounds():
    w = make().weights
    assert stance([], w) == 0.0
    pro = [Argument("water", "c", +1, 1.0, SEED)] * 50
    con = [Argument("water", "c", -1, 1.0, SEED)] * 50
    assert 0.99 < stance(pro, w) <= 1.0 and -1.0 <= stance(con, w) < -0.99
    assert abs(stance(pro[:3] + con[:3], w)) < 1e-12
    seed, new = [Argument("water", "c", +1, 0.5, SEED)], [Argument("water", "c", +1, 0.5, OTHER)]
    hi_anchor = dataclasses.replace(w, anchoring=3.0, uptake=0.5)
    assert stance(seed, hi_anchor) > stance(new, hi_anchor) > 0
    assert stance([Argument("water", "c", +1, 1.0, SELF)], w) == 0.0


def test_trust_weighs_a_point_softly():
    from mind.engine import evidence
    w = make().weights
    push = lambda trust: evidence([Argument("water", "c", +1, 0.5, OTHER, "Ann", trust=trust)], w)[0]
    assert push(0.5) < push(None) and 3.5 < push(0.8) / push(0.2) < 4
    w.prior = {"persona_strength": 1, "draw_seed": 0, "draw": 0.0}
    assert abs(push(0.5) - push(None)) < 1e-12 and push(0.2) > 0
    assert 1.4 < push(0.8) / push(0.2) < 1.6


def test_uptake_vs_anchoring():
    open_p = make(seeds=((-1, 0.6),), anchoring=0.8, uptake=2.5)
    anchored = make(seeds=((-1, 0.6),), anchoring=3.0, uptake=0.6)
    moves = []
    for p in (open_p, anchored):
        g = Governor(p)
        before = g.stance()
        p.arguments.append(heard(+1, 1.0))
        moves.append(g.stance() - before)
    assert moves[0] > moves[1] > 0


def test_save_load_round_trip():
    p = make()
    p.arguments.append(heard(-1, 0.5))
    p.stance_history.append({"kind": "felt", "word": "against", "why": "w", "t": "day1", "causes": ["m1"]})
    with tempfile.TemporaryDirectory() as d:
        p.save(d)
        q = Persona.load(d)
    assert q == p


def test_an_older_save_with_fields_that_are_gone_still_loads():
    p = make()
    p.arguments.append(heard(-1, 0.5))
    p.knowledge.append(Fact("a datacenter is proposed", "the paper", memory_ids=("m2",)))
    old = {"identity.json": {"identity": {"nickname": "T"}, "disposition": {"kahan": {"hierarchy": 0}, "institutional_trust": 0.4, "week": 0, "week_start": {}},
                             "weights": {"drift_cap": 0.02, "messenger_trust": {"council": 0.5}, "conformity": 0.3}},
           "relations.json": {"messengers": {"council": 0.5}}}
    with tempfile.TemporaryDirectory() as d:
        p.save(d)
        for name, more in old.items():
            path = os.path.join(d, name)
            with open(path) as f:
                saved = json.load(f)
            for part, extra in more.items():
                saved.setdefault(part, {}).update(extra)
            saved["state"] = {"mood": "neutral", "goals": [], "plans": []}
            with open(path, "w") as f:
                json.dump(saved, f)
        for name, extra in (("beliefs.jsonl", {"source_type": None}), ("knowledge.jsonl", {"seen": 1})):
            path = os.path.join(d, name)
            with open(path) as f:
                rows = [json.loads(line) | extra for line in f]
            with open(path, "w") as f:
                f.writelines(json.dumps(r) + "\n" for r in rows)
        q = Persona.load(d)
    assert q == p


def test_effect_multiplies_along_paths_and_sums_over_them():
    g = CausalGraph([Link(ROOT, "water use", +1, .8, 1.0), Link("water use", "aquifer level", -1, .5, 1.0),
                     Link(ROOT, "aquifer level", +1, .1, 1.0)])
    assert abs(g.effect(ROOT, "aquifer level") - (-.4 + .1)) < 1e-9
    assert g.effect("aquifer level", ROOT) == 0.0


def test_loops_are_refused():
    g = CausalGraph([Link("a", "b", +1, 1, 1), Link("b", "c", +1, 1, 1)])
    for bad in (Link("c", "a", +1, 1, 1), Link("a", "a", +1, 1, 1)):
        try:
            g.add(bad)
            assert False
        except ValueError:
            pass


def test_care_weights_the_causal_term():
    g = CausalGraph([Link(ROOT, "aquifer level", -1, 1.0, 1.0)])
    assert causal_log_odds(g, {"water": 1.0}) < causal_log_odds(g, {"water": 0.2}) < 0
    assert causal_log_odds(g, {"water": 0.0}) == 0.0
    assert causal_log_odds(g, {"water": 1.0}, topic="bills") == 0.0


def test_care_is_the_stake_alone_and_only_shrinks_a_point():
    from mind.engine import evidence
    p = make()
    before = Governor(p).stance()
    p.disposition.values = {"green": 1.0, "wealth": 0.0}
    assert Governor(p).stance() == before
    care = {"water": 0.7, "bills": 0.0}
    w = starting_weights({"O": .5, "C": .5, "E": .5, "A": .5, "N": .5}, {"water": 1.0})
    args = [Argument("water", "a", -1, 0.9, SEED), Argument("bills", "b", +1, 0.6, OTHER, "Ann", trust=1.0)]
    for x, y in zip(evidence(args, w, care), evidence(args, w)):
        assert abs(x) <= abs(y) and x * y >= 0


def test_causal_graph_saves_and_loads():
    p = make()
    p.causal = CausalGraph.base()
    p.causal.add(Link(ROOT, "aquifer level", -1, .9, .5, "Ann", ("m5",)))
    with tempfile.TemporaryDirectory() as d:
        p.save(d)
        q = Persona.load(d)
    assert q.causal == p.causal and q == p


def test_every_resident_has_grounded_placed_stakes():
    """Each seed resident has 2-4 stakes; each names real reasons and causal nodes, and real places."""
    from mind.seed_personas import PLACES, STAKES
    seeds = os.path.join(os.path.dirname(os.path.abspath(__file__)), "personas")
    places = json.load(open(PLACES))
    for name in sorted(os.listdir(seeds)):
        p = Persona.load(os.path.join(seeds, name))
        claims = {a.claim for a in p.arguments}
        nodes = {n for l in p.causal.links.values() for n in (l.src, l.dst)}
        assert 2 <= len(p.identity.stakes) <= 4 and list(p.identity.stakes) == STAKES[name], name
        for st in p.identity.stakes:
            assert st["reasons"] or st["causes"], (name, st["text"])
            assert set(st["reasons"]) <= claims, (name, st["reasons"])
            assert set(st["causes"]) <= nodes, (name, st["causes"])
            assert st["place"] is None or st["place"] in places, (name, st["place"])
            assert 0 < st["weight"] <= 1 and st["guess"] and st["grounded"]
    old = Persona.load(os.path.join(seeds, "Tom Whitaker"))
    with tempfile.TemporaryDirectory() as d:
        old.save(d)
        ident = json.load(open(os.path.join(d, "identity.json")))
        del ident["identity"]["stakes"]
        json.dump(ident, open(os.path.join(d, "identity.json"), "w"))
        assert Persona.load(d).identity.stakes == ()


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("ok", t.__name__)
    print(f"{len(tests)} passed")
