"""Tests for the v2 mind package. Run from reverie/backend_server:
    python -m pytest mind/test_mind.py     or     python mind/test_mind.py
"""
import dataclasses
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mind.engine import public_stance, stance, starting_weights  # noqa: E402
from mind.governor import MAX_TRUST_STEP, Governor, Rejected  # noqa: E402
from mind.causal import ROOT, CausalGraph, Link, causal_log_odds  # noqa: E402
from mind.layers import OTHER, SEED, SELF, Argument, Disposition, Identity, Persona, Relations  # noqa: E402

TOPICS = {"water": 1.0, "bills": 1.0, "jobs_tax": 1.0}
MSG = {"neighbours": 1.0}


def make(o=0.5, a=0.5, n=0.5, seeds=((-1, 0.6),), **w):
    big_five = {"O": o, "C": 0.5, "E": 0.5, "A": a, "N": n}
    weights = dataclasses.replace(starting_weights(big_five, TOPICS, MSG), **w)
    args = [Argument("water", "seed claim", p, s, SEED, memory_ids=("m0",)) for p, s in seeds]
    return Persona(Identity("Test Person", 40, "tester", "bg"),
                   Disposition(big_five, {"environment": 0.9}, {"hierarchy": 0, "individualism": 0}),
                   weights, Relations({"Ann": {"trust": 1.0, "closeness": 0.0}}, dict(MSG)), args)


def heard(polarity=+1, strength=1.0, mem="m1", role=OTHER):
    return Argument("water", "heard claim", polarity, strength, role, source_person="Ann", memory_ids=(mem,))


def test_l0_is_immutable():
    p = make()
    try:
        p.identity.name = "Someone Else"
        assert False, "frozen Identity accepted a write"
    except dataclasses.FrozenInstanceError:
        pass
    g = Governor(p)
    for layer in ("L0", "L1"):
        try:
            g.write(layer, "name", "x", causes=["m9"])
            assert False
        except Rejected:
            pass
    assert p.identity.name == "Test Person"
    assert g.log[0]["ok"] is False and g.log[0]["causes"] == ["m9"]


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
    assert t["ambivalence"] > c["ambivalence"]                       # torn is not the same as indifferent
    assert f["p_for"] < 0.2 and f["gallup"]["Strongly oppose"] > f["gallup"]["Strongly favor"]
    assert f["stance"] == round(stance(firm, w), 4)                  # same number as the point stance


def test_stance_signs_and_bounds():
    w = make().weights
    assert stance([], w) == 0.0
    pro = [Argument("water", "c", +1, 1.0, SEED)] * 50
    con = [Argument("water", "c", -1, 1.0, SEED)] * 50
    assert 0.99 < stance(pro, w) <= 1.0 and -1.0 <= stance(con, w) < -0.99
    assert abs(stance(pro[:3] + con[:3], w)) < 1e-12
    # anchoring scales seed arguments, uptake scales new ones
    seed, new = [Argument("water", "c", +1, 0.5, SEED)], [Argument("water", "c", +1, 0.5, OTHER)]
    hi_anchor = dataclasses.replace(w, anchoring=3.0, uptake=0.5)
    assert stance(seed, hi_anchor) > stance(new, hi_anchor) > 0
    # own statements are not evidence
    assert stance([Argument("water", "c", +1, 1.0, SELF)], w) == 0.0


def test_uptake_vs_anchoring():
    open_p = make(seeds=((-1, 0.6),), anchoring=0.8, uptake=2.5, confidence_gate=0.0)
    anchored = make(seeds=((-1, 0.6),), anchoring=3.0, uptake=0.6, confidence_gate=0.0)
    moves = []
    for p in (open_p, anchored):
        g = Governor(p)
        before = g.stance()
        g.hear(heard(+1, 1.0))
        moves.append(g.stance() - before)
    assert moves[0] > moves[1] > 0


def test_confidence_gate_drops_far_arguments():
    p = make(seeds=((-1, 1.0), (-1, 1.0)), confidence_gate=0.8)  # stance about -0.8
    g = Governor(p)
    assert g.stance() < -0.6
    assert g.hear(heard(+1, mem="far")) is None
    assert len(p.arguments) == 2 and g.log[-1]["ok"] is False and g.log[-1]["causes"] == ["far"]
    assert g.hear(heard(-1, mem="near")) is not None  # same side passes
    p2 = make(seeds=((-1, 1.0), (-1, 1.0)), confidence_gate=0.0)
    assert Governor(p2).hear(heard(+1)) is not None  # open person hears it


def test_messenger_trust_and_stakes_scale_strength():
    p = make()
    p.relations.people["Ann"]["trust"] = 0.5
    p.weights.stakes_weight["water"] = 0.4
    rec = Governor(p).hear(heard(-1, 1.0))
    assert abs(rec.strength - 0.2) < 1e-9
    stranger = Argument("water", "c", -1, 1.0, OTHER, source_type="neighbours")
    assert abs(Governor(p).hear(stranger).strength - 0.4) < 1e-9


def test_trust_steps_are_bounded():
    p = make()
    g = Governor(p)
    g.adjust_trust("Bob", -1, step=0.9)
    assert p.relations.people["Bob"]["trust"] == 0.5 - MAX_TRUST_STEP
    g.adjust_trust("neighbours", -1, step=5, kind="messenger")
    assert p.relations.messengers["neighbours"] == 1.0 - MAX_TRUST_STEP
    for _ in range(20):
        g.adjust_trust("Ann", +1)
    assert p.relations.people["Ann"]["trust"] == 1.0


def test_l1_drift_is_capped():
    p = make(drift_cap=0.02)
    g = Governor(p)
    g.nightly_drift(1, {"big_five.O": 0.9})
    g.nightly_drift(1, {"big_five.O": 0.9})  # second night same week: still capped from week start
    assert p.disposition.big_five["O"] == 0.52
    g.nightly_drift(2, {"big_five.O": 0.9})  # new week, new allowance
    assert p.disposition.big_five["O"] == 0.54
    try:
        g.nightly_drift(2, {"identity.name": 1})
        assert False
    except Rejected:
        pass


def test_public_vs_private_stance():
    assert public_stance(-0.6, 0.4, 0.0) == -0.6
    assert abs(public_stance(-0.6, 0.4, 0.5) - (-0.1)) < 1e-9
    p = make(conformity=0.5)
    g = Governor(p)
    private = g.stance()
    public = g.commit(room_avg=0.8, statement="I could live with it", causes=["m5"])
    assert public > private and g.stance() == private  # saying it did not change the belief
    assert p.stance_history[-1]["private"] != p.stance_history[-1]["public"]


def test_note_goal_and_logs_record_causes():
    p = make(reactivity=0.3)
    g = Governor(p, now="day1 09:00")
    assert g.note("m7", 10) == 1 + 9 * 0.3
    g.set_goal("attend the hearing", because="environment", causes=["m8"])
    try:
        g.set_goal("buy a boat", because="sailing")
        assert False
    except Rejected:
        pass
    g.hear(heard(-1, 0.5, mem="m10"))
    g.reconsider(causes=["m10"])
    hear_log = [e for e in g.log if e["action"] == "hear"][-1]
    assert hear_log["causes"] == ["m10"] and hear_log["old"] != hear_log["new"] and hear_log["t"] == "day1 09:00"
    assert g.log[1]["causes"] == ["m8"]


def test_save_load_round_trip():
    p = make()
    g = Governor(p)
    g.hear(heard(-1, 0.5))
    g.reconsider()
    with tempfile.TemporaryDirectory() as d:
        p.save(d)
        q = Persona.load(d)
    assert q == p


# --- causal graph ---------------------------------------------------------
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
    p = make()
    p.causal = g
    try:
        Governor(p).learn_link("c", "a", +1, .5, "Ann", memory_ids=["m3"])
        assert False
    except Rejected:
        pass


def test_care_weights_the_causal_term():
    g = CausalGraph([Link(ROOT, "aquifer level", -1, 1.0, 1.0)])   # the datacenter drains the aquifer
    assert causal_log_odds(g, {"water": 1.0}, {}) < causal_log_odds(g, {"water": 0.2}, {}) < 0
    assert causal_log_odds(g, {"water": 0.0}, {}) == 0.0
    assert causal_log_odds(g, {"water": 1.0}, {}, topic="bills") == 0.0


def test_values_ranked_within_person_and_topic_care_is_bounded():
    import re
    from mind import causal
    from mind.engine import evidence
    r = causal.normalised({"honesty": 1.0, "autonomy": 1.0, "wealth": 0.5, "power": 0.0})
    assert r == {"wealth": 1 / 3, "power": 0.0, "honesty": 5 / 6, "autonomy": 5 / 6}   # ties share a rank
    high = {k: 0.9 for k in causal.VALUE_KEYS}
    assert causal.normalised(high) == causal.normalised({k: 0.1 for k in causal.VALUE_KEYS})   # level doesn't matter
    for o in causal.OUTCOMES.values():
        assert abs(sum(o.values.values()) - 1) < 1e-9 and set(o.values) <= set(causal.VALUE_KEYS)
    # every value is mapped, or named in the "left unmapped" comment
    unmapped = re.search(r"Left unmapped[^:]*: ([^.]*)\.", open(causal.__file__).read().replace("\n#", "")).group(1)
    mapped = {v for o in causal.OUTCOMES.values() for v in o.values}
    assert mapped | {v.strip() for v in unmapped.split(",")} == set(causal.VALUE_KEYS) and not mapped & set(unmapped.split(", "))
    care = causal.topic_care({"water": 1.0, "bills": 0.0}, {"green": 1.0, "wealth": 0.0, "loyalty": 0.0})
    assert all(0 <= c <= 1 for c in care.values())
    w = starting_weights({"O": .5, "C": .5, "E": .5, "A": .5, "N": .5}, {"water": 1.0}, {})
    args = [Argument("water", "a", -1, 0.9, SEED), Argument("bills", "b", +1, 0.6, OTHER, "Ann", trust=1.0)]
    for x, y in zip(evidence(args, w, care), evidence(args, w)):   # care only shrinks a term, never flips it
        assert abs(x) <= abs(y) and x * y >= 0


def test_learn_link_new_firms_weakens_and_flips():
    p = make(seeds=())
    g = Governor(p)
    new = g.learn_link(ROOT, "aquifer level", -1, .8, "Ann", trust=1.0, memory_ids=["m1"])
    assert 0 < new.confidence < 1 and g.stance() < 0             # now expects the water to suffer
    firmer = g.learn_link(ROOT, "aquifer level", -1, .8, "Ann", trust=1.0, memory_ids=["m2"])
    assert firmer.confidence > new.confidence
    for i in range(30):                                            # steady contrary evidence
        last = g.learn_link(ROOT, "aquifer level", +1, .5, "Ann", trust=1.0, memory_ids=[f"x{i}"])
    assert last.sign == +1 and g.stance() > 0
    entry = g.log[0]
    assert entry["action"] == "learn_link" and entry["causes"] == ["m1"] and "stance" in entry["reason"]


def test_prior_links_resist_more_than_learned_ones():
    def moved(source):
        p = make(seeds=(), anchoring=3.0)
        p.causal = CausalGraph([Link(ROOT, "noise", +1, .5, .5, source)])
        return Governor(p).learn_link(ROOT, "noise", -1, .5, "Ann", trust=1.0).confidence
    assert moved("prior") > moved("Bob")                          # the prior lost less confidence


def test_causal_graph_saves_and_loads():
    p = make()
    p.causal = CausalGraph.base()
    Governor(p).learn_link(ROOT, "aquifer level", -1, .9, "Ann", memory_ids=["m5"])
    with tempfile.TemporaryDirectory() as d:
        p.save(d)
        q = Persona.load(d)
    assert q.causal == p.causal and q == p


def test_every_resident_has_grounded_placed_stakes():
    """Each seed resident has 2-4 stakes; each names real reasons and causal nodes, and real places."""
    import json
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
    with tempfile.TemporaryDirectory() as d:   # a save from before stakes existed still loads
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
