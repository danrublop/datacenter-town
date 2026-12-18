"""Build mind/personas/<name>/ for the 8 v1 residents from their scratch.json.

Run from reverie/backend_server:  python -m mind.seed_personas
Reads (never writes) environment/frontend_server/storage/base_the_ville_datacenter_n8.
Big Five, values, Kahan position, stakes, messenger trust and seed-argument
strengths below are hand-written GUESSES from the one-line v1 persona text,
not measured. Home and family are left null: the v2 town map is not designed.
"""
import json
import os

from .causal import ROOT, CausalGraph, Link
from .engine import starting_weights, stance
from .governor import Governor
from .layers import SEED, Argument, Disposition, Fact, Identity, Persona, Relations

HERE = os.path.dirname(os.path.abspath(__file__))
V1 = os.path.join(HERE, "..", "..", "..", "environment", "frontend_server", "storage",
                  "base_the_ville_datacenter_n8", "personas")
OUT = os.path.join(HERE, "personas")
NOTE = ("GUESS: Big Five, values, Kahan position, stakes, messenger trust, seed-argument strengths and "
        "starting weights are inferred from the v1 scratch.json one-liners and are uncalibrated. "
        "Home/family left null until the v2 town map exists.")

# name: (big_five O C E A N, values, kahan (hierarchy, individualism), institutional_trust,
#        stakes per topic, messenger trust, seed args [(topic, polarity, strength, claim)])
GUESSES = {
    "Aisha Rahman": (
        (.70, .80, .55, .50, .55), {"environment": .9, "fair_process": .6, "evidence": .7, "economic_growth": .3},
        (-.5, -.4), .4,
        {"water": .9, "environment": 1.0, "bills": .4, "jobs_tax": .2, "noise_property": .3, "developer": .6},
        {"council": .45, "developer": .2, "newspaper": .55, "neighbours": .55, "experts": .75, "advocates": .8, "union": .4},
        [("water", -1, .8, "Cooling would draw heavily on local water without binding limits."),
         ("environment", -1, .6, "Emissions and habitat loss are unaddressed in the proposal."),
         ("jobs_tax", +1, .3, "With binding protections the project could fund local services.")]),
    "Denise Brooks": (
        (.60, .65, .75, .70, .40), {"economic_growth": .8, "main_street": .9, "household_costs": .6, "environment": .4},
        (.2, .4), .55,
        {"jobs_tax": .9, "bills": .7, "water": .3, "environment": .2, "noise_property": .3, "developer": .4},
        {"council": .6, "developer": .5, "newspaper": .55, "neighbours": .7, "experts": .5, "advocates": .4, "union": .5},
        [("jobs_tax", +1, .9, "A bigger tax base helps keep Main Street alive."),
         ("jobs_tax", +1, .4, "Temporary construction crews bring customers to local shops."),
         ("bills", -1, .3, "Power bills for the shop could go up."),
         ("jobs_tax", -1, .15, "The long-run customer mix may not favour local shops.")]),
    "Elena Chen": (
        (.75, .85, .30, .50, .35), {"evidence": 1.0, "grid_reliability": .9, "household_costs": .5, "economic_growth": .5},
        (.1, .1), .6,
        {"bills": .8, "water": .3, "jobs_tax": .3, "environment": .4, "noise_property": .2, "developer": .5},
        {"council": .5, "developer": .35, "newspaper": .4, "neighbours": .4, "experts": .85, "advocates": .35, "union": .4},
        [("bills", -1, .3, "Unstudied load growth could raise ratepayer costs."),
         ("jobs_tax", +1, .3, "A large firm load can help fund grid upgrades if interconnection is planned.")]),
    "Luis Hernandez": (
        (.40, .70, .50, .60, .45), {"jobs_labor": 1.0, "fair_wages": .9, "loyalty": .7, "environment": .3},
        (.1, -.3), .5,
        {"jobs_tax": 1.0, "bills": .5, "water": .2, "environment": .2, "noise_property": .3, "developer": .6},
        {"council": .5, "developer": .4, "newspaper": .45, "neighbours": .6, "experts": .45, "advocates": .35, "union": .9},
        [("jobs_tax", +1, .6, "A big build means construction work for union members."),
         ("developer", -1, .4, "No firm local-hire or prevailing-wage commitment yet.")]),
    "Marcus Williams": (
        (.60, .60, .80, .35, .50), {"fair_process": 1.0, "local_voice": .9, "environment": .6, "economic_growth": .3},
        (-.6, -.7), .3,
        {"developer": 1.0, "bills": .6, "water": .5, "environment": .5, "jobs_tax": .4, "noise_property": .4},
        {"council": .35, "developer": .1, "newspaper": .5, "neighbours": .8, "experts": .5, "advocates": .7, "union": .6},
        [("developer", -1, .8, "The process is rushed and outside corporate power sidelines residents."),
         ("bills", -1, .4, "Residents may end up paying for the grid upgrades."),
         ("jobs_tax", +1, .2, "Some local jobs could come with the project.")]),
    "Maya Okonkwo": (
        (.80, .60, .85, .55, .25), {"economic_growth": 1.0, "innovation": 1.0, "environment": .4, "fair_process": .4},
        (.3, .6), .6,
        {"jobs_tax": 1.0, "developer": .5, "bills": .3, "water": .3, "environment": .3, "noise_property": .2},
        {"council": .6, "developer": .7, "newspaper": .5, "neighbours": .5, "experts": .7, "advocates": .3, "union": .45},
        [("jobs_tax", +1, .9, "It brings high-skill jobs and investment to the region."),
         ("jobs_tax", +1, .6, "Modern infrastructure attracts talent and puts the town on the map."),
         ("water", -1, .2, "Cooling water use is a real cost to manage.")]),
    "Rachel Nguyen": (
        (.65, .70, .45, .80, .50), {"schools": 1.0, "household_costs": .9, "family": 1.0, "environment": .5},
        (-.1, -.2), .5,
        {"bills": .9, "jobs_tax": .8, "water": .4, "environment": .4, "noise_property": .4, "developer": .4},
        {"council": .55, "developer": .35, "newspaper": .55, "neighbours": .7, "experts": .6, "advocates": .5, "union": .45},
        [("jobs_tax", +1, .3, "Tax revenue could fund the schools."),
         ("bills", -1, .3, "Higher electricity rates would squeeze family budgets.")]),
    "Tom Whitaker": (
        (.25, .65, .50, .35, .55), {"property": 1.0, "quiet": .8, "household_costs": .8, "tradition": .7},
        (.4, .5), .4,
        {"noise_property": 1.0, "bills": .8, "water": .4, "jobs_tax": .3, "environment": .3, "developer": .5},
        {"council": .45, "developer": .2, "newspaper": .5, "neighbours": .8, "experts": .4, "advocates": .3, "union": .4},
        [("noise_property", -1, .7, "Industrial noise would hurt nearby property values."),
         ("bills", -1, .5, "Utility rates would go up."),
         ("jobs_tax", +1, .2, "It might lower property taxes.")]),
}

# GUESS: cause-and-effect beliefs each resident holds beyond the town's shared prior
# (causal.BASE_LINKS), from their background: (from, to, sign, strength, confidence).
PRIORS = {
    "Aisha Rahman": [(ROOT, "water use", +1, .9, .9), ("water use", "aquifer level", -1, .8, .8),
                     ("power demand", "emissions", +1, .8, .8)],
    "Denise Brooks": [("construction jobs", "local business", +1, .6, .7), (ROOT, "tax revenue", +1, .8, .7)],
    "Elena Chen": [("power demand", "grid upgrades", +1, .9, .9), ("grid upgrades", "electric bills", +1, .6, .7)],
    "Luis Hernandez": [(ROOT, "construction jobs", +1, .9, .9), (ROOT, "permanent jobs", +1, .4, .6)],
    "Marcus Williams": [(ROOT, "community benefits", +1, .4, .1)],
    "Maya Okonkwo": [(ROOT, "permanent jobs", +1, .6, .7), (ROOT, "community benefits", +1, .5, .6)],
    "Rachel Nguyen": [(ROOT, "tax revenue", +1, .7, .6), ("grid upgrades", "electric bills", +1, .6, .6)],
    "Tom Whitaker": [(ROOT, "noise", +1, .7, .7), ("noise", "property values", -1, .7, .8)],
}


def causal_prior(name):
    g = CausalGraph.base()
    for src, dst, sign, st, conf in PRIORS.get(name, []):
        g.add(Link(src, dst, sign, st, conf))
    return g


TWIN = os.path.join(HERE, "twin_picks.json")
PLACES = os.path.join(HERE, "..", "..", "..", "environment", "frontend_server", "static_dirs", "assets",
                      "stony_brook", "places.json")


def home_of(name):
    """Their house on the Stony Brook map, as world:sector, or None before the map is built."""
    if not os.path.exists(PLACES):
        return None
    for place, p in json.load(open(PLACES)).items():
        if p.get("kind") == "home" and p.get("owner") == name:
            return f"Stony Brook:{place}"
    return None
TWIN_NOTE = ("Big Five, value ratings (24 Agentic and Communal Values items + green score) and self-description "
             "come from a real Twin-2K-500 respondent (see disposition.grounding). GUESS: Kahan position, "
             "institutional trust, stakes, messenger trust, seed arguments, causal priors and the mapping from "
             "Big Five to weights. Home/family left null until the v2 town map exists.")


def build(name):
    with open(os.path.join(V1, name, "bootstrap_memory", "scratch.json")) as f:
        s = json.load(f)
    bf, values, (hier, indiv), inst, stakes, messengers, seeds = GUESSES[name]
    big_five = dict(zip("OCEAN", bf))
    twin = json.load(open(TWIN)).get(name) if os.path.exists(TWIN) else None
    grounding, words, note = {}, None, NOTE
    if twin:   # a real respondent replaces the guessed personality and values
        big_five, values, words, note = twin["big_five"], twin["values"], twin["own_words"], TWIN_NOTE
        grounding = {"dataset": json.load(open(TWIN))["_source"], "respondent": twin["pid"],
                     **{k: twin[k] for k in ("age_band", "sex", "education", "employment", "party", "ideology",
                                             "region", "household", "risk_aversion", "trust_game_sent",
                                             "individualism")}}
    identity = Identity(name=s["name"], age=s["age"], occupation=s["learned"].split(".")[0],
                        background=s["learned"], traits=tuple(t.strip() for t in s["innate"].split(",")),
                        routine=s["lifestyle"], self_description=words,
                        home=home_of(name))
    weights = starting_weights(big_five, stakes, messengers)
    others = [n for n in GUESSES if n != name]
    relations = Relations({n: {"trust": 0.5, "closeness": 0.0} for n in others}, dict(messengers))
    args = [Argument(topic, c, pol, st, SEED, source_person=name, memory_ids=("scratch.currently",))
            for topic, pol, st, c in seeds]
    knowledge = [Fact("A datacenter has been proposed for the Ville.", "scratch.json currently", None, 1.0,
                      ("scratch.currently",))]
    return Persona(identity, Disposition(big_five, values, {"hierarchy": hier, "individualism": indiv}, inst,
                                         grounding=grounding),
                   weights, relations, args, [], knowledge, note=note, causal=causal_prior(name))


if __name__ == "__main__":
    for name in GUESSES:
        p = build(name)
        p.save(os.path.join(OUT, name))
        print(f"{name:16s} stance from arguments {stance(p.arguments, p.weights):+.2f}"
              f"  with causal model {Governor(p).stance():+.2f}")
