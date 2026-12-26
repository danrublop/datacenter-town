"""Belief Engine stance arithmetic and starting weights.

Stance:
    L = sum_i p_i * ln(1 + s_i * gamma_i),   S = 2 * sigmoid(L) - 1  in [-1, 1]
gamma = anchoring for seed arguments, uptake for arguments heard from others,
SELF_GAMMA for the resident's own statements (they are not evidence; see GEM
note in the same report). The model never writes a stance number.

What one speaker said in one conversation is one piece of evidence: the points the resident took in
from them on one side (same source_person, memory_ids and polarity) combine by noisy-OR of their
strengths, s = trust_weight(trust) * (1 - prod(1 - s_i)), where trust is the resident's own trust in that
speaker after that talk (Argument.trust; None, as in older saves, weighs 1). A mind saved without seeded priors
(v1 and older runs) keeps the weight it ran on: the trust itself. Every point stays an
Argument of its own, for display and for reweighing.
"""
import math

from .layers import OTHER, SEED, SELF, TOPICS, Weights

SELF_GAMMA = 0.0
TRUST_SLOPE = 0.73
ANCHORING = 2.1
UPTAKE, UPTAKE_SPREAD, UPTAKE_RANGE = 0.24, 0.35, (0.08, 0.7)
SURVEY = {"O": (0.6875, 0.1737), "A": (0.7255, 0.172), "N": (0.4287, 0.2505), "trust_game": (48.474, 31.368)}


def z(key, x):
    """x as a standard score against the 2,058 Twin-2K-500 respondents (SURVEY: mean, SD from their wave scores)."""
    mean, sd = SURVEY[key]
    return 0.0 if x is None else (x - mean) / sd


def logistic(x):
    return 1.0 / (1.0 + math.exp(-x))


def trust_weight(trust):
    """How much a speaker's points count for their trust: 0.78, 1 and 1.22 at trust 0.2, 0.5 and 0.8."""
    return 1.0 if trust is None else 1 + TRUST_SLOPE * (trust - 0.5)


def gamma(arg, w):
    if arg.source_role == SEED:
        return w.anchoring
    if arg.source_role == SELF:
        return SELF_GAMMA
    return w.uptake


def evidence(args, w, care=None):
    """[signed log-odds term] per piece of evidence (see the module note). care: topic -> 0..1, how much the
    resident cares about each topic (causal.topic_care); it scales a point's strength, so it can only shrink a term,
    never flip its sign. None: every topic counts fully."""
    c = lambda a: 1.0 if care is None else care.get(a.topic, 1.0)
    out, groups = [], {}
    for a in args:
        if a.source_role == OTHER and a.source_person:
            groups.setdefault((a.source_person, tuple(a.memory_ids), a.polarity), []).append(a)
        else:
            out.append(a.polarity * math.log1p(a.strength * c(a) * gamma(a, w)))
    for (_, _, pol), xs in groups.items():
        t = xs[0].trust
        s = (trust_weight(t) if w.prior or t is None else t) * (1 - math.prod(1 - a.strength * c(a) for a in xs))
        out.append(pol * math.log1p(s * w.uptake))
    return out


def log_odds(args, w, topic=None, care=None):
    return sum(evidence([a for a in args if topic is None or a.topic == topic], w, care))


def stance(args, w, topic=None, extra=0.0, care=None):
    """Private stance in [-1, 1]. topic=None gives the headline over all sub-claims.
    extra: further log-odds, e.g. the causal model's term (causal.causal_log_odds)."""
    return 2.0 / (1.0 + math.exp(-(log_odds(args, w, topic, care) + extra))) - 1.0


def starting_weights(big_five, stakes, messenger_trust, drift_cap=0.02, prior=None):
    """A persona's weights. prior {persona_strength, draw_seed, draw}: v2's seeded priors; None: the first guess, which v1 and older runs keep."""
    o, n = big_five["O"], big_five["N"]
    if prior:
        strength, (low, high) = prior["persona_strength"], UPTAKE_RANGE
        anchoring = ANCHORING
        uptake = max(low, min(high, UPTAKE * math.exp(strength * 0.05 * z("O", o) + UPTAKE_SPREAD * prior["draw"])))
        reactivity = max(0.3, min(1.0, 0.65 + strength * 0.12 * z("N", n)))
    else:
        anchoring = 0.5 + 1.5 * (1 - o) + max(stakes.values(), default=0.0)
        uptake, reactivity = 0.1 + 0.25 * o, 0.3 + 0.7 * n
    return Weights(
        anchoring=round(anchoring, 3),
        uptake=round(uptake, 3),
        reactivity=round(reactivity, 3),
        drift_cap=drift_cap,
        messenger_trust=dict(messenger_trust),
        stakes_weight={t: stakes.get(t, 0.0) for t in TOPICS},
        prior=prior,
    )


NOISE = 0.3
STEP_NAMES = ("strongly against", "against", "leaning against", "undecided", "leaning for", "for", "strongly for")
GALLUP = ("Strongly oppose", "Somewhat oppose", "Somewhat favor", "Strongly favor")
_logit = lambda s: math.log((1 + s) / (1 - s))
STEP_CUTS = tuple(_logit(s) for s in (-0.75, -0.45, -0.15, 0.15, 0.45, 0.75))
GALLUP_CUTS = tuple(_logit(s) for s in (-0.5, 0.0, 0.5))


def ordered(L, cuts, names):
    sig = lambda x: 1.0 / (1.0 + math.exp(-x))
    cdf = [sig((c - L) / NOISE) for c in cuts] + [1.0]
    return {n: round(hi - lo, 4) for n, lo, hi in zip(names, [0.0] + cdf[:-1], cdf)}


def ambivalence(pro, con):
    """Griffin's index on the summed for and against log-odds: high when both sides are strong
    and close (torn), low when one side dominates or there is little either way (indifferent)."""
    return round((pro + con) / 2 - abs(pro - con), 4)


def reading(args, w, extra=0.0, care=None):
    """A stance as a distribution: p(for), the 7-step and Gallup answer distributions, ambivalence."""
    parts = evidence(args, w, care) + [extra]
    pro, con = sum(x for x in parts if x > 0), -sum(x for x in parts if x < 0)
    L = pro - con
    return {"stance": round(2.0 / (1.0 + math.exp(-L)) - 1.0, 4), "p_for": round(1.0 / (1.0 + math.exp(-L)), 4),
            "steps": ordered(L, STEP_CUTS, STEP_NAMES), "gallup": ordered(L, GALLUP_CUTS, GALLUP),
            "ambivalence": ambivalence(pro, con)}
