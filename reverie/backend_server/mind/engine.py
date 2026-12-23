"""Belief Engine stance arithmetic and starting weights.

Stance (reports/Sandbox world and persona architecture.md, Belief Engine):
    L = sum_i p_i * ln(1 + s_i * gamma_i),   S = 2 * sigmoid(L) - 1  in [-1, 1]
gamma = anchoring for seed arguments, uptake for arguments heard from others,
SELF_GAMMA for the resident's own statements (they are not evidence; see GEM
note in the same report). The model never writes a stance number.

What one speaker said in one conversation is one piece of evidence: the points the resident took in
from them on one side (same source_person, memory_ids and polarity) combine by noisy-OR of their
strengths, s = trust * (1 - prod(1 - s_i)), where trust is the resident's own trust in that speaker
from the same review (Argument.trust; None, as in older saves, counts as 1). Every point stays an
Argument of its own, for display and for reweighing.
"""
import math

from .layers import OTHER, SEED, SELF, TOPICS, Weights

SELF_GAMMA = 0.0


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
        s = (1 if xs[0].trust is None else xs[0].trust) * (1 - math.prod(1 - a.strength * c(a) for a in xs))
        out.append(pol * math.log1p(s * w.uptake))
    return out


def log_odds(args, w, topic=None, care=None):
    return sum(evidence([a for a in args if topic is None or a.topic == topic], w, care))


def stance(args, w, topic=None, extra=0.0, care=None):
    """Private stance in [-1, 1]. topic=None gives the headline over all sub-claims.
    extra: further log-odds, e.g. the causal model's term (causal.causal_log_odds)."""
    return 2.0 / (1.0 + math.exp(-(log_odds(args, w, topic, care) + extra))) - 1.0


def public_stance(private, room_avg, conformity):
    """What the resident says in public: private shrunk toward the room by `conformity`."""
    return private + conformity * (room_avg - private)


def starting_weights(big_five, stakes, messenger_trust, drift_cap=0.02):
    """UNCALIBRATED FIRST GUESS (B3): Big Five + stakes -> weights.

    To be fitted on DEBATE group-discussion data; not a finding.
    big_five: O, C, E, A, N in [0, 1]. stakes: topic -> 0..1.
    """
    o, a, n = big_five["O"], big_five["A"], big_five["N"]
    top_stake = max(stakes.values(), default=0.0)
    return Weights(
        anchoring=round(0.5 + 1.5 * (1 - o) + 1.0 * top_stake, 3),  # 0.5..3.0
        # 0.1..0.35. Calibrated to persuasion studies (reports/research/Emotion and persuasion calibration.md
        # 4a): one engaged conversation moves a stance 0.02-0.06 on -1..1, about 0.2 at most and rarely.
        # Near S = 0, dS = 0.5 * ln(1 + s * uptake); a typical review (2-3 points at 0.3-0.7 from one speaker,
        # trust 0.5) gives s = 0.33-0.45, so 0.02-0.06 needs uptake about 0.1-0.35. A fully convinced point
        # from a fully trusted speaker (s = 1) moves an open mind (0.35) about 0.15. Was 0.5 + 2 * O, which
        # moved residents 0.1-0.3 per conversation. Still a first guess; fit to DEBATE data.
        uptake=round(0.1 + 0.25 * o, 3),
        confidence_gate=round(0.8 * (1 - o), 3),  # 0..0.8
        conformity=round(0.6 * a, 3),  # 0..0.6
        reactivity=round(0.3 + 0.7 * n, 3),  # 0.3..1.0
        drift_cap=drift_cap,
        messenger_trust=dict(messenger_trust),
        stakes_weight={t: stakes.get(t, 0.0) for t in TOPICS},
    )


# --- probabilistic reading --------------------------------------------------
# The stance is a log-odds sum L, so it reads naturally as a distribution: ordered logit over the
# 7-step scale, P(step <= k) = sigmoid((cut_k - L) / NOISE). ponytail: cuts sit midway between the
# steps' stance values (governor.WORD_STANCE) and NOISE = 0.3 (at 1 the distribution is nearly flat,
# far less consistent than people re-asked); fit both to polls and test-retest data.
NOISE = 0.3
STEP_NAMES = ("strongly against", "against", "leaning against", "undecided", "leaning for", "for", "strongly for")
GALLUP = ("Strongly oppose", "Somewhat oppose", "Somewhat favor", "Strongly favor")
_logit = lambda s: math.log((1 + s) / (1 - s))
STEP_CUTS = tuple(_logit(s) for s in (-0.75, -0.45, -0.15, 0.15, 0.45, 0.75))
GALLUP_CUTS = tuple(_logit(s) for s in (-0.5, 0.0, 0.5))   # no "no opinion": Gallup had 3%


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
