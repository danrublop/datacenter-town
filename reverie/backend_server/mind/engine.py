"""Belief Engine stance arithmetic and starting weights.

Stance (reports/Sandbox world and persona architecture.md, Belief Engine):
    L = sum_i p_i * ln(1 + s_i * gamma_i),   S = 2 * sigmoid(L) - 1  in [-1, 1]
gamma = anchoring for seed arguments, uptake for arguments heard from others,
SELF_GAMMA for the resident's own statements (they are not evidence; see GEM
note in the same report). The model never writes a stance number.
"""
import math

from .layers import SEED, SELF, TOPICS, Weights

SELF_GAMMA = 0.0


def gamma(arg, w):
    if arg.source_role == SEED:
        return w.anchoring
    if arg.source_role == SELF:
        return SELF_GAMMA
    return w.uptake


def log_odds(args, w, topic=None):
    return sum(a.polarity * math.log1p(a.strength * gamma(a, w))
               for a in args if topic is None or a.topic == topic)


def stance(args, w, topic=None, extra=0.0):
    """Private stance in [-1, 1]. topic=None gives the headline over all sub-claims.
    extra: further log-odds, e.g. the causal model's term (causal.causal_log_odds)."""
    return 2.0 / (1.0 + math.exp(-(log_odds(args, w, topic) + extra))) - 1.0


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
        uptake=round(0.5 + 2.0 * o, 3),  # 0.5..2.5
        confidence_gate=round(0.8 * (1 - o), 3),  # 0..0.8
        conformity=round(0.6 * a, 3),  # 0..0.6
        reactivity=round(0.3 + 0.7 * n, 3),  # 0.3..1.0
        drift_cap=drift_cap,
        messenger_trust=dict(messenger_trust),
        stakes_weight={t: stakes.get(t, 0.0) for t in TOPICS},
    )
