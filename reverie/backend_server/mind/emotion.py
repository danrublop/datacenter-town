"""Emotion, wiring only (step 6 of reports/Memory graph and emotion plan.md).

  room temperature   every line said is scored for arousal (0 calm .. 1 heated), valence (-1 .. 1) and an
                     emotion label by a scorer that is NOT the residents' model (injectable: score(line) ->
                     {"arousal", "valence", "label"}); the room is the recent lines, weighted toward the latest.
  arousal            baseline(reactivity) + room x reactivity + stake hit x stake weight + provocation,
                     never below what was carried over from before, which decays toward baseline between
                     conversations.
  budget             arousal narrows thinking (the plan's table): fewer inner steps, less or no thinking,
                     fewer cues (stake-linked first), and a plain felt-state line. It writes nothing the
                     resident says; the resident may still choose to stay calm.

UNCALIBRATED: every constant here is a first guess, to be fitted against real council transcripts (plan 5f).
"""
import re

LABELS = ("anger", "fear", "sadness", "disgust", "joy", "surprise", "neutral")

# --- STAND-IN scorer ---------------------------------------------------------------------------------
# NOT a classifier: a handful of hand-picked words so the wiring can run and be tested without installing
# models. Swap in a real one through DeskHook(score=...) before reading anything into the numbers.
_WORDS = {
    "anger": r"angry|furious|outrage\w*|ridiculous|nonsense|liar|lying|lies|stupid|idiot|shut up|how dare|sick of|fed up|damn|hell",
    "fear": r"afraid|scared|worried|worry|terrif\w*|frighten\w*|nervous|anxious|panic\w*|what if|danger\w*",
    "sadness": r"sad|lost|lose|losing|miss|hopeless|heartbroken|grief|cry\w*",
    "disgust": r"disgust\w*|gross|sickening|vile|shameful",
    "joy": r"glad|happy|great|wonderful|love|excited|thrilled|good news",
    "surprise": r"surpris\w*|wow|really\?|can't believe|unbelievable",
}
_RX = {k: re.compile(rf"\b({v})\b", re.I) for k, v in _WORDS.items()}
_VALENCE = {"anger": -0.7, "fear": -0.6, "sadness": -0.6, "disgust": -0.7, "joy": 0.7, "surprise": 0.1, "neutral": 0.0}


def stand_in_score(line):
    """STAND-IN (see above). Word hits, exclamation marks and shouted words raise arousal."""
    hits = {k: len(rx.findall(line or "")) for k, rx in _RX.items()}
    label = max(hits, key=hits.get) if any(hits.values()) else "neutral"
    shout = sum(w.isupper() and len(w) > 2 for w in re.findall(r"[A-Za-z']+", line or ""))
    arousal = 0.1 + 0.2 * sum(hits.values()) + 0.15 * (line or "").count("!") + 0.15 * shout
    return {"arousal": round(min(1.0, arousal), 3), "valence": _VALENCE[label], "label": label}


# --- the resident's arousal (all UNCALIBRATED) ---------------------------------------------------------
LATEST = 0.6          # room temperature: each older line counts this much less than the next
BASELINE = 0.2        # resting arousal = BASELINE x reactivity
STAKE_AT = 0.6        # a line this similar to a stake hits it (on-topic lines run ~0.6 vs reasons, graph.py)
HALF_LIFE_MIN = 60    # game minutes for carried-over arousal to fall halfway back to baseline
STIRRED_AT, HEATED_AT = 0.4, 0.7
DISMISSIVE = re.compile(r"\b(whatever|who cares|don't care|get over it|you people|nonsense|ridiculous|"
                        r"you don't understand|grow up|naive)\b", re.I)


def room_temperature(scores):
    """Arousal of the recent lines, weighted toward the latest. scores: oldest first."""
    if not scores:
        return 0.0
    ws = [LATEST ** (len(scores) - 1 - i) for i in range(len(scores))]
    return round(sum(w * s["arousal"] for w, s in zip(ws, scores)) / sum(ws), 3)


def provocation(line, me, score):
    """STAND-IN: an angry or dismissive line aimed at the resident (says "you" or its first name)."""
    aimed = re.search(rf"\b(you|your|{re.escape(me.split()[0])})\b", line or "", re.I)
    if not aimed:
        return 0.0
    if DISMISSIVE.search(line or ""):
        return round(max(0.3, score["arousal"]), 3)
    return score["arousal"] if score["label"] in ("anger", "disgust") else 0.0


def baseline(reactivity):
    return BASELINE * reactivity


def carried(level, minutes, reactivity):
    """What's left of an earlier arousal after `minutes` (toward the resident's baseline)."""
    b = baseline(reactivity)
    return b + (level - b) * 0.5 ** (max(0.0, minutes) / HALF_LIFE_MIN)


def arousal(reactivity, room, stake_hit, stake_weight, provoked, before=0.0):
    """(level 0..1, its parts). before: carried-over arousal (already decayed)."""
    parts = {"baseline": baseline(reactivity), "room": room * reactivity, "stake": stake_hit * stake_weight,
             "provocation": provoked}
    parts = {k: round(v, 3) for k, v in parts.items()}
    return round(min(1.0, max(sum(parts.values()), before)), 3), parts


# --- what arousal does to thinking (the plan's table) ------------------------------------------------
# UNVERIFIED: anger and anxiety differ (anger raises certainty and quick judgment, anxiety raises
# information seeking), so an anxious resident keeps `search` when stirred and an angry one loses it.
THINK_BUDGET_STIRRED = 1000   # tokens of thinking when stirred (llm.client.THINK_BUDGET is 4000)


def budget(level, label="neutral"):
    """{state, max_inner, think (True / a token budget / False), max_cues, stake_first, stake_only, search, felt}."""
    anxious = label in ("fear", "sadness")
    if level >= HEATED_AT:
        return {"state": "heated", "max_inner": 0, "think": False, "max_cues": 1, "stake_first": True,
                "stake_only": True, "search": False,
                "felt": "You're frightened; your heart is pounding." if anxious else "You're angry; your heart is pounding."}
    if level >= STIRRED_AT:
        return {"state": "stirred", "max_inner": 1, "think": THINK_BUDGET_STIRRED, "max_cues": 2, "stake_first": True,
                "stake_only": False, "search": anxious,
                "felt": "This is making you anxious." if anxious else "This is getting to you."}
    return {"state": "calm", "max_inner": 3, "think": True, "max_cues": 3, "stake_first": False, "stake_only": False,
            "search": True, "felt": None}
