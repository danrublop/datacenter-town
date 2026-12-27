"""Emotion as harness structure, like a body: it shapes
what is offered and how much thinking capacity there is, and says plainly how the resident feels. It never
writes a line or a belief.

  room temperature   every line said is scored for arousal (0 calm .. 1 heated), valence (-1 .. 1) and an
                     emotion label by a scorer that is NOT the residents' model (injectable: score(line) ->
                     {"arousal", "valence", "label"}; the real one is mind/classify.py); the room is the recent
                     lines, weighted toward the latest.
  arousal            baseline(reactivity) + room x reactivity + a ramped stake hit + provocation (aimed
                     insults or dismissal, or a complaint that the process is unfair), never below what was
                     carried over, which decays per line heard and, between conversations, by game time.
  budget             stirred narrows what is offered (stake-linked cues first); heated may skip the inner loop;
                     anger loses search; a plain felt-state line. The resident may still choose to stay calm.

Mostly UNCALIBRATED: the constants are first guesses from persuasion research; STIRRED_AT and HEATED_AT were set on hand-labelled lines.
"""
import random, re

LABELS = ("anger", "fear", "sadness", "disgust", "joy", "surprise", "neutral")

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


LATEST = 0.6
BASELINE = 0.2
STAKE_AT = 0.633
HALF_LIFE_MIN = 60
STAKE_HALF_LIFE_MIN = 150
LINE_HALF = 6
STIRRED_AT, HEATED_AT = 0.3, 0.65
SKIP_AT_HEATED, SKIP_AT_MAX = 0.3, 0.8
SADNESS_WEIGHT = 0.5
ANGER_UPTAKE = 0.75
ANXIOUS_UPTAKE = 1.15
HEARD_UPTAKE = 1.1
UPTAKE_RANGE = (0.75, 1.2)
ANGRY = ("anger", "disgust")
DISMISSIVE = re.compile(r"\b(whatever|who cares|don't care|get over it|you people|nonsense|ridiculous|"
                        r"you don't understand|grow up|naive|liar|lying|idiot|stupid|shut up|shame on you|"
                        r"all you want|should(?:'ve| have) stayed|can't stomach|clueless|fool\w*|selfish|pathetic|"
                        r"hypocrit\w*)\b", re.I)
CLAUSE = re.compile(r"[.!?;:\u2014]+|--|,\s*(?:but|and|so)\b|\s(?:but|and)\s", re.I)
GENERIC_YOU = re.compile(r"(?<!do )(?<!did )(?<!don't )\byou (?:know|see)\b|"
                         r"\byou (?:can't|cannot|can never|can|could|never|just|'d|would) (?:just )?"
                         r"(?:trust|know|tell|say|believe|imagine|count on|rely on)\b", re.I)
PROCESS = re.compile(r"\b(rigged|behind closed doors|done deal|rubber[- ]stamp\w*|railroad\w*|rushed|"
                     r"no (?:one|body) (?:is |was )?listen\w*|nobody listen\w*|not listening|never asked us|"
                     r"without (?:any |proper |real )?(?:public |community )?(?:input|notice|say|hearing)|"
                     r"no (?:public )?(?:notice|say|input|hearing)|decided (?:already|before)|already decided|"
                     r"sold (?:us )?out|back ?room|in secret|secret deal|cut (?:it |us )?to two minutes)\b", re.I)
PROVOKED_MIN = 0.3


def room_temperature(scores):
    """Arousal of the recent lines, weighted toward the latest. scores: oldest first."""
    if not scores:
        return 0.0
    ws = [LATEST ** (len(scores) - 1 - i) for i in range(len(scores))]
    return round(sum(w * s["arousal"] for w, s in zip(ws, scores)) / sum(ws), 3)


def addressed(line, me):
    """The line speaks to the resident: says "you" (not "you know" or a "you" that means anyone) or its first name."""
    line = GENERIC_YOU.sub("", (line or "").replace("\u2019", "'"))
    return bool(re.search(rf"\b(you|your|{re.escape(me.split()[0])})\b", line, re.I))


def aimed(line, me):
    """An insult or dismissal aimed at the resident: "you" (or its name) and a DISMISSIVE phrase in the same clause.
    An angry label plus "you" anywhere was 32 of 37 lines in a 3-day run, so a trust drop would have fired in most
    talks; anger at the developer or officials is not aimed either."""
    return any(addressed(c, me) and DISMISSIVE.search(c) for c in CLAUSE.split((line or "").replace("\u2019", "'")))


def provocation(line, me, score):
    """An angry or dismissive line aimed at the resident, or a complaint that the process is unfair (aimed or not)."""
    line = line or ""
    out = 0.0
    if PROCESS.search(line) and score["valence"] <= 0:
        out = max(PROVOKED_MIN, score["arousal"])
    if aimed(line, me):
        out = max(out, PROVOKED_MIN if DISMISSIVE.search(line) else 0.0, score["arousal"])
    return round(out, 3)


def baseline(reactivity):
    return BASELINE * reactivity


def carried(level, minutes, reactivity, half_life=HALF_LIFE_MIN, lines=0):
    """What's left of an earlier arousal after `minutes` and `lines` heard since (toward the resident's baseline)."""
    b = baseline(reactivity)
    return b + (level - b) * 0.5 ** (max(0.0, minutes) / half_life + lines / LINE_HALF)


def stake_term(cos, weight, reactivity):
    """A stake hit ramps up from STAKE_AT (nothing) to a perfect match (its full weight), scaled by reactivity."""
    return weight * max(0.0, (cos - STAKE_AT) / (1 - STAKE_AT)) * reactivity


def arousal(reactivity, room, stake_hit, stake_weight, provoked, before=0.0, label="neutral"):
    """(level 0..1, its parts). stake_hit: cosine of the stake picked; before: carried-over arousal (decayed)."""
    damp = SADNESS_WEIGHT if label == "sadness" else 1.0
    parts = {"baseline": baseline(reactivity), "room": room * reactivity * damp,
             "stake": stake_term(stake_hit, stake_weight, reactivity) * damp, "provocation": provoked}
    parts = {k: round(v, 3) for k, v in parts.items()}
    return round(min(1.0, max(sum(parts.values()), before)), 3), parts


def half_life(parts, label):
    """How slowly this arousal fades once the talk is over: longer when a stake is in it (section 5)."""
    return STAKE_HALF_LIFE_MIN if parts["stake"] > 0 and label in ANGRY + ("fear", "sadness") else HALF_LIFE_MIN


FELT = {"anger": ("You feel annoyed.", "You feel angry."), "fear": ("You feel uneasy.", "You feel afraid."),
        "sadness": ("You feel sad.", "You feel very low."), None: ("You feel tense.", "You feel worked up.")}


def p_skip(level):
    if level < HEATED_AT:
        return 0.0
    return SKIP_AT_HEATED + (SKIP_AT_MAX - SKIP_AT_HEATED) * (level - HEATED_AT) / (1 - HEATED_AT)


def budget(level, label="neutral", seed=None):
    """{state, max_inner, think, max_cues, stake_first, stake_only, search, felt, p_skip, skipped}.
    search: True, False, or "stake" (search allowed, but aimed at the stake or threat). seed: for the heated
    coin, so a run can be replayed (defaults to the level and label)."""
    angry = label in ANGRY
    felt = FELT.get("anger" if angry else label, FELT[None])
    if level >= HEATED_AT:
        p = round(p_skip(level), 3)
        skipped = random.Random(f"{level}|{label}" if seed is None else seed).random() < p
        return {"state": "heated", "max_inner": 0 if skipped else 1, "think": not skipped, "max_cues": 1,
                "stake_first": True, "stake_only": True, "search": False if angry or skipped else "stake",
                "felt": felt[1], "p_skip": p, "skipped": skipped}
    if level >= STIRRED_AT:
        return {"state": "stirred", "max_inner": 3, "think": True, "max_cues": 2, "stake_first": True,
                "stake_only": False, "search": not angry, "felt": felt[0], "p_skip": 0.0, "skipped": False}
    return {"state": "calm", "max_inner": 3, "think": True, "max_cues": 3, "stake_first": False, "stake_only": False,
            "search": True, "felt": None, "p_skip": 0.0, "skipped": False}


def uptake(state, aimed):
    """ANGER_UPTAKE for the points of a speaker the resident is worked up at (a line aimed at it, angry or
    dismissive, while stirred or heated), else 1.0. Anger at a third party or the process does not count."""
    return ANGER_UPTAKE if state != "calm" and aimed else 1.0
