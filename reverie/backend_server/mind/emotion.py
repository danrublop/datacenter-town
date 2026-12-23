"""Emotion (step 6 of reports/Memory graph and emotion plan.md), as harness structure, like a body: it shapes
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

Mostly UNCALIBRATED: the constants are first guesses from reports/research/Emotion and persuasion
calibration.md; STIRRED_AT and HEATED_AT are set by mind/heat_check.py.
"""
import random, re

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


# --- the resident's arousal --------------------------------------------------------------------------
# Sources: reports/research/Emotion and persuasion calibration.md (section numbers below). The evidence gives
# directions, not weights: every number is a first guess unless it says otherwise.
LATEST = 0.6          # room temperature: each older line counts this much less than the next
BASELINE = 0.2        # resting arousal = BASELINE x reactivity
STAKE_AT = 0.633      # a line this similar to a stake starts to hit it (on-topic lines run ~0.6 vs reasons, graph.py)
HALF_LIFE_MIN = 60    # irritation: game minutes to fall halfway back to baseline (section 5; Verduyn & Lavrijsen 2015)
STAKE_HALF_LIFE_MIN = 150   # stake-linked anger, anxiety or sadness: 120-180 min (section 5; Sentipolis uses 120)
LINE_HALF = 6         # turns heard for arousal to fall halfway back inside one conversation, where game time stands
                      # still (~4 min of talk; anger recovery takes minutes, Glynn et al. 2002; Emotion calibration and
                      # effects.md section 2). Was 3; heat_check with own lines dropped: 3, 6, 8, 10 -> heated 3.6,
                      # 4.3, 4.3, 4.8%, so 6 leaves the most room for stake hits, which heat_check lacks
# Set by distribution (research report section 5: a normal day >= 80-85% calm, 10-15% stirred, <= 3-5% heated),
# by mind/heat_check.py with mind/classify.py on the 244 turns of data/stability/*.jsonl, Dec 2026: 0.3 / 0.65 gave
# 84.4% calm, 13.5% stirred, 2.0% heated (0.4 / 0.7 gave 91.4 / 7.8 / 0.8). Rechecked Dec 22 on 393 turns, with the
# resident's own lines out of the room and LINE_HALF 6: 84.7 / 10.9 / 4.3, still on target, not refitted. Those turns have no stake term (it needs
# embeddings), so heated is kept low to leave room for stake hits. The hand labels of the same lines read 83% calm,
# 16% stirred, 0.4% heated. Rerun heat_check.py with stakes, and on real meeting transcripts, before trusting them.
STIRRED_AT, HEATED_AT = 0.3, 0.65
SKIP_AT_HEATED, SKIP_AT_MAX = 0.3, 0.8   # P(skip the inner loop) at HEATED_AT and at 1.0 (section 1.9, change 2)
SADNESS_WEIGHT = 0.5  # sadness is low-arousal and should rarely reach heated (section 1.3, 1.9)
ANGER_UPTAKE = 0.75   # weight of the provoker's points while angry at them: anger has ~no average attitude effect
                      # (Walter et al. 2018, r = -0.03), so most of it moves to trust (Emotion calibration and
                      # effects.md section 3). Was 0.5. Read by the review through DeskHook.uptake.
TRUST_NUDGE = 0.05    # trust step, once per talk: down toward a speaker uncivil to the resident (Mutz & Reeves 2005:
                      # about -0.3 SD on trust), up toward one who spoke to its stake (Kalla & Broockman 2020;
                      # Emotion calibration and effects.md section 3)
ANXIOUS_UPTAKE = 1.15 # afraid about a stake: more weight on trusted speakers' points on that stake's topic
                      # (Albertson & Gadarian 2015; MacKuen et al. 2010; same report, section 3)
HEARD_UPTAKE = 1.1    # a speaker who spoke civilly to one of the resident's stakes (Kalla & Broockman 2020; Santoro &
                      # Broockman 2022, small effects; same report, section 3)
UPTAKE_RANGE = (0.75, 1.2)   # every emotion multiplier stays inside this and so never flips a sign (same report, section 3)
ANGRY = ("anger", "disgust")   # disgust behaves like anger (section 1.3)
DISMISSIVE = re.compile(r"\b(whatever|who cares|don't care|get over it|you people|nonsense|ridiculous|"
                        r"you don't understand|grow up|naive|liar|lying|idiot|stupid|shut up|shame on you|"
                        r"all you want|should(?:'ve| have) stayed|can't stomach|clueless|fool\w*|selfish|pathetic|"
                        r"hypocrit\w*)\b", re.I)
# a clause: what's between sentence marks, dashes, or a ", but" / " and "; "you know" is filler, not "you"
CLAUSE = re.compile(r"[.!?;:\u2014]+|--|,\s*(?:but|and|so)\b|\s(?:but|and)\s", re.I)
FILLER = re.compile(r"\byou know\b|\byou see\b", re.I)
# STAND-IN phrase list for the process-unfairness cue (section 1.8: at real data-centre hearings anger is often
# about process). The phrases find the topic; the scorer's valence decides it is a complaint. Not validated.
PROCESS = re.compile(r"\b(rigged|behind closed doors|done deal|rubber[- ]stamp\w*|railroad\w*|rushed|"
                     r"no (?:one|body) (?:is |was )?listen\w*|nobody listen\w*|not listening|never asked us|"
                     r"without (?:any |proper |real )?(?:public |community )?(?:input|notice|say|hearing)|"
                     r"no (?:public )?(?:notice|say|input|hearing)|decided (?:already|before)|already decided|"
                     r"sold (?:us )?out|back ?room|in secret|secret deal|cut (?:it |us )?to two minutes)\b", re.I)
PROVOKED_MIN = 0.3    # a dismissal or process complaint provokes at least this much


def room_temperature(scores):
    """Arousal of the recent lines, weighted toward the latest. scores: oldest first."""
    if not scores:
        return 0.0
    ws = [LATEST ** (len(scores) - 1 - i) for i in range(len(scores))]
    return round(sum(w * s["arousal"] for w, s in zip(ws, scores)) / sum(ws), 3)


def addressed(line, me):
    """The line speaks to the resident: says "you" or its first name."""
    # ponytail: "you know, the developer lied" counts too; an appraisal of the target if that misfires often
    return bool(re.search(rf"\b(you|your|{re.escape(me.split()[0])})\b", line or "", re.I))


def aimed(line, me):
    """An insult or dismissal aimed at the resident: "you" (or its name) and a DISMISSIVE phrase in the same clause.
    An angry label plus "you" anywhere was 32 of 37 lines in a 3-day run, so a trust drop would have fired in most
    talks; anger at the developer or officials is not aimed either."""
    return any(addressed(c, me) and DISMISSIVE.search(c) for c in CLAUSE.split(FILLER.sub("", (line or "").replace("\u2019", "'"))))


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


# --- what arousal does to thinking (section 1.9) -----------------------------------------------------
# Stirred narrows what is offered (stake-linked cues first), not how much the resident thinks (ELM, Petty et al.
# 1981; arousal-biased competition). Heated skips the inner loop with a probability rising with arousal (acute
# stress costs working memory only g ~ -0.2, Shields 2016). Anger loses `search` (Valentino 2008, MacKuen 2010);
# fear keeps one step of search aimed at the threat (Albertson & Gadarian 2015). The emotion is the label of
# the line just heard: a stand-in for the resident's own, which nothing here measures.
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
