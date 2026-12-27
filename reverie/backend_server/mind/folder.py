"""A resident's mind as a folder of markdown files it can read and write (stage 1).

    minds/<name>/
      me.md            who I am: own words, personality and values in plain words   (fixed)
      beliefs.md       where I stand on the datacenter, my numbered reasons        (from the mind)
      causes.md        what I think leads to what                                   (from the mind)
      changes.md       every change I made to my beliefs or trust, and why          (from the mind)
      people/<n>.md    who they are, my trust in them and why, then my own notes    (top from the mind,
                                                                                     notes mine)
      plans.md         what I mean to do                                            (mine)
      diary/<day>.md   what happened, in my words                                   (mine)

me.md, beliefs.md, causes.md and changes.md are rendered from the structured mind
(layers.Persona) every time and can't be written by the resident: identity stays fixed,
and beliefs change only through its own review (governor.self_review), so every change
stays measurable. Notes, plans and the diary are the resident's own text.
"""
import os
import re

from . import v2
from .causal import OUTCOMES, ROOT
from .engine import z
from .governor import TRUST_STEPS
from .layers import SEED
from .priors import _resident, likeness, trust_propensity

MINE = ("plans.md", "diary/", "people/")
NOTES = "## My notes"

BIG_FIVE = {
    "O": ("You prefer what's familiar and proven, and you take your time before changing your mind.",
          "You're curious and open to new ideas."),
    "C": ("You're relaxed about order and plans; you take things as they come.",
          "You're organized and careful; you follow through."),
    "E": ("You're quiet and private; you like your own company.", "You're outgoing and like being around people."),
    "A": ("You say plainly what you think and don't shy away from disagreement.",
          "You're warm and want to get along with people."),
    "N": ("You stay calm under pressure.", "You feel things strongly and notice what could go wrong."),
}
VALUE_WORDS = {"green": "the environment", "pleasure": "enjoying life", "wealth": "money and security",
               "influence": "having a say", "competence": "being good at what you do"}


def personality_words(big_five):
    """Plain-language description of the clearly high or low Big Five scores (0..1)."""
    out = []
    for k, (low, high) in BIG_FIVE.items():
        v = big_five.get(k)
        if v is not None and v <= 0.3:
            out.append(low)
        elif v is not None and v >= 0.7:
            out.append(high)
    return " ".join(out) or "Your temperament is fairly middle-of-the-road."


def values_words(values, n=4):
    top = sorted(((v, k) for k, v in values.items()), reverse=True)[:n]
    low = sorted((v, k) for k, v in values.items())[:2]
    word = lambda k: VALUE_WORDS.get(k, k)
    return (f"What you care about most: {', '.join(word(k) for _, k in top)}. "
            f"What matters least to you: {', '.join(word(k) for _, k in low)}.")


def top_values(values, n=3):
    """The values a person rates highest, whole tie groups in the dataset's item order (never cut by alphabet): a
    group that would take the list past n is left out, unless it is the first."""
    from .causal import VALUE_KEYS
    out = []
    for level in sorted({values[k] for k in VALUE_KEYS if k in values}, reverse=True):
        group = [k for k in VALUE_KEYS if values.get(k) == level]
        if out and len(out) + len(group) > n:
            break
        out += group
        if len(out) >= n:
            break
    return [VALUE_WORDS.get(k, k) for k in out]


STYLE = {
    "E": ("You speak when you have something to say.", "You talk easily and like to keep a conversation going."),
    "A": ("You say plainly what you think and don't mind disagreeing.", "You look for common ground and keep it friendly."),
    "C": ("You go where the conversation goes.", "You like to stick to specifics."),
}


def style_words(big_five):
    out = [high if big_five.get(k, 0.5) > 0.6 else low for k, (low, high) in STYLE.items()
           if abs(big_five.get(k, 0.5) - 0.5) > 0.1]
    return " ".join(out) or "You can disagree without making it personal."


TALK = {
    "E": STYLE["E"],
    "A": ("When you disagree, you say so and push back.", "When you disagree, you soften it or let it go to keep the peace."),
    "C": ("You're loose about promises and details, and take what you hear as it comes.",
          "You follow through on what you promised and check a fact before you repeat it."),
}


def leaning(big_five, k):
    """-1, 0 or 1: clearly below, near or clearly above the average person on one trait."""
    score = z(k, big_five.get(k))
    return (score > 1 / 3) - (score < -1 / 3)


def talk_words(big_five):
    """How they talk, handle disagreement and follow through, against the average person."""
    out = [pair[side > 0] for k, pair in TALK.items() if (side := leaning(big_five, k))]
    return " ".join(out) or "You can disagree without making it personal."


def who_lines(disposition):
    """The two lines the turn, review and reflect prompts carry: what they weigh most, and how they talk."""
    return [f"What you weigh most: {', '.join(top_values(disposition.values))}.",
            f"How you talk: {style_words(disposition.big_five)}"]


def _lean(s):
    if abs(s) <= 0.1:
        return "undecided"
    return f"{'strongly ' if abs(s) > 0.6 else 'somewhat ' if abs(s) > 0.25 else ''}{'for' if s > 0 else 'against'} it"


VERBS = {"is": "am", "has": "have", "goes": "go"}
ALSO = re.compile(r"(, |\band )((?:and )?(?:often )?)(argues|buys|cares|eats|keeps|meets|rests|reviews|shops|sits|spends|wakes|works)\b")
TRUST_MOVE = re.compile(rf"(?:({'|'.join(TRUST_STEPS)}): )?(.*?)\s*(?:\[because: (.*?)\])?(?: \[asked .*\])?", re.S)
APART = re.compile(r"\d+ days since they last talked")


def first_person(text, name):
    """A persona sentence about `name`, as they would say it: "Ann is a baker. She sings." -> "I am a baker. I sing."."""
    out = []
    for s in re.split(r"(?<=[.!?])\s+", text.strip()):
        head, who, rest = s.partition(" who ")
        said = re.match(rf"(?:{re.escape(name)}|He|She) (often )?(\w+)", head)
        if said:
            verb = VERBS.get(said[2], said[2].removesuffix("s"))
            head = f"I {said[1] or ''}{verb}" + ALSO.sub(lambda m: m[1] + m[2] + m[3][:-1], head[said.end():])
        out.append(re.sub(r"\b(him|her)\b", "me", head + who + rest))
    return " ".join(out)


def stake_side(st, p):
    """Which way a personal stake pulls: the side of the reasons it gave rise to, else of what they expect the datacenter to do to it."""
    sides = {a.polarity for a in p.arguments if a.source_role == SEED and a.claim in st.get("reasons", ())} or {
        1 if push > 0 else -1 for n in st.get("causes", ()) if n in OUTCOMES and (push := OUTCOMES[n].valence * p.causal.effect(ROOT, n))}
    return "pulls me both ways" if len(sides) != 1 else "for the datacenter" if sides == {1} else "against the datacenter"


def me_lines(p):
    """me.md: the whole fixed identity, in the resident's own voice."""
    i, g = p.identity, p.disposition.grounding
    about = i.background if i.occupation in i.background else f"{i.occupation}. {i.background}"
    town, _, house = (i.home or "").partition(":")
    lines = [f"# {i.name}", "", f"I am {i.age}{f' and live in the {house} in {town}' if house else ''}. {first_person(about, i.name)}", ""]
    for key, label in (("actual", "In my own words"), ("aspire", "Who I want to be"), ("ought", "Who I feel I should be")):
        if (i.self_description or {}).get(key):
            lines.append(f"**{label}:** {i.self_description[key]}")
    if i.stakes:
        lines += ["", "## What's at stake for me"] + [
            f"- {st['text']} ({v2.TOPIC_MEANS[st['topic']]}; {stake_side(st, p)})" for st in i.stakes]
    survey = [str(g[k]) for k in ("employment", "education", "party", "ideology") if g.get(k)]
    if g.get("household"):
        survey.append(f"a household of {g['household']}")
    more = [("What I'm like", ", ".join(i.traits)), ("My usual day", first_person(i.routine, i.name)), ("My family", i.family),
            ("What shaped me", " ".join(i.formative_experiences)), ("From my survey answers", "; ".join(survey))]
    lines += ["", "## My life"] * any(text for _, text in more) + [f"**{label}:** {text}" for label, text in more if text]
    return lines + ["", "## My temperament", personality_words(p.disposition.big_five), "", f"What you care about most: {', '.join(top_values(p.disposition.values))}."]


def who_is(p, other):
    """Who `other` is, as the resident knows them: their role in its relations, else what the town knows them for."""
    role, known = p.relations.people.get(other, {}).get("role"), _resident(other)
    return (f"{other} {role}" if role else known.identity.occupation if known else f"You don't know what {other} does").rstrip(".") + "."


def trust_start(p, other, rel, start):
    """Where trust in `other` started, and which rule set it: a known tie, how alike they are, or the same start for everyone."""
    q, seeded = _resident(other), "start" in rel and (p.weights.prior or {}).get("persona_strength")
    if rel.get("tie"):
        return f"It started at {start:.2f} because of our tie ({rel['tie']}), whatever we do or don't have in common."
    if not q or not seeded:
        return f"It started at {start:.2f}, the same as for anyone."
    values, politics, age = likeness(p, q)
    level = lambda x, high, mid, low: high if x > 1 / 3 else low if x < -1 / 3 else mid
    ease = level(trust_propensity(p) * 3, "more easily than most", "about as easily as most", "less easily than most")
    return (f"It started at {start:.2f}, from how alike we are: we value {level(values, 'much the same things', 'some of the same things', 'different things')}, "
            f"our politics are {level(politics, 'close', 'some way apart', 'far apart')}, and we are {level(age, 'close in age', 'some years apart', 'far apart in age')}. "
            f"I trust people {ease}.")


def person_lines(p, other, rel, rows):
    """people/<other>.md: who they are, the trust in them, where it started and why, and each thing that moved it."""
    trust, moves, drift = rel.get("trust", 0.5), [], []
    for e in rows:
        if e["action"] != "trust" or e["target"] != other or not e.get("ok", True) or e["new"] is None:
            continue
        step, why, because = TRUST_MOVE.fullmatch(e.get("reason", "")).groups()
        if APART.fullmatch(because or ""):
            drift.append(e)
            continue
        cause = f'they said "{" ".join(because.split())}"' + (f" ({why})" if why else "") if because else why
        moves.append(f"- {e.get('t') or ''}: {step or ('more' if e['new'] > e['old'] else 'less')} ({e['old']:.3g} to {e['new']:.3g})"
                     + (f", because {' '.join(cause.split())}" if cause else ""))
    if drift:
        moves.append(f"- Between talks it drifts back toward where it started: {sum(e['new'] - e['old'] for e in drift):+.3f} so far, "
                     f"last on {drift[-1].get('t') or ''}")
    first = next((e["old"] for e in rows if e["action"] == "trust" and e["target"] == other and e.get("ok", True) and e["old"] is not None), trust)
    tie = f"Our tie: {rel['tie'].rstrip('.')}." if rel.get("tie") else ""
    who = tie if tie and not rel.get("role") else f"{who_is(p, other)} {tie}".strip()
    return [f"# {other}", "", f"Who they are to me: {who}", "", f"How much I trust them: {trust:.2f} ({v2.level_word(trust)})",
            trust_start(p, other, rel, rel.get("start", first)), *([f"We last talked on {rel['met']}."] if rel.get("met") else []),
            "", "## How it has moved", *(moves or ["(not yet)"])]


def render(gov, log_rows=()):
    """{relative path: text} for the files rendered from the mind. log_rows: past governor log
    entries (mind_log.jsonl) so changes.md covers the whole run, then gov.log is added."""
    p, name, rows = gov.p, gov.p.identity.name, list(log_rows) + list(gov.log)

    beliefs = ["# Where I stand on the datacenter", "", f"I am {_lean(gov.stance())}.", "",
               "## My reasons (how much each counts for me, 0 to 1)"]
    beliefs += [f"{i}. {a.claim.rstrip('.')} ({'for' if a.polarity > 0 else 'against'}, {a.strength:.2f}"
                f"{'' if a.source_person in (None, name) else ', heard from ' + a.source_person})"
                for i, a in enumerate(p.arguments, 1)] or ["(none yet)"]
    said = [x for h in p.stance_history if h["kind"] == "said" for x in h["said"]][-5:]
    if said:
        beliefs += ["", "## What I've said lately"] + [f"- {x}" for x in said]

    causes = ["# What I think leads to what", ""] + [
        f"- more {l.src} means {'more' if l.sign > 0 else 'less'} {l.dst} (sure {l.confidence:.2f})"
        for l in p.causal.links.values()]

    changes = ["# How I've changed", ""]
    for e in rows:
        if not e.get("ok", True) or e["action"] not in ("stance", "heard", "reweigh", "cause", "trust"):
            continue
        what = {"stance": lambda: f"I moved {'toward' if e['new'] > e['old'] else 'away from'} the datacenter (now {_lean(e['new'])})",
                "heard": lambda: f"took in a point on {e['target']} ({e['new']})" if e["new"] else f"dismissed a point on {e['target']}",
                "reweigh": lambda: f"'{e['target']}' now counts {e['new']} (was {e['old']})",
                "cause": lambda: f"now believe {e['target']} ({e['new']})",
                "trust": lambda: f"trust in {e['target']} went from {e['old']} to {e['new']}"}[e["action"]]()
        reason = e.get("reason", "").removeprefix("dismissed: ")
        changes.append(f"- {e.get('t') or ''}: {what}" + (f", because {reason}" if reason else ""))
    if len(changes) == 2:
        changes.append("(nothing yet)")

    files = {"me.md": me_lines(p), "beliefs.md": beliefs, "causes.md": causes, "changes.md": changes}
    for other, rel in p.relations.people.items():
        files[f"people/{other}.md"] = person_lines(p, other, rel, rows)
    return {k: "\n".join(v) + "\n" for k, v in files.items()}


class MindFolder:
    def __init__(self, path, gov, log_rows=()):
        self.path, self.gov, self.log_rows = path, gov, list(log_rows)

    def sync(self):
        """Rewrite the rendered files; keep the resident's own notes, plans and diary."""
        for rel, text in render(self.gov, self.log_rows).items():
            try:
                rel, full = self._safe(rel)
            except ValueError:
                continue
            os.makedirs(os.path.dirname(full), exist_ok=True)
            if rel.startswith("people/") and os.path.exists(full):
                old = open(full).read()
                if NOTES in old:
                    text += "\n" + old[old.index(NOTES):]
            open(full, "w").write(text)

    def files(self):
        out = []
        for root, _, names in os.walk(self.path):
            out += [os.path.relpath(os.path.join(root, n), self.path) for n in names if n.endswith(".md")]
        return sorted(out)

    def _safe(self, rel):
        rel = rel.strip().strip("`'\"")
        base = os.path.realpath(self.path)
        full = os.path.realpath(os.path.join(base, rel))
        if not full.startswith(base + os.sep):
            raise ValueError(f"{rel}: outside your mind")
        if any(len(part) > 100 for part in rel.split("/")):
            raise ValueError(f"{rel[:60]}...: name too long")
        return os.path.relpath(full, base), full

    def read(self, rel):
        rel, full = self._safe(rel)
        if not os.path.exists(full):
            near = [f for f in self.files() if os.path.basename(rel).lower().split(".")[0] in f.lower()]
            raise ValueError(f"{rel}: no such file" + (f" (did you mean {', '.join(near)}?)" if near else ""))
        if os.path.isdir(full):
            raise ValueError(f"{rel} is a folder: {', '.join(f for f in self.files() if f.startswith(rel + '/')) or 'empty'}")
        return open(full).read()

    def write(self, rel, text, stamp=""):
        """Append to one of the resident's own files. People files get a notes section."""
        rel, full = self._safe(rel)
        if not rel.endswith(".md"):
            rel, full = self._safe(rel + ".md")
        if not rel.startswith(MINE):
            raise ValueError(f"{rel} isn't yours to write: beliefs change when you think a conversation over")
        os.makedirs(os.path.dirname(full), exist_ok=True)
        old = open(full).read() if os.path.exists(full) else (f"# {os.path.basename(rel)[:-3]}\n" if not rel.startswith("people/") else "")
        if rel.startswith("people/") and NOTES not in old:
            old = (old or f"# {os.path.basename(rel)[:-3]}\n") + f"\n{NOTES}\n"
        line = re.sub(r"\s+", " ", text).strip()
        open(full, "w").write(old.rstrip("\n") + f"\n- {stamp + ': ' if stamp else ''}{line}\n")
        return rel
