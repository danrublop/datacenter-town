"""A resident's mind as a folder of markdown files it can read and write (stage 1).

    minds/<name>/
      me.md            who I am: own words, personality and values in plain words   (fixed)
      beliefs.md       where I stand on the datacenter, my numbered reasons        (from the mind)
      causes.md        what I think leads to what                                   (from the mind)
      changes.md       every change I made to my beliefs or trust, and why          (from the mind)
      people/<n>.md    trust in that person, then my own notes                      (top from the mind,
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

MINE = ("plans.md", "diary/", "people/")   # where the resident may write
NOTES = "## My notes"                       # people/<n>.md: everything below this is the resident's

BIG_FIVE = {  # (low, high) descriptions, in the second person: tendencies, never faults (Tom read "wary of new
    # ideas and slow to change" as "my resistance to change risks stagnation", and it went into his turn prompt)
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


STYLE = {  # how they talk, from Big Five (low < 0.4, high > 0.6; the middle says nothing), never as a fault
    "E": ("You speak when you have something to say.", "You talk easily and like to keep a conversation going."),
    "A": ("You say plainly what you think and don't mind disagreeing.", "You look for common ground and keep it friendly."),
    "C": ("You go where the conversation goes.", "You like to stick to specifics."),
}


def style_words(big_five):
    out = [high if big_five.get(k, 0.5) > 0.6 else low for k, (low, high) in STYLE.items()
           if abs(big_five.get(k, 0.5) - 0.5) > 0.1]
    return " ".join(out) or "You can disagree without making it personal."


def who_lines(disposition):
    """The two lines the turn, review and reflect prompts carry: what they weigh most, and how they talk."""
    return [f"What you weigh most: {', '.join(top_values(disposition.values))}.",
            f"How you talk: {style_words(disposition.big_five)}"]


def _lean(s):
    if abs(s) <= 0.1:
        return "undecided"
    return f"{'strongly ' if abs(s) > 0.6 else 'somewhat ' if abs(s) > 0.25 else ''}{'for' if s > 0 else 'against'} it"


def render(gov, log_rows=()):
    """{relative path: text} for the files rendered from the mind. log_rows: past governor log
    entries (mind_log.jsonl) so changes.md covers the whole run, then gov.log is added."""
    p, name = gov.p, gov.p.identity.name
    words = p.identity.self_description or {}
    me = [f"# {name}", "",
          f"{p.identity.age}, {p.identity.occupation}. {p.identity.background}", ""]
    for key, label in (("actual", "In my own words"), ("aspire", "Who I want to be"), ("ought", "Who I feel I should be")):
        if words.get(key):
            me.append(f"**{label}:** {words[key]}")
    me += ["", "## My temperament", personality_words(p.disposition.big_five), "",
           values_words(p.disposition.values)]

    beliefs = [f"# Where I stand on the datacenter", "", f"I am {_lean(gov.stance())}.", "",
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
    for e in list(log_rows) + list(gov.log):
        if not e.get("ok", True) or e["action"] not in ("stance", "heard", "reweigh", "cause", "trust"):
            continue
        # lambdas: only the matching action's text is built (the stance one compares numbers other rows lack)
        what = {"stance": lambda: f"I moved {'toward' if e['new'] > e['old'] else 'away from'} the datacenter (now {_lean(e['new'])})",
                "heard": lambda: f"took in a point on {e['target']} ({e['new']})" if e["new"] else f"dismissed a point on {e['target']}",
                "reweigh": lambda: f"'{e['target']}' now counts {e['new']} (was {e['old']})",
                "cause": lambda: f"now believe {e['target']} ({e['new']})",
                "trust": lambda: f"trust in {e['target']} went from {e['old']} to {e['new']}"}[e["action"]]()
        reason = e.get("reason", "").removeprefix("dismissed: ")
        changes.append(f"- {e.get('t') or ''}: {what}" + (f", because {reason}" if reason else ""))
    if len(changes) == 2:
        changes.append("(nothing yet)")

    files = {"me.md": me, "beliefs.md": beliefs, "causes.md": causes, "changes.md": changes}
    for other, rel in p.relations.people.items():
        files[f"people/{other}.md"] = [f"# {other}", "", f"How much I trust them: {rel.get('trust', 0.5):.2f}"]
    return {k: "\n".join(v) + "\n" for k, v in files.items()}


class MindFolder:
    def __init__(self, path, gov, log_rows=()):
        self.path, self.gov, self.log_rows = path, gov, list(log_rows)

    def sync(self):
        """Rewrite the rendered files; keep the resident's own notes, plans and diary."""
        for rel, text in render(self.gov, self.log_rows).items():
            try:
                rel, full = self._safe(rel)   # a person's name becomes a path: keep it inside the folder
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
        if any(len(part) > 100 for part in rel.split("/")):   # the OS refuses names past 255 bytes (an OSError)
            raise ValueError(f"{rel[:60]}...: name too long")
        return os.path.relpath(full, base), full   # normalised, so "diary/../me.md" is checked as "me.md"

    def read(self, rel):
        rel, full = self._safe(rel)
        if not os.path.exists(full):
            near = [f for f in self.files() if os.path.basename(rel).lower().split(".")[0] in f.lower()]
            raise ValueError(f"{rel}: no such file" + (f" (did you mean {', '.join(near)}?)" if near else ""))
        if os.path.isdir(full):   # "read diary": an IsADirectoryError stopped the run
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
