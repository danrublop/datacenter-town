"""The desk: what a resident sees each turn, and the one-line commands it answers with (stage 1).

Each turn the resident gets a small page: where it is and what it perceives, a line about
its temperament, where it stands, its plan, what comes to mind on its own (recall.py),
the list of its notes, and whatever it has looked at so far this moment. It answers with
ONE line, its own choice:

    read <file>              search <words>           write <file>: <text>
    reflect: <thought>       plan: <plan>             talk <name>
    go <place>               continue

read / search / write / reflect / plan are inner actions: their result goes back on the
desk and the resident chooses again, up to max_inner times (a person only thinks so long
before acting). talk / go / continue end the moment. Plain lines, not JSON tool calls,
because small models follow them far more reliably.
"""
import re

from . import v2
from .folder import MindFolder, _lean, personality_words, values_words
from .recall import QUERY, comes_to_mind, search

INNER, OUTER = ("read", "search", "write", "reflect", "plan"), ("talk", "go", "continue")
COMMANDS = """read <file>              look at one of your notes
search <words>           try to remember something
write <file>: <text>     add to diary/<day>.md, plans.md or people/<name>.md
reflect: <thought>       think something through (it goes in today's diary)
plan: <plan>             decide what you'll do (it goes in plans.md)
talk <name>              start talking with someone you can see
go <place>               walk somewhere
continue                 keep doing what you're doing"""
VERB = re.compile(r"^\s*[-*>`]*\s*(read|search|write|reflect|plan|talk|go|continue)\b[:\s]*(.*)$", re.I)


def talks_to(arg, name):
    """'talk Maya', 'talk Maya Okonkwo', 'talk Maya Okonkwo about the jobs' all mean Maya Okonkwo."""
    a, n = arg.lower().strip(" .`*"), name.lower()
    return bool(a) and (a == n or a.startswith(n) or n.startswith(a) or a.split()[0] == n.split()[0])


def same_command(a, b):
    norm = lambda c: " ".join(c.lower().replace(".md", "").strip(" .`*").split())
    return norm(a) == norm(b)


def strip_thinking(text):
    """Drop a reasoning model's <think>...</think> block; keep what it decided."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    return re.sub(r"<think>.*", "", text, flags=re.S).strip()   # never closed (cut off): all of it was thinking


def parse(answer):
    """(verb, argument) from the first line that is a command, or (None, answer)."""
    for line in strip_thinking(answer).splitlines():
        m = VERB.match(line.strip().strip("`"))
        if m:
            return m.group(1).lower(), m.group(2).strip().strip("`").strip()
    return None, (answer or "").strip()[:200]


class Desk:
    def __init__(self, folder: MindFolder, memories, embed, max_inner=4, graph=None):
        self.folder, self.memories, self.embed, self.max_inner = folder, memories, embed, max_inner
        self.graph = graph   # the resident's MemoryGraph: recall spreads along its links
        self._belief_vecs = None

    def beliefs(self):
        if self._belief_vecs is None:
            self._belief_vecs = [(self.embed(a.claim), a.strength) for a in self.folder.gov.p.arguments]
        return self._belief_vecs

    def page(self, s, done):
        """s: situation {"now" (datetime), "time", "place", "sees": [...], "event": str, "people": [...]}."""
        p, gov = self.folder.gov.p, self.folder.gov
        cue = " ".join([s.get("event", ""), *s.get("sees", [])]).strip()
        mind = comes_to_mind(self.memories, self.embed(QUERY + cue) if cue else None, s["now"], self.beliefs(), graph=self.graph)
        plan = self.folder.read("plans.md").strip().splitlines()[-3:] if "plans.md" in self.folder.files() else []
        lines = [f"You are {p.identity.name}. It is {s['time']}. You are at {s['place']}.",
                 f"You see: {', '.join(s.get('sees') or ['no one in particular'])}."]
        if s.get("event"):
            lines.append(s["event"])
        lines += ["", f"About you: {personality_words(p.disposition.big_five)} {values_words(p.disposition.values, 3)}",
                  f"On the datacenter you are {_lean(gov.stance())}.",   # words only: the number is the measurement
                  "Your plan: " + (" / ".join(l.lstrip("- ") for l in plan if not l.startswith("#")) or "nothing written yet")]
        if v2.ON and s.get("so_far"):   # MIND_PROMPTS=v2: one line of what it has done today
            lines.append(s["so_far"])
        lines.append("")
        if mind:
            lines += ["Comes to mind:"] + [f"- ({m['ago']}) {m['text']}" for m in mind] + [""]
        lines += ["Your notes: " + ", ".join(self.folder.files()), ""]
        if done:
            lines += ["What you have done so far, just now:"]
            for cmd, result in done:
                lines += [f"> {cmd}", result.strip()[:1200], ""]
        if s.get("people") or "datacenter" in cue.lower():
            lines += ["(Before you talk or decide anything that matters, you can look at your notes on someone, "
                      "your beliefs, how you've changed, or your diary.)", ""]
        if s.get("places") and s.get("show_places", True):
            lines += [f"Places you know: {', '.join(s.get('places_shown') or s['places'])}.", ""]
        lines += ["Choose what to do next. When you're ready to get on with things, choose talk, go or continue.",
                  "Answer with exactly ONE line, one of:",
                  "\n".join(v2.shuffled(COMMANDS.splitlines(), self.seed(s, done)) if v2.ON else COMMANDS.splitlines())]
        text = "\n".join(lines)
        return s["system"] + text if v2.ON and s.get("system") else text   # the shared system block first (client splits it)

    @staticmethod
    def seed(s, done):
        """MIND_PROMPTS=v2: the seed the menu order is fixed by; logged on the moment's trace row."""
        return f"{s.get('name', '')}|{s['now']}|desk|{len(done)}"

    def do(self, verb, arg, s):
        """Run an inner command; returns what the resident gets back."""
        day = s["now"].strftime("%m-%d")
        stamp = s["now"].strftime("%H:%M")
        if verb == "read":
            return self.folder.read(arg)
        if verb == "search":
            # the town's memory stream and its own memory graph (reflections, ledger, what people told it)
            graph = [{"id": i, "text": n["text"], "vec": n["vec"]} for i, n in (self.graph.nodes.items() if self.graph else ())
                     if n["kind"] == "memory" and n.get("vec")]
            seen = {m["text"] for m in graph}
            hits = search(graph + [m for m in self.memories if m["text"] not in seen], self.embed(QUERY + arg), 4)
            return "\n".join(f"- {m['text']}" for m in hits) or "Nothing comes back."
        if verb == "write":
            if ":" not in arg:
                raise ValueError("write needs a file and text: write <file>: <text>")
            rel, text = arg.split(":", 1)
            return f"Written to {self.folder.write(rel, text, stamp)}."
        if verb == "reflect":
            return f"Written to {self.folder.write(f'diary/{day}.md', 'Thought: ' + arg, stamp)}."
        if verb == "plan":
            return f"Written to {self.folder.write('plans.md', arg, stamp)}."
        raise ValueError(f"unknown command {verb}")

    def check_outer(self, verb, arg, s):
        """The world's laws for outward actions: you can only talk to someone who is here, and
        only walk to a place that exists. Returns what's wrong, or None."""
        if verb == "talk":
            here = s.get("people") or []
            if not any(talks_to(arg, p) for p in here):
                return f"Couldn't: {arg or 'nobody'} isn't here. " + (f"Here: {', '.join(here)}." if here else "No one is here to talk to.")
        if verb == "go" and s.get("places") and arg.strip(" .").lower() not in [p.lower() for p in s["places"]]:
            return f"Couldn't: there's no place called {arg}. Places: {', '.join(s['places'])}."
        if verb == "go" and s.get("sector") and arg.strip(" .").lower() == s["sector"].lower():
            return f"You're already at {s['sector']}."
        return None

    def moment(self, ask, s, ask_fast=None, max_inner=None):
        """Let the resident think and then act. ask(prompt) -> model text, thinking on.
        ask_fast (thinking off), if given, is used right after the resident wrote something
        down (write / reflect / plan): what follows is mostly carrying out what it just
        decided. The first choice, and the one after it read or searched something new, think.
        Returns {"action": (verb, arg), "trace": [{"prompt_chars", "answer", "verb", "arg", "think", "result"}]}."""
        self.folder.sync()
        done, trace = [], []
        if v2.ON:   # MIND_PROMPTS=v2: every desk step without thinking (98% of its output was hidden thinking)
            ask_fast = ask_fast or ask
        for _ in range((self.max_inner if max_inner is None else max_inner) + 1):
            prompt = self.page(s, done)
            think = False if v2.ON else (ask_fast is None or not trace or trace[-1]["verb"] in ("read", "search", None))
            answer = (ask if think else ask_fast or ask)(prompt)
            verb, arg = parse(answer)
            row = {"prompt_chars": len(prompt), "answer": strip_thinking(answer)[:300], "verb": verb, "arg": arg,
                   "think": think}
            if v2.ON:
                row["seed"] = self.seed(s, done)
            why = re.search(r"<think>(.*?)</think>", answer or "", re.S)
            if why:
                row["thinking"] = why.group(1).strip()[:3000]
            trace.append(row)
            problem = self.check_outer(verb, arg, s) if verb in OUTER else None
            if verb in OUTER and not problem:
                return {"action": (verb, arg), "trace": trace}
            if problem:
                result = problem
                row["rejected"] = True
            elif any(same_command(f"{verb} {arg}", c) for c, _ in done):
                result = "You already did exactly that just now. Do something else, or act."
                row["rejected"] = True
            elif verb == "reflect" and any(c.startswith("reflect") for c, _ in done):
                # once a moment, as in a turn: Tom wrote ~19 near-identical thoughts, up to 4 in one moment
                result = "You've already thought it through just now. Act on it: talk, go or continue."
                row["rejected"] = True
            elif verb is None:
                result = "That wasn't one of the commands. Answer with exactly one command line."
            else:
                try:
                    result = self.do(verb, arg, s)
                except ValueError as e:
                    result = f"Couldn't: {e}"
            row["result"] = result[:300]
            done.append((f"{verb or '?'} {arg}".strip(), result))
            if len(trace) >= 3 and all(r.get("rejected") for r in trace[-3:]):   # stuck (a morning took 9 calls): carry on
                return {"action": ("continue", ""), "trace": trace, "stuck": True}
        return {"action": ("continue", ""), "trace": trace, "ran_out": True}
