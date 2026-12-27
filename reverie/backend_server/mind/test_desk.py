"""python3 mind/test_desk.py   (no LLM, no embedding server: both are faked)"""
import os, re, sys, tempfile
from datetime import datetime, timedelta

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from mind.desk import Desk, parse
from mind.folder import BIG_FIVE, MindFolder, personality_words, render
from mind.governor import Governor
from mind.layers import Persona
from mind.recall import comes_to_mind

SEEDS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "personas")
NOW = datetime(2023, 2, 13, 12, 0)
WORDS = ["noise", "property", "jobs", "maya", "water", "coffee", "market", "garden", "meeting", "bills"]


def embed(text):
    t = (text or "").lower()
    return [float(t.count(w)) for w in WORDS] + [0.01]


def mem(i, text, hours, importance=5):
    return {"id": i, "text": text, "created": NOW - timedelta(hours=hours), "importance": importance, "vec": embed(text)}


def tom(tmp=None):
    g = Governor(Persona.load(os.path.join(SEEDS, "Tom Whitaker")))
    return MindFolder(tmp or tempfile.mkdtemp(), g)


def test_parse():
    assert parse("read beliefs.md") == ("read", "beliefs.md")
    assert parse("<think>hmm, maybe</think>\n\nsearch: noise at night") == ("search", "noise at night")
    assert parse("I think I'll look.\n`talk Maya Okonkwo`") == ("talk", "Maya Okonkwo")
    assert parse("- Reflect: she never answers about noise")[0] == "reflect"
    assert parse("CONTINUE") == ("continue", "")
    assert parse("I would like to have lunch")[0] is None


def test_me_md_speaks_plainly():
    files = render(tom().gov)
    me = files["me.md"]
    assert "prefer what's familiar and proven" in me
    from mind.folder import style_words, top_values
    assert top_values({"honesty": .75, "autonomy": .75, "status": .6, "harmony": .6}) == ["honesty", "autonomy"]
    assert top_values({"wealth": 1, "trust": 1, "loyalty": 1, "autonomy": 1}) == [
        "money and security", "trust", "loyalty", "autonomy"]
    assert not any(faults_ in style_words({"E": .1, "A": .1, "C": .1}) for faults_ in ("stubborn", "rude", "cold"))
    faults = re.compile(r"\b(wary|slow|worry|blunt|resist\w*|stubborn|rigid|closed)\b", re.I)
    assert not any(faults.search(d) for pair in BIG_FIVE.values() for d in pair)
    assert "honesty" in me and "autonomy" in me
    assert "In my own words" in me
    assert "1. " in files["beliefs.md"] and "against" in files["beliefs.md"]
    assert "(nothing yet)" in files["changes.md"]
    assert personality_words({"O": 0.5}) == "Your temperament is fairly middle-of-the-road."


def test_me_md_tells_the_whole_identity_in_the_first_person():
    from mind import seed_personas
    from mind.cold_poll import identity_text
    gov = tom().gov
    me = render(gov)["me.md"]
    assert me.splitlines()[2] == ("I am 52 and live in the Whitaker house in Stony Brook. I am a long-term homeowner who watches property values, "
                                  "noise, and utility rates closely. I have lived in Stony Brook for decades.")
    assert "- The house is most of what I have saved; I am counting on selling it to retire in ten years or so. (noise, traffic and what homes are worth; against the datacenter)" in me
    assert me.count("; for the datacenter)") == 1 and all(st["text"] in me for st in gov.p.identity.stakes)
    assert "stubborn, protective, straightforward" in me and "I go to bed around 10pm, wake up around 6am, and spend mornings" in me
    assert "Full-time employment; Some college, no degree; Republican; Conservative; a household of 3" in me
    assert "My family" not in me and "What shaped me" not in me
    assert me.index("## My temperament") > me.index("## My life") > me.index("## What's at stake for me")
    assert "at stake" not in identity_text(gov) and "## My life" in identity_text(gov)
    for name in os.listdir(SEEDS):
        assert "the Ville" not in "".join(open(os.path.join(SEEDS, name, f)).read() for f in os.listdir(os.path.join(SEEDS, name))), name
        saved, built = Persona.load(os.path.join(SEEDS, name)), seed_personas.build(name)
        assert (saved.identity.background, saved.knowledge) == (built.identity.background, built.knowledge)
        assert not re.search(r"\b(He|She|him|her)\b", render(Governor(saved))["me.md"].split("**In my own")[0]), name


def test_a_persons_file_says_who_they_are_where_trust_began_and_what_moved_it():
    from mind import priors
    gov = Governor(priors.seeded(Persona.load(os.path.join(SEEDS, "Tom Whitaker")), {"persona_strength": 1, "draw_seed": 0}))
    page = lambda rows=(): render(gov, rows)["people/Maya Okonkwo.md"]
    rel = gov.p.relations.people["Maya Okonkwo"]
    assert "Who they are to me: Maya Okonkwo is an AI founder" in page() and "(not yet)" in page() and "last talked" not in page()
    assert f"It started at {rel['start']:.2f}, from how alike we are: we value some of the same things, our politics are close" in page()
    gov.now = "2023-02-13 09:00:00"
    gov.drift_apart("Maya Okonkwo", NOW)
    gov.step_trust("Maya Okonkwo", {"trust": "a bit more", "why": "that was kind", "line": "I brought you soup"}, ["I brought you soup"])
    gov.step_trust("Maya Okonkwo", {"trust": "much more", "why": "w", "line": "made up words"}, ["I brought you soup"])
    gov.now = "2023-03-15 09:00:00"
    gov.drift_apart("Maya Okonkwo", NOW + timedelta(days=30))
    text = page()
    assert f"- 2023-02-13 09:00:00: a bit more ({rel['start']:.3g} to {rel['start'] + 0.015:.3g}), because they said \"I brought you soup\" (that was kind)" in text
    assert text.count("drifts back") == 1 and "made up" not in text and "We last talked on 2023-03-15 12:00:00." in text
    log, gov.log = gov.log, []
    assert page(log) == text
    rel.update(tie="neighbours for years", start=0.75)
    assert "Our tie: neighbours for years." in page() and "It started at 0.75 because of our tie (neighbours for years)" in page() and "AI founder" not in page()
    assert "It started at 0.50, the same as for anyone." in render(tom().gov)["people/Maya Okonkwo.md"]


def test_fixed_files_are_read_only_and_notes_survive_sync():
    f = tom()
    f.sync()
    for rel in ("me.md", "beliefs.md", "causes.md", "changes.md", "../escape.md"):
        try:
            f.write(rel, "I am now a different person")
            assert False, rel
        except ValueError:
            pass
    f.write("people/Maya Okonkwo", "pushes jobs, dodges noise", "09:10")
    f.gov.p.relations.people["Maya Okonkwo"] = {"trust": 0.3, "closeness": 0.0}
    f.sync()
    text = f.read("people/Maya Okonkwo.md")
    assert "0.30" in text and "dodges noise" in text
    assert "people/Maya Okonkwo.md" in f.files()


def test_changes_md_lists_their_reasons():
    f = tom()
    f.gov.now = "Feb 13"
    f.gov.self_review({"trust": [{"name": "Maya Okonkwo", "trust": 0.3, "why": "she brushed off the noise"}],
                       "my_reasons": [{"number": 1, "counts": 0.95, "why": "the noise matters more"}],
                       "stance": "strongly against", "why": "more sure now"}, [], ["conversation@x"])
    ch = render(f.gov)["changes.md"]
    assert "trust in Maya Okonkwo went from 0.5 to 0.4, because she brushed off the noise" in ch
    assert "I moved away from the datacenter (now strongly against it)" in ch and "more sure now" in ch
    assert not re.search(r"[+-]0\.\d", ch + render(f.gov)["beliefs.md"])
    rows = [{"action": "heard", "target": "jobs", "old": None, "new": None, "reason": "dismissed: no"},
            {"action": "heard", "target": "noise", "old": None, "new": 0.3},
            {"action": "cause", "target": "datacenter -> noise", "old": None, "new": [1, 0.6]},
            {"action": "trust", "target": "Maya Okonkwo", "old": 0.5, "new": 0.45},
            {"action": "stance", "target": "datacenter", "old": -0.7, "new": -0.6}]
    ch = render(f.gov, rows)["changes.md"]
    assert "dismissed a point on jobs, because no" in ch and "took in a point on noise (0.3)" in ch
    assert "now believe datacenter -> noise" in ch and "I moved toward the datacenter (now somewhat against it)" in ch


def test_recall_cue_recency_beliefs_association():
    mems = [mem(1, "Maya talked about jobs at the market", 2),
            mem(2, "bought coffee", 1),
            mem(3, "noise from the old mill kept me up", 400, 9),
            mem(4, "noise at night again near the property", 401, 4),
            mem(5, "watered the garden", 30)]
    got = comes_to_mind(mems, embed("Maya jobs"), NOW, n=1)
    assert got[0]["id"] == 1 and got[0]["why"] == "cue"
    got = comes_to_mind(mems, None, NOW, beliefs=[(embed("noise property"), 1.0)], n=2)
    ids = [g["id"] for g in got]
    assert 3 in ids and 4 in ids
    assert comes_to_mind(mems, embed("garden garden"), NOW, beliefs=[(embed("noise property"), 1.0)], n=1)[0]["id"] == 5


def test_recall_spreads_along_the_graph():
    """A cue about Maya's jobs pitch brings up what Tom wrote after it (stored 'from' link), even
    though that memory shares no words with the cue; without the graph it stays down."""
    from mind.graph import MemoryGraph
    mems = [mem("a", "Maya talked about jobs at the market", 30),
            mem("b", "noise at night again near the property", 30),
            mem("c", "bought coffee", 20),
            mem("d", "watered the garden", 25)]
    g = MemoryGraph()
    g.add_memory("a", mems[0]["text"], mems[0]["vec"])
    g.add_memory("b", mems[1]["text"], mems[1]["vec"], sources=["a"])
    g.add_memory("c", mems[2]["text"], mems[2]["vec"])
    cue = embed("Maya jobs")
    assert [m["id"] for m in comes_to_mind(mems, cue, NOW, n=2)][:2] != ["a", "b"]
    got = comes_to_mind(mems, cue, NOW, n=2, graph=g)
    assert [m["id"] for m in got] == ["a", "b"] and got[1]["why"] == "association"
    _, via = g.activate(cue)
    g.use("b", via["b"], when=NOW)
    assert comes_to_mind(mems, None, NOW, n=1, graph=g)[0]["id"] == "b"


def test_moment_thinks_then_acts():
    f = tom()
    desk = Desk(f, [mem(1, "Maya talked about jobs at the market", 2)], embed)
    s = {"now": NOW, "time": "12:00 pm", "place": "Town square", "sees": ["Maya Okonkwo"],
         "event": "Maya Okonkwo waves at you.", "people": ["Maya Okonkwo"]}
    script = iter(["read people/Maya Okonkwo.md", "search jobs", "reflect: she'll bring up jobs again",
                   "reflect: she always brings up jobs", "plan: hear her out, then raise the noise", "talk Maya Okonkwo"])
    pages = []
    out = desk.moment(lambda p: pages.append(p) or next(script), s, max_inner=6)
    assert out["action"] == ("talk", "Maya Okonkwo")
    assert [t["verb"] for t in out["trace"]] == ["read", "search", "reflect", "reflect", "plan", "talk"]
    assert out["trace"][3].get("rejected") and "always brings up" not in f.read("diary/02-13.md")
    assert "How much I trust them" in out["trace"][0]["result"]
    assert "Maya talked about jobs" in out["trace"][1]["result"]
    assert "Comes to mind" in pages[0] and "Maya talked about jobs" in pages[0]
    assert "> reflect" in pages[-1]
    assert "she'll bring up jobs again" in f.read("diary/02-13.md")
    assert "raise the noise" in f.read("plans.md")


def test_search_reaches_the_graph_and_the_town_stream():
    from mind.graph import MemoryGraph
    g = MemoryGraph()
    g.add_memory("r", "I thought it over: Maya only talks about jobs", embed("Maya jobs reflection"))
    desk = Desk(tom(), [mem(1, "Maya talked about jobs at the market", 2)], embed, graph=g)
    out = desk.do("search", "Maya jobs", {"now": NOW})
    assert "I thought it over" in out and "at the market" in out


def test_moment_stops_after_max_inner():
    desk = Desk(tom(), [], embed, max_inner=2)
    s = {"now": NOW, "time": "noon", "place": "home", "sees": []}
    out = desk.moment(lambda p: "I'm not sure what to do", s)
    assert out["action"] == ("continue", "") and out.get("ran_out") and len(out["trace"]) == 3
    assert "wasn't one of the commands" in out["trace"][0]["result"]


def test_laws_and_repeats():
    desk = Desk(tom(), [], embed)
    s = {"now": NOW, "time": "7:30", "place": "home", "sees": ["bed"], "places": ["Town square", "Seawolf Cafe"]}
    script = iter(["talk Maya Okonkwo", "plan: go see Maya", "plan: go see Maya", "go the moon", "go Town square"])
    out = desk.moment(lambda p: next(script), s)
    assert out["action"] == ("go", "Town square")
    results = [t.get("result", "") for t in out["trace"]]
    assert "isn't here" in results[0] and "already did exactly that" in results[2] and "no place called" in results[3]


def test_thinks_when_it_matters():
    desk = Desk(tom(), [], embed)
    s = {"now": NOW, "time": "7:00", "place": "home", "sees": []}
    script = iter(["read beliefs.md", "plan: raise the noise", "write diary/02-13: noisy day ahead", "continue"])
    used = []
    slow = lambda p: used.append("think") or next(script)
    fast = lambda p: used.append("fast") or next(script)
    out = desk.moment(slow, s, ask_fast=fast, max_inner=6)
    assert used == ["think", "think", "fast", "fast"] and out["action"] == ("continue", "")
    assert [t["think"] for t in out["trace"]] == [True, True, False, False]


def test_write_cannot_escape_through_dotdot():
    f = tom()
    for bad in ("diary/../me.md", "people/../../x.md", "../plans.md"):
        try:
            f.write(bad, "hi"); assert False, bad
        except ValueError:
            pass
    assert f.write("diary/./today.md", "ok") == "diary/today.md"
    f.gov.self_review({"trust": [{"name": "../../evil", "trust": 0.9}]}, [], ["m"])
    assert "../../evil" not in f.gov.p.relations.people
    f.gov.p.relations.people["../escape"] = {"trust": 0.5, "closeness": 0.0}
    f.sync()
    assert not os.path.exists(os.path.join(os.path.dirname(f.path), "escape.md"))


def test_me_md_values_match_the_prompts():
    from mind.folder import who_lines, top_values
    root = os.path.join(os.path.dirname(__file__), "personas")
    for name in sorted(os.listdir(root)):
        if not os.path.exists(os.path.join(root, name, "identity.json")):
            continue
        p = Persona.load(os.path.join(root, name))
        me = render(Governor(p))["me.md"]
        line = f"What you care about most: {', '.join(top_values(p.disposition.values))}."
        assert line in me and "matters least" not in me, name
        assert who_lines(p.disposition)[0].split(": ", 1)[1] == line.split(": ", 1)[1], name


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests: t()
    print(f"{len(tests)} passed")

