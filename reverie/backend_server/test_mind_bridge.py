"""python3 test_mind_bridge.py   (no LLM: each resident's review is faked)"""
import json, os, re, tempfile
from mind.governor import stance_word
from mind_bridge import MindBridge

NAMES = ["Tom Whitaker", "Maya Okonkwo"]
CONV = {"step": 3, "time": "February 13, 2023, 09:00:00", "speakers": NAMES,
        "utterances": [["Maya Okonkwo", "It'll bring real permanent jobs to town."],
                       ["Tom Whitaker", "And noise. The noise will wreck my property value."]]}
MEM = "conversation@February 13, 2023, 09:00:00"
REVIEWS = {
  "Tom Whitaker": {
    "thoughts": "She's selling her startup's future, not the town's.",
    "heard": [{"speaker": "Maya Okonkwo", "claim": "brings permanent jobs", "topic": "jobs_tax", "side": "for",
               "convinced": 0, "why": "a few techs, not jobs for people here"}],
    "my_reasons": [{"number": 1, "counts": 0.95, "why": "saying it out loud made it feel more real"}],
    "causes": [], "trust": [{"name": "Maya Okonkwo", "trust": 0.35, "why": "she brushed off the noise"}],
    "i_said": ["the noise would wreck property values"],
    "stance": -0.85, "why": "still against, more so"},
  "Maya Okonkwo": {
    "thoughts": "He has a point about noise, I hadn't thought about homes that close.",
    "heard": [{"speaker": "Tom Whitaker", "claim": "noise hurts property values", "topic": "noise_property",
               "polarity": -1, "convinced": 0.4, "line": "The noise will wreck my property value.",
               "why": "homes near the site would be hit"},
              {"speaker": "Tom Whitaker", "claim": "bad topic", "topic": "weather", "polarity": 1, "convinced": 1}],
    "my_reasons": [{"number": 99, "counts": 0.1, "why": "no such reason"}],
    "causes": [{"from": "noise", "to": "property values", "sign": -1, "sure": 0.6, "why": "makes sense"},
               {"from": "sound barriers", "to": "noise", "sign": -1, "sure": 0.9, "why": "not in the graph"}],
    "trust": [], "i_said": ["it would bring permanent jobs"],
    "stance": 0.55, "why": "still for, but noise needs a fix"}}


def bridge():
  return MindBridge(NAMES, tempfile.mkdtemp())


def ask_from(reviews, calls=None):
  def ask(name, prompt):
    if calls is not None:
      calls.append((name, prompt))
    return "Sure, here it is:\n```json\n" + json.dumps(reviews[name]) + "\n```"
  return ask


def test_note_reads_like_the_person():
  n = bridge().note("Tom Whitaker")
  assert "Inner life" in n and "datacenter" in n and "against" in n and "In your own words" in n
  assert bridge().note("Someone Else") == ""


def test_each_resident_reviews_with_its_own_prompt():
  calls = []
  bridge().after_conversation(CONV, None, ask_from(REVIEWS, calls),
                              {"Tom Whitaker": ["she would say that"]})
  assert [n for n, _ in calls] == NAMES
  tom_prompt = dict(calls)["Tom Whitaker"]
  assert "You, Tom Whitaker, just talked with Maya Okonkwo" in tom_prompt
  assert "she would say that" in tom_prompt and "she would say that" not in dict(calls)["Maya Okonkwo"]
  assert "1. " in tom_prompt and "trust them" in tom_prompt


def test_their_own_decisions_are_applied():
  b = bridge()
  tom, maya = b.govs["Tom Whitaker"], b.govs["Maya Okonkwo"]
  first_reason = tom.p.arguments[0]
  n_tom, n_maya = len(tom.p.arguments), len(maya.p.arguments)
  tom_before, maya_before = tom.stance(), maya.stance()
  b.after_conversation(CONV, None, ask_from(REVIEWS))
  assert tom.stance() < tom_before and maya.stance() < maya_before  # computed from what they took in and reweighed
  assert len(tom.p.arguments) == n_tom                              # he dismissed her point
  assert tom.p.arguments[0].strength == 0.95 and tom.p.arguments[0].claim == first_reason.claim
  assert tom.p.relations.people["Maya Okonkwo"]["trust"] == 0.35
  took = maya.p.arguments[n_maya:]
  assert len(took) == 1 and took[0].strength == 0.4 and took[0].source_person == "Tom Whitaker"
  assert took[0].memory_ids == (MEM,)
  link = maya.p.causal.links[("noise", "property values")]
  assert link.confidence == 0.6 and link.source == "self"
  assert ("sound barriers", "noise") not in maya.p.causal.links     # unknown node refused
  assert "the noise would wreck property values" not in b.note("Tom Whitaker")   # what he said isn't fed back (it primed repeats)


def test_reasons_are_logged_and_bad_items_skipped():
  b = bridge()
  b.after_conversation(CONV, None, ask_from(REVIEWS))
  tom_log, maya_log = b.govs["Tom Whitaker"].log, b.govs["Maya Okonkwo"].log
  assert any(e["action"] == "heard" and "dismissed: a few techs" in e["reason"] for e in tom_log)
  assert any(e["action"] == "think" for e in tom_log)
  assert any(e["action"] == "stance" and e["reason"] == "still against, more so" for e in tom_log)
  bad = [e for e in maya_log if not e["ok"]]
  assert {e["action"] for e in bad} == {"heard", "reweigh", "cause"}  # bad topic, no reason 99, unknown node


def test_loose_answers_still_count():
  """What Qwen3 actually sent for Maya: other field names, reasons by their words, trust as a number."""
  b = bridge()
  maya = b.govs["Maya Okonkwo"]
  first, n = maya.p.arguments[0], len(maya.p.arguments)
  loose = {"heard": [{"speaker": "Tom", "argument": "Noise will hurt property values", "side": "against",
                      "convinced": 0.3, "line": "the noise will wreck my property value", "why": "fair point"}],
           "my_reasons": [{"reason": first.claim, "counts": 0.5, "why": "less sure"}],
           "trust": 0.6, "stance": 0.6, "why": "still for it"}
  b.after_conversation(CONV, None, ask_from({**REVIEWS, "Maya Okonkwo": loose}))
  assert maya.p.arguments[n].topic == "noise_property" and maya.p.arguments[n].strength == 0.3
  assert maya.p.arguments[0].strength == 0.5


def test_fixed_layers_cannot_be_touched():
  b = bridge()
  tom = b.govs["Tom Whitaker"]
  before = (tom.p.identity, dict(tom.p.disposition.big_five), dict(tom.p.disposition.values))
  evil = dict(REVIEWS["Tom Whitaker"], identity={"name": "Bob"}, big_five={"O": 1.0}, values={"green": 1.0})
  b.after_conversation(CONV, None, ask_from({**REVIEWS, "Tom Whitaker": evil}))
  assert (tom.p.identity, tom.p.disposition.big_five, tom.p.disposition.values) == before


def test_same_conversation_reviewed_once_and_garbage_changes_nothing():
  b, calls = bridge(), []
  b.after_conversation(CONV, None, ask_from(REVIEWS, calls))
  b.after_conversation(dict(CONV), None, ask_from(REVIEWS, calls))
  assert len(calls) == 2
  c = bridge()
  before = {n: g.stance() for n, g in c.govs.items()}
  c.after_conversation(CONV, None, lambda name, prompt: "I'd rather not say.")
  assert {n: g.stance() for n, g in c.govs.items()} == before


def test_save_and_resume():
  b = bridge()
  b.after_conversation(CONV, None, ask_from(REVIEWS))
  b.save()
  sim = os.path.dirname(b.folder)
  assert os.path.exists(os.path.join(b.folder, "Tom Whitaker", "mind_log.jsonl"))
  assert len(open(os.path.join(b.folder, "stances.jsonl")).read().splitlines()) == 1
  again = MindBridge(NAMES, sim)
  assert again.govs["Tom Whitaker"].stance() == b.govs["Tom Whitaker"].stance()
  assert again.govs["Maya Okonkwo"].p.causal.links[("noise", "property values")].confidence == 0.6


class _Node:
  def __init__(self, i, text, hours):
    from datetime import datetime, timedelta
    self.node_id, self.description, self.embedding_key = f"node_{i}", text, text
    self.created, self.poignancy = datetime(2023, 2, 13, 9) - timedelta(hours=hours), 6


def _persona(name, act="Stony Brook:Town square:square:bench", doing="sitting on a bench"):
  from datetime import datetime
  from types import SimpleNamespace as NS
  nodes = [_Node(1, "Maya pushed the jobs argument", 2), _Node(2, "watered the garden", 20)]
  vec = lambda t: [t.count("Maya"), t.count("garden"), 0.1]
  am = NS(seq_event=nodes, seq_thought=[], seq_chat=[], embeddings={n.embedding_key: vec(n.description) for n in nodes})
  sc = NS(name=name, act_address=act, act_description=doing, curr_time=datetime(2023, 2, 13, 9),
          daily_plan_req="tends to errands.", chatting_with_buffer={})
  return NS(scratch=sc, a_mem=am)


def test_desk_hook_decides_and_plans():
  from mind_bridge import DeskHook
  b = bridge()
  embed = lambda t: [t.count("Maya"), t.count("garden"), 0.1]
  script = iter(["read people/Maya Okonkwo.md", "talk Maya Okonkwo",     # meeting: he chooses to talk
                 "continue",                                             # meeting again: he doesn't
                 "plan: raise the noise at the meeting", "continue",      # morning
                 "continue"])                                            # next morning: no new plan
  pages = []
  hook = DeskHook(b, lambda p: pages.append(p) or next(script), embed)
  tom, maya = _persona("Tom Whitaker"), _persona("Maya Okonkwo")
  assert hook.decide_talk(tom, maya) is True
  assert "Maya Okonkwo is right here with you now, sitting on a bench." in pages[0] and "Maya pushed the jobs argument" in pages[0]
  assert hook.decide_talk(tom, maya) is False
  assert tom.scratch.chatting_with_buffer["Maya Okonkwo"] > 0   # won't ask again next step
  hook.morning(tom, 7)
  assert "It is 7:00 AM" in pages[-1]                           # the hour it wakes, not the midnight it's planned at
  assert tom.scratch.daily_plan_req == "tends to errands. Your own plan for today: raise the noise at the meeting."
  hook.morning(tom)   # nothing new planned: back to the base, no stale plan
  assert tom.scratch.daily_plan_req == "tends to errands."
  rows = [json.loads(l) for l in open(os.path.join(b.folder, "Tom Whitaker", "desk.jsonl"))]
  assert [r["kind"] for r in rows] == ["meet", "meet", "morning", "morning"]
  assert rows[0]["action"] == ["talk", "Maya Okonkwo"]
  assert hook.decide_talk(_persona("Someone Else"), maya) is None   # no mind: fall back to the original


def test_desk_go_sets_where_to_walk():
  from types import SimpleNamespace as NS
  from mind_bridge import DeskHook
  embed = lambda t: [t.count("Maya"), 0.1, 0.1]
  script = iter(["go seawolf cafe", "go the moon", "go Lake park"])
  pages = []
  hook = DeskHook(bridge(), lambda p: pages.append(p) or next(script), embed)
  tom, maya = _persona("Tom Whitaker"), _persona("Maya Okonkwo")
  tom.s_mem = NS(tree={"Stony Brook": {"Seawolf Cafe": {}, "Lake park": {}}})
  assert hook.decide_talk(tom, maya) is False
  assert tom.scratch.desk_go == "Seawolf Cafe"          # matched to the real name; plan.py walks him there
  assert "Places you know" not in pages[0]                # meeting page: no place list
  hook.decide_talk(tom, maya)                            # a place that doesn't exist is refused...
  assert "no place called the moon" in pages[2] and tom.scratch.desk_go == "Lake park"   # ...so he picks again


def test_free_time_choice():
  from datetime import timedelta
  from types import SimpleNamespace as NS
  from mind_bridge import DeskHook
  used = []
  hook = DeskHook(bridge(), lambda p: used.append("think") or "continue", lambda t: [0.1, 0.1, 0.1],
                  ask_fast=lambda p: used.append("fast") or "go Lake park")
  tom = _persona("Tom Whitaker", doing="relaxing (reading the paper)")
  tom.s_mem = NS(tree={"Stony Brook": {"Lake park": {}}})
  hook.free_time(tom)
  assert used == ["fast"] and tom.scratch.desk_go == "Lake park"     # quick, no thinking; walks there
  tom.scratch.desk_go = None
  hook.free_time(tom)
  assert used == ["fast"]                                             # not again within the hour
  tom.scratch.curr_time += timedelta(minutes=61)
  tom.scratch.act_description = "fixing the fence"
  assert hook.free_time(tom) is None and used == ["fast"]             # not free time


def test_review_dedupes_and_counts_alias():
  b = bridge()
  conv = {"time": "2023-02-13T09:00:00", "speakers": ["Tom Whitaker", "Maya Okonkwo"],
          "utterances": [["Maya Okonkwo", "It brings jobs."], ["Tom Whitaker", "Noise."]]}
  heard = {"heard": [{"speaker": "Maya Okonkwo", "claim": "it brings jobs", "topic": "jobs_tax", "side": "for",
                      "convinced": 0.2, "line": "It brings jobs."}], "my_reasons": [{"number": 1, "count": 0.33}]}
  tom = b.govs["Tom Whitaker"].p
  n = len(tom.arguments)
  b.after_conversation(conv, None, lambda name, p: json.dumps(heard if name == "Tom Whitaker" else {}), {})
  conv2 = dict(conv, time="2023-02-13T10:00:00", utterances=[["Maya Okonkwo", "Jobs, again."], ["Tom Whitaker", "No."]])
  heard["heard"][0].update(convinced=0.4, line="Jobs, again.")
  b.after_conversation(conv2, None, lambda name, p: json.dumps(heard if name == "Tom Whitaker" else {}), {})
  assert len(tom.arguments) == n + 1 and tom.arguments[-1].strength == 0.4   # heard again: updated, not stacked
  assert tom.arguments[0].strength == 0.33                                    # "count" read as "counts"
  assert "(for it, heard from Maya Okonkwo)" in b.note("Tom Whitaker") or "(against it" in b.note("Tom Whitaker")


PAT_LINES = {"Pat Lee": ["The cooling towers will drink our well water dry.", "Bills went up in every town that got one.",
                         "The hum never stops, day or night."]}


def _pat_review(points, trust=0.5, side="against"):
  return {"heard": [{"speaker": "Pat", "claim": claim, "side": side, "convinced": c, "line": line}
                    for (claim, line), c in zip([("cooling uses well water", PAT_LINES["Pat Lee"][0]),
                                                 ("bills go up", PAT_LINES["Pat Lee"][1]),
                                                 ("constant noise", PAT_LINES["Pat Lee"][2])], points)],
          "trust": [{"name": "Pat", "trust": trust}]}


def test_one_speaker_one_conversation_is_one_piece_of_evidence():
  import math
  from mind.layers import OTHER, Argument
  b = bridge()
  maya = b.govs["Maya Okonkwo"]
  n, before = len(maya.p.arguments), maya.stance()
  review = _pat_review([0.3, 0.5])
  review["heard"][0]["side"], review["heard"][1]["side"] = "oppose", "con"       # loose sides are read
  review["heard"].append(dict(review["heard"][0], claim="the wells", convinced=0.2))   # same topic and side: kept too
  maya.self_review(review, set(), ("c1",), PAT_LINES)
  took = maya.p.arguments[n:]
  assert [a.strength for a in took] == [0.3, 0.5, 0.2] and {a.source_person for a in took} == {"Pat Lee"}
  assert {a.trust for a in took} == {0.5} and "Pat" not in maya.p.relations.people   # stored under the full name
  assert maya.p.relations.people["Pat Lee"]["trust"] == 0.5
  from mind.causal import topic_care
  c = topic_care(maya.p.weights.stakes_weight, maya.p.disposition.values)   # how much each topic counts for her
  # noisy-OR of what she gave, each point scaled by its topic's care, times her trust in Pat (water's c applied below)
  one = 0.5 * (1 - (1 - 0.3 * c["water"]) * (1 - 0.5 * c["bills"]) * (1 - 0.2 * c["water"])) / c["water"]
  alone = _stance_of(maya, maya.p.arguments[:n] + [Argument("water", "x", -1, one, OTHER, "Pat Lee", memory_ids=("c1",))])
  assert abs(maya.stance() - alone) < 1e-9 and maya.stance() < before
  maya.self_review(_pat_review([0.3]), set(), ("c2",), PAT_LINES)   # the same point again, same number:
  assert abs(maya.stance() - alone) < 1e-9                            # not more evidence (it isn't stacked)


def _stance_of(gov, args):
  from mind.causal import causal_log_odds, topic_care
  from mind.engine import stance
  w, v = gov.p.weights, gov.p.disposition.values
  return stance(args, w, None, causal_log_odds(gov.p.causal, w.stakes_weight, v), topic_care(w.stakes_weight, v))


def test_typical_review_moves_a_stance_as_much_as_people_move():
  """Research targets (reports/research/Emotion and persuasion calibration.md 4a): 0.02-0.06 per conversation."""
  from mind_bridge import MindBridge
  names = ["Rachel Nguyen", "Tom Whitaker"]
  b = MindBridge(names, tempfile.mkdtemp())
  moves = {}
  for name in names:
    g = b.govs[name]
    side = "for" if g.stance() < 0 else "against"
    for points in ([0.3, 0.5], [0.4, 0.6, 0.7]):
      g.p.arguments = [a for a in g.p.arguments if a.source_role != "other"]
      before = g.stance()
      g.self_review(_pat_review(points, side=side), set(), ("c",), PAT_LINES)
      moves[name, len(points)] = abs(g.stance() - before)
  assert all(0.02 <= moves["Rachel Nguyen", k] <= 0.06 for k in (2, 3)), moves   # mid-stance resident
  assert all(moves["Tom Whitaker", k] < moves["Rachel Nguyen", k] for k in (2, 3)), moves   # anchored: less


def test_review_shows_what_bears_on_the_talk():
  """Context rule: the review carries the core reasons and those this talk touched; the rest is a count."""
  from mind.layers import OTHER, Argument
  words = ("noise", "water", "jobs", "bills")
  embed = lambda t: [t.lower().count(w) for w in words] + [0.01]
  b = MindBridge(NAMES, tempfile.mkdtemp(), embed=embed)
  tom = b.govs["Tom Whitaker"]
  seeds = len(tom.p.arguments)
  for k in range(30):   # a month of town talk, heard from others
    w = words[1 + k % 3]
    tom.p.arguments.append(Argument("water" if w == "water" else "jobs_tax" if w == "jobs" else "bills",
                                    f"{w} point number {k}", 1, 0.05, OTHER, f"Person {k}", memory_ids=(f"c{k}",)))
  tom.p.arguments.append(Argument("noise_property", "the noise at night", -1, 0.05, OTHER, "Ann Lee", memory_ids=("x",)))
  p = b.review_prompt("Tom Whitaker", ["Maya Okonkwo"], "Maya Okonkwo: The noise will be fine.\nTom Whitaker: No.")
  shown = [l for l in p.split("bear on this conversation")[1].split("What you believe")[0].splitlines() if l[:1].isdigit()]
  assert len(shown) < 15 and f"{seeds + 31}. the noise at night" in p     # near what was said, by its real number
  assert all(f"{i}. " in p for i in range(1, seeds + 1))                    # the seeds, always
  assert "bills 10" in p.split("Other reasons you hold")[1]                # the rest: a count by topic
  tom.self_review({"my_reasons": [{"number": seeds + 31, "counts": 0.5}]}, set(), ("m",), {})
  assert tom.p.arguments[seeds + 30].strength == 0.5                        # the number maps back
  assert any(e["action"] == "reweigh" for e in tom.log)


def test_go_and_talk_checks():
  from mind.desk import Desk, talks_to
  assert talks_to("Maya Okonkwo about the jobs", "Maya Okonkwo") and talks_to("maya", "Maya Okonkwo")
  assert not talks_to("Tom", "Maya Okonkwo")
  check = Desk.check_outer
  s = {"people": ["Maya Okonkwo"], "places": ["Town square", "Lake park"], "sector": "Town square"}
  assert check(None, "talk", "Maya Okonkwo about noise", s) is None
  assert "already at Town square" in check(None, "go", "town square", s)
  assert check(None, "go", "Lake park", s) is None
  from mind_bridge import DeskHook
  assert DeskHook.FREE.search("relaxing at home") and not DeskHook.FREE.search("having breakfast")


def test_where_you_are_is_your_tile():
  from types import SimpleNamespace as NS
  from mind_bridge import DeskHook
  hook = DeskHook(bridge(), lambda p: "continue", lambda t: [0.1, 0.1, 0.1])
  tom = _persona("Tom Whitaker", act="Stony Brook:Setauket Market:counter:counter", doing="walking to the market")
  tom.scratch.curr_tile = (5, 5)
  hook.maze = NS(access_tile=lambda t: {"world": "Stony Brook", "sector": "Town square", "arena": "square"})
  s = hook._situation(tom, "x")
  assert s["sector"] == "Town square" and s["place"] == "Town square, square"   # not where he's heading
  assert not DeskHook.FREE.search("walking to the market to run an errand")


def test_meeting_page_is_neutral():
  from types import SimpleNamespace as NS
  from mind_bridge import DeskHook
  pages = []
  hook = DeskHook(bridge(), lambda p: pages.append(p) or "continue", lambda t: [0.1, 0.1, 0.1])
  tom, maya = _persona("Tom Whitaker"), _persona("Maya Okonkwo", doing="spending some time at Brooks Supply")
  tom.s_mem = NS(tree={"Stony Brook": {"Brooks Supply": {}, "Lake park": {}}})
  hook.decide_talk(tom, maya)
  assert "Maya Okonkwo is right here with you now, spending some time." in pages[0]
  assert "Brooks Supply" not in pages[0] and "Places you know" not in pages[0]
  assert "On the datacenter you are strongly against it." in pages[0]   # words, never the stance number


def test_stance_in_words_and_facts_in_note():
  b = MindBridge(NAMES, tempfile.mkdtemp(), facts="It is only a proposal.")
  tom = b.govs["Tom Whitaker"]
  before = tom.stance()
  p = b.review_prompt("Tom Whitaker", ["Maya Okonkwo"], "Maya: hi")
  assert "It is only a proposal." in p and f"{before:+.2f}" not in p      # facts shown, number not
  r = {"stance": "strongly for, she made me think", "why": "a sudden change of heart"}   # a word, no reasons
  tom.self_review(r, set(), ("m",), heard_lines={})
  assert tom.stance() == before                                           # naming a stance doesn't move it
  assert tom.p.stance_history[-1] == {"kind": "felt", "word": "strongly for", "why": "a sudden change of heart",
                                      "t": None, "causes": ["m"]}         # kept as how he says he feels
  assert stance_word("still strongly for it") == "strongly for" and stance_word(0.7) == "for"


def test_a_point_counts_only_if_they_said_it():
  b = bridge()
  maya = b.govs["Maya Okonkwo"]
  n = len(maya.p.arguments)
  made_up = dict(REVIEWS["Maya Okonkwo"], heard=[
    {"speaker": "Tom Whitaker", "claim": "the cooling towers drain the aquifer", "side": "against", "convinced": 0.9,
     "line": "the cooling towers will drain the whole aquifer dry", "why": "scary"},          # he never said it
    {"speaker": "Maya Okonkwo", "claim": "permanent jobs", "side": "for", "convinced": 0.9,
     "line": "It'll bring real permanent jobs to town.", "why": "I said it"},                  # her own line
    {"speaker": "Tom", "claim": "noise hurts homes", "side": "against", "convinced": 0.4,
     "line": "the noise will wreck my property value", "why": "fair"}])                        # his, by first name
  b.after_conversation(CONV, None, ask_from({**REVIEWS, "Maya Okonkwo": made_up}))
  assert [a.claim for a in maya.p.arguments[n:]] == ["noise hurts homes"]
  assert sum(e["reason"] == "not something they said" for e in maya.log) == 2


def test_the_one_left_behind_gets_a_last_line():
  from types import SimpleNamespace as NS
  import persona.cognitive_modules.converse as cv
  said = iter([("We need those jobs. Goodbye.", True), ("Jobs don't pay my bills.", False), ("They do.", False),
               ("I've heard enough, Maya. I need to get home.", True), ("Fair enough, Tom. Think about it.", True)])
  saved = cv.new_retrieve, cv.generate_summarize_agent_relationship, cv.generate_one_utterance
  cv.new_retrieve, cv.generate_summarize_agent_relationship = (lambda *a, **k: {}), (lambda *a: "neighbors")
  cv.generate_one_utterance = lambda maze, sp, other, r, chat, leaving=False: next(said)
  try:
    maya = NS(scratch=NS(name="Maya Okonkwo", act_description="walking"), desk_hook=object())
    tom = NS(scratch=NS(name="Tom Whitaker", act_description="walking"))
    chat = cv.agent_chat_v2(None, maya, tom)
  finally:
    cv.new_retrieve, cv.generate_summarize_agent_relationship, cv.generate_one_utterance = saved
  # the opener's leave on its first line isn't honoured: a talk takes at least MIN_LINES_V2 lines
  assert chat == [["Maya Okonkwo", "We need those jobs. Goodbye."], ["Tom Whitaker", "Jobs don't pay my bills."],
                  ["Maya Okonkwo", "They do."], ["Tom Whitaker", "I've heard enough, Maya. I need to get home."],
                  ["Maya Okonkwo", "Fair enough, Tom. Think about it."]]


def test_a_failing_mind_hook_falls_back_to_the_plain_turn():
  from datetime import datetime
  from types import SimpleNamespace as NS
  import persona.prompt_template.run_gpt_prompt as rgp
  def boom(*a, **k):
    raise ConnectionError("embedding server down")
  hook = NS(turn=boom, turn_memories=boom)
  sc = lambda name: NS(name=name, curr_time=datetime(2023, 2, 13, 9), curr_tile=(1, 1), get_str_iss=lambda: name)
  tom = NS(scratch=sc("Tom Whitaker"), a_mem=NS(seq_chat=[]), desk_hook=hook)
  maya = NS(scratch=sc("Maya Okonkwo"))
  maze = NS(access_tile=lambda t: {"world": "Stony Brook", "sector": "Town square", "arena": "square"})
  seen, saved = [], rgp.ChatGPT_safe_generate_response_OLD
  rgp.ChatGPT_safe_generate_response_OLD = lambda prompt, *a, **k: seen.append(prompt) or {"utterance": "Hi.", "end": False}
  try:
    out = rgp.run_gpt_generate_iterative_chat_utt(maze, tom, maya, {"Maya": [NS(description="Maya likes jobs")]},
                                                  "They meet.", [["Maya Okonkwo", "Morning, Tom."]])[0]
  finally:
    rgp.ChatGPT_safe_generate_response_OLD = saved
  assert out["utterance"] == "Hi." and "- Maya likes jobs" in seen[0]   # the original turn, unchanged


def test_memory_graph_grows_each_step_and_is_saved():
  from datetime import datetime
  from types import SimpleNamespace as NS
  def node(i, text, vec, kind_list, poignancy=5, filling=()):
    n = NS(node_id=f"node_{i}", description=text, embedding_key=text, created=datetime(2023, 2, 13, 9, i),
           poignancy=poignancy, filling=list(filling), type="chat" if kind_list is ch else "event" if kind_list is ev
           else "thought", node_count=i)
    kind_list.insert(0, n)   # the stream puts the newest first
    return text, vec
  ev, th, ch = [], [], []
  emb = dict([node(1, "Maya Okonkwo said it would bring jobs", [0, 1, 0], ch),
              node(2, "bench is idle", [0, 0, 1], ev, poignancy=1),
              node(3, "Tom worries the noise will hurt his house", [1, 0, 0.1], th, filling=["node_1"])])
  tom = NS(a_mem=NS(seq_event=ev, seq_thought=th, seq_chat=ch, embeddings=emb))
  town = {"Tom Whitaker": tom, "Maya Okonkwo": NS(a_mem=NS(seq_event=[], seq_thought=[], seq_chat=[], embeddings={}))}
  b = bridge()
  embed = lambda text: [1, 0, 0] if "noise" in text.lower() or "property" in text.lower() else [0, 0.2, 1]
  b.ingest(town, embed)
  g = b.graphs["Tom Whitaker"]
  assert {"node_1", "node_3"} <= set(g.nodes) and "node_2" not in g.nodes          # idle bench left out
  assert ("node_1", "person:Maya Okonkwo", "about") in g.links and ("node_3", "node_1", "from") in g.links
  assert any(k == "bears_on" for _, k, _ in g.neighbors("node_3"))                 # noise memory -> his noise reason
  assert g.nodes["node_1"]["source"] == "told" and g.nodes["node_3"]["source"] == "inferred"   # chat, thought
  n = len(g.nodes)
  b.ingest(town, embed)
  assert len(g.nodes) == n                                                       # nothing twice
  emb.update([node(4, "Tom saw trucks at the site", [0.5, 0.5, 0], ev)])
  b.ingest(town, embed)
  assert "node_4" in g.nodes                                                    # only what's new, read each step
  emb.update([node(5, "For Tom Whitaker's planning: Tom Whitaker needs to remember the noise", [1, 0, 0], th),
              node(6, "Tom Whitaker Tom Whitaker found the noise talk interesting", [1, 0, 0], th)])   # GA doubles it
  b.ingest(town, embed)
  assert "node_5" not in g.nodes and "node_6" not in g.nodes                       # GA's notes on a talk
  b.save()
  assert MindBridge(NAMES, os.path.dirname(b.folder)).graphs["Tom Whitaker"].links == g.links


TURN_PROMPT = "Tom and Maya are chatting.\nMaya Okonkwo: the noise will be fine\n---\nTask: what does Tom say?\n\nOutput format: {json}"


def _turn_setup(script):
  """Tom's graph with two noise memories linked to each other and one about jobs; a scripted inner voice."""
  from datetime import datetime
  from types import SimpleNamespace as NS
  from mind_bridge import DeskHook
  b = bridge()
  embed = lambda t: [t.lower().count("noise"), t.lower().count("jobs"), 0.01]
  g = b.graphs["Tom Whitaker"]
  g.add_memory("m1", "The trucks' noise kept me up all night", embed("noise"))
  g.add_memory("m2", "Noise at the old mill dropped house prices", embed("noise noise"), sources=["m1"])
  g.add_memory("m3", "Maya talked about jobs", embed("jobs"))
  asked = []
  hook = DeskHook(b, lambda p: "unused", embed, ask_fast=lambda p: asked.append(p) or next(script))
  tom = NS(scratch=NS(name="Tom Whitaker", curr_time=datetime(2023, 2, 13, 9)))
  return b, hook, tom, asked


def _turn_rows(b):
  return [json.loads(l) for l in open(os.path.join(b.folder, "Tom Whitaker", "turns.jsonl"))]


def test_turn_below_threshold_is_unchanged():
  b, hook, tom, asked = _turn_setup(iter([]))
  chat = [["Maya Okonkwo", "Lovely weather today."]]
  assert hook.turn(tom, "Maya Okonkwo", chat, TURN_PROMPT) == (TURN_PROMPT, None) and asked == []
  assert hook.turn(tom, "Maya Okonkwo", [], TURN_PROMPT) == (TURN_PROMPT, None)     # nothing heard yet
  assert _turn_rows(b)[0]["fired"] is False


def test_turn_cue_open_then_say():
  b, hook, tom, asked = _turn_setup(iter(["open 1", "say: Not with my house that close."]))
  chat = [["Maya Okonkwo", "The noise will be fine, honestly."]]
  prompt, think = hook.turn(tom, "Maya Okonkwo", chat, TURN_PROMPT)
  assert "Comes to mind: [1. The trucks' noise kept me...: something I noticed" in asked[0] and "· 2 memories]" in asked[0]   # unnamed cluster
  assert "all night" not in asked[0].split("Comes to mind:")[1] and "old mill" not in asked[0]   # a gist, not contents
  assert "> open 1" in asked[1] and "- The trucks' noise kept me up" in asked[1] and "old mill" in asked[1]
  head, tail = prompt.split("Output format:")
  assert "trucks' noise kept me up" in head and "Tom Whitaker was about to say: Not with my house that close." in head
  assert tail == " {json}" and think is None                 # the JSON turn (chat_turn) is unchanged
  g = b.graphs["Tom Whitaker"]
  assert len(g.nodes["m1"]["opened"]) == len(g.nodes["m2"]["opened"]) == 1 and "opened" not in g.nodes["m3"]
  row = _turn_rows(b)[0]
  assert row["fired"] and row["steps"] == 2 and row["valid"] == 2 and row["ended_with"] == "say"


def test_turn_offers_what_comes_to_mind_every_turn():
  """Not only past the cue threshold: whatever is active enough is offered, and "fired" is only logged."""
  from mind import turn
  b, hook, tom, asked = _turn_setup(iter(["say: Not again."]))
  old, turn.CUE_AT = turn.CUE_AT, 2.0                       # out of reach
  try:
    hook.turn(tom, "Maya Okonkwo", [["Maya Okonkwo", "The noise will be fine, honestly."]], TURN_PROMPT)
  finally:
    turn.CUE_AT = old
  row = _turn_rows(b)[0]
  assert "Comes to mind: [1." in asked[0] and row["fired"] is False and row["ended_with"] == "say"


def test_turn_prompt_carries_the_relevant_few():
  """Context rule: a turn prompt carries the most relevant retrieved memories; the rest are pointers."""
  from types import SimpleNamespace as NS
  b, hook, tom, asked = _turn_setup(iter([]))
  g = b.graphs["Tom Whitaker"]
  g.nodes[g.cluster_of("m1")]["name"] = "the noise"
  node = lambda i, text: NS(node_id=i, description=text)
  retrieved = {"Maya": [node("m3", "Maya talked about jobs")] + [node(f"x{k}", f"filler {k}") for k in range(14)],
               "noise": [node("m1", "The trucks' noise kept me up all night"), node("m3", "Maya talked about jobs")]
               + [node(f"y{k}", f"more {k}") for k in range(5)] + [node("m2", "Noise at the old mill")]}
  text = hook.turn_memories(tom, retrieved)
  lines = text.splitlines()
  assert lines[:2] == ["- Maya talked about jobs", "- The trucks' noise kept me up all night"]   # each focal point's best
  assert len(lines) == hook.TURN_MEMORIES + 1 and text.count("Maya talked about jobs") == 1      # no repeats
  assert "(and 17 more memories, less close to this moment, about the noise (1))" in lines[-1]


def test_turn_reads_only_exact_commands():
  """Messy answers an 8B model gives: sentences that start like a command are not one; JSON carries a line."""
  from mind.turn import parse
  tom = "Tom Whitaker"
  assert parse("Note that I disagree with her.", tom)[0] is None
  assert parse("Leave it, Pat, I'm not interested.", tom)[0] is None
  assert parse("Say what you want, Maya.", tom)[0] is None and parse("open the noise", tom)[0] is None
  assert parse("Leave.", tom) == ("leave", "") and parse("leave: I have to open the shop", tom) == ("leave", "I have to open the shop")
  assert parse("<think>she's dodging</think>\n**say:** Not with my house that close.", tom) == ("say", "Not with my house that close.")
  assert parse("Open 1 - the trucks", tom) == ("open", "1") and parse("- reflect: she dodges", tom) == ("reflect", "she dodges")
  assert parse("read people/maya-okonkwo.md", tom) == ("read", "people/maya-okonkwo.md") and parse("Read it later, Tom.", tom)[0] is None
  turn_json = '{"Tom Whitaker\'s private thought": "Not this again.", "Tom Whitaker": "Not interested, Pat.", ' \
              '"Does Tom Whitaker keep talking or leave?": "keep talking"}'
  assert parse(turn_json, tom) == ("say", "Not interested, Pat.")
  assert parse('```json\n{"command": "open 2"}\n```', tom) == ("open", "2")


def test_turn_invalid_command_and_cap():
  # one reflect a turn; anything unusable ends the looking and the turn answers from what it did
  b, hook, tom, asked = _turn_setup(iter(["reflect: she never answers about noise", "reflect: she never answers"]))
  tom.scratch.chat_thoughts = []
  chat = [["Maya Okonkwo", "Noise? What noise?"]]
  prompt, _ = hook.turn(tom, "Maya Okonkwo", chat, TURN_PROMPT, max_inner=3)
  assert "reflect: <thought>" in asked[0] and "reflect: <thought>" not in asked[1]   # not offered twice
  assert tom.scratch.chat_thoughts == [("Maya Okonkwo", "she never answers about noise")]   # into the review
  row = _turn_rows(b)[0]
  assert row["steps"] == 2 and row["valid"] == 1 and row["ended_with"] is None
  assert "she never answers about noise" in prompt and "already" not in prompt          # no rejection text
  assert "Tom Whitaker" not in hook.said                                                  # no line chosen
  b1, hook1, tom1, asked1 = _turn_setup(iter(["Hmm, I'm not sure.", "say: never asked"]))
  hook1.turn(tom1, "Maya Okonkwo", chat, TURN_PROMPT, max_inner=3)
  assert len(asked1) == 1 and _turn_rows(b1)[0]["valid"] == 0                            # not a command: stop
  b2, hook2, tom2, asked2 = _turn_setup(iter([]))
  assert hook2.turn(tom2, "Maya Okonkwo", chat, TURN_PROMPT, max_inner=0)[0].count("Comes to mind") == 1
  assert asked2 == []                                          # a cap of 0: cues shown, no inner steps
  b3, hook3, tom3, _ = _turn_setup(iter(["say: Not with my house that close."]))
  hook3.turn(tom3, "Maya Okonkwo", chat, TURN_PROMPT, max_inner=3)
  assert hook3.said["Tom Whitaker"] == {"utterance": "Not with my house that close.", "end": False}   # the line
  b4, hook4, tom4, _ = _turn_setup(iter(["leave: I've heard enough for today."]))
  hook4.turn(tom4, "Maya Okonkwo", chat, TURN_PROMPT, max_inner=3)
  assert hook4.said["Tom Whitaker"] == {"utterance": "I've heard enough for today.", "end": True}
  b5, hook5, tom5, _ = _turn_setup(iter(["say: noise? what noise?"]))
  p5, _ = hook5.turn(tom5, "Maya Okonkwo", chat, TURN_PROMPT, max_inner=3)
  assert "Tom Whitaker" not in hook5.said and "about to say" not in p5   # a copy: the turn prompt writes the line
  from types import SimpleNamespace as NS
  b6, hook6, tom6, _ = _turn_setup(iter(["say: My roof is not a bargaining chip, Maya."]))
  tom6.a_mem = NS(seq_chat=[NS(object="Maya Okonkwo", filling=[["Tom Whitaker", "My roof is not a bargaining chip!"]])])
  hook6.turn(tom6, "Maya Okonkwo", chat, TURN_PROMPT, max_inner=3)
  assert "Tom Whitaker" not in hook6.said             # nor a line from their last talk
  b7, hook7, tom7, _ = _turn_setup(iter(["open 1", "say: The trucks' noise kept me up all night!"]))
  hook7.turn(tom7, "Maya Okonkwo", chat, TURN_PROMPT, max_inner=3)
  assert "Tom Whitaker" not in hook7.said             # nor a memory it just opened, recited
  b8, hook8, tom8, _ = _turn_setup(iter(["say: The trucks' noise kept me up all night!"]))
  hook8.turn(tom8, "Maya Okonkwo", chat, TURN_PROMPT, max_inner=3)
  assert "Tom Whitaker" not in hook8.said             # nor one only offered, unopened


def test_emotion_is_off_unless_switched_on():
  b, hook, tom, asked = _turn_setup(iter(["say: Fine."]))
  scored = []
  hook.score = lambda line: scored.append(line) or {"arousal": 1.0, "valence": -1.0, "label": "anger"}
  prompt, think = hook.turn(tom, "Maya Okonkwo", [["Maya Okonkwo", "You're LYING, Tom! The noise is NOTHING!"]],
                            TURN_PROMPT)
  row = _turn_rows(b)[-1]
  assert scored == [] and row["emotion"] is False and row["budget"]["state"] == "calm" and "arousal" not in row
  assert think is None and "heart" not in prompt and len(asked) == 1   # the turn as before emotion
  assert hook.felt == {}


def test_turn_state_survives_a_resume():
  from mind_bridge import DeskHook
  b, hook, tom, asked = _turn_setup(iter(["say: No."]))
  hook.emotion_on = True
  hook.turn(tom, "Maya Okonkwo", [["Maya Okonkwo", "The noise will be fine, honestly."]], TURN_PROMPT)
  felt, counts = dict(hook.felt), list(hook.turn_counts)
  assert felt and counts[0] > 0
  b.save()
  again = DeskHook(MindBridge(NAMES, os.path.dirname(b.folder)), None, lambda t: [1, 0, 0])
  assert again.felt == felt and again.turn_counts == counts


def test_topic_clusters_and_nightly_naming():
  from mind.graph import MemoryGraph
  g = MemoryGraph()
  v = lambda *xs: list(xs)
  g.add_memory("j1", "Luis says the union needs the work", v(1, 0, 0, 0), importance=6)
  g.add_memory("j2", "Two years of patchy jobs for the crew", v(0.95, 0.2, 0, 0))
  g.add_memory("j3", "Luis thinks the site might hire locally", v(0.9, 0.1, 0.1, 0))
  g.add_memory("w1", "The well water tasted off", v(0, 0, 1, 0))
  g.add_memory("w2", "Cooling towers and the aquifer", v(0, 0, 0.6, 0.8))     # online: too far, its own cluster
  assert g.cluster_of("j1") == g.cluster_of("j2") == g.cluster_of("j3") != g.cluster_of("w1") != g.cluster_of("w2")
  jobs_id = g.cluster_of("j1")
  answers = iter(["Name: Will this mean real work for us?\nSummary: Luis thinks the crew needs it.\nI want a fair deal."])
  prompts = []
  log = g.nightly_clusters(lambda p: prompts.append(p) or next(answers), "Luis Hernandez", "2023-02-14")
  assert g.cluster_of("j1") == jobs_id                                          # the full re-cluster kept its id
  assert len(prompts) == 1 and "You are Luis Hernandez" in prompts[0] and "who said what" in prompts[0]
  jobs = g.nodes[jobs_id]                                                       # 3 members: named; the water ones not
  assert jobs["name"] == "Will this mean real work for us?"
  assert not any(g.nodes[c].get("name") for c in g.clusters() if c != jobs_id)
  summ = [i for i, n in g.nodes.items() if n["kind"] == "summary" and n["cluster"] == jobs_id][0]
  assert g.nodes[summ]["text"].startswith("Luis thinks the crew needs it.")
  assert {o for o, k, _ in g.neighbors(summ, "from")} == {"j1", "j2", "j3"}       # linked to its sources
  assert g.nightly_clusters(lambda p: 1 / 0, "Luis Hernandez") == []              # nothing changed: no calls
  for i in range(3):                                                              # a new topic grows
    g.add_memory(f"n{i}", f"the hum at night {i}", v(0, 1, 0, 0.05 * i))
  log = g.nightly_clusters(lambda p: "Name: the noise\nSummary: It hums.", "Luis Hernandez", "2023-02-15")
  assert g.nodes[g.cluster_of("n0")]["name"] == "the noise" and g.nodes[jobs_id]["name"].startswith("Will this")


def test_nightly_hook_logs():
  from datetime import datetime
  from types import SimpleNamespace as NS
  from mind_bridge import DeskHook
  b = bridge()
  for i in range(3):
    b.graphs["Tom Whitaker"].add_memory(f"m{i}", "noise again", [1, 0, 0.01 * i])
  asked, ledgers = [], iter([
    '{"settled": [], "new": [{"kind": "concession", "by": "Maya", "text": "the numbers are not published",'
    ' "line": "numbers aren\'t published yet"},'
    ' {"kind": "question", "by": "Tom", "text": "show the math", "line": "Then show us the math."},'
    ' {"kind": "promise", "by": "Maya", "text": "will publish the cost numbers", "line": "I will publish them"},'
    ' {"kind": "concession", "by": "Maya", "text": "wants the math", "line": "Then show us the math."}],'
    ' "my_reasons": [{"number": 1, "change": "weaker", "because": "She gave ground on the numbers"},'
    ' {"number": 2, "change": "stronger", "because": "I just feel it more"},'
    ' {"number": 3, "change": "stronger", "because": "Then show us the math."}]}',
    '{"settled": ["A", "a"], "new": [], "my_reasons": []}'])
  def ask(p):   # the reflection, then the ledger
    asked.append(p)
    return next(ledgers) if '"settled"' in p else "She gave ground on the numbers. Next time I'll ask who pays."
  hook = DeskHook(b, ask,
                  lambda t: [0, 1, 0] if "gave ground" in t else [1, 0, 0],   # the reflection unlike the rest
                  ask_fast=lambda p: ask(p) if '"settled"' in p else "Name: the noise\nSummary: It never stops.")
  chat = NS(node_id="c1", object="Maya Okonkwo", created=datetime(2023, 2, 13, 11), filling=[
    ["Maya Okonkwo", "You're right, numbers aren't published yet."], ["Tom Whitaker", "Then show us the math."]])
  old = NS(node_id="c0", object="Maya Okonkwo", created=datetime(2023, 2, 12, 11), filling=[["Tom Whitaker", "No."]])
  tom = NS(scratch=NS(name="Tom Whitaker", curr_time=datetime(2023, 2, 14, 0)), a_mem=NS(seq_chat=[chat, old]))
  b.graphs["Tom Whitaker"].add_memory("c1", "talking with Maya about the numbers", [1, 0, 0.5])   # ingested each step
  first = b.govs["Tom Whitaker"].p.arguments[0].strength
  hook.nightly(tom)
  rows = [json.loads(l) for l in open(os.path.join(b.folder, "Tom Whitaker", "graph_log.jsonl"))]
  assert rows[0]["action"] == "reflect" and rows[0]["on"] == "Maya Okonkwo"      # reflects first, on yesterday only
  assert len(asked) == 2 and "numbers aren't published" in asked[0] and '"No."' not in asked[0]
  assert "She gave ground on the numbers" in asked[1] and "1. " in asked[1]       # the ledger sees the reflection, reasons
  assert "What you weigh most: honesty, autonomy." in asked[0] and "How you talk:" in asked[0]   # reflect knows who he is
  assert "counts" not in asked[1].split("numbered:")[-1].split("Answer with")[0]  # no numbers to copy back
  assert b.govs["Tom Whitaker"].p.arguments[0].strength == round(first - 0.1, 4)  # one night: one step weaker
  assert rows[1]["action"] == "ledger" and rows[1]["new"] == [
    "Maya Okonkwo gave ground: the numbers are not published",
    "Maya Okonkwo still has to answer: show the math"]       # Tom asked: Maya owes it; the unsaid promise is dropped
  assert [m["number"] for m in rows[1]["reweighed"]] == [1]   # only a reason it could quote, never from its own line
  assert [r["action"] for r in rows][-2:] == ["name", "fade"] and rows[-2]["name"] == "the noise"
  g = b.graphs["Tom Whitaker"]
  r = g.nodes["reflection:Maya Okonkwo:2023-02-13"]
  assert {o for o, k, _ in g.neighbors(r["id"], "from")} >= {"c1"}             # linked to the talk it reflects on
  mem = hook.turn_memories(tom, {}, "Maya Okonkwo", [["Maya Okonkwo", "Morning, Tom."]])
  assert mem.startswith("- What you made of Maya Okonkwo when you last thought it over: She gave ground")
  assert "- Still open between you and Maya Okonkwo: Maya Okonkwo gave ground: the numbers are not published" in mem
  assert "noise again" in mem                                                   # and what the graph brings up
  assert mem.count("noise again") == 1                                          # near-identical ones only once
  assert "talking with Maya about the numbers" not in mem                       # the last talk is shown verbatim
  tom.scratch.curr_time = datetime(2023, 2, 15, 0); chat.created = datetime(2023, 2, 14, 9)
  hook.nightly(tom)                                                             # the next night builds on it
  assert "She gave ground on the numbers" in asked[-2] and "A. Maya Okonkwo gave ground" in asked[-2]
  assert "don't say them again" in asked[-2]                                    # the same words again: asked once more
  mem = hook.turn_memories(tom, {}, "Maya Okonkwo", [["Maya Okonkwo", "Hi."]])
  assert "not published" not in mem and "show the math" in mem                  # A settled (once), B still open


def test_stakes_in_note_and_graph():
  b = bridge()
  assert "What's at stake for you: The house is most of what I have saved" in b.note("Tom Whitaker")
  g = b.graphs["Tom Whitaker"]
  g.sync_mind(b.govs["Tom Whitaker"], lambda t: [1, 0, 0])
  assert {o for o, k, _ in g.neighbors("stake:2", "touches")} == {
    "reason:utility rates would go up.", "cause:grid upgrades", "cause:electric bills"}


def test_arousal_budget_table():
  from mind import emotion
  from mind.emotion import arousal, budget, carried, room_temperature, stand_in_score, uptake
  S, H = emotion.STIRRED_AT, emotion.HEATED_AT
  calm, stirred = budget(S - 0.01), budget(S + 0.01)
  assert (calm["max_inner"], calm["think"], calm["max_cues"], calm["felt"]) == (3, True, 3, None)
  assert (stirred["max_inner"], stirred["think"], stirred["max_cues"], stirred["stake_first"]) == (3, True, 2, True)
  assert stirred["felt"] == "You feel tense." and budget(S, "fear")["felt"] == "You feel uneasy."   # plain words
  assert budget(S, "fear")["search"] and not budget(S, "anger")["search"]          # anger stops looking
  # heated: the inner loop is skipped with a probability from 0.3 (at HEATED_AT) to 0.8 (at 1.0), seeded
  share = lambda level: sum(budget(level, seed=i)["skipped"] for i in range(2000)) / 2000
  assert abs(share(H) - 0.3) < 0.04 and abs(share(1.0) - 0.8) < 0.04 and share(H - 0.01) == 0
  assert budget(0.9, seed=7) == budget(0.9, seed=7)
  kept = next(budget(0.9, "anger", seed=i) for i in range(50) if not budget(0.9, seed=i)["skipped"])
  assert (kept["max_inner"], kept["search"], kept["felt"]) == (1, False, "You feel angry.")
  kept = next(budget(0.9, "fear", seed=i) for i in range(50) if not budget(0.9, "fear", seed=i)["skipped"])
  assert (kept["max_inner"], kept["search"], kept["felt"]) == (1, "stake", "You feel afraid.")   # threat-aimed
  skipped = next(budget(0.9, seed=i) for i in range(50) if budget(0.9, seed=i)["skipped"])
  assert (skipped["max_inner"], skipped["think"], skipped["max_cues"], skipped["stake_only"]) == (0, False, 1, True)
  # the stake hit ramps from STAKE_AT and scales with reactivity
  level, parts = arousal(0.5, room=0.4, stake_hit=(1 + emotion.STAKE_AT) / 2, stake_weight=0.8, provoked=0.0)
  assert parts == {"baseline": 0.1, "room": 0.2, "stake": 0.2, "provocation": 0.0} and level == 0.5
  assert arousal(0.5, 0, emotion.STAKE_AT, 1.0, 0)[1]["stake"] == 0
  assert arousal(0.5, 0.4, 0.8, 0.8, 0, label="sadness")[1]["room"] == 0.1                # sadness weighs less
  assert arousal(0.5, 0, 0, 0, 0, before=0.9)[0] == 0.9                            # carried over...
  assert abs(carried(0.9, 60, 0.5) - 0.5) < 1e-9 and carried(0.9, 6000, 0.5) < 0.11  # ...and decays to baseline
  assert abs(carried(0.9, 0, 0.5, lines=emotion.LINE_HALF) - 0.5) < 1e-9            # ...also line by line in a talk
  assert abs(carried(0.9, 150, 0.5, half_life=emotion.STAKE_HALF_LIFE_MIN) - 0.5) < 1e-9
  assert emotion.half_life({"stake": 0.2}, "anger") == 150 and emotion.half_life({"stake": 0}, "anger") == 60
  assert room_temperature([{"arousal": 1.0}, {"arousal": 0.0}]) < 0.5               # the latest line counts most
  sc = lambda a, label="neutral", v=-0.5: {"arousal": a, "label": label, "valence": v}
  assert emotion.provocation("This was all decided behind closed doors.", "Tom Whitaker", sc(0.2)) == 0.3
  assert emotion.provocation("Nobody is listening to us, it's rigged.", "Tom Whitaker", sc(0.2, v=0.4)) == 0.0
  assert emotion.provocation("You're a liar, Tom.", "Tom Whitaker", sc(0.6, "anger")) == 0.6
  assert emotion.provocation("The noise study is out.", "Tom Whitaker", sc(0.6, "anger")) == 0.0
  # the discount is for anger aimed at the resident, not at the developer or the process (report section 5.1)
  aimed = lambda line: emotion.aimed(line, "Tom Whitaker")
  assert aimed("You're a liar, Tom.") and aimed("Who cares what you think.")
  assert not aimed("The developer is lying to all of us!") and not aimed("It was decided behind closed doors.")
  # the 3-day run (audit B8): an insult or dismissal at the listener, in the same clause as "you" or the name
  assert aimed("If you can\u2019t stomach that, maybe you should\u2019ve stayed in your house and not worried about it.")
  assert aimed("You can spin numbers all you want, Maya, but the lake's water is just the tip of the iceberg.")
  for line in ("Tom, I get that you're worried, but let's not forget the bigger picture.",
               "You're worried about property values, but you're not considering the bigger picture.",
               "I get your concerns about property values, but let's talk about what's at stake for the whole town.",
               "Tom, I hear your fear, but I also see the chance to build something that works for everyone.",
               "You talk about transparency, Maya, but where's the data? The developer is lying to us.",
               "You know, the developer is lying."):
    assert not aimed(line), line
  assert uptake("stirred", True) == uptake("heated", True) == emotion.ANGER_UPTAKE and uptake("calm", True) == 1
  assert uptake("heated", False) == 1.0
  assert stand_in_score("You're LYING and it's ridiculous!")["label"] == "anger"
  assert stand_in_score("See you at the market.")["label"] == "neutral"

def _felt_setup(script):
  """Tom with his stakes in his graph: 'house' lines hit his first stake (his savings in the house)."""
  from datetime import datetime
  from types import SimpleNamespace as NS
  from mind_bridge import DeskHook
  b = bridge()
  embed = lambda t: [t.lower().count(w) for w in ("noise", "jobs", "house", "pay", "tax")] + [0.01]
  g = b.graphs["Tom Whitaker"]
  g.sync_mind(b.govs["Tom Whitaker"], embed)
  g.add_memory("m1", "The trucks' noise kept me up all night", embed("noise"))
  g.add_memory("m3", "My house is all I have", embed("house"))
  g.add_memory("m4", "Maya talked about jobs", embed("jobs"))
  asked = []
  hook = DeskHook(b, lambda p: "unused", embed, ask_fast=lambda p: asked.append(p) or next(script), emotion_on=True)
  tom = NS(scratch=NS(name="Tom Whitaker", curr_time=datetime(2023, 2, 13, 9)))
  return b, hook, tom, asked


def test_calm_stirred_heated_turns():
  from datetime import timedelta
  from mind import emotion
  b, hook, tom, asked = _felt_setup(iter(["say: It won't be fine."]))
  prompt, think = hook.turn(tom, "Maya Okonkwo", [["Maya Okonkwo", "The noise will be fine, honestly."]], TURN_PROMPT)
  row = _turn_rows(b)[-1]
  assert row["budget"]["state"] == "calm" and think is None and "You feel" not in prompt and len(asked) == 1
  assert "search <words>" in asked[0] and row["uptake"] == 1.0

  # stirred by a dismissal: thinking and inner steps kept, but an angry resident can't search
  b, hook, tom, asked = _felt_setup(iter(["search noise", "say: Fine."]))
  prompt, think = hook.turn(tom, "Maya Okonkwo", [["Maya Okonkwo", "That's ridiculous, Tom. The noise is nothing."]],
                            TURN_PROMPT)
  row = _turn_rows(b)[-1]
  assert row["budget"]["state"] == "stirred" and row["parts"]["provocation"] > 0 and think is None
  assert "You feel annoyed." in prompt.split("Output format:")[0] and len(asked) == 1   # not offered: looking ends
  assert "search <words>" not in asked[0] and row["valid"] == 0
  assert row["uptake"] == hook.uptake("Tom Whitaker", "Maya Okonkwo", tom.scratch.curr_time) == 0.75
  assert hook.uptake("Tom Whitaker", "Maya Okonkwo", tom.scratch.curr_time + timedelta(hours=3)) == 1.0
  assert hook.uptake("Tom Whitaker", "Luis Hernandez", tom.scratch.curr_time) == 1.0

  # stirred by an ally's anger at the developer: no discount on the ally
  b, hook, tom, asked = _felt_setup(iter(["say: Right."]))
  hook.turn(tom, "Maya Okonkwo", [["Maya Okonkwo", "The developer is LYING to all of us, it's an outrage!"]], TURN_PROMPT)
  row = _turn_rows(b)[-1]
  assert row["budget"]["state"] != "calm" and row["aimed"] is False and row["uptake"] == 1.0

  # heated by an insult that hits his house: stake picked by cos x weight, ramped and scaled by reactivity
  b, hook, tom, asked = _felt_setup(iter(["say: Get out."]))
  line = "You're lying, Tom! Your house house is worth NOTHING and the jobs matter more!"
  prompt, think = hook.turn(tom, "Maya Okonkwo", [["Maya Okonkwo", line]], TURN_PROMPT)
  row = _turn_rows(b)[-1]
  assert row["budget"]["state"] == "heated" and row["budget"]["p_skip"] == 0.8 and "You feel angry." in prompt
  assert row["parts"]["stake"] == round(0.9 * (0.894 - emotion.STAKE_AT) / (1 - emotion.STAKE_AT) * 0.562, 3) and "house" in row["stake"]
  assert think is (False if row["budget"]["skipped"] else None) and len(asked) == (0 if row["budget"]["skipped"] else 1)
  assert len(row["cues"]) == 1 and row["cues"][0].startswith("My house is all I...") and "jobs" not in prompt.split("Comes to mind:")[1].split("\n")[0]
  # the same talk calming down: arousal falls line by line though game time stands still
  states = []
  for _ in range(20):
    hook.turn(tom, "Maya Okonkwo", [["Maya Okonkwo", "See you."]], TURN_PROMPT)
    states.append(_turn_rows(b)[-1]["budget"]["state"])
  assert states[0] == "heated" and states[-1] == "calm" and states.index("calm") > states.index("stirred")
  tom.scratch.curr_time += timedelta(hours=4)
  hook.turn(tom, "Maya Okonkwo", [["Maya Okonkwo", "See you."]], TURN_PROMPT)
  assert _turn_rows(b)[-1]["budget"]["state"] == "calm"                             # cooled off by later

  # afraid and heated, loop not skipped: search is allowed but aimed at the stake
  b, hook, tom, asked = _felt_setup(iter(["search noise", "say: I'm scared."]))
  saved = emotion.SKIP_AT_HEATED, emotion.SKIP_AT_MAX
  emotion.SKIP_AT_HEATED = emotion.SKIP_AT_MAX = 0.0
  try:
    hook.turn(tom, "Maya Okonkwo", [["Maya Okonkwo", "I'm scared, Tom, terrified! What if your house house floods? "
                                                     "DANGER!"]], TURN_PROMPT)
  finally:
    emotion.SKIP_AT_HEATED, emotion.SKIP_AT_MAX = saved
  row = _turn_rows(b)[-1]
  assert row["budget"]["state"] == "heated" and row["budget"]["search"] == "stake" and row["steps"] == 1
  assert "My house is all I have" in row["trace"][0]["result"]                      # "noise" + the house stake


def test_own_shouting_does_not_heat_the_resident():
  levels = []
  for chat in ([["Maya Okonkwo", "See you."]],
               [["Tom Whitaker", "You're LYING! It's an OUTRAGE, damn it!"], ["Maya Okonkwo", "See you."]]):
    b, hook, tom, asked = _felt_setup(iter(["say: Bye."]))
    hook.turn(tom, "Maya Okonkwo", chat, TURN_PROMPT)
    levels.append(_turn_rows(b)[-1]["arousal"])
  assert levels[0] == levels[1]


def test_points_from_someone_it_is_angry_at_weigh_less():
  b, hook, tom, asked = _felt_setup(iter(["say: No."] * 5))
  line = "You're lying, Tom! Your house house is worth NOTHING and the jobs matter more!"
  hook.turn(tom, "Maya Okonkwo", [["Maya Okonkwo", line]], TURN_PROMPT)
  hook.turn(tom, "Maya Okonkwo", [["Maya Okonkwo", "Liar, Tom!"]], TURN_PROMPT)   # twice: trust still drops once
  assert hook.uptake("Tom Whitaker", "Maya Okonkwo", tom.scratch.curr_time) == 0.75
  conv = {"time": "t", "speakers": NAMES, "utterances": [["Maya Okonkwo", line], ["Tom Whitaker", "No."]]}
  point = {"heard": [{"speaker": "Maya", "claim": "jobs matter more", "side": "for", "convinced": 0.4,
                      "line": "the jobs matter more"}]}
  tom_gov = b.govs["Tom Whitaker"]
  trust0 = tom_gov.p.relations.people.get("Maya Okonkwo", {}).get("trust", 0.5)
  b.after_conversation(conv, tom.scratch.curr_time, lambda name, p: json.dumps(point if name == "Tom Whitaker" else {}))
  assert tom_gov.p.arguments[-1].strength == 0.3                         # 0.4 x 0.75: still worked up at her
  assert tom_gov.p.relations.people["Maya Okonkwo"]["trust"] == round(trust0 - 0.05, 4)   # uncivil: trust down once
  logged = [e for e in tom_gov.log if e["action"] == "adjust_trust"] or [
    json.loads(l) for l in open(os.path.join(b.folder, "Tom Whitaker", "mind_log.jsonl")) if '"adjust_trust"' in l]
  assert len(logged) == 1 and "Mutz" in logged[0]["reason"]
  hook.emotion_on = False                                                # emotion off: as the resident gave it
  b.after_conversation(dict(conv, utterances=conv["utterances"] + [["Maya Okonkwo", "Bye."]]), tom.scratch.curr_time,
                       lambda name, p: json.dumps(point if name == "Tom Whitaker" else {}))
  assert tom_gov.p.arguments[-1].strength == 0.4
  hook.emotion_on = True                                                 # a second uncivil talk the same day:
  hook.turn(tom, "Maya Okonkwo", [["Maya Okonkwo", "Liar, Tom!"]], TURN_PROMPT)
  b.after_conversation(dict(conv, utterances=conv["utterances"] + [["Maya Okonkwo", "Liar, Tom!"]]),
                       tom.scratch.curr_time, lambda name, p: "{}")
  assert tom_gov.p.relations.people["Maya Okonkwo"]["trust"] == round(trust0 - 0.05, 4)   # capped: once a day


def test_fear_and_being_heard_weigh_more():
  b, hook, tom, asked = _felt_setup(iter(["say: Hm."] * 5))
  tom_gov, now = b.govs["Tom Whitaker"], tom.scratch.curr_time
  tom_gov.p.relations.people["Maya Okonkwo"] = {"trust": 0.7, "closeness": 0.0}
  line = "I'm scared, Tom, terrified! What if your house house floods? DANGER!"   # afraid, about his house, to him
  hook.turn(tom, "Maya Okonkwo", [["Maya Okonkwo", line]], TURN_PROMPT)
  # heard x1.1 on all her points; afraid about the house (noise_property) x1.15 more, capped at 1.2
  assert hook.uptakes("Tom Whitaker", ["Maya Okonkwo"], now) == {"Maya Okonkwo": 1.1,
                                                               ("Maya Okonkwo", "noise_property"): 1.2}
  tom_gov.p.relations.people["Maya Okonkwo"]["trust"] = 0.5               # a stranger's trust: no fear boost
  assert ("Maya Okonkwo", "noise_property") not in hook.uptakes("Tom Whitaker", ["Maya Okonkwo"], now)
  tom_gov.p.relations.people["Maya Okonkwo"]["trust"] = 0.7
  conv = {"time": "t", "speakers": NAMES, "utterances": [["Maya Okonkwo", line], ["Tom Whitaker", "Hm."]]}
  point = {"heard": [{"speaker": "Maya", "claim": "the house could flood", "topic": "noise_property", "side": "against",
                      "convinced": 0.5, "line": "What if your house house floods?"}]}
  b.after_conversation(conv, now, lambda name, p: json.dumps(point if name == "Tom Whitaker" else {}))
  assert tom_gov.p.arguments[-1].strength == 0.6                          # 0.5 x 1.2
  assert tom_gov.p.relations.people["Maya Okonkwo"]["trust"] == 0.75      # heard: trust up once
  assert hook.uptakes("Tom Whitaker", ["Maya Okonkwo"], now) == {"Maya Okonkwo": 1.0}   # cleared after the talk


def test_turn_follows_links_and_refuses_repeats():
  """An opened memory offers what it links to, numbered; opening one follows the thread (and strengthens the links
  that led there). Repeating a command, or a second reflect, ends the looking and is not counted as valid."""
  from mind import turn
  b, hook, tom, asked = _turn_setup(iter(["open 1", "open 2", "open 2"]))
  g = b.graphs["Tom Whitaker"]
  g.add_memory("m4", "Dad sold the farm the year the mill came", [0, 0, 1], sources=["m2"])
  assert "[2. " in hook.turn(tom, "Maya Okonkwo", [["Maya Okonkwo", "The noise will be fine."]],
                             TURN_PROMPT, max_inner=0)[0]   # one hop away: offered straight off
  offer, turn.OFFER_AT = turn.OFFER_AT, turn.POINTER_AT                   # too faint to offer: reached as a lead
  try:
    prompt, _ = hook.turn(tom, "Maya Okonkwo", [["Maya Okonkwo", "The noise will be fine."]], TURN_PROMPT, max_inner=3)
  finally:
    turn.OFFER_AT = offer
  assert "Linked to these, to open next: [2. Dad sold the farm" in asked[1]
  assert "Dad sold the farm the year the mill came" in prompt.split("Output format:")[0]
  assert len(g.nodes["m4"]["opened"]) == 1 and ("m4", "m2", "from") in g.used
  assert len(asked) == 3 and _turn_rows(b)[-1]["valid"] == 2                      # the repeat ended it
  b, hook, tom, asked = _turn_setup(iter(["reflect: she dodges", "reflect: she dodges again", "say: No."]))
  tom.scratch.chat_thoughts = []
  hook.turn(tom, "Maya Okonkwo", [["Maya Okonkwo", "Noise? What noise?"]], TURN_PROMPT, max_inner=3)
  assert len(asked) == 2 and len(tom.scratch.chat_thoughts) == 1


def test_news_read_becomes_known():
  b = bridge()
  b.facts = "What is actually known: no figures had been published."
  b.add_news("Tom Whitaker", "2023-02-14 08:00:00", "You read in the local paper this morning: about 40 permanent jobs.")
  note = b.note("Tom Whitaker")
  assert "Reported in the local paper since" in note and "- 2023-02-14: about 40 permanent jobs." in note
  assert "local paper" not in b.note("Maya Okonkwo")                              # only who read it
  assert MindBridge(NAMES, os.path.dirname(b.folder)).news_of("Tom Whitaker", "2023-02-13")   # kept on resume
  assert not b.news_of("Tom Whitaker", "2023-02-15")


def test_what_was_said_becomes_told_memories():
  from datetime import datetime
  b = MindBridge(NAMES, tempfile.mkdtemp(), embed=lambda t: [1, 0, len(t) % 7])
  conv = {"time": "t", "speakers": NAMES, "utterances": [["Maya Okonkwo", "The jobs matter more than the hum."],
                                                         ["Tom Whitaker", "Not to me."]]}
  review = {"heard": [{"speaker": "Maya", "claim": "jobs matter more", "side": "for", "convinced": 0,
                       "line": "The jobs matter more than the hum."},
                      {"speaker": "Maya", "claim": "taxes go down", "side": "for", "convinced": 0.5,
                       "line": "Your taxes will go down."}], "i_said": ["the hum is not worth it"]}
  b.after_conversation(conv, datetime(2023, 2, 13, 9), lambda name, p: json.dumps(review if name == "Tom Whitaker" else {}))
  told = [n for i, n in b.graphs["Tom Whitaker"].nodes.items() if i.startswith("told:")]
  assert [n["text"] for n in told] == ['Maya Okonkwo told me jobs matter more: "The jobs matter more than the hum." '
                                       "I didn't buy it."] and told[0]["source"] == "told"
  mine = [n["text"] for i, n in b.graphs["Tom Whitaker"].nodes.items() if i.startswith("said:")]
  assert mine == ["I told Maya Okonkwo: the hum is not worth it"]                 # its own words, remembered too


def test_parse_reads_qwens_slips():
  assert MindBridge.parse('{"a": 1}}') == {"a": 1}                    # a stray "}" after it (2 of 8 reviews lost)
  assert MindBridge.parse('<think>{x}</think> {"a": {"b": 2}} done') == {"a": {"b": 2}}
  assert MindBridge.parse('{ " "number": 1}') == {}
  assert MindBridge.parse('{"t": "ok", "heard": [{"claim": "a", "conv') == {"t": "ok", "heard": [{"claim": "a"}]}   # cut off
  assert MindBridge.parse('{"a": 1} <think>{"a": 2}') == {"a": 1} and MindBridge.parse('<think>{"a": 2}') == {}   # unclosed think


def test_status_keeps_no_stance():
  from persona.cognitive_modules.plan import no_stance
  tom = ("Status: Tom Whitaker remains leaning against the datacenter proposal, pushing for transparency. "
         "He plans to walk through the Town square in the evening. Maya is in favor of it. He opposes it.")
  assert no_stance(tom) == "He plans to walk through the Town square in the evening."


def test_values_and_style_reach_turn_and_review():
  b = bridge()
  note = b.note("Maya Okonkwo")
  assert "What you weigh most: being good at what you do, achievement, loyalty, autonomy." in note   # one tie group
  assert "How you talk: You talk easily" in note and note in b.review_prompt("Maya Okonkwo", ["Tom Whitaker"], "x: y")


def test_review_example_takes_no_side():
  from mind_bridge import SELF_REVIEW
  shape = SELF_REVIEW.split("Answer with JSON only")[1].split('"side" is')[0]
  assert not re.search(r"\b(for|against)\b\"|\d\.\d", shape.replace("<for or against>", ""))   # no side, no number
  assert "cooling" not in SELF_REVIEW and "Sam Ortiz" not in SELF_REVIEW


def _v1_prompts():
  """Every prompt kind v2 changes, built with MIND_PROMPTS off, for test_v1_prompts_unchanged."""
  from datetime import datetime
  from types import SimpleNamespace as NS
  import persona.prompt_template.run_gpt_prompt as rgp
  from mind_bridge import DeskHook
  out, b = {}, bridge()
  out["review"] = b.review_prompt("Tom Whitaker", ["Maya Okonkwo"], "Maya Okonkwo: jobs\nTom Whitaker: noise", ["hm"])
  pages = []
  embed = lambda t: [t.count("Maya"), t.count("garden"), 0.1]
  hook = DeskHook(b, lambda p: pages.append(p) or "continue", embed)
  hook.decide_talk(_persona("Tom Whitaker"), _persona("Maya Okonkwo"))
  out["desk"] = pages[0]
  b2, hook2, tom, asked = _turn_setup(iter(["open 1", "say: Not with my house that close."]))
  out["turn_final"] = hook2.turn(tom, "Maya Okonkwo", [["Maya Okonkwo", "The noise will be fine, honestly."]], TURN_PROMPT)[0]
  out["turn_inner"] = asked[0]
  b3, asked3 = bridge(), []
  ask = lambda p: asked3.append(p) or ('{"settled": [], "new": [], "my_reasons": []}' if '"settled"' in p else "I keep thinking about it.")
  hook3 = DeskHook(b3, ask, lambda t: [1, 0, 0], ask_fast=lambda p: ask(p) if '"settled"' in p else "Name: x\nSummary: y")
  chat = NS(node_id="c1", object="Maya Okonkwo", created=datetime(2023, 2, 13, 11),
            filling=[["Maya Okonkwo", "Numbers aren't published yet."], ["Tom Whitaker", "Then show us the math."]])
  hook3.nightly(NS(scratch=NS(name="Tom Whitaker", curr_time=datetime(2023, 2, 14, 0)), a_mem=NS(seq_chat=[chat])))
  out["reflect"], out["ledger"] = asked3[0], asked3[1]
  seen, saved = [], rgp.ChatGPT_safe_generate_response_OLD
  rgp.ChatGPT_safe_generate_response_OLD = lambda prompt, *a, **k: seen.append(prompt) or {"utterance": "Hi.", "end": False}
  sc = lambda name: NS(name=name, curr_time=datetime(2023, 2, 13, 9), curr_tile=(1, 1), get_str_iss=lambda: name + " iss")
  plain = NS(turn=lambda p, o, c, prompt: (prompt, None), turn_memories=lambda *a: "- a memory\n", said={})
  try:
    rgp.run_gpt_generate_iterative_chat_utt(
      NS(access_tile=lambda t: {"world": "Stony Brook", "sector": "Town square", "arena": "square"}),
      NS(scratch=sc("Tom Whitaker"), a_mem=NS(seq_chat=[]), desk_hook=plain), NS(scratch=sc("Maya Okonkwo")),
      {}, "They meet.", [["Maya Okonkwo", "Morning, Tom."]])
  finally:
    rgp.ChatGPT_safe_generate_response_OLD = saved
  out["turn"] = seen[0]
  return out


V1_HASHES = {"review": "01303a2582a8a7ba", "desk": "a777fe48b99bc825", "turn_final": "fd07f2551675ea96",
             "turn_inner": "971a91546b47bbaa", "reflect": "878ac6372fda3d50", "ledger": "fbfb371ede772fa6",
             "turn": "431432ba2110b60f"}   # sha256 prefixes of each prompt before MIND_PROMPTS existed


def test_v1_prompts_unchanged():
  import hashlib
  from mind import v2
  assert not v2.ON, "run the tests with MIND_PROMPTS unset (v1)"
  got = {k: hashlib.sha256(p.encode()).hexdigest()[:16] for k, p in _v1_prompts().items()}
  assert got == V1_HASHES, {k: got[k] for k in got if got[k] != V1_HASHES[k]}


if __name__ == "__main__":
  tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
  for t in tests: t()
  print(f"{len(tests)} passed")

