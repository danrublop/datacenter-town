"""MIND_PROMPTS=v2 checks: words -> numbers, mv=2 rows, seeded shuffling, the turn prompt and the desk page.
Run: python test_mind_v2.py   (this file sets the switch before importing the sim; test_mind_bridge.py runs v1)"""
import os
os.environ["MIND_PROMPTS"] = "v2"
import json, tempfile
from datetime import datetime
from types import SimpleNamespace as NS

from mind import emotion, v2
from mind.layers import TOPICS
from mind_bridge import MindBridge, DeskHook
from mind.desk import COMMANDS

NAMES = ["Tom Whitaker", "Maya Okonkwo"]
CONV = {"step": 3, "time": "February 13, 2023, 09:00:00", "speakers": NAMES,
        "utterances": [["Maya Okonkwo", "It'll bring real permanent jobs to town."],
                       ["Tom Whitaker", "And noise. The noise will wreck my property value."]]}


def bridge():
  return MindBridge(NAMES, tempfile.mkdtemp())


def _persona(name, act="Stony Brook:Town square:square:bench", doing="sitting on a bench"):
  nodes = []
  am = NS(seq_event=nodes, seq_thought=[], seq_chat=[], embeddings={})
  sc = NS(name=name, act_address=act, act_description=doing, curr_time=datetime(2023, 2, 13, 9),
          daily_plan_req="tends to errands.", chatting_with_buffer={})
  return NS(scratch=sc, a_mem=am)


def test_word_levels_round_trip():
  assert v2.LEVELS == {"not at all": 0.0, "a little": 0.2, "somewhat": 0.5, "a lot": 0.8}
  assert v2.level_word(0.0) == "not at all" and v2.level_word(0.95) == "a lot" and v2.level_word(0.5) == "somewhat"
  b = bridge()
  p = b.govs["Tom Whitaker"].p
  labels = b.reason_labels("Tom Whitaker", ["Maya Okonkwo"], "", "Tom Whitaker|t|review", TOPICS)
  label, number = next(iter(labels.items()))
  a = p.arguments[number - 1]
  r = {"thoughts": "hm", "heard": {}, "causes": [], "trust": [], "stance": "against", "why": "",
       "my_reasons": [{"reason": label, "why": "said so", "counts": "a lot", "because": "p"}]}
  out = b.from_words("Tom Whitaker", r, [], labels)
  assert out["my_reasons"] == [{"number": number, "counts": 0.8, "why": "said so", "because": "p"}]
  r["my_reasons"][0]["counts"] = v2.level_word(a.strength)
  assert b.from_words("Tom Whitaker", r, [], labels)["my_reasons"] == []
  r["my_reasons"][0]["counts"] = "lots"
  assert b.from_words("Tom Whitaker", r, [], labels)["my_reasons"] == []


def test_v2_review_asks_in_words_and_stamps_mv():
  b = bridge()
  tom = b.govs["Tom Whitaker"]
  n0, before = len(tom.log), tom.stance()
  calls = []

  def ask(name, prompt, think=True, max_tokens=900, format=None):
    calls.append((name, prompt, think, format))
    if format and "points" in format["properties"]:
      return json.dumps({"points": [{"speaker": "Maya Okonkwo", "line": "It'll bring real permanent jobs",
                                     "point": "brings permanent jobs", "topic": "jobs_tax", "side": "for"}],
                         "i_said": ["the noise"]})
    return json.dumps({"thoughts": "jobs are real", "my_reasons": [], "causes": [], "trust": [],
                       "heard": {"brings permanent jobs": {"why": "numbers add up", "counts": "somewhat"}},
                       "stance": "against", "why": ""})

  out = b.after_conversation(CONV, None, ask)
  assert [c[0] for c in calls] == ["Tom Whitaker", "Tom Whitaker", "Maya Okonkwo", "Maya Okonkwo"]
  assert [c[2] for c in calls] == [False, True, False, True]
  assert calls[1][3]["properties"]["heard"]["properties"]["brings permanent jobs"]["properties"]["counts"]["enum"] == list(v2.LEVELS)
  tom_review = out["Tom Whitaker"]
  assert tom_review["heard"][0]["claim"] == "brings permanent jobs" and tom_review["heard"][0]["convinced"] == 0.5
  assert any(a.claim == "brings permanent jobs" and a.strength == 0.5 for a in tom.p.arguments)
  assert tom.stance() != before
  assert all(r.get("mv") == 2 for r in tom.log[n0:])
  b.log_stances(CONV["time"])
  rows = [json.loads(l) for l in open(os.path.join(b.folder, "stances.jsonl"))]
  assert rows[-1]["mv"] == 2


def test_shuffling_is_seeded_and_logged():
  items = list(range(20))
  assert v2.shuffled(items, "s") == v2.shuffled(items, "s") and v2.shuffled(items, "s") != items
  assert sorted(v2.shuffled(items, "s")) == items and items == list(range(20))
  b = bridge()
  embed = lambda t: [t.lower().count("noise"), t.lower().count("jobs"), 0.01]
  g = b.graphs["Tom Whitaker"]
  g.add_memory("m1", "The trucks' noise kept me up all night", embed("noise"))
  g.add_memory("m2", "Noise at the old mill dropped house prices", embed("noise noise"))
  g.add_memory("m3", "Maya talked about jobs", embed("jobs"))
  asked = []
  hook = DeskHook(b, lambda p: "unused", embed, ask_fast=lambda p: asked.append(p) or "say: Not with my house that close.")
  tom = NS(scratch=NS(name="Tom Whitaker", curr_time=datetime(2023, 2, 13, 9)))
  chat = [["Maya Okonkwo", "The noise will be fine, and the jobs will be real."]]
  seen = []
  natural = v2.shuffled
  v2.shuffled = lambda xs, seed: seen.append((list(xs), seed)) or list(reversed(list(xs)))
  try:
    hook.turn(tom, "Maya Okonkwo", chat, "TURN")
  finally:
    v2.shuffled = natural
  row = json.loads(open(os.path.join(b.folder, "Tom Whitaker", "turns.jsonl")).readline())
  assert row["mv"] == 2
  assert row["seed"] == f"Tom Whitaker|{tom.scratch.curr_time}|turn|{len(chat)}"
  assert seen and seen[0][1] == row["seed"] and len(seen[0][0]) >= 2
  assert row["cues"] == [p["label"] for p in seen[0][0]][::-1]


def test_turn_prompt_v2_shape():
  b = bridge()
  hook = DeskHook(b, lambda p: "{}", lambda t: [t.count("noise"), 0.01])
  tom = _persona("Tom Whitaker")
  chat = [["Maya Okonkwo", "The noise will be fine."], ["Tom Whitaker", "Not with trucks all night."]]
  hook.turn_memories = lambda *a, **k: "- heard from Maya Okonkwo, 2023-02-14: the noise is fine"
  p = hook.turn_prompt(tom, "Maya Okonkwo", chat, {})
  sys_, user = p.split(v2.SYSTEM_END)
  assert sys_.startswith("You are Tom Whitaker.") and "What you rated as mattering most" in sys_
  order = [user.index(h) for h in ("## Where you begin", "## Now", "## What comes to mind", "## The conversation",
                                   "## Your turn", "Output format:")]
  assert order == sorted(order)
  assert "Me: Not with trucks all night." in user and "Maya Okonkwo: The noise will be fine." in user
  assert "- Not with trucks all night." in user.split("## Points you have already made")[1].split("## The conversation")[0]
  assert "Here is a brief description of" not in p and "is their own person" not in p
  assert "Output format:" in p.split("## Your turn")[1] and p.count("Output format:") == 1
  assert "Maya Okonkwo is leaving now: this is your last line" in hook.turn_prompt(tom, "Maya Okonkwo", chat, {}, leaving=True)
  hook.turn_memories = lambda *a, **k: "- x" * 400
  sec = hook.turn_prompt(tom, "Maya Okonkwo", chat, {}).split("## What comes to mind\n")[1].split("\n\n")[0]
  assert len(sec) / 4.37 <= 301, len(sec)
  from mind import turn
  assert turn.insert(p, "CUES").index("CUES") < turn.insert(p, "CUES").index("## Your turn")
  assert "## Your turn" not in p[:turn.task_at(p)]
  assert p.count("## Where you begin") == 1
  inner = turn.page("HEAD", "CUES", [], "Tom Whitaker") + "".join(
    turn.final_prompt("P", "CUES", {"done": [("open 1", "x")], "verb": verb, "draft": "Hi."}, "Tom Whitaker") for verb in ("say", "leave"))
  assert "Before you answer, you can look into" in inner and "What you just did in your head:" in inner
  assert "You were about to say: Hi." in inner and "You had decided to leave." in inner and "Tom" not in inner


def test_turn_prompt_v2_reaches_the_model_split():
  import persona.prompt_template.run_gpt_prompt as rgp
  b = bridge()
  pages = []
  embed = lambda t: [t.count("Maya"), 0.01]
  hook = DeskHook(b, lambda p: pages.append(p) or "{}", embed)
  seen, saved = [], rgp.ChatGPT_safe_generate_response_OLD
  rgp.ChatGPT_safe_generate_response_OLD = lambda prompt, *a, **k: seen.append(prompt) or {"utterance": "Hi.", "end": False}
  sc = lambda name: NS(name=name, curr_time=datetime(2023, 2, 13, 9), curr_tile=(1, 1), act_description="walking",
                       get_str_iss=lambda: "ISS " + name)
  tom = NS(scratch=sc("Tom Whitaker"), a_mem=NS(seq_chat=[]), desk_hook=hook)
  maya = NS(scratch=sc("Maya Okonkwo"))
  try:
    rgp.run_gpt_generate_iterative_chat_utt(
      NS(access_tile=lambda t: {"world": "Stony Brook", "sector": "Town square", "arena": "square"}),
      tom, maya, {}, "They meet.", [["Maya Okonkwo", "Morning, Tom."]])
  finally:
    rgp.ChatGPT_safe_generate_response_OLD = saved
  assert v2.SYSTEM_END in seen[0] and "## Your turn" in seen[0] and "ISS Tom" not in seen[0]


def test_desk_page_v2_shuffles_menu_thinks_off_and_says_so_far():
  b = bridge()
  calls = []
  embed = lambda t: [t.count("Maya"), t.count("garden"), 0.01]
  hook = DeskHook(b, lambda p: calls.append(("ask", p)) or "continue", embed,
                  ask_fast=lambda p, **kw: calls.append(("fast", p)) or "continue")
  tom, maya = _persona("Tom Whitaker"), _persona("Maya Okonkwo")
  hook.decide_talk(tom, maya)
  page = calls[0][1]
  assert calls and all(k == "fast" for k, _ in calls)
  assert page.startswith("You are Tom Whitaker.") and v2.SYSTEM_END in page
  menu = page.split("Answer with exactly ONE line, one of:\n")[1]
  assert sorted(menu.splitlines()) == sorted(COMMANDS.splitlines()) and menu != COMMANDS
  assert "So far today:" in page
  rows = [json.loads(l) for l in open(os.path.join(b.folder, "Tom Whitaker", "desk.jsonl"))]
  assert rows[-1]["mv"] == 2
  assert rows[-1]["trace"][0]["think"] is False
  assert rows[-1]["trace"][0]["seed"].startswith("Tom Whitaker|") and rows[-1]["trace"][0]["seed"].endswith("|desk|0")


def test_v2_reflect_and_ledger_prompts_build_and_parse():
  b = bridge()
  asked = []

  def ask(p, **kw):
    asked.append((p, kw))
    if '"settled"' in json.dumps(kw.get("format") or {}):
      return json.dumps({"settled": [], "new": [], "my_reasons": []})
    return "I keep thinking about what Maya said, and it stays with me."

  hook = DeskHook(b, ask, lambda t: [t.count("Maya"), 0.01], ask_fast=ask)
  g = b.graphs["Tom Whitaker"]
  g.add_memory("told:2023-02-13 11:00:00:Maya Okonkwo:0", "Maya Okonkwo told me no numbers", [0, 1], datetime(2023, 2, 13, 11), 6)
  g.nodes["told:2023-02-13 11:00:00:Maya Okonkwo:0"].update(new_point="no cost numbers yet", topic="bills")
  chat = NS(node_id="c1", object="Maya Okonkwo", created=datetime(2023, 2, 13, 11),
            filling=[["Maya Okonkwo", "Numbers aren't published yet."], ["Tom Whitaker", "Then show us the math."]])
  hook.nightly(NS(scratch=NS(name="Tom Whitaker", curr_time=datetime(2023, 2, 14, 0)), a_mem=NS(seq_chat=[chat])))
  assert len(asked) == 2
  reflect, ledger = asked[0][0], asked[1]
  assert reflect.startswith("You are Tom Whitaker.") and v2.SYSTEM_END in reflect and 'Me: "Then show us the math."' in reflect
  assert ledger[1]["max_tokens"] == 1000 and v2.SYSTEM_END in ledger[0]
  props = ledger[1]["format"]["properties"]
  assert props["my_reasons"]["items"]["properties"]["counts"]["enum"] == list(v2.LEVELS)
  logs = [json.loads(l) for l in open(os.path.join(b.folder, "Tom Whitaker", "graph_log.jsonl"))]
  ledger_row = next(r for r in reversed(logs) if r["action"] == "ledger")
  assert ledger_row["mv"] == 2 and ledger_row["seed"] == "Tom Whitaker|2023-02-13|ledger:Maya Okonkwo"
  assert next(r for r in reversed(logs) if r["action"] == "reflect")["mv"] == 2


def _review_ask(points, judged, calls):
  def ask(name, prompt, think=True, max_tokens=900, format=None):
    calls.append({"name": name, "prompt": prompt, "think": think, "max_tokens": max_tokens, "format": format})
    if format and "points" in format["properties"]:
      return json.dumps({"points": points, "i_said": []})
    return judged(prompt, think, format)
  return ask


def test_b1_turn_keeps_the_newest_news():
  b = bridge()
  b.news = [{"name": "Tom Whitaker", "time": f"2023-02-{14 + k}T08:00:00",
             "text": f"You read in the local paper: item {k}, " + "the council said a great deal more about it. " * 3}
            for k in range(7)]
  hook = DeskHook(b, lambda p: "{}", lambda t: [1, 0.01])
  hook.turn_memories = lambda *a, **k: ""
  begin = hook.turn_prompt(_persona("Tom Whitaker"), "Maya Okonkwo", [], {}).split("## Now")[0]
  assert "item 6," in begin, begin
  assert "item 2," not in begin


def test_b2_memories_cut_for_space_stay_reachable():
  b = bridge()
  g = b.graphs["Tom Whitaker"]
  ids = [f"m{k}" for k in range(40)]
  for k, i in enumerate(ids):
    g.add_memory(i, f"memory number {k}: " + "the trucks went past the house again and again. " * 2, [1, 0.01 * k])
  hook = DeskHook(b, lambda p: "{}", lambda t: [1, 0.01])
  def memories(*a, **k):
    hook.shown["Tom Whitaker"] = set(ids)
    return "".join(f"- {g.nodes[i]['text']}\n" for i in ids)
  hook.turn_memories = memories
  prompt = hook.turn_prompt(_persona("Tom Whitaker"), "Maya Okonkwo", [], {})
  shown = hook.shown["Tom Whitaker"]
  assert shown and len(shown) < len(ids)
  assert all(g.nodes[i]["text"] in prompt for i in shown)


def test_b3_points_step_has_room():
  b, calls = bridge(), []
  ask = _review_ask([], lambda *a: json.dumps({"thoughts": "", "heard": {}, "my_reasons": [], "causes": [], "trust": [],
                                                "stance": "against", "why": ""}), calls)
  b.after_conversation(CONV, None, ask)
  assert calls[0]["max_tokens"] >= 1000


def test_b4_judge_sees_side_and_line_and_reasons_have_sides():
  b, calls = bridge(), []
  point = {"speaker": "Maya Okonkwo", "line": "It'll bring real permanent jobs", "point": "brings permanent jobs",
           "topic": "jobs_tax", "side": "for"}
  ask = _review_ask([point], lambda *a: "{}", calls)
  b.after_conversation(CONV, None, ask)
  judge = calls[1]["prompt"].split("## The points")[1]
  assert "for the datacenter" in judge and "It'll bring real permanent jobs" in judge
  reasons = calls[1]["prompt"].split("## Your reasons this talk")[1].split("\n", 1)[1].split("##")[0]
  assert all(" for it" in l or " against it" in l for l in reasons.strip().splitlines())


def test_b5_text_is_capped_and_a_failed_judgement_retries_without_thinking():
  b, calls = bridge(), []
  point = {"speaker": "Maya Okonkwo", "line": "It'll bring real permanent jobs", "point": "brings permanent jobs",
           "topic": "jobs_tax", "side": "for"}
  def judged(prompt, think, format):
    if think:
      return "x" * 5000
    return json.dumps({"thoughts": "fine", "heard": {"brings permanent jobs": {"why": "ok", "counts": "somewhat"}},
                       "my_reasons": [], "causes": [], "trust": [], "stance": "against", "why": ""})
  out = b.after_conversation(CONV, None, _review_ask([point], judged, calls))
  tom = [c for c in calls if c["name"] == "Tom Whitaker"]
  assert [c["think"] for c in tom] == [False, True, False]
  assert out["Tom Whitaker"]["heard"][0]["convinced"] == 0.5
  def strings(x):
    if isinstance(x, dict):
      if x.get("type") == "string" and "enum" not in x:
        yield x
      for v in x.values():
        yield from strings(v)
  for c in tom:
    assert all("maxLength" in s for s in strings(c["format"])), c["format"]


def test_b6_every_point_gets_a_slot_and_drops_are_logged():
  b, calls = bridge(), []
  pts = [{"speaker": "Maya Okonkwo", "line": "It'll bring real permanent jobs", "point": "brings permanent jobs",
          "topic": "jobs_tax", "side": "for"},
         {"speaker": "Maya Okonkwo", "line": "The aquifer is huge and nobody will notice", "point": "water is plentiful",
          "topic": "water", "side": "for"}]
  ask = _review_ask(pts, lambda *a: json.dumps({"thoughts": "", "heard": {}, "my_reasons": [], "causes": [], "trust": [],
                                                "stance": "against", "why": ""}), calls)
  tom = b.govs["Tom Whitaker"]
  n0 = len(tom.log)
  b.after_conversation(CONV, None, ask)
  heard = calls[1]["format"]["properties"]["heard"]
  assert heard["type"] == "object" and heard["required"] == ["brings permanent jobs"]
  rows = [r for r in tom.log[n0:] if r["action"] == "heard" and not r["ok"]]
  reasons = " | ".join(r["reason"] for r in rows)
  assert "not something they said" in reasons and "no rating" in reasons


BLANK = {"thoughts": "", "heard": {}, "my_reasons": [], "causes": [], "trust": [], "stance": "against", "why": ""}
NOISE = "Industrial noise would hurt nearby property values."
JOBS = {"speaker": "Maya Okonkwo", "line": "It'll bring real permanent jobs", "point": "brings permanent jobs",
        "topic": "jobs_tax", "side": "for"}


def _talk(b, line, points, judged, name="Tom Whitaker", at="2023-02-13 09:00:00"):
  """One talk where Maya says `line` to Tom; judged is Tom's own answer. (Tom's governor, his new log rows, his calls)."""
  calls, gov = [], b.govs[name]
  n0 = len(gov.log)
  conv = {"time": at, "speakers": NAMES, "utterances": [["Maya Okonkwo", line], ["Tom Whitaker", "Hm."]]}
  ask = _review_ask(points, lambda *a: json.dumps({**BLANK, **judged}), calls)
  b.after_conversation(conv, datetime.fromisoformat(at), lambda who, p, **k: ask(who, p, **k) if who == name else "{}")
  return gov, gov.log[n0:], calls


def _rated(point, counts="a lot"):
  return {point: {"why": "ok", "counts": counts}}


def test_fix1_no_change_without_a_named_cause():
  change = lambda because: {"my_reasons": [{"because": because, "reason": "It might lower property taxes", "why": "w", "counts": "a lot"}],
                            "causes": [{"because": because, "from": "datacenter", "to": "tax revenue", "effect": "more", "why": "w", "sure": "certain"}],
                            "trust": [{"because": because, "name": "Maya Okonkwo", "why": "w", "trust": "a lot"}]}
  for because, moves in (("the weather", False), ("brings permanent jobs", True)):
    gov, log, calls = _talk(bridge(), "It'll bring real permanent jobs.", [JOBS], {"heard": _rated(JOBS["point"]), **change(because)})
    rows = {r["action"]: r for r in log if r["action"] in ("reweigh", "cause", "trust")}
    assert set(rows) == {"reweigh", "cause", "trust"} and all(r["ok"] is moves for r in rows.values()), rows
    assert moves or all("no cause named" in r["reason"] for r in rows.values())
  props = calls[1]["format"]["properties"]
  assert all(props[k]["items"]["properties"]["because"]["enum"] == [JOBS["point"]] for k in ("my_reasons", "causes", "trust"))


def test_fix1_only_what_the_talk_touched_is_asked_and_news_is_a_cause():
  b = bridge()
  _, _, calls = _talk(b, "It'll bring real permanent jobs.", [JOBS], {})
  props = calls[1]["format"]["properties"]
  assert props["my_reasons"]["items"]["properties"]["reason"]["enum"] == ["It might lower property taxes"]
  assert "noise" not in props["causes"]["items"]["properties"]["to"]["enum"]
  assert NOISE[:-1] not in calls[1]["prompt"].split("## Your reasons this talk")[1].split("## What you believe")[0]
  _, _, calls = _talk(b, "Cold one today.", [], {}, at="2023-02-13 10:00:00")
  assert calls[1]["format"]["properties"]["my_reasons"]["maxItems"] == 0
  b.news = [{"name": "Tom Whitaker", "time": "2023-02-13T08:00:00", "text": "You read in the local paper: electric bills rise 9%."}]
  paper = "the paper, 2023-02-13: electric bills rise 9%."
  gov, log, _ = _talk(b, "Cold one today, Tom.", [], {"my_reasons": [
    {"because": paper, "reason": "Utility rates would go up", "why": "it is in print", "counts": "a lot"}]}, at="2023-02-13 11:00:00")
  assert [r["new"] for r in log if r["action"] == "reweigh"] == [0.6] and paper in next(r for r in log if r["action"] == "reweigh")["reason"]


def test_fix1_the_same_reason_twice_in_one_review_moves_once():
  twice = {"because": JOBS["point"], "reason": "It might lower property taxes", "why": "w", "counts": "a lot"}
  gov, _, _ = _talk(bridge(), "It'll bring real permanent jobs.", [JOBS], {"heard": _rated(JOBS["point"]), "my_reasons": [twice, twice]})
  assert gov.p.arguments[2].strength == 0.3


def test_fix2_a_cause_moves_a_tenth_and_never_flips():
  gov = bridge().govs["Tom Whitaker"]
  link = lambda: gov.p.causal.links["datacenter", "tax revenue"]
  ask = lambda effect: gov.self_review({"causes": [{"from": "datacenter", "to": "tax revenue", "effect": effect, "sure": 0.8}]},
                                       {"datacenter", "tax revenue"}, ("m",))
  start, path = link().confidence, []
  for _ in range(8):
    ask("less")
    path.append(link().sign * link().confidence)
  assert path[0] == round(start - 0.1, 4), path
  assert all(abs(b - a) <= 0.1001 and a * b >= 0 for a, b in zip([start] + path, path)) and path[-1] < 0


def test_fix3_a_line_not_about_the_datacenter_is_dropped():
  small = dict(JOBS, line="I might fix the fence this weekend", point="fixing the fence", topic="none")
  gov, log, calls = _talk(bridge(), "I might fix the fence this weekend.", [small], {"heard": _rated("fixing the fence")})
  assert "none" in calls[0]["format"]["properties"]["points"]["items"]["properties"]["topic"]["enum"]
  assert not any(a.claim == "fixing the fence" for a in gov.p.arguments)
  assert [r["ok"] for r in log if r["action"] == "heard" and "not about the datacenter" in r["reason"]] == [False]


def test_fix4_a_repeat_counts_once():
  words = ("noise", "house", "values", "cap", "decibel", "fine", "agreement")
  embed = lambda t: [1.0 * (w in t.lower()) for w in words] + [0.01]
  b = MindBridge(NAMES, tempfile.mkdtemp(), embed=embed)
  tom = b.govs["Tom Whitaker"]
  before, n = tom.stance(), len(tom.p.arguments)
  own = {"speaker": "Maya Okonkwo", "line": "You said it: the noise would hurt values around here", "point": "racket lowers what homes fetch",
         "topic": "environment", "side": "against"}
  _, log, _ = _talk(b, own["line"], [own], {"heard": _rated(own["point"])})
  assert tom.stance() == before and len(tom.p.arguments) == n
  assert any("already held" in r["reason"] and not r["ok"] for r in log)
  cap = {"speaker": "Maya Okonkwo", "line": "The agreement has a decibel cap and a fine", "point": "sound is limited", "topic": "noise_property", "side": "for"}
  _talk(b, cap["line"], [cap], {"heard": _rated(cap["point"], "a little")}, at="2023-02-13 10:00:00")
  again = dict(cap, line="That agreement: a decibel cap, a fine", point="penalties for breaking the rules", topic="developer")
  _talk(b, again["line"], [again], {"heard": _rated(again["point"], "somewhat")}, at="2023-02-14 10:00:00")
  assert len(tom.p.arguments) == n + 1 and tom.p.arguments[-1].strength == 0.5


def test_fix5_the_prompts_explain_topics_levels_and_sureness():
  _, _, calls = _talk(bridge(), "It'll bring real permanent jobs.", [JOBS], {})
  points, judge = calls[0]["prompt"].split("## Your task")[1], calls[1]["prompt"].split("## Your task")[1]
  assert all(f"- {t}: " in points for t in (*TOPICS, "none"))
  assert all(f"- {w}: " in judge for w in v2.LEVELS) and "isn't relevant" in judge and "strongly against, against, leaning against" in judge
  sure = calls[1]["format"]["properties"]["causes"]["items"]["properties"]["sure"]["enum"]
  assert not set(sure) & set(v2.LEVELS) and all(f"- {w}: " in judge for w in sure)


def test_fix6_the_review_knows_who_they_are():
  b = bridge()
  b.govs["Tom Whitaker"].p.relations.people["Maya Okonkwo"] = {"trust": 0.2, "closeness": 0.0, "role": "works for the developer"}
  _, _, calls = _talk(b, "It'll bring real permanent jobs.", [JOBS], {})
  assert "- Maya Okonkwo works for the developer. How much you trust Maya Okonkwo: a little" in calls[1]["prompt"]
  assert "Luis Hernandez is a union electrician" in b.who_is("Tom Whitaker", "Luis Hernandez")


def test_fix7_only_the_review_changes_trust():
  b = bridge()
  tom = b.govs["Tom Whitaker"]
  hook = DeskHook(b, lambda p: "", lambda t: [1.0 * ("house" in t.lower()), 0.01], score=lambda l: {"arousal": 0.5, "valence": -0.5, "label": "anger"}, emotion_on=True)
  g = b.graphs["Tom Whitaker"]
  g.sync_mind(tom, hook.embed)
  for at, line in (("2023-02-13 09:00:00", "Your house is covered, Tom."), ("2023-02-13 10:00:00", "You're a liar, Tom.")):
    now = datetime.fromisoformat(at)
    hook._feel("Tom Whitaker", "Maya Okonkwo", [["Maya Okonkwo", line]], line, hook.embed(line), now, g)
    _talk(b, line, [], {}, at=at)
    assert tom.p.relations.people["Maya Okonkwo"]["trust"] == 0.5, line
    assert not hook.heard_by
  spoken = lambda line: emotion.addressed(line, "Tom Whitaker")
  assert not any(map(spoken, ("Those jobs never last, you know how it is.", "You can't trust that company.", "You never know with them.")))
  assert all(map(spoken, ("Did you know the noise is capped?", "Would you sell?", "Tom, you can't trust that company.")))


def test_fix8_nights_name_a_point_or_the_paper():
  for because, moves in (("I keep thinking about the bills.", False), ("no cost numbers yet", True)):
    b, asked = bridge(), []
    def ask(p, asked=asked, because=because, **kw):
      asked.append((p, kw))
      return json.dumps({"settled": [], "new": [], "my_reasons": [{"because": because, "reason": "Utility rates would go up", "why": "w",
                                                                   "counts": "a lot"}]}) if kw.get("format") else "I keep thinking about the bills."
    hook = DeskHook(b, ask, lambda t: [t.count("Maya"), 0.01], ask_fast=ask)
    g, mid = b.graphs["Tom Whitaker"], "told:2023-02-13 11:00:00:Maya Okonkwo:0"
    g.add_memory(mid, "Maya Okonkwo told me no numbers", [0, 1], datetime(2023, 2, 13, 11), 6)
    g.nodes[mid].update(new_point="no cost numbers yet", topic="bills")
    chat = NS(node_id="c1", object="Maya Okonkwo", created=datetime(2023, 2, 13, 11), filling=[["Maya Okonkwo", "No numbers yet."]])
    hook.nightly(NS(scratch=NS(name="Tom Whitaker", curr_time=datetime(2023, 2, 14, 0)), a_mem=NS(seq_chat=[chat])))
    tom = b.govs["Tom Whitaker"]
    rows = [r for r in tom.log if r["action"] == "reweigh"]
    assert [r["ok"] for r in rows] == [moves] and tom.p.arguments[1].strength == (0.6 if moves else 0.5), rows
    assert "what the paper says is not a concession" in asked[1][0]


def test_b7_a_failed_v2_turn_stops_instead_of_falling_back():
  import persona.prompt_template.run_gpt_prompt as rgp
  b = bridge()
  hook = DeskHook(b, lambda p: "{}", lambda t: [1, 0.01])
  def broken(*a, **k):
    raise RuntimeError("turn prompt broke")
  hook.turn_prompt = broken
  saved = rgp.ChatGPT_safe_generate_response_OLD
  rgp.ChatGPT_safe_generate_response_OLD = lambda *a, **k: {"utterance": "Hi.", "end": False}
  sc = lambda name: NS(name=name, curr_time=datetime(2023, 2, 13, 9), curr_tile=(1, 1), act_description="walking",
                       get_str_iss=lambda: "ISS " + name)
  try:
    rgp.run_gpt_generate_iterative_chat_utt(
      NS(access_tile=lambda t: {"world": "Stony Brook", "sector": "Town square", "arena": "square"}),
      NS(scratch=sc("Tom Whitaker"), a_mem=NS(seq_chat=[]), desk_hook=hook), NS(scratch=sc("Maya Okonkwo")),
      {}, "They meet.", [["Maya Okonkwo", "Morning, Tom."]])
  except RuntimeError:
    return
  finally:
    rgp.ChatGPT_safe_generate_response_OLD = saved
  raise AssertionError("a broken v2 turn fell back to the v1 prompt")


if __name__ == "__main__":
  tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
  for t in tests:
    t()
  print(f"{len(tests)} passed")
