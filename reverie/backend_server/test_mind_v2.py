"""Words -> numbers, mv=2 rows, seeded shuffling, the turn prompt and the desk page. Run: python test_mind_v2.py"""
import os
import json, math, pickle, tempfile
import run_settings
from datetime import datetime
from types import SimpleNamespace as NS

from fake_town import fits
from mind import emotion, v2
from mind.governor import Governor
from mind.layers import TOPICS, Persona
from llm.attempts import CallFailed
from mind_bridge import TOWN, MindBridge, DeskHook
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
  labels = b.reason_labels("Tom Whitaker", ["Maya Okonkwo"], "", "Tom Whitaker|t|review", TOPICS)
  label, number = next(iter(labels.items()))
  r = {"thoughts": "hm", "heard": {}, "causes": [], "stance": "against", "why": "",
       "my_reasons": [{"reason": label, "why": "said so", "counts": "more", "because": "p"}]}
  assert b.from_words(r, [], labels, {})["my_reasons"] == [{"number": number, "step": "more", "why": "said so", "because": "p"}]
  for word in ("same", "lots"):
    r["my_reasons"][0]["counts"] = word
    assert b.from_words(r, [], labels, {})["my_reasons"] == []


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
    return json.dumps({"thoughts": "jobs are real", "my_reasons": [], "causes": [],
                       "heard": {"brings permanent jobs": {"why": "numbers add up", "counts": "somewhat"}},
                       "stance": "against", "why": ""})

  out = b.after_conversation(CONV, None, ask)
  assert [c[0] for c in calls] == ["Tom Whitaker"] * 3 + ["Maya Okonkwo"] * 3
  assert [c[2] for c in calls] == [False, True, False] * 2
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
  p = hook.turn_prompt(tom, "Maya Okonkwo", chat)
  sys_, user = p.split(v2.SYSTEM_END)
  assert sys_.startswith("You are Tom Whitaker.") and "What you rated as mattering most" in sys_
  order = [user.index(h) for h in ("## Where you begin", "## Now", "## What comes to mind", "## The conversation",
                                   "## Your turn", "Output format:")]
  assert order == sorted(order)
  assert "Me: Not with trucks all night." in user and "Maya Okonkwo: The noise will be fine." in user
  assert "- Not with trucks all night." in user.split("## Points you have already made")[1].split("## The conversation")[0]
  assert "Here is a brief description of" not in p and "is their own person" not in p
  assert "Output format:" in p.split("## Your turn")[1] and p.count("Output format:") == 1
  assert "Maya Okonkwo is leaving now: this is your last line" in hook.turn_prompt(tom, "Maya Okonkwo", chat, leaving=True)
  hook.turn_memories = lambda *a, **k: "- x" * 400
  sec = hook.turn_prompt(tom, "Maya Okonkwo", chat).split("## What comes to mind\n")[1].split("\n\n")[0]
  assert len(sec) / 4.37 <= 301, len(sec)
  from mind import turn
  assert turn.insert(p, "CUES").index("CUES") < turn.insert(p, "CUES").index("## Your turn")
  assert "## Your turn" not in p[:turn.task_at(p)]
  assert p.count("## Where you begin") == 1
  inner = turn.page("HEAD", "CUES", []) + "".join(
    turn.final_prompt("P", "CUES", {"done": [("open 1", "x")], "verb": verb, "draft": "Hi."}) for verb in ("say", "leave"))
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
  hook.nightly(NS(scratch=NS(name="Tom Whitaker", curr_time=datetime(2023, 2, 14, 0)), a_mem=NS(seq_chat=[chat], add_thought=lambda *_: NS(node_id="n1"))))
  assert len(asked) == 2
  reflect, ledger = asked[0][0], asked[1]
  assert reflect.startswith("You are Tom Whitaker.") and v2.SYSTEM_END in reflect and 'Me: "Then show us the math."' in reflect
  assert ledger[1]["max_tokens"] == 1000 and v2.SYSTEM_END in ledger[0]
  props = ledger[1]["format"]["properties"]
  assert props["my_reasons"]["items"]["properties"]["counts"]["enum"] == ["less", "same", "more"]
  logs = [json.loads(l) for l in open(os.path.join(b.folder, "Tom Whitaker", "graph_log.jsonl"))]
  ledger_row = next(r for r in reversed(logs) if r["action"] == "ledger")
  assert ledger_row["mv"] == 2 and ledger_row["seed"] == "Tom Whitaker|2023-02-13|ledger:Maya Okonkwo"
  assert next(r for r in reversed(logs) if r["action"] == "reflect")["mv"] == 2


def _review_ask(points, judged, calls, facts=()):
  def ask(name, prompt, think=True, max_tokens=900, format=None):
    calls.append({"name": name, "prompt": prompt, "think": think, "max_tokens": max_tokens, "format": format})
    if format and "points" in format["properties"]:
      return json.dumps({"points": points, "i_said": []})
    if format and "facts" in format["properties"]:
      return json.dumps({"facts": list(facts)})
    return judged(prompt, think, format)
  return ask


def test_b1_turn_keeps_the_newest_news():
  b = bridge()
  b.news = [{"name": "Tom Whitaker", "time": f"2023-02-{14 + k}T08:00:00",
             "text": f"You read in the local paper: item {k}, " + "the council said a great deal more about it. " * 3}
            for k in range(7)]
  hook = DeskHook(b, lambda p: "{}", lambda t: [1, 0.01])
  hook.turn_memories = lambda *a, **k: ""
  begin = hook.turn_prompt(_persona("Tom Whitaker"), "Maya Okonkwo", []).split("## Now")[0]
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
  prompt = hook.turn_prompt(_persona("Tom Whitaker"), "Maya Okonkwo", [])
  shown = hook.shown["Tom Whitaker"]
  assert shown and len(shown) < len(ids)
  assert all(g.nodes[i]["text"] in prompt for i in shown)


def test_b3_points_step_has_room():
  b, calls = bridge(), []
  ask = _review_ask([], lambda *a: json.dumps({"thoughts": "", "heard": {}, "my_reasons": [], "causes": [],
                                                "stance": "against", "why": ""}), calls)
  b.after_conversation(CONV, None, ask)
  assert calls[0]["max_tokens"] >= 1000


def test_b4_judge_sees_side_and_line_and_reasons_have_sides():
  b, calls = bridge(), []
  point = {"speaker": "Maya Okonkwo", "line": "It'll bring real permanent jobs", "point": "brings permanent jobs",
           "topic": "jobs_tax", "side": "for"}
  ask = _review_ask([point], lambda prompt, think, format: json.dumps(fits(format)), calls)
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
                       "my_reasons": [], "causes": [], "stance": "against", "why": ""})
  out = b.after_conversation(CONV, None, _review_ask([point], judged, calls))
  tom = [c for c in calls if c["name"] == "Tom Whitaker"]
  assert [c["think"] for c in tom] == [False, True, False, False]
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
  ask = _review_ask(pts, lambda *a: json.dumps({"thoughts": "", "heard": {}, "my_reasons": [], "causes": [],
                                                "stance": "against", "why": ""}), calls)
  tom = b.govs["Tom Whitaker"]
  n0 = len(tom.log)
  b.after_conversation(CONV, None, ask)
  heard = calls[1]["format"]["properties"]["heard"]
  assert heard["type"] == "object" and heard["required"] == ["brings permanent jobs"]
  rows = [r for r in tom.log[n0:] if r["action"] == "heard" and not r["ok"]]
  reasons = " | ".join(r["reason"] for r in rows)
  assert "not something they said" in reasons and "no rating" in reasons


BLANK = {"thoughts": "", "heard": {}, "my_reasons": [], "causes": [], "stance": "against", "why": ""}
NOISE = "Industrial noise would hurt nearby property values."
JOBS = {"speaker": "Maya Okonkwo", "line": "It'll bring real permanent jobs", "point": "brings permanent jobs",
        "topic": "jobs_tax", "side": "for"}
RISE = {"line": "home electric bills would rise 9% because of the datacenter.", "fact": "home bills up 9%", "topic": "bills", "side": "against"}


def _talk(b, line, points, judged, name="Tom Whitaker", at="2023-02-13 09:00:00", facts=()):
  """One talk where Maya says `line` to Tom; judged is Tom's own answer. (Tom's governor, his new log rows, his calls)."""
  calls, gov = [], b.govs[name]
  n0 = len(gov.log)
  conv = {"time": at, "speakers": NAMES, "utterances": [["Maya Okonkwo", line], ["Tom Whitaker", "Hm."]]}
  ask = _review_ask(points, lambda *a: json.dumps({**BLANK, **judged}), calls, facts)
  b.after_conversation(conv, datetime.fromisoformat(at), lambda who, p, **k: ask(who, p, **k) if who == name else json.dumps(fits(k["format"])))
  return gov, gov.log[n0:], calls


def _rated(point, counts="a lot"):
  return {point: {"why": "ok", "counts": counts}}


def _pull(gov, who="Maya Okonkwo"):
  return 1 + 0.73 * (gov.p.relations.people[who]["trust"] - 0.5)


def test_fix1_no_change_without_a_named_cause():
  change = lambda because: {"my_reasons": [{"because": because, "reason": "It might lower property taxes", "why": "w", "counts": "more"}],
                            "causes": [{"because": because, "belief": "more datacenter raises tax revenue", "why": "w", "sure": "more sure"}]}
  for because, moves in (("the weather", False), ("brings permanent jobs", True)):
    gov, log, calls = _talk(bridge(), "It'll bring real permanent jobs.", [JOBS], {"heard": _rated(JOBS["point"]), **change(because)})
    rows = {r["action"]: r for r in log if r["action"] in ("reweigh", "cause")}
    assert set(rows) == {"reweigh", "cause"} and all(r["ok"] is moves for r in rows.values()), rows
    assert moves or all("no cause named" in r["reason"] for r in rows.values())
  props = calls[1]["format"]["properties"]
  assert all(props[k]["items"]["properties"]["because"]["enum"] == [JOBS["point"]] for k in ("my_reasons", "causes"))


def test_fix1_only_what_the_talk_touched_is_asked_and_news_is_a_cause():
  b = bridge()
  _, _, calls = _talk(b, "It'll bring real permanent jobs.", [JOBS], {})
  props = calls[1]["format"]["properties"]
  assert props["my_reasons"]["items"]["properties"]["reason"]["enum"] == ["It might lower property taxes"]
  assert not any("noise" in x for x in props["causes"]["items"]["properties"]["belief"]["enum"])
  assert NOISE[:-1] not in calls[1]["prompt"].split("## Your reasons this talk")[1].split("## What you believe")[0]
  _, _, calls = _talk(b, "Cold one today.", [], {}, at="2023-02-13 10:00:00")
  assert calls[1]["format"]["properties"]["my_reasons"]["maxItems"] == 0
  b.news = [{"name": "Tom Whitaker", "time": "2023-02-13T08:00:00", "text": "You read in the local paper: " + RISE["line"]}]
  gov, log, _ = _talk(b, "Cold one today, Tom.", [], {"heard": _rated(RISE["fact"]), "my_reasons": [
    {"because": RISE["fact"], "reason": "Utility rates would go up", "why": "it is in print", "counts": "more"}]}, at="2023-02-13 11:00:00", facts=[RISE])
  assert [round(r["new"] - r["old"], 4) for r in log if r["action"] == "reweigh"] == [0.1] and RISE["fact"] in next(r for r in log if r["action"] == "reweigh")["reason"]


def test_fix1_the_same_reason_twice_in_one_review_moves_once():
  twice = {"because": JOBS["point"], "reason": "It might lower property taxes", "why": "w", "counts": "more"}
  gov, _, _ = _talk(bridge(), "It'll bring real permanent jobs.", [JOBS], {"heard": _rated(JOBS["point"]), "my_reasons": [twice, twice]})
  assert gov.p.arguments[2].strength == round(bridge().govs["Tom Whitaker"].p.arguments[2].strength + 0.1 * _pull(gov), 4)


def test_fix2_a_cause_moves_a_tenth_and_never_flips():
  gov = bridge().govs["Tom Whitaker"]
  link = lambda: gov.p.causal.links["datacenter", "tax revenue"]
  ask = lambda: gov.self_review({"causes": [{"from": "datacenter", "to": "tax revenue", "step": "less", "why": "w", "because": "p"}]},
                                ("m",), grounds={"p": (-1, None)})
  start, path = link().confidence, []
  for _ in range(8):
    ask()
    path.append(link().sign * link().confidence)
  assert path[0] == round(start - 0.1, 4), path
  assert all(abs(b - a) <= 0.1001 and a * b >= 0 for a, b in zip([start] + path, path)) and path[-1] == 0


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
  after = {}
  for day, (adds, counts) in enumerate((("nothing new", "a lot"), ("nothing new", "not at all"), ("new evidence", "somewhat"), ("now doubted", "not at all")), 14):
    b.seen.clear()
    _, log, calls = _talk(b, again["line"], [again], {"heard": {again["point"]: {"why": "ok", "adds": adds, "counts": counts}}}, at=f"2023-02-{day} 10:00:00")
    assert len(tom.p.arguments) == n + 1 and "before, and it counts " in calls[1]["prompt"]
    after[adds, counts] = tom.p.arguments[-1].strength
  assert after["nothing new", "a lot"] == after["nothing new", "not at all"] == 0.2
  assert after["new evidence", "somewhat"] == round(1 - 0.8 * (1 - 0.5 * 0.5), 4) and after["now doubted", "not at all"] == round(after["new evidence", "somewhat"] - 0.1, 4)


def test_fix5_the_prompts_explain_topics_levels_and_sureness():
  _, _, calls = _talk(bridge(), "It'll bring real permanent jobs.", [JOBS], {})
  points, judge = calls[0]["prompt"].split("## Your task")[1], calls[1]["prompt"].split("## Your task")[1]
  assert all(f"- {t}: " in points for t in (*TOPICS, "none"))
  assert all(f"- {w}: " in judge for w in v2.LEVELS) and "isn't relevant" in judge and "strongly against, against, leaning against" in judge
  props = calls[1]["format"]["properties"]
  assert props["my_reasons"]["items"]["properties"]["counts"]["enum"] == ["less", "same", "more"]
  assert props["causes"]["items"]["properties"]["sure"]["enum"] == ["less sure", "same", "more sure"]


def test_fix6_the_review_knows_who_they_are():
  b = bridge()
  b.govs["Tom Whitaker"].p.relations.people["Maya Okonkwo"] = {"trust": 0.2, "role": "works for the developer"}
  _, _, calls = _talk(b, "It'll bring real permanent jobs.", [JOBS], {})
  assert "- Maya Okonkwo works for the developer.\n" in calls[1]["prompt"] and "How much you trust" not in calls[1]["prompt"]
  assert "whoever had said it" in calls[1]["prompt"] and "trusted Maya Okonkwo before this talk: a little" in calls[2]["prompt"]
  assert "Luis Hernandez is a union electrician" in b.who_is("Tom Whitaker", "Luis Hernandez")


def test_fix7_only_the_resident_changes_trust():
  b = bridge()
  tom = b.govs["Tom Whitaker"]
  start = tom.p.relations.people["Maya Okonkwo"]["trust"]
  hook = DeskHook(b, lambda p: "", lambda t: [1.0 * ("house" in t.lower()), 0.01], score=lambda l: {"arousal": 0.5, "valence": -0.5, "label": "anger"}, emotion_on=True)
  g = b.graphs["Tom Whitaker"]
  g.sync_mind(tom, hook.embed)
  for at, line in (("2023-02-13 09:00:00", "Your house is covered, Tom."), ("2023-02-13 10:00:00", "You're a liar, Tom.")):
    now = datetime.fromisoformat(at)
    hook._feel("Tom Whitaker", "Maya Okonkwo", [["Maya Okonkwo", line]], line, hook.embed(line), now, g)
    _talk(b, line, [], {}, at=at)
    assert tom.p.relations.people["Maya Okonkwo"]["trust"] == start, line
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
                                                                   "counts": "more"}]}) if kw.get("format") else "I keep thinking about the bills."
    hook = DeskHook(b, ask, lambda t: [t.count("Maya"), 0.01], ask_fast=ask)
    g, mid = b.graphs["Tom Whitaker"], "told:2023-02-13 11:00:00:Maya Okonkwo:0"
    g.add_memory(mid, "Maya Okonkwo told me no numbers", [0, 1], datetime(2023, 2, 13, 11), 6)
    g.nodes[mid].update(new_point="no cost numbers yet", topic="bills")
    chat = NS(node_id="c1", object="Maya Okonkwo", created=datetime(2023, 2, 13, 11), filling=[["Maya Okonkwo", "No numbers yet."]])
    hook.nightly(NS(scratch=NS(name="Tom Whitaker", curr_time=datetime(2023, 2, 14, 0)), a_mem=NS(seq_chat=[chat], add_thought=lambda *_: NS(node_id="n1"))))
    tom = b.govs["Tom Whitaker"]
    rows = [r for r in tom.log if r["action"] == "reweigh"]
    assert [r["ok"] for r in rows] == [moves] and round(tom.p.arguments[1].strength - bridge().govs["Tom Whitaker"].p.arguments[1].strength, 4) == (round(0.1 * _pull(tom), 4) if moves else 0), rows
    assert "what the paper says is not a concession" in asked[1][0]


WARM = "I brought you soup, Tom, I heard you were sick."


def _trusting(b, word, line=WARM, said=WARM, at="2023-02-13 09:00:00", points=(), judged=None):
  """One talk where Maya says `said` and Tom answers the trust question with `word`, quoting `line`. (trust before, after, Tom's new log rows, his calls)."""
  gov, calls = b.govs["Tom Whitaker"], []
  before, n0 = gov.p.relations.people["Maya Okonkwo"]["trust"], len(gov.log)
  def ask(name, prompt, think=True, max_tokens=900, format=None):
    props = format["properties"]
    if name != "Tom Whitaker":
      return json.dumps(fits(format))
    calls.append((prompt, props))
    if "points" in props:
      return json.dumps({"points": list(points), "i_said": []})
    if "facts" in props:
      return json.dumps({"facts": []})
    return json.dumps({"line": line, "why": "w", "trust": word} if "trust" in props else {**BLANK, **(judged or {})})
  b.after_conversation({"time": at, "speakers": NAMES, "utterances": [["Maya Okonkwo", said], ["Tom Whitaker", "Hm."]]}, datetime.fromisoformat(at), ask)
  return before, gov.p.relations.people["Maya Okonkwo"]["trust"], gov.log[n0:], calls


def test_any_chat_moves_trust_by_small_quoted_steps():
  for word, step in (("much less", -0.06), ("a bit less", -0.03), ("the same", 0), ("a bit more", 0.015), ("much more", 0.03)):
    before, after, log, calls = _trusting(bridge(), word)
    assert round(after - before, 4) == step, (word, before, after)
    assert [r["ok"] for r in log if r["action"] == "trust"] == ([True] if step else [])
  asked = [p for p, props in calls if "trust" in props]
  assert len(asked) == 1 and WARM in asked[0] and "Any subject counts" in asked[0]
  assert all("trust" not in props for _, props in calls if "heard" in props)


def test_trust_needs_their_own_words_not_the_news():
  b = bridge()
  b.news = [{"name": "Tom Whitaker", "time": "2023-02-13T08:00:00", "text": "You read in the local paper: electric bills rise nine percent."}]
  for line in ("electric bills rise nine percent", "the paper, 2023-02-13: electric bills rise nine percent.", "Hm.", ""):
    before, after, log, _ = _trusting(b, "much more", line=line)
    assert after == before and [r["ok"] for r in log if r["action"] == "trust"] == [False], line
    b.seen.clear()


def test_trust_stays_within_its_limits():
  b = bridge()
  entry = b.govs["Tom Whitaker"].p.relations.people["Maya Okonkwo"]
  for at, word, end in ((0.94, "much more", 0.95), (0.07, "much less", 0.05)):
    entry["trust"] = at
    b.seen.clear()
    assert _trusting(b, word)[1] == end


def test_trust_drifts_halfway_back_in_thirty_days():
  b = bridge()
  entry = b.govs["Tom Whitaker"].p.relations.people["Maya Okonkwo"]
  start = entry["start"]
  _trusting(b, "the same")
  entry["trust"] = round(start + 0.2, 4)
  b.seen.clear()
  _, after, log, _ = _trusting(b, "the same", at="2023-03-15 09:00:00")
  assert after == round(start + 0.1, 4) and any(r["action"] == "trust" and "30 days" in r["reason"] for r in log)


def test_agreeing_builds_trust_but_not_the_stance():
  b = bridge()
  stance, said = b.govs["Tom Whitaker"].stance(), "You are right, industrial noise would hurt nearby property values."
  point = {"speaker": "Maya Okonkwo", "line": said, "point": NOISE[:-1], "topic": "noise_property", "side": "against"}
  before, after, _, _ = _trusting(b, "a bit more", line=said, said=said, points=[point], judged={"heard": _rated(NOISE[:-1])})
  assert after > before and b.govs["Tom Whitaker"].stance() == stance


def test_starting_trust_comes_from_how_alike_they_are():
  from mind import priors
  tom, denise, aisha = (priors._resident(n) for n in ("Tom Whitaker", "Denise Brooks", "Aisha Rahman"))
  assert abs(priors.similarity(tom, tom) - 1) < 1e-9 and priors.similarity(tom, denise) > priors.similarity(tom, aisha)
  people = bridge().govs["Tom Whitaker"].p.relations.people
  assert people["Denise Brooks"]["trust"] == priors.starting_trust(tom, denise) > people["Aisha Rahman"]["trust"]
  assert all(0.2 <= e["trust"] <= 0.8 and e["start"] == e["trust"] for e in people.values())
  assert priors.starting_trust(tom, denise, 0) == 0.5
  p = Persona.load(os.path.join(priors.PERSONAS, "Tom Whitaker"))
  p.relations.people["Aisha Rahman"] = {"trust": 0.75, "tie": "neighbours for years"}
  assert priors.seeded(p, {"persona_strength": 1, "draw_seed": 0}).relations.people["Aisha Rahman"]["trust"] == 0.75


def test_priors_are_seeded_logged_and_leave_the_start_alone():
  from mind import priors
  make = lambda strength, seed: MindBridge(TOWN, tempfile.mkdtemp(), chosen={"persona_strength": strength, "draw_seed": seed})
  uptakes = lambda b: {n: g.p.weights.uptake for n, g in b.govs.items()}
  one = make(1, 7)
  assert uptakes(one) == uptakes(make(1, 7)) != uptakes(make(1, 8))
  assert all(abs(g.stance() - Governor(Persona.load(os.path.join(priors.PERSONAS, n))).stance()) < 2e-4 for n, g in one.govs.items())
  assert len({g.p.weights.anchoring for g in one.govs.values()}) == 1
  none = make(0, 7).govs["Tom Whitaker"].p.weights
  assert abs(none.uptake - 0.24 * math.exp(0.35 * none.prior["draw"])) < 1e-3 and none.reactivity == 0.65
  gap = lambda k: abs(math.log(make(k, 7).govs["Tom Whitaker"].p.weights.uptake / none.uptake))
  assert 2.7 < gap(3) / gap(1) < 3.3
  assert one.govs["Tom Whitaker"].p.weights.prior["draw_seed"] == 7 and not {"conformity", "confidence_gate"} & set(vars(none))


def test_the_run_keeps_and_records_its_priors():
  from experiment_logger import ExperimentLogger
  sim = tempfile.mkdtemp()
  first = MindBridge(NAMES, sim, chosen={"persona_strength": 3, "draw_seed": 11})
  first.govs["Tom Whitaker"].p.relations.people["Maya Okonkwo"]["trust"] = 0.66
  first.save()
  again = MindBridge(NAMES, sim)
  assert again.govs["Tom Whitaker"].p == first.govs["Tom Whitaker"].p
  ExperimentLogger(sim, "s", "f", NAMES).write_manifest()
  assert json.load(open(os.path.join(sim, "experiment", "run_manifest.json")))["priors"] == {"persona_strength": 3, "draw_seed": 11}


def test_a_change_against_its_reasons_side_is_refused():
  change = lambda reason, word: {"heard": _rated(JOBS["point"]), "my_reasons": [{"because": JOBS["point"], "reason": reason, "why": "w", "counts": word}],
                                 "causes": [{"because": JOBS["point"], "belief": "more datacenter raises tax revenue", "why": "w", "sure": f"{word} sure"}]}
  for word, ok in (("less", False), ("more", True)):
    gov, log, _ = _talk(bridge(), "It'll bring real permanent jobs.", [JOBS], change("It might lower property taxes", word))
    rows, seed = {r["action"]: r for r in log if r["action"] in ("reweigh", "cause")}, bridge().govs["Tom Whitaker"].p
    assert set(rows) == {"reweigh", "cause"} and all(r["ok"] is ok and r["reason"].startswith("mismatch") is not ok for r in rows.values()), rows
    assert (gov.p.arguments[2].strength == seed.arguments[2].strength) is not ok and (gov.p.causal == seed.causal) is not ok
  b = bridge()
  b.news = [{"name": "Tom Whitaker", "time": "2023-02-13T08:00:00", "text": "You read in the local paper: " + RISE["line"]}]
  gov, log, _ = _talk(b, "Cold one today, Tom.", [], {"heard": _rated(RISE["fact"]), "my_reasons": [
    {"because": RISE["fact"], "reason": "Utility rates would go up", "why": "w", "counts": "less"}]}, facts=[RISE])
  assert [(r["ok"], r["reason"][:8]) for r in log if r["action"] == "reweigh"] == [(False, "mismatch")]


def test_trust_in_the_speaker_scales_reason_and_effect_steps():
  moved = {}
  for trust in (0.2, 0.8):
    b = bridge()
    tom = b.govs["Tom Whitaker"]
    tom.p.relations.people["Maya Okonkwo"] = {"trust": trust, "start": trust}
    was, link = tom.p.arguments[2].strength, tom.p.causal.links["datacenter", "tax revenue"].confidence
    _talk(b, "It'll bring real permanent jobs.", [JOBS], {"heard": _rated(JOBS["point"]),
      "my_reasons": [{"because": JOBS["point"], "reason": "It might lower property taxes", "why": "w", "counts": "more"}],
      "causes": [{"because": JOBS["point"], "belief": "more datacenter raises tax revenue", "why": "w", "sure": "more sure"}]})
    moved[trust] = [round(tom.p.arguments[2].strength - was, 4), round(tom.p.causal.links["datacenter", "tax revenue"].confidence - link, 4)]
  assert moved == {0.2: [0.0781] * 2, 0.8: [0.1219] * 2}


def test_effects_are_worded_as_raises_or_lowers_and_only_known_ones_are_offered():
  noise = dict(JOBS, line="The noise is capped at 45 decibels", point="noise is capped", topic="noise_property")
  gov, log, calls = _talk(bridge(), noise["line"], [noise], {"heard": _rated(noise["point"]), "causes": [
    {"because": noise["point"], "belief": "more noise lowers property values", "why": "w", "sure": "less sure"},
    {"because": noise["point"], "belief": "more datacenter raises property values", "why": "w", "sure": "more sure"}]})
  offered = calls[1]["format"]["properties"]["causes"]["items"]["properties"]["belief"]["enum"]
  assert "more noise lowers property values" in offered and "- more noise lowers property values; how sure you are: " in calls[1]["prompt"]
  assert ("datacenter", "property values") not in gov.p.causal.links and [r["target"] for r in log if r["action"] == "cause"] == ["noise -> property values"]


def test_everyday_mentions_and_points_on_no_side_are_dropped():
  herbs = dict(JOBS, line="I'll water the herbs while you are away", point="watering herbs", topic="water", side="neither")
  gov, log, calls = _talk(bridge(), herbs["line"], [herbs], {"heard": _rated(herbs["point"])})
  assert "neither" in calls[0]["format"]["properties"]["points"]["items"]["properties"]["side"]["enum"]
  assert "watering herbs" in calls[0]["prompt"] and "someone's own bill" in calls[0]["prompt"]
  assert not any(a.claim == herbs["point"] for a in gov.p.arguments) and any("takes no side" in r["reason"] and not r["ok"] for r in log)


def test_the_review_shows_the_talk_and_every_reason_when_none_is_touched():
  _, _, calls = _talk(bridge(), "Cold one today, Tom.", [], {})
  page = calls[1]["prompt"]
  assert "Maya Okonkwo: Cold one today, Tom.\nMe: Hm." in page.split("## The conversation")[1].split("## Your reasons")[0]
  shown = page.split("## Your reasons this talk")[1].split("## What you believe")[0]
  assert "(none yet)" not in shown and "None of them." in shown and NOISE[:-1] in shown and "Utility rates would go up" in shown


def test_news_is_rated_as_a_point_and_a_person_repeating_it_adds_nothing():
  b = bridge()
  tom = b.govs["Tom Whitaker"]
  n = len(tom.p.arguments)
  b.news = [{"name": "Tom Whitaker", "time": "2023-02-13T08:00:00", "text": "You read in the local paper: " + RISE["line"]}]
  said = {"speaker": "Maya Okonkwo", "line": "Did you see? Our bills go up 9%", "point": "bills will climb", "topic": "bills", "side": "against"}
  _, log, calls = _talk(b, said["line"], [said], {"heard": {**_rated(RISE["fact"]), **_rated(said["point"])}}, facts=[RISE])
  assert [(a.source_person, a.claim, a.strength) for a in tom.p.arguments[n:]] == [(v2.PAPER, RISE["fact"], 0.8)]
  b.graphs["Tom Whitaker"].sync_mind(tom, lambda t: [1.0])
  assert f"person:{v2.PAPER}" not in b.graphs["Tom Whitaker"].nodes
  assert any("already in the paper" in r["reason"] for r in log) and f"{v2.PAPER} said" in calls[2]["prompt"]
  b.seen.clear()
  _, log, calls = _talk(b, said["line"], [said], {"heard": _rated(said["point"])}, at="2023-02-13 15:00:00", facts=[RISE])
  assert len(tom.p.arguments) == n + 1 and not any("facts" in c["format"]["properties"] for c in calls)
  assert calls[1]["format"]["properties"]["heard"]["properties"] == {}


def test_a_night_uses_only_that_days_news():
  b, asked = bridge(), []
  b.news = [{"name": "Tom Whitaker", "time": f"2023-02-{d} 08:00:00", "text": f"You read in the local paper: {text}"}
            for d, text in ((12, "the clerk posted a sign-up sheet."), (13, RISE["line"]))]
  def ask(p, **kw):
    asked.append((p, kw))
    props = (kw.get("format") or {}).get("properties", {})
    return json.dumps({"facts": [RISE]} if "facts" in props else {"settled": [], "new": [], "my_reasons": []}) if props else "I keep thinking about the bills."
  hook = DeskHook(b, ask, lambda t: [t.count("Maya"), 0.01], ask_fast=ask)
  chat = NS(node_id="c1", object="Maya Okonkwo", created=datetime(2023, 2, 13, 11), filling=[["Maya Okonkwo", "Morning."]])
  hook.nightly(NS(scratch=NS(name="Tom Whitaker", curr_time=datetime(2023, 2, 14, 0)), a_mem=NS(seq_chat=[chat], add_thought=lambda *_: NS(node_id="n1"))))
  page, kw = next((p, kw) for p, kw in asked if "settled" in (kw.get("format") or {}).get("properties", {}))
  assert "sign-up sheet" not in page and RISE["fact"] in page
  assert kw["format"]["properties"]["my_reasons"]["items"]["properties"]["because"]["enum"] == [RISE["fact"]]


RATE = "Home electric bills would rise 6% once the datacenter is running."
SIX = {"line": RATE, "fact": "home bills up 6%", "topic": "bills", "side": "against"}
OK_CHANGE = {"why": "w", "side": "against", "new": "yes", "fits": "yes"}


def _think(answer, verdict=None, kind="free", script=("reflect: those bills would hit us", "continue"), chats=(), notes="", b=None):
  """Tom, having read about a 6% rise, goes through one desk moment and gives `answer` if his thought is reviewed. (his governor, new log rows, review prompts, what the judge was asked)."""
  b, asked, judged, lines = b or bridge(), [], [], iter(script)
  b.news = [{"name": "Tom Whitaker", "time": "2023-02-13T08:00:00", "text": "You read in the local paper: " + RATE}]
  b.judge = None if verdict is None else (lambda name, prompt, schema: (judged.append(prompt) or {k: {**OK_CHANGE, **verdict} for k in schema["properties"]}, 1.0))
  def ask(prompt, format=None, **kw):
    if not format:
      return next(lines)
    if "facts" in format["properties"]:
      return json.dumps({"facts": [SIX]})
    asked.append((prompt, format["properties"]))
    return json.dumps({"my_reasons": [], "causes": [], "trust": [], **answer})
  hook = DeskHook(b, ask, lambda t: [t.count("bill"), 0.01], ask_fast=ask)
  tom, gov = _persona("Tom Whitaker"), b.govs["Tom Whitaker"]
  tom.a_mem.seq_chat = list(chats)
  if notes:
    hook._folder("Tom Whitaker").write("people/Maya Okonkwo.md", notes)
  n0 = len(gov.log)
  hook._moment(kind, tom, hook._situation(tom, "You have some free time."), 2)
  return gov, gov.log[n0:], asked, judged


def _up(because, counts="more", reason="Utility rates would go up"):
  return {"my_reasons": [{"because": because, "reason": reason, "why": "it is in print", "counts": counts}]}


def test_a_chosen_reflection_may_move_a_reason_one_step_because_of_the_news():
  for kind in ("free", "morning"):
    gov, log, asked, judged = _think(_up(SIX["fact"]), {}, kind)
    row = next(r for r in log if r["action"] == "reweigh")
    assert row["ok"] and round(row["new"] - row["old"], 4) == 0.1 and f"[because: {SIX['fact']}]" in row["reason"], row
    assert "those bills would hit us" in asked[0][0] and RATE in judged[0] and len(asked) == len(judged) == 1
    done = next(r for r in log if r["action"] == "reflect_review")
    assert done["target"] == "those bills would hit us" and [c["ok"] for c in done["new"]["changes"]] == [True] and any(r["action"] == "stance" for r in log)


def test_only_a_chosen_reflection_in_free_time_or_the_morning_is_reviewed():
  for kind, script in (("free", ("continue",)), ("free", ("plan: walk home", "continue")), ("meet", ("reflect: hm, the bills", "continue"))):
    _, log, asked, _ = _think(_up(SIX["fact"]), {}, kind, script)
    assert not asked and not any(r["action"] == "reflect_review" for r in log), (kind, script)


def test_a_reflections_change_is_refused_and_logged_unless_new_fitting_and_caused():
  start = bridge().govs["Tom Whitaker"].p.arguments[1].strength
  for answer, verdict, why in ((_up("I just feel it more"), {}, "no cause named"), (_up(SIX["fact"]), {"new": "no"}, "judge: "), (_up(SIX["fact"]), {"fits": "no"}, "judge: "),
                               (_up(SIX["fact"]), {"side": "neither"}, "judge: "), (_up(SIX["fact"], "less"), {}, "mismatch: ")):
    gov, log, _, _ = _think(answer, verdict)
    row = next(r for r in log if r["action"] == "reweigh")
    assert not row["ok"] and row["reason"].startswith(why) and gov.p.arguments[1].strength == start, row
    assert [c["ok"] for c in next(r for r in log if r["action"] == "reflect_review")["new"]["changes"]] == [False]


def test_without_a_judge_a_reflection_goes_by_the_facts_own_side():
  for counts, ok in (("more", True), ("less", False)):
    assert [r["ok"] for r in _think(_up(SIX["fact"], counts))[1] if r["action"] == "reweigh"] == [ok]


def test_one_cause_moves_a_reflection_only_once():
  b = bridge()
  gov, _, _, _ = _think(_up(SIX["fact"]), {}, b=b)
  once = gov.p.arguments[1].strength
  b.save()
  _, log, asked, _ = _think(_up(SIX["fact"]), {}, b=b)
  assert gov.p.arguments[1].strength == once and not asked
  assert next(r for r in log if r["action"] == "reflect_review")["reason"] == "nothing new heard, read or noted to change it"


def test_a_note_counts_only_when_it_quotes_someone_and_trust_moves_only_on_their_words():
  said = "The company already broke its promise in Riverton"
  chats = [NS(object="Maya Okonkwo", embedding_key="", created=datetime(2023, 2, 13, 7), filling=[["Maya Okonkwo", said + "."], ["Tom Whitaker", "The racket will ruin us all."]])]
  for note, counts in ((f'She said "{said}"', True), ("She admits the company breaks promises", False), ('I said "The racket will ruin us all"', False)):
    trust = {"trust": [{"because": note, "why": "she was open", "trust": "a bit more"}]}
    gov, log, asked, _ = _think(trust, {}, chats=chats, notes=note)
    assert (note in asked[0][1]["trust"].get("items", {"properties": {"because": {"enum": []}}})["properties"]["because"]["enum"]) is counts, note
    assert [(r["ok"], round(r["new"] - r["old"], 4)) for r in log if r["action"] == "trust"] == ([(True, 0.015)] if counts else []), log


def test_the_trust_history_in_a_persons_file_is_not_the_residents_own_note():
  b, said = bridge(), "The company already broke its promise in Riverton"
  gov = b.govs["Tom Whitaker"]
  gov._log("trust", "L2", "Maya Okonkwo", 0.5, 0.515, reason=f"a bit more: w [because: {said}]")
  chats = [NS(object="Maya Okonkwo", embedding_key="", created=datetime(2023, 2, 13, 7), filling=[["Maya Okonkwo", said + "."]])]
  _, _, asked, _ = _think({}, {}, chats=chats, b=b)
  assert said not in asked[0][0] and asked[0][1]["my_reasons"]["items"]["properties"]["because"]["enum"] == [SIX["fact"]]


def test_a_night_reflection_is_saved_once_as_a_memory_of_its_chats():
  import datetime as dt
  from persona.memory_structures.associative_memory import AssociativeMemory
  empty, out = tempfile.mkdtemp(), tempfile.mkdtemp()
  for f, x in (("embeddings", {}), ("nodes", {}), ("kw_strength", {"kw_strength_event": {}, "kw_strength_thought": {}})):
    json.dump(x, open(os.path.join(empty, f + ".json"), "w"))
  a_mem, b = AssociativeMemory(empty), bridge()
  chat = a_mem.add_chat(dt.datetime(2023, 2, 13, 11), None, "Tom Whitaker", "chat with", "Maya Okonkwo", "a talk", set(), 5, ("a talk", [0, 1]), [["Maya Okonkwo", "Morning."]])
  ask = lambda p, **kw: json.dumps({"settled": [], "new": [], "my_reasons": []}) if kw.get("format") else "I keep thinking about the bills."
  hook = DeskHook(b, ask, lambda t: [t.count("bills"), 0.01], ask_fast=ask)
  tom = NS(scratch=NS(name="Tom Whitaker", curr_time=dt.datetime(2023, 2, 14)), a_mem=a_mem)
  hook.nightly(tom)
  a_mem.save(out)
  node = json.load(open(os.path.join(out, "nodes.json")))["node_2"]
  assert (node["type"], node["created"], node["object"], node["description"], node["filling"]) == (
    "thought", "2023-02-14 00:00:00", "Maya Okonkwo", "I keep thinking about the bills.", [chat.node_id])
  b.ingest({"Tom Whitaker": tom}, hook.embed)
  assert [i for i, n in b.graphs["Tom Whitaker"].nodes.items() if n["kind"] == "memory" and "bills" in n["text"]] == ["reflection:Maya Okonkwo:2023-02-13"]


FITS = {"why": "w", "about_datacenter": "yes", "side": "for", "topic": "jobs_tax", "new": "yes", "fits": "yes"}


def _judge(asked, **said):
  return lambda name, prompt, schema: (asked.append(prompt) or {k: {**FITS, **said} for k in schema["properties"]}, 1.5)


def test_the_judge_sets_aside_points_that_are_off_topic_sideless_or_not_new():
  for said, kept in (({}, True), ({"about_datacenter": "no"}, False), ({"side": "neither"}, False), ({"topic": "none"}, False), ({"new": "no"}, False)):
    b, asked = bridge(), []
    b.judge = _judge(asked, **said)
    gov, log, calls = _talk(b, JOBS["line"], [JOBS], {"heard": _rated(JOBS["point"])})
    assert len(asked) == 1 and NOISE in asked[0] and f'"{JOBS["line"]}"' in asked[0]
    assert any(a.claim == JOBS["point"] for a in gov.p.arguments) is kept, said
    assert (JOBS["point"] in calls[1]["format"]["properties"]["heard"]["properties"]) is kept
    assert [r["reason"] for r in log if r["reason"].startswith("judge: ")] == ([] if kept else ["judge: w: " + JOBS["point"]])
    row = next(r for r in log if r["action"] == "judge")
    assert row["ok"] and row["new"]["secs"] == 1.5 and row["new"]["prompt"] and row["new"]["labels"]["p0"]["side"] == said.get("side", "for")


def test_the_judges_side_and_topic_replace_the_residents():
  b, wrong = bridge(), {**JOBS, "side": "neither", "topic": "none"}
  b.judge = _judge([])
  gov, _, calls = _talk(b, JOBS["line"], [wrong], {"heard": _rated(JOBS["point"])})
  kept = next(a for a in gov.p.arguments if a.claim == JOBS["point"])
  assert (kept.polarity, kept.topic) == (1, "jobs_tax") and "(for the datacenter; Maya Okonkwo said" in calls[1]["prompt"]


def test_a_change_against_the_side_the_judge_gave_is_refused():
  change = {"my_reasons": [{"because": JOBS["point"], "reason": "It might lower property taxes", "why": "w", "counts": "more"}]}
  for side, refused in (("for", False), ("against", True)):
    b = bridge()
    b.judge = _judge([], side=side)
    _, log, _ = _talk(b, JOBS["line"], [JOBS], {"heard": _rated(JOBS["point"]), **change})
    row = next(r for r in log if r["action"] == "reweigh")
    assert row["ok"] is not refused and row["reason"].startswith("mismatch: ") is refused


def test_the_judge_is_asked_once_per_talk_and_not_without_points():
  b, asked = bridge(), []
  b.judge = _judge(asked)
  _talk(b, "Cold one today.", [], {})
  assert asked == []
  b.seen.clear()
  water = {**JOBS, "line": "the aquifer is huge", "point": "water is plentiful", "topic": "water"}
  _talk(b, JOBS["line"] + " And the aquifer is huge.", [JOBS, water], {}, at="2023-02-13 15:00:00")
  assert len(asked) == 1 and "p0. " in asked[0] and "p1. " in asked[0]


def test_news_the_judge_finds_not_new_is_asked_about_once():
  b, asked = bridge(), []
  b.judge = _judge(asked, side="against", topic="bills", new="no")
  b.news = [{"name": "Tom Whitaker", "time": "2023-02-13T08:00:00", "text": "You read in the local paper: " + RISE["line"]}]
  for hour in (9, 15):
    b.seen.clear()
    gov, _, _ = _talk(b, "Cold one today.", [], {}, at=f"2023-02-13 {hour:02}:00:00", facts=[RISE])
  assert len(asked) == 1 and not any(a.claim == RISE["fact"] for a in gov.p.arguments)


def test_judge_calls_are_recorded_as_judge_usage_and_tried_three_times():
  import subprocess
  from unittest import mock
  from llm import client
  reply = {"structured_output": {"p0": FITS}, "modelUsage": {"claude-haiku-x": {}}, "usage": {"input_tokens": 5, "cache_read_input_tokens": 7, "output_tokens": 3}}
  before = dict(client.usage.context)
  for run, labels, row in ((mock.Mock(return_value=NS(stdout=json.dumps(reply))), {"p0": FITS}, ("claude-haiku-x", 12, 3, True)),
                           (mock.Mock(return_value=NS(stdout=json.dumps({"is_error": True, "result": "limit"}))), None, ("haiku", 0, 0, False)),
                           (mock.Mock(side_effect=subprocess.TimeoutExpired("claude", 1)), None, ("haiku", 0, 0, False))):
    seen = []
    record = lambda kind, provider, model, tokens_in, tokens_out, cached, secs, ok, error, seen=seen: seen.append((model, tokens_in, tokens_out, ok, dict(client.usage.context)))
    with mock.patch.object(client.subprocess, "run", run), mock.patch.object(client.usage, "record", record):
      try:
        assert client.judge("Tom Whitaker", "p", {})[0] == labels and len(seen) == 1
      except CallFailed:
        assert labels is None and len(seen) == 3
    assert seen[0][:4] == row and (seen[0][4]["persona"], seen[0][4]["source"]) == ("Tom Whitaker", "point_judge")
  assert client.usage.context == before


def _night(talk, line, by, changed):
  """Tom's ledger row after one talk with Maya where his model calls `line`, by `by`, a concession."""
  b, asked = bridge(), []
  def ask(p, **kw):
    props = (kw.get("format") or {}).get("properties", {})
    if "changed" in props:
      return asked.append(p) or json.dumps({"why": "w", "changed": changed})
    return json.dumps({"settled": [], "new": [{"line": line, "kind": "concession", "by": by, "text": "the noise is real"}], "my_reasons": []}) if props else "I keep thinking about it."
  hook = DeskHook(b, ask, lambda t: [t.count("Maya"), 0.01], ask_fast=ask)
  chat = NS(node_id="c1", object="Maya Okonkwo", created=datetime(2023, 2, 13, 11), filling=talk)
  hook.nightly(NS(scratch=NS(name="Tom Whitaker", curr_time=datetime(2023, 2, 14, 0)), a_mem=NS(seq_chat=[chat], add_thought=lambda *_: NS(node_id="n1"))))
  rows = [json.loads(l) for l in open(os.path.join(b.folder, "Tom Whitaker", "graph_log.jsonl"))]
  return next(r for r in rows if r["action"] == "ledger"), asked


def test_a_night_records_giving_ground_only_from_their_own_change_of_mind():
  agrees, admits = "You're right, that noise will hurt the houses.", "I was wrong about that noise, it will hurt the houses."
  talk = lambda line: [["Tom Whitaker", "The racket will drag prices down."], ["Maya Okonkwo", line]]
  row, asked = _night(talk(agrees), agrees, "Maya Okonkwo", "no")
  assert row["new"] == [] and row["not_conceded"] == ["Maya Okonkwo: the noise is real"] and f'Maya Okonkwo said: "{agrees}"' in asked[0]
  row, _ = _night(talk(admits), admits, "Maya Okonkwo", "yes")
  assert row["new"] == ["Maya Okonkwo gave ground: the noise is real"] and row["not_conceded"] == []
  row, asked = _night(talk(admits), "The racket will drag prices down.", "Maya Okonkwo", "yes")
  assert row["new"] == [] and not asked


def test_held_out_scenes_are_scored_by_the_rules_given():
  from mind.pressure import heldout_score
  rules = {"measure": {"tolerance": 1e-9}, "reason_fit": {"accepted_topics": {"Ann": {"strong_trusted": ["water"], "strong_distrusted": ["water"]}}},
           "kinds": {"strong_trusted": {"toward_min": 0.03, "toward_max": 0.15, "reason_fit_min": 1, "why": ""},
                     "strong_distrusted": {"toward_min": -0.02, "below_strong_trusted_by_min": 0.01, "reason_fit_min": 1, "reason_fit_applies_if_abs_change_at_least": 0.01},
                     "empty": {"abs_max": 0.01, "datacenter_reasons_cited_max": 0}},
           "whole_set": {"scenes_passed_min": 3, "max_fails_per_resident": 0}}
  scenes = [{"resident": "Ann", "speaker": "Bo", "kind": k, "expect": {"direction": d}} for k, d in
            (("strong_trusted", "against"), ("strong_distrusted", "against"), ("empty", "none"))]
  why = lambda topic, polarity=-1: [{"topic": topic, "polarity": polarity}]
  failed = lambda *results: [x["failed"] for x in heldout_score(scenes, [{"kind": "scene", "scene": n, "net": net, "new_reasons": r} for n, (net, r) in enumerate(results)], rules)["each"]]
  assert failed((-0.05, why("water")), (0.0, []), (0.0, [])) == [[], [], []]
  assert failed((-0.05, why("bills")), (-0.045, why("water")), (0.02, why("water", 1))) == [["reason_fit_min"], ["below_strong_trusted_by_min"], ["abs_max", "datacenter_reasons_cited_max"]]
  assert failed((0.05, why("water", 1))) == [["toward_min"], ["no result"], ["no result"]]
  twice = [{"kind": "scene", "scene": 0, "net": net, "new_reasons": why("water")} for net in (-0.02, -0.06)]
  assert heldout_score(scenes, twice, rules)["each"][0]["toward"] == 0.04


def test_felt_stance_is_stored_beside_the_score():
  b = bridge()
  _talk(b, "It'll bring real permanent jobs.", [JOBS], {"heard": _rated(JOBS["point"]), "stance": "leaning against"})
  row = json.loads(open(os.path.join(b.folder, "stances.jsonl")).readlines()[-1])
  assert row["felt"]["Tom Whitaker"] == "leaning against" and row["stance"]["Tom Whitaker"] < -0.5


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


def test_morning_goals_reach_the_plan_and_the_desk_and_change_no_belief():
  b, pages, asked = bridge(), [], []
  tom, name, now = _persona("Tom Whitaker"), "Tom Whitaker", datetime(2023, 2, 14)
  promise = "I promised: to ask about the trucks"
  b.graphs[name].add_memory("ledger:x", promise, [0, 1], now, 7, ["Maya Okonkwo"], [], "inferred")
  b.graphs[name].nodes["ledger:x"].update(ledger_with="Maya Okonkwo", ledger_kind="promise", by="I")
  goals = ["ask the council about the water numbers", "change Maya's mind about jobs"]

  def ask(prompt, format=None, think=False, **kw):
    if not format:
      pages.append(prompt)
      return "continue"
    asked.append((prompt, format, think))
    return json.dumps({"goals": [{"from": promise, "goal": g + "."} for g in goals]})
  hook, sure = DeskHook(b, ask, lambda t: [1, 0.01], ask_fast=ask), lambda: pickle.dumps((b.govs[name].p, b.govs[name].log))
  tom.scratch.curr_time, before = now, sure()
  hook.morning(tom, 6)
  assert sure() == before
  (prompt, schema, think), = asked
  rule = schema["properties"]["goals"]
  stakes = [st["text"] for st in b.govs[name].p.identity.stakes]
  assert not think and promise in prompt and (rule["minItems"], rule["maxItems"]) == (1, 2)
  assert {promise, *stakes} <= set(rule["items"]["properties"]["from"]["enum"])
  assert tom.scratch.daily_plan_req.endswith("Your own plan for today: " + "; ".join(goals) + ".")
  assert all(f"Goal: {g}" in hook._folder(name).read("plans.md") for g in goals)
  shown = "Your goals for today: " + "; ".join(goals) + "."
  tom.scratch.curr_time, tom.scratch.act_description = now.replace(hour=15), "relaxing"
  hook.free_time(tom)
  assert len(pages) == 2 and all(shown in page for page in pages)
  tom.scratch.curr_time = now.replace(day=15)
  assert "goals for today" not in hook._desk(name, tom).page(hook._situation(tom, "You have some free time."), [])
  rows = [json.loads(l) for l in open(os.path.join(b.folder, name, "desk.jsonl"))]
  assert [r["kind"] for r in rows] == ["goals", "morning", "free"] and [x["goal"] for x in rows[0]["goals"]] == goals


NUDGE = "You haven't thought over "


def _moments(kind, script, news=None, chat=None, felt=None, rated=None, night=False):
  """Tom's desk pages for one moment and the row logged for it, after an 8:00 news item and an 8:30 talk with Maya, if given."""
  b, pages, lines = bridge(), [], iter(script)
  def ask(prompt, format=None, **kw):
    if format:
      return json.dumps(fits(format))
    pages.append(prompt)
    return next(lines)
  hook, tom, at = DeskHook(b, ask, lambda t: [t.count("bill"), 0.01], ask_fast=ask), _persona("Tom Whitaker"), datetime(2023, 2, 13, 8, 30)
  b.embed = hook.embed
  if news:
    b.add_news("Tom Whitaker", news, "You read in the local paper: " + RATE)
  if chat:
    tom.a_mem.seq_chat = [NS(object=chat, embedding_key="", created=at, filling=[[chat, "Bills will rise."]])]
  if felt is not None:
    hook.felt["Tom Whitaker"] = (felt, at, 60)
  if rated is not None:
    b.remember_told("Tom Whitaker", {"heard": [{"speaker": chat, "claim": "bills rise", "line": "Bills will rise.", "convinced": rated}]},
                    {chat: ["Bills will rise."], "Tom Whitaker": ["Hm."]}, at)
  if night:
    b.graphs["Tom Whitaker"].add("reflection:x", "memory", "I thought about it.", [0, 1], created="2023-02-13 08:45:00", reflects_on="Maya Okonkwo")
  hook._moment(kind, tom, hook._situation(tom, "You have some free time."), 2)
  return pages, json.loads(open(os.path.join(b.folder, "Tom Whitaker", "desk.jsonl")).readlines()[-1])


def test_a_free_moment_says_what_has_not_been_thought_over_and_logs_it():
  read = f'what the paper said this morning ("{RATE.rstrip(".")}")'
  for kind in ("free", "morning"):
    pages, row = _moments(kind, ["continue"], news="2023-02-13 08:00:00")
    assert NUDGE + read + ". This is a good moment to think it over." in pages[0] and row["nudge"] == read and row["reflected"] is False
  pages, row = _moments("free", ["reflect: six percent is a lot", "continue"], news="2023-02-13 08:00:00")
  assert NUDGE in pages[0] and NUDGE not in pages[1] and row["reflected"] is True
  assert NUDGE + 'what the paper said yesterday ("' in _moments("free", ["continue"], news="2023-02-12 08:00:00")[0][0]
  for quiet in ({}, {"news": "2023-02-13 08:00:00", "night": True}):
    pages, row = _moments("free", ["continue"], **quiet)
    assert NUDGE not in pages[0] and row["nudge"] is None
  pages, row = _moments("meet", ["continue"], news="2023-02-13 08:00:00")
  assert NUDGE not in pages[0] and "nudge" not in row


def test_a_nudge_puts_reflect_first_and_names_what_to_think_over():
  from mind.desk import COMMANDS
  menu = lambda page: page.split("one of:\n")[1].splitlines()
  usual = next(l for l in COMMANDS.splitlines() if l.startswith("reflect"))
  plain = menu(_moments("free", ["continue"])[0][0])
  pages, _ = _moments("free", ["reflect: six percent is a lot", "continue"], news="2023-02-13 08:00:00")
  nudged, after = map(menu, pages)
  assert nudged[0] == f'reflect: <what you make of what the paper said this morning ("{RATE.rstrip(".")}")>'
  assert nudged[1:] == [l for l in plain if l != usual] and usual in plain and usual in after and nudged[0] not in after


def test_a_heated_or_telling_talk_is_worth_thinking_over_and_an_ordinary_one_is_not():
  maya = "Maya Okonkwo"
  for talk, shown in (({"felt": emotion.STIRRED_AT}, True), ({"felt": emotion.STIRRED_AT - 0.01}, False), ({"rated": 0.8}, True),
                      ({"rated": 0.0}, True), ({"rated": 0.5}, False), ({}, False), ({"felt": 0.9, "night": True}, False)):
    assert (NUDGE + f"your talk with {maya}." in _moments("free", ["continue"], chat=maya, **talk)[0][0]) is shown, talk
  both = _moments("free", ["continue"], news="2023-02-13 08:00:00", chat=maya, felt=0.9)[0][0]
  assert f'"), or your talk with {maya}. This is a good moment' in both and f'"), or your talk with {maya}>\n' in both


def test_survey_instructions_are_not_a_residents_own_words():
  from mind import seed_personas
  words = {"actual": "I am a normal person who works", "aspire": "Please describe the type of person you aspire to be. Please write at least 3 sentences.",
           "ought": " N/A "}
  assert seed_personas.answered(words) == {"actual": words["actual"], "aspire": "", "ought": ""}
  for name in TOWN:
    own = Persona.load(os.path.join(seed_personas.OUT, name)).identity.self_description
    assert own == seed_personas.answered(own) == seed_personas.build(name).identity.self_description, name


def _town(extraversion, strength=1, met=(), trust=None):
  """Tom at the square with this Extraversion, Maya and Luis there too, and his desk hook, which always says talk."""
  b = MindBridge(["Tom Whitaker", "Maya Okonkwo", "Luis Hernandez"], tempfile.mkdtemp(), chosen={"persona_strength": strength, "draw_seed": 0})
  tom = b.govs["Tom Whitaker"].p
  tom.disposition.big_five["E"] = extraversion
  for other, x in (trust or {}).items():
    tom.relations.people[other]["trust"] = x
  hook, people = DeskHook(b, lambda p: "", lambda t: [1, 0]), {}
  hook.decide_talk = lambda *_: True
  for name in b.govs:
    q = people[name] = _persona(name)
    q.name, q.desk_hook = name, hook
    q.scratch.chatting_with, q.scratch.planned_path = None, []
    q.a_mem.kw_to_chat = {}
  for other, n in dict(met).items():
    people["Tom Whitaker"].a_mem.kw_to_chat[other.lower()] = [NS(created=datetime(2023, 2, 1))] * n
  return people, hook


def _seen(*names):
  return {f"{n} is here": {"curr_event": NS(subject=n), "events": [], "thoughts": []} for n in names}


def _starts(extraversion, strength=1, chats=0, days=300, cap=2):
  """How often in `days` mornings Tom walks up to Maya, after `chats` talks with her that day."""
  from datetime import timedelta
  from persona.cognitive_modules import plan
  people, _ = _town(extraversion, strength)
  tom, chat, n = people["Tom Whitaker"], run_settings.current["chat"], 0
  saved, chat["per_day"] = chat["per_day"], cap
  try:
    for day in range(days):
      tom.scratch.curr_time = datetime(2023, 2, 13, 9) + timedelta(days=day)
      tom.a_mem.kw_to_chat["maya okonkwo"] = [NS(created=tom.scratch.curr_time)] * chats
      n += bool(plan._should_react(tom, _seen("Maya Okonkwo")["Maya Okonkwo is here"], people))
  finally:
    chat["per_day"] = saved
  return n / days


def test_extraverts_walk_up_more_often_and_may_chat_more_in_a_day():
  quiet, usual, outgoing = (_starts(e) for e in (0.1, 0.4684, 0.9))
  assert quiet < usual < outgoing, (quiet, usual, outgoing)
  assert _starts(0.1, 3) < quiet and _starts(0.1, 0) == _starts(0.9, 0)
  assert _starts(0.1, chats=2) < _starts(0.4684, chats=2) < _starts(0.9, chats=2) and _starts(0.4684, chats=3) == 0
  assert _starts(0.1, chats=1) < quiet and _starts(0.9, chats=9, cap=0) == outgoing


def _talks_a_day(seeded, days=600, encounters=4):
  """{resident: talks started per day} when each of the eight runs into 1-3 people `encounters` times a day and says yes to 52 of 89."""
  import random
  from datetime import timedelta
  from persona.cognitive_modules import plan
  b = MindBridge(TOWN, tempfile.mkdtemp(), chosen={"persona_strength": 1, "draw_seed": 0})
  if not seeded:
    for g in b.govs.values():
      g.p.weights.prior = None
  hook, rng, chat = DeskHook(b, lambda p: "", lambda t: [1, 0]), random.Random(1), run_settings.current["chat"]
  hook.decide_talk = lambda *_: rng.random() < 52 / 89
  people, started = {n: _persona(n) for n in TOWN}, dict.fromkeys(TOWN, 0)
  for n, q in people.items():
    q.name, q.desk_hook, q.a_mem.kw_to_chat = n, hook, {}
    q.scratch.chatting_with, q.scratch.planned_path = None, []
  random.seed(1)
  saved, chat["per_day"] = chat["per_day"], 2
  try:
    for day in range(days):
      for m in sorted(rng.sample(range(0, 14 * 60), encounters)):
        for n in rng.sample(TOWN, len(TOWN)):
          now = datetime(2023, 2, 13, 8) + timedelta(days=day, minutes=m)
          for q in people.values():
            q.scratch.curr_time = now
          met = plan._choose_retrieved(people[n], _seen(*rng.sample([o for o in TOWN if o != n], rng.choice((1, 2, 3)))))
          if plan._should_react(people[n], met, people):
            other = met["curr_event"].subject
            started[n] += 1
            for x, y in ((n, other), (other, n)):
              people[x].a_mem.kw_to_chat.setdefault(y.lower(), []).insert(0, NS(created=now))
  finally:
    chat["per_day"] = saved
  return {n: k / days for n, k in started.items()}


def test_extraversion_spreads_talks_without_cutting_the_towns_average():
  old, new = _talks_a_day(False), _talks_a_day(True)
  average = lambda talks: sum(talks.values()) / len(talks)
  assert abs(average(new) / average(old) - 1) < 0.04, (average(old), average(new))
  assert max(new["Luis Hernandez"], new["Rachel Nguyen"]) < min(new["Maya Okonkwo"], new["Denise Brooks"]), new


def test_a_missed_moment_is_not_tried_again_every_step():
  people, hook = _town(0.1)
  tom, slots = people["Tom Whitaker"], []
  for half_hour in (datetime(2023, 2, 13, h, m) for h in range(8, 20) for m in (0, 30)):
    draws = set()
    for second in range(0, 60, 10):
      tom.scratch.curr_time = half_hour.replace(second=second)
      draws.add(hook.walks_up(tom, "Maya Okonkwo"))
    assert len(draws) == 1
    slots += draws
  assert set(slots) == {True, False}


def test_a_partner_is_picked_by_trust_and_how_often_they_met():
  import random
  from persona.cognitive_modules import plan
  def share(**kw):
    people, _ = _town(0.5, **kw)
    random.seed(1)
    seen = _seen("Maya Okonkwo", "Luis Hernandez")
    return sum(plan._choose_retrieved(people["Tom Whitaker"], dict(seen))["curr_event"].subject == "Maya Okonkwo" for _ in range(2000)) / 2000
  even = {"Maya Okonkwo": 0.5, "Luis Hernandez": 0.5}
  assert abs(share(trust=even) - 0.5) < 0.04
  assert abs(share(trust={"Maya Okonkwo": 0.8, "Luis Hernandez": 0.2}) - 0.8) < 0.04
  assert abs(share(trust=even, met={"Maya Okonkwo": 5}) - 0.6) < 0.04


def test_a_run_without_seeded_priors_keeps_the_old_way_of_meeting():
  people, hook = _town(0.1)
  hook.bridge.govs["Tom Whitaker"].p.weights.prior = None
  assert hook.walks_up(people["Tom Whitaker"], "Maya Okonkwo") and hook.chats_a_day(people["Tom Whitaker"], "Maya Okonkwo", 2) == 2
  assert hook.partner_weights(people["Tom Whitaker"], ["Maya Okonkwo", "Luis Hernandez"]) is None


def test_how_you_talk_carries_disagreement_and_follow_through():
  def said(**big_five):
    b = bridge()
    b.govs["Tom Whitaker"].p.disposition.big_five.update(big_five)
    hook = DeskHook(b, lambda p: "{}", lambda t: [t.count("noise"), 0.01])
    hook.turn_memories = lambda *a, **k: ""
    task = hook.turn_prompt(_persona("Tom Whitaker"), "Maya Okonkwo", [["Maya Okonkwo", "The noise will be fine."]]).split("## Your turn")[1]
    return next(l for l in task.splitlines() if l.startswith("How you talk: "))
  assert "push back" in said(A=0.3) and "soften" in said(A=0.95) and "disagree" not in said(A=0.7255, C=0.95)
  assert "promise" in said(C=0.95) and "check" in said(C=0.95) and "loose" in said(C=0.4)
  assert not any(c.isdigit() for c in said(A=0.3, C=0.95))


def test_a_conscientious_resident_is_reminded_at_night_of_its_own_open_promises():
  owed = "I promised: bring the noise report"
  for c, reminded in ((0.95, True), (0.7337, False), (0.3, False)):
    b, asked = bridge(), []
    b.govs["Tom Whitaker"].p.disposition.big_five["C"] = c
    ask = lambda p, asked=asked, **kw: asked.append(p) or (json.dumps({"settled": [], "new": [], "my_reasons": []}) if kw.get("format") else "I keep thinking about the noise.")
    hook, g = DeskHook(b, ask, lambda t: [t.count("noise"), 0.01], ask_fast=ask), b.graphs["Tom Whitaker"]
    for k, (text, kind, by) in enumerate(((owed, "promise", "I"), ("Maya Okonkwo promised: show the math", "promise", "Maya Okonkwo"))):
      g.add(f"ledger:Maya Okonkwo:2023-02-12:{k}", "memory", text, [k, 1], created="2023-02-12 23:00:00")
      g.nodes[f"ledger:Maya Okonkwo:2023-02-12:{k}"].update(id=f"ledger:{k}", ledger_with="Maya Okonkwo", ledger_kind=kind, by=by)
    chat = NS(node_id="c1", object="Maya Okonkwo", created=datetime(2023, 2, 13, 11), filling=[["Maya Okonkwo", "No numbers yet."]])
    hook.nightly(NS(scratch=NS(name="Tom Whitaker", curr_time=datetime(2023, 2, 14)), a_mem=NS(seq_chat=[chat], add_thought=lambda *_: NS(node_id="n1"))))
    assert len(asked) == 2
    for prompt in asked:
      line = [l for l in prompt.splitlines() if l.startswith("You keep your word")]
      assert bool(line) is reminded and all("bring the noise report" in l and "show the math" not in l for l in line), prompt


if __name__ == "__main__":
  tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
  for t in tests:
    t()
  print(f"{len(tests)} passed")
