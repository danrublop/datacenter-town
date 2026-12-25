"""MIND_PROMPTS=v2 checks: words -> numbers, mv=2 rows, seeded shuffling, the turn prompt and the desk page.
Run: python test_mind_v2.py   (this file sets the switch before importing the sim; test_mind_bridge.py runs v1)"""
import os
os.environ["MIND_PROMPTS"] = "v2"
import json, tempfile
from datetime import datetime
from types import SimpleNamespace as NS

from mind import v2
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
  labels = b.reason_labels("Tom Whitaker", ["Maya Okonkwo"], "", "Tom Whitaker|t|review")
  label, number = next(iter(labels.items()))
  a = p.arguments[number - 1]
  r = {"thoughts": "hm", "heard": {}, "causes": [], "trust": [], "stance": "against", "why": "",
       "my_reasons": [{"reason": label, "why": "said so", "counts": "a lot"}]}
  out = b.from_words("Tom Whitaker", r, [], labels)
  assert out["my_reasons"] == [{"number": number, "counts": 0.8, "why": "said so"}]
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
  reasons = calls[1]["prompt"].split("## Your reasons now")[1].split("##")[0]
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
