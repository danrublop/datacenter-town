"""The general wording of each step's prompt: the simulation's own prompt code, read with ast and run on ⟦blanks⟧, so nothing heavy is imported and no copy can drift."""
import ast
import collections
import datetime
import difflib
import json
import logging
import os
import random
import re
from functools import lru_cache, partial
from pathlib import Path
from types import SimpleNamespace as Fake

from translator.dashboard import BACKEND_DIR

ROOT = Path(BACKEND_DIR).resolve()
BRIDGE, DESK, TURN, V2, GPT = "mind_bridge.py", "mind/desk.py", "mind/turn.py", "mind/v2.py", "persona/prompt_template/run_gpt_prompt.py"
BLANKS = {
  "begin": "for or against, how strongly, main reasons, news", "reasons": "their reasons", "causes": "what they believe causes what",
  "trust": "how much they trust them", "others": "other", "thoughts": "what they privately thought", "transcript": "the chat",
  "who": "the other, and how they know them", "prev": "what they thought last time", "when": "date of that thought",
  "earlier": "what the other said before", "news": "news they read", "open": "what is still open", "talks": "today's chats",
  "reflection": "tonight's thought", "memories": "memories", "points": "the points", "claims": "the points, each quoted", "sources": "other",
  "thought": "what they thought", "items": "points, facts and notes that bear on it", "changes": "the changes they want to make",
  "line": "the words", "again": "what a point heard before adds", "known": "the reasons they hold and the other points",
  "scene": "what they just talked or thought about"}


def blank(words):
  return f"⟦{words}⟧"


NAME, OTHER = blank("name"), blank("other")


class Fields(dict):
  def __missing__(self, key):
    return blank(BLANKS.get(key, key))


class Hour(str):
  def __int__(self):
    return 7


class Clock:
  hour = minute = 0

  def __init__(self, day="date"):
    self.day = day

  def __str__(self):
    return "0000-00-00"

  def __add__(self, _):
    return self

  def __sub__(self, other):
    return datetime.timedelta(days=1) if isinstance(other, Clock) else Clock("yesterday")

  def replace(self, **_):
    return self

  def strftime(self, form):
    return blank("time and date" if "%M" in form and ("%A" in form or "%B" in form) else "time" if "%M" in form else self.day)


@lru_cache(16)
def definitions(path, changed):
  found = {}
  for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
    targets = [node.name] if isinstance(node, ast.FunctionDef) else \
      [n.id for t in node.targets for n in ast.walk(t) if isinstance(n, ast.Name)] if isinstance(node, ast.Assign) else []
    for name in targets:
      found.setdefault(name, node)
  return found


def lift(path, *names, **given):
  """The named functions and constants of a simulation file, compiled on their own; whatever else they use comes from given."""
  known = definitions(ROOT / path, (ROOT / path).stat().st_mtime_ns)
  found = {name: known[name] for name in names if name in known}
  if set(names) - set(found):
    raise LookupError(f"{path} no longer has {', '.join(sorted(set(names) - set(found)))}")
  space = {"re": re, "json": json, "os": os, "datetime": datetime, "difflib": difflib, "print": lambda *_: None, "v2": path != V2 and words(), **given}
  body = sorted({id(n): n for n in found.values()}.values(), key=lambda n: n.lineno)
  exec(compile(ast.Module(body, []), path, "exec"), space)
  return Fake(**{name: space[name] for name in names})


def words():
  """mind/v2.py's words, with lists left in their written order."""
  names = "LEVELS", "LEVEL_MEANS", "SURE", "CHANGE", "SURER", "AGAIN", "PAPER", "OFF_TOPIC", "TOPIC_MEANS", "meanings", "level_word"
  return Fake(shuffled=lambda items, seed: list(items), **vars(lift(V2, *names)))


def resident(name, hook=None):
  scratch = Fake(name=name, age=blank("age"), innate=blank("traits"), learned=blank("background"), values="", stake="", persuadability="",
                 currently=blank("status"), lifestyle=blank("daily habits"), daily_plan_req=blank("plan for the day"), curr_time=Clock(),
                 mind_note=Fields()["note"], act_description=blank("what they were doing"), act_address=f"town:{blank('place')}",
                 living_area="town", curr_tile=None, f_daily_schedule=[1], chatting_with_buffer={})
  scratch.get_str_iss = partial(lift("persona/memory_structures/scratch.py", "get_str_iss").get_str_iss, scratch)
  return Fake(scratch=scratch, desk_hook=hook, s_mem=Fake(tree={"town": {blank("places they know"): {}}}), a_mem=Fake(seq_chat=[]))


def constant(path, name, *parts, **given):
  v2 = words()
  given = Fields(given, topics=v2.meanings(v2.TOPIC_MEANS), levels=v2.meanings(v2.LEVEL_MEANS), steps=", ".join(lift("mind/engine.py", "STEP_NAMES").STEP_NAMES))
  return getattr(lift(path, *parts, name), name).format_map(given).replace("⟧## ", "⟧\n\n## ").replace("⟧\n## ", "⟧\n\n## ")


def system():
  return blank("who they are, in their own words") + "\n\n"


def desk(kind):
  asked = []
  hook = Fake(places=lambda world: {}, maze=None, bridge=Fake(folder="", system=lambda _: system(), govs=[NAME]), so_far=lambda *_: blank("what they did so far today"), goals_today=lambda *_: [blank("their goals for the day")], goals=lambda _: [], FREE=Fake(search=bool), FREE_EVERY_MIN=0, MORNING_STEPS=0, DECLINE_COOLDOWN=0,
              _moment=lambda kind, persona, s, *a, **k: asked.append({**s, "nudge": kind != "meet" and blank("news or a chat they haven't thought over yet")}))
  code = lift(BRIDGE, "_situation", "decide_talk", "free_time", "morning")
  hook._situation = partial(code._situation, hook)
  me, them = resident(NAME), resident(OTHER)
  them.scratch.act_description = blank("what the other is doing")
  {"meet": lambda: code.decide_talk(hook, me, them), "free": lambda: code.free_time(hook, me), "morning": lambda: code.morning(hook, me)}[kind]()
  files = type("Files", (list,), {"__contains__": lambda self, name: True})([blank("file names")])
  mind = Fake(identity=Fake(name=NAME), disposition=Fake(big_five=0, values=0))
  page = lift(DESK, "page", "COMMANDS", QUERY="", personality_words=lambda _: blank("temperament"), values_words=lambda *_: blank("what they value most"),
              _lean=lambda _: blank("for or against, and how strongly"), comes_to_mind=lambda *_, **k: [{"ago": blank("how long ago"), "text": blank("memory")}]).page
  folder = Fake(files=lambda: files, read=lambda _: blank("plan"), gov=Fake(p=mind, stance=int))
  return page(Fake(folder=folder, memories=[], embed=str, beliefs=list, graph=None, seed=lambda *_: ""), asked[0], [(blank("what they did"), blank("what came back"))])


def sent(function, *people, **given):
  asked = []
  tools = lift("persona/prompt_template/gpt_structure.py", "generate_prompt", "ChatGPT_safe_generate_response", max_tries=lambda: 1, plain=str,
               extract_json_output=str, fell_back=lambda *_: None, ChatGPT_request=lambda prompt, *_: asked.append(prompt) or "")
  keep = lambda prompt, *_, **__: asked.append(prompt) or {}
  run = getattr(lift(GPT, function, generate_prompt=lambda values, path: tools.generate_prompt(values, ROOT / path), debug=False, local=lambda: False,
                     ChatGPT_safe_generate_response=tools.ChatGPT_safe_generate_response, safe_generate_response=keep,
                     ChatGPT_safe_generate_response_OLD=keep, **given), function)
  try:
    run(*people)
  except Exception:
    if not asked:
      raise
  return asked[0]


IN_TOWN = {"map_for_world": str, "os": Fake(path=Fake(join=os.path.join, dirname=os.path.dirname, basename=os.path.basename,
                                                     exists=lambda path: (ROOT / path).exists()))}


def turn(leaving=False):
  code = lift(BRIDGE, "turn_prompt", "_fit", "size", "CHARS_PER_TOKEN", "TURN_BUDGETS", "TURN_MAX", "TURN_RULES", "TURN_FORMAT", get_logger=logging.getLogger,
              talk_words=lambda _: blank("how they talk, by temperament"))
  person = Fake(p=Fake(disposition=Fake(big_five=0)))
  hook = Fake(TURN_BUDGETS=code.TURN_BUDGETS, TURN_MAX=code.TURN_MAX, TURN_RULES=code.TURN_RULES, TURN_FORMAT=code.TURN_FORMAT, shown={}, maze=Fake(access_tile=lambda _: {"sector": blank("place"), "arena": blank("room")}),
              bridge=Fake(system=lambda _: system(), begin=lambda *_: Fields()["begin"], graphs={}, govs={NAME: person}), turn_memories=lambda *_: f"- {blank('memory')}")
  me = resident(NAME)
  me.a_mem.seq_chat = [Fake(object=OTHER, filling=[[NAME, blank("a point they made before")]])]
  me.scratch.curr_tile = 1
  return code.turn_prompt(hook, me, OTHER, [[OTHER, blank("what they said")]], leaving).replace("\n\n\n", "\n")


def look():
  code = lift(TURN, "INNER", "COMMANDS", "cue_line", "page", "task_at")
  chat = turn()
  cues = code.cue_line([{"label": blank("topic, whose words, date"), "ids": [0]}]) + f"\nYour notes: {blank('file names')}"
  return code.page(chat[:code.task_at(chat)], cues, [(blank("what they did"), blank("what came back"))])


def day():
  asked, answers = [], iter(("what to remember", "how they feel", "new status", "plan for the day"))
  modules = {"mind.graph": Fake(grounded=lambda ask, prompt, *_: (ask(prompt), []), sentences=list), "mind_bridge": Fake(TOWN=[])}
  graph = Fake(nodes={0: {"kind": "memory", "created": "9999", "text": blank("memory from yesterday")}})
  code = lift("persona/cognitive_modules/plan.py", "revise_identity", no_stance=str, __builtins__={**vars(__import__("builtins")), "__import__": lambda name, *_: modules[name]},
              ChatGPT_single_request=lambda prompt: asked.append(prompt) or blank(next(answers)))
  code.revise_identity(resident(NAME, Fake(bridge=Fake(graphs={NAME: graph}))), [blank("tonight's thoughts")])
  return dict(zip(("1. What to remember", "2. How they feel", "3. New status", "4. Plan for the day"), asked, strict=True))


def with_identity(template):
  return system() + constant(BRIDGE, template)


def helper(name):
  doing, exact, thing = blank("what they are doing"), blank("the exact task"), blank("object")
  me, them = resident(NAME), resident(OTHER)
  home, here = blank("their home"), blank("the place they are in")
  for one, act in ((me, exact), (them, blank("what the other is doing"))):
    one.name, one.scratch.act_description = one.scratch.name, act
    vars(one.scratch).update(act_address=f"stony_brook:{blank('place')}:{blank('room')}:{thing}", living_area=f"stony_brook:{home}", last_name="",
                             planned_path=[], get_str_name=lambda who=one: who.name, get_str_firstname=lambda: blank("first name"),
                             get_str_daily_plan_req=lambda: blank("plan for the day"), get_f_daily_schedule_hourly_org_index=lambda: 0,
                             f_daily_schedule_hourly_org=[[blank(what), 60] for what in ("what they are doing now", "what comes next", "what comes after that")])
  me.desk_hook = Fake(goals_today=lambda *_: [blank("their goals for the day")])
  me.scratch.planned_path = [1]
  vars(me.scratch).update(daily_req=[blank("their plan for the day, item by item")], get_str_lifestyle=lambda: blank("daily habits"), get_str_curr_date_str=lambda: blank("date"))
  me.s_mem = Fake(get_str_accessible_sectors=lambda _: blank("places they know"), get_str_accessible_arena_game_objects=lambda _: blank("objects in the room"),
                  get_str_accessible_sector_arenas=lambda place: blank(f"rooms in {place.split(':')[1].strip('⟦⟧')}"))
  town = Fake(access_tile=lambda _: {"sector": here, "world": "stony_brook"})
  near = {"events": [Fake(created=0, description=f"{blank('someone nearby')} is {blank('doing something')}")], "thoughts": [Fake(created=0, description=blank("thought about them"))]}
  people = {"event_poignancy": (me, blank("what happened")), "chat_poignancy": (me, blank("what they talked about")), "event_triple": (blank("what happened"), me),
            "decide_to_react": (me, them, near), "action_sector": (f"{doing} ({exact})", me, town),
            "action_arena": (f"{doing} ({exact})", me, town, "stony_brook", blank("the place they picked")),
            "action_game_object": (exact, me, town, ""), "pronunciatio": (exact, me), "act_obj_desc": (thing, f"{doing} ({exact})", me),
            "act_obj_event_triple": (thing, blank("the state it is in"), me), "task_decomp": (me, exact, blank("minutes")), "wake_up_hour": (me,), "daily_plan": (me, Hour(blank("wake-up hour"))),
            "generate_hourly_schedule": (me, blank("the hour to fill in"), [blank("what they do then")], [blank("each hour"), blank("the hour to fill in")]),
            "datacenter_stance": (me, blank("what they said and remember about the datacenter, oldest first, each with its date"))}[name]
  tools = lift(GPT, "town_template", "with_town_rules", "_newest", "stance_iss", **IN_TOWN,
               rules_for_world=lambda _: blank("the town's rules, word for word"))
  moments = Fake(datetime=Fake(strptime=lambda *_: Clock()), timedelta=lambda **_: None)
  return sent(f"run_gpt_prompt_{name}", *people, datetime=moments, STANCE_SCORING_VERSION=0, random=random, open_to=lambda *_: bool,
              bed_hour=lambda _: 24, hours_in=lambda _: (), bed_at_bedtime=list, hour_label=lambda _: blank("bedtime"), own_items=list, in_day_order=list, at_time=lambda goal, _: goal,
              planned_for=lambda *_: blank("what the plan says for this hour"),
              get_random_alphanumeric=lambda: blank("random letters"), **vars(tools))


CHAT = blank("the chat")
PROMPTS = {
  "meet": partial(desk, "meet"), "turn": turn, "look": look, "closing": partial(turn, True),
  "summarize_conversation": lambda: sent("run_gpt_prompt_summarize_conversation", resident(NAME), [[NAME, blank("what they said")], [OTHER, blank("what they said")]]),
  "review_points": partial(with_identity, "POINTS_V2"), "news_facts": partial(constant, BRIDGE, "NEWS_FACTS"), "point_judge": partial(constant, BRIDGE, "JUDGE_V2", "JUDGE_SIDE", "JUDGE_NEW", "JUDGE_AGAIN"),
  "review": partial(with_identity, "REVIEW_V2"), "review_trust": partial(with_identity, "TRUST_V2"),
  "planning_thought_on_convo": lambda: sent("run_gpt_prompt_planning_thought_on_convo", resident(NAME), CHAT),
  "memo_on_convo": lambda: sent("run_gpt_prompt_memo_on_convo", resident(NAME), CHAT),
  "reflect": partial(with_identity, "REFLECT_V2"), "ledger": partial(with_identity, "LEDGER_V2"), "conceded": partial(constant, BRIDGE, "CONCEDED_V2", who=blank("speaker")),
  "topics": partial(constant, "mind/graph.py", "NAME_PROMPT"), "day": day, "goals": partial(with_identity, "GOALS_V2"), "morning": partial(desk, "morning"), "free": partial(desk, "free"),
  "think_over": partial(with_identity, "THINK_V2"), "thought_judge": partial(constant, BRIDGE, "JUDGE_THOUGHT_V2", "JUDGE_CHANGES_V2", "JUDGE_FITS", "JUDGE_SIDE", "JUDGE_NEW"),
  **{name: partial(helper, name) for name in (
    "event_poignancy", "chat_poignancy", "event_triple", "decide_to_react", "action_sector", "action_arena", "action_game_object", "pronunciatio",
    "act_obj_desc", "act_obj_event_triple", "task_decomp", "wake_up_hour", "daily_plan", "generate_hourly_schedule", "datacenter_stance")}}


def loop_prompts():
  """{step: {title: wording}}, or {step: None} when the code has changed too much to read it faithfully."""
  out = collections.OrderedDict()
  for step, read in PROMPTS.items():
    try:
      text = read()
      out[step] = text if isinstance(text, dict) else {"": text}
    except Exception:
      logging.getLogger("frontend").exception("The wording of the %s prompt could not be read", step)
      out[step] = None
  return out
