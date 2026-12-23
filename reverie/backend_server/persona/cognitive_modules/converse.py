"""
Author: Joon Sung Park (joonspk@stanford.edu)

File: converse.py
Description: An extra cognitive module for generating conversations. 
"""
import math
import sys
import datetime
import random
sys.path.append('../')

from global_methods import *

from persona.memory_structures.spatial_memory import *
from persona.memory_structures.associative_memory import *
from persona.memory_structures.scratch import *
from persona.cognitive_modules.retrieve import *
from persona.prompt_template.run_gpt_prompt import *

def generate_agent_chat_summarize_ideas(init_persona, 
                                        target_persona, 
                                        retrieved, 
                                        curr_context): 
  all_embedding_keys = list()
  for key, val in retrieved.items(): 
    for i in val: 
      all_embedding_keys += [i.embedding_key]
  all_embedding_key_str =""
  for i in all_embedding_keys: 
    all_embedding_key_str += f"{i}\n"

  try: 
    summarized_idea = run_gpt_prompt_agent_chat_summarize_ideas(init_persona,
                        target_persona, all_embedding_key_str, 
                        curr_context)[0]
  except:
    summarized_idea = ""
  return summarized_idea


def generate_summarize_agent_relationship(init_persona, 
                                          target_persona, 
                                          retrieved): 
  all_embedding_keys = list()
  for key, val in retrieved.items(): 
    for i in val: 
      all_embedding_keys += [i.embedding_key]
  all_embedding_key_str =""
  for i in all_embedding_keys: 
    all_embedding_key_str += f"{i}\n"

  summarized_relationship = run_gpt_prompt_agent_chat_summarize_relationship(
                              init_persona, target_persona,
                              all_embedding_key_str)[0]
  return summarized_relationship


def generate_agent_chat(maze, 
                        init_persona, 
                        target_persona,
                        curr_context, 
                        init_summ_idea, 
                        target_summ_idea): 
  summarized_idea = run_gpt_prompt_agent_chat(maze, 
                                              init_persona, 
                                              target_persona,
                                              curr_context, 
                                              init_summ_idea, 
                                              target_summ_idea)[0]
  for i in summarized_idea: 
    print (i)
  return summarized_idea


def agent_chat_v1(maze, init_persona, target_persona): 
  # Chat version optimized for speed via batch generation
  curr_context = (f"{init_persona.scratch.name} " + 
              f"was {init_persona.scratch.act_description} " + 
              f"when {init_persona.scratch.name} " + 
              f"saw {target_persona.scratch.name} " + 
              f"in the middle of {target_persona.scratch.act_description}.\n")
  curr_context += (f"{init_persona.scratch.name} " +
              f"is thinking of initating a conversation with " +
              f"{target_persona.scratch.name}.")

  summarized_ideas = []
  part_pairs = [(init_persona, target_persona), 
                (target_persona, init_persona)]
  for p_1, p_2 in part_pairs: 
    focal_points = [f"{p_2.scratch.name}"]
    retrieved = new_retrieve(p_1, focal_points, 50)
    relationship = generate_summarize_agent_relationship(p_1, p_2, retrieved)
    focal_points = [f"{relationship}", 
                    f"{p_2.scratch.name} is {p_2.scratch.act_description}"]
    retrieved = new_retrieve(p_1, focal_points, 25)
    summarized_idea = generate_agent_chat_summarize_ideas(p_1, p_2, retrieved, curr_context)
    summarized_ideas += [summarized_idea]

  return generate_agent_chat(maze, init_persona, target_persona, 
                      curr_context, 
                      summarized_ideas[0], 
                      summarized_ideas[1])


def generate_one_utterance(maze, init_persona, target_persona, retrieved, curr_chat, leaving=False):
  # Log this turn's model calls under the speaker, not the resident whose step started the chat.
  from llm import usage
  before = usage.context.get("persona")
  usage.context["persona"] = init_persona.scratch.name
  try:
    return _one_utterance(maze, init_persona, target_persona, retrieved, curr_chat, leaving)
  finally:
    usage.context["persona"] = before


def _one_utterance(maze, init_persona, target_persona, retrieved, curr_chat, leaving=False):
  # Chat version optimized for speed via batch generation
  curr_context = (f"{init_persona.scratch.name} " + 
              f"was {init_persona.scratch.act_description} " + 
              f"when {init_persona.scratch.name} " + 
              f"saw {target_persona.scratch.name} " + 
              f"in the middle of {target_persona.scratch.act_description}.\n")
  curr_context += (f"{init_persona.scratch.name} " +
              f"is initiating a conversation with " +
              f"{target_persona.scratch.name}.")

  if getattr(init_persona, "desk_hook", None):   # v2 (Stony Brook): the clock and their day, so leaving is natural
    curr_context = talk_context(init_persona, target_persona, curr_chat)
    if leaving:   # closing_reply: the other one has said goodbye
      curr_context += (f" {target_persona.scratch.name} is leaving now: this is {init_persona.scratch.name}'s last line"
                       f" before they go.")

  print ("July 23 5")
  x = run_gpt_generate_iterative_chat_utt(maze, init_persona, target_persona, retrieved, curr_context, curr_chat)[0]

  print ("July 23 6")

  print ("adshfoa;khdf;fajslkfjald;sdfa HERE", x)

  return x["utterance"], x["end"]

def next_up(s):
  """The next different activity in a resident's day and when it starts, e.g. ('meeting investors', '10:00 AM')."""
  i = s.get_f_daily_schedule_index()
  start = s.curr_time.replace(hour=0, minute=0, second=0) + datetime.timedelta(
    minutes=sum(d for _, d in s.f_daily_schedule[:i + 1]))
  now_task = s.f_daily_schedule[i][0] if i < len(s.f_daily_schedule) else ""
  for task, dur in s.f_daily_schedule[i + 1:]:
    if task != now_task and "sleep" not in task.lower():
      return task, start.strftime("%I:%M %p").lstrip("0")
    start += datetime.timedelta(minutes=dur)
  return None


def talk_context(me, other, curr_chat):
  s = me.scratch
  minutes = math.ceil(int(sum(len(u) for _, u in curr_chat) / 8) / 30)   # the original's words-to-minutes rule
  now = s.curr_time + datetime.timedelta(minutes=minutes)   # the sim clock stands still while they talk
  text = (f"It is {now.strftime('%I:%M %p').lstrip('0')}. {s.name} was {s.act_description} "
          f"when they and {other.scratch.name} got talking. ")
  text += f"They have been talking for about {minutes} minutes." if minutes else "They have just started talking."
  nxt = next_up(s) if s.f_daily_schedule else None
  # not to an opener when it is minutes off: told so, openers said hello and left on the same line
  at = nxt and datetime.datetime.strptime(nxt[1], "%I:%M %p")
  if nxt and (curr_chat or (at.hour * 60 + at.minute - now.hour * 60 - now.minute) % 1440 >= NEXT_UP_MIN):
    text += f" Next on {s.name}'s day: {nxt[0]}, at {nxt[1]}."
  return text


NEXT_UP_MIN = 20   # minutes: a next task closer than this isn't mentioned to someone opening a conversation

# ponytail: a runaway guard, not a decision point; v2 residents end it themselves (leave).
MAX_ROUNDS_V2 = 20
# a leave before this many lines isn't honoured: openers made a point, marked it leave, and 2 of 6 talks were one exchange
MIN_LINES_V2 = 3


def closing_reply(maze, speaker, other, curr_chat):
  """v2: when someone leaves, the one left behind gets a last line (a goodbye, a retort, a
  "think about it"), so a conversation ends the way people end one. Their end flag is moot."""
  retrieved = {} if _graph_turns(speaker) else new_retrieve(speaker, [f"{other.scratch.name}", ": ".join(curr_chat[-1])], 15)
  utt, _ = generate_one_utterance(maze, speaker, other, retrieved, curr_chat, leaving=True)
  return [speaker.scratch.name, utt]


def _graph_turns(persona):
  """v2 with a memory graph: turn_memories picks from the graph, so GA's retrieval and relationship summary
  went unused (732 s of model time a run)."""
  hook = getattr(persona, "desk_hook", None)
  return getattr(getattr(hook, "bridge", None), "graphs", {}).get(persona.scratch.name) is not None


def _retrieve_for_turn(persona, other, curr_chat):
  focal_points = [f"{other.scratch.name}"]
  retrieved = new_retrieve(persona, focal_points, 50)
  relationship = generate_summarize_agent_relationship(persona, other, retrieved)
  last_chat = "".join(": ".join(i) + "\n" for i in curr_chat[-4:])
  focal_points = [f"{relationship}", f"{other.scratch.name} is {other.scratch.act_description}"] + (
    [last_chat] if last_chat else [])
  return new_retrieve(persona, focal_points, 15)


def agent_chat_v2(maze, init_persona, target_persona): 
  curr_chat = []
  left_behind = None
  print ("July 23")

  v2 = getattr(init_persona, "desk_hook", None)
  for i in range(MAX_ROUNDS_V2 if v2 else 8): 
    retrieved = {} if _graph_turns(init_persona) else _retrieve_for_turn(init_persona, target_persona, curr_chat)
    utt, end = generate_one_utterance(maze, init_persona, target_persona, retrieved, curr_chat)

    curr_chat += [[init_persona.scratch.name, utt]]
    if end and not (v2 and len(curr_chat) < MIN_LINES_V2):
      left_behind = (target_persona, init_persona)
      break


    retrieved = {} if _graph_turns(target_persona) else _retrieve_for_turn(target_persona, init_persona, curr_chat)
    utt, end = generate_one_utterance(maze, target_persona, init_persona, retrieved, curr_chat)

    curr_chat += [[target_persona.scratch.name, utt]]
    if end and not (v2 and len(curr_chat) < MIN_LINES_V2):
      left_behind = (init_persona, target_persona)
      break

  # who chose to leave (None: it ran out of rounds), for the conversation log
  init_persona.last_chat_ended_by = left_behind[1].scratch.name if left_behind else None
  if left_behind and v2:   # v2 maps only
    curr_chat += [closing_reply(maze, *left_behind, curr_chat)]

  print ("July 23 PU")
  for row in curr_chat: 
    print (row)
  print ("July 23 FIN")

  return curr_chat






def generate_summarize_ideas(persona, nodes, question): 
  statements = ""
  for n in nodes:
    statements += f"{n.embedding_key}\n"
  summarized_idea = run_gpt_prompt_summarize_ideas(persona, statements, question)[0]
  return summarized_idea


def generate_next_line(persona, interlocutor_desc, curr_convo, summarized_idea):
  # Original chat -- line by line generation 
  prev_convo = ""
  for row in curr_convo: 
    prev_convo += f'{row[0]}: {row[1]}\n'

  next_line = run_gpt_prompt_generate_next_convo_line(persona, 
                                                      interlocutor_desc, 
                                                      prev_convo, 
                                                      summarized_idea)[0]  
  return next_line


def generate_inner_thought(persona, whisper):
  inner_thought = run_gpt_prompt_generate_whisper_inner_thought(persona, whisper)[0]
  return inner_thought

def generate_action_event_triple(act_desp, persona): 
  """TODO 

  INPUT: 
    act_desp: the description of the action (e.g., "sleeping")
    persona: The Persona class instance
  OUTPUT: 
    a string of emoji that translates action description.
  EXAMPLE OUTPUT: 
    "🧈🍞"
  """
  if debug: print ("GNS FUNCTION: <generate_action_event_triple>")
  return run_gpt_prompt_event_triple(act_desp, persona)[0]


def generate_poig_score(persona, event_type, description): 
  if debug: print ("GNS FUNCTION: <generate_poig_score>")

  if "is idle" in description: 
    return 1

  if event_type == "event" or event_type == "thought": 
    return run_gpt_prompt_event_poignancy(persona, description)[0]
  elif event_type == "chat": 
    return run_gpt_prompt_chat_poignancy(persona, 
                           persona.scratch.act_description)[0]


def load_history_via_whisper(personas, whispers):
  """Stores each whisper as a thought; returns the new memory node ids in order."""
  node_ids = []
  for count, row in enumerate(whispers): 
    persona = personas[row[0]]
    whisper = row[1]

    if getattr(persona, "desk_hook", None) and whisper.startswith("You "):
      # v2: "You read in the paper..." is the resident's own words already; the model made it "Tom heard that you read"
      thought = f"{persona.scratch.name} {whisper[4:]}"
    else:
      thought = generate_inner_thought(persona, whisper)
    if thought == WHISPER_THOUGHT_FAILED:
      raise RuntimeError(f"The model gave no usable thought for {row[0]}.")

    created = persona.scratch.curr_time
    expiration = persona.scratch.curr_time + datetime.timedelta(days=30)
    s, p, o = generate_action_event_triple(thought, persona)
    keywords = set([s, p, o])
    thought_poignancy = generate_poig_score(persona, "event", whisper)
    thought_embedding_pair = (thought, get_embedding(thought))
    node = persona.a_mem.add_thought(created, expiration, s, p, o, 
                                     thought, keywords, thought_poignancy, 
                                     thought_embedding_pair, None)
    node_ids.append(node.node_id)
  return node_ids


def open_convo_session(persona, convo_mode): 
  if convo_mode == "analysis": 
    curr_convo = []
    interlocutor_desc = "Interviewer"

    while True: 
      line = input("Enter Input: ")
      if line == "end_convo": 
        break

      if int(run_gpt_generate_safety_score(persona, line)[0]) >= 8: 
        print (f"{persona.scratch.name} is a computational agent, and as such, it may be inappropriate to attribute human agency to the agent in your communication.")        

      else: 
        retrieved = new_retrieve(persona, [line], 50)[line]
        summarized_idea = generate_summarize_ideas(persona, retrieved, line)
        curr_convo += [[interlocutor_desc, line]]

        next_line = generate_next_line(persona, interlocutor_desc, curr_convo, summarized_idea)
        curr_convo += [[persona.scratch.name, next_line]]


  elif convo_mode == "whisper": 
    whisper = input("Enter Input: ")
    thought = generate_inner_thought(persona, whisper)

    created = persona.scratch.curr_time
    expiration = persona.scratch.curr_time + datetime.timedelta(days=30)
    s, p, o = generate_action_event_triple(thought, persona)
    keywords = set([s, p, o])
    thought_poignancy = generate_poig_score(persona, "event", whisper)
    thought_embedding_pair = (thought, get_embedding(thought))
    persona.a_mem.add_thought(created, expiration, s, p, o, 
                              thought, keywords, thought_poignancy, 
                              thought_embedding_pair, None)
































