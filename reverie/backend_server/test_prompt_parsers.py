"""python3 test_prompt_parsers.py: the original prompts' parsers accept both the completion-style
answers the prompts were written for (GPT-3/4o) and what a chat model (Qwen3) actually wrote."""
import sys, types
sys.modules.setdefault("utils", types.SimpleNamespace(maze_assets_loc=".", fs_temp_storage=".", debug=False))
from persona.prompt_template.run_gpt_prompt import revised_schedule_lines, subtasks, triple_rest, wake_hour
from persona.prompt_template.gpt_structure import plain


def test_wake_hour():
    assert wake_hour("6am") == 6 and wake_hour(" 7 am") == 7
    assert wake_hour("Tom's wake up hour is 6am.") == 6
    assert wake_hour("He wakes at 6:30 am") == 6


def test_triple():
    p = "Input: Tom Whitaker is walking to the market.\nOutput: (Tom Whitaker,"
    assert triple_rest("walk, Setauket Market)", p) == ["walk", "Setauket Market"]          # completion
    assert triple_rest("(Tom Whitaker, walk, Setauket Market)", p) == ["walk", "Setauket Market"]  # chat
    assert len(triple_rest("(Someone Else, walk, market)", p)) == 3                          # not ours: rejected


def test_subtasks():
    old = "1) Kelly is reviewing. (duration in minutes: 30, minutes left: 60)\n2) Kelly is printing. (duration in minutes: 5, minutes left: 55)"
    assert subtasks(old) == [["reviewing", 30], ["printing", 5]]
    new = plain("**Tom's Subtasks:**\n\n1. **Tom is arriving at the Setauket Market.** (Duration: 5 minutes, minutes left: 55)\n"
                "2. **Tom is greeting the shop owners.** (Duration: 10 minutes, minutes, left: 45)")
    assert subtasks(new) == [["arriving at the Setauket Market", 5], ["greeting the shop owners", 10]]


PROMPT = ("Here was Maya's originally planned schedule from 09:00 AM to 12:00 PM.\n...\nThe revised schedule:\n"
          "09:00 ~ 12:00 -- at the cafe (on the way)\n12:00 ~ 12:06 -- at the cafe (conversing)\n12:06 ~")


def test_revised_schedule():
    completion = " 12:30 -- at the cafe (meeting)\n12:30 ~ 13:00 -- walking home"
    assert revised_schedule_lines(PROMPT, completion) == [
        ("09:00", "12:00", "at the cafe (on the way)"), ("12:00", "12:06", "at the cafe (conversing)"),
        ("12:06", "12:30", "at the cafe (meeting)"), ("12:30", "13:00", "walking home")]
    chat = ("Here is the revised schedule:\n\n09:00 ~ 12:00 -- at the cafe (on the way)\n"
            "12:00 ~ 12:06 -- at the cafe (conversing)\n12:06 ~ 13:00 -- at the cafe (meeting)\n\nLet me know!")
    assert revised_schedule_lines(PROMPT, plain(chat))[-1] == ("12:06", "13:00", "at the cafe (meeting)")
    assert len(revised_schedule_lines(PROMPT, plain(chat))) == 3
    cont = "Here is what happens next:\n12:06 ~ 13:00 -- at the cafe (meeting)"   # chat, only the rest
    assert len(revised_schedule_lines(PROMPT, cont)) == 3
    bare = chat.split("\n\n")[1]   # restated from the first line, no preamble: no glued, duplicated line
    assert len(revised_schedule_lines(PROMPT, bare)) == 3


def test_day_plan_items():
  from persona.prompt_template.run_gpt_prompt import plan_items
  completion = " eat breakfast at 7:00 am, 3) walk to the market at 9:00 am, 4) lunch at 12:00 pm, 5)"
  assert plan_items(completion) == ["eat breakfast at 7:00 am", "walk to the market at 9:00 am", "lunch at 12:00 pm"]
  chat = ("Here is Tom's plan for today:\n1) wake up and complete the morning routine at 6:00 am\n"
          "2) **check the street for noise at 8:00 am**\n3) talk to neighbours from 10:00 am to 12:00 pm\n"
          "4) go to bed at 11:00 pm\nLet me know if you want changes!")
  assert plan_items(chat) == ["check the street for noise at 8:00 am", "talk to neighbours from 10:00 am to 12:00 pm",
                              "go to bed at 11:00 pm"]


def test_chat_turn():
    from persona.prompt_template.run_gpt_prompt import chat_turn
    k = "Does Tom Whitaker keep talking or leave?"
    t = {"Tom Whitaker's private thought": "Same pitch again.", "Tom Whitaker": "Jobs don't fix my bills.",
         k: "keep talking"}
    assert chat_turn(t, "Tom Whitaker")[:2] == ({"utterance": "Jobs don't fix my bills.", "end": False},
                                                 "Same pitch again.")
    t[k] = "Leave"
    assert chat_turn(t, "Tom Whitaker")[0]["end"] is True
    del t["Tom Whitaker"]; t["Tom"] = "Bye."                     # name drift: still the utterance
    assert chat_turn(t, "Tom Whitaker")[0]["utterance"] == "Bye."
    old = {"Tom Whitaker": "Hi.", "Did the conversation end with Tom Whitaker's utterance?": "false"}
    assert chat_turn(old, "Tom Whitaker") == ({"utterance": "Hi.", "end": False}, None, None)


def test_talk_context():
    import datetime
    from persona.cognitive_modules.converse import next_up, talk_context
    s = types.SimpleNamespace(name="Maya Okonkwo", curr_time=datetime.datetime(2023, 2, 13, 9, 50),
                              act_description="having coffee", get_f_daily_schedule_index=lambda advance=0: 2,
                              f_daily_schedule=[["sleeping", 480], ["morning routine", 60], ["having coffee", 30],
                                                ["having coffee", 30], ["meeting investors", 60], ["sleeping", 120]])
    me, other = types.SimpleNamespace(scratch=s), types.SimpleNamespace(scratch=types.SimpleNamespace(name="Tom"))
    assert next_up(s) == ("meeting investors", "10:00 AM")
    assert "just started" in talk_context(me, other, []) and "It is 9:50 AM" in talk_context(me, other, [])
    later = talk_context(me, other, [["Maya", "x" * 500], ["Tom", "y" * 500]])
    assert "about 5 minutes" in later and "It is 9:55 AM" in later and "meeting investors, at 10:00 AM" in later


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests: t()
    print(f"{len(tests)} passed")
