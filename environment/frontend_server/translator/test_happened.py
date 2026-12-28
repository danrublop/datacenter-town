import datetime
import json
from pathlib import Path
from unittest import skipUnless

from django.test import SimpleTestCase

from translator import happened as h
from translator.dashboard import _when

TOM, MAYA, ANA = "Tom Whitaker", "Maya Okonkwo", "Ana Reyes"
REAL, GOALS = Path("storage/stg-tom-maya-3d"), Path("storage/stg-tom-maya-trial-dec27")
NINE, TEN = "2023-02-13 09:00:00", "2023-02-13 10:00:00"


def events(client, run, name):
  return client.get(f"/dashboard/run/{run.name}/?agent={name}").json()["sim"]["agent"]["happened"]


def step(event, title):
  return next((s["lines"] for s in event["steps"] if s["title"] == title), None)


class EventTests(SimpleTestCase):
  def log(self, action, target="x", old=None, new=None, reason="", ok=True):
    return {"t": TEN, "action": action, "target": target, "old": old, "new": new, "reason": reason, "ok": ok}

  def test_a_choice_shows_what_was_done_and_a_moment_let_pass_is_left_out(self):
    moments = [{"t": NINE, "action": ["continue", ""], "trace": [{"verb": "continue", "arg": ""}]},
               {"t": NINE, "action": ["go", "Town square"], "trace": [{"verb": "go", "arg": "Town square"}]},
               {"t": TEN, "action": ["continue", ""], "trace": [{"verb": "read", "arg": "people/Maya Okonkwo.md"}, {"verb": "reflect", "arg": "is it worth it?"}, {"verb": "reflect", "arg": "again", "rejected": "twice"}]}]
    go, thought = h._choices(moments)
    self.assertEqual((go["kind"], go["what"]), ("go", "Chose to go to Town square"))
    self.assertEqual((thought["kind"], thought["what"]), ("thought", "Thought: is it worth it?"))
    self.assertEqual([x["text"] for x in step(thought, "Steps")], ["Read notes on Maya Okonkwo", "Is it worth it?"])
    self.assertIn(f"note:{TEN}:1", thought["causes"])

  def test_a_review_shows_points_set_aside_judge_labels_and_a_quoted_trust_answer(self):
    rows = list(enumerate([
      self.log("judge", "points", new={"labels": {"p0": {"topic": "water", "side": "against", "why": "it drains the lake"}}}),
      self.log("heard", "bills", reason="judge: off the point: bills are high", ok=False), self.log("think", new="hm"),
      self.log("heard", "water", new=.2, reason="fair [x0.5: still worked up at Maya Okonkwo]"), self.log("heard", "bills", new=0, reason="dismissed: no proof"),
      self.log("trust", MAYA, .5, .53, "a bit more: she was open [because: I hear you]"), self.log("stance", "datacenter", .2, .1)]))
    event = h._event(_when(TEN), "chat", "Talked", [MAYA])
    h._reviewed(event, rows, {3: {"push": -5}, 5: {"change": "a bit more"}}, {0: "the lake drains"})
    self.assertEqual([(x["text"], x["tag"], x["note"], x["push"]) for x in step(event, "Points heard")], [
      ("Bills are high", "set aside", "Judge: off the point", None), ("The lake drains", "a little", "Fair. Counted ×0.5: still worked up at Maya Okonkwo.", -5),
      ("Bills", "not at all", "No proof", None)])
    self.assertEqual([(x["text"], x["tag"], x["note"]) for x in step(event, "Judge's labels")], [("Water", "against", "It drains the lake")])
    self.assertEqual([(x["text"], x["tag"], x["note"], x["quote"]) for x in step(event, "Trust")], [("In Maya", "a bit more", "She was open", "“I hear you”")])
    self.assertEqual((event["push"], step(event, "Stance")[0]["text"]), (-5, "60 → 55"))

  def test_a_whisper_shows_how_it_reached_them_and_one_they_never_heard_is_left_out(self):
    whisper = {"id": "w", "text": "the plant is sold", "received": {TOM: {"time": NINE}}}
    said = lambda t, who, to: {"time": t, "speakers": [who, to], "mentions": [{"whisper_id": "w", "speaker": who, "quote": "sold!", "how": "says so", "new_hearers": [to]}]}
    mentions = [said(NINE, TOM, MAYA), said(TEN, MAYA, ANA)]
    (heard,) = h._heard_whispers(ANA, [], [whisper], mentions)
    self.assertEqual((heard["what"], heard["at"]), ("Heard from Maya: the plant is sold", _when(TEN)))
    self.assertEqual([x["text"] for x in step(heard, "How it reached them")], ["Whispered to Tom", "Tom told Maya", "Maya told Ana"])
    (first,) = h._heard_whispers(TOM, [], [whisper], mentions)
    self.assertEqual([x["text"] for x in step(first, "Passed it on")], ["With Maya"])
    self.assertEqual(list(h._heard_whispers("Bo", [], [whisper], mentions)), [])


  def test_a_plan_from_memory_splits_into_its_items(self):
    self.assertEqual(h._plan_items("wake up at 7:00 am, 7:00 AM – Wash, 9:00 AM – Work, at home"), ["wake up at 7:00 am", "7:00 AM – Wash", "9:00 AM – Work, at home"])
    self.assertEqual(h._plan_items("rest from 3:00 pm to 4:00 pm – by the lake, sit at 6:00 pm, eat, wash, and go to bed around 10:00 pm"),
                     ["rest from 3:00 pm to 4:00 pm – by the lake", "sit at 6:00 pm", "eat, wash, and go to bed around 10:00 pm"])

  def test_a_schedule_drops_empty_slots_merges_repeats_and_puts_steps_under_their_task(self):
    blocks = h._schedule([["sleeping", 360], ["Sleeping", 60], ["gone", 0], ["wash (soap)", 5], ["wash (rinse)", 10], ["work (alone)", 30]], datetime.datetime(2023, 2, 13))
    self.assertEqual([(b["text"], *(f"{t:%H:%M}" for t in b["span"]), [s["text"] for s in b["steps"]]) for b in blocks],
                     [("Sleeping", "00:00", "07:00", []), ("Wash", "07:00", "07:15", ["Soap", "Rinse"]), ("Work", "07:15", "07:45", [])])


@skipUnless(GOALS.exists(), "needs the saved run stg-tom-maya-trial-dec27")
class MorningGoalsTests(SimpleTestCase):
  def test_each_day_opens_with_its_goals_schedule_and_plan(self):
    first, last = [e for e in events(self.client, GOALS, TOM) if e["kind"] == "day"]
    self.assertEqual([(e["at"], e["what"]) for e in (first, last)], [("February 13, 2023, 06:00:00", "Planned the day: up at 6:00, 2 goals, 7 plans"),
                                                                       ("February 14, 2023, 06:00:00", "Planned the day: up at 6:00, 2 goals, 4 plans")])
    self.assertEqual([[s["title"] for s in e["steps"]] for e in (first, last)], [["Goals", "Where they were", "Plan on waking"], ["Goals", "Schedule", "Plan on waking"]])
    self.assertTrue(step(last, "Goals")[0]["text"].startswith("Call the local councilor"))
    self.assertEqual([x["span"][0][-8:] for x in step(last, "Schedule")[:3]], ["00:00:00", "06:00:00", "07:00:00"])


@skipUnless(REAL.exists(), "needs the saved run stg-tom-maya-3d")
class SavedRunTests(SimpleTestCase):
  def read(self, path):
    return [json.loads(x) for x in (REAL / path).read_text().splitlines()]

  def test_a_day_is_in_order_from_its_plan_to_the_last_chat(self):
    day = [e for e in events(self.client, REAL, TOM) if e["at"].startswith("February 15")]
    self.assertEqual([(e["at"][-8:], e["kind"]) for e in day], [("06:00:00", "day"), ("00:00:00", "night"), ("00:00:00", "thought"), ("08:00:00", "paper"), ("10:18:50", "chat"), ("11:20:00", "chat")])
    self.assertEqual(day[0]["what"], "Planned the day: up at 6:00, 6 plans")
    self.assertEqual([s["title"] for s in day[0]["steps"]], ["Where they were", "Plan on waking"])
    self.assertEqual(day[4]["what"], "Talked with Maya at Seawolf Cafe, 11 lines, 15 min")

  def test_every_chat_keeps_every_turn(self):
    chats = [e for e in events(self.client, REAL, MAYA) if e["kind"] == "chat"]
    self.assertEqual([e["turns"] for e in chats], [c["utterances"] for c in self.read("experiment/conversations.jsonl")])

  def test_every_logged_change_sits_on_one_event_and_the_pushes_add_up(self):
    for name in (TOM, MAYA):
      log, days = self.read(f"minds/{name}/mind_log.jsonl"), events(self.client, REAL, name)
      count = lambda *titles, days=days: sum(len(step(e, t) or ()) for e in days for t in titles)
      self.assertEqual(count("Points heard"), sum(r["action"] == "heard" for r in log))
      self.assertEqual(count("Beliefs"), sum(r["action"] in ("reweigh", "cause") for r in log))
      self.assertAlmostEqual(sum(e["push"] or 0 for e in days), sum(50 * (r["new"] - r["old"]) for r in log if r["action"] == "stance"), places=2)
      for e in days:
        self.assertAlmostEqual(sum(x["push"] or 0 for t in ("Points heard", "Beliefs") for x in step(e, t) or ()), e["push"] or 0, delta=.02)

  def test_changes_sit_on_the_activity_that_caused_them(self):
    by_time = {(e["at"], e["kind"]): e for e in events(self.client, REAL, MAYA)}
    night = by_time["February 14, 2023, 00:00:00", "night"]
    self.assertEqual([(x["text"], x["tag"]) for x in step(night, "Beliefs")], [("Cooling water use is a real cost to manage", "less")])
    self.assertEqual(len(step(night, "Between them")), 2)
    paper = by_time["February 14, 2023, 08:00:00", "paper"]
    self.assertIsNone(paper["push"])
    self.assertEqual({x["at"] for x in step(paper, "What it changed")}, {"February 16, 2023, 00:00:00"})

  def test_a_run_without_a_mind_log_gets_none(self):
    self.assertIsNone(h.happened("base_stony_brook_n8", TOM, {}))
