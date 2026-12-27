import json
from pathlib import Path
from unittest import skipUnless

from django.test import SimpleTestCase

from translator import dashboard
from translator.mind_changes import belief_changes

TOM, MAYA = "Tom Whitaker", "Maya Okonkwo"
REAL = Path("storage/stg-tom-maya-3d")
TALK, NIGHT = "conversation@t1", "reflection:Maya Okonkwo:2023-02-13"
RATES = "Utility rates would go up."
RISE = {"source_role": "other", "source_person": "the local paper", "claim": "bills rise 6%", "line": "asked to raise rates 6%", "topic": "bills"}
JOBS = {"source_role": "other", "source_person": MAYA, "claim": "it brings jobs", "topic": "jobs_tax"}


def row(action, target, old, new, reason="", cause=TALK, ok=True):
  return {"t": "t1", "action": action, "target": target, "old": old, "new": new, "causes": [cause] if cause else [], "ok": ok, "reason": reason}


class BeliefChangeTests(SimpleTestCase):
  def lines(self, *rows, args=({"source_role": "seed", "claim": RATES}, JOBS, RISE)):
    changes = belief_changes(TOM, rows, list(args), ["the plant opens in May"], [{"time": "t1", "speakers": [TOM, MAYA]}])
    return [(c["what"], c["why"]) for c in changes]

  def test_each_kind_of_change_reads_as_a_sentence_with_its_cause(self):
    self.assertEqual(self.lines(
      row("heard", "jobs_tax", None, .2), row("heard", "bills", None, .5), row("heard", "jobs_tax", .2, .1, "heard again, now doubted: w"),
      row("reweigh", RATES, .5, .7, "in print [because: bills rise 6%]"),
      row("reweigh", RATES, .7, .8, "the plant opens in May", NIGHT), row("reweigh", RATES, .8, .7, "I slept on it", NIGHT),
      row("reweigh", "it brings jobs", .1, .2, "it brings jobs (for, from Maya Okonkwo)", NIGHT),
      row("cause", "datacenter -> electric bills", [1, .4], [1, .6], "w [because: it brings jobs]"),
      row("cause", "noise -> property values", [1, .1], [-1, .1], "it would"),
      row("trust", MAYA, .5, .515, "a bit more: open [because: I hear you]"), row("trust", MAYA, .5, .3, "vague"),
      row("trust", MAYA, .3, .31, "[because: 5 days since they last talked]", None)), [
      ("Heard from Maya: jobs and taxes, counts a little", "because Maya said: “it brings jobs”"),
      ("Read in the paper: bills, counts somewhat", "because the paper said: “asked to raise rates 6%”"),
      ("Heard from Maya: jobs and taxes, now counts less", "because Maya said: “it brings jobs”"),
      ("Utility rates would go up: counts more", "because the paper said: “asked to raise rates 6%”"),
      ("Utility rates would go up: counts more", "because the paper said: “the plant opens in May”"),
      ("Utility rates would go up: counts less", "thinking it over at night: “I slept on it”"),
      ("It brings jobs (from Maya): counts more", "because Maya said: “it brings jobs”"),
      ("More datacenter means higher electric bills: more sure", "because Maya said: “it brings jobs”"),
      ("More noise means lower property values: changed their mind", "after talking with Maya, they thought: “it would”"),
      ("Trust in Maya: a bit more", "because Maya said: “I hear you”"),
      ("Trust in Maya: less", "after talking with Maya, they thought: “vague”"),
      ("Trust in Maya: a bit more", "as it had been 5 days since they last talked")])

  def test_what_did_not_take_hold_is_left_out(self):
    self.assertEqual(self.lines(row("heard", "jobs_tax", None, 0, "dismissed: no"), row("heard", "jobs_tax", None, None, "not something they said", ok=False),
                                row("reweigh", RATES, .5, .7, "mismatch", ok=False), row("think", "thoughts", None, "hm"), row("stance", "datacenter", .1, .2),
                                row("reflect_review", "a thought", None, {"changes": []})), [])
    self.assertEqual(self.lines(row("heard", "jobs_tax", None, .1), row("heard", "jobs_tax", .1, .1, "heard again: w"))[1:], [])


@skipUnless(REAL.exists(), "needs the saved run stg-tom-maya-3d")
class SavedRunChangeTests(SimpleTestCase):
  def test_every_change_that_took_hold_sits_at_one_reading_and_quotes_its_cause(self):
    rows = dashboard._mind_rows(REAL.name)
    for name in (TOM, MAYA):
      log = [json.loads(x) for x in (REAL / f"minds/{name}/mind_log.jsonl").read_text().splitlines()]
      held = [r for r in log if r["ok"] and r["action"] in ("heard", "reweigh", "cause", "trust") and (r["old"] or 0) != r["new"]]
      changes = dashboard._mind_changes(REAL.name, name)
      self.assertEqual(list(changes), [r["step"] for r in rows if r["name"] == name])
      self.assertEqual(sum(map(len, changes.values())), len(held))
      self.assertTrue(all("“" in c["why"] for at in changes.values() for c in at))
      refused = [r for r in log if not r["ok"]]
      self.assertEqual((name == MAYA), bool(refused))
      self.assertFalse([c for at in changes.values() for c in at if "not something they said" in c["why"]])

  def test_the_readings_say_what_changed_and_why(self):
    tom = dashboard._mind_changes(REAL.name, TOM)
    self.assertEqual(tom[1074], [{"what": "Heard from Maya: the developer, counts a little",
                                  "why": "because Maya said: “the datacenter could be a game-changer for the whole region”"}])
    self.assertEqual(tom[18139], [])
    paper = dashboard._mind_changes(REAL.name, MAYA)[22680][0]
    self.assertEqual(paper["what"], "It brings high-skill jobs and investment to the region: counts more")
    self.assertTrue(paper["why"].startswith("because the paper said: “the developer says the datacenter would bring about 40 permanent jobs"))

  def test_the_agent_card_gets_them_and_a_run_without_a_mind_log_gets_none(self):
    agent = self.client.get(f"/dashboard/run/{REAL.name}/?agent=Tom Whitaker").json()["sim"]["agent"]
    self.assertEqual(agent["changes"]["1074"], dashboard._mind_changes(REAL.name, TOM)[1074])
    self.assertIsNone(dashboard._mind_changes("base_stony_brook_n8", TOM))
