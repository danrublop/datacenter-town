from django.test import SimpleTestCase

from translator.mind_changes import belief_changes

TOM, MAYA = "Tom Whitaker", "Maya Okonkwo"
TALK, NIGHT = "conversation@t1", "reflection:Maya Okonkwo:2023-02-13"
RATES = "Utility rates would go up."
RISE = {"source_role": "other", "source_person": "the local paper", "claim": "bills rise 6%", "line": "asked to raise rates 6%", "topic": "bills"}
JOBS = {"source_role": "other", "source_person": MAYA, "claim": "it brings jobs", "topic": "jobs_tax"}


def row(action, target, old, new, reason="", cause=TALK, ok=True):
  return {"t": "t1", "action": action, "target": target, "old": old, "new": new, "causes": [cause] if cause else [], "ok": ok, "reason": reason}


class BeliefChangeTests(SimpleTestCase):
  def changes(self, *rows, pushes=None):
    return belief_changes(TOM, rows, [{"source_role": "seed", "claim": RATES}, JOBS, RISE], ["the plant opens in May"], [{"time": "t1", "speakers": [TOM, MAYA]}], pushes)

  def lines(self, *rows):
    return [(c["full"], c["cause"]["lead"] + (f": “{c['cause']['quote']}”" if c["cause"]["quote"] else "")) for c in self.changes(*rows)]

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
      ("Heard from Maya: jobs and taxes, counts a little", "Maya said: “it brings jobs”"),
      ("Read in the paper: bills, counts somewhat", "The paper said: “asked to raise rates 6%”"),
      ("Heard from Maya: jobs and taxes, now counts less", "Maya said: “it brings jobs”"),
      ("Utility rates would go up: counts more", "The paper said: “asked to raise rates 6%”"),
      ("Utility rates would go up: counts more", "The paper said: “the plant opens in May”"),
      ("Utility rates would go up: counts less", "Thinking it over at night: “I slept on it”"),
      ("It brings jobs (from Maya): counts more", "Maya said: “it brings jobs”"),
      ("More datacenter means higher electric bills: more sure", "Maya said: “it brings jobs”"),
      ("More noise means lower property values: changed their mind", "After talking with Maya: “it would”"),
      ("Trust in Maya: a bit more", "Maya said: “I hear you”"),
      ("Trust in Maya: less", "After talking with Maya: “vague”"),
      ("Trust in Maya: a bit more", "5 days since they last talked")])

  def test_a_row_is_short_and_says_which_way_it_went(self):
    rows = self.changes(row("heard", "jobs_tax", None, .2), row("heard", "jobs_tax", .2, .1), row("reweigh", "it brings jobs", .1, .2), row("reweigh", RATES, .5, .7),
                        row("cause", "noise -> property values", None, [-1, .1]), row("cause", "noise -> property values", [-1, .1], [1, .1]),
                        row("cause", "noise -> property values", [1, .3], [1, .1]), row("trust", MAYA, .5, .515, "a bit more: open"))
    self.assertEqual([(c["belief"], c["source"], c["change"], c["action"] == "trust") for c in rows], [
      ("Jobs and taxes", "from Maya", "new", False), ("Jobs and taxes", "from Maya", "less", False), ("It brings jobs", "from Maya", "more", False),
      ("Utility rates would go up", "", "more", False), ("More noise means lower property values", "", "new", False),
      ("More noise means higher property values", "", "changed", False), ("More noise means higher property values", "", "less sure", False), ("Maya", "", "a bit more", True)])

  def test_a_change_the_paper_caused_names_its_item(self):
    rows = self.changes(row("reweigh", RATES, .6, .7, "w [because: the plant opens]"), row("reweigh", RATES, .7, .8, "w [because: it brings jobs]"))
    self.assertEqual([c["cause"]["paper"] for c in rows], ["the plant opens in May", None])

  def test_each_change_gets_the_push_of_its_own_place_in_the_log(self):
    rows = [row("think", "thoughts", None, "hm"), row("reweigh", RATES, .5, .7), row("trust", MAYA, .5, .3)]
    self.assertEqual([c["push"] for c in self.changes(*rows, pushes={1: -1.5, 2: 0})], [-1.5, 0])
    self.assertEqual([c["push"] for c in self.changes(*rows)], [None, None])

  def test_what_did_not_take_hold_is_left_out(self):
    self.assertEqual(self.lines(row("heard", "jobs_tax", None, 0, "dismissed: no"), row("heard", "jobs_tax", None, None, "not something they said", ok=False),
                                row("reweigh", RATES, .5, .7, "mismatch", ok=False), row("think", "thoughts", None, "hm"), row("stance", "datacenter", .1, .2),
                                row("reflect_review", "a thought", None, {"changes": []})), [])
    self.assertEqual(self.lines(row("heard", "jobs_tax", None, .1), row("heard", "jobs_tax", .1, .1, "heard again: w"))[1:], [])
