import json
import math
import os
import re
import tempfile
import unittest
from pathlib import Path

from django.test import RequestFactory, SimpleTestCase

from translator import context, dashboard, mind_layout

TOM, MAYA = "Tom Whitaker", "Maya Okonkwo"
THREE_DAYS = Path(__file__).resolve().parents[1] / "storage/stg-tom-maya-3d"


def call(agent, text, source="step", operation="run_gpt_generate_iterative_chat_utt"):
  return {"kind": "chat", "agent": agent, "source": source, "operation": operation, "simulation_time": "February 13, 2023, 11:00:00",
          "model": "m", "request": {"messages": [{"role": "user", "content": text}]}, "result": {"response": "ok"}}


class ContextTests(SimpleTestCase):
  def setUp(self):
    temp = tempfile.TemporaryDirectory()
    self.addCleanup(temp.cleanup)
    self.addCleanup(os.chdir, os.getcwd())
    os.chdir(temp.name)
    context._calls.clear()
    context._run_minds.cache_clear()
    context._minds_reply.cache_clear()
    self.layers, self.governor = context._mind("layers"), context._mind("governor")
    self.save("run", {TOM: [("water", 1, .4, .3), ("bills", 1, .6, .3)], MAYA: []})

  def save(self, sim, heard):
    Path(f"storage/{sim}/reverie").mkdir(parents=True)
    Path(f"storage/{sim}/experiment").mkdir()
    Path(f"storage/{sim}/reverie/meta.json").write_text(json.dumps({"persona_names": list(heard), "maze_name": "stony_brook"}))
    stances = {}
    for name, points in heard.items():
      p = self.layers.Persona.load(str(context.MIND_DIR / "personas" / name))
      p.arguments += [self.layers.Argument(topic, f"point {i}", side, strength, "other", source_person=MAYA, memory_ids=("talk",), trust=trust)
                      for i, (topic, side, strength, trust) in enumerate(points)]
      p.save(f"storage/{sim}/minds/{name}")
      stances[name] = round(self.governor.Governor(p).stance(), 4)
    Path(f"storage/{sim}/minds/stances.jsonl").write_text(json.dumps({"time": "t", "stance": stances}) + "\n")

  def get(self, view, sim="run", **query):
    r = view(RequestFactory().get("/", query), sim)
    return r.status_code, json.loads(r.content)

  def mind(self, agent=TOM, changes=None, **query):
    return self.get(context.context_mind, agent=agent, **query, **({} if changes is None else {"set": json.dumps(changes)}))

  def saved(self, name=TOM):
    return self.layers.Persona.load(f"storage/run/minds/{name}")

  def test_unchanged_sliders_give_the_stored_stance(self):
    for name in (TOM, MAYA):
      _, d = self.mind(name)
      self.assertEqual(round(d["now"]["stance"], 4), d["recorded"]["stance"])
      self.assertEqual(self.mind(name, d["controls"])[1]["now"], d["now"])

  def test_every_starting_persona_matches_the_simulation(self):
    names = sorted(d.name for d in (context.MIND_DIR / "personas").iterdir() if d.is_dir())
    self.save("all", {n: [] for n in names})
    for name in names:
      _, d = self.get(context.context_mind, "all", agent=name, **{"from": "start"})
      p = self.layers.Persona.load(str(context.MIND_DIR / "personas" / name))
      self.assertEqual(d["now"]["stance"], self.governor.Governor(p).stance())
      self.assertEqual(d["older_weights"], [])

  def test_contributions_add_up_to_the_stance(self):
    engine = context._mind("engine")
    for changes in ({}, {"big_five.O": .9, "trust.3": 1, "reason.0": .1, "values.green": 1, "stakes.water": 1}):
      now = self.mind(changes=changes)[1]["now"]
      total = sum(e["push"] for e in now["evidence"]) + now["expected"]
      self.assertAlmostEqual(engine.stance([], None, extra=total), now["stance"], places=12)

  def test_topic_pushes_add_up_to_the_stance_in_both_formulas(self):
    for name in (TOM, MAYA):
      p = self.layers.Persona.load(f"storage/run/minds/{name}")
      self.assertAlmostEqual(context._stance(context.topic_pushes(p)), self.governor.Governor(p).stance(), places=12)
      self.assertNotAlmostEqual(context._stance(context.topic_pushes(p, "run")), self.governor.Governor(p).stance(), places=3)

  def test_minds_use_the_formula_that_gives_what_the_run_recorded(self):
    d = self.get(context.context_minds)[1]
    self.assertEqual((d["formula"], d["matches"], [a["name"] for a in d["agents"]]), ("today", True, [TOM, MAYA]))
    tom = d["agents"][0]
    self.assertEqual(list(tom["trust"]), [MAYA])
    points = context.stance_points(self.saved())
    self.assertAlmostEqual(math.tanh(sum(x["push"] for x in points) / 2), tom["stance"], places=12)
    self.assertEqual([(x["who"], x["trust"]) for x in points if x["part"] == "heard"], [(MAYA, .3)] * 2)
    self.assertEqual((tom["trust"][MAYA], round(tom["stance"], 4)), (0.5, tom["recorded"]))
    older = {n: round(context._stance(context.topic_pushes(self.layers.Persona.load(f"storage/run/minds/{n}"), "run")), 4) for n in (TOM, MAYA)}
    Path("storage/run/minds/stances.jsonl").write_text(json.dumps({"time": "t", "stance": older}) + "\n")
    d = self.get(context.context_minds)[1]
    self.assertEqual((d["formula"], round(d["agents"][1]["stance"], 4)), ("run", older[MAYA]))
    Path("storage/run/minds/stances.jsonl").write_text(json.dumps({"time": "t", "stance": {TOM: 0.123}}) + "\n")
    self.assertEqual([self.get(context.context_minds)[1][k] for k in ("formula", "matches")], ["today", False])
    self.assertEqual(self.get(context.context_minds, **{"from": "start"})[1]["formula"], "today")

  def log_a_run(self, reviews):
    """Tom's mind after each review, with the log and stances a run writes."""
    g = self.governor.Governor(self.layers.Persona.load(str(context.MIND_DIR / "personas" / TOM)))
    after = []
    for i, (g.now, review) in enumerate(reviews):
      if i == 0:
        g.step_trust(MAYA, {"trust": "much less", "line": "the wells are fine", "why": "w"}, ["the wells are fine"])
      g.self_review(review, [f"talk{i}"], {MAYA: ["the jobs are real", "the wells are fine"]}, grounds={"the paper": (1, None)})
      after.append(context._stance(context.topic_pushes(g.p)))
    self.write_run(g)
    return after

  def write_run(self, g):
    folder = "storage/run/minds/" + TOM
    g.p.save(folder)
    Path(f"{folder}/mind_log.jsonl").write_text("".join(json.dumps(e) + "\n" for e in g.log))
    Path("storage/run/minds/stances.jsonl").write_text(json.dumps({"time": g.now, "stance": {TOM: round(g.stance(), 4)}}) + "\n")

  JOBS = {"speaker": MAYA, "claim": "real jobs", "line": "the jobs are real", "topic": "jobs_tax", "side": "for", "convinced": .3, "why": "w"}
  REVIEWS = [
    ("February 13, 2023, 10:00:00", {"heard": [JOBS, JOBS | {"claim": "no harm", "convinced": 0}],
      "causes": [{"from": "datacenter", "to": "tax revenue", "step": "more", "because": "real jobs", "why": "w"}]}),
    ("2023-02-14 00:00:00", {"my_reasons": [{"number": 1, "step": "less", "because": "the paper", "why": "w"}]}),
    ("February 14, 2023, 11:00:00", {"heard": [JOBS | {"adds": "new evidence", "convinced": .6},
      JOBS | {"claim": "wells are safe", "line": "the wells are fine", "topic": "water", "convinced": .2}]})]

  def tom_at(self, at):
    d = self.get(context.context_minds, at=at)[1]
    return d, d["agents"][0]

  def test_a_mind_is_rebuilt_at_any_time_from_its_log(self):
    after = self.log_a_run(self.REVIEWS)
    end = self.get(context.context_minds)[1]
    first = self.get(context.context_minds, **{"from": "start"})[1]["agents"][0]
    self.assertEqual((end["agents"][0]["at"], end["agents"][0]["stance"]), (None, after[-1]))
    self.assertEqual([self.tom_at(x)[1]["stance"] for x in ("start", "February 13, 2023, 09:59:59")], [first["stance"]] * 2)
    self.assertEqual(self.tom_at("start")[1]["at"], "start")
    self.assertEqual([self.tom_at(when)[1]["stance"] for when, _ in self.REVIEWS], after)
    self.assertEqual(len({first["stance"], *after}), 4)
    self.assertEqual(self.tom_at("February 13, 2023, 10:00:00")[1]["at"], "February 13, 2023, 10:00:00")
    self.assertEqual(self.get(context.context_minds, at="noon")[0], 400)

  def test_the_map_at_an_earlier_time_keeps_its_places_and_scale(self):
    self.log_a_run(self.REVIEWS)
    self.assertEqual([context._when(t) for t in self.tom_at("start")[1]["times"]], [context._when(when) for when, _ in self.REVIEWS])
    maps = [self.get(context.context_mind, agent=TOM, formula="today", **({"at": when} if when else {}))[1]
            for when in ("start", *(when for when, _ in self.REVIEWS), None)]
    self.assertEqual(maps[-2]["dots"], maps[-1]["dots"])
    self.assertLess(len(maps[0]["dots"]), len(maps[-1]["dots"]))
    for when, d in zip(("start", *(when for when, _ in self.REVIEWS)), maps):
      self.assertEqual(d["stance"], self.tom_at(when)[1]["stance"])
      self.assertEqual(d["peaks"], maps[-1]["peaks"])
      peaks = {x["id"]: x for x in d["peaks"]}
      for x in d["dots"]:
        self.assertEqual(x["at"], peaks[x["id"]]["at"])
        self.assertLessEqual(x["swing"], peaks[x["id"]]["swing"])
    self.assertEqual(self.get(context.context_mind, agent=TOM, at="noon")[0], 400)

  def test_a_log_that_does_not_give_the_saved_mind_shows_the_end(self):
    self.log_a_run(self.REVIEWS)
    log = Path(f"storage/run/minds/{TOM}/mind_log.jsonl")
    log.write_text("".join(x + "\n" for x in log.read_text().splitlines() if '"reweigh"' not in x))
    d, tom = self.tom_at("February 13, 2023, 10:00:00")
    self.assertEqual((tom["at"], tom["stance"]), (None, self.get(context.context_minds)[1]["agents"][0]["stance"]))
    self.assertIsNone(d["agents"][1]["at"])

  def test_the_saved_mind_settles_which_of_two_same_points_was_reweighed(self):
    g, after = self.governor.Governor(self.layers.Persona.load(str(context.MIND_DIR / "personas" / TOM))), []
    g.now = "February 13, 2023, 10:00:00"
    for topic in ("bills", "water"):
      g.p.arguments.append(self.layers.Argument(topic, "higher bills", -1, .3, "other", source_person=MAYA, memory_ids=("talk0",), t=g.now, trust=.5))
      g._log("heard", "L3", topic, None, .3, ["talk0"], reason="w")
    after.append(context._stance(context.topic_pushes(g.p)))
    g.now = "February 13, 2023, 11:00:00"
    g.self_review({"my_reasons": [{"number": len(g.p.arguments), "step": "less", "because": "p", "why": "w"}]}, ["talk1"], grounds={"p": (1, None)})
    after.append(context._stance(context.topic_pushes(g.p)))
    self.write_run(g)
    for when, stance in zip(("February 13, 2023, 10:00:00", "February 13, 2023, 11:00:00"), after):
      _, tom = self.tom_at(when)
      self.assertEqual((tom["at"], tom["stance"]), (when, stance))

  @unittest.skipUnless(THREE_DAYS.exists(), "the 3-day run is only on some machines")
  def test_replaying_the_three_day_run_gives_its_saved_minds(self):
    load, gaps = self.layers.Persona.load, 0
    for name in (TOM, MAYA):
      folder = THREE_DAYS / "minds" / name
      end, rows = load(str(folder)), [json.loads(x) for x in (folder / "mind_log.jsonl").read_text().splitlines()]
      steps = context.mind_steps(load(str(context.MIND_DIR / "personas" / name)), end, rows)
      for formula in context.FORMULAS:
        got, saved = context.topic_pushes(steps[-1][1], formula), context.topic_pushes(end, formula)
        for topic, parts in saved.items():
          for part, push in parts.items():
            self.assertAlmostEqual(got[topic][part], push, delta=1e-9)
      at = lambda when, steps=steps: next(p for t, p in reversed(steps) if t <= when)
      for row in rows:
        if row["action"] == "stance":
          self.assertAlmostEqual(context._stance(context.topic_pushes(at(context._when(row["t"])), "run")), row["new"], delta=1e-4)
          gaps += 1
    self.assertEqual(gaps, 14)

  def test_the_pushes_add_up_and_match_the_agents_page(self):
    for name in (TOM, MAYA):
      page = self.mind(name)[1]["now"]
      for formula in context.FORMULAS:
        flow, points = self.mind(name, formula=formula)[1], context.stance_points(self.saved(name), formula)
        self.assertAlmostEqual(math.tanh(sum(x["push"] for x in points) / 2), flow["stance"], places=12)
        if formula == "today":
          self.assertAlmostEqual(flow["stance"], page["stance"], places=12)
    start = next(a for a in self.get(context.context_minds)[1]["agents"] if a["name"] == TOM)
    same = self.mind(formula="today")[1]
    self.assertEqual({k: start[k] for k in start if k in same}, {k: same[k] for k in same if k in start})

  def test_the_map_ignores_changes_and_says_who_said_each_point_and_when(self):
    p = self.saved()
    p.arguments[3] = context.replace(p.arguments[3], t="February 13, 2023, 11:00:00")
    p.save(f"storage/run/minds/{TOM}")
    dots = self.dots()
    self.assertEqual([(dots[k]["who"], dots[k]["t"]) for k in ("reason.0", "reason.3")], [(None, None), (MAYA, "February 13, 2023, 11:00:00")])
    self.assertEqual(self.mind(changes={"reason.0": 0}, formula="today"), self.mind(formula="today"))

  def dots(self, name=TOM, formula="today"):
    return {x["id"]: x for x in self.mind(name, formula=formula)[1]["dots"]}

  def test_the_map_is_the_same_every_time_and_its_pushes_add_up(self):
    for formula in context.FORMULAS:
      for name in (TOM, MAYA):
        dots = self.dots(name, formula)
        self.assertEqual(dots, self.dots(name, formula))
        topics = {k[6:]: x["push"] for k, x in dots.items() if k.startswith("topic.")}
        self.assertAlmostEqual(dots["stance"]["push"], sum(topics.values()), places=12)
        self.assertAlmostEqual(math.tanh(dots["stance"]["push"] / 2), dots["stance"]["value"], places=12)
        for t, push in topics.items():
          self.assertAlmostEqual(push, sum(x["push"] for k, x in dots.items() if k.startswith(("reason.", "effect.")) and x["topic"] == t), places=12)
          self.assertEqual(dots[f"stakes.{t}"]["push"], push)
        self.assertFalse([k for k in dots if k.startswith("values.")])
        self.assertAlmostEqual(dots["big_five.O"]["push"], dots["anchoring"]["push"] + dots["uptake"]["push"], places=12)

  def test_shared_parts_sit_in_the_same_place_for_everyone(self):
    at = lambda dots: {k: x["at"] for k, x in dots.items() if not k.startswith("reason.")}
    tom, run = at(self.dots()), at(self.dots(formula="run"))
    self.assertEqual(len(tom), 29)
    self.assertEqual(tom, at(self.dots(MAYA)))
    self.assertEqual(run, {k: tom[k] for k in run})
    causal = context._mind("causal")
    before = mind_layout.shared_places(causal)
    mind_layout.shared_places.cache_clear()
    self.assertEqual(mind_layout.shared_places(causal), before)

  def test_no_two_parts_share_a_place(self):
    topics = [t for t in context._mind("layers").TOPICS for _ in range(4)]
    at = list(mind_layout.places(context._mind("causal"), {f"reason.{i}": t for i, t in enumerate(topics)}).values())
    self.assertTrue(all(0 <= v <= 1 for xy in at for v in xy))
    self.assertGreater(min(math.dist(a, b) for i, a in enumerate(at) for b in at[:i]), .04)

  def test_reasons_follow_care_only_in_todays_formula(self):
    for formula in context.FORMULAS:
      feeds = self.mind(formula=formula)[1]["feeds"]
      self.assertEqual(any(a.startswith("stakes.") and b.startswith("reason.") for a, b in feeds), formula == "today")

  def test_dot_sizes_are_how_far_each_part_moves_the_stance(self):
    for formula in context.FORMULAS:
      for name in (TOM, MAYA):
        dots, p = self.dots(name, formula=formula), context._mind("layers").Persona.load(f"storage/run/minds/{name}")
        self.assertEqual({k for k in dots if k.partition(".")[0] not in ("topic", "stakes", "effect", "reason")},
                         {"big_five.O", "anchoring", "uptake", "trust", "stance"})
        self.assertTrue(all(0 <= x["swing"] < 2 for x in dots.values()))
        stance = dots["stance"]["value"]
        for key in [k for k in context._controls(p) if k in dots]:
          tried = [context._stance(context.topic_pushes(context.changed_persona(p, {key: x / 4}), formula)) for x in range(5)] + [stance]
          self.assertAlmostEqual(dots[key]["swing"], max(tried) - min(tried), places=3, msg=f"{formula} {name} {key}")
    self.assertEqual(self.dots()["effect.local control"]["swing"], 0)
    silent = context.changed_persona(self.saved(), {"reason.3": 0, "reason.4": 0})
    self.assertEqual({x["id"]: x["swing"] for x in context.mind_dots(silent, "today")["dots"]}["trust"], 0)

  def test_dot_pushes_match_the_points_and_topics_care_is_the_minds_own(self):
    now, p = self.mind(formula="today")[1], context._mind("layers").Persona.load(f"storage/run/minds/{TOM}")
    dots = {x["id"]: x for x in now["dots"]}
    self.assertAlmostEqual(math.tanh(sum(x["push"] for k, x in dots.items() if k.startswith(("reason.", "effect."))) / 2), now["stance"], places=5)
    for topic, value in p.weights.stakes_weight.items():
      self.assertEqual(dots[f"stakes.{topic}"]["value"], value)
    impact = context._mind("causal").expected_impact(p.causal, p.weights.stakes_weight)
    self.assertEqual({n: round(c, 4) for n, c in context._cares(p, "today")[1].items()}, {n: c for n, (_, c, _) in impact.items()})

  def test_values_count_only_in_the_formula_of_older_runs(self):
    changes = {k: 1 for k in self.mind()[1]["controls"] if k.startswith("values.")}
    self.assertEqual(self.mind(changes=changes)[1]["now"], self.mind(changes={})[1]["now"])
    stance = lambda formula, changes: context.mind_sum(context.changed_persona(self.saved(), changes), formula)["stance"]
    self.assertEqual(stance("today", changes), stance("today", {}))
    self.assertNotEqual(stance("run", changes), stance("run", {}))

  def test_each_point_names_the_numbers_that_move_it(self):
    p = self.saved()
    points, controls = context.stance_points(p), context._controls(p)
    self.assertEqual([x["keys"] for x in points if x["part"] == "heard"], [["reason.3", "trust.3"], ["reason.4", "trust.3"]])
    for i, point in enumerate(points):
      for key in point["keys"]:
        after = context.stance_points(context.changed_persona(p, {key: 0 if controls[key] else 1}))
        self.assertNotEqual(after[i]["push"], point["push"], (point["text"], key))

  def test_the_stance_chart_gets_every_saved_mind_stance(self):
    rows = [{"time": "t", "stance": {TOM: -.5}, "reading": {}}, {"time": "u", "stance": {TOM: -.4}}]
    Path("storage/run/minds/stances.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    self.assertEqual(dashboard._mind_stances("run"), [{"time": "t", "stance": {TOM: -.5}}, {"time": "u", "stance": {TOM: -.4}}])
    self.assertEqual(dashboard._mind_stances("none"), [])

  def test_points_from_one_talk_count_once(self):
    self.assertEqual([e["members"] for e in self.mind()[1]["now"]["evidence"]], [[0], [1], [2], [3, 4]])

  def test_files_from_data_follow_the_sliders(self):
    folder = context._mind("folder")
    p = self.layers.Persona.load(f"storage/run/minds/{TOM}")
    _, d = self.mind()
    self.assertEqual(d["written"], folder.render(self.governor.Governor(p)))
    self.assertIn(folder.BIG_FIVE["E"][1], self.mind(changes={"big_five.E": 1})[1]["written"]["me.md"])
    top = self.mind(changes={"values.power": 1, "values.honesty": 0})[1]["written"]["me.md"]
    self.assertIn(f"most: {folder.VALUE_WORDS.get('power', 'power')}", top)
    flipped = self.mind(changes={"reason.0": 0, "reason.1": 0, "reason.2": 1, **{k: 0 for k in d["controls"] if k.startswith("cause.")}})[1]
    self.assertIn(f"I am {folder._lean(flipped['now']['stance'])}.", flipped["written"]["beliefs.md"])
    self.assertNotIn(f"I am {folder._lean(d['now']['stance'])}.", flipped["written"]["beliefs.md"])
    self.assertIn("(against, 0.00)", flipped["written"]["beliefs.md"])
    self.assertEqual(self.mind(changes={})[1]["written"], {})

  def test_certainty_of_a_cause_changes_the_stance_as_the_simulation_would(self):
    p = self.layers.Persona.load(f"storage/run/minds/{TOM}")
    _, d = self.mind()
    self.assertEqual(sum(k.startswith("cause.") for k in d["controls"]), len(p.causal.links))
    self.assertTrue(d["moves"]["cause.0"])
    list(p.causal.links.values())[0].confidence = 1.0
    changed = self.mind(changes={"cause.0": 1})[1]
    self.assertEqual(changed["now"]["stance"], self.governor.Governor(p).stance())
    self.assertNotEqual(changed["now"]["stance"], d["now"]["stance"])
    self.assertIn("(sure 1.00)", changed["written"]["causes.md"])

  def test_trust_today_is_not_the_trust_that_counted(self):
    path = f"people/{MAYA}.md"
    before, after = self.mind()[1], self.mind(changes={"trust.3": 1})[1]
    self.assertIn("How much I trust them: 0.50 (somewhat)", before["written"][path])
    page = Path(context.__file__).parent.parent.joinpath("templates/dashboard/dashboard.html").read_text()
    self.assertIn(r"/^How much I trust them: [\d.]+/.test", page)
    self.assertEqual(before["controls"]["trust.3"], .3)
    self.assertNotIn(path, after["written"])
    self.assertNotEqual(before["now"]["stance"], after["now"]["stance"])

  def test_notes_are_read_only_from_their_own_folder(self):
    notes = Path(f"storage/run/minds/{TOM}/notes")
    (notes / "diary").mkdir(parents=True)
    (notes / "diary/02-14.md").write_text("# 02-14\n- <b>hi</b>\n")
    Path("secret.md").write_text("secret")
    os.symlink(Path("secret.md").resolve(), notes / "link.md")
    self.assertIn("diary/02-14.md", self.mind()[1]["files"])
    self.assertEqual(self.mind(file="diary/02-14.md")[1], {"text": "# 02-14\n- <b>hi</b>\n"})
    for bad in ("../identity.json", "../../../../../secret.md", str(Path("secret.md").resolve()), "link.md", "diary", "gone.md", "", "a\0b"):
      status, d = self.mind(file=bad)
      self.assertEqual((status, "text" in d), (404, False), bad)
    start = {"from": "start"}
    self.assertEqual(self.mind(**start)[1]["files"], [])
    self.assertIn("beliefs.md", self.mind(**start)[1]["written"])
    self.assertEqual(self.mind(file="diary/02-14.md", **start)[0], 404)

  def test_linked_memory_is_read_without_unused_links(self):
    rows = [{"node": "a", "kind": "memory", "text": "hi", "used": 3}, {"node": "b", "kind": "person", "text": "Maya"},
            {"link": ["a", "b", "about"], "w": 1.0}, {"link": ["a", "b", "in"], "w": 0.0}]
    Path(f"storage/run/minds/{TOM}/graph.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    self.assertEqual(self.mind(graph="1")[1], {"nodes": {"a": {"kind": "memory", "text": "hi"}, "b": {"kind": "person", "text": "Maya"}},
                                               "links": [["a", "b", "about", 1.0]]})
    self.assertEqual(self.mind(graph="1", **{"from": "start"})[1], {"nodes": {}, "links": []})

  def test_what_moves_the_stance_is_measured(self):
    moves = self.mind()[1]["moves"]
    self.assertEqual([k for k in moves if k.startswith("big_five") and moves[k]], ["big_five.O"])
    self.assertEqual({k for k in moves if k.startswith("weights") and moves[k]}, {"weights.anchoring", "weights.uptake"})
    self.assertTrue(moves["trust.3"])
    self.assertFalse(self.mind(**{"from": "start"})[1]["moves"]["weights.uptake"])

  def test_weights_of_an_older_run_only_move_when_their_input_does(self):
    folder = f"storage/run/minds/{TOM}"
    p = self.layers.Persona.load(folder)
    p.weights.uptake = .9
    p.save(folder)
    _, d = self.mind()
    self.assertEqual(d["older_weights"], ["uptake"])
    self.assertEqual(self.mind(changes={"big_five.N": .9})[1]["now"]["stance"], d["now"]["stance"])
    self.assertEqual(self.mind(changes={"big_five.O": .6})[1]["now"]["weights"]["uptake"], .25)

  def test_a_run_without_priors_keeps_the_trust_rule_it_ran_on(self):
    now = self.mind()[1]["now"]
    p = self.layers.Persona.load(f"storage/run/minds/{TOM}")
    points = 1 - (1 - .4 * now["care"]["water"]) * (1 - .6 * now["care"]["bills"])
    self.assertAlmostEqual(now["evidence"][-1]["push"], math.log1p(.3 * points * p.weights.uptake), places=12)

  def test_a_run_with_seeded_priors_is_rebuilt_and_explained(self):
    first = str(context.MIND_DIR / "personas" / TOM)
    seeded = lambda: context._mind("priors").seeded(self.layers.Persona.load(first), {"persona_strength": 1, "draw_seed": 4})
    g = self.governor.Governor(seeded(), "February 13, 2023, 10:00:00")
    g.step_trust(MAYA, {"trust": "a bit more", "line": "brought some soup", "why": "w"}, ["I brought some soup"])
    g.self_review(self.REVIEWS[0][1], ["talk0"], {MAYA: ["the jobs are real"]})
    self.write_run(g)
    start, end = self.tom_at("start")[1], self.get(context.context_minds)[1]["agents"][0]
    trust = seeded().relations.people[MAYA]["trust"]
    self.assertEqual((start["at"], start["trust"][MAYA], end["trust"][MAYA]), ("start", trust, round(trust + .015, 4)))
    d = self.mind()[1]
    self.assertEqual((d["older_weights"], d["prior"]["draw_seed"]), ([], 4))
    self.assertNotIn("anchoring", self.dots())
    self.assertNotIn("anchoring", {end for link in self.mind(formula="today")[1]["feeds"] for end in link})

  def test_a_run_is_rebuilt_from_its_own_persona_files(self):
    prior, kept = {"persona_strength": 1, "draw_seed": 4}, Path("storage/run/start_minds")
    for name, sent in ((TOM, .15), (MAYA, .9)):
      p = self.layers.Persona.load(str(context.MIND_DIR / "personas" / name))
      p.arguments[0].strength, p.disposition.big_five["A"] = sent, sent
      p.save(str(kept / name))
    g = self.governor.Governor(context._mind("priors").seeded(self.layers.Persona.load(str(kept / TOM)), prior, str(kept.resolve())), "February 13, 2023, 10:00:00")
    first = (g.stance(), dict(g.p.relations.people[MAYA]))
    g.self_review(self.REVIEWS[0][1], ["talk0"], {MAYA: ["the jobs are real"]})
    self.write_run(g)
    start = self.tom_at("start")[1]
    self.assertEqual((start["at"], round(start["stance"], 12), start["trust"][MAYA]), ("start", round(first[0], 12), first[1]["trust"]))
    self.assertEqual(self.mind(**{"from": "start"})[1]["controls"]["reason.0"], .15)

  def test_inputs_are_checked_and_held_in_range(self):
    self.assertEqual(self.mind(changes={"big_five.O": 7})[1]["changes"], {"big_five.O": 1.0})
    for bad in ({"big_five.X": .5}, {"reason.99": .5}, {"big_five.O": "1"}, {"big_five.O": True}, {"big_five.O": float("nan")},
                {"big_five.O": 10 ** 400}, [1]):
      self.assertEqual(self.mind(changes=bad)[0], 400, bad)
    self.assertEqual(self.get(context.context_mind, agent=TOM, set="{")[0], 400)
    self.assertEqual(self.mind("../../etc")[0], 404)

  def test_a_run_without_minds_says_so(self):
    os.rename("storage/run/minds", "storage/run/gone")
    status, d = self.mind()
    self.assertEqual((status, d["has"]), (404, {"run": False, "start": True}))
    self.assertEqual(self.get(context.context_minds)[0], 404)
    self.assertEqual(self.get(context.context_prompts)[0], 404)
    self.assertEqual(self.get(context.context_town)[1]["news"], [])

  def test_talk_prompts_go_to_the_speaker_and_new_ones_are_picked_up(self):
    turn = f"PART 1. \nHere is a brief description of {MAYA}.\nName: {MAYA}\n\nPART 2. \nPast Context: \nHello: there."
    rows = [call(TOM, turn), call(TOM, turn, source="desk"), call(TOM, f"You are {MAYA}.\nIn your own words: x\n"),
            {**call(TOM, "x"), "kind": "embedding"}, call(None, "judge", "whisper_trace", "run_gpt_prompt_whisper_mention")]
    path = Path("storage/run/experiment/llm_calls.jsonl")
    path.write_text("".join(json.dumps(r) + "\n" for r in rows) + '{"kind": "chat", "half')
    kinds = lambda who: {k["kind"]: k["n"] for k in self.get(context.context_prompts, agent=who)[1]["kinds"]}
    self.assertEqual((kinds(MAYA), kinds(TOM)), ({"look": 1, "turn": 2}, {}))
    with open(path, "a") as f:
      f.write('"}\n' + json.dumps(call(TOM, "a review", "mind_review", "mind_review")) + "\n")
    self.assertEqual(kinds(TOM), {"review": 1})
    self.assertEqual(self.get(context.context_prompts, agent=TOM)[1]["agents"], {MAYA: 3, TOM: 1})
    at = self.get(context.context_prompts, agent=MAYA, kind="turn")[1]["calls"][0]["at"]
    d = self.get(context.context_prompts, at=at)[1]
    self.assertEqual("".join(s["title"] + s["text"] for s in d["sections"]), turn)
    self.assertEqual((d["agent"], d["answer"]), (MAYA, "ok"))
    self.assertEqual(self.get(context.context_prompts, at="7")[0], 404)

  def test_desk_prompts_are_told_apart(self):
    page = "You are Tom. It is 9:00 AM.\nYou see: no one.\n{}\n\nChoose what to do next. When"
    for text, kind in ((page.format("A new day is starting."), "morning"), (page.format("You have some free time (x)."), "free"),
                       (page.format("Maya is right here with you now."), "meet"), ("Tonight you thought this over about Maya:", "ledger"),
                       ("Monday is over. What happened today with Maya that you didn't expect?", "reflect"), ("These memories of yours seem to go together:", "topics")):
      self.assertEqual(context.prompt_kind("desk", "desk", text), kind)

  def test_every_prompt_is_read_from_the_code_and_needs_no_run(self):
    prompts = {k: "".join(s["title"] + s["text"] for p in v for s in p["sections"])
               for k, v in json.loads(context.context_loops(RequestFactory().get("/")).content).items() if v}
    self.assertEqual(set(prompts), set(context.KINDS))
    self.assertFalse([k for k, text in prompts.items() if re.search(r"!<INPUT|\{\w+\}|<types|<function|0000-00", text) and k not in ("action_sector", "action_arena")])
    self.assertFalse([k for k, text in prompts.items() if "!<INPUT" in text or "⟦" not in text])
    asked_as = {"turn": "run_gpt_generate_iterative_chat_utt", "closing": "run_gpt_generate_iterative_chat_utt", "point_judge": "point_judge", "thought_judge": "point_judge",
                "review": "mind_review", "review_points": "mind_review", "review_trust": "mind_review", "news_facts": "mind_review"}
    for kind in (*asked_as, "meet", "goals", "morning", "free", "think_over", "reflect", "ledger", "conceded", "topics"):
      source, operation = "step", asked_as.get(kind, "desk")
      self.assertEqual(context.prompt_kind(source, operation, prompts[kind]), kind)

  def test_the_page_shows_the_prompts_a_run_sends(self):
    prompts = {k: v[0]["sections"] for k, v in json.loads(context.context_loops(RequestFactory().get("/")).content).items()}
    text = {k: "".join(s["title"] + s["text"] for s in v) for k, v in prompts.items()}
    for kind in ("meet", "turn", "look", "closing", "review_points", "review", "review_trust", "reflect", "ledger", "think_over", "goals", "morning", "free"):
      self.assertIn("who they are, in their own words", text[kind], kind)
    self.assertIn("## Your turn", text["turn"])
    self.assertIn("this is your last line", text["closing"])
    self.assertIn("- a lot: you accept it and it matters to you", text["review"])
    self.assertIn("- water: the aquifer", text["point_judge"])

  def test_every_prompt_has_one_place_on_the_loops_page(self):
    page = Path(context.__file__).parent.parent.joinpath("templates/dashboard/dashboard.html").read_text()
    loops = re.search(r"^const CTX_LOOPS = .*?\]\]}};$", page, re.M | re.S)[0]
    steps = re.findall(r'^    \["[^"]+", "[^"]+", "(\w+)"', loops, re.M)
    self.assertEqual(sorted(steps), sorted(context.KINDS))
