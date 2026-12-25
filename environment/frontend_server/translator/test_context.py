import json
import math
import os
import re
import tempfile
from pathlib import Path

from django.test import RequestFactory, SimpleTestCase

from translator import context

TOM, MAYA = "Tom Whitaker", "Maya Okonkwo"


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

  def test_the_map_lays_out_reasons_and_their_memories(self):
    import numpy as np
    folder = Path(f"storage/run/minds/{TOM}")
    claims = [a.claim for a in self.layers.Persona.load(str(folder)).arguments]
    ids = [f"reason:{c.strip().lower()}" for c in claims]
    rows = [{"node": i, "kind": "reason", "text": c} for i, c in zip(ids, claims)]
    rows += [{"node": "m1", "kind": "memory", "text": "the noise again", "importance": 7}, {"node": "m2", "kind": "memory", "text": "a quiet day", "importance": 2},
             {"link": ["m1", ids[0], "bears_on"], "w": 0.8}, {"link": ["m2", ids[0], "similar"], "w": 0.9}]
    (folder / "graph.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    d = self.get(context.context_mindmap, agent=TOM)[1]
    self.assertEqual((d["by"], [m["id"] for m in d["memories"]], d["links"]), ("links", ["m1", "m2"], [["m1", ids[0], 0.8]]))
    self.assertAlmostEqual(sum(r["push"] for r in d["reasons"]), sum(x["push"] for x in context.stance_points(self.layers.Persona.load(str(folder))) if x["part"] != "causes"))
    near, lone = d["memories"][0]["xy"], d["memories"][1]["xy"]
    self.assertLess(math.dist(near, d["reasons"][0]["xy"]), math.dist(lone, d["reasons"][0]["xy"]))
    vecs = np.eye(len(ids) + 2, 8)
    np.savez(folder / "graph_vecs.npz", ids768=np.array([*ids, "m1", "m2"]), vecs768=vecs)
    d = self.get(context.context_mindmap, agent=TOM)[1]
    self.assertEqual(d["by"], "meaning")
    self.assertTrue(all(-1 <= v <= 1 for x in d["reasons"] + d["memories"] for v in x["xy"]))
    self.assertEqual(self.get(context.context_mindmap, agent="Nobody")[0], 404)

  def test_minds_use_the_formula_that_gives_what_the_run_recorded(self):
    d = self.get(context.context_minds)[1]
    self.assertEqual((d["formula"], d["matches"], [a["name"] for a in d["agents"]]), ("today", True, [TOM, MAYA]))
    tom = d["agents"][0]
    self.assertEqual(list(tom["trust"]), [MAYA])
    self.assertAlmostEqual(sum(x["push"] for x in tom["points"]), sum(sum(x.values()) for x in tom["pushes"].values()), places=12)
    self.assertEqual([(x["who"], x["trust"]) for x in tom["points"] if x["part"] == "heard"], [(MAYA, .3)] * 2)
    self.assertEqual((tom["trust"][MAYA], set(tom["care"]), round(tom["stance"], 4)), (0.5, set(tom["pushes"]), tom["recorded"]))
    older = {n: round(context._stance(context.topic_pushes(self.layers.Persona.load(f"storage/run/minds/{n}"), "run")), 4) for n in (TOM, MAYA)}
    Path("storage/run/minds/stances.jsonl").write_text(json.dumps({"time": "t", "stance": older}) + "\n")
    d = self.get(context.context_minds)[1]
    self.assertEqual((d["formula"], round(d["agents"][1]["stance"], 4)), ("run", older[MAYA]))
    Path("storage/run/minds/stances.jsonl").write_text(json.dumps({"time": "t", "stance": {TOM: 0.123}}) + "\n")
    self.assertEqual([self.get(context.context_minds)[1][k] for k in ("formula", "matches")], ["today", False])
    self.assertEqual(self.get(context.context_minds, **{"from": "start"})[1]["formula"], "today")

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
    self.assertIn("How much I trust them: 0.50", before["written"][path])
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
                       ("Monday is over. Today you talked with Maya.", "reflect"), ("These memories of yours seem to go together:", "topics")):
      self.assertEqual(context.prompt_kind("desk", "desk", text), kind)

  def test_every_prompt_is_read_from_the_code_and_needs_no_run(self):
    prompts = {k: "".join(s["title"] + s["text"] for p in v for s in p["sections"])
               for k, v in json.loads(context.context_loops(RequestFactory().get("/")).content).items() if v}
    self.assertEqual(set(prompts), set(context.KINDS))
    self.assertFalse([k for k, text in prompts.items() if re.search(r"!<INPUT|\{\w+\}|<types|<function|0000-00", text) and k not in ("action_sector", "action_arena")])
    self.assertFalse([k for k, text in prompts.items() if "!<INPUT" in text or "⟦" not in text])
    for kind in ("meet", "morning", "free", "reflect", "ledger", "topics", "closing", "turn"):
      source, operation = ("step", "run_gpt_generate_iterative_chat_utt") if kind in ("turn", "closing") else ("desk", "desk")
      self.assertEqual(context.prompt_kind(source, operation, prompts[kind]), kind)

  def test_every_prompt_has_one_place_on_the_loops_page(self):
    page = Path(context.__file__).parent.parent.joinpath("templates/dashboard/dashboard.html").read_text()
    loops = re.search(r"^const CTX_LOOPS = .*?\]\]}};$", page, re.M | re.S)[0]
    steps = re.findall(r'^    \["[^"]+", "[^"]+", "(\w+)"', loops, re.M)
    self.assertEqual(sorted(steps), sorted(context.KINDS))
