import json
import os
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

  def test_points_from_one_talk_count_once(self):
    self.assertEqual([e["members"] for e in self.mind()[1]["now"]["evidence"]], [[0], [1], [2], [3, 4]])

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
