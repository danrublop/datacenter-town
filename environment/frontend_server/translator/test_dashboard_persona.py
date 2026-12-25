import json
import os
import tempfile
from pathlib import Path
from unittest import mock

from django.test import SimpleTestCase

from translator import dashboard


class PersonaTests(SimpleTestCase):
  def test_each_stake_takes_the_side_of_its_reasons(self):
    with tempfile.TemporaryDirectory() as folder:
      self.addCleanup(os.chdir, os.getcwd())
      os.chdir(folder)
      mind = Path("storage/run/minds/Tom")
      mind.mkdir(parents=True)
      stakes = [{"text": "my house", "reasons": ["noise"]}, {"text": "my taxes", "reasons": ["taxes"]},
                {"text": "both", "reasons": ["noise", "taxes"]}, {"text": "none", "reasons": []}]
      (mind / "identity.json").write_text(json.dumps({"identity": {"stakes": stakes}}))
      rows = [{"kind": "argument", "source_role": "seed", "claim": "noise", "polarity": -1},
              {"kind": "argument", "source_role": "seed", "claim": "taxes", "polarity": 1},
              {"kind": "argument", "source_role": "other", "claim": "none", "polarity": 1}]
      (mind / "beliefs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
      got = dashboard._persona("run", "Tom")["stakes"]
      self.assertEqual([(s["text"], s["side"]) for s in got], [("my house", "against"), ("my taxes", "for"), ("both", None), ("none", None)])
      self.assertFalse(dashboard._persona("run", "Tom")["start"])
      Path("sim/mind/personas/Luis").mkdir(parents=True)
      Path("sim/mind/personas/Luis/identity.json").write_text(json.dumps({"identity": {"stakes": []}}))
      with mock.patch.object(dashboard, "BACKEND_DIR", "sim"):
        self.assertTrue(dashboard._persona("run", "Luis")["start"])
      self.assertIsNone(dashboard._persona("run", "Maya"))
