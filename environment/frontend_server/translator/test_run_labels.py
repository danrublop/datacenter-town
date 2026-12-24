import json
import os
import tempfile
from pathlib import Path

from django.test import RequestFactory, SimpleTestCase

from translator import dashboard


class RunLabelTests(SimpleTestCase):
  def setUp(self):
    temp = tempfile.TemporaryDirectory()
    self.addCleanup(temp.cleanup)
    self.addCleanup(os.chdir, os.getcwd())
    os.chdir(temp.name)
    self.meta = Path("storage/stg-a/reverie/meta.json")
    self.meta.parent.mkdir(parents=True)
    self.meta.write_text("{}")

  def post(self, sim, **body):
    return dashboard.dashboard_run_label(RequestFactory().post("/", json.dumps(body), content_type="application/json"), sim)

  def test_a_label_and_pin_show_on_the_run_and_leave_its_files_alone(self):
    self.post("stg-a", label="  Three   days ")
    self.post("stg-a", pinned=True)
    run = dashboard._sims()[0]
    self.assertEqual((run["name"], run["label"], run["pinned"]), ("stg-a", "Three days", True))
    self.assertEqual(self.meta.read_text(), "{}")

  def test_clearing_both_forgets_the_run(self):
    self.post("stg-a", label="Three days", pinned=True)
    self.post("stg-a", label="stg-a", pinned=False)
    self.assertEqual(json.loads(Path(dashboard.RUN_LABELS_FILE).read_text()), {})
    self.assertNotIn("label", dashboard._sims()[0])

  def test_an_unknown_run_is_refused(self):
    self.assertEqual(self.post("nope", pinned=True).status_code, 404)
