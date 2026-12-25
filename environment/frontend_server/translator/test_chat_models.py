import json
import tempfile
from pathlib import Path
from unittest import mock

from django.test import SimpleTestCase

from translator import chat_models


class ModelTests(SimpleTestCase):
  def reply(self, path, body=None):
    if path == "/api/tags":
      return {"models": [{"name": "qwen3:8b", "digest": "a", "size": 5}, {"name": "nomic-embed-text:latest", "digest": "b", "size": 1}]}
    chat = body["model"] == "qwen3:8b"
    return {"details": {"parameter_size": "8.2B", "quantization_level": "Q4_K_M"}, "capabilities": ["completion", "thinking"] if chat else ["embedding"],
            "model_info": {"general.architecture": "qwen3", "qwen3.context_length": 40960}}

  def setUp(self):
    chat_models._specs.cache_clear()
    self.addCleanup(chat_models._specs.cache_clear)

  def test_specs_come_from_ollama(self):
    with mock.patch.object(chat_models, "_ollama", self.reply):
      found = chat_models.installed()
    self.assertEqual(found["qwen3:8b"], {"parameters": "8.2B", "quantization": "Q4_K_M", "context": 40960, "thinks": True, "chats": True, "bytes": 5})
    self.assertFalse(found["nomic-embed-text"]["chats"])

  def test_settings_still_load_when_ollama_is_off(self):
    with mock.patch.object(chat_models, "_ollama", side_effect=OSError), mock.patch.object(chat_models, "chosen", return_value="qwen3:8b"):
      d = json.loads(chat_models.dashboard_models(None).content)
    self.assertIsNone(d["models"])
    self.assertEqual(d["settings"]["window"], d["settings"]["plain"]["num_ctx"])
    self.assertNotEqual(d["settings"]["plain"]["temperature"], d["settings"]["thinking"]["temperature"])

  def test_only_agents_with_a_model_of_their_own_are_passed_on(self):
    with mock.patch.object(chat_models, "_ollama", self.reply), mock.patch.object(chat_models, "chosen", return_value="usual"):
      self.assertEqual(chat_models.picked({"Tom": "qwen3:8b", "Maya": "usual"}, ["Tom", "Maya"]), {"Tom": "qwen3:8b"})
      for bad in ({"Ann": "qwen3:8b"}, {"Tom": "nomic-embed-text"}, {"Tom": "gone"}, {"Tom": ["qwen3:8b"]}, []):
        with self.assertRaises(ValueError):
          chat_models.picked(bad, ["Tom", "Maya"])

  def test_the_model_for_new_runs_follows_the_run_mode(self):
    with tempfile.TemporaryDirectory() as folder:
      path = Path(folder, "utils.py")
      for mode, name in (("staging", "small"), ("production", "big")):
        path.write_text(f'openai_api_key = "secret"\nrun_env = "{mode}"\nchat_model = "big"\nstaging_chat_model = "small"\n')
        self.assertEqual(chat_models.chosen(str(path)), name)
