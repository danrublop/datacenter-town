"""The chat models on this machine, and the settings the simulation runs them with."""
import json
import re
import urllib.request
from functools import lru_cache
from pathlib import Path

from django.http import JsonResponse

from translator.dashboard import BACKEND_DIR, _run_env
from translator.loop_prompts import lift

OLLAMA = "http://localhost:11434"


def _ollama(path, body=None):
  request = urllib.request.Request(OLLAMA + path, json.dumps(body).encode() if body else None, {"Content-Type": "application/json"})
  with urllib.request.urlopen(request, timeout=3) as reply:
    return json.load(reply)


@lru_cache(maxsize=64)
def _specs(name, digest):
  shown = _ollama("/api/show", {"model": name})
  info, can = shown.get("model_info", {}), shown.get("capabilities", [])
  return {"parameters": shown["details"].get("parameter_size"), "quantization": shown["details"].get("quantization_level"),
          "context": info.get(f"{info.get('general.architecture')}.context_length"), "thinks": "thinking" in can, "chats": "completion" in can}


def installed():
  return {m["name"].removesuffix(":latest"): {**_specs(m["name"], m["digest"]), "bytes": m["size"]} for m in _ollama("/api/tags")["models"]}


def chosen(utils_path=f"{BACKEND_DIR}/utils.py"):
  """The model new runs use, read as text because utils.py also holds the API keys."""
  name = "staging_chat_model" if _run_env(utils_path) == "staging" else "chat_model"
  found = re.search(rf"^{name}\s*=\s*[\"']([^\"']+)", Path(utils_path).read_text(), re.M)
  return found and found[1]


def picked(models, people):
  """The agents given a model of their own; the rest follow the default for new runs."""
  if not isinstance(models, dict) or set(models) - set(people):
    raise ValueError("Pick models only for agents in this run.")
  usual = chosen()
  own = {name: model for name, model in models.items() if model != usual}
  if not own:
    return {}
  try:
    here = installed()
  except (OSError, ValueError, KeyError):
    raise ValueError("Ollama isn't running, so the models couldn't be checked.") from None
  for name, model in own.items():
    if not (isinstance(model, str) and here.get(model, {}).get("chats")):
      raise ValueError(f"{name}'s model isn't a chat model on this computer.")
  return own


def settings():
  code = lift("llm/client.py", "NUM_CTX", "THINK_BUDGET", "ollama_options")
  plain, thinking = (code.ollama_options(0, 0, think) for think in (False, True))
  return {"window": code.NUM_CTX, "budget": code.THINK_BUDGET, "plain": plain, "thinking": thinking}


def dashboard_models(request):
  try:
    models = installed()
  except (OSError, ValueError, KeyError):
    models = None
  return JsonResponse({"models": models, "chosen": chosen(), "settings": settings()})
