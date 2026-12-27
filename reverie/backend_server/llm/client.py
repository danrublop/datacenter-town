"""
Multi-provider chat + embedding client.

Supports:
  - openai
  - anthropic
  - openai_compatible (Together, OpenRouter, local servers via base_url)
  - ollama (local models through Ollama's own API, with a per-call think switch)
"""
import json
import os
import re
import subprocess
import tempfile
import time
import inspect
from functools import lru_cache
from typing import List, Optional

from utils import *
from sim_logging import get_logger
from llm import usage
from experiment_logger import get_experiment_logger
import run_env
from mind import v2

log = get_logger("llm")


def _trace_operation():
  """Name the prompt helper without changing dozens of historical callers."""
  logger = get_experiment_logger()
  if not logger or not logger.trace_enabled:
    return None
  for frame in inspect.stack()[2:]:
    filename = frame.filename.replace("\\", "/")
    if filename.endswith("/run_gpt_prompt.py"):
      return frame.function
  return usage.context.get("source")


def _trace_llm(messages, response, provider, model, temperature, max_tokens,
               stop, tokens, seconds, ok=True, error=None, operation=None):
  logger = get_experiment_logger()
  if logger:
    logger.log_llm(messages, response, provider, model, temperature,
                   max_tokens, stop, tokens, seconds, ok=ok, error=error,
                   operation=operation)


def _chat_model_name(override: Optional[str] = None) -> str:
  if override:
    return override
  return globals().get("chat_model", "gpt-4o")


def _embedding_model_name(override: Optional[str] = None) -> str:
  if override:
    return override
  return globals().get("embedding_model", "text-embedding-3-small")


def _openai_client(base_url: Optional[str] = None, api_key: Optional[str] = None):
  from openai import OpenAI
  kwargs = {}
  if api_key:
    kwargs["api_key"] = api_key
  if base_url:
    kwargs["base_url"] = base_url
  return OpenAI(**kwargs)


def chat_completion(messages,
                    model: Optional[str] = None,
                    temperature: float = 0.7,
                    max_tokens: int = 1024,
                    stop=None,
                    provider: Optional[str] = None,
                    think=False,
                    format=None) -> str:
  """
  messages: list of {"role": "system"|"user"|"assistant", "content": str}
  Returns assistant text content.
  think: let a reasoning model (e.g. Qwen3 on the "ollama" provider) reason before it
  answers. Off by default; the reasoning is never part of the returned text.
  format: a JSON schema the answer must follow (Ollama only).
  """
  if len(messages) == 1 and v2.SYSTEM_END in (messages[0].get("content") or ""):   # MIND_PROMPTS=v2 resident calls
    system, user = messages[0]["content"].split(v2.SYSTEM_END, 1)
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
  provider = (provider or globals().get("llm_provider", "openai")).lower()
  # Staging runs use a cheaper model for every chat call (run_env.py).
  model = run_env.chat_model(_chat_model_name(model), usage.context.get("persona"), usage.context.get("source"))
  prompt_chars = sum(len(m.get("content") or "") for m in messages)
  operation = _trace_operation()
  t0 = time.time()
  log.debug("chat_completion start provider=%s model=%s msgs=%s chars=%s",
            provider, model, len(messages), prompt_chars)
  try:
    if provider == "anthropic":
      out, tokens = _anthropic_chat(messages, model, temperature, max_tokens, stop)
    elif provider == "ollama":
      out, tokens = _ollama_chat(messages, model, temperature, max_tokens, stop, think, format)
    elif provider == "openai_compatible":
      out, tokens = _openai_chat(
        messages, model, temperature, max_tokens, stop,
        api_key=globals().get("openai_compatible_api_key") or globals().get("openai_api_key"),
        base_url=globals().get("openai_compatible_base_url") or None,
      )
    else:
      out, tokens = _openai_chat(
        messages, model, temperature, max_tokens, stop,
        api_key=globals().get("openai_api_key"),
        base_url=None,
      )
    dt = time.time() - t0
    usage.record("chat", provider, model, *tokens, secs=dt)
    _trace_llm(messages, out, provider, model, temperature, max_tokens, stop,
               tokens, dt, operation=operation)
    log.info("chat_completion ok provider=%s model=%s %.2fs out_chars=%s "
             "tokens_in=%s tokens_out=%s%s", provider, model, dt, len(out or ""),
             tokens[0], tokens[1], " think" if think else "")
    return out
  except Exception as e:
    dt = time.time() - t0
    usage.record("chat", provider, model, secs=dt, ok=False,
                 error=e)
    _trace_llm(messages, None, provider, model, temperature, max_tokens, stop,
               (0, 0, 0), dt, ok=False, error=e, operation=operation)
    log.exception("chat_completion FAILED provider=%s model=%s after %.2fs",
                  provider, model, time.time() - t0)
    raise


CLAUDE = os.environ.get("CLAUDE_BIN", os.path.expanduser("~/.local/bin/claude"))
JUDGE_SYSTEM = "You label what was said in a conversation. You do not say who is right. Answer with the JSON object only."


def _claude_json(prompt, schema, model):
  """(the schema-checked answer, the model's full name, (tokens in, out, cached)) from the Claude CLI, run with no tools, settings or saved session."""
  cmd = [CLAUDE, "-p", "--model", model, "--output-format", "json", "--tools", "", "--system-prompt", JUDGE_SYSTEM,
         "--safe-mode", "--setting-sources", "", "--strict-mcp-config", "--no-session-persistence", "--disable-slash-commands",
         "--json-schema", json.dumps(schema)]
  out = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=120, cwd=tempfile.gettempdir())
  reply = json.loads(out.stdout)
  if reply.get("is_error") or not reply.get("structured_output"):
    raise RuntimeError(f"claude: {reply.get('result')}")
  used = reply.get("usage") or {}
  cached = used.get("cache_read_input_tokens") or 0
  tokens_in = (used.get("input_tokens") or 0) + (used.get("cache_creation_input_tokens") or 0) + cached
  return reply["structured_output"], next(iter(reply.get("modelUsage") or {}), model), (tokens_in, used.get("output_tokens") or 0, cached)


def judge(name, prompt, schema, model="haiku"):
  """(Claude's labels for one talk of `name`'s, or None if the call failed, seconds), logged as Judge usage."""
  was, t0 = dict(usage.context), time.time()
  usage.context.update(persona=name, source="point_judge")
  labels, tokens, error = None, (0, 0, 0), None
  try:
    labels, model, tokens = _claude_json(prompt, schema, model)
  except Exception as e:
    error = e
    log.exception("judge call failed")
  secs = round(time.time() - t0, 1)
  try:
    usage.record("chat", "claude_cli", model, *tokens, secs=secs, ok=error is None, error=error)
    _trace_llm([{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": prompt}], json.dumps(labels) if labels else None,
               "claude_cli", model, None, None, None, tokens, secs, ok=error is None, error=error, operation="point_judge")
  finally:
    usage.context.update(was)
  return labels, secs


def _openai_chat(messages, model, temperature, max_tokens, stop, api_key, base_url):
  client = _openai_client(base_url=base_url, api_key=api_key)
  kwargs = {
    "model": model,
    "messages": messages,
    "temperature": temperature,
    "max_tokens": max_tokens,
  }
  if stop:
    kwargs["stop"] = stop
  resp = client.chat.completions.create(**kwargs)
  u = resp.usage
  details = getattr(u, "prompt_tokens_details", None) if u else None
  tokens = (getattr(u, "prompt_tokens", 0), getattr(u, "completion_tokens", 0),
            getattr(details, "cached_tokens", 0) or 0)
  return resp.choices[0].message.content or "", tokens


THINK_BUDGET = 4000   # extra tokens a reasoning model may spend thinking before it answers


last_thinking = ""   # the latest Ollama call's reasoning, for callers that keep it (the desk log)


NUM_CTX = 8192   # Ollama's default 4096 < prompt + full think; 12k swapped on a 16 GB Mac


@lru_cache(maxsize=None)
def can_think(model, base):
  """Ollama refuses a think request for a model without it, so an agent's own model is asked first."""
  import json as _json, urllib.request
  req = urllib.request.Request(base + "/api/show", _json.dumps({"model": model}).encode(), {"Content-Type": "application/json"})
  with urllib.request.urlopen(req, timeout=30) as reply:
    return "thinking" in _json.load(reply).get("capabilities", [])


def ollama_options(temperature, max_tokens, think):
  """Qwen3's model card: never decode greedily (it loops and repeats); these are its settings."""
  return {"temperature": max(temperature or 0, 0.6 if think else 0.7), "top_p": 0.95 if think else 0.8,
          "top_k": 20, "num_predict": max_tokens + (THINK_BUDGET if think else 0),
          "num_ctx": NUM_CTX}


def _ollama_chat(messages, model, temperature, max_tokens, stop, think, format=None):
  """Ollama's own chat API, which (unlike its OpenAI-style one) can turn a model's thinking
  on or off per call. The reasoning comes back separately and is dropped here."""
  import json as _json, urllib.request
  base = (globals().get("ollama_base_url") or "http://localhost:11434").rstrip("/")
  if think and model in run_env.agent_models.values():
    think = can_think(model, base)
  options = ollama_options(temperature, max_tokens, think)
  if stop:
    options["stop"] = stop if isinstance(stop, list) else [stop]
  body = {"model": model, "messages": messages, "stream": False, "think": bool(think), "options": options,
          "keep_alive": "2h"}   # stay loaded, so the prompt cache survives between steps
  if format:
    body["format"] = format
  if v2.ON:   # an overflowing prompt is an error, not a silent cut from the front (where the persona is)
    body["truncate"] = body["shift"] = False
  req = urllib.request.Request(base + "/api/chat", _json.dumps(body).encode(),
                               {"Content-Type": "application/json"})
  r = _json.load(urllib.request.urlopen(req, timeout=900))
  global last_thinking
  content, last_thinking = r["message"].get("content") or "", r["message"].get("thinking") or ""
  if r.get("prompt_eval_count", 0) + options["num_predict"] > NUM_CTX:   # Ollama drops the overflow silently
    log.warning("prompt too big for the context: %s prompt + %s answer tokens > num_ctx %s",
                r.get("prompt_eval_count"), options["num_predict"], NUM_CTX)
  if r.get("done_reason") == "length" or not content.strip():
    log.warning("ollama answer cut off or empty: done_reason=%s think=%s eval=%s",
                r.get("done_reason"), think, r.get("eval_count"))
  return content, (r.get("prompt_eval_count", 0), r.get("eval_count", 0), 0)


def _anthropic_chat(messages, model, temperature, max_tokens, stop):
  import anthropic
  client = anthropic.Anthropic(api_key=globals().get("anthropic_api_key"))
  system_parts = [m["content"] for m in messages if m.get("role") == "system"]
  converted = []
  for m in messages:
    role = m.get("role")
    if role == "system":
      continue
    if role not in ("user", "assistant"):
      role = "user"
    converted.append({"role": role, "content": m["content"]})
  if not converted:
    converted = [{"role": "user", "content": ""}]
  kwargs = {
    "model": model,
    "messages": converted,
    "temperature": temperature,
    "max_tokens": max_tokens,
  }
  if system_parts:
    kwargs["system"] = "\n\n".join(system_parts)
  if stop:
    kwargs["stop_sequences"] = stop if isinstance(stop, list) else [stop]
  resp = client.messages.create(**kwargs)
  parts = []
  for block in resp.content:
    if getattr(block, "type", None) == "text":
      parts.append(block.text)
  u = resp.usage
  tokens = (getattr(u, "input_tokens", 0), getattr(u, "output_tokens", 0),
            getattr(u, "cache_read_input_tokens", 0) or 0)
  return "".join(parts), tokens


# nomic-embed-text wants a task prefix on every input (model card): stored text is a document; cues and
# searches say so themselves (mind.recall.QUERY). Vectors saved by runs before this are unprefixed.
NOMIC_TASKS = ("search_document: ", "search_query: ", "clustering: ", "classification: ")


def get_embedding_vector(text: str, model: Optional[str] = None) -> List[float]:
  provider = globals().get("embedding_provider", "openai").lower()
  model = _embedding_model_name(model)
  text = (text or "this is blank").replace("\n", " ")
  if "nomic" in model.lower() and not text.startswith(NOMIC_TASKS):
    text = "search_document: " + text
  t0 = time.time()

  if provider == "anthropic":
    # Anthropic has no embeddings API comparable to OpenAI; fall back to OpenAI.
    provider = "openai"

  try:
    if provider == "openai_compatible":
      client = _openai_client(
        base_url=globals().get("openai_compatible_base_url") or None,
        api_key=globals().get("openai_compatible_api_key") or globals().get("openai_api_key"),
      )
    else:
      client = _openai_client(api_key=globals().get("openai_api_key"))

    resp = client.embeddings.create(input=[text], model=model, timeout=60)  # a hung Ollama embed otherwise stalls a run ~10 min per try
    vec = resp.data[0].embedding
    dt = time.time() - t0
    input_tokens = getattr(resp.usage, "prompt_tokens", 0)
    usage.record("embedding", provider, model, input_tokens, secs=dt)
    logger = get_experiment_logger()
    if logger:
      logger.log_embedding(text, provider, model, len(vec), input_tokens, dt)
    log.debug("embedding ok provider=%s model=%s %.2fs dims=%s",
              provider, model, time.time() - t0, len(vec))
    return vec
  except Exception as e:
    dt = time.time() - t0
    usage.record("embedding", provider, model, secs=dt,
                 ok=False, error=e)
    logger = get_experiment_logger()
    if logger:
      logger.log_embedding(text, provider, model, None, 0, dt,
                           ok=False, error=e)
    log.exception("embedding FAILED provider=%s model=%s after %.2fs",
                  provider, model, time.time() - t0)
    raise


def extract_json_output(text: str):
  """
  Pull a JSON object from model text and return the 'output' field when present.
  Falls back to the whole parsed object.
  """
  import json
  if text is None:
    raise ValueError("empty response")
  cleaned = text.strip()
  cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
  cleaned = re.sub(r"\s*```$", "", cleaned)
  # Prefer outermost object containing "output"
  start = cleaned.find("{")
  end = cleaned.rfind("}")
  if start == -1 or end == -1 or end <= start:
    raise ValueError("no json object found")
  obj = json.loads(cleaned[start:end + 1])
  if isinstance(obj, dict) and "output" in obj:
    out = obj["output"]
    # The prompts' examples quote the value ({"output": "5"}) and the clean-up
    # functions expect text, but some models (e.g. gpt-4o-mini) answer with a
    # bare number ({"output": 8}). Lists and objects are left as they are.
    if isinstance(out, (int, float)) and not isinstance(out, bool):
      out = str(out)
    return out
  return obj
