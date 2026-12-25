"""python test_agent_models.py: each agent's own model is used for its calls, never for the judge's."""
import io
import json
import os
import tempfile
import urllib.request
from types import SimpleNamespace as NS

import run_env
from dev_replay import Replay
from llm import client, usage


def calls_made(agent, source, think=False):
  sent = []

  def urlopen(req, timeout=None):
    body = json.loads(req.data)
    sent.append((req.full_url.rsplit("/", 1)[1], body))
    reply = {"capabilities": ["completion"]} if req.full_url.endswith("/show") else {"message": {"content": "hi"}, "done_reason": "stop"}
    return io.BytesIO(json.dumps(reply).encode())
  real, before, record = urllib.request.urlopen, dict(usage.context), usage.record
  urllib.request.urlopen, usage.record = urlopen, lambda *a, **k: None
  usage.context.update(persona=agent, source=source)
  try:
    client.chat_completion([{"role": "user", "content": "hello"}], provider="ollama", think=think)
  finally:
    urllib.request.urlopen, usage.record = real, record
    usage.context.update(before)
  return sent


def test_each_agent_uses_its_own_model_but_the_judge_does_not():
  usual = run_env.chat_model("usual")
  run_env.agent_models = {"Tom": "small"}
  for agent, source, model in (("Tom", "step", "small"), ("Tom", "desk", "small"), ("Maya", "step", usual), (None, "step", usual),
                               ("Tom", "opinion_probe", usual), ("Tom", "whisper_trace", usual)):
    assert calls_made(agent, source)[-1][1]["model"] == (model if model != "usual" else client._chat_model_name()), (agent, source)


def test_a_model_that_cannot_think_is_not_asked_to():
  run_env.agent_models = {"Tom": "small"}
  client.can_think.cache_clear()
  tom, maya = calls_made("Tom", "desk", think=True), calls_made("Maya", "desk", think=True)
  assert [kind for kind, _ in tom] == ["show", "chat"] and tom[1][1]["think"] is False
  assert [kind for kind, _ in maya] == ["chat"] and maya[0][1]["think"] is True


def test_remembered_routines_are_kept_apart_by_model():
  r = Replay(os.path.join(tempfile.mkdtemp(), "r.json"))
  tom, asked = NS(scratch=NS(name="Tom", living_area="town:home")), []
  wake = r.wrap("run_gpt_prompt_wake_up_hour", lambda p: (asked.append(1), [len(asked)])[1])
  run_env.agent_models = {}
  assert wake(tom)[0] == 1 and wake(tom)[0] == 1
  run_env.agent_models = {"Tom": "small"}
  assert wake(tom)[0] == 2 and wake(tom)[0] == 2
  run_env.agent_models = {}
  assert wake(tom)[0] == 1


if __name__ == "__main__":
  test_each_agent_uses_its_own_model_but_the_judge_does_not()
  test_a_model_that_cannot_think_is_not_asked_to()
  test_remembered_routines_are_kept_apart_by_model()
  print("3 passed")
