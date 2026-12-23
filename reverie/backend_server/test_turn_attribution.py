"""Each conversation turn's model calls are logged under the speaker."""
from types import SimpleNamespace as NS
from llm import usage
import persona.cognitive_modules.converse as cv

def test_turn_logged_under_speaker():
  seen = []
  cv._one_utterance = lambda *a: seen.append(usage.context["persona"]) or ("hi", False)
  usage.context["persona"] = "Tom Whitaker"
  maya = NS(scratch=NS(name="Maya Okonkwo"))
  cv.generate_one_utterance(None, maya, None, {}, [])
  assert seen == ["Maya Okonkwo"]
  assert usage.context["persona"] == "Tom Whitaker"

if __name__ == "__main__":
  test_turn_logged_under_speaker(); print("ok")
