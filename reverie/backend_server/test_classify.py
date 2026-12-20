"""python3 test_classify.py   (the real line scorer, mind/classify.py; skips if the model or lexicon isn't installed)"""
from mind import classify, emotion


def installed():
  try:
    classify._model(), classify._lexicon()
    return True
  except RuntimeError as e:
    print(f"skipped: {e}")
    return False


def test_mapping_covers_all_labels():
  assert sorted(classify.EKMAN) == sorted(classify.GO) and set(classify.EKMAN.values()) == set(emotion.LABELS)
  assert classify.EKMAN["annoyance"] == classify.EKMAN["disapproval"] == "anger"


def test_calm_annoyed_furious():
  if not installed():
    return
  calm, annoyed, furious = (classify.score(l) for l in (
    "See you at the market on Saturday.",
    "Honestly it's annoying that nobody answered my question about the water.",
    "I'm absolutely furious. This whole thing was rigged from the start!"))
  assert calm["arousal"] < annoyed["arousal"] < furious["arousal"], (calm, annoyed, furious)
  assert calm["label"] == "neutral" and furious["label"] == "anger" and furious["valence"] < 0
  assert set(calm) >= {"arousal", "valence", "label"} and len(calm["raw"]) == 28   # stand_in_score's shape, plus the raw 28


if __name__ == "__main__":
  tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
  for t in tests: t()
  print(f"{len(tests)} passed")
