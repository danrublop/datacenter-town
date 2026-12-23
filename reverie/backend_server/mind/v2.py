"""MIND_PROMPTS=v2: the second prompt and measurement version (reports/Prompt and context engineering for Qwen3
residents.md). The switch is read here and only here; unset (or "v1") keeps every original prompt byte for byte."""
import os
import random

ON = os.environ.get("MIND_PROMPTS", "v1").strip().lower() == "v2"
MV = 2   # stamped as "mv" on the stance, review and ledger rows written under v2

# The resident answers in words; code turns them into the 0..1 numbers the v1 prompts asked for (convinced, counts,
# trust, sure), so the stance math (engine.py) is unchanged. 0 stays "doesn't count at all" (v1: any number above 0
# moves you). ponytail: roughly equal bins over 0..1, a first guess; fit on the planted-argument battery (E3).
LEVELS = {"not at all": 0.0, "a little": 0.2, "somewhat": 0.5, "a lot": 0.8}


def level_word(x):
    """A 0..1 number -> the nearest word, how a current value is shown. A word answered back unchanged is no change."""
    return min(LEVELS, key=lambda w: abs(LEVELS[w] - x))


SYSTEM_END = "\n<<<end of system>>>\n"   # llm/client.py splits a prompt here into a system and a user message

BIAS = ("Like anyone, you tend to believe what fits what you already think and what you have seen for yourself, "
        "and you want more than someone's word before you accept something that goes against it.")
CLOSED = "You only know what you have seen, heard or read yourself. If nobody told you something, you don't know it."


def shuffled(items, seed):
    """A copy of items in an order fixed by seed (a string, logged with the call, so the order can be replayed)."""
    out = list(items)
    random.Random(seed).shuffle(out)
    return out
