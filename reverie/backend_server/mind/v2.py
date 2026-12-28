"""The words the residents' prompts use, and the version (MV) stamped on what they answer."""
import random

MV = 2

LEVELS = {"not at all": 0.0, "a little": 0.2, "somewhat": 0.5, "a lot": 0.8}
LEVEL_MEANS = {"not at all": "you don't accept it, or it isn't relevant", "a little": "there may be something in it",
               "somewhat": "you accept it, with doubts", "a lot": "you accept it and it matters to you"}
SURE = {"doubtful": 0.0, "maybe": 0.2, "probably": 0.5, "certain": 0.8}
CHANGE = ("less", "same", "more")
SURER = {"less sure": "less", "same": "same", "more sure": "more"}
AGAIN = {"nothing new": "they only said it again, even in other words", "new evidence": "they brought proof or detail you didn't have",
         "now doubted": "something you can name made you believe it less"}
PAPER = "the local paper"
OFF_TOPIC = "none"
TOPIC_MEANS = {"water": "the aquifer, wells and how much water it uses", "bills": "electric bills and utility rates",
               "jobs_tax": "jobs, local business, taxes and the town's money",
               "noise_property": "noise, traffic and what homes are worth",
               "developer": "whether the company and officials can be trusted, and whether the process is fair",
               "environment": "air, emissions, land and wildlife",
               OFF_TOPIC: "everyday life, such as watering herbs, someone's own bill or someone's own job, unless they tie it to the "
                          "datacenter; or nothing that says why the datacenter would be good or bad"}


def meanings(means):
    """{word: meaning} as prompt lines."""
    return "\n".join(f"- {w}: {m}" for w, m in means.items())


def says_again(labels, k):
    """The earlier point of the talk the judge says point `k` repeats on the same topic and side, or None."""
    again = labels[k].get("again")
    return again if again in labels and all(labels[again][f] == labels[k][f] for f in ("about_datacenter", "side", "topic")) else None


def level_word(x, scale=LEVELS):
    """A 0..1 number -> the nearest word, how a current value is shown. A word answered back unchanged is no change."""
    return min(scale, key=lambda w: abs(scale[w] - x))


SYSTEM_END = "\n<<<end of system>>>\n"

BIAS = ("Like anyone, you tend to believe what fits what you already think and what you have seen for yourself, "
        "and you want more than someone's word before you accept something that goes against it.")
CLOSED = "You only know what you have seen, heard or read yourself. If nobody told you something, you don't know it."


def shuffled(items, seed):
    """A copy of items in an order fixed by seed (a string, logged with the call, so the order can be replayed)."""
    out = list(items)
    random.Random(seed).shuffle(out)
    return out
