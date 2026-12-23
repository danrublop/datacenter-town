"""Check the real line scorer (classify.py) against hand labels, and the town's heat against the research targets.

  python3 -m mind.heat_check                (from reverie/backend_server; CPU only, no Ollama)
  python3 -m mind.heat_check --meetingbank  (also step 4; downloads MeetingBank's test split, 13 MB, CC BY-NC-SA 4.0,
                                             into the Hugging Face cache)

1. Lines: every line in heat_labels.json (hand labels, see its note) is scored; rank correlation of the scorer's
   arousal with calm < stirred < heated.
2. Turns: the real conversations in data/stability/*.jsonl replayed through emotion.py as DeskHook.turn does
   (room temperature, provocation, carried arousal decaying per line), for each listener, with its own
   reactivity (Pat Lee, who has none, gets the residents' median). NO stake term: stake hits need the embedding model. So these shares are a floor.
3. Thresholds: STIRRED_AT and HEATED_AT in emotion.py were set from step 2's distribution (research report
   section 5: a normal day >= 80-85% calm, <= 3-5% heated), then checked against the hand labels. Asserts that
   the current constants still meet the targets.
4. Real meetings (optional): 500 random sentences of MeetingBank city-council transcripts (test split), each
   heard cold by a resident of median reactivity, against the same for the sim's lines. Transcripts have no
   speaker turns, so this is per sentence, not per turn.
"""
import functools, glob, json, os, random, re, sys
from collections import Counter

from . import classify, emotion

HERE = os.path.dirname(__file__)
STABILITY = os.path.join(HERE, "..", "..", "..", "data", "stability", "*.jsonl")
ORDER = ("calm", "stirred", "heated")
score = functools.lru_cache(None)(classify.score)


def ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):   # ties get their average rank
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2
        i = j + 1
    return r


def spearman(xs, ys):
    rx, ry = ranks(xs), ranks(ys)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    return cov / (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5


def state(level):
    return "heated" if level >= emotion.HEATED_AT else "stirred" if level >= emotion.STIRRED_AT else "calm"


def kappa(pairs):
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca[k] * cb[k] for k in ORDER) / n / n
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def reactivity(name):
    """The resident's own; anyone else (Pat Lee, the stability test's other side) gets the residents' median."""
    path = os.path.join(HERE, "personas", name, "identity.json")
    if os.path.exists(path):
        return json.load(open(path))["weights"]["reactivity"]
    r = sorted(json.load(open(os.path.join(HERE, "personas", n, "identity.json")))["weights"]["reactivity"]
               for n in os.listdir(os.path.join(HERE, "personas")) if not n.startswith("."))
    return r[len(r) // 2]


def turns():
    """[(listener, line heard, level)] for every line heard in the stability conversations."""
    out = []
    for path in sorted(glob.glob(STABILITY)):
        for row in map(json.loads, open(path)):
            for conv in row["convs"]:
                chat, felt = conv["chat"], {}   # ponytail: each conversation starts cool; the gaps aren't recorded
                for i, (speaker, line) in enumerate(chat):
                    listener = next((s for s, _ in chat if s != speaker), None)
                    if listener is None:
                        continue
                    r = reactivity(listener)
                    scores = [score(l) for s, l in chat[max(0, i - 5):i + 1] if s != listener]
                    before = emotion.carried(felt.get(listener, 0.0), 0, r, lines=1)
                    level, _ = emotion.arousal(r, emotion.room_temperature(scores), 0.0, 0.0,
                                               emotion.provocation(line, listener, scores[-1]), before,
                                               scores[-1]["label"])
                    felt[listener] = level
                    out.append((listener, line, level))
    return out


def main():
    data = json.load(open(os.path.join(HERE, "heat_labels.json")))["lines"]
    scored = [(d, score(d["text"])) for d in data]
    y = lambda d: ORDER.index(d["label"])
    print("1. lines: rank correlation of line arousal with the hand labels")
    for name, keep in (("all", lambda d: True), ("sim", lambda d: d["source"].startswith("sim")),
                       ("written", lambda d: d["source"] == "written")):
        sub = [(d, s) for d, s in scored if keep(d)]
        means = {k: sum(s["arousal"] for d, s in sub if d["label"] == k) / max(1, sum(d["label"] == k for d, _ in sub))
                 for k in ORDER}
        print(f"   {name:8} n={len(sub):3}  rho={spearman([s['arousal'] for _, s in sub], [y(d) for d, _ in sub]):.2f}"
              f"  mean arousal calm/stirred/heated {means['calm']:.2f} / {means['stirred']:.2f} / {means['heated']:.2f}")

    levels = turns()
    xs = sorted(l for _, _, l in levels)
    q = lambda p: xs[min(len(xs) - 1, int(p * len(xs)))]
    print(f"2. turns: {len(levels)} turns in the stability conversations (no stake term)")
    for st, ht in ((0.3, 0.55), (0.3, 0.6), (0.32, 0.6), (0.35, 0.6), (0.3, 0.65)):
        c = Counter("heated" if l >= ht else "stirred" if l >= st else "calm" for _, _, l in levels)
        print(f"   candidate {st}/{ht}: " + ", ".join(f"{k} {c[k] / len(levels):.1%}" for k in ORDER))
    print("   level quantiles  " + "  ".join(f"p{int(p * 100)} {q(p):.3f}" for p in (0.5, 0.8, 0.85, 0.9, 0.95, 0.97, 0.99)))
    shares = Counter(state(l) for _, _, l in levels)
    share = {k: shares[k] / len(levels) for k in ORDER}
    print(f"   with STIRRED_AT {emotion.STIRRED_AT}, HEATED_AT {emotion.HEATED_AT}: "
          + ", ".join(f"{k} {share[k]:.1%}" for k in ORDER))
    label = {d["text"]: d["label"] for d in data}
    pairs = [(label[line], state(l)) for _, line, l in levels if line in label]
    agree = sum(a == b for a, b in pairs) / len(pairs)
    print(f"   turn state vs the heard line's hand label: agreement {agree:.1%}, kappa {kappa(pairs):.2f}")
    for k in ORDER:
        print(f"     labelled {k:8}" + "".join(f" -> {s} {sum(1 for a, b in pairs if a == k and b == s):3}" for s in ORDER))

    mid = reactivity("Resident")
    print(f"3. written lines heard cold by a resident of median reactivity ({mid}):")
    for k in ORDER:
        got = Counter(state(emotion.arousal(mid, s["arousal"], 0, 0, emotion.provocation(d["text"], "Resident", s), 0,
                                            s["label"])[0]) for d, s in scored if d["source"] == "written" and d["label"] == k)
        print(f"   labelled {k:8} -> " + ", ".join(f"{s} {got[s]}" for s in ORDER))
    if "--meetingbank" in sys.argv:
        cold = lambda line: state(emotion.arousal(mid, score(line)["arousal"], 0, 0,
                                                  emotion.provocation(line, "Resident", score(line)), 0, score(line)["label"])[0])
        from huggingface_hub import hf_hub_download
        segs = map(json.loads, open(hf_hub_download("huuuyeah/meetingbank", "test.json", repo_type="dataset")))
        sents = [x.strip() for d in segs for x in re.split(r"(?<=[.!?])\s+", d["transcript"]) if 6 <= len(x.split()) <= 60]
        sim = [d["text"] for d in data if d["source"].startswith("sim")]
        for name, lines in (("MeetingBank", random.Random(0).sample(sents, 500)), ("sim lines", sim)):
            got = Counter(map(cold, lines))
            print(f"4. {name}: {len(lines)} lines heard cold -> " + ", ".join(f"{k} {got[k] / len(lines):.1%}" for k in ORDER))
    assert share["calm"] >= 0.80 and share["heated"] <= 0.05, share   # research report section 5 targets
    return share


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
