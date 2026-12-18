"""What comes to mind on its own: memories cued by the moment, without the resident asking.

A memory scores higher when it is
  - like the cue (what the resident perceives right now; embedding similarity),
  - recent (halves every HALF_LIFE_HOURS of game time),
  - important (the 1-10 poignancy the memory stream already gives it),
  - tied to something the resident believes (similar to one of its reasons; reasons that
    count more pull harder).
The top few come up, and each can bring up one close neighbour (association), the way
one thought leads to the next. Deliberate searching is the resident's own choice
(desk.py "search"); this is the part it doesn't choose.
"""
import math

HALF_LIFE_HOURS = 24.0
WEIGHTS = {"cue": 1.0, "recent": 0.6, "important": 0.5, "belief": 0.8}
ASSOCIATE_AT = 0.8   # a neighbour this similar to a recalled memory comes up with it


def cosine(a, b):
    num = sum(x * y for x, y in zip(a, b))
    den = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return num / den if den else 0.0


def ago(hours):
    if hours < 2 / 60:
        return "just now"
    if hours < 1:
        return f"{int(hours * 60)} minutes ago"
    if hours < 24:
        return f"{int(hours)} hour{'s' if int(hours) != 1 else ''} ago"
    days = int(hours // 24)
    return f"{days} day{'s' if days != 1 else ''} ago"


def comes_to_mind(memories, cue_vec, now, beliefs=(), n=4):
    """memories: [{"id", "text", "created" (datetime), "importance" 1-10, "vec"}]
    beliefs: [(vec, weight 0..1)] for the resident's reasons.
    Returns up to n (+ associations) [{"id", "text", "ago", "why"}], best first."""
    scored = []
    for m in memories:
        hours = max(0.0, (now - m["created"]).total_seconds() / 3600)
        parts = {"cue": cosine(m["vec"], cue_vec) if cue_vec else 0.0,
                 "recent": 0.5 ** (hours / HALF_LIFE_HOURS),
                 "important": (m.get("importance") or 5) / 10,
                 "belief": max((cosine(m["vec"], v) * w for v, w in beliefs), default=0.0)}
        score = sum(WEIGHTS[k] * v for k, v in parts.items())
        scored.append((score, hours, parts, m))
    scored.sort(key=lambda s: -s[0])
    out, chosen = [], set()
    for score, hours, parts, m in scored[:n]:
        if m["id"] in chosen:
            continue
        chosen.add(m["id"])
        out.append({"id": m["id"], "text": m["text"], "ago": ago(hours),
                    "why": max(parts, key=lambda k: WEIGHTS[k] * parts[k])})
        near = max(((cosine(m["vec"], o["vec"]), h, o) for _, h, _, o in scored if o["id"] not in chosen),
                   key=lambda t: t[0], default=None)
        if near and near[0] >= ASSOCIATE_AT:
            chosen.add(near[2]["id"])
            out.append({"id": near[2]["id"], "text": near[2]["text"], "ago": ago(near[1]), "why": "association"})
    return out


def search(memories, query_vec, n=5):
    """Deliberate search: the memories most like what the resident asked about."""
    ranked = sorted(memories, key=lambda m: -cosine(m["vec"], query_vec))
    return ranked[:n]
