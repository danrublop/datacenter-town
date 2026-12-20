"""What comes to mind on its own: memories cued by the moment, without the resident asking.

A memory scores higher when it is
  - like the cue (what the resident perceives right now; embedding similarity),
  - recent (ACT-R base-level activation over when it was made and each time it was opened, base_level),
  - important (the 1-10 poignancy the memory stream already gives it),
  - tied to something the resident believes (similar to one of its reasons; reasons that
    count more pull harder).
The top few come up, and each can bring up one close neighbour (association), the way
one thought leads to the next. Given the resident's memory graph (graph.py), the cue part is
spreading activation instead: the cue lights up the memories most like it, and activation
flows along the stored links to memories that are linked rather than merely similar; those
come up as associations. Memories it has opened before stay recent longer. Deliberate searching is the resident's own choice
(desk.py "search"); this is the part it doesn't choose.
"""
import math
from datetime import datetime

QUERY = "search_query: "   # nomic-embed-text's task prefix for cues and searches (stored text: llm.client)
DECAY = 0.5   # ACT-R's d (lab data); calibrate to how long residents should remember in sim time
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


def base_level(times, now):
    """ACT-R base-level activation B = ln sum_j t_j^-d, t_j the game hours since it was made or opened
    (at least 1). Replaces a 24 h half-life (a week-old memory weighed 1/64 of a day-old one; here 1/2.6)."""
    return math.log(sum(max(1.0, (now - t).total_seconds() / 3600) ** -DECAY for t in times))


def comes_to_mind(memories, cue_vec, now, beliefs=(), n=4, graph=None):
    """memories: [{"id", "text", "created" (datetime), "importance" 1-10, "vec"}]
    beliefs: [(vec, weight 0..1)] for the resident's reasons. graph: the resident's MemoryGraph, if any.
    Returns up to n (+ associations) [{"id", "text", "ago", "why"}], best first."""
    act = graph.activate(cue_vec)[0] if graph is not None and cue_vec else {}
    scored = []
    for m in memories:
        node = graph.nodes.get(m["id"], {}) if graph is not None else {}
        opened = node.get("opened") or ([node["last_used"]] if node.get("last_used") else [])   # older saves
        times = [m["created"]] + [datetime.fromisoformat(t) for t in opened]
        hours = max(0.0, (now - m["created"]).total_seconds() / 3600)
        direct = cosine(m["vec"], cue_vec) if cue_vec else 0.0
        parts = {"cue": max(direct, act.get(m["id"], 0.0)),
                 "recent": min(1.0, math.exp(base_level(times, now))),   # = sum t^-d: 1 within the hour
                 "important": (m.get("importance") or 5) / 10,
                 "belief": max((cosine(m["vec"], v) * w for v, w in beliefs), default=0.0)}
        score = sum(WEIGHTS[k] * v for k, v in parts.items())
        scored.append((score, hours, parts, m, parts["cue"] > 2 * direct))   # mostly along links: an association
    scored.sort(key=lambda s: -s[0])
    out, chosen = [], set()
    for score, hours, parts, m, spread in scored[:n]:
        if m["id"] in chosen:
            continue
        chosen.add(m["id"])
        why = max(parts, key=lambda k: WEIGHTS[k] * parts[k])
        out.append({"id": m["id"], "text": m["text"], "ago": ago(hours),
                    "why": "association" if spread else why})
        if graph is not None:   # the graph's links already did the associating
            continue
        near = max(((cosine(m["vec"], o["vec"]), h, o) for _, h, _, o, _ in scored if o["id"] not in chosen),
                   key=lambda t: t[0], default=None)
        if near and near[0] >= ASSOCIATE_AT:
            chosen.add(near[2]["id"])
            out.append({"id": near[2]["id"], "text": near[2]["text"], "ago": ago(near[1]), "why": "association"})
    return out


def search(memories, query_vec, n=5):
    """Deliberate search: the memories most like what the resident asked about."""
    ranked = sorted(memories, key=lambda m: -cosine(m["vec"], query_vec))
    return ranked[:n]
