"""Where every part of a mind sits on the Mind map: distances along what feeds what, flattened to a plane the same way for everyone."""
import functools
import math

UNUSED = ("worldview", "messenger_trust", "conformity", "confidence_gate")
STEPS = 400
APART = 0.058
ROOM = {"stance": 2.2, "topic": 1.4}
NEAR = [(ring, turn) for ring in range(1, 9) for turn in range(24)]


def _apart(a, b):
  """How far two parts must sit from each other: the stance and the topics are drawn big, so they get more room."""
  return APART * sum(ROOM.get(k.partition(".")[0], 1) for k in (a, b)) / 2


def feeds(causal, behind):
  """[from, to]: what feeds what in the calculation, for the parts every resident has. behind: outcome -> the values that count for it."""
  topics = dict.fromkeys(o.topic for o in causal.OUTCOMES.values())
  values = dict.fromkeys((f"values.{v}", f"care.{causal.OUTCOMES[n].topic}") for n, shares in behind.items() for v in shares)
  return [["big_five.O", "anchoring"], ["big_five.O", "uptake"], ["big_five.O", "confidence_gate"], ["big_five.A", "conformity"],
          *(e for t in topics for e in ([f"stakes.{t}", f"care.{t}"], [f"stakes.{t}", "anchoring"], [f"topic.{t}", "stance"])), *map(list, values),
          *(e for n in behind for e in ([f"care.{causal.OUTCOMES[n].topic}", f"effect.{n}"], [f"effect.{n}", f"topic.{causal.OUTCOMES[n].topic}"]))]


def _graph(causal):
  """Every shared part, and the links with their lengths. Parts that feed nothing hang together off to the side."""
  ends = [(a, b, 1.0) for a, b in feeds(causal, {n: o.values for n, o in causal.OUTCOMES.items()})]
  aside = [*(f"big_five.{k}" for k in "CEAN"), *UNUSED[:3]]
  quiet = [f"values.{v}" for v in sorted(causal.UNMAPPED_VALUES)]
  ends += [("trust", "uptake", 0.7), ("(aside)", "stance", 2.4), ("(quiet)", "stance", 2.0),
           *((k, "(aside)", 0.4) for k in aside), *((k, "(quiet)", 0.4) for k in quiet)]
  return list(dict.fromkeys(k for a, b, _ in ends for k in (a, b))), ends


@functools.lru_cache(maxsize=1)
def shared_places(causal):
  """part -> (x, y) in 0..1: classical MDS on the graph distances, tightened by stress majorization, then nudged apart."""
  import numpy as np
  names, ends = _graph(causal)
  n, at = len(names), {k: i for i, k in enumerate(names)}
  far = np.full((n, n), 99.0)
  np.fill_diagonal(far, 0)
  for a, b, length in ends:
    far[at[a], at[b]] = far[at[b], at[a]] = length
  for k in range(n):
    far = np.minimum(far, far[:, k:k + 1] + far[k:k + 1, :])
  centre = np.eye(n) - 1 / n
  size, vectors = np.linalg.eigh(-centre @ far ** 2 @ centre / 2)
  xy = vectors[:, [-1, -2]] * np.sqrt(size[[-1, -2]])
  xy *= np.sign(xy[np.abs(xy).argmax(axis=0), [0, 1]])
  turn = np.arange(n) * 2.399963
  xy += 0.05 * np.stack([np.cos(turn), np.sin(turn)], axis=1)
  weight = 1 / (far + np.eye(n)) ** 2
  np.fill_diagonal(weight, 0)
  spread = np.linalg.pinv(np.diag(weight.sum(axis=1)) - weight)
  for _ in range(STEPS):
    gap = np.linalg.norm(xy[:, None] - xy[None], axis=2) + np.eye(n)
    pull = -weight * far / gap
    np.fill_diagonal(pull, 0)
    np.fill_diagonal(pull, -pull.sum(axis=1))
    xy = spread @ pull @ xy
  seen = [i for i, k in enumerate(names) if k[0] != "("]
  xy = xy[seen]
  room = np.array([[_apart(names[i], names[j]) for j in seen] for i in seen])
  for _ in range(STEPS):
    low, high = xy.min(axis=0), xy.max(axis=0)
    xy = (xy - low) / (high - low)
    way = xy[:, None] - xy[None]
    gap = np.linalg.norm(way, axis=2) + np.eye(len(xy))
    xy = xy + (way / gap[..., None] * np.clip(room - gap, 0, None)[..., None] / 2 * (1 - np.eye(len(xy)))[..., None]).sum(axis=1)
  xy = (xy - xy.min(axis=0)) / (xy.max(axis=0) - xy.min(axis=0))
  return {names[i]: (round(float(x), 4), round(float(y), 4)) for i, (x, y) in zip(seen, xy)}


def places(causal, own):
  """Everyone's shared places, plus this resident's own points (id -> topic), each in the first free spot around its topic."""
  out = dict(shared_places(causal))
  for key, topic in own.items():
    (x, y), (sx, sy) = out[f"topic.{topic}"], out["stance"]
    away = math.atan2(y - sy, x - sx)
    spots = ((x + 0.07 * (0.6 + 0.4 * ring) * math.cos(a), y + 0.07 * (0.6 + 0.4 * ring) * math.sin(a))
             for ring, turn in NEAR for a in [away + (turn + 1) // 2 * (-1) ** turn * math.pi / 12])
    free = lambda p, key=key: all(0 <= v <= 1 for v in p) and all(math.dist(p, q) >= _apart(key, k) * 0.9 for k, q in out.items())
    out[key] = tuple(round(v, 4) for v in next(filter(free, spots), (x, y)))
  return out
