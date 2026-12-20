"""A resident's memory graph (step 1 of reports/Memory graph and emotion plan.md).

One graph per resident: its memories, the people in them, its reasons (L3) and the things
its causal model is about (L4), joined by stored links that are made when a memory is written:

    similar      memory -> its k nearest earlier memories       (embedding similarity)
    about        memory -> person                              (named in it, or its subject)
    bears_on     memory -> reason or stake it is close to      (similarity; the side comes later, from reviews)
    from         thought -> the memories it was drawn from     (the memory stream's "filling")
    causes       cause node -> cause node                      (copied from the causal graph)
    touches      stake -> the reasons and causes it bears on     (the identity's personal stakes, step 5)
    in           memory -> topic cluster                       (nearest cluster, or a new one; step 4)
    from         summary -> the memories it sums up            (the resident's own words, nightly)

Nightly (nightly_clusters), the clusters touched that day merge or split, and the resident's own
model names each changed cluster and sums it up in two lines; the summary is a new node.

Links have a weight. Recall spreads activation along them (activate, step 2); a memory the
resident opens is strengthened with the links that brought it up (use), and links never used
fade a little each night (fade). Nothing is ever deleted. Stored as plain JSON lines (<sim>/minds/<name>/graph.jsonl).

    python -m mind.graph build <sim folder>      build each resident's graph from a saved run and show it (writes nothing)
    python -m mind.graph demo
"""
import json
import os
import re

import numpy as np

from .recall import cosine

K_SIMILAR = 3          # links to the nearest earlier memories
# ponytail: thresholds read off one replayed run (nomic-embed-text): memory pairs median 0.59, p90 0.76;
# memory vs reason median 0.42, mundane max 0.48, on-topic lines ~0.6. Refit on longer runs.
SIMILAR_AT = 0.8
REASON_AT = 0.55
MIN_IMPORTANCE = 2     # "bench is idle" (poignancy 1) stays in the memory stream, not in the graph
# ponytail: uncalibrated first guesses for recall (step 2); fit them when step 7's multi-day runs exist.
SEEDS = 3              # nodes most like the cue start active
HOPS = 2               # activation spreads this many links out
SPREAD = 0.5           # share of activation passed along a link of weight 1
LEARN = 0.2            # a link that brought up an opened memory moves this far toward 1
FADE = 0.02            # a link unused all day loses this share at night...
FLOOR = 0.05           # ...but never drops below this, and is never deleted
# ponytail: topic clusters (step 4), uncalibrated; memory pairs run median 0.59 / p90 0.76 (see above),
# and a centroid sits closer to its members than they do to each other. Refit on step 7's runs.
CLUSTER_AT = 0.7       # a new memory joins the nearest cluster whose centre is this close, else starts one
MERGE_AT = 0.85        # touched clusters whose centres are this close merge
MIN_SPLIT = 4          # a touched cluster this big splits in two if its two halves are less alike than CLUSTER_AT
NAME_PROMPT = """You are {name}. These memories of yours seem to go together:
{memories}

In your own words, what are they about for you? Answer with exactly two lines:
Name: <what you'd call this, a few words, the way you'd think of it>
Summary: <what it comes down to for you, one or two short sentences>"""


class MemoryGraph:
    def __init__(self):
        self.nodes = {}   # id -> {"kind", "text", "vec", ...}
        self.links = {}   # (src, dst, kind) -> weight
        self.used = set()  # links strengthened since the last fade (not saved: a resumed day fades them too)

    # --- building --------------------------------------------------------------
    def add(self, nid, kind, text="", vec=None, **meta):
        if nid not in self.nodes:
            self.nodes[nid] = {"kind": kind, "text": text, "vec": vec, **meta}
        return nid

    def link(self, src, dst, kind, weight=1.0):
        if src != dst and src in self.nodes and dst in self.nodes:
            self.links.setdefault((src, dst, kind), round(weight, 4))

    def add_memory(self, mid, text, vec, created=None, importance=5, people=(), sources=()):
        """A new memory and its links. people: names it might mention; sources: memory ids it was drawn from."""
        if mid in self.nodes or (importance or 0) < MIN_IMPORTANCE:
            return False
        ids = [i for i, n in self.nodes.items() if n["kind"] == "memory" and n["vec"]]
        self.add(mid, "memory", text, vec, created=str(created) if created else None, importance=importance)
        if ids:   # ponytail: one numpy pass over all earlier memories per new one; an ANN index if runs get huge
            m, v = np.array([self.nodes[i]["vec"] for i in ids]), np.array(vec)
            sims = m @ v / (np.linalg.norm(m, axis=1) * np.linalg.norm(v) + 1e-12)
            for j in np.argsort(-sims)[:K_SIMILAR]:
                if sims[j] >= SIMILAR_AT:
                    self.link(mid, ids[j], "similar", float(sims[j]))
        for name in people:
            if mentions(text, name):
                self.link(mid, self.add(f"person:{name}", "person", name), "about")
        for rid, n in self.nodes.items():   # reasons, and personal stakes (step 5), it is close to
            if n["kind"] in ("reason", "stake") and n["vec"]:
                sim = cosine(vec, n["vec"])
                if sim >= REASON_AT:
                    self.link(mid, rid, "bears_on", sim)
        for s in sources:
            self.link(mid, s, "from")
        self._join(mid, vec)
        return True

    # --- topic clusters (step 4) ---------------------------------------------------
    def clusters(self):
        return [c for c, n in self.nodes.items() if n["kind"] == "cluster" and not n.get("merged_into")]

    def members(self, cid):
        return [s for (s, d, k), w in self.links.items() if d == cid and k == "in" and w > 0]

    def stake_linked(self):
        """Memories tied to a personal stake: close to it, or to a reason the stake touches."""
        near = {d for (s, d, k), w in self.links.items() if k == "touches" and w > 0} | \
               {n for n, x in self.nodes.items() if x["kind"] == "stake"}
        return {s for (s, d, k), w in self.links.items() if k == "bears_on" and w > 0 and d in near}

    def cluster_of(self, nid):
        """The live cluster a memory is in, or None. ponytail: a scan of all links; index them if slow."""
        return next((d for (s, d, k), w in self.links.items() if s == nid and k == "in" and w > 0
                     and not self.nodes[d].get("merged_into")), None)

    def _centre(self, cid):
        ms = self.members(cid)
        self.nodes[cid].update(vec=np.mean([self.nodes[m]["vec"] for m in ms], axis=0).round(6).tolist(), size=len(ms))

    def _move(self, mid, src, dst):
        """Out of one cluster, into another: the old link is kept at weight 0, for the record."""
        self.links[(mid, src, "in")] = 0.0
        self.links[(mid, dst, "in")] = 1.0

    def _new_cluster(self, vec):
        cid = f"cluster:{sum(n['kind'] == 'cluster' for n in self.nodes.values()) + 1}"
        return self.add(cid, "cluster", "", vec, size=0, name=None, touched=True)

    def _join(self, mid, vec):
        live = self.clusters()
        best = max(((cosine(vec, self.nodes[c]["vec"]), c) for c in live), default=(0, None))
        cid = best[1] if best[0] >= CLUSTER_AT else self._new_cluster(vec)
        self.link(mid, cid, "in")
        c = self.nodes[cid]
        c["vec"] = ((np.array(c["vec"]) * c["size"] + np.array(vec)) / (c["size"] + 1)).round(6).tolist()
        c["size"], c["touched"] = c["size"] + 1, True

    def nightly_clusters(self, name_fn, resident, when=None):
        """Merge or split the clusters touched today, then have the resident (name_fn(prompt) -> its own
        model's answer) name each changed cluster and sum it up. Returns the changes, for the log."""
        log, changed = [], {c for c in self.clusters() if self.nodes[c].get("touched")}
        for a in sorted(changed):
            for b in self.clusters():
                if a == b or self.nodes[a].get("merged_into") or self.nodes[b].get("merged_into"):
                    continue
                if cosine(self.nodes[a]["vec"], self.nodes[b]["vec"]) >= MERGE_AT:
                    keep, gone = sorted((a, b), key=lambda c: -self.nodes[c]["size"])
                    for m in self.members(gone):
                        self._move(m, gone, keep)
                    self.nodes[gone]["merged_into"] = keep
                    self._centre(keep)
                    changed.add(keep)
                    log.append({"action": "merge", "into": keep, "from": gone, "size": self.nodes[keep]["size"]})
        for c in sorted(x for x in changed if not self.nodes[x].get("merged_into")):
            ms = self.members(c)
            if len(ms) < MIN_SPLIT:
                continue
            # two-means seeded with the two members furthest apart; split if the halves wouldn't join each other
            vecs = {m: self.nodes[m]["vec"] for m in ms}
            x, y = min(((p, q) for p in ms for q in ms if p < q), key=lambda pq: cosine(vecs[pq[0]], vecs[pq[1]]))
            far = [m for m in ms if cosine(vecs[m], vecs[y]) > cosine(vecs[m], vecs[x])]
            near = [m for m in ms if m not in far]
            if min(len(far), len(near)) < 2 or cosine(np.mean([vecs[m] for m in far], axis=0),
                                                      np.mean([vecs[m] for m in near], axis=0)) >= CLUSTER_AT:
                continue
            new = self._new_cluster(vecs[y])
            for m in far:
                self._move(m, c, new)
            self._centre(c), self._centre(new)
            changed.add(new)
            log.append({"action": "split", "cluster": c, "new": new, "sizes": [self.nodes[c]["size"], self.nodes[new]["size"]]})
        for c in sorted(x for x in changed if not self.nodes[x].get("merged_into")):
            self.nodes[c]["touched"] = False
            ms = sorted(self.members(c), key=lambda m: -(self.nodes[m].get("importance") or 0))[:8]
            raw = name_fn(NAME_PROMPT.format(name=resident, memories="\n".join(f"- {self.nodes[m]['text']}" for m in ms)))
            got = dict(re.findall(r"^\W*(name|summary)\W*:\s*(.+)$", raw or "", re.I | re.M))
            got = {k.lower(): v.strip() for k, v in got.items()}
            if not got.get("name"):
                log.append({"action": "name", "cluster": c, "ok": False, "answer": (raw or "")[:300]})
                continue
            n = self.nodes[c]
            n["name"], n["names"] = got["name"], n.get("names", []) + [got["name"]]
            sid = self.add(f"summary:{c}:{len(n['names'])}", "summary", got.get("summary", ""), None,
                           created=str(when) if when else None, cluster=c, name=got["name"])
            for m in ms:
                self.link(sid, m, "from")
            log.append({"action": "name", "cluster": c, "ok": True, "name": got["name"], "summary": sid,
                        "sources": ms})
        return log

    def sync_mind(self, gov, embed):
        """Reason and cause nodes from the resident's mind (new ones only; reasons are add-only too)."""
        for a in gov.p.arguments:
            rid = f"reason:{a.claim.strip().lower()}"
            if rid not in self.nodes:
                self.add(rid, "reason", a.claim, embed(a.claim), side="for" if a.polarity > 0 else "against",
                         topic=a.topic)
                if a.source_person and a.source_person != gov.p.identity.name:
                    self.link(rid, self.add(f"person:{a.source_person}", "person", a.source_person), "about")
        for l in gov.p.causal.links.values():
            src, dst = (self.add(f"cause:{x}", "cause", x) for x in (l.src, l.dst))
            self.link(src, dst, "causes", l.strength * l.confidence)
        for i, st in enumerate(gov.p.identity.stakes, 1):   # personal stakes (step 5): fixed, like the identity
            sid = f"stake:{i}"
            if sid not in self.nodes:
                self.add(sid, "stake", st["text"], embed(st["text"]), weight=st.get("weight", 0.5),
                         topic=st.get("topic"), place=st.get("place"))
                for claim in st.get("reasons", ()):
                    self.link(sid, f"reason:{claim.strip().lower()}", "touches")
                for c in st.get("causes", ()):
                    self.link(sid, self.add(f"cause:{c}", "cause", c), "touches")

    # --- reading ---------------------------------------------------------------
    def neighbors(self, nid, kind=None):
        """[(other id, link kind, weight)] in either direction."""
        return [(d if s == nid else s, k, w) for (s, d, k), w in self.links.items()
                if nid in (s, d) and (kind is None or k == kind)]

    def activate(self, cue_vec, seeds=SEEDS, hops=HOPS):
        """Spreading activation. The nodes most like the cue start at their similarity; each hop
        passes activation * link weight * SPREAD to neighbours (either direction), a node keeping
        the best it gets. Returns ({id: activation}, {id: [link keys on the path that reached it]})."""
        ids = [i for i, n in self.nodes.items() if n.get("vec")]
        if not ids or not cue_vec:
            return {}, {}
        m, v = np.array([self.nodes[i]["vec"] for i in ids]), np.array(cue_vec)
        sims = m @ v / (np.linalg.norm(m, axis=1) * np.linalg.norm(v) + 1e-12)
        act = {ids[j]: float(sims[j]) for j in np.argsort(-sims)[:seeds] if sims[j] > 0}
        via = {i: [] for i in act}
        adj = {}
        for key, w in self.links.items():
            if w > 0:
                adj.setdefault(key[0], []).append((key[1], key, w))
                adj.setdefault(key[1], []).append((key[0], key, w))
        frontier = dict(act)
        for _ in range(hops):
            nxt = {}
            for nid, a in frontier.items():
                for o, key, w in adj.get(nid, ()):
                    b = a * min(w, 1.0) * SPREAD
                    if b > act.get(o, 0):
                        act[o], via[o], nxt[o] = b, via[nid] + [key], b
            frontier = nxt
        return act, via

    # --- use and fading (add-only: weights change, nothing is removed) ----------
    def use(self, nid, path=(), when=None):
        """The resident opened this memory: it and the links that brought it up get stronger."""
        n = self.nodes[nid]
        n["uses"] = n.get("uses", 0) + 1
        if when is not None:
            n["last_used"] = str(when)
        for key in path:
            if key in self.links and self.links[key] > 0:
                self.links[key] = round(self.links[key] + LEARN * (1 - self.links[key]), 4)
                self.used.add(key)

    def fade(self):
        """Nightly: links not used since the last fade weaken a little, down to FLOOR. Causal links are
        the resident's causal model's (causal.py), not memory, and don't fade. Returns how many faded."""
        n = 0
        for key, w in self.links.items():
            if key not in self.used and key[2] != "causes" and w > FLOOR:
                self.links[key], n = round(max(FLOOR, w * (1 - FADE)), 4), n + 1
        self.used = set()
        return n

    # --- saving ----------------------------------------------------------------
    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            for nid, n in self.nodes.items():
                f.write(json.dumps({"node": nid, **n}) + "\n")
            for (s, d, k), w in self.links.items():
                f.write(json.dumps({"link": [s, d, k], "w": w}) + "\n")

    @classmethod
    def load(cls, path):
        g = cls()
        if os.path.exists(path):
            for line in open(path):
                r = json.loads(line)
                if "node" in r:
                    g.nodes[r.pop("node")] = r
                else:
                    g.links[tuple(r["link"])] = r["w"]
        return g


def mentions(text, name):
    """Whether a memory names this person: the full name, or the first name as a word."""
    t = text.lower()
    return name.lower() in t or bool(re.search(rf"\b{re.escape(name.split()[0].lower())}\b", t))


def from_saved_run(sim, name, embed, people):
    """Build a resident's graph from a saved run's memory stream and its mind (seed mind if none was saved)."""
    from .governor import Governor
    from .layers import Persona
    am = os.path.join(sim, "personas", name, "bootstrap_memory", "associative_memory")
    nodes, vecs = json.load(open(os.path.join(am, "nodes.json"))), json.load(open(os.path.join(am, "embeddings.json")))
    mind = os.path.join(sim, "minds", name)
    if not os.path.exists(os.path.join(mind, "identity.json")):
        mind = os.path.join(os.path.dirname(os.path.abspath(__file__)), "personas", name)
    g = MemoryGraph()
    g.sync_mind(Governor(Persona.load(mind)), embed)
    for nid, n in sorted(nodes.items(), key=lambda kv: kv[1]["node_count"]):
        vec = vecs.get(n["embedding_key"]) or embed(n["description"])
        g.add_memory(nid, n["description"], vec, n["created"], n["poignancy"],
                     [p for p in people if p != name],
                     [x for x in n.get("filling") or () if isinstance(x, str)])   # a chat's filling is its transcript
    return g


def build(sim):
    from llm.client import get_embedding_vector
    people = sorted(os.listdir(os.path.join(sim, "personas")))
    for name in people:
        g = from_saved_run(sim, name, get_embedding_vector, people)
        kinds = {}
        for n in g.nodes.values():
            kinds[n["kind"]] = kinds.get(n["kind"], 0) + 1
        lk = {}
        for (_, _, k) in g.links:
            lk[k] = lk.get(k, 0) + 1
        print(f"\n{name}: nodes {kinds}, links {lk}")
        for rid, n in g.nodes.items():
            if n["kind"] == "reason":
                near = sorted(g.neighbors(rid, "bears_on"), key=lambda t: -t[2])[:3]
                print(f"  reason: {n['text']}  <- " + ("; ".join(f"{g.nodes[o]['text'][:60]} ({w:.2f})" for o, _, w in near)
                                                      or "(no memories yet)"))


def demo():
    vec = lambda *xs: list(xs)
    g = MemoryGraph()
    g.add("reason:noise hurts homes", "reason", "noise hurts homes", vec(1, 0, 0), side="against", topic="noise_property")
    g.add_memory("m1", "Maya says it brings jobs", vec(0, 1, 0), people=["Maya Okonkwo"])
    g.add_memory("m2", "Maya Okonkwo talked about jobs again", vec(0, 0.95, 0.1), people=["Maya Okonkwo"])
    g.add_memory("m3", "The trucks were loud near my house", vec(0.9, 0, 0.2), people=["Maya Okonkwo"], sources=["m1"])
    assert not g.add_memory("m4", "bench is idle", vec(0, 0, 1), importance=1)
    assert ("m2", "m1", "similar") in g.links and ("m3", "m1", "similar") not in g.links
    assert {o for o, _, _ in g.neighbors("person:Maya Okonkwo", "about")} == {"m1", "m2"}
    assert [o for o, _, _ in g.neighbors("reason:noise hurts homes", "bears_on")] == ["m3"]
    assert ("m3", "m1", "from") in g.links and not g.add_memory("m1", "again", vec(0, 1, 0))
    assert mentions("I saw Tom at the market", "Tom Whitaker") and not mentions("tomato soup", "Tom Whitaker")
    import tempfile
    p = os.path.join(tempfile.mkdtemp(), "g", "graph.jsonl")
    g.save(p)
    h = MemoryGraph.load(p)
    assert h.nodes == g.nodes and h.links == g.links
    act, via = g.activate(vec(0, 1, 0))   # a jobs cue: m1, m2 directly; m3 (drawn from m1) by spreading
    assert act["m1"] > act["m3"] > 0 and via["m3"] == [("m3", "m1", "from")]
    sim_w = g.links[("m2", "m1", "similar")]
    g.fade()
    assert g.links[("m2", "m1", "similar")] < sim_w and g.links[("m3", "m1", "from")] < 1   # unused: weaker
    w = g.links[("m3", "m1", "from")]
    g.use("m3", via["m3"], when="2023-02-14 09:00:00")
    assert g.links[("m3", "m1", "from")] > w and g.nodes["m3"]["uses"] == 1     # opened: stronger
    g.fade()
    assert g.links[("m3", "m1", "from")] > w                                     # used today: not faded
    for _ in range(500):
        g.fade()
    assert len(g.links) == len(h.links) and min(g.links.values()) >= FLOOR   # faded, never deleted
    print("ok")


if __name__ == "__main__":
    import sys
    {"build": lambda: build(sys.argv[2]), "demo": demo}[sys.argv[1]]()
