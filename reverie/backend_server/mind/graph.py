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
    next         memory -> the next memory of the same day     (so one moment brings back what came after)

Each memory records how it was learned (source: saw, told, inferred) where the stream says (event, chat, thought).
Nightly (nightly_clusters), all of the resident's memories are clustered afresh and matched to yesterday's
clusters, so names stay; the resident's own model names each cluster of 3 or more whose members changed
a lot, and sums it up in two lines (a new summary node). Clusters no longer matched are kept, retired.

Links have a weight. Recall spreads activation along them (activate, step 2); a memory the
resident opens is strengthened with the links that brought it up (use), and links never used
fade a little each night (fade). Nothing is ever deleted. Stored as plain JSON lines (<sim>/minds/<name>/graph.jsonl).

    python -m mind.graph build <sim folder>      build each resident's graph from a saved run and show it (writes nothing)
    python -m mind.graph demo
"""
import json
import math
import os
import re

import numpy as np

from datetime import datetime, timedelta

from .recall import base_level, cosine

K_SIMILAR = 3          # links to the nearest earlier memories
# ponytail: thresholds kept at the percentile they had before nomic's task prefixes (Dec 20, 64 batched calls on
# 8 residents' stability lines and seed-run memories, both texts "search_document: "; cues "search_query: "):
# memory pairs median 0.73, p90 0.85 (unprefixed 0.70 / 0.86); memory vs reason or stake median 0.62, p90 0.71
# (unprefixed 0.49 / 0.60). SIMILAR_AT was p81 of memory pairs, REASON_AT p77 of memory-reason. Refit on long runs.
SIMILAR_AT = 0.81
REASON_AT = 0.66
MIN_IMPORTANCE = 2     # "bench is idle" (poignancy 1) stays in the memory stream, not in the graph
# ponytail: uncalibrated first guesses for recall (step 2); fit them when step 7's multi-day runs exist.
SEEDS = 3              # nodes most like the cue start active
HOPS = 2               # activation spreads this many links out
SPREAD = 0.5           # share of activation passed along a link of weight 1
LEARN = 0.2            # a link that brought up an opened memory moves this far toward 1
FADE = 0.02            # a link unused all day loses this share at night...
FLOOR = 0.05           # ...but never drops below this, and is never deleted
# ponytail: topic clusters (step 4), uncalibrated; 0.7 was p51 of unprefixed memory pairs, so p51 of prefixed
# ones (see above). A centroid sits closer to its members than they do to each other. Refit on step 7's runs.
# ponytail: 0.80 from v6 (Dec 21), where the graph is all datacenter talk: at 0.74, 45 of Tom's 65 memories were one topic
CLUSTER_AT = 0.80      # a new memory joins the nearest cluster whose centre is this close, else starts one;
                       # nightly, clusters are cut where average-linkage similarity falls below it
MIN_NAMED = 3          # a cluster is named only once it has this many memories
SAME_CLUSTER = 0.5     # a nightly cluster sharing this much (Jaccard) with one of yesterday's takes its place and name
RENAME_BELOW = 0.7     # ...and is named again only if its members overlap yesterday's less than this
# ponytail: streaming topics (CluStream's two phases). Online, each memory joins the nearest topic centre (_join, the
# micro-clusters). Nightly, up to FULL_UNDER memories are re-clustered from scratch (n^2: 3k memories ~10 s, 20k ~6 min
# and 1.6 GB); past it, only the topic centres are clustered (close ones merge), and each Sunday the last WINDOW_DAYS
# of memories are re-clustered to undo the drift online clusters get (Zep). Topics never used again stay as they are.
FULL_UNDER = 3000
WINDOW_DAYS = 30
NAME_PROMPT = """You are {name}. These memories of yours seem to go together:
{memories}

In your own words, what are they about for you? Keep who said what and how sure anyone was ("she thinks...",
"maybe"); don't turn what someone claimed into fact. Answer with exactly two lines:
Name: <what you'd call this, a few words, the way you'd think of it>
Summary: <what it comes down to for you, one or two short sentences>"""
DUP_AT = 0.97          # a memory this like one from the same day is the same thing seen again (it reinforces that one)
REFLECTED = 0.25       # a memory a reflection or summary was drawn from counts this much more (up to twice)
LEADS = 3              # links an opened memory offers to follow next
TIME = re.compile(r"\b\d{1,2}(?::\d{2})?\s*[ap]\.?m\b\.?", re.I)
ADDRESS = re.compile(r"\b\d+\s+[A-Z][a-z]+\s+(?:Street|St|Avenue|Ave|Road|Rd|Lane|Ln|Drive|Dr)\b")
SOURCE = {"event": "saw", "chat": "told", "thought": "inferred"}   # memory stream node type -> how it was learned


class MemoryGraph:
    def __init__(self):
        self.nodes = {}   # id -> {"kind", "text", "vec", ...}
        self.links = {}   # (src, dst, kind) -> weight
        self.used = set()  # links strengthened since the last fade (not saved: a resumed day fades them too)
        self._adj, self._adj_n = {}, -1   # node -> [(other, link key)], rebuilt when links are added
        self.home = {}     # memory -> the cluster its live "in" link goes to
        self._ids, self._buf = [], np.zeros((0, 0), np.float32)   # memories with a vector, and their unit vectors
        self._near, self._summaries, self._clusters = [], [], []  # reasons and stakes; summaries; clusters (ids)

    # --- building --------------------------------------------------------------
    def add(self, nid, kind, text="", vec=None, **meta):
        if nid not in self.nodes:
            self.nodes[nid] = {"kind": kind, "text": text, "vec": vec, **meta}
            self._index(nid)
        return nid

    def _index(self, nid):
        """Keeps the lookups recall uses every turn, so none of them scans the whole graph."""
        n = self.nodes[nid]
        if n["kind"] == "memory" and n.get("vec"):
            v = np.asarray(n["vec"], np.float32)
            if len(self._ids) == len(self._buf):   # room doubles: adding stays cheap however many there are
                grow = np.zeros((max(64, 2 * len(self._buf)), len(v)), np.float32)
                if len(self._buf):
                    grow[:len(self._buf)] = self._buf
                self._buf = grow
            self._buf[len(self._ids)] = v / (np.linalg.norm(v) + 1e-12)
            self._ids.append(nid)
        elif n["kind"] in ("reason", "stake") and n.get("vec"):
            self._near.append(nid)
        elif n["kind"] == "summary":
            self._summaries.append(nid)
        elif n["kind"] == "cluster":
            self._clusters.append(nid)

    def memvecs(self):
        """(memory ids with a vector, in the order made; their unit vectors as one matrix)."""
        return self._ids, self._buf[:len(self._ids)]

    def link(self, src, dst, kind, weight=1.0):
        if src != dst and src in self.nodes and dst in self.nodes:
            key = (src, dst, kind)
            if key not in self.links and self._adj_n == len(self.links):   # keep the cached adjacency current
                self._adj.setdefault(src, []).append((dst, key))
                self._adj.setdefault(dst, []).append((src, key))
                self._adj_n += 1
            self.links.setdefault(key, round(weight, 4))
            if kind == "in" and weight > 0:
                self.home[src] = dst

    def bears_on(self, vec):
        """How close a vector is to the nearest reason or stake (0 with none)."""
        return max((cosine(vec, self.nodes[r]["vec"]) for r in self._near), default=0.0)

    def add_memory(self, mid, text, vec, created=None, importance=5, people=(), sources=(), source=None):
        """A new memory and its links. people: names it might mention; sources: memory ids it was drawn from;
        source: how it was learned (saw, told, inferred), if known."""
        if mid in self.nodes or (importance or 0) < MIN_IMPORTANCE:
            return False
        ids, mat = self.memvecs()
        prev = ids[-1] if ids else None   # memories come in time order (ingest sorts each step's by creation)
        sims = None
        if ids:   # ponytail: one matrix product over all earlier memories (20k: ~5 ms); an ANN index past ~1M
            v = np.asarray(vec, np.float32)
            sims = mat @ (v / (np.linalg.norm(v) + 1e-12))
            j = int(np.argmax(sims))
            twin = self.nodes[ids[j]]
            if sims[j] >= DUP_AT and created:   # any day: the same thing again is that memory again, not a new one
                # seen again: a time on the first one (its recency), and a record node so it isn't ingested twice
                twin["seen"] = twin.get("seen", []) + [str(created)]
                self.add(mid, "seen", text, None, created=str(created), same_as=ids[j])
                return False
        self.add(mid, "memory", text, vec, created=str(created) if created else None, importance=importance,
                 source=source)
        if prev and created and str(self.nodes[prev].get("created") or "")[:10] == str(created)[:10]:
            self.link(prev, mid, "next")
        if sims is not None:
            for j in np.argsort(-sims)[:K_SIMILAR]:
                if sims[j] >= SIMILAR_AT:
                    self.link(mid, ids[j], "similar", float(sims[j]))
        for name in people:
            if mentions(text, name):
                self.link(mid, self.add(f"person:{name}", "person", name), "about")
        for rid in self._near:   # reasons, and personal stakes (step 5), it is close to
            sim = cosine(vec, self.nodes[rid]["vec"])
            if sim >= REASON_AT:
                self.link(mid, rid, "bears_on", sim)
        for s in sources:
            self.link(mid, s, "from")
        self._join(mid, vec)
        return True

    # --- topic clusters (step 4) ---------------------------------------------------
    def clusters(self):
        return [c for c in self._clusters if not self.nodes[c].get("merged_into") and not self.nodes[c].get("retired")]

    def members(self, cid):
        return [m for m, c in self.home.items() if c == cid]

    def stake_linked(self):
        """Memories tied to a personal stake: close to it, or to a reason the stake touches."""
        near = {d for (s, d, k), w in self.links.items() if k == "touches" and w > 0} | \
               {n for n, x in self.nodes.items() if x["kind"] == "stake"}
        return {s for (s, d, k), w in self.links.items() if k == "bears_on" and w > 0 and d in near}

    def cluster_of(self, nid):
        """The live cluster a memory is in, or None."""
        c = self.home.get(nid)
        return c if c and not self.nodes[c].get("retired") and not self.nodes[c].get("merged_into") else None

    def _centre(self, cid):
        ms = self.members(cid)
        self.nodes[cid].update(vec=np.mean([self.nodes[m]["vec"] for m in ms], axis=0).round(6).tolist(), size=len(ms))

    def _move(self, mid, src, dst):
        """Out of one cluster, into another: the old link is kept at weight 0, for the record."""
        if src:
            self.links[(mid, src, "in")] = 0.0
        self.links[(mid, dst, "in")] = 1.0
        self.home[mid] = dst

    def _new_cluster(self, vec):
        cid = f"cluster:{len(self._clusters) + 1}"
        return self.add(cid, "cluster", "", vec, size=0, name=None)

    def _join(self, mid, vec):
        live = [c for c in self.clusters() if self.nodes[c].get("vec")]
        best = (0, None)
        if live:
            m, v = np.array([self.nodes[c]["vec"] for c in live]), np.asarray(vec)
            sims = m @ v / (np.linalg.norm(m, axis=1) * np.linalg.norm(v) + 1e-12)
            best = (float(sims.max()), live[int(sims.argmax())])
        cid = best[1] if best[0] >= CLUSTER_AT else self._new_cluster(vec)
        self.link(mid, cid, "in")
        c = self.nodes[cid]
        c["vec"] = ((np.array(c["vec"]) * c["size"] + np.array(vec)) / (c["size"] + 1)).round(6).tolist()
        c["size"] += 1

    def nightly_clusters(self, name_fn, resident, when=None, embed=None, people=()):
        """Cluster all of the resident's memories afresh (average linkage on cosine, cut at CLUSTER_AT; Zep found
        online clusters drift from a full run), match each new cluster to the live one it overlaps most (Jaccard
        >= SAME_CLUSTER: it keeps that id and name), retire live clusters left unmatched (kept, add-only), and have
        the resident (name_fn(prompt) -> its own model's answer) name and sum up each cluster of MIN_NAMED or more
        that is new, unnamed, or whose members overlap yesterday's less than RENAME_BELOW. A summary naming someone,
        a time or an address its memories don't (people: who it might name) is asked for once more, then dropped.
        embed: summaries get a vector, so recall can start from them. Past FULL_UNDER memories, streaming instead
        (see FULL_UNDER). Returns the log."""
        ids = list(self._ids)
        if not ids:
            return []
        try:
            day = datetime.fromisoformat(str(when)[:10]) if when else None
        except ValueError:
            day = None
        if len(ids) <= FULL_UNDER:
            log, rename = self._recluster(ids, when)
        elif day and day.weekday() == 6:
            cutoff = str(day - timedelta(days=WINDOW_DAYS))
            log, rename = self._recluster([i for i in ids if (self.nodes[i].get("created") or "") >= cutoff], when)
        else:
            log, rename = self._merge_centres()
        return log + self._name(rename, name_fn, resident, when, embed, people)

    def _recluster(self, ids, when):
        """These memories clustered afresh, matched to the clusters they were in. Returns (log, clusters to name)."""
        from scipy.cluster.hierarchy import fcluster, linkage
        cut = fcluster(linkage(np.array([self.nodes[i]["vec"] for i in ids]), "average", metric="cosine"),
                       1 - CLUSTER_AT, "distance") if len(ids) > 1 else [1]
        groups = {}
        for i, c in zip(ids, cut):
            groups.setdefault(c, set()).add(i)
        old = {}
        for m in ids:
            c = self.cluster_of(m)
            if c:
                old.setdefault(c, set()).add(m)
        jac = lambda a, b: len(a & b) / len(a | b)
        log, kept, rename = [], set(), []
        for ms in sorted(groups.values(), key=len, reverse=True):
            best = max(((jac(ms, o), c) for c, o in old.items() if c not in kept), default=(0, None))
            cid = best[1] if best[0] >= SAME_CLUSTER else self._new_cluster(None)
            kept.add(cid)
            for m in ms:
                home = self.cluster_of(m)
                if home != cid:
                    self._move(m, home, cid)
            self._centre(cid)
            # named again when it changed, or outgrew its name (Tom's grew 6 -> 44 under its day-2 name)
            if len(ms) >= MIN_NAMED and (not self.nodes[cid].get("name") or best[0] < RENAME_BELOW
                                         or self.nodes[cid].get("named_size", 0) < RENAME_BELOW * len(ms)):
                rename.append(cid)
            if best[0] < 1:
                log.append({"action": "cluster", "cluster": cid, "size": len(ms), "was": best[1],
                            "overlap": round(best[0], 3)})
        for c in old:
            if c in kept:
                continue
            if self.members(c):   # it still has memories from before the window: they stay with it
                self._centre(c)
            else:
                self.nodes[c]["retired"] = str(when)
                self._supersede(c, when)
                log.append({"action": "retire", "cluster": c})
        return log, rename

    def _supersede(self, c, when):
        """A retired or merged topic's summaries stop being recalled (they still won slots after it was gone)."""
        for o in self.nodes.values():
            if o["kind"] == "summary" and o.get("cluster") == c and not o.get("superseded"):
                o["superseded"] = str(when)

    def _merge_centres(self):
        """Streaming nightly step: topic centres close to each other merge into the biggest (its id and name stay);
        a topic is named again once it has outgrown what its name covered. Returns (log, clusters to name)."""
        from scipy.cluster.hierarchy import fcluster, linkage
        live = [c for c in self.clusters() if self.nodes[c].get("vec") and self.nodes[c].get("size")]
        log = []
        if len(live) > 1:
            cut = fcluster(linkage(np.array([self.nodes[c]["vec"] for c in live]), "average", metric="cosine"),
                           1 - CLUSTER_AT, "distance")
            groups = {}
            for c, k in zip(live, cut):
                groups.setdefault(k, []).append(c)
            for cs in groups.values():
                keep = max(cs, key=lambda c: self.nodes[c]["size"])
                for c in cs:
                    if c != keep:
                        for m in self.members(c):
                            self._move(m, c, keep)
                        self.nodes[c]["merged_into"] = keep
                        self._supersede(c, keep)
                        log.append({"action": "merge", "cluster": c, "into": keep})
                if len(cs) > 1:
                    self._centre(keep)
        rename = [c for c in self.clusters() if self.nodes[c].get("size", 0) >= MIN_NAMED and
                  (not self.nodes[c].get("name") or self.nodes[c].get("named_size", 0) < RENAME_BELOW * self.nodes[c]["size"])]
        return log, rename

    def _name(self, rename, name_fn, resident, when, embed, people):
        """The resident names and sums up each of these clusters in its own words. Returns the log."""
        log = []
        for c in rename:
            ms = sorted(self.members(c), key=lambda m: -(self.nodes[m].get("importance") or 0))[:8]
            texts = "\n".join(f"- {self.nodes[m]['text']}" for m in ms)
            raw, bad = grounded(name_fn, NAME_PROMPT.format(name=resident, memories=texts), texts, people)
            if bad:
                log.append({"action": "name", "cluster": c, "ok": False, "ungrounded": bad, "answer": (raw or "")[:300]})
                continue
            got = dict(re.findall(r"^\W*(name|summary)\W*:\s*(.+)$", raw or "", re.I | re.M))
            got = {k.lower(): v.strip() for k, v in got.items()}
            if not got.get("name"):
                log.append({"action": "name", "cluster": c, "ok": False, "answer": (raw or "")[:300]})
                continue
            n = self.nodes[c]
            n["name"], n["names"], n["named_size"] = got["name"], n.get("names", []) + [got["name"]], n.get("size", 0)
            for o in self.nodes.values():   # the cluster's older summaries stay, but recall starts from the newest
                if o["kind"] == "summary" and o.get("cluster") == c:
                    o["superseded"] = str(when)
            text = got.get("summary", "")
            sid = self.add(f"summary:{c}:{len(n['names'])}", "summary", text, embed(text) if embed and text else None,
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
        """Spreading activation (ACT-R / SYNAPSE style). The memories most like the cue start at their
        similarity (only memories: a cluster centre or a reason would flood its neighbours); each hop, a node
        passes what it got * link weight * SPREAD / its number of links (fan) to each neighbour (either direction,
        never straight back), and what arrives from several sources adds up (convergence), capped at 1.
        Returns ({id: activation}, {id: [link keys on the strongest path that reached it]})."""
        mids, mat = self.memvecs()
        summ = [i for i in self._summaries if self.recallable(self.nodes[i]) and self.nodes[i].get("vec")]
        if not (mids or summ) or not cue_vec:
            return {}, {}
        v = np.asarray(cue_vec, np.float32)
        v = v / (np.linalg.norm(v) + 1e-12)
        ids = list(mids) + summ
        sims = mat @ v if mids else np.zeros(0, np.float32)
        if summ:
            s = np.array([self.nodes[i]["vec"] for i in summ], np.float32)
            sims = np.concatenate([sims, s @ v / (np.linalg.norm(s, axis=1) + 1e-12)])
        act = {ids[j]: float(sims[j]) for j in np.argsort(-sims)[:seeds] if sims[j] > 0}
        via = {i: [] for i in act}
        adjacency = self.adjacency()
        frontier, came = dict(act), {}
        for _ in range(hops):
            nxt, best, got = {}, {}, {}
            for nid, a in frontier.items():
                out = [(o, k, self.links[k]) for o, k in adjacency.get(nid, ()) if self.links[k] > 0]
                for o, key, w in out:
                    if o in came.get(nid, ()):   # never straight back to where it came from
                        continue
                    b = a * min(w, 1.0) * SPREAD / len(out)
                    nxt[o] = nxt.get(o, 0.0) + b
                    got.setdefault(o, set()).add(nid)
                    if b > best.get(o, 0.0) and via.get(o) != []:   # a seed's own path stays empty
                        best[o], via[o] = b, via[nid] + [key]
            for o, b in nxt.items():
                act[o] = min(1.0, act.get(o, 0.0) + b)
            frontier, came = nxt, got
        return act, via

    @staticmethod
    def recallable(n):
        """A memory, or a topic summary that hasn't been replaced by a newer one."""
        return n["kind"] == "memory" or (n["kind"] == "summary" and not n.get("superseded"))

    def adjacency(self):
        """node -> [(other, link key)], both directions. Links are only ever added, so it is rebuilt only then."""
        if self._adj_n != len(self.links):
            self._adj = {}
            for key in self.links:
                self._adj.setdefault(key[0], []).append((key[1], key))
                self._adj.setdefault(key[1], []).append((key[0], key))
            self._adj_n = len(self.links)
        return self._adj

    def worth(self, nid, now=None):
        """How much a memory counts apart from the moment (0..~1.5): its importance, its recency (ACT-R base level
        over when it was made, seen again and opened) and how often a reflection or summary was drawn from it."""
        n = self.nodes[nid]
        imp = 0.6 + 0.4 * (n.get("importance") or 5) / 10
        times = [t for t in [n.get("created")] + n.get("seen", []) + n.get("opened", []) if t]
        rec = 1.0
        if now is not None and times:
            try:
                rec = 0.5 + 0.5 * min(1.0, math.exp(base_level([datetime.fromisoformat(t) for t in times], now)))
            except ValueError:   # a stamp in another format: no recency
                pass
        cited = sum(1 for o, k in self.adjacency().get(nid, ()) if k[1] == nid and k[2] == "from"
                    and (self.nodes[o]["kind"] == "summary" or self.nodes[o].get("reflects_on")))
        return imp * rec * (1 + REFLECTED * min(cited, 2))

    def rank(self, act, now=None):
        """Recallable nodes with text, best first: how active the moment made them (similarity, links) times worth."""
        return sorted((i for i, a in act.items() if self.recallable(self.nodes[i]) and self.nodes[i].get("text")),
                      key=lambda i: -act[i] * self.worth(i, now))

    def leads(self, nids, exclude=(), now=None, n=LEADS):
        """What an opened memory links to, to follow next: [(id, link key)], at most n, by link weight times worth.
        Memories and summaries only (a person or topic hub would bring back everything)."""
        seen, out = set(exclude) | set(nids), {}
        for nid in nids:
            for o, key in self.adjacency().get(nid, ()):
                w = self.links[key]
                if o in seen or w <= 0 or not self.recallable(self.nodes[o]) or not self.nodes[o].get("text"):
                    continue
                s = w * self.worth(o, now)
                if s > out.get(o, (0, None))[0]:
                    out[o] = (s, key)
        return [(o, key) for o, (s, key) in sorted(out.items(), key=lambda kv: -kv[1][0])[:n]]

    # --- use and fading (add-only: weights change, nothing is removed) ----------
    def use(self, nid, path=(), when=None):
        """The resident opened this memory: the time goes into its recency (recall.base_level), and the links
        that brought it up get stronger."""
        n = self.nodes[nid]
        if when is not None:
            n["opened"] = n.get("opened", []) + [str(when)]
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
        """Nodes and links as JSON lines (path); vectors in one float32 matrix beside it (graph_vecs.npz), ~20x
        smaller and faster than vectors as JSON text. ponytail: both rewritten whole each save (~60 MB at 20k
        memories); an append-only log if saves get slow."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        vecs = {}
        with open(path + ".tmp", "w") as f:
            for nid, n in self.nodes.items():
                if n.get("vec"):
                    vecs.setdefault(len(n["vec"]), []).append(nid)
                f.write(json.dumps({"node": nid, **{k: v for k, v in n.items() if k != "vec"}}) + "\n")
            for (s, d, k), w in self.links.items():
                f.write(json.dumps({"link": [s, d, k], "w": w}) + "\n")
        arrays = {}
        for dim, ids in vecs.items():   # one matrix per vector length (only tests mix lengths)
            arrays[f"ids{dim}"] = np.array(ids)
            arrays[f"vecs{dim}"] = np.array([self.nodes[i]["vec"] for i in ids], np.float32)
        with open(vec_path(path) + ".tmp", "wb") as f:
            np.savez(f, **arrays)
        os.replace(vec_path(path) + ".tmp", vec_path(path))
        os.replace(path + ".tmp", path)

    @classmethod
    def load(cls, path):
        g = cls()
        if os.path.exists(path):
            for line in open(path):
                r = json.loads(line)
                if "node" in r:
                    nid = r.pop("node")
                    g.nodes[nid] = {"vec": None, **r}   # older saves keep the vector in the line
                else:
                    g.links[tuple(r["link"])] = r["w"]
            if os.path.exists(vec_path(path)):
                z = np.load(vec_path(path))
                for key in z.files:
                    if key.startswith("ids"):
                        for nid, v in zip(z[key], z["vecs" + key[3:]]):
                            if str(nid) in g.nodes:
                                g.nodes[str(nid)]["vec"] = v.tolist()
            for nid in g.nodes:
                g._index(nid)
            for (s, d, k), w in g.links.items():
                if k == "in" and w > 0:
                    g.home[s] = d
        return g


def vec_path(path):
    return os.path.join(os.path.dirname(path), "graph_vecs.npz")


def ungrounded(text, sources, people=(), times=True):
    """Names of people, times and street addresses in text that its sources never mention. times=False for a text
    whose own times are the point (a daily plan). "7:00 am" and "7am" count as the same time.
    ponytail: names only from the town's residents; a made-up stranger or place name gets through."""
    flat = lambda x: re.sub(r"[\s.]|:00", "", x.lower())
    src = flat(sources)
    bad = [p for p in people if mentions(text, p) and not mentions(sources, p)]
    return bad + [m for m in (TIME.findall(text) if times else []) + ADDRESS.findall(text) if flat(m) not in src]


def grounded(ask, prompt, sources, people=(), times=True):
    """(answer, what in it isn't grounded): asked once more if it names someone, a time or an address its sources
    don't. The resident's own model still writes it; this only refuses what it made up."""
    out = ask(prompt) or ""
    bad = ungrounded(out, sources, people, times)
    if bad:
        out = ask(prompt + f"\n\nYou mentioned {', '.join(bad)}, which isn't in what you were given. "
                           "Answer again, using only what's there.") or ""
        bad = ungrounded(out, sources, people, times)
    return out, bad


def sentences(text):
    """Sentences, and the items of a numbered list ("1. wake up at 7 am, 2. walk"), each kept whole."""
    return [s for s in re.split(r"(?<![\s\d][.!?])(?<=[.!?])\s+(?!\d+\.\s)|[,;]?\s+(?=\d+\.\s)", text) if s]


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
                     [x for x in n.get("filling") or () if isinstance(x, str)],   # a chat's filling is its transcript
                     SOURCE.get(n.get("type")))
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
    strip = lambda gr: {i: {k: v for k, v in n.items() if k != "vec"} for i, n in gr.nodes.items()}
    assert strip(h) == strip(g) and h.links == g.links and h.home == g.home and h._ids == g._ids
    assert all(np.allclose(h.nodes[i]["vec"], n["vec"]) for i, n in g.nodes.items() if n["vec"])   # float32 on disk
    act, via = g.activate(vec(0, 1, 0))   # a jobs cue: m1, m2 directly; m3 (drawn from m1) by spreading
    assert act["m1"] > act["m3"] > 0 and via["m3"] == [("m3", "m1", "from")]
    sim_w = g.links[("m2", "m1", "similar")]
    g.fade()
    assert g.links[("m2", "m1", "similar")] < sim_w and g.links[("m3", "m1", "from")] < 1   # unused: weaker
    w = g.links[("m3", "m1", "from")]
    g.use("m3", via["m3"], when="2023-02-14 09:00:00")
    assert g.links[("m3", "m1", "from")] > w and g.nodes["m3"]["opened"] == ["2023-02-14 09:00:00"]   # stronger
    g.fade()
    assert g.links[("m3", "m1", "from")] > w                                     # used today: not faded
    for _ in range(500):
        g.fade()
    assert len(g.links) == len(h.links) and min(g.links.values()) >= FLOOR   # faded, never deleted
    s = MemoryGraph()   # spreading: memory-only seeds, fan normalization, convergence adds up
    s.add("cluster:1", "cluster", "", vec(0, 1, 0))                           # a centre right on the cue
    for i, v in (("a", vec(0, 1, 0)), ("b", vec(0, 0.9, 0.1)), ("c", vec(1, 0, 0)), ("d", vec(0.9, 0, 0.1))):
        s.add(i, "memory", i, v)
    s.add("person:Maya", "person", "Maya")
    for x, y in (("c", "a"), ("c", "b"), ("d", "a"), ("a", "person:Maya")):
        s.link(x, y, "from")
    for k in range(10):                                                       # Maya is in ten other memories
        s.add(f"o{k}", "memory", "o", vec(1, 0, 0))
        s.link(f"o{k}", "person:Maya", "about")
    act, _ = s.activate(vec(0, 1, 0), seeds=2)
    assert "cluster:1" not in act or act["cluster:1"] < act["a"]             # the centre took no seed slot
    assert act["c"] > act["d"] > 0                                            # linked to both cued memories
    assert act["o0"] < act["d"] / 10                                          # a hub passes on a share
    t = MemoryGraph()   # next links within a day; how a memory was learned
    t.add_memory("x1", "first", vec(1, 0, 0), "2023-02-13 09:00:00", source="told")
    t.add_memory("x2", "second", vec(0, 1, 0), "2023-02-13 09:05:00", source="saw")
    t.add_memory("x3", "next day", vec(0, 0, 1), "2023-02-14 08:00:00")
    assert ("x1", "x2", "next") in t.links and ("x2", "x3", "next") not in t.links
    assert t.nodes["x1"]["source"] == "told"
    # the same thing seen again, that day or any other, reinforces the first
    assert not t.add_memory("x4", "first again", vec(1, 0, 0.01), "2023-02-13 10:00:00")
    assert t.nodes["x1"]["seen"] == ["2023-02-13 10:00:00"] and t.nodes["x4"]["kind"] == "seen"
    assert not t.add_memory("x5", "first, next day", vec(1, 0, 0.01), "2023-02-14 09:00:00")
    assert t.nodes["x1"]["seen"][-1] == "2023-02-14 09:00:00"
    # worth: a reflection drawn from x1 makes it count more; leads follow links, never back to what's open
    now = datetime(2023, 2, 14, 12)
    w0 = t.worth("x1", now)
    t.add_memory("r", "what I made of it", vec(0.5, 0.5, 0), "2023-02-14 10:00:00", 8, sources=["x1"])
    t.nodes["r"]["reflects_on"] = "Maya"
    assert t.worth("x1", now) > w0
    assert [o for o, _ in t.leads(["x1"], now=now)][:1] == ["r"] and "x1" not in dict(t.leads(["r"], ["x1"], now))
    t.add("person:x", "person", "x")
    assert t.rank({"x1": 0.5, "x3": 0.5, "person:x": 0.9}, now)[0] == "x1"   # cited and seen again: worth more
    # grounding: a resident, time or address the sources don't have
    assert ungrounded("Luis said the meeting is at 4 pm at 12 Main Street", "Luis talked", ["Luis Ortega"]) == \
        ["4 pm", "12 Main Street"]
    assert ungrounded("Maya says jobs", "maya okonkwo said jobs at 4:00 PM", ["Maya Okonkwo"]) == []
    assert ungrounded("up at 7am", "wake at 7:00 am") == [] and ungrounded("up at 9 pm", "q", times=False) == []
    assert sentences("1. wake up at 7:00 am, 2. walk. 3. cafe at 9 a.m. Then rest! Ok") == \
        ["1. wake up at 7:00 am", "2. walk.", "3. cafe at 9 a.m.", "Then rest!", "Ok"]
    asks = iter(["Luis thinks so", "she thinks so"])
    assert grounded(lambda p: next(asks), "q", "she said", ["Luis Ortega"]) == ("she thinks so", [])
    # streaming: past FULL_UNDER, close topic centres merge into the biggest, and grown topics are named again
    global FULL_UNDER
    keep, FULL_UNDER = FULL_UNDER, 2
    u = MemoryGraph()
    u.add_memory("a1", "a", vec(1, 0, 0), "2023-02-13 09:00:00")
    u.add_memory("a2", "a again", vec(1, 0.4, 0), "2023-02-13 09:01:00")
    u.add_memory("b1", "b", vec(0, 1, 0), "2023-02-13 09:02:00")
    ca, cb = u.cluster_of("a1"), u.cluster_of("b1")
    u.nodes[cb]["vec"] = vec(0.8, 0.2, 0)   # as if online drift had brought b's centre close to a's
    log = u.nightly_clusters(lambda p: "Name: the a things\nSummary: a.", "Tom", "2023-02-14 00:00:00")
    assert {"action": "merge", "cluster": cb, "into": ca} in log and u.cluster_of("b1") == ca
    assert u.nodes[ca]["name"] == "the a things" and u.nodes[ca]["named_size"] == 3
    assert u.nightly_clusters(lambda p: 1 / 0, "Tom", "2023-02-15 00:00:00") == []    # nothing new: no calls
    FULL_UNDER = keep
    print("ok")


if __name__ == "__main__":
    import sys
    {"build": lambda: build(sys.argv[2]), "demo": demo}[sys.argv[1]]()
