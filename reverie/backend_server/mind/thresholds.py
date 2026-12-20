"""Re-measure the graph and cue thresholds with nomic task prefixes (C17). Batched embedding calls only.
    python mind/thresholds.py     (from reverie/backend_server; needs the embedding server)
Each old threshold is kept at the same percentile of its distribution: q = share of old (unprefixed) values below
it; new = the q-quantile of the same pairs embedded with prefixes. Run from reverie/backend_server."""
import glob, json, os, sys
import numpy as np
sys.path.insert(0, os.getcwd())
import utils
from llm.client import _openai_client
from mind.layers import Persona

ROOT = "../.."
client = _openai_client(base_url=utils.openai_compatible_base_url or None,
                        api_key=getattr(utils, "openai_compatible_api_key", "") or getattr(utils, "openai_api_key", ""))
calls = [0]


def embed(texts, prefix=""):
    out = []
    for i in range(0, len(texts), 128):
        calls[0] += 1
        r = client.embeddings.create(input=[prefix + t.replace("\n", " ") for t in texts[i:i + 128]],
                                     model=utils.embedding_model)
        out += [d.embedding for d in r.data]
    m = np.array(out)
    return m / np.linalg.norm(m, axis=1, keepdims=True)


people = {}
for f in ["data/stability/qwen3_8b.jsonl", "data/stability/qwen3_8b_v2.jsonl"]:
    for row in map(json.loads, open(os.path.join(ROOT, f))):
        p = people.setdefault(row["name"], {"mem": [], "cue": []})
        for c in row["convs"]:
            pat = [l for who, l in c["chat"] if who == "Pat Lee"]
            own = [l for who, l in c["chat"] if who != "Pat Lee"]
            p["cue"] += pat
            p["mem"] += [f"Pat Lee said: {l}" for l in pat] + [f"I said: {l}" for l in own]
for f in glob.glob(os.path.join(ROOT, "environment/frontend_server/storage/stg-seed-meet-*/personas/*/bootstrap_memory/"
                                      "associative_memory/nodes.json")):
    name = f.split("/personas/")[1].split("/")[0]
    p = people.setdefault(name, {"mem": [], "cue": []})
    p["mem"] += [n["description"] for n in json.load(open(f)).values() if n["poignancy"] >= 2]
rng = np.random.default_rng(0)
for name, p in people.items():
    p["mem"] = list(dict.fromkeys(p["mem"]))
    p["mem"] = [p["mem"][i] for i in sorted(rng.choice(len(p["mem"]), min(40, len(p["mem"])), replace=False))]
    p["cue"] = list(dict.fromkeys(p["cue"]))[:20]
    persona = Persona.load(os.path.join("mind/personas", name))
    p["reason"] = [a.claim for a in persona.arguments] + [s["text"] for s in persona.identity.stakes]
    p["stake"] = [s["text"] for s in persona.identity.stakes]
print({n: {k: len(v) for k, v in p.items()} for n, p in people.items()})

dists = {k: {"old": [], "new": []} for k in ("mem-mem", "mem-reason", "cue-stake", "cue-top-mem")}
for name, p in people.items():
    for cond in ("old", "new"):
        doc, qry = ("", "") if cond == "old" else ("search_document: ", "search_query: ")
        M, R, S, Q = embed(p["mem"], doc), embed(p["reason"], doc), embed(p["stake"], doc), embed(p["cue"], qry)
        mm = M @ M.T
        dists["mem-mem"][cond] += list(mm[np.triu_indices(len(M), 1)])
        dists["mem-reason"][cond] += list((M @ R.T).ravel())
        dists["cue-stake"][cond] += list((Q @ S.T).ravel())
        qm = Q @ M.T   # a cue's best memory, leaving out the memory made from that very line
        for i, cue in enumerate(p["cue"]):
            qm[i, [j for j, m in enumerate(p["mem"]) if cue in m]] = -1
        dists["cue-top-mem"][cond] += list(qm.max(axis=1))
OLD = {"SIMILAR_AT": ("mem-mem", 0.8), "CLUSTER_AT": ("mem-mem", 0.7), "REASON_AT": ("mem-reason", 0.55),
       "STAKE_AT": ("cue-stake", 0.6), "CUE_AT": ("cue-top-mem", 0.72)}
for k, d in dists.items():
    o, n = np.array(d["old"]), np.array(d["new"])
    print(f"{k:12s} n={len(o):5d} old median {np.median(o):.3f} p90 {np.percentile(o, 90):.3f} | "
          f"new median {np.median(n):.3f} p90 {np.percentile(n, 90):.3f} p95 {np.percentile(n, 95):.3f}")
for name, (k, t) in OLD.items():
    o, n = np.array(dists[k]["old"]), np.array(dists[k]["new"])
    q = (o < t).mean()
    print(f"{name:10s} old {t:.2f} = p{100 * q:.0f} of old {k} -> new {np.quantile(n, q):.3f}")
print("embedding calls:", calls[0])
