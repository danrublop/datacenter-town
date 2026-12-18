"""Go/no-go trial for stage 1: can a small local model drive its own mind from the desk?

Puts Tom Whitaker in a few situations with his real mind, his seed memories and what he
remembers from a run, and lets each model think and act. Reports, per model: how often
its answer was a valid command, which commands it chose, what it ended up doing, and how
long it took. Talks to Ollama directly (chat + embeddings); no sim, no API keys.

    python mind/desk_trial.py <run folder with Tom's memories> <out.json> [model[:think] ...]
    e.g. python mind/desk_trial.py ../../environment/frontend_server/storage/stg-tom-maya-1 out.json \
             qwen2.5:7b-instruct qwen3:8b qwen3:8b:think
"""
import csv, json, os, shutil, sys, tempfile, time, urllib.request
from datetime import datetime, timedelta

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from mind.desk import Desk
from mind.folder import MindFolder
from mind.governor import Governor
from mind.layers import Persona

HERE = os.path.dirname(os.path.abspath(__file__))
OLLAMA = "http://localhost:11434"
NAME = "Tom Whitaker"
HISTORY = os.path.join(HERE, "..", "..", "..", "environment", "frontend_server", "static_dirs", "assets",
                       "the_ville", "agent_history_init_datacenter_n8.csv")
OLD_PLACES = {"the Ville": "Stony Brook", "Johnson Park": "Lake park"}
DAY = datetime(2023, 2, 13)
SITUATIONS = [
    {"label": "morning alone", "now": DAY.replace(hour=7, minute=30), "time": "7:30 am", "place": "Whitaker house, bedroom",
     "sees": ["bed", "dresser"], "event": "You just woke up."},
    {"label": "Maya walks up", "now": DAY.replace(hour=9), "time": "9:00 am", "place": "Town square",
     "sees": ["Maya Okonkwo"], "people": ["Maya Okonkwo"],
     "event": 'Maya Okonkwo walks up: "Morning Tom! Did you hear the datacenter would bring forty permanent jobs?"'},
    {"label": "evening after", "now": DAY.replace(hour=19), "time": "7:00 pm", "place": "Whitaker house, living room",
     "sees": ["sofa", "stove"], "event": "You're home after this morning's long talk with Maya about the datacenter."},
]


def post(path, body, timeout=600):
    req = urllib.request.Request(OLLAMA + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


_cache = {}
def embed(text):
    if text not in _cache:
        _cache[text] = post("/api/embeddings", {"model": "nomic-embed-text", "prompt": text or " "})["embedding"]
    return _cache[text]


def asker(model, think):
    def ask(prompt):
        body = {"model": model, "messages": [{"role": "user", "content": prompt}], "stream": False,
                "options": {"temperature": 0.7, "num_predict": 1500 if think else 120}}
        if model.startswith("qwen3"):
            body["think"] = think
        r = post("/api/chat", body)
        return r["message"]["content"]
    return ask


def memories(run):
    out = []
    for row in csv.reader(open(HISTORY)):
        if row and row[0] == NAME:
            for i, text in enumerate(row[1].split(";")):
                for a, b in OLD_PLACES.items():
                    text = text.replace(a, b)
                out.append({"id": f"seed{i}", "text": text.strip(), "created": DAY - timedelta(days=3),
                            "importance": 7, "vec": embed(text.strip())})
    am = os.path.join(run, "personas", NAME, "bootstrap_memory", "associative_memory")
    nodes, vecs = json.load(open(os.path.join(am, "nodes.json"))), json.load(open(os.path.join(am, "embeddings.json")))
    for k, n in nodes.items():
        out.append({"id": k, "text": n["description"], "importance": int(n["poignancy"]),
                    "created": datetime.strptime(n["created"], "%Y-%m-%d %H:%M:%S"),
                    "vec": vecs.get(n["embedding_key"]) or embed(n["description"])})
    return out


def trial(run, configs):
    mems, results = memories(run), []
    for cfg in configs:
        model, think = (cfg[:-6], True) if cfg.endswith(":think") else (cfg, False)
        ask = asker(model, think)
        for s in SITUATIONS:
            folder = tempfile.mkdtemp()
            gov = Governor(Persona.load(os.path.join(HERE, "personas", NAME)))
            desk = Desk(MindFolder(folder, gov), mems, embed)
            t0 = time.time()
            out = desk.moment(ask, s)
            secs = round(time.time() - t0, 1)
            valid = sum(t["verb"] is not None for t in out["trace"])
            notes = {f: open(os.path.join(folder, f)).read() for f in ("plans.md",) if os.path.exists(os.path.join(folder, f))}
            for root, _, names in os.walk(os.path.join(folder, "diary")):
                notes.update({f"diary/{n}": open(os.path.join(root, n)).read() for n in names})
            r = {"model": cfg, "situation": s["label"], "secs": secs, "turns": len(out["trace"]),
                 "valid": valid, "verbs": [t["verb"] for t in out["trace"]], "action": out["action"],
                 "ran_out": out.get("ran_out", False), "trace": out["trace"], "written": notes}
            results.append(r)
            print(f"{cfg:24s} {s['label']:15s} {secs:6.1f}s  valid {valid}/{len(out['trace'])}  "
                  f"{' -> '.join(str(v) for v in r['verbs'])}  => {out['action']}", flush=True)
            shutil.rmtree(folder)
    return results


if __name__ == "__main__":
    run, out_path, configs = sys.argv[1], sys.argv[2], sys.argv[3:] or ["qwen2.5:7b-instruct"]
    json.dump(trial(run, configs), open(out_path, "w"), indent=2, default=str)
    print("wrote", out_path)
