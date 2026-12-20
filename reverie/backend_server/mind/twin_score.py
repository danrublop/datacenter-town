"""Scorecard: how much of a real person does the resident's compact profile carry?

Twin-2K-500's own split: waves 1-3 describe the person, wave 4 is what we predict. Each wave-4
block is asked with (a) the compact profile our residents get (demographics, Big Five and values
in words, their own self-description) or (b) no profile, and scored like the benchmark:
1 - |predicted - actual| / range per item, averaged. Random answers are scored the same way.

    # once, with pyarrow (any venv):  python mind/twin_score.py prepare ../../data/twin2k
    python mind/twin_score.py run ../../data/twin2k --people 50 --out ../../data/twin2k/score.jsonl
    python mind/twin_score.py report ../../data/twin2k/score.jsonl

ponytail: our own item ranges (options / slider range / population range for typed numbers), not the
benchmark's hand-made column table, so compare against our own random baseline, and treat its
published 71.7% (GPT-4.1-mini, full 24k-token profile) as a reference point, not a like-for-like.
"""
import argparse, glob, json, os, random, re, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from mind.folder import personality_words, values_words

BIG_BLOCK = 12   # questions per call; the 40-item pricing block is split


def prepare(twin_dir):
    """people.json (the grounding our residents use) + summaries.json (full Twin-2K persona_summary) + wave4.jsonl."""
    import pyarrow.parquet as pq
    from mind.twin_match import load_people
    people = {str(p["pid"]): p for p in load_people(twin_dir)}
    n = 0
    with open(os.path.join(twin_dir, "wave4.jsonl"), "w") as out:
        for path in sorted(glob.glob(os.path.join(twin_dir, "wave_split", "*.parquet"))):
            for r in pq.read_table(path, columns=["pid", "wave4_Q_wave4_A"]).to_pylist():
                if str(r["pid"]) in people:
                    out.write(json.dumps({"pid": str(r["pid"]), "blocks": json.loads(r["wave4_Q_wave4_A"])}) + "\n")
                    n += 1
    summaries = {}
    for path in sorted(glob.glob(os.path.join(twin_dir, "persona_chunk_*.parquet"))):
        for r in pq.read_table(path, columns=["pid", "persona_summary"]).to_pylist():
            if str(r["pid"]) in people:
                summaries[str(r["pid"])] = r["persona_summary"]
    json.dump(people, open(os.path.join(twin_dir, "people.json"), "w"))
    json.dump(summaries, open(os.path.join(twin_dir, "summaries.json"), "w"))
    print(f"{len(people)} people with a profile, {len(summaries)} with full summary, {n} with wave 4")


def profile(p):
    lines = [f"You are a real person: {p['sex']}, age {p['age_band']}, {p['education']}, {p['employment']}, "
             f"living in the {p['region']}. Politically: {p['party']}, {p['ideology']}.",
             personality_words(p["big_five"]),
             values_words({k: v for k, v in p["values"].items() if v is not None})]
    w = p.get("own_words") or {}
    if w.get("actual"):
        lines.append(f"In your own words: {w['actual']}")
    if w.get("aspire"):
        lines.append(f"Who you want to be: {w['aspire']}")
    return "\n".join(lines)


def items(blocks):
    """Scorable questions: (block name, question, [(key, actual, lo, hi, kind, qid, row or None)])."""
    out = []
    for b in blocks:
        for q in b.get("Questions", []):
            a, t, qid = q.get("Answers") or {}, q["QuestionType"], q["QuestionID"]
            if t == "MC" and isinstance(a.get("SelectedByPosition"), int):
                its = [(qid, a["SelectedByPosition"], 1, len(q["Options"]), "pos", qid, None)]
            elif t == "Matrix" and isinstance(a.get("SelectedByPosition"), list):
                its = [(f"{qid}#{i}", v, 1, len(q["Columns"]), "pos", qid, i) for i, v in enumerate(a["SelectedByPosition"], 1)]
            elif t == "Slider" and a.get("Values"):
                rg = q.get("Range") or {"Min": 0, "Max": 100}
                its = [(qid, float(a["Values"][0]), rg["Min"], rg["Max"], "num", qid, None)]
            elif t == "TE" and re.fullmatch(r"\s*-?\d+(\.\d+)?\s*", str(a.get("Text", ""))):
                its = [(qid, float(a["Text"]), None, None, "num", qid, None)]   # range from the population, below
            else:
                continue
            out.append((b["BlockName"].strip(), q, its))
    return out


def ask_text(q):
    t, text = q["QuestionType"], re.sub(r"\s+", " ", q.get("QuestionText", "")).strip()
    if t == "MC":
        return text + "\n" + "\n".join(f"  {i}. {o}" for i, o in enumerate(q["Options"], 1)) + "\n  (answer: one option number)"
    if t == "Matrix":
        cols = "; ".join(f"{i} = {c}" for i, c in enumerate(q["Columns"], 1))
        rows = "\n".join(f"  {i}. {r}" for i, r in enumerate(q["Rows"], 1))
        return f"{text}\nScale: {cols}\n{rows}\n  (answer: a list with one scale number per row, in order)"
    if t == "Slider":
        rg = q.get("Range") or {"Min": 0, "Max": 100}
        return f"{text}\n  (answer: one number from {rg['Min']} to {rg['Max']})"
    return f"{text}\n  (answer: one number)"


PROMPT = """{who}

Answer these survey questions {how}. There are no right answers; give the answer {whose} would actually give.

{questions}

Answer with JSON only, one entry per question id, e.g. {{"QID1": 3, "QID2": [1, 4, 2]}}."""


def ask_block(chat, qs, prof):
    who = prof or "You are taking a survey."
    how = "as yourself, the person described above" if prof else "as an ordinary American adult"
    body = "\n\n".join(f"[{q['QuestionID']}] {ask_text(q)}" for q in qs)
    raw = chat(PROMPT.format(who=who, how=how, whose="you" if prof else "a typical person", questions=body))
    m = re.search(r"\{.*\}", raw or "", re.S)
    try:
        return json.loads(m.group(0)) if m else {}
    except ValueError:
        return {}


def predicted(ans, qid, row=None):
    v = ans.get(qid)
    if row:
        v = v[row - 1] if isinstance(v, list) and len(v) >= row else None
    try:
        return float(v[0] if isinstance(v, list) else v)
    except (TypeError, ValueError, IndexError):
        return None


def score(pred, actual, lo, hi):
    if pred is None or hi == lo:
        return None
    return 1 - min(abs(max(lo, min(hi, pred)) - actual) / (hi - lo), 1)


def population_ranges(rows):
    """Typed-number items get the range people actually gave (benchmark-style min/max)."""
    vals = {}
    for r in rows:
        for _, _, its in items(r["blocks"]):
            for key, actual, lo, hi, kind, _, _ in its:
                if lo is None:
                    vals.setdefault(key, []).append(actual)
    return {k: (min(v), max(v)) for k, v in vals.items()}


def full_profile(summary):
    return "You are the real person described below.\n\n" + summary.strip()


def run(twin_dir, n_people, out_path, seed=0, conds=("profile", "none"), save_raw=False):
    from llm.client import chat_completion
    chat = lambda prompt: chat_completion([{"role": "user", "content": prompt}], max_tokens=600, think=False)
    people = json.load(open(os.path.join(twin_dir, "people.json")))
    summaries = {}
    if "full" in conds:
        summaries = json.load(open(os.path.join(twin_dir, "summaries.json")))
    rows = [json.loads(l) for l in open(os.path.join(twin_dir, "wave4.jsonl"))]
    ranges = population_ranges(rows)
    random.Random(seed).shuffle(rows)
    done = {json.loads(l)["pid"] for l in open(out_path)} if os.path.exists(out_path) else set()
    rng = random.Random(seed)
    for r in rows[:n_people]:
        if r["pid"] in done:
            continue
        p, its = people[r["pid"]], items(r["blocks"])
        result = {"pid": r["pid"], "items": 0}
        cond_profs = []
        for c in conds:
            if c == "profile":
                cond_profs.append(("profile", profile(p)))
            elif c == "full":
                cond_profs.append(("full", full_profile(summaries[r["pid"]])))
            elif c == "none":
                cond_profs.append(("none", ""))
            else:
                raise ValueError(f"unknown condition: {c}")
        meta = []
        for idx, (cond, prof) in enumerate(cond_profs):
            scores, preds = [], []
            qs = [q for _, q, _ in its]
            ans = {}
            for i in range(0, len(qs), BIG_BLOCK):
                ans.update(ask_block(chat, qs[i:i + BIG_BLOCK], prof))
            for bname, _, item in its:
                for key, actual, lo, hi, kind, qid, row in item:
                    lo, hi = (lo, hi) if lo is not None else ranges[key]
                    pred = predicted(ans, qid, row)
                    s = score(pred, actual, lo, hi)
                    scores.append(s)
                    preds.append(pred)
                    if idx == 0:
                        if save_raw:
                            meta.append({"key": key, "block": bname, "actual": actual, "lo": lo, "hi": hi, "kind": kind})
                        guess = rng.randint(int(lo), int(hi)) if kind == "pos" else rng.uniform(lo, hi)
                        result.setdefault("random", []).append(score(guess, actual, lo, hi))
            result[cond] = [s for s in scores if s is not None]
            result[f"{cond}_missing"] = sum(s is None for s in scores)
            if save_raw:
                result[f"{cond}_scores"] = scores   # aligned with meta (None where missing)
                result[f"{cond}_preds"] = preds
        if save_raw:
            result["meta"] = meta
        first_cond = conds[0]
        result["items"] = len(result[first_cond]) + result[f"{first_cond}_missing"]
        with open(out_path, "a") as f:
            f.write(json.dumps(result) + "\n")
        shown = list(conds) + ["random"]
        print(r["pid"], {k: round(sum(result[k]) / max(1, len(result[k])), 3) for k in shown},
              "missing", *[result[f"{c}_missing"] for c in conds], flush=True)


def report(path):
    rows = [json.loads(l) for l in open(path)]
    mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")
    conds = [k for k in ("full", "profile", "none", "random") if any(k in r for r in rows)]
    for k in conds:
        per = [mean(r[k]) for r in rows if r.get(k)]
        print(f"{k:8s} accuracy {mean(per):.3f}  (people {len(per)})")
    miss = [f"{c} {sum(r.get(f'{c}_missing', 0) for r in rows)}" for c in conds if c != "random"]
    print(f"missing answers: {', '.join(miss)} of {sum(r['items'] for r in rows)} items")
    print("reference: benchmark random 59.2%, GPT-4.1-mini full profile 71.7%, people re-asked 81.7%")


def demo():
    q = {"QuestionID": "Q1", "QuestionType": "Matrix", "Rows": ["a", "b"], "Columns": ["x", "y", "z"],
         "Answers": {"SelectedByPosition": [1, 3]}}
    [(_, _, its)] = items([{"BlockName": "t", "Questions": [q]}])
    ans = {"Q1": [1, 2]}
    got = [score(predicted(ans, qid, row), a, lo, hi) for _, a, lo, hi, _, qid, row in its]
    assert got == [1.0, 0.5], got
    assert predicted({"QID9_1": 2}, "QID9_1") == 2.0          # an id with _1 is not a table row
    assert predicted({"QID164": "20"}, "QID164") == 20.0 and abs(score(150, 20, 0, 100) - 0.2) < 1e-9
    print("ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "run", "report", "demo"])
    ap.add_argument("path", nargs="?")
    ap.add_argument("--people", type=int, default=50)
    ap.add_argument("--out")
    ap.add_argument("--conds", default="profile,none", help="comma-separated: profile,full,none")
    ap.add_argument("--save-raw", action="store_true", help="save raw predictions, aligned scores, and item metadata")
    a = ap.parse_args()
    conds = tuple(c.strip() for c in a.conds.split(",") if c.strip())
    {"prepare": lambda: prepare(a.path), "run": lambda: run(a.path, a.people, a.out, conds=conds, save_raw=a.save_raw),
     "report": lambda: report(a.path), "demo": demo}[a.cmd]()
