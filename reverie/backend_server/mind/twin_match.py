"""Ground each resident in a real person from Twin-2K-500.

Twin-2K-500 (Toubia et al. 2025, Marketing Science 44(6); CC BY 4.0, cite it):
2,058 US respondents, ~500 questions each. Download the Hugging Face dataset
LLM-Digital-Twin/Twin-2K-500 (full_persona/chunks/*.parquet and the wave_N_scores.csv
files) into one folder, then, with pyarrow installed:

    python mind/twin_match.py <twin_dir> <out.json>

For every resident it keeps respondents of the same age band, sex and kind of
work (and education / household where the character needs it), ranks them by
how close their Big Five, politics and green values are to the character, and
writes the top 3 with their own words. Nothing is assigned here: a person picks
one candidate per resident, then twin_apply.py writes it into the persona.
"""
import csv
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PERSONAS = os.path.join(HERE, "personas")

# QID29, the 24 values each respondent rated 1-9 "as a guiding principle in my life", in order.
VALUE_ITEMS = ("wealth", "pleasure", "forgiveness", "influence", "trust", "competence", "humility",
               "achievement", "altruism", "ambition", "loyalty", "politeness", "power", "harmony",
               "excitement", "honesty", "compassion", "status", "civility", "autonomy", "equality",
               "recognition", "tradition", "superiority")
IDEOLOGY = {"Very liberal": 1, "Liberal": 2, "Moderate": 3, "Conservative": 4, "Very conservative": 5}
COLLEGE = {"College graduate/some postgrad", "Postgraduate"}
NO_DEGREE = {"High school graduate", "Some college, no degree", "Associate's degree", "Less than high school"}
FULL, SELF = {"Full-time employment"}, {"Self-employed"}
BOT_TELLS = ("language model", "as an ai", "generating information", "my responses", "i am an ai")

# What each character needs from a real match (sex from the pronouns in their v1 profile).
NEEDS = {
    "Aisha Rahman": dict(sex="Female", work=FULL, edu=COLLEGE),
    "Denise Brooks": dict(sex="Female", work=SELF),
    "Elena Chen": dict(sex="Female", work=FULL, edu={"Postgraduate"}),
    "Luis Hernandez": dict(sex="Male", work=FULL, edu=NO_DEGREE),
    "Marcus Williams": dict(sex="Male", work=FULL | SELF),
    "Maya Okonkwo": dict(sex="Female", work=SELF, edu=COLLEGE),
    "Rachel Nguyen": dict(sex="Female", work=FULL, edu=COLLEGE, household=3),   # has kids
    "Tom Whitaker": dict(sex="Male", work=FULL | SELF),
}


def age_band(age):
    return "18-29" if age < 30 else "30-49" if age < 50 else "50-64" if age < 65 else "65+"


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def load_people(twin_dir):
    import pyarrow.parquet as pq
    scores = {}
    for wave in (1, 2, 3):
        with open(os.path.join(twin_dir, f"wave_{wave}_scores.csv")) as f:
            for row in csv.DictReader(f):   # earlier waves win: wave 2 re-asks conscientiousness on another scale
                scores.setdefault(row["TWIN_ID"], {}).update({k: v for k, v in row.items()
                                                              if k not in scores.get(row["TWIN_ID"], {})})
    people = []
    for path in sorted(glob.glob(os.path.join(twin_dir, "persona_chunk_*.parquet"))):
        for r in pq.read_table(path, columns=["pid", "persona_json"]).to_pylist():
            ans = {}
            for block in json.loads(r["persona_json"]):
                for q in block.get("Questions", []):
                    ans[q["QuestionID"]] = (q.get("QuestionText", ""), q.get("Answers") or {})
            text = lambda qid: ans.get(qid, ("", {}))[1].get("SelectedText")
            s = scores.get(r["pid"], {})
            ratings = ans.get("QID29", ("", {}))[1].get("SelectedByPosition") or []
            if len(ratings) != len(VALUE_ITEMS) or _num(s.get("score_openness")) is None:
                continue
            words = {k: ans.get(q, ("", {}))[1].get("Text", "").strip()
                     for k, q in (("aspire", "QID268"), ("ought", "QID269"), ("actual", "QID270"))
                     if "describe" in ans.get(q, ("", {}))[0]}
            if any(t in " ".join(words.values()).lower() for t in BOT_TELLS):
                continue   # the self-description reads as written by an AI, not the person
            hh = text("QID23")
            people.append({
                "pid": r["pid"], "age_band": text("QID13"), "sex": text("QID12"), "education": text("QID14"),
                "employment": text("QID24"), "party": text("QID20"), "ideology": text("QID22"),
                "region": text("QID11"), "household": 5 if hh == "More than 4" else int(hh or 0),
                "big_five": {k: round((_num(s[f"score_{n}"]) - 1) / 4, 3) for k, n in
                             (("O", "openness"), ("C", "conscientiousness"), ("E", "extraversion"),
                              ("A", "agreeableness"), ("N", "neuroticism"))},
                "values": {**{v: round((x - 1) / 8, 3) for v, x in zip(VALUE_ITEMS, ratings)},
                           "green": round((_num(s.get("score_GREEN")) - 1) / 4, 3) if _num(s.get("score_GREEN")) else None},
                "risk_aversion": _num(s.get("score_riskaversion")),
                "trust_game_sent": _num(s.get("score_trustgame_sender")),
                "individualism": {k: _num(s.get(f"score_{k}")) for k in ("HI", "VI", "HC", "VC")},
                "own_words": words,
            })
    return people


def character(name):
    with open(os.path.join(PERSONAS, name, "identity.json")) as f:
        j = json.load(f)
    k = j["disposition"]["kahan"]
    return {"age": j["identity"]["age"], "big_five": j["disposition"]["big_five"],
            "ideology": max(1, min(5, 3 + 2 * (k["hierarchy"] + k["individualism"]) / 2)),
            "green": j["weights"]["stakes_weight"].get("environment", 0.5)}


def candidates(name, people, k=3):
    need, c = NEEDS[name], character(name)
    pool = [p for p in people if p["age_band"] == age_band(c["age"]) and p["sex"] == need["sex"]
            and p["employment"] in need["work"] and (not need.get("edu") or p["education"] in need["edu"])
            and p["household"] >= need.get("household", 0) and p["ideology"] in IDEOLOGY]

    def distance(p):
        d = sum((p["big_five"][t] - c["big_five"][t]) ** 2 for t in "OCEAN")
        d += ((IDEOLOGY[p["ideology"]] - c["ideology"]) / 4) ** 2
        if p["values"]["green"] is not None:
            d += 0.5 * (p["values"]["green"] - c["green"]) ** 2
        return d

    ranked = sorted(pool, key=distance)[:k]
    return len(pool), [{"distance": round(distance(p), 4), **p} for p in ranked]


def propose(result):
    """One different person per resident: the closest pairs first."""
    pairs = sorted((c["distance"], name, c["pid"]) for name, r in result.items() for c in r["candidates"])
    picked, used = {}, set()
    for _, name, pid in pairs:
        if name not in picked and pid not in used:
            picked[name] = pid
            used.add(pid)
    return picked


if __name__ == "__main__":
    twin_dir, out = sys.argv[1], sys.argv[2]
    people = load_people(twin_dir)
    print(f"{len(people)} respondents with complete personality and value answers")
    result = {}
    for name in NEEDS:
        n, top = candidates(name, people, k=6)
        result[name] = {"pool": n, "candidates": top}
        print(f"\n== {name}  ({n} real people fit the basics)")
        for p in top[:3]:
            vals = sorted(((v, x) for v, x in p["values"].items() if v != "green"), key=lambda t: -t[1])[:4]
            print(f"  #{p['pid']:>5}  {p['age_band']} {p['sex']}, {p['employment']}, {p['education']}, "
                  f"{p['ideology']} {p['party']}; household {p['household']}")
            print(f"         Big Five {p['big_five']}  green {p['values']['green']}  "
                  f"top values {', '.join(v for v, _ in vals)}  (distance {p['distance']})")
            print(f"         actual self: {p['own_words'].get('actual', '')[:220]}")
    proposal = propose(result)
    for name in NEEDS:   # keep each resident's proposed person in the shortlist shown
        top = result[name]["candidates"]
        result[name]["candidates"] = [c for c in top if c["pid"] == proposal.get(name)] + \
                                     [c for c in top if c["pid"] != proposal.get(name)][:2]
    print("\nproposed (one different person each):", proposal)
    json.dump({"proposal": proposal, "residents": result}, open(out, "w"), indent=1)
    print(f"\nwrote {out}")
