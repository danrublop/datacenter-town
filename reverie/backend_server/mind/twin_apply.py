"""Save the chosen Twin-2K-500 respondent for each resident into mind/twin_picks.json.

    python mind/twin_apply.py <twin_candidates.json> [Resident=pid ...]

Uses the proposal in the candidates file (mind/twin_match.py) unless a resident is
overridden on the command line. seed_personas.py then builds each persona from
these picks, so the dataset itself is not needed after this step.
Twin-2K-500: Toubia et al. 2025, Marketing Science 44(6):1446-1455, CC BY 4.0.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CITE = ("Twin-2K-500 (Toubia et al. 2025, Marketing Science 44(6):1446-1455, "
        "doi 10.1287/mksc.2025.0262), CC BY 4.0")
KEEP = ("pid", "age_band", "sex", "education", "employment", "party", "ideology", "region", "household",
        "big_five", "values", "risk_aversion", "trust_game_sent", "individualism", "own_words")

if __name__ == "__main__":
    data = json.load(open(sys.argv[1]))
    picks = dict(data["proposal"], **dict(a.split("=", 1) for a in sys.argv[2:]))
    out = {"_source": CITE}
    for name, pid in picks.items():
        c = next(c for c in data["residents"][name]["candidates"] if c["pid"] == pid)
        out[name] = {k: c[k] for k in KEEP}
    json.dump(out, open(os.path.join(HERE, "twin_picks.json"), "w"), indent=1)
    print("saved", {n: p for n, p in picks.items()})
