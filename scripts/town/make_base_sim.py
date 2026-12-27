"""Make the Stony Brook base simulation from the 8-resident Ville one.

    python3 scripts/town/make_base_sim.py      (after build_town.py)

Copies environment/frontend_server/storage/base_the_ville_datacenter_n8 to
base_stony_brook_n8 (never touching the original) and moves the residents into
the new town:
  - meta.json points at the stony_brook map;
  - each resident lives in their own home (places.json owner) and starts on the
    floor beside their bed (the map's spawn tile);
  - spatial memory lists every public place in town and their own home; others' homes they
    learn by seeing them (and may then enter, even where the rules say they shouldn't);
  - "the Ville" becomes "Stony Brook" in their scratch and memories, and the old map's
    places become the Stony Brook places that play the same part (OLD_PLACES);
  - Tom and Maya keep a daily routine that brings them to the same places at the same times (ROUTINES).
"""
import json
import os
import shutil
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
STORAGE = os.path.join(ROOT, "environment", "frontend_server", "storage")
ASSETS = os.path.join(ROOT, "environment", "frontend_server", "static_dirs", "assets", "stony_brook")
SRC, DST = "base_the_ville_datacenter_n8", "base_stony_brook_n8"
MAP = "stony_brook"



OLD_PLACES = {"Hobbs Cafe": "Seawolf Cafe", "Johnson Park": "Lake park",
              "The Willows Market and Pharmacy": "Setauket Market", "Harvey Oak Supply Store": "Brooks Supply",
              "Oak Hill College": "Emma Clark Library", "The Rose and Crown Pub": "Seawolf Cafe"}

ROUTINES = {
    "Tom Whitaker": {
        "lifestyle": "Tom Whitaker goes to bed around 10pm and wakes up around 6am. He has coffee at Seawolf Cafe at 9am, shops at Setauket Market at 12pm, "
                     "rests on a bench in Lake park at 3pm and sits under the big tree in the Town square at 6pm.",
        "daily_plan_req": "Tom Whitaker reads the paper over coffee at Seawolf Cafe from 9am to 10am, does his errands at Setauket Market from 12pm to 1pm, "
                          "rests on a bench in Lake park from 3pm to 4pm, sits under the big tree in the Town square from 6pm to 7pm, is at home in between, "
                          "and raises concerns about the datacenter with anyone who will listen."},
    "Maya Okonkwo": {
        "lifestyle": "Maya Okonkwo goes to bed around midnight and wakes up around 7am. She works at Seawolf Cafe at 9am, buys lunch at Setauket Market at 12pm, "
                     "rests on a bench in Lake park at 3pm and meets neighbors under the big tree in the Town square at 6pm.",
        "daily_plan_req": "Maya Okonkwo works on her startup at Seawolf Cafe from 9am to 10am, buys lunch at Setauket Market from 12pm to 1pm, "
                          "rests on a bench in Lake park from 3pm to 4pm, meets neighbors under the big tree in the Town square from 6pm to 7pm, "
                          "works from home in between, and talks with residents about the datacenter proposal."}}


def read_csv_row(path):
    return [v.strip() for v in open(path).read().split(",")]


def addresses():
    """Every world:sector:arena:object on the built map, plus each spawn tile, from its matrix files."""
    base = os.path.join(ASSETS, "matrix")
    meta = json.load(open(os.path.join(base, "maze_meta_info.json")))
    W = meta["maze_width"]
    blocks = {}
    for kind in ("sector", "arena", "game_object", "spawning_location"):
        for line in open(os.path.join(base, "special_blocks", f"{kind}_blocks.csv")):
            parts = [p.strip() for p in line.split(",")]
            blocks[(kind, parts[0])] = parts[-1]
    grids = {k: read_csv_row(os.path.join(base, "maze", f"{k}_maze.csv"))
             for k in ("sector", "arena", "game_object", "spawning_location")}
    tree, spawn = {}, {}
    for i in range(len(grids["sector"])):
        sec = blocks.get(("sector", grids["sector"][i]))
        if not sec:
            continue
        arena = blocks.get(("arena", grids["arena"][i]))
        obj = blocks.get(("game_object", grids["game_object"][i]))
        node = tree.setdefault(sec, {})
        if arena:
            objs = node.setdefault(arena, [])
            if obj and obj not in objs:
                objs.append(obj)
        sp = blocks.get(("spawning_location", grids["spawning_location"][i]))
        if sp:
            spawn[sp] = (i % W, i // W)
    return meta["world_name"], tree, spawn


def known_places(tree, places, name):
    """What a resident knows at the start: every public place, shop and park in town (it's a
    small town), and its own home, but not the inside of anyone else's. Seeing things on its
    walks adds the rest (perceive.py)."""
    return {s: a for s, a in tree.items()
            if places.get(s, {}).get("kind") != "home" or places[s].get("owner") == name}


def main():
    src, dst = os.path.join(STORAGE, SRC), os.path.join(STORAGE, DST)
    if os.path.exists(dst):
        if "--force" not in sys.argv:
            raise SystemExit(f"{dst} exists; rerun with --force to rebuild it")
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    world, tree, spawn = addresses()
    places = json.load(open(os.path.join(ASSETS, "places.json")))
    homes = {p["owner"]: n for n, p in places.items() if p.get("kind") == "home"}

    meta_path = os.path.join(dst, "reverie", "meta.json")
    meta = json.load(open(meta_path))
    meta.update(fork_sim_code=DST, maze_name=MAP)
    json.dump(meta, open(meta_path, "w"), indent=2)

    env = {}
    for name in meta["persona_names"]:
        mem = os.path.join(dst, "personas", name, "bootstrap_memory")
        for f in ("scratch.json", "associative_memory/nodes.json", "associative_memory/embeddings.json",
                  "associative_memory/kw_strength.json"):
            p = os.path.join(mem, f)
            if os.path.exists(p):
                text = open(p).read().replace("the Ville", world).replace("The Ville", world)
                for old, new in OLD_PLACES.items():
                    text = text.replace(old, new)
                open(p, "w").write(text)
        scratch_path = os.path.join(mem, "scratch.json")
        s = json.load(open(scratch_path))
        s["living_area"] = f"{world}:{homes[name]}:bedroom"
        s.update(ROUTINES.get(name, {}))
        json.dump(s, open(scratch_path, "w"), indent=2)
        json.dump({world: known_places(tree, places, name)}, open(os.path.join(mem, "spatial_memory.json"), "w"),
                  indent=2)
        x, y = spawn[f"{name} sp"]
        env[name] = {"maze": MAP, "x": x, "y": y}
    json.dump(env, open(os.path.join(dst, "environment", "0.json"), "w"), indent=2)
    print(f"wrote {dst}: {len(env)} residents, {len(tree)} places")


if __name__ == "__main__":
    main()
