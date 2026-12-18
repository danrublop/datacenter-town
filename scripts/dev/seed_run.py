"""Dev only: make a test start from a saved run, at the moment you want to test.

    cd reverie/backend_server
    python ../../scripts/dev/seed_run.py stg-tom-maya-8 stg-seed-meet --place "Seawolf Cafe"

Copies storage/<from> to storage/<to> (day plans, minds, memories and all), puts the
residents side by side in <place>, ends whatever they were doing (so next step each picks
something new, which is a new event the others notice) and clears who-just-declined-whom.
Then: python reverie.py <to> <new run> --run N. Nothing about their minds is changed.
"""
import argparse, datetime, json, os, shutil, sys

sys.path.insert(0, os.getcwd())
from maze import Maze

STORAGE = "../../environment/frontend_server/storage"
FMT = "%B %d, %Y, %H:%M:%S"


def main():
    a = argparse.ArgumentParser()
    a.add_argument("src"); a.add_argument("dst"); a.add_argument("--place", required=True)
    a.add_argument("--force", action="store_true")
    a = a.parse_args()
    src, dst = os.path.join(STORAGE, a.src), os.path.join(STORAGE, a.dst)
    if os.path.exists(dst):
        if not a.force:
            raise SystemExit(f"{dst} exists; --force to replace it")
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    meta = json.load(open(f"{dst}/reverie/meta.json"))
    maze = Maze(meta["maze_name"])
    world = json.load(open(f"{maze_folder(meta)}/maze_meta_info.json"))["world_name"]
    tiles = sorted(t for t in maze.address_tiles.get(f"{world}:{a.place}", ()) if maze.collision_maze[t[1]][t[0]] == "0")
    if len(tiles) < len(meta["persona_names"]):
        raise SystemExit(f"no room for everyone in {a.place!r}")
    mid = tiles[len(tiles) // 2]
    tiles.sort(key=lambda t: abs(t[0] - mid[0]) + abs(t[1] - mid[1]))   # side by side, near the middle
    step, now = meta["step"], datetime.datetime.strptime(meta["curr_time"], FMT)
    env = json.load(open(f"{dst}/environment/{step}.json"))
    for name, tile in zip(meta["persona_names"], tiles):
        env[name].update(x=tile[0], y=tile[1])
        p = f"{dst}/personas/{name}/bootstrap_memory/scratch.json"
        s = json.load(open(p))
        s.update(curr_tile=list(tile), act_address=None, act_path_set=False, planned_path=[],
                 chatting_with=None, chat=None, chatting_end_time=None, chatting_with_buffer={},
                 act_start_time=now.strftime(FMT))
        json.dump(s, open(p, "w"), indent=2)
    json.dump(env, open(f"{dst}/environment/{step}.json", "w"), indent=2)
    meta["fork_sim_code"] = a.dst
    json.dump(meta, open(f"{dst}/reverie/meta.json", "w"), indent=2)
    print(f"{a.dst}: {', '.join(meta['persona_names'])} at {a.place} {tiles[:len(env)]}, {meta['curr_time']} (step {step})")


def maze_folder(meta):
    from utils import maze_assets_loc
    return f"{maze_assets_loc}/{meta['maze_name']}/matrix"


if __name__ == "__main__":
    main()
