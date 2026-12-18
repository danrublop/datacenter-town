"""Build the Stony Brook dev town from town.toml.

All art is our own, drawn in the original map's style: open ground (grass,
paths, lake, soil) is painted with rough edges by paint.py; buildings,
furniture, fences, crops and trees are drawn by sprites.py. Writes, under
environment/frontend_server/static_dirs/assets/stony_brook/:
  matrix/...                 the files maze.py reads
  visuals/stony_brook.json   Tiled map (+ tiles.png) for the frontend
  places.json                kind, owner, hours, rooms per place
  preview.png
and checks every room is reachable on foot.

  python3 scripts/town/build_town.py
"""
import json, math, os, random, tomllib
from collections import deque
from PIL import Image, ImageDraw
from paint import paint as paint_ground
from sprites import Art, SIZE

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "../../environment/frontend_server/static_dirs/assets/stony_brook")
T = 32
COLLISION_ID = "32125"   # must match collision_block_id in utils.py
# Home floor plans, drawn as text, walls included. # = wall, D = front door,
# t = bathroom, b = bedroom, . = living room / kitchen, : = inner doorway,
# space = outside (lets a house be an L or have a step). A wall with floor
# below it shows its face, so back walls are two rows deep. Objects are at
# (x, y) from the plan's top-left corner. `mirror = true` flips a plan.
HOMES = {
  "ell": {"rows": ["######      ",
                   "######      ",
                   "#bbbb#######",
                   "#bbbb#######",
                   "#bbbb:.....#",
                   "#bbbb#.....#",
                   "######.....#",
                   "#tt:.......#",
                   "#tt#.......#",
                   "#####DD#####"],
          "objects": [["bed", 1, 2], ["dresser", 3, 2], ["desk", 3, 5], ["fridge", 6, 4], ["stove", 7, 4],
                      ["dining table", 8, 6], ["sofa", 8, 8], ["toilet", 1, 7], ["sink", 2, 7]]},
  "step": {"rows": ["############",
                    "############",
                    "#bbbb#.....#",
                    "#bbbb#.....#",
                    "#bbbb:.....#",
                    "#bbbb#.....#",
                    "######..####",
                    "     #..:tt#",
                    "     #..#tt#",
                    "     #DD####"],
           "objects": [["bed", 1, 2], ["dresser", 3, 2], ["desk", 3, 5], ["fridge", 6, 2], ["stove", 7, 2],
                       ["sofa", 7, 5], ["dining table", 8, 3], ["toilet", 9, 7], ["sink", 10, 7]]},
  "wing": {"rows": ["#####DD#####",
                    "#####DD#####",
                    "#..........#",
                    "#..........#",
                    "#..........#",
                    "####:##:####",
                    "  #tt#bbbbb#",
                    "  #tt#bbbbb#",
                    "  ####bbbbb#",
                    "      ######"],
           "objects": [["fridge", 1, 2], ["stove", 2, 2], ["sofa", 8, 2], ["dining table", 8, 4],
                       ["bed", 9, 6], ["dresser", 6, 6], ["desk", 6, 8], ["toilet", 3, 6], ["sink", 3, 7]]},
  "nook": {"rows": ["###DD#######",
                    "###DD#######",
                    "#.....#bbbb#",
                    "#.....:bbbb#",
                    "#.....#bbbb#",
                    "#..####bbbb#",
                    "#..:tt######",
                    "#..#tt#     ",
                    "#######     "],
           "objects": [["fridge", 5, 2], ["dining table", 1, 3], ["stove", 1, 7], ["bed", 9, 2],
                       ["dresser", 7, 2], ["desk", 7, 5], ["toilet", 4, 6], ["sink", 5, 6]]},
}
ROOMS = {"t": "bathroom", "b": "bedroom"}


def rect_rows(w, h, door):
  """A plain rectangular building: two-row back wall, a two-tile door in the middle of one side."""
  rows = [["#"] * w, ["#"] * w] + [["#"] + ["."] * (w - 2) + ["#"] for _ in range(h - 3)] + [["#"] * w]
  mx, my = w // 2 - 1, 2 + (h - 3) // 2 - 1
  for x, y in {"bottom": [(mx, h - 1), (mx + 1, h - 1)], "top": [(mx, 0), (mx + 1, 0), (mx, 1), (mx + 1, 1)],
               "left": [(0, my), (0, my + 1)], "right": [(w - 1, my), (w - 1, my + 1)]}[door]:
    rows[y][x] = "D"
  return ["".join(r) for r in rows]


def build(cfg):
  W, H = cfg["width"], cfg["height"]
  ground = [["grass"] * W for _ in range(H)]
  block = [[False] * W for _ in range(H)]   # walls, water, trunks
  used = [[False] * W for _ in range(H)]    # keep trees off
  sec, arena, obj, spawn = {}, {}, {}, {}
  things, buildings, areas, trees, yards = [], [], [], [], []
  inside = lambda x, y: 0 <= x < W and 0 <= y < H

  def mark(x, y, g):
    if inside(x, y): ground[y][x] = g; used[y][x] = True

  def curve(pts, closed):
    """Catmull-Rom spline through the points, sampled densely."""
    P = [pts[-1]] + pts + pts[:2] if closed else [pts[0]] + pts + [pts[-1]]
    out = []
    for i in range(1, len(P) - 2):
      p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
      n = max(4, int(3 * math.dist(p1, p2)))
      for k in range(n):
        t = k / n
        out.append(tuple(0.5 * (2 * p1[j] + (-p0[j] + p2[j]) * t + (2 * p0[j] - 5 * p1[j] + 4 * p2[j] - p3[j]) * t * t
                                + (-p0[j] + 3 * p1[j] - 3 * p2[j] + p3[j]) * t ** 3) for j in (0, 1)))
    return out + ([] if closed else [tuple(pts[-1])])

  for r in cfg["road"]:
    rad = r["width"] / 2
    for cx, cy in curve(r["points"], r.get("loop", False)):
      for y in range(int(cy - rad) - 1, int(cy + rad) + 2):
        for x in range(int(cx - rad) - 1, int(cx + rad) + 2):
          if (x + 0.5 - cx) ** 2 + (y + 0.5 - cy) ** 2 <= rad * rad:
            mark(x, y, "road")
  # lake: an ellipse whose radius wobbles with angle, so the shore is irregular
  lk = cfg["lake"]
  lr = random.Random(cfg["seed"] + 7)
  waves = [(k, lr.uniform(0.08, 0.22), lr.uniform(0, 6.28)) for k in (2, 3, 5)]
  for y in range(H):
    for x in range(W):
      dx, dy = (x - lk["x"]) / lk["rx"], (y - lk["y"]) / lk["ry"]
      ang = math.atan2(dy, dx)
      if dx * dx + dy * dy <= (1 + sum(a * math.sin(k * ang + ph) for k, a, ph in waves)) ** 2:
        ground[y][x] = "water"; block[y][x] = used[y][x] = True

  places, arena_rows = {}, []
  def register(p, room):
    arena_rows.append((p["name"], room))
    places[p["name"]] = {k: p[k] for k in ("kind", "owner", "hours") if k in p} | {"rooms": [room]}

  def put_objects(p, ox, oy):
    for name, dx, dy in p.get("objects", []):
      sw, sh = SIZE[name]
      cells = [(xx, yy) for yy in range(oy + dy, oy + dy + sh) for xx in range(ox + dx, ox + dx + sw)]
      if any(ground[yy][xx] in ("water", "road") and ground[yy][xx] != p.get("ground") for xx, yy in cells):
        print(f"  skipped {name} at {dx},{dy} in {p['name']}: on water or a path"); continue
      for yy in range(oy + dy, oy + dy + sh):
        for xx in range(ox + dx, ox + dx + sw):
          obj[(xx, yy)] = name; used[yy][xx] = True
      if name in ("big tree", "tree"):   # its trunk blocks
        block[oy + dy + sh - 1][ox + dx + sw // 2] = block[oy + dy + sh - 1][ox + dx + sw // 2 - 1] = True
      things.append((name, ox + dx, oy + dy))

  def in_shape(a, x, y):
    """Lawns get a blobby outline (a squarish ellipse whose radius wobbles); other areas stay rectangular."""
    if a["ground"] != "lawn": return True
    dx = (x + 0.5 - a["x"] - a["w"] / 2) / (a["w"] / 2)
    dy = (y + 0.5 - a["y"] - a["h"] / 2) / (a["h"] / 2)
    ang = math.atan2(dy, dx)
    rr = 0.82 + sum(amp * math.sin(k * ang + ph) for k, amp, ph in a["_waves"]) * 0.6  # stays inside the box
    return math.hypot(dx, dy) <= rr

  # areas: ground = road (a paved square) | soil | lawn; fence / crops are optional
  for a in cfg.get("area", []):
    ar = random.Random(a["name"])
    a["_waves"] = [(k, ar.uniform(0.07, 0.15), ar.uniform(0, 6.28)) for k in (2, 3, 5, 9)]
    room = a.get("room", a["name"].split()[-1].lower())
    for y in range(a["y"], a["y"] + a["h"]):
      for x in range(a["x"], a["x"] + a["w"]):
        if ground[y][x] not in ("road", "water") and in_shape(a, x, y):   # paths and the lake stay
          mark(x, y, a["ground"])
        sec[(x, y)], arena[(x, y)] = a["name"], room
    put_objects(a, a["x"], a["y"])
    areas.append(a)
    register(a, room)

  for p in cfg["place"]:
    if "plan" in p:   # a home from HOMES
      plan = HOMES[p["plan"]]
      rows, objs = plan["rows"], [list(o) for o in plan["objects"]]
      if p.get("mirror"):
        rows = [r[::-1] for r in rows]
        objs = [[n, len(rows[0]) - x - SIZE[n][0], y] for n, x, y in objs]
    else:             # a plain rectangle; its objects are given from the first floor tile
      rows = rect_rows(p["w"], p["h"], p.get("door", "bottom"))
      objs = [[n, x + 1, y + 2] for n, x, y in p.get("objects", [])]
    x0, y0 = p["x"], p["y"]
    p["w"], p["h"] = len(rows[0]), len(rows)
    x1, y1 = x0 + p["w"] - 1, y0 + p["h"] - 1
    room = p.get("room", "living room" if p.get("kind") == "home" else "main room")
    grid, doors = {}, []
    for j, row in enumerate(rows):
      for i, ch in enumerate(row):
        if ch == " ": continue
        x, y = x0 + i, y0 + j
        grid[(x, y)] = ch
        for yy in (y - 1, y, y + 1):
          for xx in (x - 1, x, x + 1):
            if inside(xx, yy): used[yy][xx] = True
        if ch == "#":
          ground[y][x] = "wall"; block[y][x] = True
        else:
          ground[y][x] = "floor"; sec[(x, y)] = p["name"]; arena[(x, y)] = ROOMS.get(ch, room)
          if ch == "D": doors.append((x, y))
    register(p, room)
    for r in sorted({arena[t] for t in grid if grid[t] != "#"} - {room}):
      arena_rows.append((p["name"], r)); places[p["name"]]["rooms"].append(r)
    p["objects"] = objs
    put_objects(p, x0, y0)
    p["grid"] = grid
    buildings.append(p)
    # path from the front door to the nearest road, the shortest way round
    out = [(n, (n[0] - d[0], n[1] - d[1])) for d in doors for n in ((d[0] + 1, d[1]), (d[0] - 1, d[1]), (d[0], d[1] + 1), (d[0], d[1] - 1))
           if n not in grid and inside(*n)]
    start, step = out[0]
    prev, q = {start: None}, deque([start])
    while q:
      c = q.popleft()
      if ground[c[1]][c[0]] == "road": break
      for n in ((c[0] + 1, c[1]), (c[0] - 1, c[1]), (c[0], c[1] + 1), (c[0], c[1] - 1)):
        if inside(*n) and n not in prev and not block[n[1]][n[0]] and ground[n[1]][n[0]] not in ("floor", "wall") \
           and not obj.get(n) and len(prev) < 4000:
          prev[n] = c; q.append(n)
    else:
      raise SystemExit(f"{p['name']}: no road reachable from the door")
    vertical = step[0] == 0
    while c:
      mark(c[0], c[1], "road")
      w2 = (c[0] + 1, c[1]) if vertical else (c[0], c[1] + 1)   # two tiles wide like the doorway
      if w2 not in grid: mark(*w2, "road")
      c = prev[c]
    if p.get("kind") == "home":
      # a small backyard behind the house (the side away from the door): veg patch or flower bed
      bh, top_door = 4, step == (0, -1)
      yy0 = y1 + 2 if top_door else y0 - bh - 1
      xs = range(x0 + 1, x1)
      yard = {"x": x0 + 1, "y": yy0, "w": p["w"] - 2, "h": bh, "fence": True,
              "crops": len(yards) % 2 == 0, "flowers": len(yards) % 2 == 1}
      if all(inside(x, y) and ground[y][x] == "grass" and not used[y][x] for y in range(yy0, yy0 + bh) for x in xs):
        for y in range(yy0, yy0 + bh):
          for x in xs:
            mark(x, y, "soil" if yard["crops"] else "grass")
            sec[(x, y)], arena[(x, y)], obj[(x, y)] = p["name"], "backyard", "garden bed"
        arena_rows.append((p["name"], "backyard")); places[p["name"]]["rooms"].append("backyard")
        yards.append(yard)
      # the owner spawns on the floor just below the bed
      bx, by = min((x, y) for (x, y), o in obj.items() if o == "bed" and sec.get((x, y)) == p["name"])
      spawn[(bx, by + SIZE["bed"][1])] = (p["name"], "bedroom", p["owner"])

  # trees (2x2): a thick belt round the edge, a few on open grass
  rnd = random.Random(cfg["seed"]); belt = cfg["border"]
  def free(x, y, pad):
    return all(inside(xx, yy) and not used[yy][xx] and ground[yy][xx] == "grass"
               for yy in range(y - pad, y + 2 + pad) for xx in range(x - pad, x + 2 + pad))
  for y in range(0, H - 1):
    for x in range(0, W - 1):
      edge = min(x, y, W - 2 - x, H - 2 - y)
      if rnd.random() < (0.5 if edge < belt else cfg["tree_density"]) and free(x, y, 0 if edge < belt else 2):
        for yy in (y, y + 1):
          for xx in (x, x + 1):
            used[yy][xx] = True
        block[y + 1][x] = block[y + 1][x + 1] = True
        trees.append((x, y))

  # --- paint ground, then draw everything else on top, then double the pixels ---
  # walls get grass under them: the wall art covers only the part next to the floor
  base = paint_ground(W, H, [["grass" if g == "wall" else g for g in row] for row in ground], cfg["seed"]).convert("RGBA")
  over = Image.new("RGBA", base.size)
  art = Art(base, over, cfg["seed"])
  for a in areas:
    if a.get("crops"): art.crops(a)
    if a.get("fence"): art.fence(a)
  for a in yards:
    art.crops(a) if a["crops"] else art.flowerbed(a)
    art.fence(a)
  # greenery: bushes, flower patches and rocks on open grass
  for y in range(H):
    for x in range(W):
      if ground[y][x] == "grass" and not used[y][x]:
        r = rnd.random()
        if r < 0.035: art.bush(x * 16, y * 16)
        elif r < 0.07: art.flower_patch(x * 16, y * 16)
        elif r < 0.078: art.rock(x * 16, y * 16)
  for b in buildings:
    art.building(b)
  for name, x, y in sorted(things, key=lambda t: t[2]):
    art.thing(name, x, y)
  for x, y in sorted(trees, key=lambda t: t[1]):
    art.tree(x * 16, y * 16, 32, 32)
  base = base.resize((W * T, H * T), Image.NEAREST)
  over = over.resize((W * T, H * T), Image.NEAREST)

  write(cfg, W, H, block, sec, arena, obj, spawn, arena_rows, places, base, over)
  check_reachable(W, H, ground, block, sec)
  img = base.copy(); img.alpha_composite(over)
  return places, img


def write(cfg, W, H, block, sec, arena, obj, spawn, arena_rows, places, base, over):
  for d in ("matrix/maze", "matrix/special_blocks", "visuals"):
    os.makedirs(f"{OUT}/{d}", exist_ok=True)
  world = cfg["world"]
  json.dump({"world_name": world, "maze_width": W, "maze_height": H, "sq_tile_size": T, "special_constraint": ""},
            open(f"{OUT}/matrix/maze_meta_info.json", "w"), indent=1)
  ids = lambda vals: {v: str(i + 1) for i, v in enumerate(dict.fromkeys(vals))}
  sid, aid = ids(n for n, _ in arena_rows), ids(arena_rows)
  oid, pid = ids(sorted(set(obj.values()))), ids(spawn.values())
  rows = {"world": [["1", world]],
          "sector": [[v, world, k] for k, v in sid.items()],
          "arena": [[v, world, k[0], k[1]] for k, v in aid.items()],
          "game_object": [[v, world, "<all>", k] for k, v in oid.items()],
          "spawning_location": [[v, world, k[0], k[1], f"{k[2]} sp"] for k, v in pid.items()]}
  for fn, rs in rows.items():
    open(f"{OUT}/matrix/special_blocks/{fn}_blocks.csv", "w").write("\n".join(", ".join(r) for r in rs))
  # The pathfinder blocks tiles whose value is utils.collision_block_id (the original map's 32125).
  grids = {"collision": lambda x, y: COLLISION_ID if block[y][x] else "0",
           "sector": lambda x, y: sid.get(sec.get((x, y)), "0"),
           "arena": lambda x, y: aid.get((sec.get((x, y)), arena.get((x, y))), "0"),
           "game_object": lambda x, y: oid.get(obj.get((x, y)), "0"),
           "spawning_location": lambda x, y: pid.get(spawn.get((x, y)), "0")}
  for fn, f in grids.items():
    open(f"{OUT}/matrix/maze/{fn}_maze.csv", "w").write(", ".join(f(x, y) for y in range(H) for x in range(W)))

  # cut the two images into tiles; identical tiles share one id
  uniq, layers = {}, {}
  for lname, im in (("Bottom Ground", base), ("Foreground L1", over)):
    data = []
    for i in range(W * H):
      t = im.crop(((i % W) * T, (i // W) * T, (i % W + 1) * T, (i // W + 1) * T))
      data.append(0 if t.getbbox() is None else uniq.setdefault(t.tobytes(), (len(uniq) + 1, t))[0])
    layers[lname] = data
  cols = 64
  sheet = Image.new("RGBA", (cols * T, -(-len(uniq) // cols) * T))
  for g, t in uniq.values():
    sheet.paste(t, (((g - 1) % cols) * T, ((g - 1) // cols) * T))
  sheet.save(f"{OUT}/visuals/tiles.png")
  tmj = {"width": W, "height": H, "tilewidth": T, "tileheight": T, "orientation": "orthogonal",
         "renderorder": "right-down", "type": "map", "infinite": False,
         "tilesets": [{"name": "stony_brook", "firstgid": 1, "image": "tiles.png", "tilewidth": T, "tileheight": T,
                       "tilecount": len(uniq), "columns": cols, "imagewidth": sheet.width,
                       "imageheight": sheet.height, "margin": 0, "spacing": 0}],
         "layers": [{"name": n, "type": "tilelayer", "width": W, "height": H, "x": 0, "y": 0, "opacity": 1,
                     "visible": True, "id": i + 1, "data": d} for i, (n, d) in enumerate(layers.items())]}
  json.dump(tmj, open(f"{OUT}/visuals/stony_brook.json", "w"))
  json.dump(places, open(f"{OUT}/places.json", "w"), indent=1)
  open(f"{OUT}/rules.txt", "w").write(rules_text(cfg, places))


def hours_text(h):
  if h == "always": return "open at all times"
  a, b = (int(v) for v in h.split("-"))
  fmt = lambda v: f"{(v - 1) % 12 + 1}{'am' if v < 12 or v == 24 else 'pm'}"
  return f"open {fmt(a)} to {fmt(b)}"


def rules_text(cfg, places):
  """The town's rules as handed to the residents: customs, opening hours, whose home is whose."""
  lines = [f"{cfg['world']} town rules",
           "These are the town's customs. Nothing physically stops you from breaking them,",
           "but other residents may notice, and it can change how they see you.", "", "Customs"]
  lines += [f"- {c}" for c in cfg.get("rules", {}).get("customs", [])]
  lines += ["", "Opening hours"]
  lines += [f"- {n}: {hours_text(p['hours'])}." for n, p in places.items() if p.get("hours") and p["hours"] != "always"]
  lines += ["", "Homes"]
  lines += [f"- {n} is {p['owner']}'s home." for n, p in places.items() if p.get("kind") == "home"]
  lines += [f"- {n} belongs to {p['owner']}." for n, p in places.items() if p.get("kind") == "workplace"]
  return "\n".join(lines) + "\n"


def check_reachable(W, H, ground, block, sec):
  """Every room must be reachable on foot from the roads."""
  start = next((x, y) for y in range(H) for x in range(W) if ground[y][x] == "road" and not block[y][x])
  seen, q = {start}, deque([start])
  while q:
    x, y = q.popleft()
    for n in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
      if 0 <= n[0] < W and 0 <= n[1] < H and n not in seen and not block[n[1]][n[0]]:
        seen.add(n); q.append(n)
  cut = [t for t in sec if t not in seen and not block[t[1]][t[0]]]
  if cut: print("  cut off:", sorted(cut)[:12], len(cut))
  missing = sorted({sec[t] for t in cut})
  assert not missing, f"unreachable: {missing}"


def preview(img, cfg, path, scale=0.5):
  can = img.resize((int(img.width * scale), int(img.height * scale)), Image.NEAREST)
  d = ImageDraw.Draw(can)
  for p in cfg["place"] + cfg.get("area", []):
    d.text((p["x"] * T * scale, (p["y"] - 0.8) * T * scale), p["name"], fill="white",
           stroke_width=2, stroke_fill=(58, 58, 80))
  can.save(path)


if __name__ == "__main__":
  cfg = tomllib.load(open(os.path.join(HERE, "town.toml"), "rb"))
  places, img = build(cfg)
  preview(img, cfg, f"{OUT}/preview.png")
  print(f"wrote {os.path.normpath(OUT)}: {len(places)} places, all reachable")
