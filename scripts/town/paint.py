"""Paint the town pixel by pixel in the original map's style (CuteRPG palette),
with hand-drawn wobble so nothing is perfectly straight.

Painted at 16 px per tile (build_town.py doubles it to 32 px, so pixels are
chunky like the original art). Only open ground is painted here; buildings,
furniture and trees are drawn on top by sprites.py.
"""
import math, random
from PIL import Image

R = 16
P = dict(  # colours sampled from the original tilesets
  grass=(152, 255, 106), grass_d=(131, 222, 109), grass_dd=(110, 196, 96),
  lawn=(136, 230, 104), lawn_d=(116, 206, 96),
  sand=(255, 253, 149), sand_e=(222, 214, 140), sand_d=(244, 236, 132),
  soil=(232, 152, 100), soil_d=(190, 116, 76), soil_l=(255, 171, 114),
  plaza=(236, 230, 204), plaza_d=(204, 196, 170), plaza_l=(246, 242, 222),
  water=(140, 172, 220), water_l=(170, 198, 232), water_d=(124, 156, 208), foam=(214, 234, 240),
  wood=(232, 180, 120), wood_d=(204, 148, 94), wood_l=(244, 198, 140),
  tile=(232, 232, 168), tile_l=(240, 240, 200), tile_d=(213, 204, 150),
  grey=(212, 210, 198), grey_l=(226, 224, 214), grey_d=(180, 176, 166),
  cap=(248, 248, 248), face=(212, 210, 198), face_d=(193, 189, 178), base=(164, 161, 155), ink=(58, 58, 80),
  leaf_l=(131, 222, 109), leaf=(123, 193, 127), leaf_d=(109, 171, 143), leaf_dd=(87, 136, 134), leaf_ink=(45, 76, 37),
  trunk=(209, 88, 66), trunk_d=(102, 69, 20),
)
FLOORS = {"floor", "wall"}  # left unpainted; sprites.py draws buildings
FLOWERS = [(255, 255, 255), (255, 216, 127), (255, 105, 50), (240, 150, 200)]
BLANKETS = [(120, 170, 230), (230, 120, 130), (150, 200, 140), (240, 200, 110), (180, 150, 220)]
ITEMS = [(230, 90, 80), (90, 150, 230), (250, 210, 90), (120, 200, 120), (240, 150, 70), (200, 120, 200)]


def wobble(seed, amp):
  rnd = random.Random(seed)
  waves = [(rnd.uniform(0.05, 0.18), rnd.uniform(0.05, 0.18), rnd.uniform(0, 6.3)) for _ in range(3)]
  return lambda x, y: amp * sum(math.sin(x * a + y * b + c) for a, b, c in waves) / 3


def paint(W, H, ground, seed):
  rnd = random.Random(seed)
  w, h = W * R, H * R
  img = Image.new("RGB", (w, h), P["grass"])
  px = img.load()

  # --- ground: material per pixel, edges wobbled (buildings stay crisp) ---
  # each material's tile mask, blurred into a soft field; the strongest field wins
  # per pixel, nudged by wobble noise, so edges come out round and uneven
  from PIL import ImageFilter
  fx, fy = wobble(seed, 4), wobble(seed + 1, 0.18)
  mats = sorted({m for row in ground for m in row} - FLOORS)
  fields = {}
  for m in mats:
    mk = Image.new("L", (W, H))
    mk.putdata([255 if ground[y][x] == m else 0 for y in range(H) for x in range(W)])
    fields[m] = mk.resize((w, h), Image.BILINEAR).filter(ImageFilter.GaussianBlur(5)).load()
  mat = [[None] * w for _ in range(h)]
  for y in range(h):
    for x in range(w):
      m = ground[y // R][x // R]
      if m not in FLOORS:
        n = fy(x, y)
        best = max(mats, key=lambda k: fields[k][x, y] * (1 + (n if k != "grass" else -n)))
        if fields[best][x, y] > 0:
          m = best
      mat[y][x] = m

  def at(x, y):
    return mat[y][x] if 0 <= x < w and 0 <= y < h else None

  def edge(x, y, m, r=1):
    return any(at(x + dx, y + dy) not in (m, None) for dx in range(-r, r + 1) for dy in range(-r, r + 1))

  for y in range(h):
    for x in range(w):
      m = mat[y][x]
      if m in FLOORS:
        continue
      r = rnd.random()
      if m == "grass":
        c = P["grass"]
        if any(at(x + dx, y + dy) == "water" for dx in (-1, 0, 1) for dy in (-1, 0, 1)):
          c = P["grass_dd"]
      elif m == "lawn":
        c = P["lawn_d"] if edge(x, y, m) and r < 0.7 else P["lawn"]
      elif m == "road":
        c = P["sand_e"] if edge(x, y, m) else (P["sand_d"] if edge(x, y, m, 2) and r < 0.5 else P["sand"])
        if r < 0.006: c = P["sand_e"]
      elif m == "water":
        c = P["foam"] if edge(x, y, m) else (P["water_l"] if edge(x, y, m, 2) else P["water"])
        if c == P["water"] and fx(x * 3, y * 5) > 1.5: c = P["water_d"]
      elif m == "soil":
        c = P["soil_d"] if edge(x, y, m) or (y % 5 == 0 and r < 0.85) else P["soil"]
      elif m == "plaza":
        row = y // 4
        mortar = y % 4 == 0 or (x + row * 3) % 7 == 0
        c = P["plaza_d"] if mortar or edge(x, y, m) else (P["plaza_l"] if (x // 7 + row) % 3 == 0 else P["plaza"])
      else:
        c = P["grass"]
      px[x, y] = c
  # grass tufts and flowers
  for _ in range(W * H * 2):
    x, y = rnd.randrange(1, w - 1), rnd.randrange(1, h - 1)
    if mat[y][x] in ("grass", "lawn") and mat[y - 1][x] == mat[y][x]:
      d = P["grass_d"] if mat[y][x] == "grass" else P["lawn_d"]
      px[x, y] = d; px[x - 1, y - 1] = d; px[x + 1, y - 1] = d
  for _ in range(W * H // 10):
    x, y = rnd.randrange(1, w - 1), rnd.randrange(1, h - 1)
    if mat[y][x] == "grass" and mat[y + 1][x] == "grass":
      px[x, y] = rnd.choice(FLOWERS); px[x, y + 1] = P["grass_dd"]
  # water ripples
  for _ in range(W * H // 12):
    x, y = rnd.randrange(2, w - 5), rnd.randrange(2, h - 2)
    if all(mat[y][x + i] == "water" and not edge(x + i, y, "water", 2) for i in range(4)):
      for i in range(rnd.randint(2, 4)): px[x + i, y] = P["water_l"]

  return img
