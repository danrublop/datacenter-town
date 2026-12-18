"""Our own pixel art for the town, drawn in the original map's style: ink
outlines, a lit top face and a darker front, the CuteRPG palette.

Everything is drawn at 16 px per tile onto `base` (under agents) or `over`
(over agents: wall tops, tree canopies). Sizes are in tiles.
"""
import math, random
from PIL import Image, ImageChops, ImageDraw, ImageFilter
from paint import P, R

INK = P["ink"]
SAGE = ((120, 152, 138), (100, 130, 118), (82, 106, 96))   # home wall face, its shadow, skirting
FLOOR = dict(f=(229, 185, 114), l=(255, 216, 153), d=(178, 137, 71), m=(216, 175, 108))
WOOD, WOOD_L, WOOD_D = (214, 150, 92), (236, 182, 120), (160, 100, 56)
BLANKETS = [(120, 170, 230), (230, 120, 130), (150, 200, 140), (240, 200, 110), (180, 150, 220)]
ITEMS = [(230, 90, 80), (90, 150, 230), (250, 210, 90), (120, 200, 120), (240, 150, 70), (200, 120, 200)]
FLOWERS = [(255, 255, 255), (255, 216, 127), (255, 105, 50), (240, 150, 200), (200, 120, 230)]
dark = lambda c, k=0.8: tuple(int(v * k) for v in c)
light = lambda c, k=28: tuple(min(255, v + k) for v in c)


class Art:
  def __init__(self, base, over, seed):
    self.base, self.over = base, over
    self.d, self.o = ImageDraw.Draw(base), ImageDraw.Draw(over)
    self.rnd = random.Random(seed)

  def rect(self, x0, y0, x1, y1, c, d=None):
    (d or self.d).rectangle([x0, y0, x1, y1], fill=c)

  def box(self, x0, y0, x1, y1, top, front=None, fh=3, d=None):
    """An outlined block seen from above-front: lit top, darker front band."""
    d = d or self.d
    d.rectangle([x0, y0, x1, y1], fill=top, outline=INK)
    d.line([x0 + 1, y0 + 1, x1 - 1, y0 + 1], fill=light(top))
    if front and fh:
      d.rectangle([x0 + 1, y1 - fh, x1 - 1, y1 - 1], fill=front)
      d.line([x0 + 1, y1 - fh - 1, x1 - 1, y1 - fh - 1], fill=INK)

  # --- buildings ---
  def building(self, b):
    """Any shape from its tile grid, walls the original's way: a wall with floor below shows its
    face (white cap, then the face, skirting); every other wall is a thin white cap hugging the floor,
    with a strip of wall colour on the room side of side walls."""
    grid, d = b["grid"], self.d
    face, face_d, skirt = SAGE if b.get("kind") == "home" else (P["face"], P["face_d"], P["base"])
    floor = {t for t, ch in grid.items() if ch != "#"}
    room = {t for t, ch in grid.items() if ch not in "#D"}          # doors don't raise wall faces
    wall = {t for t, ch in grid.items() if ch == "#"}
    low = {(x, y) for x, y in wall if (x, y + 1) in room}             # face down to the floor
    up = {(x, y) for x, y in wall if (x, y + 1) in low}               # cap and top of a two-row face
    for row in (low, up):   # a wall tile between two face tiles is part of that face
      row |= {(x, y) for x, y in wall if (x - 1, y) in row and (x + 1, y) in row}
    up -= low
    thin = wall - low - up
    near = lambda x, y: [(x + i, y + j) for i in (-1, 0, 1) for j in (-1, 0, 1)]
    inner = {t for t in thin if all(n in grid for n in near(*t))}  # partitions inside the building
    xs = [x for x, _ in grid]; ys = [y for _, y in grid]
    OX, OY = (min(xs) - 1) * R, (min(ys) - 1) * R
    MW, MH = (max(xs) - min(xs) + 3) * R, (max(ys) - min(ys) + 3) * R
    def m(): return Image.new("L", (MW, MH), 0)
    def fill(mask, t, y0=0, y1=R - 1, x0=0, x1=R - 1):
      ImageDraw.Draw(mask).rectangle([t[0] * R - OX + x0, t[1] * R - OY + y0, t[0] * R - OX + x1, t[1] * R - OY + y1], fill=255)
    fm, facem, capm, thinm = m(), m(), m(), m()
    for t in room | inner: fill(fm, t)
    for t in up: fill(capm, t, 0, 4); fill(facem, t, 5)
    for t in low:
      if (t[0], t[1] - 1) in up: fill(facem, t)
      else: fill(capm, t, 0, 4); fill(facem, t, 5)
    for t in thin - inner: fill(thinm, t)
    # outside walls: a 6px cap on the room side
    src = ImageChops.lighter(ImageChops.lighter(fm, facem), capm)
    capm = ImageChops.lighter(capm, ImageChops.multiply(src.filter(ImageFilter.MaxFilter(13)), thinm))
    # inside walls: an 8px band down the middle, with arms to the walls it joins
    for x, y in inner:
      fill(capm, (x, y), 4, 11, 4, 11)
      if (x - 1, y) in wall: fill(capm, (x, y), 4, 11, 0, 11)
      if (x + 1, y) in wall: fill(capm, (x, y), 4, 11, 4, R - 1)
      if (x, y - 1) in wall: fill(capm, (x, y), 0, 11, 4, 11)
      if (x, y + 1) in wall: fill(capm, (x, y), 4, R - 1, 4, 11)
    F, FA, C = fm.load(), facem.load(), capm.load()
    # floors: planks, bathroom tiles, a mat at the front door
    for (x, y), ch in grid.items():
      if ch == "t": self.tiles(x * R, y * R)
      elif ch != "#" or (x, y) in inner: self.planks(x * R, y * R)
    # faces
    for x, y in low | up:
      X, Y = x * R, y * R
      for yy in range(R):
        for xx in range(R):
          if FA[X - OX + xx, Y - OY + yy]: self.base.putpixel((X + xx, Y + yy), face)
    for x, y in low:
      X, Y = x * R, y * R
      self.rect(X, Y + R - 3, X + R - 1, Y + R - 2, skirt); d.line([X, Y + R - 1, X + R - 1, Y + R - 1], fill=INK)
      if (x, y - 1) not in up: self.rect(X, Y + 5, X + R - 1, Y + 6, face_d)
    for x, y in up:
      X, Y = x * R, y * R
      self.rect(X, Y + 5, X + R - 1, Y + 6, face_d)
      if x % 2 == 0: d.line([X + 4, Y + 9, X + 4, Y + 2 * R - 4], fill=light(face_d, 8))
    # side strips: wall colour on the room side of a thin wall, 3px wide
    for py in range(MH):
      for px in range(MW):
        if F[px, py] and not C[px, py]:
          for k in (1, 2, 3):
            if (px - k >= 0 and C[px - k, py] and not F[px - k, py]) or (px + k < MW and C[px + k, py] and not F[px + k, py]):
              self.base.putpixel((OX + px, OY + py), face_d if k == 1 else face); break
    # caps: white, outlined in ink wherever they meet anything else
    for py in range(MH):
      for px in range(MW):
        if C[px, py]:
          edge = any(not (0 <= px + dx < MW and 0 <= py + dy < MH and C[px + dx, py + dy])
                     for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)))
          self.base.putpixel((OX + px, OY + py), INK if edge else P["cap"])
    self.wall_decor(b, up)
    for x, y in [t for t, ch in grid.items() if ch == "D"]:
      X, Y = x * R, y * R
      if (x, y + 1) not in grid: self.rect(X, Y + R - 3, X + R - 1, Y + R - 1, P["soil_d"])
      if (x, y - 1) not in grid: self.rect(X, Y, X + R - 1, Y + 2, P["soil_d"])
      if (x - 1, y) not in grid: self.rect(X, Y, X + 2, Y + R - 1, P["soil_d"])
      if (x + 1, y) not in grid: self.rect(X + R - 3, Y, X + R - 1, Y + R - 1, P["soil_d"])
    # the top row of each back wall draws over agents
    for x, y in up:
      self.over.paste(self.base.crop((x * R, y * R, x * R + R, y * R + R)), (x * R, y * R))

  def planks(self, X, Y):
    for y in range(Y, Y + R):
      row, ry = y // 5, y % 5
      for x in range(X, X + R):
        c = FLOOR["m"] if ry == 4 else FLOOR["f"]
        if ry == 4 and (x + row * 8) % 16 < 4: c = FLOOR["d"]
        if ry == 0: c = FLOOR["l"] if (x + row * 5) % 13 else FLOOR["f"]
        self.base.putpixel((x, y), c)

  def tiles(self, X, Y):
    """Pale patterned bathroom tiles, like the original's."""
    a, l, dk = (232, 232, 168), (240, 240, 200), (224, 216, 152)
    for y in range(Y, Y + R):
      for x in range(X, X + R):
        u, v = (x // 4) % 4, (y // 4) % 4
        c = l if (u + v) % 2 else a
        if (u == 1 and v in (1, 2)) or (v == 1 and u == 2): c = dk
        self.base.putpixel((x, y), c)

  def wall_decor(self, b, up):
    """Windows (or menus, goods, a board) along the outside back walls."""
    d, rnd = self.d, self.rnd
    kind = b.get("decor", "window")
    outside = sorted(t for t in up if (t[0], t[1] - 1) not in b["grid"])
    runs = []
    for t in outside:
      if runs and runs[-1][-1] == (t[0] - 1, t[1]): runs[-1].append(t)
      else: runs.append([t])
    for run in runs:
      X0, X1, Y0 = run[0][0] * R, run[-1][0] * R + R - 1, run[0][1] * R
      for x in range(X0 + 8, X1 - 12, {"window": 24, "menu": 40, "goods": 20, "board": 60}[kind]):
        if kind == "window":
          self.rect(x, Y0 + 10, x + 11, Y0 + 21, INK); self.rect(x + 1, Y0 + 11, x + 10, Y0 + 20, (176, 220, 242))
          d.line([x + 6, Y0 + 11, x + 6, Y0 + 20], fill=INK); d.line([x + 1, Y0 + 15, x + 10, Y0 + 15], fill=INK)
          self.rect(x + 2, Y0 + 12, x + 3, Y0 + 13, (236, 248, 255))
        elif kind == "menu":
          self.box(x, Y0 + 9, x + 13, Y0 + 21, (60, 80, 70))
        elif kind == "board":
          self.box(x, Y0 + 8, x + 26, Y0 + 22, (60, 90, 76))
          for yy in (Y0 + 11, Y0 + 14, Y0 + 17): d.line([x + 3, yy, x + 3 + rnd.randint(8, 20), yy], fill=(230, 230, 220))
        elif kind == "goods":
          for i in range(4): self.rect(x + i * 4, Y0 + 12, x + i * 4 + 2, Y0 + 17, rnd.choice(ITEMS))
          d.line([x - 1, Y0 + 11, x + 15, Y0 + 11], fill=WOOD_D)

  # --- furniture: draw(name, x, y) in tiles ---
  def thing(self, name, tx, ty):
    X, Y = tx * R, ty * R
    w, h = SIZE[name]
    getattr(self, "f_" + name.replace(" ", "_"))(X, Y, w * R, h * R)

  def f_bed(self, X, Y, W, H):
    c = self.rnd.choice(BLANKETS)
    self.box(X + 2, Y + 1, X + W - 3, Y + H - 2, WOOD_L, WOOD_D, 2)
    self.box(X + 2, Y + 1, X + W - 3, Y + 5, WOOD, None)
    self.box(X + 5, Y + 7, X + W - 6, Y + 11, (250, 250, 250), (220, 220, 228), 1)
    self.box(X + 3, Y + 13, X + W - 4, Y + H - 4, c, dark(c), 3)
    self.d.line([X + 4, Y + 15, X + W - 5, Y + 15], fill=light(c, 40))

  def f_desk(self, X, Y, W, H):
    self.box(X + 1, Y + 2, X + W - 2, Y + H - 3, WOOD_L, WOOD_D, 5)
    self.rect(X + 4, Y + 4, X + 9, Y + 6, (250, 250, 250)); self.rect(X + W - 8, Y + 3, X + W - 5, Y + 6, (250, 216, 127))
    self.d.line([X + W - 7, Y + 7, X + W - 6, Y + 7], fill=INK)

  def f_dresser(self, X, Y, W, H):
    self.box(X + 1, Y + 1, X + W - 2, Y + H - 2, WOOD, WOOD_D, 8)
    for yy in (Y + H - 8, Y + H - 5):
      self.d.line([X + 3, yy, X + W - 4, yy], fill=INK)
      for xx in (X + W // 4, X + 3 * W // 4): self.d.point([xx, yy + 1], fill=(250, 216, 127))

  def f_fridge(self, X, Y, W, H):
    self.box(X + 1, Y + 1, X + W - 2, Y + H - 2, (240, 242, 246), (206, 208, 218), 14)
    self.d.line([X + W - 5, Y + 8, X + W - 5, Y + 12], fill=INK); self.d.line([X + W - 5, Y + H - 11, X + W - 5, Y + H - 6], fill=INK)

  def f_stove(self, X, Y, W, H):
    self.box(X, Y + 1, X + W - 1, Y + H - 2, (222, 222, 228), (184, 184, 196), 5)
    for xx in (X + 4, X + 11, X + 20):
      self.d.ellipse([xx, Y + 3, xx + 4, Y + 6], fill=(70, 70, 86))
    self.rect(X + W - 9, Y + 3, X + W - 3, Y + 6, (150, 190, 220))

  def f_cafe_counter(self, X, Y, W, H):
    self.box(X, Y + 2, X + W - 1, Y + H - 2, P["face"], WOOD_D, 6)
    for x in range(X + 4, X + W - 6, 9):
      self.box(x, Y + 3, x + 3, Y + 6, (250, 250, 250), (210, 210, 220), 1)
    self.box(X + W - 9, Y, X + W - 3, Y + 5, (80, 80, 96), None)

  def f_cafe_table(self, X, Y, W, H):
    cy = Y + H // 2
    for x, c in ((X + 1, (220, 80, 70)), (X + W - 8, (240, 200, 80))):
      self.box(x, cy - 6, x + 6, cy + 3, c, dark(c), 3)
    self.box(X + 9, cy - 9, X + W - 10, cy + 5, WOOD_L, WOOD_D, 4)
    self.rect(X + 13, cy - 6, X + 15, cy - 4, (250, 250, 250))

  def f_market_counter(self, X, Y, W, H):
    self.box(X, Y + 3, X + W - 1, Y + H - 2, P["face"], (120, 150, 190), 8)
    self.box(X + 4, Y + 1, X + 12, Y + 7, (80, 80, 96), None)

  def f_shelf(self, X, Y, W, H):
    self.box(X + 1, Y, X + W - 2, Y + H - 1, (226, 226, 232), (190, 190, 200), 2)
    for yy in (Y + 2, Y + 7):
      for x in range(X + 3, X + W - 4, 3):
        self.rect(x, yy, x + 1, yy + 3, self.rnd.choice(ITEMS))

  def f_produce(self, X, Y, W, H):
    for x in range(X + 1, X + W - 2, W // 2):
      self.box(x, Y + 4, x + W // 2 - 2, Y + H - 2, WOOD, WOOD_D, 4)
      c = self.rnd.choice(ITEMS)
      for i in range(6): self.rect(x + 2 + i % 3 * 3, Y + 5 + i // 3 * 2, x + 3 + i % 3 * 3, Y + 6 + i // 3 * 2, c)

  def f_pool_table(self, X, Y, W, H):
    self.box(X + 1, Y + 2, X + W - 2, Y + H - 3, WOOD_D, dark(WOOD_D), 3)
    self.rect(X + 4, Y + 5, X + W - 5, Y + H - 8, (64, 150, 116))
    for x, y in ((X + 4, Y + 5), (X + W - 5, Y + 5), (X + 4, Y + H - 8), (X + W - 5, Y + H - 8)):
      self.d.point([x, y], fill=INK)
    for i, c in enumerate(ITEMS[:4]): self.rect(X + 14 + i * 3, Y + 12, X + 15 + i * 3, Y + 13, c)
    self.rect(X + 10, Y + 13, X + 11, Y + 14, (250, 250, 250))

  def f_weights(self, X, Y, W, H):
    self.box(X + 6, Y + 5, X + W - 7, Y + H - 4, (60, 80, 140), (40, 56, 100), 3)
    for x in (X + 2, X + W - 6):
      self.box(x, Y + 3, x + 3, Y + H - 4, (90, 90, 104), None)
    self.d.line([X + 4, Y + 7, X + W - 5, Y + 7], fill=(150, 150, 160))

  def f_sofa(self, X, Y, W, H):
    c = self.rnd.choice(BLANKETS)
    self.box(X + 1, Y + 1, X + W - 2, Y + H - 2, dark(c, 0.85), dark(c, 0.7), 4)
    for x in (X + 4, X + W // 2 + 1):
      self.box(x, Y + 4, x + W // 2 - 6, Y + H - 6, c, None)

  def f_plant(self, X, Y, W, H):
    self.box(X + 5, Y + 9, X + 10, Y + 14, (200, 110, 70), (160, 80, 50), 2)
    self.d.ellipse([X + 2, Y + 1, X + 13, Y + 10], fill=P["leaf"], outline=P["leaf_ink"])
    self.d.point([X + 5, Y + 3], fill=P["leaf_l"])

  def f_bench(self, X, Y, W, H):
    for x in (X + 3, X + W - 5): self.rect(x, Y + 8, x + 1, Y + 13, WOOD_D)
    self.box(X + 1, Y + 4, X + W - 2, Y + 10, WOOD_L, WOOD, 2)
    self.d.line([X + 2, Y + 7, X + W - 3, Y + 7], fill=WOOD_D)

  def f_flowers(self, X, Y, W, H):
    self.d.ellipse([X + 1, Y + 3, X + W - 2, Y + H - 2], fill=P["leaf"], outline=P["leaf_ink"])
    for _ in range(W * H // 12):
      x, y = X + self.rnd.randint(4, W - 5), Y + self.rnd.randint(5, H - 5)
      self.d.point([x, y], fill=self.rnd.choice(FLOWERS)); self.d.point([x, y + 1], fill=P["leaf_d"])

  def f_bookshelf(self, X, Y, W, H):
    self.box(X + 1, Y, X + W - 2, Y + H - 1, WOOD, WOOD_D, 2)
    for yy in (Y + 2, Y + 7):
      x = X + 3
      while x < X + W - 4:
        bw = self.rnd.choice((1, 2))
        self.rect(x, yy + self.rnd.randint(0, 1), x + bw - 1, yy + 3, self.rnd.choice(ITEMS)); x += bw + 1

  def f_school_desk(self, X, Y, W, H):
    self.box(X + 2, Y + 2, X + W - 3, Y + 8, WOOD_L, WOOD_D, 2)
    self.box(X + 5, Y + 9, X + W - 6, Y + 14, (90, 130, 190), (60, 90, 140), 2)

  def f_tool_rack(self, X, Y, W, H):
    self.box(X + 1, Y, X + W - 2, Y + H - 2, (200, 170, 130), (170, 140, 100), 2)
    for x in range(X + 4, X + W - 4, 5):
      self.d.line([x, Y + 3, x, Y + 9], fill=(120, 120, 136)); self.rect(x - 1, Y + 2, x + 1, Y + 4, self.rnd.choice(ITEMS))

  def f_crates(self, X, Y, W, H):
    for x in (X + 1, X + W // 2):
      self.box(x, Y + 3, x + W // 2 - 2, Y + H - 2, WOOD, WOOD_D, 4)
      self.d.line([x + 1, Y + 5, x + W // 2 - 3, Y + H - 4], fill=WOOD_D)

  def f_toilet(self, X, Y, W, H):
    self.box(X + 4, Y + 1, X + 11, Y + 6, (240, 242, 246), (206, 208, 218), 2)
    self.d.ellipse([X + 3, Y + 6, X + 12, Y + 14], fill=(244, 246, 250), outline=INK)
    self.d.ellipse([X + 5, Y + 8, X + 10, Y + 12], fill=(200, 220, 232))

  def f_sink(self, X, Y, W, H):
    self.box(X + 1, Y + 2, X + W - 2, Y + H - 3, (240, 242, 246), (190, 196, 208), 4)
    self.d.ellipse([X + 4, Y + 4, X + 11, Y + 8], fill=(200, 220, 232), outline=INK)
    self.d.line([X + 7, Y + 2, X + 7, Y + 4], fill=(150, 150, 166))

  def f_dining_table(self, X, Y, W, H):
    for x in (X + 2, X + W - 7):
      self.box(x, Y + 1, x + 4, Y + 5, (220, 80, 70) if x == X + 2 else (90, 150, 230), None)
    self.box(X + 1, Y + 5, X + W - 2, Y + H - 2, WOOD_L, WOOD_D, 3)
    self.rect(X + W // 2 - 2, Y + 7, X + W // 2, Y + 9, (250, 250, 250))

  def f_tree(self, X, Y, W, H):
    self.tree(X, Y, W, H)

  def f_big_tree(self, X, Y, W, H):
    self.tree(X, Y, W, H)

  # --- outdoors ---
  def tree(self, X, Y, W, H):
    """Round canopy made of leaf clusters, each lit from the top-left, on a short trunk."""
    rnd, cx = self.rnd, X + W // 2
    base_y = Y + H - 2
    r = W // 2 - 2
    self.box(cx - 2, base_y - max(3, r // 3), cx + 2, base_y, P["trunk"], P["trunk_d"], 2)
    cy = base_y - max(3, r // 3) - r + 2
    k = max(5, r // 2)
    blobs = [(cx, cy, r * 0.72)] + [
      (cx + 0.6 * r * math.cos(a), cy + 0.6 * r * math.sin(a), r * rnd.uniform(0.38, 0.44))
      for a in [i * 6.283 / k + rnd.uniform(-0.3, 0.3) for i in range(k)]]
    def owner(x, y):
      best = None
      for i, (a, b, rr) in enumerate(blobs):
        q = ((x - a) ** 2 + (y - b) ** 2) / (rr * rr)
        if q <= 1 and (best is None or (i > 0 and q < best[1]) or best[0] == 0): best = (i, q)
      return best
    W_, H_ = self.over.size
    pts = {}
    for y in range(int(cy - r - 2), int(cy + r + 3)):
      for x in range(int(cx - r - 2), int(cx + r + 3)):
        if 0 < x < W_ - 1 and 0 < y < H_ - 1:
          o = owner(x, y)
          if o: pts[(x, y)] = o[0]
    for (x, y) in pts:
      for n in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
        if n not in pts: self.over.putpixel(n, P["leaf_ink"] + (255,))
    for (x, y), i in pts.items():
      a, b, rr = blobs[i]
      t = (-(x - a) - (y - b)) / rr * 0.7 - (y - cy) / r * 0.6
      c = P["leaf_l"] if t > 0.45 else (112, 200, 98) if t > -0.05 else P["leaf"] if t > -0.5 else P["leaf_d"]
      self.over.putpixel((x, y), c + (255,))
    for _ in range(r):
      x, y = rnd.choice(list(pts))
      if y < cy: self.over.putpixel((x, y), (176, 240, 150, 255))

  def bush(self, X, Y):
    rnd = self.rnd
    w = rnd.randint(8, 12); h = w - 2; x0, y0 = X + (16 - w) // 2, Y + 16 - h - 1
    self.d.ellipse([x0, y0, x0 + w, y0 + h], fill=(112, 200, 98), outline=P["leaf_ink"])
    self.d.ellipse([x0 + 2, y0 + 1, x0 + w // 2 + 1, y0 + h // 2], fill=P["leaf_l"])
    self.d.line([x0 + 2, y0 + h - 1, x0 + w - 2, y0 + h - 1], fill=P["leaf"])
    if rnd.random() < 0.3:
      for _ in range(3): self.d.point([x0 + rnd.randint(2, w - 2), y0 + rnd.randint(2, h - 2)], fill=rnd.choice(FLOWERS))

  def flower_patch(self, X, Y):
    rnd = self.rnd
    for _ in range(rnd.randint(4, 7)):
      x, y = X + rnd.randint(2, 13), Y + rnd.randint(3, 13)
      self.d.point([x, y + 1], fill=P["leaf"]); self.d.point([x - 1, y + 1], fill=P["grass_dd"])
      c = rnd.choice(FLOWERS)
      for dx, dy in ((0, -1), (-1, 0), (1, 0)): self.d.point([x + dx, y + dy], fill=c)
      self.d.point([x, y], fill=(255, 230, 120))

  def rock(self, X, Y):
    w = self.rnd.randint(5, 8); x0, y0 = X + 4, Y + 9
    self.d.ellipse([x0, y0, x0 + w, y0 + w - 2], fill=(190, 190, 196), outline=INK)
    self.d.point([x0 + 2, y0 + 1], fill=(230, 230, 236))

  def flowerbed(self, a):
    """Rows of leafy flower clumps on grass, one colour per clump."""
    for ty in range(a["y"] + 1, a["y"] + a["h"] - 1):
      for tx in range(a["x"] + 1, a["x"] + a["w"] - 1):
        X, Y = tx * R + self.rnd.randint(-1, 1), ty * R
        self.d.ellipse([X + 2, Y + 4, X + 13, Y + 13], fill=P["leaf"], outline=P["leaf_ink"])
        self.d.ellipse([X + 4, Y + 5, X + 8, Y + 8], fill=P["leaf_l"])
        c = self.rnd.choice(FLOWERS)
        for dx, dy in ((4, 6), (8, 5), (10, 9), (5, 10), (7, 8)):
          self.rect(X + dx, Y + dy, X + dx + 1, Y + dy + 1, c)
          self.d.point([X + dx, Y + dy], fill=light(c, 40))

  def fence(self, a):
    """Fence round an area, with a two-tile gap in the middle of each side."""
    X0, Y0, X1, Y1 = a["x"] * R, a["y"] * R, (a["x"] + a["w"]) * R - 1, (a["y"] + a["h"]) * R - 1
    mx, my = (X0 + X1) // 2, (Y0 + Y1) // 2
    for y in (Y0 + 3, Y1 - 6):
      for x in range(X0, X1 - 2, 8):
        if abs(x + 4 - mx) < R: continue
        self.d.line([x, y + 1, x + 8, y + 1], fill=WOOD_D); self.d.line([x, y + 3, x + 8, y + 3], fill=WOOD_D)
        self.box(x, y - 1, x + 2, y + 5, WOOD_L, None)
    for x in (X0 + 1, X1 - 3):
      for y in range(Y0 + 3, Y1 - 6, 8):
        if abs(y + 4 - my) < R: continue
        self.d.line([x + 1, y, x + 1, y + 8], fill=WOOD_D)
        self.box(x, y - 1, x + 2, y + 5, WOOD_L, None)

  def crops(self, a):
    for ty in range(a["y"] + 1, a["y"] + a["h"] - 1):
      for tx in range(a["x"] + 1, a["x"] + a["w"] - 1):
        X, Y = tx * R + self.rnd.randint(-1, 1), ty * R
        kind = self.rnd.choice(["cabbage", "tomato", "carrot", "cabbage"])
        self.d.ellipse([X + 3, Y + 4, X + 12, Y + 12], fill=(112, 200, 98), outline=P["leaf_ink"])
        self.d.ellipse([X + 5, Y + 5, X + 9, Y + 8], fill=P["leaf_l"])
        if kind == "tomato":
          for dx, dy in ((5, 8), (9, 6), (8, 10)): self.rect(X + dx, Y + dy, X + dx + 1, Y + dy + 1, (230, 60, 60))
        elif kind == "carrot":
          self.rect(X + 6, Y + 11, X + 9, Y + 13, (255, 140, 50)); self.d.line([X + 6, Y + 13, X + 9, Y + 13], fill=P["soil_d"])

SIZE = {"bed": (2, 2), "desk": (2, 1), "dresser": (2, 1), "fridge": (1, 2), "stove": (2, 1),
        "cafe counter": (6, 1), "cafe table": (3, 2), "market counter": (5, 1), "shelf": (2, 1),
        "produce": (2, 1), "pool table": (3, 2), "weights": (2, 1), "sofa": (3, 1), "plant": (1, 1),
        "bench": (2, 1), "flowers": (2, 2), "big tree": (4, 4), "tree": (2, 2), "toilet": (1, 1), "sink": (1, 1), "dining table": (2, 1), "bookshelf": (2, 1), "school desk": (1, 1),
        "tool rack": (2, 1), "crates": (2, 1)}
