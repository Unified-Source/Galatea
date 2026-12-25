"""RESULT/SHEET.jpg: portrait beside grey head in three views, the same soft light blurred beside it, the measures, and the neck as a line"""
import os, sys, json, cv2, numpy as np
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
import neckline, eyes

H = Path(os.environ["HEAD"])
N = json.loads((H / "numbers.json").read_text())
tone = json.loads((H / "start.json").read_text())["tone"]
who = json.loads((H / "character.json").read_text(encoding="utf8"))
F = lambda s, b=False: ImageFont.load_default(s)
W = 1500
im = Image.new("RGB", (W, 3000), (246, 246, 248))
d = ImageDraw.Draw(im)
T = lambda t, x, y, f, c=(25, 25, 28): d.text((x - d.textlength(t, font=f) / 2, y), t, font=f, fill=c)
cw = 490
xs = (5, 505, 1005)
y = 78
T(who.get("name", H.name) + ": grey head from three pictures", W / 2, 14, F(40, True))
[T(t, x + cw / 2, y, F(26, True)) for t, x in zip(("Portrait", "Model", "Light: what still differs"), xs)]
y += 42
bl = lambda p: cv2.GaussianBlur(cv2.medianBlur(np.array(p), 21).astype("f"), (0, 0), 12)
for v in ("front", "half", "side"):
    a = Image.open(H / f"views/{v}.png").convert("RGB").crop((0, 0, 1024, 1240))
    c = Image.open(H / f"clay/clay-{v}-soft.png").convert("RGB").resize((1024, 1300), 3).crop(
        (0, 60, 1024, 1300))
    A, C = bl(a)[..., 0], bl(c)[..., 1]
    s = (slice(640, 800), slice(400, 620))  # cheek and nose; a beard is no skin
    C = C * np.median(A[s]) / np.median(C[s])
    D = np.clip((A - C) / np.median(A[s]) / .25, -1, 1)
    D = np.where(np.abs(D) < .16, 0, D)
    k = eyes.skin(cv2.GaussianBlur(eyes.lab(np.array(a)), (0, 0), 2.5), tone, 1.2).astype("u1")  # only skin is compared
    k = cv2.morphologyEx(cv2.morphologyEx(k, cv2.MORPH_OPEN, np.ones((9, 9), "u1")), cv2.MORPH_CLOSE, np.ones((9, 9), "u1"))
    k = cv2.GaussianBlur(cv2.erode(k, np.ones((13, 13), "u1")).astype("f"), (0, 0), 3)[..., None]
    q = Image.fromarray(((np.stack([1 - np.maximum(-D, 0), 1 - np.abs(D), 1 - np.maximum(D, 0)], -1) * k + .80 * (1 - k)) * 255).astype("u1"))
    box = (0, 0, 1024, 1200)
    h = int(1200 * cw / 1024)
    for x, p in zip(xs, (a, c, q)):
        im.paste(p.crop(box).resize((cw, h), 3), (x, y))
    y += h + 8
T("white: the light falls alike, red: the portrait is brighter there, blue: darker, grey: not compared (hair, beard, background)", W / 2, y,
  F(21))
y += 40
T(f"{len(N['rows'])} measures: on average {N['mean']:.1f} % off, worst {N['worst']:.1f} %", W / 2, y,
  F(28, True))
y += 46
for i, (t, a, b) in enumerate(N["rows"]):
    d.text((30 + 740 * (i % 2), y + 32 * (i // 2)),
           f"{t}: portrait {a}, model {b} mm",
           font=F(21),
           fill=(25, 25, 28))
y += 32 * ((len(N["rows"]) + 1) // 2) + 26
z = np.load(H / "head.npz")
ys, w = neckline.line(z["P"], z["F"])
ys, w = ys[:15], w[:15]  # to the shoulders
T("The neck's width from the jaw down to the shoulders. It should run straight or narrow, and then open.", W / 2, y, F(21))
top, tall, lo, hi = y + 44, 250, np.nanmin(w) - 8, np.nanmin(w) + 72
X = lambda i: 150 + (W - 420) * i / (len(ys) - 1)
Y = lambda v: top + tall * (1 - (np.minimum(v, hi) - lo) / (hi - lo))
for v in range(int(np.ceil(lo / 20)) * 20, int(hi) + 1, 20):
    d.line((X(0), Y(v), X(len(ys) - 1), Y(v)), fill=(215, 215, 220), width=2)
    d.text((40, Y(v) - 12), f"{v} mm", font=F(21), fill=(90, 90, 95))
for i, (t, c) in enumerate((("from the front", (30, 95, 170)), ("half turned", (200, 110, 20)), ("from the side", (40, 130, 70)))):
    p = [(X(k), Y(v)) for k, v in enumerate(w[:, i]) if not np.isnan(v)]
    d.line(p, fill=c, width=5, joint="curve")
    d.text((W - 250, top + 20 + 44 * i), t, font=F(24), fill=c)
im.crop((0, 0, W, int(top + tall + 24))).save(H / "SHEET.jpg", quality=90)
