"""what taking the painting's light away also took: its fine strokes and its wrinkles (as relief) and the soft shadow under the eyes. Read straight from the paintings through the solved cameras, on the flat picture.
    HEAD=folder paintback.py -> paintback.npz: rel (fine relief, L units, freckles left out), fold (the same for lines of one to three millimetres), trough (painted lightness under the eye against the cheek beside it, 1 = none)"""
import os, json, numpy as np, cv2
from pathlib import Path

H = Path(os.environ["HEAD"])
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pics
import see as SEE

tx = np.load(H / "texel.npz")
on = tx["on"]
pos = tx["pos"][on].astype("d")
S = np.load(H / "skin-parts.npz")
who, sure = S["who"], S["sure"]
cams = json.loads((H / "cams.json").read_text())
g = lambda a, s: cv2.GaussianBlur(a, (0, 0), s)
ss = lambda x: (lambda t: t * t * (3 - 2 * t))(np.clip(x, 0, 1))
names = ["front", "half", "side"]
print("who", np.unique(who, return_counts=True))
rel = np.zeros(len(pos), "f")
fold = np.zeros(len(pos), "f")
lum = np.zeros((3, len(pos)), "f")


def at(img, v, P):
    c = cams[v]
    q = P @ SEE.rot(*c[:3]).T
    k = 1 / (1 - q[:, 2] * c[6])
    x, y = (c[3] * q[:, 0] * k + c[4]).astype("f"), (-c[3] * q[:, 1] * k + c[5]).astype("f")
    n = -len(x) % 2048
    f = lambda a: np.pad(a, (0, n), "edge").reshape(-1, 2048)
    return cv2.remap(img.astype("f"), f(x), f(y), cv2.INTER_CUBIC,
                     borderMode=cv2.BORDER_REPLICATE).ravel()[:len(x)]


for i, v in enumerate(names):
    im = pics.imread(str(H / f"views/{v}.png")).astype("f") / 255
    L = cv2.cvtColor(im, cv2.COLOR_BGR2LAB)
    hp = [g(L[..., k], .7) - g(L[..., k], 4.5) for k in range(3)]
    m = (L[..., 0] > 45) & (np.abs(hp[0]) < 12)
    C = np.stack([hp[1][m], hp[2][m]], 1)
    co = np.linalg.lstsq(C, hp[0][m], rcond=None)[0]
    ch = np.hypot(hp[1], hp[2])
    h = (hp[0] - co[0] * hp[1] - co[1] * hp[2]) * np.clip(1.7 - ch / 2.2, 0, 1)
    w = np.isin(who, [i]) if who.max() <= 2 else who == i
    r2 = SEE.rot(*cams[v][:3])[2]
    Pw = pos[w].copy()
    Pw[(Pw[:, 0] * r2[0] < 0) & (i > 0), 0] *= -1
    rel[w] = at(np.clip(h, -9, 9), v, Pw)  # the half and the side picture serve both sides
    wide = [g(L[..., k], 1.6) - g(L[..., k], 9) for k in range(3)]
    fold[w] = at(np.clip(wide[0] * np.clip(1.8 - np.hypot(wide[1], wide[2]) / 3, 0, 1), -12, 9), v, Pw)
    lum[i] = at(g(L[..., 0], 5), v, pos)
rel *= np.clip(sure * 2, 0, 1)
fold *= np.clip(sure * 2, 0, 1)
x, y, zz = np.abs(pos[:, 0]), pos[:, 1], pos[:, 2]
sk = cv2.cvtColor(pics.imread(str(H / "skin.png")).astype("f") / 255, cv2.COLOR_BGR2LAB)[..., 0]
w1 = g(on.astype("f"), 6) + 1e-4
sk = (g(sk * on, 6) / w1)[on]
e = np.hypot((x - .0305) / .0235, (y - .001) / .0125)
e[zz < -.04] = 9
ref = (np.abs(x - .030) < .012) & (np.abs(y + .024) < .003) & (zz > -.03)
Yl = lambda L: ((L + 16) / 116.)**3
pa, ow = Yl(lum[0]) / Yl(np.median(lum[0][ref])), Yl(sk) / Yl(np.median(sk[ref]))
reg = ss((-.002 - y) / .004) * ss((y + .026) / .008) * ss((x - .015) / .007) * ss(
    (.056 - x) / .008) * (zz > -.04)
lost = np.clip(pa / np.maximum(ow, .3), .60, 1.0)
t = 1 + (lost - 1) * reg
rel *= np.clip((e - 1.15) / .45, 0, 1) if True else 1
fold *= np.clip((np.where(zz < -.04, 9, np.hypot((x - .0312) / .0165, (y - .005) / .0090)) - 1) / .25, 0, 1)
print(
    "shadow under the eye, painted against ours:", {
        n_: round(float(np.median(t[(np.abs(x - X) < .002) & (np.abs(y - Y) < .001) & (zz > -.03)])), 2)
        for n_, X, Y in (("3 mm under", .031, -.012), ("6 mm", .031, -.015), ("inner 5 mm", .020, -.013),
                         ("outer 5 mm", .041, -.013))
    }, "| fine strokes, nine tenths", round(float(np.percentile(np.abs(rel[zz > -.02]), 90)), 1))
np.savez(H / "paintback.npz", rel=rel.astype("f2"), fold=fold.astype("f2"), trough=t.astype("f2"))
if os.environ.get("SHOW"):
    f = np.zeros(on.shape, "f")
    f[on] = rel
    u = np.ones(on.shape, "f")
    u[on] = t
    pics.imwrite(
        os.environ["SHOW"],
        np.vstack([np.clip(f[500:1250, 550:1700] * 10 + 128, 0, 255),
                   u[500:1250, 550:1700] * 255]).astype("u1"))
