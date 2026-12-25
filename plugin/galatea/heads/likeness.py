"""the colour of other pictures of the same person on a skin that is already laid: her calm portraits give the fine skin, the accepted ones the colour.
    HEAD=folder likeness.py OTHER_FOLDER     both with skin-parts.npz of the same head and layout; writes skin.png anew (skin-own.png keeps the first)"""
import os, sys, json, numpy as np, cv2
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pics

H, O = Path(os.environ["HEAD"]), Path(sys.argv[1])
g = lambda a, s: cv2.GaussianBlur(a.astype("f"), (0, 0), s)
ss = lambda x: (lambda t: t * t * (3 - 2 * t))(np.clip(x, 0, 1))
tx, a, b = np.load(H / "texel.npz"), np.load(H / "skin-parts.npz"), np.load(O / "skin-parts.npz")
on, p = tx["on"], tx["pos"][tx["on"]]
assert np.array_equal(on,
                      np.load(O / "texel.npz")["on"])
up = lambda v: (lambda o: (o.__setitem__(on, v), o)[1])(np.zeros(on.shape + v.shape[1:], "f"))
x, y = np.abs(p[:, 0]), p[:, 1]
w = np.minimum(
    a["sure"], b["sure"]) * (b["who"] < 2) * (p[:, 2] > -.045) * (y > -.092) * (y < .055) * (np.hypot(
        (x - .0305) / .026,
        (y - .001) / .016) > 1) * (np.hypot(x / .033,
                                            (y + .0625) / .018) > 1) * ~((y > .010) & (y < .036) & (x < .066))
d = b["L"] - a["L"]
mid = np.median(d[w > .6], 0)
w = w * (np.abs(d - mid).max(1) < .35)
m = up(w)
S = 60 * on.shape[0] / 2048
f = g(up((d - mid) * w[:, None]), S) / np.maximum(g(m, S), 2e-2)[..., None] * ss(g(m, S) / .25)[..., None]
f = mid + np.clip(f, -.22, .22)
q = H / "skin-own.png"
im = pics.imread(str(q if q.exists() else H / "skin.png"))
(None if q.exists() else pics.imwrite(str(q), im))
lin = (im[..., ::-1] / 255.)**2.2 * np.exp(f)
pics.imwrite(str(H / "skin.png"), (np.clip(lin, 0, 1)**(1 / 2.2) * 255).round().astype("u1")[..., ::-1])
print("compared on", int((w > .5).sum()), "points; the accepted pictures against her own, red green blue:",
      np.exp(mid).round(3), "| over the face",
      np.exp(np.percentile((f - mid)[on][w > .5], [5, 95], axis=0)).round(3).tolist())
