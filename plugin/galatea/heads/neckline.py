"""a neck read as a line: every 5 mm from the jaw to the collar its width seen from the front, from half and from the side (= its depth).  Between the jaw and its narrowest place it may only narrow or run straight, below it may only open.
    HEAD=folder neckline.py [P_slim|P]"""
import os, sys, numpy as np
from pathlib import Path

K = Path(__file__).resolve().parent
sys.path.insert(0, str(K))
import neck as NK


def line(P, F, ys=np.arange(-.075, -.171,
                            -.005)):  # metres; the cut at each height, only what is neck, straight across
    P = np.asarray(P, "d")
    lo = NK.under(P)
    out = []
    for y in ys:
        q = P[F]
        s = q[:, :, 1] - y
        m = (s > 0).any(1) & (s <= 0).any(1)
        q, s, l = q[m], s[m], lo[F[m]]
        pts = []
        for i, j in ((0, 1), (1, 2), (2, 0)):
            k = s[:, i] * s[:, j] < 0
            t = (s[k, i] / (s[k, i] - s[k, j]))[:, None]
            pts.append(np.c_[q[k, i] * (1 - t) + q[k, j] * t, l[k, i] * (1 - t[:, 0]) + l[k, j] * t[:, 0]])
        c = np.concatenate(pts)
        c = c[(c[:, 3] > .003) & (np.abs(c[:, 0]) < .12)]
        b = c[c[:, 2] < -.070]
        throat = len(c) > 40 and y < -.108
        out.append([np.ptp(b[:, 0]) if len(b) > 20 else np.nan] + [
            np.ptp(c[:, 0] * np.cos(a) - c[:, 2] * np.sin(a)) if throat else np.nan
            for a in np.radians((34, 90))
        ])  # beside the jaw only the sides are neck; half and side begin where the throat does
    return ys, np.array(out) * 1e3


def swell(w,
          top=0
          ):  # how much it grows again on its way down to the narrowest place, and shrinks again below it, mm
    w = w[top:]
    w = w[~np.isnan(w)]
    k = int(np.argmin(w))
    a, b = w[:k + 1], w[k:]
    return float(max((a - np.minimum.accumulate(a)).max(), 0)), float((np.maximum.accumulate(b) - b).max())


if __name__ == "__main__":
    z = np.load(Path(os.environ["HEAD"]) / "head.npz")
    for k in sys.argv[1:] or ["P_slim", "P"]:
        ys, w = line(z[k], z["F"])
        print(k)
        [
            print(f"  {n:6s}", *[f"{v:4.0f}" for v in w[:, i]],
                  "  grows again above the narrowest place %.1f mm, shrinks below it %.1f" % swell(w[:14, i]))
            for i, n in enumerate(("front", "half", "side"))
        ]
    print("  below the pupils", *[f"{-y * 1e3:.0f}" for y in ys])
