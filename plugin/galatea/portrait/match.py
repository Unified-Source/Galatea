"""The skin's colour under this light against the portrait's: a small first picture is compared with the portrait on forehead, cheeks and chin; what is missing goes on the skin as three factors.

    HEAD=folder match.py       portrait/front.png (small, whole canvas frame 300;330;1500;1700) + in/ -> "gain" in portrait/facts.json
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
H = Path(os.environ["HEAD"])
sys.path[:0] = [str(HERE), str(HERE.parent / "heads"), str(HERE.parent / "groom")]
import painted
import pics
import pictures

SPOTS = [(0, 48), (22, 46), (42, -30), (36, -46), (30, 34), (0, -92)]  # mm from the point between the eyes; each also on the other side, for the light comes from one


def linear(im):
    return (im.astype("f4") / 255) ** 2.2


def dull(q):
    """the colour of the skin itself: the darker half of a spot, for the shine on it is white"""
    b = q.sum(1)
    return q[b <= np.percentile(b, 45)].mean(0)


def main():
    z = np.load(H / "head.npz")
    P = z["P"].astype(float)
    cam = pictures.camera(json.loads((H / "cams.json").read_text())["front"])
    seen = pictures.load(H)[0]["front"][0]
    made = pics.imread(H / "portrait/front.png")[..., ::-1]
    k = made.shape[1] / 1200

    def spot(x, y):
        i = np.argmin(np.hypot(P[:, 0] * 1000 - x, P[:, 1] * 1000 - y) + 99 * (P[:, 2] < -.05))
        (a, b), r = painted.through(cam, P[i:i + 1])[0][0], 34
        there = seen[max(0, int(b) - r):int(b) + r, max(0, int(a) - r):int(a) + r]
        a, b, r = (a - 300) * k, (b - 330) * k, max(2, int(r * k))
        here = made[max(0, int(b) - r):int(b) + r, max(0, int(a) - r):int(a) + r]
        return [dull(linear(q).reshape(-1, 3)) for q in (there, here)] if there.size and here.size else None  # a spot below the small picture's edge says nothing

    pairs = [(spot(x, y), spot(-x, y)) for x, y in SPOTS]
    pairs = [(np.add(p[0], q[0]), np.add(p[1], q[1]), p[0].sum() / q[0].sum()) for p, q in pairs if p and q]
    if len(pairs) < 4:
        raise SystemExit("the first small picture shows too little of the face to compare its skin with the portrait")
    for (x, y), (want, got, side) in zip(SPOTS, pairs):
        print(f"  {x:3} {y:4} mm: portrait / picture", np.round(want / np.maximum(got, 1e-3), 2), "light right : left", round(float(side), 2))
    rows = [want / np.maximum(got, 1e-3) for want, got, _ in pairs]
    facts = json.loads((H / "portrait/facts.json").read_text())
    gain = np.array(facts.get("gain", [1, 1, 1])) * np.median(rows, 0)  # the middle one: a beard or a lock over one spot does not count
    facts["gain"] = [round(float(np.clip(g, .5, 1.9)), 3) for g in gain]
    facts["light_from"] = 1 if np.median([s for *_, s in pairs]) > 1.12 else -1  # the side of the picture the portrait's light comes from
    (H / "portrait/facts.json").write_text(json.dumps(facts, indent=1), encoding="utf-8")
    print("skin against the portrait:", facts["gain"], "light from the", "right" if facts["light_from"] > 0 else "left", flush=True)


if __name__ == "__main__":
    main()
