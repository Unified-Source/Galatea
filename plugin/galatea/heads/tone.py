"""how a finished head's skin stands against its portrait: a still made by `galatea.py look` beside the front portrait, each at the same places of the face.
   tone.py HEAD_FOLDER STILLS_FOLDER [write]          "write" puts game.gain into character.json; then `head NAME --from game` and look again"""
import sys, json, numpy as np
from PIL import Image
from pathlib import Path

WANT = np.ones(3)  # still / portrait, linear light: as the portrait


def read(H, G):
    z = json.loads(Path(f"{H}/cams.json").read_text())["front"]
    f, cx, cy = z[3:6]
    a = np.asarray(Image.open(f"{H}/views/front.png").convert("RGB")).astype("d")
    g = np.asarray(Image.open(f"{G}/front.png").convert("RGB")).astype("d")
    h = .2687 * f
    k = g.shape[0] / h
    O = []
    for x, y in ((0, -118), (-30, -112), (-128, 100), (-112, 125), (-140, 80), (
            -60, 270
    )):  # forehead, the lit cheek, the chin's lit side: points of the portrait from between the pupils
        X, Y = cx + x, cy + y
        p = a[int(Y) - 9:int(Y) + 10, int(X) - 9:int(X) + 10].reshape(-1, 3)
        u, v = g.shape[1] / 2 + x * k, g.shape[0] / 2 + (y - .030 * f) * k
        q = g[int(v) - 9:int(v) + 10, int(u) - 9:int(u) + 10].reshape(-1, 3)
        O.append((np.median(p, 0), np.median(q, 0)))
    P, Q = (np.stack(t) for t in zip(*O))
    lin = lambda c: (c / 255)**2.2
    return P, Q, np.exp(np.median(np.log(lin(Q) / lin(P)), 0))


if __name__ == "__main__":
    H = Path(sys.argv[1])
    P, Q, r = read(H, sys.argv[2])
    print("portrait", P.round().tolist())
    print("still   ", Q.round().tolist())
    print("still / portrait, linear", r.round(3))
    if "write" in sys.argv:
        c = json.loads((H / "character.json").read_text(encoding="utf8"))
        g = c.setdefault("game", {})
        g["gain"] = (np.array(g.get("gain", [1, 1, 1])) * (WANT / r)**1.15).round(3).tolist()
        (H / "character.json").write_text(json.dumps(c, ensure_ascii=False), encoding="utf8")
        print("gain", g["gain"])
