"""eyes and mouth close, portrait beside head, same camera, same scale, with the numbers that make a look: how far the upper lid stands over the middle of the iris, how much of the iris it hides, the height of each lip.    HEAD=folder eyelook.py OUT.jpg"""
import os, sys, json, numpy as np, cv2
from pathlib import Path

K = Path(__file__).resolve().parent
sys.path.insert(0, str(K))
import pics
import see as SEE
from PIL import Image

H = Path(os.environ["HEAD"])
z = np.load(H / "head.npz")
c = json.loads((H / "cams.json").read_text())["front"]
st = json.loads((H / "start.json").read_text())["front"]
J = json.loads((H / "marks.json").read_text(encoding="utf8"))["front"]
im = cv2.cvtColor(pics.imread(str(H / "views/front.png")), cv2.COLOR_BGR2RGB)


def px(q):
    q = np.atleast_2d(q) @ SEE.rot(*c[:3]).T
    return c[3] * q[:, :2] * [1, -1] / (1 - q[:, 2:] * c[6]) + c[4:6]


P = z["P"].astype("d")
V, F, C, n = [P], [z["F"]], [np.full((len(P), 3), 200.)], len(P)
E = z["ball"] if "ball" in z.files else np.array([.0312, .0028, -.0107])
G = z["gaze"]
for k in z.files:
    if k.startswith("v_") and k[2:] in ("eye", "lids", "corner"):
        q, f = z[k].astype("d"), z["f_" + k[2:]]
        co = np.full((len(q), 3), 200.)
        if k == "v_eye":
            u = q - E
            an = np.degrees(np.arccos(np.clip(u @ G / np.linalg.norm(u, axis=1), -1, 1)))
            co[:] = 245
            co[an < 29.5] = (120, 80, 50)
            co[an < 9.5] = (20, 20, 20)
        for m in (1, -1):
            V.append(q * [m, 1, 1])
            F.append((f if m > 0 else f[:, ::-1]) + n)
            C.append(co)
            n += len(q)
V, F, C = map(np.concatenate, (V, F, C))
rows = []
for b, s in (((300, 545, 736, 665), 4), ((370, 830, 670, 990), 5)):
    a = cv2.resize(im[b[1]:b[3], b[0]:b[2]], None, fx=s, fy=s, interpolation=3)
    g = SEE.grey(c, V, F, b, s, col=C)[0]
    rows.append(
        cv2.resize(np.vstack([a, np.full((6, a.shape[1], 3), 255, "u1"), g[:a.shape[0], :a.shape[1]]]),
                   (1500, round((2 * a.shape[0] + 6) * 1500 / a.shape[1]))))
Image.fromarray(np.vstack(rows)).save(sys.argv[1], quality=90)
b = (300, 545, 736, 665)
s = 4
g = SEE.grey(c, V, F, b, s, col=C)[0].astype("d")
br = (g[..., 0] - g[..., 2] > 12) | (g.max(2) < 60)
import eyes

mid = eyes.middle(im, st)
import trim

fl = trim.floor(im, mid)
LK = []
for e, sg in (("r", -1), ("l", 1)):
    X, Y, R = st[e]
    mm = lambda v: v * .2245
    up, lo = (np.array(J["lines"][e + "_" + k]) for k in ("up", "low"))
    at = lambda q: np.interp(X, *q[np.argsort(q[:, 0])].T)
    ic = px((E + .0119 * G) * [sg, 1, 1])[0]
    col = br[:, int((ic[0] - b[0]) * s)]
    y = np.flatnonzero(col)
    t, u = y.min() / s + b[1], y.max() / s + b[1]
    my, x2 = mid[e][1], mid[e][0]
    LK.append((mm(my - at(up)), mm(ic[1] - t), mm((fl[e] or at(lo)) - my), mm(u - ic[1])))
    print(
        e,
        "lid over the iris' middle, painted %.1f built %.1f; low lid under it, painted %.1f built %.1f; the iris itself reaches 5.9"
        % LK[-1])
LK = np.mean(LK, 0).round(1).tolist()
T = json.loads((H / "trim.json").read_text()) if (H / "trim.json").exists() else {}
N = {
    t: (a, b)
    for t, a, b in json.loads((H / "numbers.json").read_text())["rows"]
}
r = T.get("rim", 0.)
rows = [["upper lid over the middle of the iris", LK[0], LK[1]],
        ["lower lid under the middle of the iris", LK[2], LK[3]],
        ["upper lip with its light rim",
         round(N["upper lip high"][0] + r, 1), N["upper lip high"][1]],
        ["lower lip high", *N["lower lip high"]], ["eye open", *N["eye open"]],
        ["the iris seen, from the upper to the lower lid",
         round(LK[0] + LK[2], 1),
         round(LK[1] + LK[3], 1)],
        [
            "the true middle of the iris over the middle of its dark part",
            round(-mm(np.mean([mid[k][1] - st[k][1] for k in "lr"])), 1), 0
        ]]
(H / "look.json").write_text(json.dumps({"rows": rows}, indent=1))
print(json.dumps(rows))
