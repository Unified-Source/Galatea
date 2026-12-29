"""the head against its own three pictures: every measure through the solved cameras, in mm at the eyes, painted beside model.
    HEAD=folder measure.py HEAD.npz CAMS.json [MARKS.json of somebody else's marks]   -> numbers.json"""
import os, sys, json, numpy as np
from pathlib import Path

HERE = Path(__file__).resolve().parent
H = Path(os.environ["HEAD"])
sys.path.insert(0, str(HERE))
import see as SEE

z = np.load(H / sys.argv[1])
P, F, mir = z["P"], z["F"], z["mir"]
cams = json.loads((H / sys.argv[2]).read_text())
S = .2245
st = json.loads((H / "start.json").read_text())
J = json.loads(Path(sys.argv[3] if len(sys.argv) > 3 else H / "marks.json").read_text(encoding="utf8"))
A = np.array
if len(sys.argv) > 3:  # those stand in the pictures as they came
    for v in J:
        M = A(st[v]["M"])
        f_ = lambda p: (A(p, "d") @ M[:, :2].T + M[:, 2]).tolist()
        J[v] = dict(rim=[dict(p=f_(r["p"])) for r in J[v]["rim"]],
                    lines={
                        n: f_(p)
                        for n, p in J[v]["lines"].items()
                    },
                    points={
                        n: f_(p)
                        for n, p in J[v]["points"].items()
                    })


def see(v, p):
    c = cams[v]
    q = np.atleast_2d(p) @ SEE.rot(*c[:3]).T
    return c[3] * q[:, :2] * [1, -1] / (1 - q[:, 2:] * c[6]) + c[4:6]


c = {k[2:]: z[k] for k in z.files if k.startswith("c_")}
p = {v: see(v, P) for v in cams}
g = lambda k, m=False, v="front": p[v][mir[c[k]] if m else c[k]]
L = {
    v: {
        n: A(q, "d")
        for n, q in J[v]["lines"].items()
    }
    for v in J
}
f, pt = L["front"], J["front"]["points"]
eye = z["gaze"]
E = z["ball"] if "ball" in z.files else np.array([.0312, .0028, -.0107])
pu = see("front", A([E + eye * .0095, (E + eye * .0095) * [-1, 1, 1]]))
lashL, lashR = g("lash"), g("lash", True)
seam = np.r_[g("seam"), g("seam", True)]
top, low = (lambda a: a[:, 1].min()), (lambda a: a[:, 1].max())
ey = st["front"]["l"][1]
mid = np.abs(P[:, 0]) < 1e-6
wide = lambda a: a[:, 0].max() - a[:, 0].min()
mouth = np.median(f["mouth"][np.abs(f["mouth"][:, 0] - f["mouth"][:, 0].mean()) < 12, 1])
mo = np.median(g("seU")[:3, 1])
rows = []


def row(t, need, a, b):  # a measure whose line the picture does not show is left out
    if all(k in f or k in pt for k in need): rows.append((t, float(a()), float(b())))
    else: print("not shown in the picture:", t)


row("between the pupils", (), lambda: st["front"]["l"][0] - st["front"]["r"][0], lambda: pu[0, 0] - pu[1, 0])
row("left eye, corner to corner", ("l_out", "l_in"), lambda: pt["l_out"][0] - pt["l_in"][0],
    lambda: wide(lashL))
row("right eye, corner to corner", ("r_out", "r_in"), lambda: pt["r_in"][0] - pt["r_out"][0],
    lambda: wide(lashR))
row("between the inner corners", ("l_in", "r_in"), lambda: pt["l_in"][0] - pt["r_in"][0],
    lambda: lashL[:, 0].min() - lashR[:, 0].max())
row("eye open", ("l_low", "l_up"), lambda: low(f["l_low"]) - top(f["l_up"]),
    lambda: low(g("waterL")) - top(g("lashU")))
row("lid, lash to fold", ("l_up", "l_fold"), lambda: top(f["l_up"]) - top(f["l_fold"]),
    lambda: top(g("lashU")) - top(g("foldU")))
row("nose, wing to wing", ("l_wing", "r_wing"), lambda: f["l_wing"][:, 0].max() - f["r_wing"][:, 0].min(),
    lambda: g("edge")[:, 0].max() - g("edge", True)[:, 0].min())
row("mouth, corner to corner", ("m_l", "m_r"), lambda: pt["m_l"][0] - pt["m_r"][0], lambda: wide(seam))
row("upper lip high", ("lip_top", ), lambda: mouth - top(f["lip_top"]), lambda: mo - top(g("toU")))
row("lower lip high", ("lip_low", ), lambda: low(f["lip_low"]) - mouth, lambda: low(g("loB")) - mo)
row("pupils to the line of the mouth", (), lambda: mouth - ey, lambda: mo - pu[0, 1])
n = SEE.normals(P, F)
cam = SEE.rot(*cams["front"][:3])[2] / cams["front"][6]
fac = ((cam - P) * n).sum(1)
r = A(J["front"]["rim"][0]["p"] if len(J["front"]["rim"]) == 1 else sum([q["p"]
                                                                         for q in J["front"]["rim"]], []))
mm = np.flatnonzero(mid)
below = mm[(P[mm, 1] < -.080) & (P[mm, 1] > -.135) &
           (P[mm, 2] > P[mm[(P[mm, 1] < -.080) & (P[mm, 1] > -.115)], 2].max() - .022) & (fac[mm] > 0)]
rows.append(("pupils to the lowest point of the chin", r[np.abs(r[:, 0] - 518) < 60, 1].max() - ey,
             p["front"][below, 1].max() - pu[0, 1]))
mx = r[:, 0].mean()
turn = np.abs(fac / np.linalg.norm(cam - P, axis=1))
face = (P[:, 2] > -.085) & (P[:, 1] < 0) & (P[:, 1] > -.13)
q = p["front"]
for y in (690, 760, 840, 920, 980):
    a = []
    for s in (-1, 1):
        h = r[((r[:, 0] - 518) * s > 0) & (r[:, 1] < y + 40) & (r[:, 1] > y - 40)]
        x = np.interp(y, h[np.argsort(h[:, 1]), 1], h[np.argsort(h[:, 1]), 0])
        on = face & (np.abs(q[:, 1] - y) < 12) & ((q[:, 0] - 518) * s > .7 * abs(x - 518))
        e = next(e for t in (.06, .12, .25, .5, 1) if len(e := np.flatnonzero(on & (turn < t))) > 5)
        a.append((x, np.median(q[e][np.argsort(np.abs(q[e, 0] - x))[:6], 0])))
    rows.append((f"face wide {(y - ey) * S:.0f} mm below the pupils", a[1][0] - a[0][0], a[1][1] - a[0][1]))
side = lambda q: q[np.argmax(q[:, 0] - .35 * q[:, 1]), 1]
R = np.concatenate([A(q["p"]) for q in J["side"]["rim"]])
s_ = p["side"][mid & (P[:, 1] < -.03) & (P[:, 1] > -.06) & (P[:, 2] > 0)]
tip = R[R[:, 1] < 800][:, 0].argmin()
ty = R[R[:, 1] < 800][tip, 1]
band = lambda q: q[(q[:, 1] > ty + 28) & (q[:, 1] < ty + 78)]
rows.append(
    ("tip of the nose to its foot (profile)", side(band(R)) - ty,
     side(band(s_)) - p["side"][mid & (P[:, 2] > -.01)][p["side"][mid & (P[:, 2] > -.01), 0].argmin(), 1]))
off = [(b - a) / a * 100 for _, a, b in rows]
for (t, a, b), e in zip(rows, off):
    print(f"{t:42s} painted {a * S:6.1f}  model {b * S:6.1f} mm  {e:+5.1f} %  off {(b - a) * S:+.1f} mm")
print("mean off", np.abs(off).mean().round(1), "%  worst", np.abs(off).max().round(1), "%")
(H / "numbers.json").write_text(
    json.dumps(
        dict(rows=[(t, round(a * S, 1), round(b * S, 1)) for t, a, b in rows],
             mean=float(np.abs(off).mean()),
             worst=float(np.abs(off).max()))))
