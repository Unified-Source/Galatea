"""the soft parts by light: broad cushions over the cheek, pushed out or in until the head shines like the painting in the painting's own light; outlines, lids, nose and lips keep their place.
    cheeks.py FINE.npz CAMS.json OUT.npz"""
import os

os.environ.update(OPENBLAS_NUM_THREADS="2", OMP_NUM_THREADS="2")
import sys, json, time, numpy as np, cv2
from pathlib import Path

HERE = Path(__file__).resolve().parent
H = Path(os.environ["HEAD"])
sys.path.insert(0, str(HERE))
_a = sys.argv
import fit as T, see as SEE, light as LI
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

t0 = time.time()
z = dict(np.load(H / _a[1]))
P0, F, mir = z["P"], z["F"], z["mir"]
cams = {
    k: np.array(v)
    for k, v in json.loads((H / _a[2]).read_text()).items()
}
T.F = F
T.cam.update(cams)
J = json.loads((H / "marks.json").read_text(encoding="utf8"))
T.marks(J)
ear = (np.abs(P0[:, 0]) > .066) & (P0[:, 2] < -.055)
T.FR = F[~ear[F].any(1)]
ss = lambda x: (lambda t: t * t * (3 - 2 * t))(np.clip(x, 0, 1))


def normal(P):
    c = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    n = np.stack([np.bincount(F.ravel(), np.repeat(c[:, k], 3), len(P)) for k in range(3)], 1)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


# the outer corner of the eye slides back as one soft piece until it stands where the profile has it (three quarters of the way: the views do not quite agree)
la = z["c_lash"]
co = la[P0[la, 0].argmax()]
cs = cams["side"]
px = T.see(cs, P0[[co]])[0]
J_ = T.jac(cs, P0[[co]])[0]
so = J["side"]["points"].get("l_out")
dz = np.clip((so[0] - px[0]) / J_[0, 2], -.006, 0) * .75 if so else 0.
wz = np.exp(-(np.linalg.norm((P0 * [1, 1, 1] - P0[co]) / [1.25, 1., 1.6], axis=1) / .0060)**2)
wz = wz + wz[mir]
fz = T.jac(cams["front"], P0[[co]])[0]
P0 = P0 + np.c_[0 * wz, 0 * wz, wz * dz]
print("outer corner of the eye back by mm", round(-dz * 1e3, 2))
n0 = normal(P0)
lines = np.concatenate([
    z["c_" + k] for k in ("lash", "fold", "border", "crease", "edge", "nos", "seam", "nosr") if "c_" + k in z
])
lines = np.r_[lines, mir[lines]]
keep = ss((cKDTree(P0[lines]).query(P0)[0] - .002) / .012) * ss(
    (P0[:, 2] + .085) / .02)  # the painted lines stay
ax = np.abs(P0[:, 0])
reg = np.flatnonzero((P0[:, 0] > .020) & (P0[:, 1] < -.020) & (P0[:, 1] > -.118) & (P0[:, 2] > -.088)
                     & (keep > .3))


def spread(p, n):
    o = [0]
    d = np.linalg.norm(p - p[0], axis=1)
    [(o.append(int(d.argmax())),
      d.__setitem__(slice(None), np.minimum(d, np.linalg.norm(p - p[o[-1]], axis=1)))) for _ in range(n - 1)]
    return np.array(o)


CEN = P0[reg][spread(P0[reg], 34)]
SG = .0090
Pa = P0 * [1, 1, 1]
Pa[:, 0] = ax
B = np.stack([np.exp(-((Pa - c)**2).sum(1) / (2 * SG**2)) for c in CEN], 1) * (keep * ss(
    (P0[:, 2] + .098) / .02) * ss((P0[:, 1] + .130) / .02))[:, None]
QL = float(os.environ.get('QL', '6'))
HOLD = float(os.environ.get('HOLD', '.10'))
LW = float(os.environ.get('LW', '1'))
VW = {}
for v in cams:
    im, r, skin = LI.painted(v)
    r = cv2.GaussianBlur(np.where(skin, r, 0).astype("f"),
                         (0, 0), 6) / np.maximum(cv2.GaussianBlur(skin.astype("f"), (0, 0), 6), .05)
    h, w = r.shape
    R = SEE.rot(*cams[v][:3])
    p = T.see(cams[v], P0)
    ix = np.round(p).astype(int)
    inn = (ix[:, 0] > 2) & (ix[:, 1] > 2) & (ix[:, 0] < w - 3) & (ix[:, 1] < h - 3)
    j = np.clip(ix, 0, [w - 1, h - 1])
    _, dp = SEE.grey(cams[v], P0, F, (0, 0, w, h), .5)
    jj = np.clip(ix // 2, 0, [dp.shape[1] - 1, dp.shape[0] - 1])
    vis = (P0 @ R.T)[:, 2] > dp[jj[:, 1], jj[:, 0]] - .003
    x, y, zz = ax, P0[:, 1], P0[:, 2]
    bad = (np.hypot((x - .030) / .026, y / .020) < 1) | ((x < .031) & (y < -.050) & (y > -.079)) | (
        (x < .020) & (y < -.016) & (y > -.048)) | ((y > .010) & (y < .034) & (x > .006) &
                                                   (x < .064)) | (y < -.100) | (zz < -.062)
    m = inn & vis & skin[j[:, 1], j[:, 0]] & ~bad & ((n0 @ R.T)[:, 2] > .35)
    q = np.flatnonzero(m)
    q = q[::max(1,
                len(q) // 6000)]
    soft = (B[q].sum(1) > .15)
    VW[v] = (q, r[j[q, 1], j[q, 0]], R, soft)
    print(v, "points", len(q), "on the cheeks", soft.sum())


def shine(n, v, tell=False):
    q, I, R, soft = VW[v]
    m = n[q] @ R.T
    S = LI.sh9(m)
    w = np.ones(len(q))
    RG = np.diag([.01, .01, .01, .01] + [QL] * 5) * len(q) / 600
    for _ in range(5):
        a = np.linalg.solve((S * w[:, None]).T @ S + RG, (S * w[:, None]).T @ I)
        e = I - S @ a
        w = 1 / np.maximum(1,
                           np.abs(e) / .05)
    return e / I.mean()


# the painted jaw in the half view is an edge: where the head has none, the skin there has to turn away from the eye
JY = np.median([a[1] for a in J["half"]["lines"]["mouth"]]) + 12
c_ = cams["half"]
hq, hn = T.C["half"]
_, _, _, okh = T.meet("half", c_, P0, n0, 30)
ph = T.see(c_, P0)
vis_ = (n0 @ SEE.rot(*c_[:3]).T)[:, 2] > -.05
jq = hq[(~okh) & (hq[:, 1] > JY)]
cand = np.flatnonzero(vis_ & (P0[:, 0] > 0) & (P0[:, 2] > -.075) & (P0[:, 1] < -.05))
jaw = [
    cand[np.linalg.norm(ph[cand] - q - n * 4, axis=1).argmin()]
    for q, n in zip(hq[(~okh) & (hq[:, 1] > JY)], hn[(~okh) & (hq[:, 1] > JY)])
]
jaw = np.unique(jaw).astype(int)
print("jaw without an edge at", len(jq), "painted points, way to the eye there",
      (n0[jaw] @ SEE.rot(*c_[:3]).T)[:, 2].round(2).tolist()[:4])
Rh = SEE.rot(*c_[:3])
Wv = dict(front=.8, half=1., side=1.)
hold = {v: T.meet(v, cams[v], P0, n0, 30) for v in cams}


def shape(u):
    return P0 + n0 * (B @ u)[:, None] * 1e-3


if os.environ.get("PROBE"):  # how full may the cheek be before the painted light says no
    for cx, cy, sg in ((42, -46, 13), (46, -56, 12), (38, -38, 11)):
        on = np.flatnonzero((P0[:, 0] > 0) & (P0[:, 2] > -.08))
        c0 = P0[on[np.hypot(P0[on, 0] - cx / 1e3, P0[on, 1] - cy / 1e3).argmin()]]
        b = np.exp(-((Pa - c0)**2).sum(1) / (2 * (sg / 1e3)**2)) * keep
        near = b > .3
        r0 = []
        for mm in (-2, -1, 0, 1, 2, 3, 4):
            P = P0 + n0 * b[:, None] * mm / 1e3
            n = normal(P)
            t = []
            for v in cams:
                e = shine(n, v)
                m = near[VW[v][0]]
                t.append(np.sqrt((np.clip(e[m], -.2, .2)**2).mean()) * 100)
            r0.append((mm, [round(float(x), 2) for x in t]))
        print("cushion at", (cx, cy), "wide", sg, "| mm: light error % front, half, side", r0)
    sys.exit()


def res(u):
    P = shape(u)
    n = normal(P)
    o = []
    for v in cams:
        e = shine(n, v)
        o.append(np.clip(e, -.25, .25) * Wv[v] * LW * 60 / np.sqrt(len(e)))
        ids, w, r, ok = hold[v]
        D = np.einsum("ik,ikj->ij", w, (P - P0)[ids])
        px = np.einsum("iab,ib->ia", T.jac(cams[v], np.einsum("ik,ikj->ij", w, P0[ids])), D)
        o.append((px * T.C[v][1]).sum(1) * ok * T.S * 1e3 * 2.5 / np.sqrt(ok.sum()) * 3)
    o.append((n[jaw] @ Rh.T)[:, 2] * 9 / np.sqrt(max(1, len(jaw))) * 1.5)
    o.append(u * HOLD)
    return np.concatenate(o)


s = least_squares(res, np.zeros(len(CEN)), diff_step=.05, x_scale=1., max_nfev=7, bounds=(-5, 5))
u = s.x
for tag, w_ in (("before", 0 * u), ("after", u)):
    n = normal(shape(w_))
    print(
        tag, {
            v: (lambda e, so:
                (round(float(e[so].mean()), 3), round(float(np.abs(e[so]).mean()), 3)))(shine(n, v), VW[v][3])
            for v in cams
        }, "(painted minus head on the cheeks: mean, size)")
print("cushions mm", [(tuple((c * 1e3).round().astype(int).tolist()), round(float(k), 1))
                      for c, k in zip(CEN, u) if abs(k) > 1.2], "jaw edge now",
      (normal(shape(u))[jaw] @ Rh.T)[:, 2].round(2).tolist()[:4])
P = shape(u)
P = (P + P[mir] * [-1, 1, 1]) / 2
# fullness: broad cushions, each as full as the painted light likes best (sum of the three views over the place itself), between -2 and +4 mm
nn = normal(P)
full = np.zeros(len(P))
on = np.flatnonzero((P0[:, 0] > 0) & (P0[:, 2] > -.08))
got = {}
for turn in range(2):
    for cx, cy, sg in ((42, -46, 13), (46, -56, 12), (38, -38, 11), (34, -66, 11), (50, -30, 11)):
        c0 = P0[on[np.hypot(P0[on, 0] - cx / 1e3, P0[on, 1] - cy / 1e3).argmin()]]
        b = np.exp(-((Pa - c0)**2).sum(1) / (2 * (sg / 1e3)**2)) * keep
        near = b > .3
        best = []
        for mm in np.arange(-1.5, 2.6, .5):
            n = normal(P + nn * (full + b * mm)[:, None] / 1e3)
            best.append((sum(((np.clip(shine(n, v)[near[VW[v][0]]], -.2, .2))**2).mean() for v in cams), mm))
        g = min(best)[1]
        full += b * g
        got[(cx, cy)] = got.get((cx, cy), 0) + g
P = P + nn * full[:, None] / 1e3
P = (P + P[mir] * [-1, 1, 1]) / 2
print("cushions of fullness mm", got, "most",
      full.max().round(1))
n = normal(P)
print("after fullness",
      {v: round(float(np.sqrt((np.clip(shine(n, v)[VW[v][3]], -.2, .2)**2).mean())) * 100, 2)
       for v in cams}, "% light error; before", {
           v: round(float(np.sqrt((np.clip(shine(normal(P0), v)[VW[v][3]], -.2, .2)**2).mean())) * 100, 2)
           for v in cams
       })
for v in cams:
    ids, w, r, ok = T.meet(v, cams[v], P, normal(P), 30)
    print(v, "outline mm mean", (np.abs(r[ok]).mean() * T.S * 1e3).round(2), "95%",
          (np.percentile(np.abs(r[ok]), 95) * T.S * 1e3).round(2))
z["P"] = P
np.savez(H / _a[3], **z)
print(round(time.time() - t0), "s")
