"""the grey head whole: the sculpted skin without human ears, lids and mouth closed inwards, eyeballs, the pink corner of the eye, as parts with names.
    python -I -B -X utf8 parts.py SCULPT.npz OUT.npz   (OUT holds every part by name: v_NAME, f_NAME; P, F are the skin)"""
import os, sys, json, numpy as np, scipy.sparse as sp
from pathlib import Path

HERE = Path(__file__).resolve().parent
H = Path(os.environ["HEAD"])
sys.path.insert(0, str(HERE))
import pics
_a = sys.argv
from scipy.sparse.linalg import splu
import eyes, see as SEE
from scipy.interpolate import CubicSpline

WHO = json.loads((H / "character.json").read_text(encoding="utf8")) if (H / "character.json").exists() else {}
OWN = WHO.get("ears", "human") == "human"
START = json.loads((H / "start.json").read_text())
z = np.load(H / _a[1])
V, Q, F, mir = z["P"].copy(), z["Q"], z["F"], z["mir"]
N = len(V)
EYE = eyes.home(H)
ss = lambda x: (lambda t: t * t * (3 - 2 * t))(np.clip(x, 0, 1))
one = lambda a: a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)
# ---- human ears: every point of the ear is laid into the smooth cap of its border
P0 = z["P0"]
f0 = np.load(H / "fit.npz")
import base

Vb, Eb = f0["V"], None
skin = np.unique(base.Q[f0["skin"]])
V0 = f0["V0"]
earb = skin[(np.abs(V0[skin, 0]) > .0665) & (V0[skin, 2] < -.058) & (V0[skin, 1] > -.088) &
            (V0[skin, 1] < .026)]
at = np.full(len(V0), -1)
at[skin] = np.arange(len(skin))
ids = at[earb]  # the first points of the divided net are the net's own
adj = sp.csr_matrix(
    (np.ones(8 * len(Q)),
     (np.concatenate([Q[:, a] for a in range(4)
                      for _ in (0, 1)]), np.concatenate([Q[:, (a + s) % 4] for a in range(4)
                                                         for s in (1, 3)]))), (N, N))
adj = (adj > 0).astype(float)
on = np.zeros(N, bool)
on[ids] = True
for _ in range(int(__import__('os').environ.get('EARR', '12'))):
    on = on | (adj @ on > 0)
on &= (V[:, 2] < -.052) & (V[:, 1] > -.085)


def clean(on):
    for _ in range(10):
        on = on | (adj @ on > 0)
    for _ in range(12):
        on = on & ~(adj @ ~on > 0)
    return on


on = clean(on)
on &= not OWN
print("ear points laid flat", on.sum())
if not OWN:
    deg = np.asarray(adj.sum(1)).ravel()
    L = sp.diags(1 / deg) @ adj - sp.identity(N)
    fr = np.flatnonzero(on)
    fx = ~on
    Lf = L[fr][:, fr].tocsc()
    X = splu(Lf).solve(-(L[fr][:, np.flatnonzero(fx)] @ V[fx]))
    W = V.copy()
    W[fr] = X  # a skin stretched over the border, then bent like the skull round it
    e_ = np.unique(np.sort(np.concatenate([Q[:, [a, (a + 1) % 4]] for a in range(4)]), 1), axis=0)
    for _ in range(
            3
    ):  # bent like the skull round it; the weights follow the true lengths, else the many points of an ear bulge out again
        ln = np.maximum(np.linalg.norm(W[e_[:, 0]] - W[e_[:, 1]], axis=1), 2e-4)
        wd = sp.csr_matrix((np.r_[1 / ln, 1 / ln], (np.r_[e_[:, 0], e_[:, 1]], np.r_[e_[:, 1], e_[:, 0]])),
                           (N, N))
        dg = np.asarray(wd.sum(1)).ravel()
        ml = np.maximum(deg / dg, 2e-4)
        L2 = sp.diags(1 / ml) @ (sp.diags(1 / dg) @ wd - sp.identity(N))
        K = (L2.T @ L2 + 1e-6 * sp.identity(N)).tocsr()
        W[fr] = splu(K[fr][:, fr].tocsc()).solve(-(K[fr][:, np.flatnonzero(fx)] @ V[fx]))
    V = W
    # the patch from the temple over the old ear to the corner of the jaw as one smooth surface: distance from an inner point as a thin plate over the good skin round it
    from scipy.interpolate import RBFInterpolator
    from scipy.spatial import cKDTree
    C0 = np.array([0, -.030, -.080])
    hd = one(V - C0) * [1, 1, 1]
    rr = np.linalg.norm(V - C0, axis=1)
    a_ = np.abs(V[:, 0])
    left = V[:, 0] >= 0
    dent = (V[:, 2] < -.043) & (V[:, 2] > -.085) & (V[:, 1] > -.056) & (V[:, 1] < .000) & (a_ > .045)
    hard = on | dent
    far_ = cKDTree(V[hard]).query(V)[0]
    mk = ss(1 - far_ / .016)
    mk[hard] = 1
    sup = np.flatnonzero(left & (far_ > .004) & (far_ < .034) & (a_ > .02) & (V[:, 1] > -.095))
    cell = np.unique(np.round(V[sup] / .0035).astype(int), axis=0, return_index=True)[1]
    sup = sup[cell]
    f_ = RBFInterpolator(hd[sup], rr[sup], kernel="thin_plate_spline", smoothing=3e-6, degree=1)
    do = np.flatnonzero(mk > .002)
    h_ = hd[do] * np.where(V[do, :1] < 0, [-1, 1, 1], [1, 1, 1])
    r_ = f_(h_)
    t_ = mk[do][:, None]
    W = V.copy()
    W[do] = V[do] * (1 - t_) + (C0 + hd[do] * r_[:, None]) * t_
    print("support", len(sup), "patch moved mm, mean and max",
          (np.linalg.norm(W - V, axis=1)[do].mean() * 1e3).round(2),
          (np.linalg.norm(W - V, axis=1).max() * 1e3).round(1))
    V = W
    print("widest at the ears mm", round(np.abs(V[fr, 0]).max() * 1e3, 1))
out = {}


def ring(k):
    return z["c_" + k]


def strip(rows):  # rows of points (k, n, 3), closed round
    k, n = rows.shape[:2]
    i = np.arange(k * n).reshape(k, n)
    j = np.roll(i, -1, 1)
    a, b, c, d = i[:-1].ravel(), j[:-1].ravel(), j[1:].ravel(), i[1:].ravel()
    return rows.reshape(-1, 3), np.r_[np.c_[a, b, c], np.c_[a, c, d]]


def facing(v, f, way):  # turned so that it looks the given way
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    m = v[f].mean(1)
    bad = (n * way(m)).sum(1) < 0
    f = f.copy()
    f[bad] = f[bad][:, ::-1]
    return f


# ---- lids inwards: along the ball, under lid and lower lid
w = V[ring("water")]
d = w - EYE
l = np.linalg.norm(d, axis=1, keepdims=True)
cen = w.mean(0)
outw = one((w - cen) * [1, 1, 0])
rows = [w]
for s in (.0015, .0035, .0060):
    p = EYE + one(d + outw * s) * np.maximum(l * (1 - s / .006) + .01215 * s / .006, .01205)
    rows.append(p + outw * 0)
lv, lf = strip(np.array(rows))
lf = facing(lv, lf, lambda m: EYE - m)
lf = lf  # seen from the ball's side it does not matter, from outside the first row does
out["lids"] = (lv, np.r_[lf, lf[:, ::-1]])
# ---- the pink corner
co = w[w[:, 0].argmin()]
g = np.linspace(0, np.pi, 13), np.linspace(0, 2 * np.pi, 25)
t, p = np.meshgrid(*g, indexing="ij")
s = np.stack(
    [np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)], -1).reshape(-1, 3)
i = np.arange(13 * 25).reshape(13, 25)
sf = np.r_[np.c_[i[:-1, :-1].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel()],
           np.c_[i[:-1, :-1].ravel(), i[1:, 1:].ravel(), i[:-1, 1:].ravel()]]
tz = lambda a: a
near_ = w[np.argsort(w[:, 0])[:14]].mean(0)
cc = near_ + np.array([.0008, .0001, -.0016])
out["corner"] = (cc + s * [.0026, .0017, .0019], sf)
# ---- eyeball with its cornea
n1, n2 = 64, 96
th = np.linspace(0, np.pi, n1)
r = np.full(n1, .0119)
zc = .00545
rc = .0078
a = np.sin(th)**2 + np.cos(th)**2
b = np.cos(th) * zc
hit = b + np.sqrt(np.maximum(b * b - zc * zc + rc * rc, 0))
r = np.where((np.cos(th) > 0) & (hit > r), hit, r)
t, p = np.meshgrid(th, np.linspace(0, 2 * np.pi, n2), indexing="ij")
e = np.stack(
    [np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)], -1) * r[:, None, None]
i = np.arange(n1 * n2).reshape(n1, n2)
ef = np.r_[np.c_[i[:-1, :-1].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel()],
           np.c_[i[:-1, :-1].ravel(), i[1:, 1:].ravel(), i[:-1, 1:].ravel()]]
cz = json.loads((H / 'cams.json').read_text())['front']
gz = one(SEE.rot(*cz[:3])[2] / cz[6] - EYE)
print('gaze to the painter, deg',
      np.degrees(np.arctan2(gz[0], gz[2])).round(1),
      np.degrees(np.arcsin(gz[1])).round(1))
import cv2, eyes as EY

gz, up_ = EY.gaze(cv2.cvtColor(pics.imread(str(H / "views/front.png")), cv2.COLOR_BGR2RGB), START["front"], cz)
print("the iris' middle lies %.1f mm higher than its dark part" % (up_ * .2245))
print('gaze as painted, deg',
      np.degrees(np.arctan2(gz[0], gz[2])).round(1),
      np.degrees(np.arcsin(gz[1])).round(1))
x_ = one(np.cross([0, 1, 0], gz))
y_ = np.cross(gz, x_)
e = e @ np.array([x_, y_, gz])
out["eye"] = (EYE + e.reshape(-1, 3), ef)
out_gaze = gz
print("front of the cornea z mm", round((EYE[2] + e[0, 0, 2]) * 1e3, 2))
# ---- the mouth: both lips meet behind the line, then the dark
sm = V[ring("seam")]
n_ = len(sm)
k = np.arange(n_)
order = np.argsort(sm[:, 0])
ymid = np.interp(
    sm[:, 0],
    *(lambda x, y: (x[np.argsort(x)], y[np.argsort(x)]))(sm[:, 0],
                                                         np.convolve(
                                                             np.r_[sm[order, 1][:8][::-1], sm[order, 1],
                                                                   sm[order, 1][-8:][::-1]],
                                                             np.ones(17) / 17, "valid")[np.argsort(order)]))
side_ = np.sign(sm[:, 1] - ymid)
sh_ = np.clip((np.abs(sm[:, 0]).max() - np.abs(sm[:, 0])) / .004, 0, 1)
r1 = np.c_[sm[:, 0] * .985, ymid * sh_ + sm[:, 1] * (1 - sh_), sm[:, 2] - .0003 - .0005 * (1 - sh_)]
r2 = np.c_[sm[:, 0] * .96, ymid + side_ * .0004, sm[:, 2] - .0045]
r3 = np.c_[sm[:, 0] * .93, ymid + side_ * .005, sm[:, 2] - .010]
mv, mf = strip(np.array([sm, r1, r2, r3]))
mf = facing(mv, mf, lambda m: np.array([0, 0, 1.]))
out["mouth"] = (mv, np.r_[mf, mf[:, ::-1]])
np.savez(H / _a[2],
         P=V,
         F=F,
         Q=Q,
         mir=mir,
         own_eyes=1,
         gaze=out_gaze,
         ball=EYE,
         **{k: z[k]
            for k in z.files if k.startswith("c_")},
         **{
             "v_" + k: a
             for k, (a, b) in out.items()
         },
         **{
             "f_" + k: b
             for k, (a, b) in out.items()
         })
print({
    k: len(b)
    for k, (a, b) in out.items()
})
