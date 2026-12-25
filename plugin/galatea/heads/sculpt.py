"""what a sculptor adds, laid along the solved lines on the head divided once more: thickness of the lids, fold of the upper lid, border and roll of the lips, closed mouth, philtrum, nostrils, crease round the wings.
    python -I -B -X utf8 sculpt.py FINE.npz OUT.npz"""
import os, sys, numpy as np
from pathlib import Path

HERE = Path(__file__).resolve().parent
H = Path(os.environ["HEAD"])
sys.path.insert(0, str(HERE))
import subdiv, see as SEE
from scipy.spatial import cKDTree
import scipy.sparse as sp

z = np.load(H / sys.argv[1])
P, Q = z["P"], z["Q"]
n0 = len(P)
M, Q3 = subdiv.divide(Q, n0)
V = M @ P
N = len(V)
F = np.concatenate([Q3[:, [0, 1, 2]], Q3[:, [0, 2, 3]]])
EYE = np.array([.0312, .0028, -.0107])
RE = .0119
e = np.unique(np.sort(np.concatenate([Q[:, [a, (a + 1) % 4]] for a in range(4)]), 1), axis=0)
E = {
    tuple(x): n0 + k
    for k, x in enumerate(e.tolist())
}
RINGS = ("lash", "water", "fold", "foldin", "border", "seam", "nosr")


def up(c, closed=False):
    c = c.tolist()
    o = []
    for a, b in zip(c, c[1:] + (c[:1] if closed else [])):
        o += [a] + ([E[tuple(sorted((a, b)))]] if tuple(sorted((a, b))) in E else [])
    return np.array(o + ([] if closed else [c[-1]]))


ch = {k[2:]: up(z[k], k[2:] in RINGS) for k in z.files if k.startswith("c_") and k != "c_seed"}
seed = z["c_seed"]
d, mir = cKDTree(V).query(V * [-1, 1, 1])
ss = lambda x: (lambda t: t * t * (3 - 2 * t))(np.clip(x, 0, 1))
adj = sp.csr_matrix((np.ones(8 * len(Q3)), (np.concatenate(
    [Q3[:, a] for a in range(4)
     for _ in (0, 1)]), np.concatenate([Q3[:, (a + s) % 4] for a in range(4) for s in (1, 3)]))), (N, N))
adj = (adj > 0).astype(float)
deg = np.asarray(adj.sum(1)).ravel()
Av = sp.diags(1 / np.maximum(deg, 1)) @ adj


def dense(p, k=6):
    t = np.linspace(0, 1, k, endpoint=False)
    return np.vstack([p[:-1, None] * (1 - t[None, :, None]) + p[1:, None] * t[None, :, None]]).reshape(-1, 3)


def dist(ids, ring=False):  # how far from the line, and how far along it (0 to 1)
    p = V[np.r_[ids, ids[:1]] if ring else ids]
    L = dense(p)
    d, i = cKDTree(L).query(V)
    return d, i / (len(L) - 1)


def ends(t, a=.12, b=None):
    b = a if b is None else b
    return ss(t / a) * ss((1 - t) / b)


def inside(ring_ids, seed):  # everything on the seed's side of a closed ring
    wall = np.zeros(N, bool)
    wall[ring_ids] = True
    seen = np.zeros(N, bool)
    st = [seed]
    seen[seed] = True
    while st:
        nx = np.unique(adj[st].indices)
        nx = nx[~seen[nx] & ~wall[nx]]
        seen[nx] = True
        st = nx.tolist()
        if seen.sum() > N // 3: return None
    return seen


her = V[:, 0] > -1e-7
D = np.zeros((N, 3))
nn = SEE.normals(V, F)
report = lambda t, i: print(t, "radius over the ball mm",
                            np.round((np.linalg.norm(V[i] - EYE, axis=1) - RE)[::6] * 1e3, 1))
report("lash up", ch["lashU"])
report("lash low", ch["lashL"])
report("water", ch["water"])
report("fold", ch["foldU"])
# ---- lids: the plate lies on the ball like a shell, the fold is a groove with the skin above leaning over it
X = np.zeros((N, 3))
reg = her & (np.hypot((V[:, 0] - .030) / .026, V[:, 1] / .017) < 1) & (V[:, 2] > -.035)
r = V - EYE
l = np.linalg.norm(r, axis=1, keepdims=True)
r = r / l
lid = inside(ch["fold"], int(ch["foldin"][0]))
lid |= np.isin(np.arange(N), ch["fold"])
dl, tl = dist(ch["lashU"])
df, tf = dist(ch["foldU"])
dw, tw = dist(ch["lashL"])
up_ = dl < dw
wU, wF, wL = ends(tl, .15), ends(tf, .22, .30), ends(tw, .12)
plate = reg & lid & up_
t = dl / np.maximum(dl + df, 1e-9)
X += r * (plate * wU * wF * np.sin(np.pi * t) * .00045)[:, None]  # full, not flat
over = reg & ~lid & (df < .012)
g = np.where(lid,
             np.exp(-(df / .0009)**2) * up_, np.exp(-(df / .0006)**2)) * reg * wF
X -= nn * (g * .0011)[:, None]
b = over * (df / .0017) * np.exp(1 - df / .0017) * wF
X += nn * (b * .00060)[:, None] - np.array([0, 1, 0
                                            ]) * (b * .00050)[:, None]  # the skin above leans over the fold
below = reg & ~up_ & (dw > 0) & (V[:, 1] < .002)
X += nn * (below * wL * ((dw / .0024) * np.exp(1 - dw / .0024) * .00018 - np.exp(-(
    (dw - .0066) / .0019)**2) * .00016))[:, None]
D += X
# the skin round the lids is stroked smooth once, the edges themselves are left
hold = np.minimum.reduce([dist(ch[k], True)[0] for k in ("lash", "water")] + [df])
wt = (reg | (her & (np.hypot((V[:, 0] - .030) / .030, V[:, 1] / .021) < 1) & (V[:, 2] > -.045))) * ss(
    (hold - .0012) / .0014) * .5
Y = V + D
for _ in range(24):
    Y = Y + wt[:, None] * (Av @ Y - Y)
D = Y - V
# the skin is never nearer to the ball than a lid is thick
rE = V + D - EYE
lE = np.linalg.norm(rE, axis=1)
dwr = np.minimum(dist(ch["water"], True)[0], 9)
need = RE + .0002 + .0011 * ss(dwr / .0016)
sel = her & (rE[:, 2] > 0) & (lE < need)
print("lifted off the ball", sel.sum(), "most mm",
      ((need - lE)[sel].max() * 1e3).round(2) if sel.any() else 0)
lift = np.where(sel, need - lE, 0)
soft_ = lift.copy()
may = her & (np.hypot((V[:, 0] - .031) / .030, (V[:, 1] + .003) / .024) < 1) & (V[:, 2] > -.035)
for _ in range(260):
    soft_ = np.maximum(
        lift, (Av @ soft_) *
        may)  # what the ball lifts is carried on into the skin round it: no half ball under the lid
D += (rE / np.maximum(lE, 1e-6)[:, None]) * (lift + (soft_ - lift) * ss((hold - .0004) / .0020))[:, None]
# ---- lips
lip = inside(ch["border"], int(seed[0]))
lip2 = inside(ch["border"], int(seed[1]))
lip = lip | lip2
db, _ = dist(ch["border"], True)
ds, _ = dist(ch["seam"], True)
co = V[ch["seam"]]
co = co[co[:, 0].argmax()]
dc = np.linalg.norm(V - co, axis=1)
fade = ss((dc - .0010) / .0065)
mo = her & (np.abs(V[:, 1] + .063) < .022) & (V[:, 2] > -.022) & (V[:, 0] < .036)
X = np.zeros((N, 3))
upl = V[:, 1] > np.interp(V[:, 0],
                          *(lambda p: p[:, np.argsort(p[0])])(V[ch["seU"]][:, :2].T))
print("lip points", lip.sum())
X += nn * (mo * ~lip * np.exp(-((db - .0011) / .0010)**2) * fade * np.where(
    upl, .00016 *
    (1 - .8 * np.exp(-(V[:, 0] / .0035)**2)), .00005))[:, None]  # the pale roll just outside the red
X -= nn * (mo * np.exp(-(db / .0006)**2) * fade *
           np.where(upl, .00014, .00010))[:, None]  # the edge itself, soft
tl = db / np.maximum(db + ds, 1e-9)
X += nn * (mo * lip * np.sin(np.pi * tl) * fade * np.where(upl, .00040, .00035))[:, None]
X -= np.array([0, 0, 1.]) * (mo * np.exp(-(ds / .0011)**2) * (.05 + .95 * fade) *
                             .0006)[:, None]  # both lips roll in at the line between them
y0 = V[ch["seU"][0], 1]
tub = np.exp(-(V[:, 0] / .0045)**2) * np.exp(-((V[:, 1] - y0 - .0028) / .0026)**2) * mo
two = np.exp(-((V[:, 0] - .0075) / .0055)**2) * np.exp(-((V[:, 1] - y0 + .0045) / .0032)**2) * mo
X += np.array([0, 0, 1.]) * (tub * .00030 + two * .00025)[:, None]
q_ = V - co
pit = np.exp(-(np.hypot(q_[:, 0] - .0022, q_[:, 1]) / .0034)**2) * her * (V[:, 2] > -.03) * (V[:, 2] < .012)
X -= nn * (pit * .00010)[:, None]  # the small pit beside the corner
dt = dist(ch['toU'])[0]
X -= np.array([0, 1., 0]) * (mo * np.exp(-(dt / .0024)**2) * fade * .00048)[:, None]
D -= np.array([0, 1., 0]) * (reg * np.exp(-(df / .0014)**2) * wF *
                             .00032)[:, None]  # measured: bow and fold stood a hair too high
# the lips touch: both edges meet on one line, softly at the corner
sr = ch["seam"]
Vs = V + D + X
sp_ = Vs[sr]
o_ = np.argsort(sp_[:, 0])
g_ = np.linspace(sp_[:, 0].min(), sp_[:, 0].max(), 60)
ym = np.array([np.average(sp_[:, 1], weights=np.exp(-((sp_[:, 0] - a) / .0011)**2) + 1e-9) for a in g_])
zm = np.array([np.average(sp_[:, 2], weights=np.exp(-((sp_[:, 0] - a) / .0011)**2) + 1e-9) for a in g_])
dy = np.interp(sp_[:, 0], g_, ym) - sp_[:, 1]
dz = np.interp(sp_[:, 0], g_, zm) - sp_[:, 2]
dds, jj = cKDTree(sp_).query(Vs)
side_ = np.where(Vs[:, 1] > np.interp(np.abs(Vs[:, 0]), g_, ym), 1, -1)
w_ = np.exp(-(dds / .0013)**2) * mo
print("lips closed by mm",
      np.abs(dy).max().round(5) * 1e3)
X[:, 1] += w_ * dy[jj] * .96
X[:, 2] += w_ * dz[jj] * .9
# ---- philtrum: two soft ridges from the nose to the peaks of the bow, the hollow between
y0, y1 = V[ch["toU"]][:, 1].max(), -.0450
tp = np.clip((V[:, 1] - y0) / (y1 - y0), 0, 1)
cx = .0056 * (1 - tp) + .0034 * tp
pw = ss((V[:, 2] - .001) / .008) * her * (V[:, 1] > y0 - .003) * (V[:, 1] < y1 + .004)
pw = pw * ss((V[:, 1] - y0 + .001) / .005) * ss((y1 + .003 - V[:, 1]) / .006)
X += nn * (pw *
           (np.exp(-((V[:, 0] - cx) / .0024)**2) * .00020 - np.exp(-(V[:, 0] / .0026)**2) * .00025))[:, None]
# ---- nose: the opening goes up and back, the crease runs round the wing
hole = inside(ch["nosr"], int(seed[2]))
dn, _ = dist(ch["nosr"], True)
print("nostril points", hole.sum())
X += np.array([-.10, .80, -.35]) * (her * hole * ss(dn / .0030) * .0085)[:, None]
X -= nn * (her * ~hole * np.exp(-(dn / .0007)**2) * -.00012)[:, None]
dk, tk = dist(ch["crease"])
X -= nn * (her * ~hole * np.exp(-(dk / .0010)**2) * ends(tk, .30, .25) * .00055)[:, None]
D += X
# the mouth's corner: the last millimetres are smoothed as one closed skin (both edges sewn), so the line fades out, then a small dimple beside it
W = V + D
sq = ch["seam"]
o2 = np.argsort(V[sq, 0])
ic = sq[int(V[sq, 0].argmax())]
ml = np.interp(V[sq, 0], np.linspace(V[sq, 0].min(), V[sq, 0].max(), 40), [
    np.average(V[sq, 1], weights=np.exp(-((V[sq, 0] - a) / .0015)**2) + 1e-9)
    for a in np.linspace(V[sq, 0].min(), V[sq, 0].max(), 40)
])
A, B_ = sq[V[sq, 1] >= ml], sq[V[sq, 1] < ml]
mate = np.r_[B_[cKDTree(V[B_][:, :1]).query(V[A][:, :1])[1]], A[cKDTree(V[A][:, :1]).query(V[B_][:, :1])[1]]]
me = np.r_[A, B_]
cc = W[ic].copy()
e = np.r_[F[:, :2], F[:, 1:], F[:, ::2]]
e = np.r_[e, e[:, ::-1]]
dW = np.linalg.norm((W - cc) * [1, 1, .7], axis=1)
act = (dW < .016) & her
e = np.unique(e[act[e[:, 0]]], axis=0)
cnt = np.maximum(np.bincount(e[:, 0], minlength=N), 1)
wc = np.exp(-(dW / .0036)**2) * act
for _ in range(int(os.environ.get("CORNER", "60"))):
    L_ = np.stack([np.bincount(e[:, 0], W[e[:, 1], k], N) for k in range(3)], 1) / cnt[:, None] - W
    L2 = L_.copy()
    L2[me] = (L_[me] + L_[mate]) / 2
    W += (act * wc * .6)[:, None] * L2
    m_ = (W[me] + W[mate]) / 2
    W[me] += (m_ - W[me]) * np.minimum(1, wc[me] * 3)[:, None]
drift = cc - W[ic]
W += np.exp(-(dW / .006)**2)[:, None] * act[:, None] * drift
q_ = W - cc
W -= nn * (np.exp(-(np.hypot(q_[:, 0] - .0014, q_[:, 1] + .0004) / .0027)**2) * act * .00038)[:, None]
W[:, 0] -= np.exp(-(dW / .0065)**2) * act * float(os.environ.get('NARROW', '.0009'))
gx = np.linspace(W[sq, 0].min(), W[sq, 0].max(), 160)
K_ = np.exp(-((W[sq, 0][None] - gx[:, None]) / .0005)**2) + 1e-12
cy, cz = (K_ @ W[sq, 1]) / K_.sum(1), (K_ @ W[sq, 2]) / K_.sum(1)
one = ss((W[sq, 0] - cc[0] + .0075) / .004)
W[sq, 1] += one * (np.interp(W[sq, 0], gx, cy) - W[sq, 1])
W[sq, 2] += one * (np.interp(W[sq, 0], gx, cz) - W[sq, 2])
print("corner smoothed, sides", len(A), len(B_), "drift mm", (np.linalg.norm(drift) * 1e3).round(2))
D = W - V
D[mir] = np.where(her[:, None], D * [-1, 1, 1], D[mir])
D[her] = D[her]
mid = np.abs(V[:, 0]) < 1e-7
D[mid, 0] = 0
np.savez(H / sys.argv[2], P=V + D, P0=V, Q=Q3, F=F, mir=mir, **{"c_" + k: v for k, v in ch.items()})
print("points", N, "triangles", len(F), "moved max mm",
      np.linalg.norm(D, axis=1).max() * 1e3)
