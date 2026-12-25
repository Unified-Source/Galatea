"""long loose hair, parted in the middle, in single strands: each strand is led over the skull from its root, round the ears, over the shoulders and down the back by gravity, then waved in locks.
    HEAD=folder python -I -B -X utf8 falls.py OUT.npz        character.json "falls" may set numbers; solid.npz (what the hair lies on) is made once from the head and the clothes named in "over" """
import os, sys, json, time, numpy as np
from pathlib import Path

K = Path(__file__).resolve().parent
H = Path(os.environ["HEAD"])
sys.path.insert(0, str(K))
import pics
import see as SEE
from scipy import ndimage as nd
from scipy.spatial import cKDTree

t0 = time.time()
z = np.load(H / "head.npz")
P, F = z["P"], z["F"]
VN = SEE.normals(P, F)
one = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)
ss = lambda x: (lambda t: t * t * (3 - 2 * t))(np.clip(x, 0, 1))
C = json.loads((H / "character.json").read_text(
    encoding="utf8")).get("falls", {}) if (H / "character.json").exists() else {}
g_ = np.random.default_rng(C.get("seed", 5))
ip = np.interp
# ---- what lies under the hair: head, neck, clothes as one filled body, slice by slice
LO, HI, D = np.array([-.30, -.67, -.33]), np.array([.30, .14, .13]), .003
sh = np.ceil((HI - LO) / D).astype(int)
if (H / "solid.npz").exists(): S = np.load(H / "solid.npz")["S"].astype("f")
else:
    pts = [P[::2]]
    T = np.array(C.get("rest", [0, 0, 0]))
    [pts.append(((np.load(p)["v"] - T) / C.get("size", 1.))[::3]) for p in C.get("over", [])]
    A = np.concatenate(pts)
    A = A[(np.abs(A[:, 0]) < .34) & (A[:, 1] > LO[1] - .01)]
    ax = -.085
    ph = np.arctan2(A[:, 0], A[:, 2] - ax)
    r = np.hypot(A[:, 0], A[:, 2] - ax)
    iy = np.round((A[:, 1] - LO[1]) / D).astype(int)
    ip_ = ((ph + np.pi) / (2 * np.pi) * 240).astype(int) % 240
    R = np.zeros((sh[1], 240), "f")
    ok = (iy >= 0) & (iy < sh[1])
    np.maximum.at(R, (iy[ok], ip_[ok]), r[ok])
    R = nd.grey_closing(R, (3, 7), mode=("nearest", "wrap"))
    R = nd.gaussian_filter(R, (1.0, 1.2), mode=("nearest", "wrap"))
    X, Zz = np.meshgrid(LO[0] + D * np.arange(sh[0]), LO[2] + D * np.arange(sh[2]), indexing="ij")
    a = (np.arctan2(X, Zz - ax) + np.pi) / (2 * np.pi) * 240 - .5
    rr = np.hypot(X, Zz - ax)
    occ = np.stack([
        rr < nd.map_coordinates(R[y], [a.ravel() % 240], order=1, mode="wrap").reshape(a.shape)
        for y in range(sh[1])
    ], 1)
    S = (nd.distance_transform_edt(~occ) - nd.distance_transform_edt(occ)).astype("f") * D
    S = nd.gaussian_filter(S, 1.0)
    np.savez(H / "solid.npz", S=S.astype("f2"))
G = np.stack(np.gradient(S, D), -1)
at = lambda A, p: nd.map_coordinates(A, ((p - LO) / D).T, order=1, mode="nearest")
grad = lambda p: one(np.stack([at(G[..., k], p) for k in range(3)], -1))
print("ground ready", round(time.time() - t0, 1), "s")
# ---- roots
line_x, line_y = np.array(
    C.get("line", [[0, 73], [15, 72], [27, 68], [41, 59], [50, 44], [56, 27], [62, 4], [68, -20], [80, -30]
                   ])).T * 1e-3
back_z, back_y = np.array([[-.185, -.062], [-.150, -.062], [-.120, -.050], [-.092, -.026], [-.062, -.020]]).T
fc = P[F].mean(1)
ar = np.linalg.norm(np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]), axis=1)
ax_ = np.abs(fc[:, 0])
hl = np.where(fc[:, 2] > -.062, ip(ax_, line_x, line_y), ip(fc[:, 2], back_z, back_y))
mask = (fc[:, 1] > hl) & (ax_ > .0012)
edge = np.exp(-np.clip(fc[:, 1] - hl, 0, 1) / .010) * (fc[:, 2] > -.07)
part = np.exp(-ax_ / .012) * (fc[:, 1] > .06)
N = int(C.get("strands", 1500))
w = ar * mask * (1 + 4.2 * edge + 1.2 * part)
pick = g_.choice(len(F), N, p=w / w.sum())
root = fc[pick] + g_.normal(0, .0006, (N, 3))
sd = np.where(root[:, 0] > 0, 1., -1.)
np_ = int(N * C.get("parted", .17))
top = P[np.abs(P[:, 0]) < .004]
zz_ = np.linspace(.004, -.172, 60)
ty = np.array([(lambda q: q[:, 1].max()
                if len(q) else 0)(top[(np.abs(top[:, 2] - z_) < .004) & (top[:, 1] > -.01)]) for z_ in zz_])
zr = ip(np.sort(g_.random(np_)), [0, .6, 1], [-.172, -.075, -.0085])
pr = np.c_[sd[:np_] * g_.uniform(.0013, .0024, np_),
           np.interp(-zr, -zz_, ty), zr]
pr = pr[pr[:, 1] > .0]
root[:len(pr)] = pr  # a good part of them start on the parting itself
rank = np.clip((root[:, 1] + .062) / .165, 0, 1)
front = ss((root[:, 2] + .085) / .07)
lane = sd * (ip(np.abs(root[:, 0]), [0, .03, .07], [.012, .042, .066]) + .034 * front + .010 * rank +
             g_.normal(0, .018, N))
high = (.0015 + C.get('full', .024) * rank**1.4) * g_.uniform(.45, 1.05, N) + .0025 * rank
sc_ = root[:, 2] + .30 * np.abs(root[:, 0]) + g_.normal(0, .007, N)
fore = sc_ > np.quantile(sc_, 1 - C.get('fore', .24))
lane = np.where(
    fore, sd * (.066 + .058 * g_.random(N)**1.2), lane
)  # what grows nearest the forehead comes down before the shoulder, as one body and not here and there a strand
YE = ip(np.abs(lane), [0, .06, .10, .15], C.get("ends", [-.530, -.500, -.435, -.355])) + g_.normal(
    0, .018, N) + np.where(g_.random(N) < .22, g_.uniform(.03, .14, N), 0)
ds, ST = .004, 210
YE = np.where(fore, g_.uniform(-.350, -.250, N), YE)
mid_ = (np.abs(root[:, 0]) < .026) & (root[:, 2] < -.085)
lane = np.where(mid_,
                np.random.default_rng(3).normal(0, .017, N),
                lane)  # behind the crown the middle ones fall over the middle, to either side
# ---- the way of each strand
EDGE = np.array(C.get(
    'edge', [[0, .10], [.020, .24], [.031, .80], [.040, 2.0], [.047, 3.8], [.055, 7]
             ])).T  # how steeply the hair falls beside the forehead, by the distance from the middle
EA = np.array(C.get("ear", [.011, -.108]))
EB = np.array([.0245, .0125])


def way(p, k):  # where hair wants to go here
    q = np.abs(p[:, 0])
    y, zz = p[:, 1], p[:, 2]
    on = ss((y + .045) / .05)
    lat = sd * on * (.55 * np.exp(-(q / .035)**2) + .15) * (1 - .92 * ss((-zz - .085) / .045))
    # behind the crown it falls straight down, so that the parting closes
    bk = np.where(y > -.02, .74 * ss((zz + .165) / .05),
                  ip(y, [-.36, -.25, -.12, -.02], [0, .20, .55, .74]) * ss((zz + .215) / .05))
    bk = np.where(
        ~fore & (front > .02) & (y < .03),
        bk * (1 - ss((.03 - y) / .04)) + ss((.03 - y) / .04) * (.30 + .42 * ss((y + .19) / .04)) * ss(
            (zz + .205) / .05), bk)
    bk = np.where(fore & (y < .02), .74 + (.30 * ss((y + .135) / .04) * ss((zz + .085) / .02) - .74) * ss(
        (.02 - y) / .05), bk)
    lx = np.clip((lane * np.where(fore, 1 - .20 * ss((-y - .095) / .07), 1 - C.get('taper', .55) * ss(
        (-y - .24) / .26)) * (1 + .25 * front * ss((-y - .03) / .06) * ss(
            (.22 + y) / .08)) - p[:, 0]) / .05, -1, 1) * np.where(mid_, np.maximum(1 - on, .5),
                                                                  (1 - on) * .46)
    d_ = np.stack([lat + lx, -np.ones(len(p)), -bk], 1)
    wf = (ss((zz + .055) / .035) * ss((y - .015) / .03))[:, None]
    sl = ip(q, *EDGE)
    fr_ = np.stack([sd, -sl, -.30 * np.minimum(sl, 1.6)], 1)
    return one(d_) * (1 - wf) + one(fr_) * wf


p = root + grad(root) * .0004
dr = way(p, 0)
n = grad(p)
dr = one(dr - (dr * n).sum(1, keepdims=True) * n)
Q, NN = [p.copy()], [n.copy()]
alive = np.ones(N, bool)
L = np.full(N, ST)
for k in range(1, ST + 1):
    n = grad(p)
    h = .0004 + high * ss(k * ds / .060) * ip(p[:, 1], [0, .05, .09, .115], [1, .85, .66, .50])
    d = at(S, p)
    des = way(p, k)
    near = ss((h + .010 - d) / .008)
    des -= n * np.minimum((des * n).sum(1), 0)[:, None] * near[:, None]
    dr = one(dr * .84 + one(des) * .16 * (1 + near[:, None]))
    c = (dr * n).sum(1)
    dr = one(dr - n * (np.minimum(c, 0) * near)[:, None])
    e = (np.stack([p[:, 1], p[:, 2]], 1) - EA) / EB
    m = np.linalg.norm(e, axis=1)
    hit = (np.abs(p[:, 0]) > .05) & (m < 1.3)
    o = e / np.maximum(m, 1e-6)[:, None] / EB
    o /= np.linalg.norm(o, axis=1, keepdims=True)
    v2 = dr[:, 1:]
    inn = np.minimum((v2 * o).sum(1), 0) * hit * ss((1.3 - m) / .3)
    dr = dr.copy()
    dr[:, 1:] -= o * inn[:, None]
    dr = one(dr)
    p = p + dr * ds
    e = (np.stack([p[:, 1], p[:, 2]], 1) - EA) / EB
    m = np.linalg.norm(e, axis=1)
    inn = (np.abs(p[:, 0]) > .05) & (m < 1)
    p[inn, 1:] = EA + (e / np.maximum(m, 1e-6)[:, None] * EB)[inn]
    n = grad(p)
    d = at(S, p)
    hold = np.where(p[:, 1] > -.03, .35, 0)
    p += n * np.where(d < h, (h - d) * .6, (h - d) * hold)[:, None]
    off = (np.sign(p[:, 0]) != sd) & (p[:, 1] > -.03) & (p[:, 2] > -.10) & ~mid_
    p[off, 0] = sd[off] * .0006
    Q.append(p.copy())
    NN.append(n.copy())
    done = alive & ((p[:, 1] < YE) | ((k > 45) & (p[:, 1] < -.10) &
                                      (Q[max(0, k - 9)][:, 1] - p[:, 1] < .013)))
    L[done] = k
    alive &= ~done
    if not alive.any(): break
Q, NN = np.stack(Q, 1), np.stack(NN, 1)
print("ways laid", Q.shape, round(time.time() - t0, 1), "s; ended", int((~alive).sum()), "of", N)
np.savez(H / "ways.npz", Q=Q, N=NN, L=L, sd=sd, rank=rank, front=front, lane=lane, high=high)
# ---- every strand on 121 places of its own length, smoothed; locks that wave together
M = 121
a = np.linspace(0, 1, M)
idx = a[None] * L[:, None]
i0 = np.minimum(idx.astype(int), Q.shape[1] - 2)
fr = (idx - i0)[..., None]
r_ = np.arange(N)[:, None]
P0 = Q[r_, i0] * (1 - fr) + Q[r_, i0 + 1] * fr
P0 = nd.gaussian_filter1d(P0, 1.6, axis=1, mode="nearest")
P0[:, 0] = Q[:, 0]
for w_ in (
        6., 4., 3.
):  # it hangs in one long line from the head to the collar and does not follow every hollow under it
    hg = ss((-P0[..., 1] - .005) / .07)[..., None]
    P0 = P0 * (1 - hg) + nd.gaussian_filter1d(P0, w_, axis=1, mode="nearest") * hg
    d = at(S, P0.reshape(-1, 3)).reshape(N, M)
    up_ = np.maximum(.004 + high[:, None] * .5 - d, 0) * hg[..., 0]
    up_ = np.maximum(up_, nd.gaussian_filter1d(nd.maximum_filter1d(up_, 9, axis=1), 5, axis=1))
    P0 = P0 + grad(P0.reshape(-1, 3)).reshape(P0.shape) * up_[..., None]
n0 = one(nd.gaussian_filter1d(NN[r_, i0], 3, axis=1, mode="nearest"))
length = L * ds
arc = a[None] * length[:, None]
nc = int(C.get("locks", 82))
nape = P0[np.arange(N), np.abs(P0[..., 1] + .045).argmin(1)]
feat = np.c_[root * .5, P0[:, 60], P0[:, 100], fore * .25, nape * 1.1]
cen = feat[g_.choice(N, nc, replace=False)]
for _ in range(14):
    lab = cKDTree(cen).query(feat)[1]
    cen = np.stack([feat[lab == c].mean(0) if (lab == c).any() else feat[g_.integers(N)] for c in range(nc)])
lab = cKDTree(cen).query(feat)[1]
nr_ = np.bincount(lab, minlength=nc)
hang = ss((-P0[..., 1] + .050) / .17)  # how far a place hangs free of the head
lead = np.array([
    (lambda m_: m_[np.argmin(np.linalg.norm(feat[m_] - cen[c], axis=1) - .25 * length[m_])])(np.flatnonzero(
        lab == c)) if nr_[c] else 0 for c in range(nc)
])
same = (sd == sd[lead[lab]]) | mid_
# each lock is a roll: its strands lie side by side around it, turn a little to and fro with the waves and end at different heights
short = np.where(np.arange(N) == lead[lab], 1., np.clip(1 - np.abs(g_.normal(0, .10, N)), .70, 1))
LL = lead[lab][:, None]
lm = np.minimum.accumulate(P0[..., 1], 1) - np.arange(M) * 1e-7
ye_ = lm[LL[:, 0], -1] + (1 - short) * np.maximum(-.02 - lm[LL[:, 0], -1], 0)
y0_ = np.minimum(-.04, ye_ + .03)
own_y = lm.copy()
fr0 = np.clip((y0_[:, None] - own_y) / np.maximum(y0_ - own_y[:, -1], 1e-3)[:, None], 0, 1)
own_y = np.where(own_y < y0_[:, None], y0_[:, None] + fr0 * (ye_ - y0_)[:, None], own_y)
la = np.stack(
    [np.interp(-own_y[i], -lm[LL[i, 0]], np.arange(M)) for i in range(N)]
)  # a strand meets its lock at its own height: by length it had to climb back to it, and that made a ring of small loops at the nape
l0 = np.minimum(la.astype(int), M - 2)
lf = (la - l0)[..., None]
lp = P0[LL, l0] * (1 - lf) + P0[LL, l0 + 1] * lf
nf_ = nd.gaussian_filter1d(n0, 10, axis=1, mode="nearest")
lt = one(nd.gaussian_filter1d(np.gradient(lp, axis=1), 3, axis=1, mode="nearest"))
ln_ = nd.gaussian_filter1d(nf_[LL, l0] * (1 - lf) + nf_[LL, l0 + 1] * lf, 4, axis=1, mode="nearest")
ln_ = one(ln_ - (ln_ * lt).sum(-1, keepdims=True) *
          lt)  # the roll's own frame turns slowly, also where collar and neck meet
ls = one(np.cross(lt, ln_))
mid50 = ((P0[:, 60] - lp[:, 60]) * ls[:, 60]).sum(1)
order = np.zeros(N)
for c in range(nc):
    m_ = np.flatnonzero(lab == c)
    order[m_[np.argsort(mid50[m_])]] = (np.arange(len(m_)) + .5) / max(len(m_), 1) * 2 - 1
th0 = order * 1.95 + g_.normal(0, .12, N)
deep = np.where(g_.random(N) < .16, g_.uniform(.25, .6, N), g_.uniform(.82, 1.05, N))
RL = np.clip(C.get("roll", .0026) * np.sqrt(np.maximum(nr_, 1)), .0045, .0135)[lab][:, None] * ip(
    la / (M - 1), [0, .30, .62, .88, 1], [.75, 1, 1, .62, .14])
lam = np.clip(
    np.where(fore[lead], C.get("wave", .076), C.get("wave_back", .092)) + g_.normal(0, .006, nc), .058, .105)
y_ = -lp[..., 1]
drift = cen[lab][:, 4] * 9 + np.abs(cen[lab][:, 3]) * 14
pha = 2 * np.pi * y_ / lam[lab][:, None] + (drift + g_.normal(0, .55, nc)[lab] + g_.normal(0, .07, N))[:,
                                                                                                       None]
amp = (.0006 + C.get("amp", .0090) * hang * ip(a, [0, .5, 1], [.7, 1, 1.05])[None]) * np.clip(
    g_.normal(1, .18, nc), .6, 1.4)[lab][:, None] * ss((y_ + .040) / .15)
th = th0[:, None] + .20 * np.sin(pha + 1.2) + g_.normal(0, .5, nc)[lab][:, None] * hang
rad = ls * np.sin(th)[..., None] + ln_ * np.cos(th)[..., None]
roll = lp + (ls * np.sin(th)[..., None] + ln_ *
             (.52 * np.cos(th) + .34)[..., None]) * (RL * deep[:, None])[..., None]
gt = (C.get("gather", .96) * ss(hang * 1.15) * same[:, None])[..., None]
P1 = P0 * (1 - gt) + roll * gt
N1 = one(n0 * (1 - .66 * gt) + rad * .66 * gt)
Td = one(np.gradient(P1, axis=1))
side = ls * gt + one(np.cross(Td, n0)) * (1 - gt)
P2 = P1 + side * (amp * np.sin(pha))[..., None] + ln_ * (amp * .60 * (1 + np.cos(pha)))[..., None]
tilt = amp * 2 * np.pi / lam[lab][:, None]
N1 = one(N1 + lt * (tilt * .60 * -np.sin(pha) * .8)[..., None])
own = np.cumsum(g_.normal(0, 1, (N, M, 2)), 1)
own = nd.gaussian_filter1d(own, 9, axis=1, mode="nearest")
own -= own[:, :1]
P2 += (side * own[..., :1] + ln_ * np.abs(own[..., 1:]) * .5) * (.00026 * hang)[..., None]
crease = 1 - (gt[..., 0] * .42 * (1 - np.clip(np.cos(th), 0, 1)))
f_ = P2.reshape(-1, 3)
d = at(S, f_)
lift = np.maximum(.0012 - d, 0)
f_ = f_ + grad(f_) * lift[:, None]
P2 = nd.gaussian_filter1d(f_.reshape(P2.shape), .8, axis=1, mode="nearest")
P2[:, 0] = Q[:, 0]
up_y = np.maximum(np.diff(P2[..., 1], axis=1), 0) * (P2[:, 1:, 1] < .02)
st_ = one(np.diff(P2, axis=1))
an_ = np.degrees(np.arccos(np.clip((st_[:, 2:] * st_[:, :-2]).sum(-1), -1, 1)))
print(
    "climbing back, mm in all, worst tenth", (np.percentile(up_y.sum(1), 90) * 1e3).round(1),
    "| bend over 1 %% of the way, degrees: middle %.0f, 99 of 100 %.0f, most %.0f; by height" %
    (np.median(an_), np.percentile(an_, 99), an_.max()), {
        h_: round(float(np.percentile(an_[np.abs(P2[:, 1:-2, 1] - h_) < .02], 98)))
        for h_ in (.05, .0, -.05, -.1, -.15, -.2, -.3)
    })
print("waved", round(time.time() - t0, 1), "s")


# ---- ribbons with as few rows as the bend allows
def rows(c, tol):
    keep = [0]
    while keep[-1] < M - 1:
        s = keep[-1]
        b = s + 1
        for t in range(s + 2, min(M, s + 26)):
            v = c[t] - c[s]
            v = v / (np.linalg.norm(v) + 1e-12)
            q = c[s:t + 1] - c[s]
            if np.linalg.norm(q - (q @ v)[:, None] * v, axis=1).max() > tol: break
            b = t
        keep.append(b)
    return np.array(keep)


fine_ = (edge[pick] > .30) & (np.arange(N) >= len(pr))
stray = np.zeros(N, bool)
stray[g_.choice(np.arange(N), int(C.get('stray', 44)), replace=False)] = True
stray &= ~fine_ & ~fore & (root[:, 1] > .05) | (stray & mid_)
sw = np.cumsum(g_.normal(0, 1, (N, M, 3)), 1)
sw = nd.gaussian_filter1d(sw, 15, axis=1, mode='nearest')
P2 += stray[:, None, None] * (n0 * (.0035 + .006 * ss(a / .3))[None, :, None] +
                              (sw - sw[:, :1]) * .0009 * ss(a / .2)[None, :, None]
                              )  # a few single hairs stand off, as painted
PW = 1024
COL = [(16, 368), (400, 688), (720, 944), (974, 1010)]
kind = np.where(g_.random(N) < C.get("broad", .42), 0, 1)
kind = np.where(fine_, 1, kind)
kind = np.where(stray, 2, kind)
wide = np.where(
    kind == 2, 1.7,
    np.where(kind == 0, g_.uniform(6.5, 10.5, N), g_.uniform(2.6, 4.8, N)) *
    np.where(fine_, .72, 1)) * 1e-3 * (1 - .45 * ((root[:, 2] > -.045) & (root[:, 1] > .045)))
tone = np.clip(.5 + g_.normal(0, .10, nc)[lab] + g_.normal(0, .10, N) - .10 * (kind == 0), .05, .95)
V, NR, TA, UV, U2, FF, WH, CR, k0 = [], [], [], [], [], [], [], [], 0
TOL = np.where(kind == 0, C.get("tolb", .0011), np.where(kind == 2, .0006, C.get("tol", .0008)))
for s in range(N):
    c = P2[s]
    i = rows(c, TOL[s])
    m = len(i)
    q = c[i]
    T_ = one(np.gradient(c, axis=0))[i]
    n = N1[s][i]
    x = one(np.cross(T_, n))
    n = one(np.cross(x, T_))
    w = wide[s] * (ip(a[i], [0, .06, .6, .88, 1], [.30, 1, 1, .62, .10]))
    bend = np.clip(w / 2 / (RL[s][i] * 1.1), .15, .75) * gt[s][i][:, 0] + .22 * (1 - gt[s][i][:, 0])
    V.append(np.stack([q - x * w[:, None] / 2, q + x * w[:, None] / 2], 1).reshape(-1, 3))
    NR.append(one(np.stack([n - x * bend[:, None], n + x * bend[:, None]], 1)).reshape(-1, 3))
    CR.append(np.repeat(crease[s][i], 2))
    TA.append(np.repeat(x, 2, 0))
    UV.append(
        np.stack([
            np.tile(
                np.array(COL[0 if kind[s] == 0 else 3 if kind[s] == 2 else 1 if g_.random() < .7 else 2]) /
                PW, m),
            np.repeat(.004 + .992 * a[i], 2)
        ], 1))
    U2.append(np.stack(
        [np.repeat(w * 1e3, 2), np.full(2 * m, .97 if kind[s] == 2 else tone[s])], 1))
    WH.append(np.full(2 * m, s))
    j = np.arange(m - 1) * 2 + k0
    FF.append(np.concatenate([np.stack([j, j + 1, j + 2], 1),
                              np.stack([j + 1, j + 3, j + 2], 1)]))
    k0 += 2 * m
V, NR, TA, UV, U2, WH, FF = map(np.concatenate, (V, NR, TA, UV, U2, WH, FF))
dq = P2[:, ::2]
dw = np.repeat(np.arange(N), dq.shape[1])
DT = cKDTree(dq.reshape(-1, 3))
O = np.zeros(len(V))  # how little lies over each place: 1 = open to the sky
for d_ in (.003, .0065, .011, .016):
    dd, ii = DT.query(V + NR * d_, k=16, distance_upper_bound=.0048, workers=2)
    st = np.where(np.isfinite(dd), np.r_[dw, -1][ii], -1)
    st[st == WH[:, None]] = -1
    st.sort(1)
    m_ = ((np.diff(st, axis=1) > 0) & (st[:, 1:] >= 0)).sum(1) + (st[:, 0] >= 0)
    O += np.exp(-m_ / 3.2) / 4
O = (.16 + .84 * np.clip(O / np.percentile(O, 92), 0, 1)) * np.concatenate(CR)
O = np.where(stray[WH], np.maximum(O, .8), O)
np.savez(sys.argv[1], V=V, F=FF, N=NR, T=TA, U=UV, U2=U2, O=O, who=WH, kind=kind, lab=lab)
print("hair:", N, "strands,", len(FF), "triangles, rows a strand", round(len(V) / 2 / N, 1), "lowest",
      V[:, 1].min().round(3), "widest",
      np.abs(V[:, 0]).max().round(3), round(time.time() - t0, 1), "s")

# ---- the scalp under it: the hair's own dark tone, a thin line of skin where it is parted
import cv2

tx = np.load(H / "texel.npz")
pos = tx["pos"].astype("d")
on = tx["on"]
ax_ = np.abs(pos[..., 0])
hl = np.where(pos[..., 2] > -.062, ip(ax_, line_x, line_y), ip(pos[..., 2], back_z, back_y))
rnd = nd.gaussian_filter(g_.standard_normal(on.shape), 1.1)
rnd /= rnd.std()
cover = ss((pos[..., 1] - hl + .0042 + .0015 * rnd) / .0115) * on
pl = np.exp(-(ax_ / .0013)**2) * (pos[..., 1] > .055) * ss((pos[..., 2] + .105) / .02)
cover *= 1 - .50 * pl
sk = pics.imread(str(H / "skin.png")).astype("f") / 255
dark = np.array(C.get("scalp", [.010, .018, .060]))**(1 / 2.2)
cover = cv2.GaussianBlur(cover.astype("f"), (0, 0), 1.0)[..., None]
pics.imwrite(str(H / "scalp.png"), (cover[..., 0] * 255).round().astype("u1"))
pics.imwrite(
    str(H / "skin-scalp.png"),
    np.clip((sk * (1 - cover) + dark * (.85 + .15 * rnd[..., None]) * cover) * 255, 0, 255).astype("u1"))
print("scalp", round(time.time() - t0, 1), "s")
