"""lashes and brows as single hairs, by the painted lines and the painted brow.   HEAD=folder hairs.py -> hairs.npz (v_, f_, c_ colour, u_ which edge and how far along, w_ width mm and tone, n_ direction, t_ the strip's side) for lashes and brows, both sides"""
import os, sys, json, numpy as np, cv2
from pathlib import Path

K = Path(__file__).resolve().parent
H = Path(os.environ["HEAD"])
sys.path.insert(0, str(K))
import pics
import see as SEE, light as LI, eyes
from scipy.spatial import cKDTree
from scipy import ndimage as nd

rng = np.random.default_rng(12)
z = np.load(H / "head.npz")
V, F = z["P"], z["F"]
vn = SEE.normals(V, F)
one = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)
EYE = z["ball"] if "ball" in z.files else np.array([.0312, .0028, -.0107])
tree = cKDTree(V)
cams = json.loads((H / "cams.json").read_text())
C = json.loads((H / "character.json").read_text()) if (H / "character.json").exists() else {}
h_ = C.get("hairs", {})


class Hairs:
    def __init__(s):
        s.v, s.f, s.c, s.u, s.w, s.n, s.t, s.k, s.tip, s.point = [], [], [], [], [], [], [], 0, 0., 0

    def add(s, P, N, wide, col, tone):
        r = len(P)
        D = one(np.gradient(P, axis=0))
        X = one(np.cross(D, N))
        a = np.linspace(0, 1, r)
        w = wide * np.interp(a, [0, .25, .6, .85, 1], [1, .95, .72, .42, .0 if s.point else .16])
        s.v.append(np.stack([P - X * w[:, None] * .5e-3, P + X * w[:, None] * .5e-3], 1).reshape(-1, 3))
        s.n.append(np.repeat(N, 2, 0))
        s.t.append(np.repeat(X, 2, 0))
        s.u.append(np.stack([np.tile([0., 1.], r), np.repeat(a, 2)], 1))
        s.w.append(np.stack([np.repeat(w, 2), np.full(2 * r, tone)], 1))
        s.c.append(
            np.array(col)[None] * (.6 + .8 * tone) *
            np.repeat(np.linspace(1 - s.tip, 1 + s.tip, r), 2)[:, None])
        q = np.arange(r - 1) * 2 + s.k
        s.f.append(
            np.concatenate(
                [np.stack([q, q + 1, q + 2], 1),
                 np.stack([q + 1, q + 3, q + 2], 1)[:len(q) - s.point]]))
        s.k += 2 * r

    def out(s):
        return dict(v=np.concatenate(s.v),
                    f=np.concatenate(s.f),
                    c=np.concatenate(s.c),
                    u=np.concatenate(s.u),
                    w=np.concatenate(s.w),
                    n=np.concatenate(s.n),
                    t=np.concatenate(s.t))


def curve(p, d0, d1, ln, r):
    t = np.linspace(0, 1, r)[:, None]
    m = p + d0 * ln * .5
    e = m + d1 * ln * .5
    return (1 - t)**2 * p + 2 * t * (1 - t) * m + t**2 * e


L, B = Hairs(), Hairs()
LC = h_.get("lash", [.013, .007, .005])
Y = np.array([0, 1., 0])


def along(ids):  # the edge from the inner to the outer corner, evenly
    p = V[ids]
    p = p[np.argsort(p[:, 0])]
    p = np.stack([nd.gaussian_filter1d(p[:, k], 1.5, mode="nearest") for k in range(3)], 1)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    return lambda t: np.stack([np.interp(np.asarray(t) * s[-1], s, p[:, k]) for k in range(3)], -1)


for up, ids, n, long_ in ((1, z["c_lashU"], h_.get("upper", 126), h_.get("long", [5.6, 10.2, 10.8])),
                          (-1, z["c_lashL"], h_.get("lower", 52), h_.get("low", [2.0, 3.4, 4.2]))):
    line = along(ids)
    for sd in (1, -1):
        t = np.sort(np.clip(
            (np.arange(n) + .5 + rng.uniform(-.45, .45, n)) / n, 0, 1)) * (.93 if up > 0 else .80) + (
                .055 if up > 0 else .16)
        ro = line(t)
        out = one((ro - EYE) * [1, 0, 1])
        G = np.cumsum(rng.random(n) < .45)
        ln = np.interp(t, [0, .6, 1], long_) * rng.uniform(.70, 1.08, n) * 1e-3
        fan = np.radians(np.interp(t, [0, .35, 1], [-26, 0, 34]) + rng.normal(0, 5, n))
        P = []
        for k in range(n):
            o = out[k]
            f = np.array([
                o[0] * np.cos(fan[k]) + o[2] * np.sin(fan[k]), 0,
                o[2] * np.cos(fan[k]) - o[0] * np.sin(fan[k])
            ])
            lift = rng.normal(0, .08)
            d0, d1 = (one(f + Y * (-.10 + lift)),
                      one(f * .62 + Y * (.85 + lift))) if up > 0 else (one(f * .75 - Y * (.60 + lift)),
                                                                       one(f * .85 - Y * (.30 + lift)))
            P.append(curve(ro[k] - f * .2e-3 + Y * up * rng.uniform(0, .5e-3), d0, d1, ln[k], 6))
        P = np.array(P)
        d, i = tree.query(P)
        s_ = ((P - V[i]) * vn[i]).sum(-1)
        need = np.linspace(.04, .8, 6)[None] * 1e-3
        near = d < .004
        P += vn[i] * (np.where(near, np.maximum(need - s_, 0), 0))[..., None]  # never inside the lid
        for q in np.unique(G):
            m = G == q
            a = np.linspace(0, 1, 6)[None, :, None]**1.5
            P[m] += (P[m].mean(0, keepdims=True) - P[m]) * a * .55
        for k in range(n):
            L.add(P[k] * [sd, 1, 1], np.repeat((one(Y * .55 * up + out[k]) * [sd, 1, 1])[None], 6, 0),
                  .30 if up > 0 else .17, LC, float(np.clip(.42 + rng.normal(0, .12), .1, .8)))
im = cv2.cvtColor(pics.imread(str(H / "views/front.png")), cv2.COLOR_BGR2RGB)
h, w = im.shape[:2]
c = cams["front"]
Nn, W, ok = LI.maps(c, V, F, w, h)
W[~ok] = 9
Lb = eyes.lab(im)
l1 = cv2.GaussianBlur(Lb[..., 0], (0, 0), 1.2)
wide = cv2.GaussianBlur(Lb[..., 0], (0, 0), 22)
R = SEE.rot(*c[:3])
for sd in (1, -1):
    x, y = W[..., 0] * sd, W[..., 1]
    reg = (x > .007) & (x < .0575) & (y > .011) & (y < .034) & ok
    dark = np.clip((np.percentile(l1[reg], 85) * .86 - l1) / 22, 0, 1) * reg
    la, n = nd.label(cv2.GaussianBlur(dark.astype("f"), (0, 0), 1.5) > .18)
    siz = nd.sum(dark, la, range(1, n + 1))
    mk = la == 1 + int(np.argmax(siz))
    dark = dark * mk
    xx_, yy_ = x[mk & (x < .050)], y[mk & (x < .050)]
    pf = np.polyfit(xx_, yy_, 2, w=dark[mk & (x < .050)] + .01)
    off_ = y - np.polyval(pf, x)
    dark = dark * (np.abs(off_) < np.interp(x, [.012, .03, .045, .058], [.0055, .0050, .0038, .0022]))
    mk = dark > 0
    ys, xs = np.nonzero(mk)
    px = W[ys, xs]
    lo, hi = np.percentile(px[:, 0] * sd, [.5, 99.5])
    tint = np.percentile(im[dark > .75], 22, axis=0)
    col = (tint / 255.)**2.2 * h_.get('browtone', 1.1)
    gx, gy = cv2.Sobel(l1, cv2.CV_32F, 1, 0), cv2.Sobel(l1, cv2.CV_32F, 0, 1)
    s_ = lambda a: cv2.GaussianBlur(a, (0, 0), 7)
    an = .5 * np.arctan2(2 * s_(gx * gy),
                         s_(gx * gx) - s_(gy * gy)) + np.pi / 2  # the way the painted hairs run
    m = int(h_.get("brow", 310))
    pick = rng.choice(dark.size, m, p=(dark**.8).ravel() / (dark**.8).sum())
    by, bx = np.unravel_index(pick, dark.shape)
    mid = np.interp(
        np.arange(w),
        *(lambda q: (q, [np.average(np.arange(h), weights=dark[:, a_] + 1e-9)
                         for a_ in q]))(np.flatnonzero(dark.sum(0) > 2)))
    print("brow", sd, "from", (lo * 1e3).round(1), "to", (hi * 1e3).round(1), "mm, painted colour", tint)
    for v_, u_ in zip(by, bx):
        t = np.clip((W[v_, u_, 0] * sd - lo) / (hi - lo), 0, 1)
        a0 = an[v_, u_]
        d = np.array([np.cos(a0), np.sin(a0)])
        d = d * np.sign(d @ np.array([sd, -np.interp(t, [0, .2, .5, 1], [1.6, .6, .1, -.2])]))
        d = d + np.array([sd * .8, -np.interp(t, [0, .15, .45, .75, 1], [1.0, .55, .16, -.20, -.42])
                          ]) * .9 + rng.normal(0, .10, 2)
        d /= np.linalg.norm(d)
        below = np.clip((v_ - mid[u_]) / 14, -1, 1)
        ln = np.interp(t, [0, .3, .7, 1], [5.5, 7.5, 6.5, 3.2]) * rng.uniform(.65, 1.1) / .2245
        e = np.array([sd * .9, -np.interp(t, [0, .5, 1], [.35, .0, -.45]) + .30 * below * -1])
        e /= np.linalg.norm(e)
        q = np.array([u_, v_], "d") + rng.uniform(-.5, .5, 2) - d * ln * .25
        pts = []
        for i in range(5):
            f_ = i / 4
            dd = d * (1 - f_) + e * f_
            dd /= np.linalg.norm(dd)
            q = q + dd * (ln / 4 if i else 0)
            a, b = int(np.clip(q[0], 1, w - 2)), int(np.clip(q[1], 1, h - 2))
            pts.append(W[b, a] + (Nn[b, a] @ R) * np.array([-.10, .35, .55, .60, .45])[i] * 1e-3)
        P = np.array(pts)
        P = np.stack([nd.gaussian_filter1d(P[:, k_], .6, mode="nearest") for k_ in range(3)], 1)
        B.add(P, np.repeat(one(vn[tree.query(P[2])[1]])[None], 5, 0), h_.get("browwide", .10), col,
              float(np.clip(.45 + rng.normal(0, .18), .05, .95)))
o = {}
for n, q in (("lashes", L.out()), ("brows", B.out())):
    o.update({f"{k}_{n}": a for k, a in q.items()})
    print(n, len(q["f"]), "triangles")
np.savez(H / "hairs.npz", **o)
