"""a head on our own CC0 net from three calm views at once (front, half, profile), for any character.  Unknown: the cameras (perspective), 181 shapes of the net, and a smooth push for what is left.
Seen: painted lines (lids, fold, lips, nostrils, wings), single points, the outline in every view, and the painted skin's shading.  Everything of the character is in CHARACTER/marks.json; pictures stand in CHARACTER/views (prep.py), .2245 mm a point.
    HEAD=folder fit.py [rounds]  -> fit.npz (metres: pupils' line y=0, front of the eyeball z=0, looks along +z, own left is +x), cams.json"""
import os

os.environ.update(OPENBLAS_NUM_THREADS=os.environ.get("THREADS", "2"),
                  OMP_NUM_THREADS=os.environ.get("THREADS", "2"))
import sys, json, numpy as np
from pathlib import Path

HERE = Path(__file__).resolve().parent
H = Path(os.environ['HEAD'])
sys.path.insert(0, str(HERE))
import base, rings
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import least_squares
from scipy.interpolate import PchipInterpolator, splprep, splev

S = .2245e-3
F0 = 1 / S
mir = base.mir
# ---- the start: the young woman of the net, sized to the pupils
top = base.B0[:, 1].max()
k0 = 1.045
V0 = (base.B0 - [0, top - .1078, .1275]) * k0
T = base.T * k0
nT = len(T)
Q = base.Q
head = np.flatnonzero((V0[:, 1] > -.235) & (np.abs(V0[:, 0]) < .115))
is_h = np.zeros(len(V0), bool)
is_h[head] = True
eyeL = dict(lash=rings.ring(6785, 6784)[0],
            water=rings.ring(7774, 7773)[0],
            fold=rings.ring(11515, 11514)[0],
            foldin=rings.ring(6789, 6788)[0])
mouth = dict(seam=rings.ring(474, 7229)[0], border=rings.ring(455, 7214)[0], wide=rings.ring(494, 7243)[0])
# faces of the outer skin: from the forehead over every edge, but not through the eyes, not into the mouth
wall = set()
for r in (eyeL["water"], [int(mir[i]) for i in eyeL["water"]], mouth["seam"]):
    wall |= {tuple(sorted((r[i], r[(i + 1) % len(r)]))) for i in range(len(r))}
qh = np.flatnonzero(is_h[Q].all(1))
okq = set(qh.tolist())
st = [
    int(rings.vf[int(
        np.flatnonzero((np.abs(V0[:, 0]) < 2e-3) & (V0[:, 2] > -.03))[np.argmax(
            V0[(np.abs(V0[:, 0]) < 2e-3) & (V0[:, 2] > -.03), 1])])].__iter__().__next__())
]
skin = set()
while st:
    f = st.pop()
    if f in skin or f not in okq: continue
    skin.add(f)
    q = Q[f]
    for i in range(4):
        e = tuple(sorted((int(q[i]), int(q[(i + 1) % 4]))))
        if e not in wall: st += [g for g in rings.ef[e] if g not in skin]
skin = np.array(sorted(skin))
F = np.concatenate([Q[skin][:, [0, 1, 2]], Q[skin][:, [0, 2, 3]]])
ear = (np.abs(V0[:, 0]) > .066) & (V0[:, 2] < -.055) & (V0[:, 1] > -.075) & (V0[:, 1] < .03)
FR = F[~ear[F].any(1)]
print("skin faces", len(skin), "of", len(qh))


def rot(yaw, pitch, roll):
    cy, sy, cp, sp, cr, sr = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch), np.cos(roll), np.sin(
        roll)
    return np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]]) @ np.array([[1, 0, 0], [0, cp, -sp], [
        0, sp, cp
    ]]) @ np.array([[cy, 0, -sy], [0, 1, 0], [sy, 0, cy]])  # her face to the picture's left: yaw > 0


def see(c, p):
    q = p @ rot(*c[:3]).T
    return c[3] * q[:, :2] * [1, -1] / (1 - q[:, 2:] * c[6]) + c[4:6]


def jac(c, p):  # d pixel / d point, 2x3 for each
    R = rot(*c[:3])
    q = p @ R.T
    w = 1 / (1 - q[:, 2] * c[6])
    a = np.array([1, -1.])[None, :, None] * R[None, :2] * (c[3] * w)[:, None, None]
    return a + (np.array([1, -1.]) * q[:, :2])[:, :, None] * R[2][None, None] * (c[3] * w * w * c[6])[:, None,
                                                                                                      None]


# ---- painted lines
def line(p, step=4.0, s=0.0):
    p = np.array(p, "d")
    p = p[np.r_[True, np.linalg.norm(np.diff(p, axis=0), axis=1) > .05]]
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    t = np.arange(0, d[-1], step)
    q = np.c_[PchipInterpolator(d, p[:, 0])(t),
              PchipInterpolator(d, p[:, 1])(t)]
    g = np.gradient(q, axis=0)
    g /= np.linalg.norm(g, axis=1, keepdims=True)
    return q, np.c_[g[:, 1], -g[:, 0]]


up_ = lambda r, cond: [i for i in r if cond(i)]
L = eyeL
m_ = lambda r: [int(mir[i]) for i in r]
hi = lambda r, a, b: r[r.index(a):r.index(b) + 1] if r.index(a) <= r.index(b) else r[r.index(a):
                                                                                     ] + r[:r.index(b) + 1]
lashU = hi(L["lash"], 6886, 6802)
waterL = hi(L["water"], 7782, 7797)
foldU = hi(L["fold"], 11511, 11497)
seU, seL = [474, 7229, 7228, 7227, 7226, 11964, 7225, 7179, 7178, 7193], [493, 7242, 7236, 7230, 7197]
toU = [455, 7214, 7210, 7215, 7169, 11956, 7170, 7171]
loB = [492, 7241, 7235, 7166]
full = lambda r: r + [int(mir[i]) for i in r if mir[i] != i]
crease = [11669, 7057, 7119, 7121, 7120]
edge = [7098, 7099, 7080, 7119, 7121]
nos = [7090, 7089, 7125, 7083, 7086, 7087]
out_ = lambda r, a: [i for i in r if V0[i, 0] > a]
in_ = lambda r, a: [i for i in r if V0[i, 0] < a]
cor = 10375
# every painted line and point has a name; here stands which points of the net belong to it, and how much it weighs
RING = dict(front=dict(l_up=(lashU, 1.),
                       r_up=(m_(lashU), 1.),
                       l_low=(waterL, 1.),
                       r_low=(m_(waterL), 1.),
                       l_fold=(foldU, .8),
                       r_fold=(m_(foldU), .8),
                       mouth=(full(seU) + full(seL), 1.),
                       lip_top=(full(toU), 1.),
                       lip_low=(full(loB), 1.),
                       l_wing=(edge, 1.2),
                       r_wing=(m_(edge), 1.2),
                       l_nos=(nos, .8),
                       r_nos=(m_(nos), .8)),
            half=dict(l_crease=(crease, 1.2),
                      l_nos=(nos, .8),
                      mouth=(full(seU), .6),
                      l_up=(out_(lashU, .024), .9),
                      l_low=(out_(waterL, .024), .9),
                      l_fold=(out_(foldU, .021), .7),
                      r_up=(m_(in_(lashU, .038)), .7),
                      r_low=(m_(in_(waterL, .038)), .7),
                      r_fold=(m_(in_(foldU, .040)), .6)),
            side=dict(l_crease=(crease, 1.2),
                      l_nos=(nos, .8),
                      l_up=(out_(lashU, .032), 1.),
                      l_low=(out_(waterL, .032), 1.),
                      l_fold=(out_(foldU, .032), .8)))
SPOT = dict(front=dict(l_in=(6850, 1.5),
                       r_in=(mir[6850], 1.5),
                       l_out=(6805, 1.2),
                       r_out=(mir[6805], 1.2),
                       m_l=(cor, 2),
                       m_r=(mir[cor], 2),
                       l_wing=(7080, .6),
                       r_wing=(mir[7080], .6),
                       l_wing_low=(7121, .6),
                       r_wing_low=(mir[7121], .6),
                       sub=(343, 1.),
                       tip=(302, .6),
                       bow=(455, 1.)),
            half=dict(l_wing=(7057, .6),
                      l_wing_low=(7121, .6),
                      r_in=(mir[6850], 1.),
                      l_in=(6850, 1.),
                      l_out=(6805, 1.),
                      m_l=(cor, 1.),
                      m_r=(mir[cor], .8),
                      lip_low=(492, .8),
                      sto=(474, .8)),
            side=dict(l_wing=(7057, .6),
                      l_wing_low=(7121, .6),
                      l_out=(6805, 1.4),
                      m_l=(cor, 1.),
                      sub=(343, .8)))
MID = dict(front=(518, 800), half=(450, 850), side=(330, 700))
STEP = dict(front=7, half=7, side=5)
C, W, CUR, P, BROW = {}, {}, {}, {}, {}


def marks(J):
    """takes what a marks.json says; what it does not say is not asked for"""
    for v in ("front", "half", "side"):
        m = J.get(v, {})
        q_, n_, w_ = [], [], []
        for r in m.get("rim", []):
            q, n = line(r["p"], STEP[v])
            n = n * np.where(((q - MID[v]) * n).sum(1) < 0, -1, 1)[:, None]
            q_.append(q)
            n_.append(n)
            w_.append(
                np.full(len(q), r.get("w", 1.)) if np.isscalar(r.get("w", 1.)) else np.
                interp(np.linspace(0, 1, len(q)), np.linspace(0, 1, len(r["w"])), r["w"]))
        C[v] = (np.concatenate(q_), np.concatenate(n_))
        W[v] = np.concatenate(w_)
        CUR[v] = [(np.array(RING[v][k][0]), *line(p, 1.0), RING[v][k][1] * m.get("trust", {}).get(k, 1.))
                  for k, p in m.get("lines", {}).items() if k in RING[v]]
        P[v] = [(SPOT[v][k][0], p, SPOT[v][k][1] * m.get("trust", {}).get("." + k, 1.))
                for k, p in m.get("points", {}).items() if k in SPOT[v]]
        BROW[v] = [np.array(b, "i") for b in m.get("brows", [])]


# the wings of the nose: their outermost point just now
wing = [
    i for i in range(len(V0))
    if V0[i, 0] > .010 and V0[i, 0] < .024 and -.052 < V0[i, 1] < -.028 and V0[i, 2] > -.012 and is_h[i]
]
EYE = np.array([.0312, .0028, float(os.environ.get('EZ', '-.0107'))])
RE = .0119  # her left eyeball: 12.3 mm behind the front of the cornea
cam = dict(front=np.array([0, 0, 0, F0, 518, 595, .7]),
           half=np.array([.72, 0, 0, F0, 370, 595, .7]),
           side=np.array([np.radians(float(os.environ.get('YAW', '85'))), 0, 0, F0, 243.5, 595, .7]))
SC = np.array([.1, .1, .1, 300, 20, 20, .3])
YAW = np.radians(float(os.environ.get('YAW',
                                      '85')))  # the painted side is a true profile: no far eye, no far lashes


def normals(V):
    cr = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    n = np.zeros_like(V)
    [np.add.at(n, F[:, k], cr) for k in range(3)]
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def neck(V):
    return (V[:, 2] < -.040) & (
        np.interp(V[:, 2], (-.200, -.140, -.100, -.080, -.062, -.040),
                  (-.020, -.026, -.034, -.046, -.068, -.084)) - V[:, 1] > .012
    )  # well under the jaw: in front and half view its edge is not the jaw's, the painted jaw must not pull at it


def rim(c, V, vn):
    """the rim as points inside triangles (three numbers, three shares), in pixels, with the outward way in the picture"""
    R = rot(*c[:3])
    eye = R[2] / c[6] if c[6] > 1e-6 else R[2] * 1e3
    g = ((eye - V) * vn).sum(1)
    fr = FR if abs(c[0]) > 1. else FR[~neck(V)[FR].any(1)]
    a = g[fr]
    s = a > 0
    m = s.any(1) & ~s.all(1)
    f, a = fr[m], a[m]
    s = a > 0
    odd = np.where(s.sum(1) == 1, s.argmax(1), (~s).argmax(1))
    r = np.arange(len(f))
    i, j, k = f[r, odd], f[r, (odd + 1) % 3], f[r, (odd + 2) % 3]
    ai, aj, ak = a[r, odd], a[r, (odd + 1) % 3], a[r, (odd + 2) % 3]
    t, u = ai / (ai - aj), ai / (ai - ak)
    w = np.c_[(1 - t + 1 - u) / 2, t / 2, u / 2]
    ids = np.c_[i, j, k]
    p = (V[ids] * w[:, :, None]).sum(1)
    n = (vn[ids] * w[:, :, None]).sum(1)
    n2 = (n @ R.T)[:, :2] * [1, -1]
    n2 /= np.maximum(np.linalg.norm(n2, axis=1, keepdims=True), 1e-9)
    return ids, w, see(c, p), n2


def meet(v, c, V, vn, cap):
    ids, w, p, n2 = rim(c, V, vn)
    q, n = C[v]
    d = np.linalg.norm(p[None] - q[:, None], axis=2) + 60 * np.clip(.75 - n @ n2.T, 0, 2)
    k = d.argmin(1)
    r = ((q - p[k]) * n).sum(1)
    ok = d[np.arange(len(k)), k] < cap
    return ids[k], w[k], r, ok


def curve(v, c, V):
    for ids, q, n, w in CUR.get(v, []):
        p = see(c, V[ids])
        k = np.linalg.norm(p[:, None] - q[None], axis=2).argmin(1)
        yield ids, ((q[k] - p) * n[k]).sum(1), n[k], w


def solve(v, V, vn, cap):
    c0 = cam[v]

    def res(u):
        c = c0 + u * SC
        i, w, r, ok = meet(v, c, V, vn, cap)
        out = [np.where(ok, np.clip(r, -30, 30), 0) * W[v] * .7]
        for ids, t, w_ in P[v]:
            out.append((see(c, V[[ids]])[0] - t) * w_ * 2)
        for ids, r, n, w_ in curve(v, c, V):
            out.append(r * w_ * .6)
        want = dict(front=[0, 0, 0], half=[c[0], 0, 0], side=[YAW, 0, 0])[v]
        out.append(
            (c[:3] - want) *
            np.array([[60, 120, 60], [0, 150, 150], [float(os.environ.get('YAWHOLD', '2500')), 500, 150]
                      ][("front", "half", "side").index(v)]))
        out.append([(c[3] / F0 - 1) * (3000 if v == "front" else 250),
                    (c[6] - .7) * float(os.environ.get('FAR', '120'))])
        return np.concatenate([np.ravel(x) for x in out])

    o = least_squares(res, np.zeros(7), diff_step=2e-3, loss="soft_l1", f_scale=5., max_nfev=15)
    return c0 + o.x * SC


# ---- what may move
pit = V0.copy()
rng = np.random.default_rng(1)


def spread(p, n):
    o = [0]
    d = np.linalg.norm(p - p[0], axis=1)
    [(o.append(int(d.argmax())),
      d.__setitem__(slice(None), np.minimum(d, np.linalg.norm(p - p[o[-1]], axis=1)))) for _ in range(n - 1)]
    return p[np.array(o)]


su = np.unique(F)
ha_ = su[(V0[su, 0] >= -1e-6) & ~ear[su]]
wide = spread(V0[ha_[V0[ha_, 1] > -.16]], 120)
f_ = ha_[(V0[ha_, 2] > -.035) & (V0[ha_, 1] > -.115) & (V0[ha_, 1] < .03) & (V0[ha_, 0] < .055)]
fine = spread(V0[f_], 150)


def push(p):
    o = []
    for hh, sg in ((wide, .024), (fine, .0085)):
        g = lambda q: np.exp(-((q[:, None] - hh[None])**2).sum(2) / (2 * sg * sg))
        a, b = g(p), g(p * [-1, 1, 1])
        o.append((a - b, a + b))
    return np.concatenate([x[0] for x in o], 1), np.concatenate([x[1] for x in o], 1)


Bo, Be = push(V0[head])
nb = Bo.shape[1]
at = np.full(len(V0), -1)
at[head] = np.arange(len(head))
ss = lambda x: (lambda t: t * t * (3 - 2 * t))(np.clip(x, 0, 1))
low = ss((V0[head, 1] + .205) / .06)
x, y, z = V0[head].T
aff = np.stack([
    np.c_[x, 0 * x, 0 * x], np.c_[0 * x, y, 0 * x], np.c_[0 * x, 0 * x, z], np.c_[0 * x, 0 * x, y],
    np.c_[0 * x, 0 * x + .01, 0 * x], np.c_[0 * x, 0 * x, 0 * x + .01]
])
G = np.zeros((len(head), 3, nT + 6 + 3 * nb), "f")
G[:, :, :nT] = np.moveaxis(T[:, head], 0, 2)
G[:, :, nT:nT + 6] = np.moveaxis(aff, 0, 2)
o_ = nT + 6
G[:, 0, o_:o_ + nb] = Bo * .001
G[:, 1, o_ + nb:o_ + 2 * nb] = Be * .001
G[:, 2, o_ + 2 * nb:] = Be * .001
G *= low[:, None, None]
nP = G.shape[2]
back = head[(V0[head, 2] < -.115) & (V0[head, 1] > -.06)][::6]
foot = head[(V0[head, 1] < -.175)][::4]
crown = head[(V0[head, 1] > .062) & (V0[head, 2] < -.045)][::3]
print("points", len(head), "unknown", nP, "held",
      len(back) + len(foot))
SM0 = 0
# ---- the surface between the lines: the push stays smooth, and the painted skin's shading says which way it faces
import cv2, eyes, prep, see as SEE
from PIL import Image
import scipy.sparse as sp

cv2.setNumThreads(1)
sk = np.unique(FR)
e_ = np.unique(np.sort(np.concatenate([Q[skin][:, [i, (i + 1) % 4]] for i in range(4)]), 1), axis=0)
e_ = e_[(at[e_] >= 0).all(1)]
el = np.linalg.norm(V0[e_[:, 0]] - V0[e_[:, 1]], axis=1)
wd = sp.csr_matrix(
    (np.r_[1 / el, 1 / el], (np.r_[at[e_[:, 0]], at[e_[:, 1]]], np.r_[at[e_[:, 1]], at[e_[:, 0]]])),
    (len(head), ) * 2)
dg = np.maximum(np.asarray(wd.sum(1)).ravel(), 1e-9)
LG = sp.diags(1 / dg) @ wd - sp.identity(len(head))
keepL = np.flatnonzero(dg > 1)
LG = (LG[keepL].toarray().astype("f"))
ln = np.array(1 / (wd[keepL] != 0).sum(1)).ravel() * dg[keepL]
LG *= (ln * 1.0)[:, None]  # change of bend, 1/m x m
KS = np.zeros((nP, nP))
for a in range(3):
    X_ = (LG @ G[:, a, :]).astype("d")
    KS += X_.T @ X_
SM = float(os.environ.get("SMOOTH", "60"))
SH = float(os.environ.get("SHADE", "14"))
print("smooth", SM, "shade", SH)
PIC = {}
START = json.loads((H / 'start.json').read_text())
TONE = START['tone']
BEARDED = START.get('beard', False)


def pictures():
    for v in cam:
        im = np.array(Image.open(H / f"views/{v}.png").convert("RGB"))
        lab = cv2.cvtColor(im.astype("f") / 255, cv2.COLOR_RGB2LAB)
        l2 = cv2.GaussianBlur(lab, (0, 0), 2)
        ch = np.hypot(l2[..., 1], l2[..., 2])
        ok = eyes.skin(l2, TONE, .9)
        ok = cv2.erode(ok.astype("u1"), np.ones((9, 9))) > 0
        r = cv2.medianBlur(im[..., 0], 21).astype("f") / 255
        r = cv2.GaussianBlur(r**2.2, (0, 0), 5)
        for pg in BROW.get(v, []):
            m_b = np.zeros(ok.shape, 'u1')
            cv2.fillPoly(m_b, [pg], 1)
            ok &= cv2.dilate(m_b, np.ones((13, 13))) == 0  # brows are hair, not shade
        if BEARDED:  # hair, not shade
            ok &= cv2.dilate(eyes.beard(lab[..., 0], TONE, START[v].get("mouth_y", START["front"]["mouth_y"]), prep.ground(im, lab)).astype("u1"), np.ones((31, 31))) == 0
        hair = cv2.morphologyEx((~ok).astype('u1'), cv2.MORPH_OPEN, np.ones((31, 31)))
        ok &= cv2.dilate(hair, np.ones(
            (45, 45))) == 0  # beside the hair the skin is painted darker: no shape in that
        PIC[v] = (r, ok)


inner = np.zeros(len(V0), bool)  # not judged by shade: lids, lips, nostrils
cx = np.abs(V0[:, 0])
inner |= V0[:, 2] < -.052
inner |= (np.hypot((cx - .0285) / .021,
                   (V0[:, 1] - .001) / np.where(V0[:, 1] > .001, .0135, .0185)) < 1) & (V0[:, 2] > -.045)
inner |= (np.hypot(cx / .029, (V0[:, 1] + .0625) / .0135) < 1) & (V0[:, 2] > -.02)
inner |= (cx < .020) & (V0[:, 1] < -.030) & (V0[:, 1] > -.046) & (V0[:, 2] > .0)
sh9 = lambda n: np.c_[np.ones(len(n)), n, n[:, 0] * n[:, 1], n[:, 0] * n[:, 2], n[:, 1] * n[:, 2], n[:, 0]**2
                      - n[:, 1]**2, 3 * n[:, 2]**2 - 1]


def dsh9(n, a):
    x, y, z = n.T
    return np.c_[a[1] + a[4] * y + a[5] * z + 2 * a[7] * x, a[2] + a[4] * x + a[6] * z - 2 * a[7] * y,
                 a[3] + a[5] * x + a[6] * y + 6 * a[8] * z]


def dnormals(V):
    """how each skin point's normal turns with every unknown: (points, 3, unknown)"""
    f = F[(at[F] >= 0).all(1)]
    e1, e2 = V[f[:, 1]] - V[f[:, 0]], V[f[:, 2]] - V[f[:, 0]]
    cr = np.cross(e1, e2)
    n = np.zeros((len(head), 3))
    [np.add.at(n, at[f[:, k]], cr) for k in range(3)]
    l = np.maximum(np.linalg.norm(n, axis=1), 1e-12)
    n /= l[:, None]
    X = lambda u: np.stack([
        np.stack([0 * u[:, 0], -u[:, 2], u[:, 1]], 1),
        np.stack([u[:, 2], 0 * u[:, 0], -u[:, 0]], 1),
        np.stack([-u[:, 1], u[:, 0], 0 * u[:, 0]], 1)
    ], 1)  # X(u) w = u x w
    A1, A2 = -X(e2), X(e1)
    nf = len(f)
    r, c, d = [], [], []  # d cr = e1' x e2 + e1 x e2'  ;  e1' x e2 = -X(e2) e1'
    for M_, q in ((A1, 1), (A2, 2)):
        for sgn, col in ((1., f[:, q]), (-1., f[:, 0])):
            for k in range(3):
                for i in range(3):
                    for j in range(3):
                        r.append(at[f[:, k]] * 3 + i)
                        c.append(at[col] * 3 + j)
                        d.append(sgn * M_[:, i, j])
    D = sp.csr_matrix((np.concatenate(d), (np.concatenate(r), np.concatenate(c))), (len(head) * 3, ) * 2)
    Y = (D @ G.reshape(len(head) * 3, nP)).reshape(len(head), 3, nP) / l[:, None, None]
    return n, Y - n[:, :, None] * np.einsum("ia,iap->ip", n, Y)[:, None]


LIGHT = {}


def shade(V, it):
    n, dn = dnormals(V)
    O = []
    hs = at[sk]
    out = []
    for v, c in cam.items():
        R = SEE.rot(*c[:3])
        p = see(c, V[sk])
        r, ok = PIC[v]
        ix = np.round(p).astype(int)
        inn = (ix[:, 0] > 3) & (ix[:, 1] > 200) & (ix[:, 0] < r.shape[1] - 3) & (ix[:, 1] < 1120)
        m = n[hs] @ R.T
        _, d = SEE.grey(c, V, F, (0, 0, r.shape[1], 1536), .5)
        j = np.clip(ix // 2, 0, [d.shape[1] - 1, d.shape[0] - 1])
        vis = (V[sk] @ R.T)[:, 2] > d[j[:, 1], j[:, 0]] - .004
        g = inn & vis & (m[:, 2] > .3) & ~inner[sk]
        g[g] &= ok[ix[g, 1], ix[g, 0]]
        q = np.flatnonzero(g)
        I = r[ix[q, 1], ix[q, 0]]
        B = sh9(m[q])
        w = np.ones(len(q))
        for _ in range(8):
            a = np.linalg.solve((B * w[:, None]).T @ B + np.eye(9) * .5, (B * w[:, None]).T @ I)
            e = I - B @ a
            w = 1 / np.maximum(1,
                               np.abs(e) / .03)
        LIGHT[v] = a
        gr = dsh9(m[q], a) @ R
        row = np.einsum("qi,qip->qp", gr, dn[hs[q]])
        O.append((row, np.clip(e, -.12, .12)))
        out.append(f"{v} {len(q)} pts, off {np.abs(e).mean():.3f}")
    return O, out


def run(V, coef, it, lam):
    vn = normals(V)
    A, b = [], []

    def eq(ids, w, D, r, k):
        A.append((np.einsum("j,jap->ap", np.asarray(w, "f"), G[at[ids]]).T @ D) * k)
        b.append((r + 0) * k)

    cur = lambda ids, w: np.einsum("j,ja->a", w, V[ids] - V0[ids])
    for v, c in cam.items():
        i, w, r, ok = meet(v, c, V, vn, 90 if it < 5 else 45)
        p = (V[i] * w[:, :, None]).sum(1)
        jj = jac(c, p)
        n = C[v][1]
        for a in np.flatnonzero(ok):
            D = jj[a].T @ n[a]
            eq(i[a], w[a], D, D @ cur(i[a], w[a]) + np.clip(r[a], -15, 15), W[v][a] * .8)
        for ids, t, k in P[v]:
            j = jac(c, V[[ids]])[0]
            e = np.array(t) - see(c, V[[ids]])[0]
            for a in (0, 1):
                eq(np.array([ids]), [1.], j[a], j[a] @ (V[ids] - V0[ids]) + np.clip(e[a], -25, 25), k * 1.5)
        for ids, r, n, k in curve(v, c, V):
            j = jac(c, V[ids])
            for a in range(len(ids)):
                D = j[a].T @ n[a]
                eq(ids[a:a + 1], [1.], D, D @ (V[ids[a]] - V0[ids[a]]) + np.clip(r[a], -15, 15), k)
    # the lids lie on the eyeball
    for r_, rad, k in ((L["water"], RE + .0003, .5), (hi(L["lash"], 6844, 6811), RE + .0014, .35)):
        for i in r_:
            u = V[i] - EYE
            l = np.linalg.norm(u)
            u = u / l
            D = np.array([0, 0, 1.]) * F0
            eq(np.array([i]), [1.], D, (V[i, 2] - V0[i, 2]) * F0 + np.clip(
                (rad - l) / max(u[2], .35) * F0, -20, 20),
               k if .020 < V[i, 0] < .0405 else .06)  # the outer corner lies beside the ball, not on it
    for i in np.r_[back, foot]:
        for a in range(3):
            D = np.zeros(3)
            D[a] = F0
            eq(np.array([i]), [1.], D, 0., .06)
    for i in crown:
        for a in range(3):
            D = np.zeros(3)
            D[a] = F0
            eq(np.array([i]), [1.], D, 0.,
               .14)  # under the hair nothing is seen: the skull stays as the net has it
    A, b = np.array(A, "d"), np.array(b, "d")
    sm_ = SM * max(1., 3.5 - it * .3)
    KA, KB = sm_**2 * KS, 0.
    if it >= 4 and SH > 0:  # unknowns are counted from V0, so what stands already is added to what is wanted
        O, out = shade(V, it)
        print("   shade", *out, sep=" | ") if it in (4, 9, 13) else 0
        for row, e in O:
            t = row @ coef + e
            w2 = SH**2 / np.maximum(1, np.abs(e) / .03)
            KA = KA + (row * w2[:, None]).T @ row
            KB = KB + (row * w2[:, None]).T @ t
    rob = np.ones(len(b))
    R = np.r_[np.full(nT, 5.),
              np.full(6, 6.),
              np.full(3 * len(wide) * 0 + nb, 1.),
              np.full(2 * nb, 1.)] * lam
    fineI = np.r_[np.zeros(nT + 6, bool),
                  np.tile(np.r_[np.zeros(len(wide), bool),
                                np.ones(len(fine), bool)], 3)]
    R[fineI] *= 1.6
    for _ in range(2):
        w = np.sqrt(rob)
        Aw = A * w[:, None]
        X = cho_solve(cho_factor(Aw.T @ Aw + np.diag(R**2) + KA, check_finite=False),
                      Aw.T @ (b * w) + KB,
                      check_finite=False)
        e = np.abs(A @ X - b)
        rob = 1 / np.maximum(1, e / 6)
    N = V0.copy()
    N[head] += np.einsum("iap,p->ia", G, X)
    return N, X


def told(tag, V):
    vn = normals(V)
    out = []
    for v, c in cam.items():
        i, w, r, ok = meet(v, c, V, vn, 45)
        m = np.array([np.linalg.norm(see(c, V[[a]])[0] - t) for a, t, _ in P[v]])
        cu = np.concatenate([np.abs(r2) for _, r2, _, _ in curve(v, c, V)] or [np.zeros(1)])
        out.append(
            f"{v} yaw {np.degrees(c[0]):.1f} pitch {np.degrees(c[1]):.1f} roll {np.degrees(c[2]):.1f} f {c[3]/F0:.3f} dist {1/max(c[6],1e-6):.2f}: outline mm mean {np.abs(r[ok]).mean()*S*1e3:.2f} 95% {np.percentile(np.abs(r[ok]),95)*S*1e3:.2f} ({ok.sum()}/{len(ok)}), marks {m.mean()*S*1e3:.2f} max {m.max()*S*1e3:.2f}, lines {cu.mean()*S*1e3:.2f} max {cu.max()*S*1e3:.2f}"
        )
    print(tag, *out, sep="\n   ", flush=True)


def go(V, X, its, say=(), relax=0):
    """its: which rounds to run (their number sets how stiff the head still is)"""
    for it in its:
        vn = normals(V)
        for v in cam:
            cam[v] = solve(v, V, vn, 90 if it < 5 else 45)
        N, X2 = run(V, X, it, max(1., 6 - it * .7))
        g_ = .8 if it < 10 else 1.
        V = V + (N - V) * g_
        X = X + (X2 - X) * g_
        if it in say: told(f"round {it}", V)
    return V, X


def keep(V, X, tag=""):
    np.savez(H / f"fit{tag}.npz", V=V, V0=V0, F=F, skin=skin, mir=mir)
    (H / f"cams{tag}.json").write_text(json.dumps({
        k: list(map(float, c))
        for k, c in cam.items()
    }))


if __name__ == "__main__":
    marks(json.loads((H / "marks.json").read_text(encoding="utf8")))
    pictures()
    V, X = go(V0.copy(), np.zeros(nP), range(14), (2, 6, 10))
    told("end", V)
    keep(V, X)
