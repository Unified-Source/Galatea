"""the light head for the game out of the full one: fine net where lids, lips and nose turn, coarser elsewhere, the rest as a solved normal picture; eyes, lids, ears, horns, lashes, brows, fur as parts of their own.
    HEAD=folder python -I -B -X utf8 gamehead.py OUT.glb [N=2048]     needs skin.png, texel.npz, eye.png, hairs.npz, ao/ao-head.png (shot.py ao)"""
import os, sys, json, struct, io, numpy as np, cv2
from pathlib import Path

K = Path(__file__).resolve().parent
H = Path(os.environ["HEAD"])
sys.path.insert(0, str(K))
import pics
import layout, subdiv, see as SEE
from glb import Glb
import bust
from PIL import Image
from scipy.spatial import cKDTree

cv2.setNumThreads(2)
WHO = json.loads((H / "character.json").read_text(encoding="utf8")) if (H / "character.json").exists() else {}
one = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)
ss = lambda x: (lambda t: t * t * (3 - 2 * t))(np.clip(x, 0, 1))
z = np.load(H / "head.npz")
P, F = z["P"], z["F"]
VN = SEE.normals(P, F)
lv = layout.levels(np.load(H / "fit.npz")["skin"])
u3 = lv[3][2]
Q1, T1, _ = lv[1]
Q2, T2, _ = lv[2]
f = len(Q1)
EYE = z["ball"] if "ball" in z.files else np.array([.0312, .0028, -.0107])
tx = np.load(H / "texel.npz")
N = tx["on"].shape[0]
c = P[Q2[np.arange(f), 2]]
lines = np.concatenate([
    P[z["c_" + k]] for k in ("lash", "fold", "border", "seam", "crease", "nosr", "edge")
    if "c_" + k in z.files
])
lines = np.r_[lines, lines * [-1, 1, 1]]
d = cKDTree(lines).query(c)[0]
fine = (d < .0062) | ((np.abs(c[:, 0]) < .020) & (c[:, 1] > -.05) & (c[:, 1] < -.012) & (c[:, 2] > 0))
hid = (c[:, 2] < -.105) & (c[:, 1] > -.06)
A = np.stack([Q2[i * f + np.arange(f), 1] for i in range(4)], 1)
TA = np.stack([T2[i * f + np.arange(f), 1] for i in range(4)], 1)
C, TC = Q2[:f, 2], T2[:f, 2]
cut = np.zeros(len(P), bool)
cut[A[fine].ravel()] = True
tri, tt = [], []
for i in range(4):
    q, t = Q2[i * f:(i + 1) * f][fine], T2[i * f:(i + 1) * f][fine]
    tri += [q[:, [0, 1, 2]], q[:, [0, 2, 3]]]
    tt += [t[:, [0, 1, 2]], t[:, [0, 2, 3]]]
half = ~fine & cut[A].any(1)
whole = ~fine & ~half
q, t = Q1[whole], T1[whole]
tri += [q[:, [0, 1, 2]], q[:, [0, 2, 3]]]
tt += [t[:, [0, 1, 2]], t[:, [0, 2, 3]]]
a_, b_ = [], []
for k in np.flatnonzero(half):
    for i in range(4):
        r, s, m = Q1[k, i], Q1[k, (i + 1) % 4], A[k, i]
        rt, st, mt = T1[k, i], T1[k, (i + 1) % 4], TA[k, i]
        if cut[m]:
            a_ += [(r, m, C[k]), (m, s, C[k])]
            b_ += [(rt, mt, TC[k]), (mt, st, TC[k])]
        else:
            a_.append((r, s, C[k]))
            b_.append((rt, st, TC[k]))
tri = np.concatenate(tri + [np.array(a_)])
tt = np.concatenate(tt + [np.array(b_)])
key, inv = np.unique(np.c_[tri.ravel(), tt.ravel()], axis=0, return_inverse=True)
X, U = P[key[:, 0]], u3[key[:, 1]]
G = inv.reshape(-1, 3)
Nn = VN[key[:, 0]]
X, Nn, U, G = bust.cut(X, Nn, U, G)
print("skin triangles", len(G), "fine places", int(fine.sum()), "points", len(X))


def tangents(X,
             Nn,
             U,
             G,
             same=None
             ):  # the way of growing u on the skin, one per point; the hand says which side growing "up" lies
    e1, e2 = X[G[:, 1]] - X[G[:, 0]], X[G[:, 2]] - X[G[:, 0]]
    a, b = U[G[:, 1]] - U[G[:, 0]], U[G[:, 2]] - U[G[:, 0]]
    r = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    r = np.where(np.abs(r) < 1e-14, 1e-14, r)
    T = (e1 * b[:, 1:] - e2 * a[:, 1:]) / r[:, None]
    B = (e2 * a[:, :1] - e1 * b[:, :1]) / r[:, None]
    ar = np.linalg.norm(np.cross(e1, e2), axis=1)[:, None]
    tt_, bb = np.zeros_like(X), np.zeros_like(X)
    [(np.add.at(tt_, G[:, k],
                one(T) * ar), np.add.at(bb, G[:, k],
                                        one(B) * ar)) for k in range(3)]
    tt_ = one(tt_ - Nn * (tt_ * Nn).sum(1, keepdims=True))
    w = np.where((np.cross(Nn, tt_) * -bb).sum(1) < 0, -1., 1.)
    return np.c_[tt_, w]


TG = tangents(X, Nn, U, G)
print("tangent hands", np.unique(TG[:, 3], return_counts=True))
# the solved normal picture: for every picture point that direction which, put through the engine's own sum, gives the full head's
nT, _, on = layout.raster(U, G, TG[:, :3], G, Nn, N)
wT, nN, _ = layout.raster(U, G, np.repeat(TG[:, 3:], 3, 1), G, Nn, N)
full = tx["nrm"].astype("d")
ok = on & tx["on"]
n_, t_ = one(nN[ok].astype("d")), one(nT[ok].astype("d"))
b = one(np.cross(n_, t_) * wT[ok][:, :1])
M = np.stack([t_, b, n_], -1)
x = np.linalg.solve(M, full[ok][..., None])[..., 0]
x = one(x)
off = np.degrees(np.arccos(np.clip((n_ * full[ok]).sum(1), -1, 1)))
back = one(np.einsum("pij,pj->pi", M, x))
print("picture against the light net's own directions, degrees: middle",
      np.median(off).round(2), "nine tenths",
      np.percentile(off, 90).round(1), "| left over after the picture",
      np.degrees(np.arccos(np.clip((back * full[ok]).sum(1), -1, 1))).max().round(3))
x[x[:, 2] < .08] = one(x[x[:, 2] < .08] * [1, 1, 0] + [0, 0, .08])
nm = np.zeros((N, N, 3), "f")
nm[..., 2] = 1
nm[ok] = x
from scipy import ndimage as nd

ss_ = lambda x: (lambda t: t * t * (3 - 2 * t))(np.clip(x, 0, 1))
nd_ = lambda m: nd.binary_erosion(m, iterations=6).astype('f')
ix = nd.distance_transform_edt(~ok, return_distances=False, return_indices=True)
nm = nm[ix[0], ix[1]]
png = lambda a, q=None: (lambda b:
                         (Image.fromarray(a).save(b, "PNG", optimize=False)
                          if q is None else Image.fromarray(a).save(b, "JPEG", quality=q, subsampling=0),
                          b.getvalue())[1])(io.BytesIO())
# the painting's own fine relief: what is darker than its surroundings lies deeper, but only where the colour stays the same (a freckle is a colour, not a pit)
pos = tx["pos"]
L_ = cv2.cvtColor(pics.imread(str(H / "skin.png")).astype("f") / 255, cv2.COLOR_BGR2LAB)
bl = lambda a, s: cv2.GaussianBlur(a, (0, 0), s)
on_ = bl(on.astype("f"), 5) + 1e-4
hp = [bl(L_[..., k], .8) - bl(L_[..., k] * on, 5) / on_ for k in range(3)]
lip_ = bl(((np.hypot(pos[..., 0] / .0262,
                     (pos[..., 1] + .0625) / .0108) < 1) & (pos[..., 2] > -.03)).astype("f"), 5)
fc = ok & (pos[..., 2] > -.03)
A_ = np.stack([hp[1][fc], hp[2][fc]], 1)
co = np.linalg.lstsq(A_, hp[0][fc], rcond=None)[0]
ch = np.hypot(hp[1] - 0, hp[2] - 0)
h_ = (hp[0] - co[0] * hp[1] - co[1] * hp[2]) * np.clip(1.6 - ch / 1.6, 0, 1)
PB = np.load(H / 'paintback.npz') if (H / 'paintback.npz').exists() else None
if PB is not None:
    rl_ = np.zeros((N, N), 'f')
    rl_[tx['on']] = PB['rel']
    h_ = np.where(np.abs(rl_) > 0, rl_ * 1.35,
                  h_)  # read from the painting itself: our skin picture has lost most of it
h_ = np.clip(h_, -7, 5) * bl(nd_(ok), 4) * (.5 + 1.5 * ss_((pos[..., 2] + .025) / .03) * ss_(
    (pos[..., 1] + .125) / .02) * ss_((.075 - pos[..., 1]) / .02) * ss_(
        (.066 - np.abs(pos[..., 0])) / .012)) * (1 + .3 * lip_) * (1 - .95 * bl(
            ((np.abs(np.abs(pos[..., 0]) - .034) < .034) & (np.abs(pos[..., 1] - .0265) < .019) &
             (pos[..., 2] > -.045)).astype('f'), 6)) * (1 - .5 * bl((np.hypot(
                 (np.abs(pos[..., 0]) - .0305) / .021, (pos[..., 1] - .001) / .012) < 1).astype('f'), 5))
k_ = .10 * float(os.environ.get("RELIEF", "1"))
hx, hy = cv2.Sobel(h_, cv2.CV_32F, 1, 0, scale=1 / 8), cv2.Sobel(h_, cv2.CV_32F, 0, 1, scale=1 / 8)
st_ = np.hypot(hx, hy) * k_
lim = np.minimum(1, .35 / np.maximum(st_, 1e-6))
nm[..., 0] += -hx * k_ * lim * nm[..., 2]
nm[..., 1] += hy * k_ * lim * nm[..., 2]
nm = one(nm.reshape(-1, 3)).reshape(nm.shape)
print("fine relief, degrees: middle",
      np.degrees(np.arctan(np.median(st_[fc]))).round(2), "nine tenths",
      np.degrees(np.arctan(np.percentile(st_[fc], 90))).round(1), "colour taken out", co.round(2))
NM = ((nm * .5 + .5) * 255).round().astype("u1")
pics.imwrite(str(H / "normal.png"), NM[..., ::-1])
# roughness: lips and lids moist, nose, brow and chin a little shinier; shade in the folds
pos = tx["pos"]
rough = np.full((N, N), .56, "f")
g = lambda cx, cy, sx, sy: np.exp(-((np.abs(pos[..., 0]) - cx) / sx)**2 -
                                  ((pos[..., 1] - cy) / sy)**2) * (pos[..., 2] > -.04)
rough -= .12 * g(0, -.030, .014, .022) + .08 * g(0, .045, .035, .020) + .05 * g(
    0, -.092, .014, .010) + .05 * g(.045, -.030, .016, .014) + .12 * (np.hypot(
        (np.abs(pos[..., 0]) - .0305) / .019, (pos[..., 1] - .001) / .010) < 1)
lip = np.hypot(pos[..., 0] / .0262, (pos[..., 1] + .0625) / .0108) < 1
lip &= pos[..., 2] > -.03
rough = cv2.GaussianBlur(np.where(lip, .36, rough).astype("f"), (0, 0), 4)
por = np.clip(
    .38 + .62 * g(0, -.030, .020, .026) + .45 * g(.034, -.036, .020, .020) + .30 * g(0, .045, .045, .022) +
    .30 * g(0, -.090, .022, .012), 0, 1)
por = np.where(
    np.hypot((np.abs(pos[..., 0]) - .0305) / .021, (pos[..., 1] - .001) / .012) < 1, .12,
    por)  # where the pores show: nose, inner cheeks, brow, chin; hardly any on the lids, none on the lips
ao = pics.imread(str(H / "ao/ao-head.png"), 0)
ao = np.full((N, N), 255, "u1") if ao is None else cv2.resize(ao, (N, N), interpolation=cv2.INTER_CUBIC)
ORM = cv2.resize(np.stack([
    ao, (rough * 255).astype("u1"), (cv2.GaussianBlur(np.where(lip, .0, por).astype('f'),
                                                      (0, 0), 4) * 255).astype('u1')
], -1), (N // 2, N // 2),
                 interpolation=cv2.INTER_AREA)
col = cv2.cvtColor(pics.imread(str(H / "skin.png")), cv2.COLOR_BGR2RGB)
C_ = WHO.get("game", {})
at_ = np.zeros(len(P), int)
at_[lv[3][0].ravel()] = lv[3][1].ravel()
hole = np.zeros((N, N), "u1")
[
    cv2.fillPoly(hole, [(u3[at_[r_]] * N * 16).round().astype("i4").reshape(-1, 1, 2)], 255, cv2.LINE_AA, 4)
    for r_ in (z["c_nosr"], z["mir"][z["c_nosr"]])
]
hole = cv2.GaussianBlur(hole, (0, 0), 1.6)[..., None] / 255.
print("nostrils, points of the picture", int((hole > .5).sum()))
lc = np.log((col / 255.)**2.2 + .004)
sm = lambda a, s: cv2.GaussianBlur(a, (0, 0), s)
w1 = sm(on.astype("d"), 14)
soft_ = sm(lc * on[..., None], 14) / np.maximum(w1, 1e-3)[..., None]
fc_ = ok & (pos[..., 2] > -.03) & (pos[..., 1] > -.11) & (pos[..., 1] < .06)
mean = np.median(lc[fc_], 0)
mid = soft_ - mean
ml = mid.mean(-1, keepdims=True)
lc = mean + ml + np.clip((mid - ml) * (C_.get("blush", 1.) * (1 - lip_[..., None]) + 1.3 * lip_[..., None]),
                         -.42, .42) + (lc - soft_) * np.array(C_.get("freckles", 1.))
lin_ = np.exp(lc) - .004
if PB is not None:
    tr_ = np.ones((N, N), 'f')
    tr_[tx['on']] = PB['trough']
    tr_ = cv2.GaussianBlur(tr_, (0, 0), 2)[..., None]**(C_.get('under_eye', .9) * np.array([.92, 1.04, 1.0]))
    lin_ = lin_ * tr_ * np.exp(.032 * C_.get('strokes', .5) * np.clip(
        rl_, -6, 6))[..., None]  # the soft shadow under the eyes, and the fine strokes
if 1: lin_ = lin_ * np.array(C_.get("gain", [1, 1, 1]))
for k_, a_l, th in (("c_lashU", .62, 1.0), ("c_lashL", .22, .7)):  # the dark line the lashes stand in
    ln_ = np.zeros((N, N), "u1")
    p_ = z[k_]
    p_ = p_[np.argsort(P[p_][:, 0])]
    [
        cv2.polylines(ln_, [(u3[at_[q]] * N * 16).round().astype("i4").reshape(-1, 1, 2)], False, 255,
                      max(1, int(round(th * 3.54 * N / 2048))), cv2.LINE_AA, 4) for q in (p_, z["mir"][p_])
    ]
    ln_ = cv2.GaussianBlur(ln_, (0, 0), 1.3)[..., None] / 255. * a_l
    lin_ = lin_ * (1 - ln_) + np.array([.030, .012, .009]) * ln_
lin_ = lin_ * (1 - hole) + np.array([.030, .008, .006]) * hole
if (H / "scalp.png").exists():
    cv_ = pics.imread(str(H / "scalp.png"), 0)[..., None] / 255.
    lin_ = lin_ * (1 - cv_) + np.array(C_.get("scalp", [.075, .022, .010])) * cv_
    ORM[..., 0] = (ORM[..., 0] * (1 - .8 * cv2.resize(cv_[..., 0], ORM.shape[1::-1], interpolation=cv2.INTER_AREA))).astype("u1")  # under hair no sky is seen
    ORM[..., 1] = np.maximum(
        ORM[..., 1],
        cv2.resize((cv_[..., 0] * 235).astype("u1"), ORM.shape[1::-1], interpolation=cv2.INTER_AREA))
hs_ = cv2.resize(hole, ORM.shape[1::-1], interpolation=cv2.INTER_AREA)
ORM[..., 0] = (ORM[..., 0] * (1 - .95 * hs_)).astype("u1")
ORM[..., 1] = np.maximum(ORM[..., 1], (hs_ * 240).astype("u1"))
col = (np.clip(lin_, 0, 1)**(1 / 2.2) * 255).round().astype("u1")
gl = Glb()  # what the game's light washes out is given back; the nostrils go dark inside


def tex(o, a):
    return gl.image(a)


def add(name, v, n, uv, f, mat, tan=None, colour=None):
    gl.part(name, v, n, uv, f, mat)
    at = gl.j["meshes"][-1]["primitives"][0]["attributes"]
    if tan is not None: at["TANGENT"] = gl.acc(tan.astype("<f4"), "VEC4", 5126, 34962)
    if colour is not None:
        at["COLOR_0"] = gl.acc(np.c_[colour, np.ones(len(colour))].astype("<f4"), "VEC4", 5126, 34962)


it = gl.image(png(ORM, 95))
add(
    "face", X, Nn, U, G,
    dict(pbrMetallicRoughness=dict(baseColorTexture=gl.image(png(col, 95)),
                                   metallicRoughnessTexture=it,
                                   metallicFactor=0.,
                                   roughnessFactor=1.),
         occlusionTexture=dict(it, strength=1.),
         normalTexture=gl.image(png(NM))), TG)
plain = lambda c, r, two=False, **k: dict(pbrMetallicRoughness=dict(
    baseColorFactor=[*c, 1.], metallicFactor=0., roughnessFactor=r),
                                          doubleSided=two,
                                          **k)
LK = np.load(H / "looks.npz") if (H / "looks.npz").exists() else {}
gz = z["gaze"]
lu_, ll_ = P[z['c_lashU']], P[z['c_lashL']]
lu_, ll_ = lu_[np.argsort(lu_[:, 0])], ll_[np.argsort(ll_[:, 0])]
ip_lid = lambda x: (np.interp(x, lu_[:, 0], lu_[:, 1]) + np.interp(x, ll_[:, 0], ll_[:, 1])) / 2


def both(n):
    v, f_ = z["v_" + n], z["f_" + n]
    return [("_L", v, f_), ("_R", v * [-1, 1, 1], f_[:, ::-1])]


for n, m in (("lids", plain((.42, .150, .11), .38)), ("corner", plain(C_.get("corner", (.42, .155, .125)), .25))):
    V_, F_, k = [], [], 0
    for _, v, f_ in both(n):
        V_.append(v)
        F_.append(f_ + k)
        k += len(v)
    V_, F_ = np.concatenate(V_), np.concatenate(F_)
    up_ = np.zeros(len(F_), bool)
    if n == 'lids':
        up_ = V_[F_][:, :, 1].mean(1) > ip_lid(np.abs(V_[F_][:, :, 0]).mean(1))
        add('lids_up', V_, np.repeat([[0, 0, 1.]], len(V_), 0), V_[:, :2], F_[up_],
            plain((.13, .045, .036), .45))
        F_ = F_[~up_]
    add(
        n, V_,
        SEE.normals(V_, F_) if n == "corner" else np.r_[[one(np.repeat(np.array([[0, 0, 1.]]), len(V_), 0))
                                                         ]][0], V_[:, :2], F_, m)
v, f_ = z["v_mouth"], z["f_mouth"]
add("mouth", v, np.repeat([[0, 0, 1.]], len(v), 0), v[:, :2], f_, plain((.05, .010, .008), .7))
im = cv2.cvtColor(pics.imread(str(H / "eye.png")), cv2.COLOR_BGR2RGB).astype("f") / 255
ae = pics.imread(str(H / "ao/ao-eye.png"), 0)
if ae is not None:
    k = cv2.resize(cv2.GaussianBlur(ae, (0, 0), 3), im.shape[1::-1],
                   interpolation=cv2.INTER_CUBIC).astype("f") / 255
    top = np.percentile(k, 97)
    sh_ = np.clip(.12 + .92 * (k / top), 0, 1)
    im = im * sh_[..., None]**1.1
    EO = gl.image(
        png(
            np.stack([(np.clip(sh_ * 1.08 - .08, 0, 1)**1.6 * 255).astype("u1"),
                      np.full(sh_.shape, 255, "u1"),
                      np.zeros(sh_.shape, "u1")], -1)))  # the lids' shade on the ball
E_ = gl.image(png((np.clip(im * np.array(C_.get("eye", (1., 1., 1.))), 0, 1) * 255).astype("u1"), 95))
for sd, v, f_ in both("eye"):
    q = one(z["v_eye"] - EYE)
    x_ = one(np.cross([0, 1, 0], gz))
    y_ = np.cross(gz, x_)
    an = np.degrees(np.arccos(np.clip(q @ gz, -1, 1)))
    ph = np.arctan2(q @ y_, q @ x_)
    r = np.minimum(an / 29.5 * .30, .497)
    nv = SEE.normals(v, f_)
    g1, g2 = np.r_[np.arange(0, 24, 2), np.arange(24, 46, 3), 45], np.arange(0, 96, 5)
    i = g1[:, None] * 96 + g2
    fe = np.concatenate([
        np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:]], -1).reshape(-1, 3),
        np.stack([i[:-1, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 3)
    ])
    fc = np.cross(v[fe[:, 1]] - v[fe[:, 0]], v[fe[:, 2]] - v[fe[:, 0]])
    fe = fe if (fc * nv[fe[:, 0]]).sum() > 0 else fe[:, ::-1]
    used, iv = np.unique(fe, return_inverse=True)
    f_ = iv.reshape(-1, 3)
    v, nv, r, ph = v[used], nv[used], r[used], ph[used]
    keep = np.ones(len(f_), bool)
    add(
        "eye" + sd, v, nv, np.c_[.5 + r * np.cos(ph), .5 - r * np.sin(ph)], f_[keep],
        dict(pbrMetallicRoughness=dict(baseColorTexture=E_, metallicFactor=0., roughnessFactor=.10),
             **(dict(occlusionTexture=dict(EO, strength=1.)) if ae is not None else {})))
if "v_gold" in z.files:
    for sd, v, f_ in both("gold"):
        add(
            "gold" + sd, v, SEE.normals(v, f_), v[:, :2], f_,
            dict(pbrMetallicRoughness=dict(baseColorFactor=[*C_.get("gold", [.62, .30, .06]), 1.],
                                           metallicFactor=1.,
                                           roughnessFactor=.24)))
hs = {}
for fn_ in ("hairs.npz", ):
    if (H / fn_).exists():
        h = np.load(H / fn_)
        for n in [k[2:] for k in h.files if k.startswith("v_")]:
            nn = h["n_" + n]
            add(n, h["v_" + n], one(nn), h["u_" + n], h["f_" + n], plain((1, 1, 1), .75, True),
                np.c_[h["t_" + n], np.ones(len(nn))], h["c_" + n] * np.array(C_.get(n, [1, 1, 1])))
            gl.j["meshes"][-1]["primitives"][0]["attributes"]["TEXCOORD_1"] = gl.acc(
                h["w_" + n].astype("<f4"), "VEC2", 5126, 34962)
            hs[n] = len(h["f_" + n])
hair = os.environ.get("HAIR")
if hair and "U2" in np.load(hair).files:
    h = np.load(hair)
    f_ = h["F"]
    fd = (np.cross(h["V"][f_[:, 1]] - h["V"][f_[:, 0]], h["V"][f_[:, 2]] - h["V"][f_[:, 0]]) *
          h["N"][f_].sum(1)).sum(1) < 0
    f_ = np.where(fd[:, None], f_[:, ::-1], f_)
    add("strands", h["V"], h["N"], h["U"], f_, plain((.27, .062, .017), .5, True),
        np.c_[h["T"], np.ones(len(h["V"]))], np.repeat(h["O"][:, None], 3, 1))
    gl.j["meshes"][-1]["primitives"][0]["attributes"]["TEXCOORD_1"] = gl.acc(h["U2"].astype("<f4"), "VEC2",
                                                                             5126, 34962)
elif hair:
    h = np.load(hair)
    add("standin", h["V"], SEE.normals(h["V"], h["F"]), h["V"][:, :2], h["F"],
        plain((.105, .028, .010), .5, True))
[q.update(translation=[0., float(WHO.get("eye_height", 1.585)), 0.]) for q in gl.j['nodes']]
gl.write(sys.argv[1])
n = {
    m["name"]: gl.j["accessors"][m["primitives"][0]["indices"]]["count"] // 3
    for m in gl.j["meshes"]
}
print(n, "| head without stand-in hair", sum(v for k, v in n.items() if k != "standin"), "| MB",
      round(Path(sys.argv[1]).stat().st_size / 1e6, 1))
