"""the fitted head divided twice and solved point by point: painted lines of lids, lips, nostrils and wings, the outlines, and the shade of the skin; smooth everywhere else.
    python -I -B -X utf8 fine.py FIT.npz CAMS.json OUT.npz"""
import os

os.environ.update(OPENBLAS_NUM_THREADS="2", OMP_NUM_THREADS="2")
import sys, json, time, numpy as np
from pathlib import Path

HERE = Path(__file__).resolve().parent
H = Path(os.environ["HEAD"])
sys.path.insert(0, str(HERE))
import fit as T, subdiv, see as SEE, cv2, scipy.sparse as sp
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
from PIL import Image

z = np.load(H / sys.argv[1])
cams = {
    k: np.array(v)
    for k, v in json.loads((H / sys.argv[2]).read_text()).items()
}
T.cam.update(cams)
T.marks(json.loads((H / "marks.json").read_text(encoding="utf8")))
T.pictures()
Q0 = T.Q[z["skin"]]
u, i = np.unique(Q0, return_inverse=True)
q = i.reshape(-1, 4)
n = len(u)
at = np.full(len(T.V0), -1)
at[u] = np.arange(n)
K = 2
E = float(os.environ.get("SM", "9"))
SH = float(os.environ.get("SH", "26"))
RUN = int(os.environ.get("RUN", "6"))
M = sp.identity(n, format="csr")
mids = []
for _ in range(K):
    e = np.unique(np.sort(np.concatenate([q[:, [a, (a + 1) % 4]] for a in range(4)]), 1), axis=0)
    mids.append(({
        tuple(x): k
        for k, x in enumerate(e.tolist())
    }, M.shape[0]))
    m, q = subdiv.divide(q, M.shape[0])
    M = m @ M


def chain(r, closed=False):
    r = [int(at[a]) for a in r]
    for d, n_ in mids:
        o = []
        for a, b in zip(r, r[1:] + (r[:1] if closed else [])):
            o += [a, n_ + d[tuple(sorted((a, b)))]] if tuple(sorted((a, b))) in d else [a]
        r = o + ([] if closed else [r[-1]])
    return np.array(r)


P0 = M @ z["V"][u]
N = len(P0)
F = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
R0 = M @ T.V0[u]
d_, mir = cKDTree(R0).query(R0 * [-1, 1, 1])
print("points", N, "faces", len(F), "mirror off",
      d_.max() * 1e3, "mm")
ear = (np.abs(R0[:, 0]) > .066) & (R0[:, 2] < -.055) & (R0[:, 1] > -.075) & (R0[:, 1] < .03)
P0 = (P0 + P0[mir] * [-1, 1, 1]) / 2
ss = lambda x: (lambda t: t * t * (3 - 2 * t))(np.clip(x, 0, 1))
de = cKDTree(P0[ear]).query(P0)[0]
soft = ss((P0[:, 2] + .120) / .055) * ss((P0[:, 1] + .165) / .035) * ss(
    (.108 - P0[:, 1]) / .035) * ss(de / .012)
free = (soft > .002) & ~ear
T.F = F
T.FR = F[~ear[F].any(1)]
# unknowns: her left half; the middle line keeps x = 0
half = free & ((R0[:, 0] > 1e-6))
mid = free & (np.abs(R0[:, 0]) <= 1e-6)
hi_, mi_ = np.flatnonzero(half), np.flatnonzero(mid)
nu = 3 * len(hi_) + 2 * len(mi_)
r, c, v = [], [], []
k = np.arange(len(hi_))
for a in range(3):
    r += [hi_ * 3 + a, mir[hi_] * 3 + a]
    c += [k * 3 + a] * 2
    v += [np.ones(len(k)), np.full(len(k), -1. if a == 0 else 1.)]
for a in (1, 2):
    r.append(mi_ * 3 + a)
    c.append(3 * len(hi_) + np.arange(len(mi_)) * 2 + a - 1)
    v.append(np.ones(len(mi_)))
Z = sp.csr_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))), (3 * N, nu))
print("unknown", nu)
# smoothness of the push, looser where the face folds
ed = np.unique(np.sort(np.concatenate([q[:, [a, (a + 1) % 4]] for a in range(4)]), 1), axis=0)
el = np.maximum(np.linalg.norm(P0[ed[:, 0]] - P0[ed[:, 1]], axis=1), 2e-4)
wd = sp.csr_matrix((np.r_[1 / el, 1 / el], (np.r_[ed[:, 0], ed[:, 1]], np.r_[ed[:, 1], ed[:, 0]])), (N, N))
dg = np.asarray(wd.sum(1)).ravel()
cnt = np.asarray((wd != 0).sum(1)).ravel()
ln = cnt / dg  # ln: mean length of the edges


def near(ids, s):
    return np.exp(-(cKDTree(P0[ids]).query(P0)[0] / s)**2)


L = T.eyeL
both = lambda x: np.r_[x, mir[x]]
ch = dict(lash=chain(L["lash"], True),
          water=chain(L["water"], True),
          fold=chain(L["fold"], True),
          foldin=chain(L["foldin"], True),
          lashU=chain(T.lashU),
          waterL=chain(T.waterL),
          foldU=chain(T.foldU),
          seU=chain(T.seU),
          seL=chain(T.seL),
          toU=chain(T.toU),
          loB=chain(T.loB),
          crease=chain(T.crease),
          edge=chain(T.edge),
          nos=chain(T.nos))
fold = np.maximum.reduce([near(both(ch[k]), .0022) for k in ("lash", "water", "fold", "foldin")] +
                         [near(both(ch[k]), .0025) for k in ("seU", "seL", "toU", "loB")] +
                         [near(both(ch[k]), .0022) for k in ("crease", "nos")])
wS = E * (1 - .72 * fold)
La = sp.diags(wS / ln) @ (sp.diags(1 / np.maximum(dg, 1e-9)) @ wd - sp.identity(N))
La3 = sp.kron(La, sp.identity(3), format="csr") @ Z
ch.update(border=chain(T.rings.ring(455, 7214)[0], True),
          seam=chain(T.rings.ring(474, 7229)[0], True),
          nosr=chain(T.rings.ring(7125, 7083)[0], True),
          seed=at[[468, 494, 7147, 10375]])
ch["lashL"] = chain(T.hi(L["lash"], 6814, 6837))
lowl = lambda p: [(a, b + 6.5 * np.clip(min(abs(a - p[0][0]), abs(a - p[-1][0])) / 22, .15, 1)) for a, b in p]
# lines: (view, chain, painted line, weight); what the marks do not name is not asked for
J = json.loads((H / "marks.json").read_text(encoding="utf8"))
LN = {v: J[v]["lines"] for v in cams}
PO = {
    v: J[v]["points"]
    for v in cams
}
TR = lambda v, k: J[v].get("trust", {}).get(k, 1.)
m_ = lambda x: mir[x]
full = lambda x: np.r_[x, m_(x)]
V0x = R0[:, 0]
out_ = lambda r, a: r[V0x[r] > a]
in_ = lambda r, a: r[V0x[r] < a]
fr = LN["front"]
PLAN = dict(front=dict(l_up=(ch["lashU"], 1.),
                       r_up=(m_(ch["lashU"]), 1.),
                       l_low=(ch["waterL"], 1.),
                       r_low=(m_(ch["waterL"]), 1.),
                       l_fold=(ch["foldU"], .8),
                       r_fold=(m_(ch["foldU"]), .8),
                       mouth=(full(np.r_[ch["seU"], ch["seL"]]), 1.),
                       lip_top=(full(ch["toU"]), 1.),
                       lip_low=(full(ch["loB"]), 1.),
                       l_wing=(ch["edge"], 1.),
                       r_wing=(m_(ch["edge"]), 1.),
                       l_nos=(ch["nos"], .8),
                       r_nos=(m_(ch["nos"]), .8)),
            half=dict(l_crease=(ch["crease"], 1.),
                      l_nos=(ch["nos"], .8),
                      mouth=(full(ch["seU"]), .5),
                      l_up=(out_(ch["lashU"], .024), .6),
                      l_low=(out_(ch["waterL"], .024), .6),
                      l_fold=(out_(ch["foldU"], .021), .6),
                      r_up=(m_(in_(ch["lashU"], .038)), .6),
                      r_low=(m_(in_(ch["waterL"], .038)), .6),
                      r_fold=(m_(in_(ch["foldU"], .040)), .5)),
            side=dict(l_crease=(ch["crease"], 1.),
                      l_nos=(ch["nos"], .8),
                      l_up=(out_(ch["lashU"], .032), .45),
                      l_low=(out_(ch["waterL"], .032), .45),
                      l_fold=(out_(ch["foldU"], .032), .7)))


def painted(v, n):
    p = [list(a) for a in LN[v][n]]
    return ([PO[v]["m_r"]] if "m_r" in PO[v] else []) + p + (
        [PO[v]["m_l"]] if "m_l" in PO[v] else []) if n == "mouth" else p


C = {v: [(ids, painted(v, n), w * TR(v, n)) for n, (ids, w) in PLAN[v].items() if n in LN[v]] for v in cams}
C["front"] += [(ch["lashL"], lowl(fr["l_low"]), .7), (m_(ch["lashL"]), lowl(fr["r_low"]), .7)]
C = {v: [(ids, *T.line(p, 1.0), w) for ids, p, w in c] for v, c in C.items()}
NP = dict(front=dict(m_l=(T.cor, 1.5),
                     m_r=(T.mir[T.cor], 1.5),
                     l_out=(6805, 2.),
                     r_out=(T.mir[6805], 2.),
                     l_in=(6850, .8),
                     r_in=(T.mir[6850], .8)),
          half=dict(l_out=(6805, .4)),
          side=dict(l_out=(6805, .35)))
PT = {
    v: [(NP[v][n][0], p, NP[v][n][1]) for n, p in PO[v].items() if n in NP[v]]
    for v in cams
}
# the pictures, sharper than for the fit
PIC = {}
for v in cams:
    im = np.array(Image.open(H / f"views/{v}.png").convert("RGB"))
    r = cv2.medianBlur(im[..., 0], 13).astype("f") / 255
    r = cv2.GaussianBlur(r**2.2, (0, 0), 3.0)
    hair = cv2.morphologyEx((~T.PIC[v][1]).astype('u1'), cv2.MORPH_OPEN, np.ones((31, 31)))
    PIC[v] = (r, T.PIC[v][1] & (cv2.dilate(hair, np.ones(
        (45, 45))) == 0))  # near the hair the skin is painted darker: no shape in that
x = np.abs(P0[:, 0])
inner = ((np.hypot((x - .0290) / .0250, (P0[:, 1] - .0005) / np.where(P0[:, 1] > .0005, .0118, .0185)) < 1) &
         (P0[:, 2] > -.045)) | ((x < .0195) & (P0[:, 1] < -.0335) & (P0[:, 1] > -.0455) & (P0[:, 2] > 0))
lips = np.zeros(N, bool)
pl = see_f = T.see(cams["front"], P0)
poly = np.array(
    list(fr["lip_top"]) + [PO["front"]["m_l"]] + list(fr["lip_low"])[::-1] + [PO["front"]["m_r"]], "f")
lips = np.array(
    [cv2.pointPolygonTest(poly.reshape(-1, 1, 2), (float(a), float(b)), False) >= 0
     for a, b in pl]) & (P0[:, 2] > -.03)
rim_ = np.array(
    [abs(cv2.pointPolygonTest(poly.reshape(-1, 1, 2), (float(a), float(b)), True)) for a, b in pl]) < 7
print("lips", lips.sum())


def shade(P):
    c = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    n = np.zeros((N, 3))
    [np.add.at(n, F[:, k], c) for k in range(3)]
    l = np.maximum(np.linalg.norm(n, axis=1), 1e-14)
    n /= l[:, None]
    e1, e2 = P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]
    X = lambda u: np.stack([
        np.stack([0 * u[:, 0], -u[:, 2], u[:, 1]], 1),
        np.stack([u[:, 2], 0 * u[:, 0], -u[:, 0]], 1),
        np.stack([-u[:, 1], u[:, 0], 0 * u[:, 0]], 1)
    ], 1)
    r, co, d = [], [], []
    for M_, q_ in ((-X(e2), 1), (X(e1), 2)):
        for sg, col in ((1., F[:, q_]), (-1., F[:, 0])):
            for k in range(3):
                for i in range(3):
                    for j in range(3):
                        r.append(F[:, k] * 3 + i)
                        co.append(col * 3 + j)
                        d.append(sg * M_[:, i, j])
    D = sp.csr_matrix((np.concatenate(d), (np.concatenate(r), np.concatenate(co))), (3 * N, 3 * N))
    O = []
    out = []
    for v, c in cams.items():
        R = SEE.rot(*c[:3])
        p = T.see(c, P)
        r, ok = PIC[v]
        ix = np.round(p).astype(int)
        m = n @ R.T
        inn = (ix[:, 0] > 3) & (ix[:, 1] > 200) & (ix[:, 0] < r.shape[1] - 3) & (ix[:, 1] < 1100)
        _, dp = SEE.grey(c, P, F, (0, 0, r.shape[1], 1536), .5)
        j = np.clip(ix // 2, 0, [dp.shape[1] - 1, dp.shape[0] - 1])
        vis = (P @ R.T)[:, 2] > dp[j[:, 1], j[:, 0]] - .0025
        g = inn & vis & (m[:, 2] > .3) & ~inner & free & (P[:, 2] > -.052) & ~rim_ & (fold < .35)
        g1 = g & ~lips
        g1[g1] &= ok[ix[g1, 1], ix[g1, 0]]
        ids = np.flatnonzero(g1)
        I = r[ix[ids, 1], ix[ids, 0]]
        B = T.sh9(m[ids])
        w = np.ones(len(ids))
        for _ in range(8):
            a = np.linalg.solve((B * w[:, None]).T @ B + np.eye(9) * 2, (B * w[:, None]).T @ I)
            e = I - B @ a
            w = 1 / np.maximum(1,
                               np.abs(e) / .03)
        parts = [(ids, e, a, 1.)]
        g2 = np.flatnonzero(g & lips & (m[:, 2] > .45))
        if len(g2) > 50 and v != "side":
            I2 = r[ix[g2, 1], ix[g2, 0]]
            b2 = T.sh9(m[g2]) @ a
            k2 = np.median(I2) / np.median(b2)
            parts.append((g2, I2 - k2 * b2, a * k2, .6))
        out.append(f"{v} {len(ids)} off {np.abs(e).mean():.3f}")
        for ids, e, a, wt in parts:
            gr = T.dsh9(m[ids], a) @ R
            nn = n[ids]
            gr = gr - nn * (gr * nn).sum(1, keepdims=True)
            gr = gr / np.maximum(l[ids, None], .5 * (ln[ids, None]**2) + 2e-7)
            S = sp.csr_matrix(
                (gr.ravel(), (np.repeat(np.arange(len(ids)), 3), (ids[:, None] * 3 + np.arange(3)).ravel())),
                (len(ids), 3 * N))
            w = SH * wt * (ln[ids] / .0045) / np.sqrt(np.maximum(1,
                                                                 np.abs(e) / .03))
            O.append((sp.diags(w) @ S @ D, np.clip(e, -.12, .12) * w))
    return O, out


S3 = lambda ids, D, w: sp.csr_matrix(((D * w[:, None]).ravel(), (np.repeat(np.arange(len(ids)), 3),
                                                                 (ids[:, None] * 3 + np.arange(3)).ravel())),
                                     (len(ids), 3 * N))
P = P0.copy()
t0 = time.time()
for it in range(RUN):
    A, b = [], []
    vn = T.normals(P)
    X0 = (P - P0).ravel()

    def add(J, e):
        A.append(J)
        b.append(J @ X0 + e)

    for v, c in cams.items():
        ids, w, r, ok = T.meet(v, c, P, vn, 30)
        p = (P[ids] * w[:, :, None]).sum(1)
        jj = T.jac(c, p)
        D = np.einsum("iab,ia->ib", jj, T.C[v][1])
        wt = T.W[v] * .8 * ok
        J = sum(S3(ids[:, k], D * w[:, k:k + 1], wt) for k in range(3))
        add(J,
            np.clip(r, -10, 10) * wt)
        for i_, t_, w_ in PT.get(v, []):
            i_ = np.array([at[i_]])
            J2 = T.jac(c, P[i_])[0]
            e2 = np.array(t_) - T.see(c, P[i_])[0]
            for a_ in (0, 1):
                add(S3(i_, J2[a_][None], np.array([w_])), np.clip(e2[a_:a_ + 1], -10, 10) * w_)
        for ids, tq, tn, w in C[v]:
            p = T.see(c, P[ids])
            k = np.linalg.norm(p[:, None] - tq[None], axis=2).argmin(1)
            e = ((tq[k] - p) * tn[k]).sum(1)
            D = np.einsum("iab,ia->ib", T.jac(c, P[ids]), tn[k])
            wt = np.full(len(ids), w * .55)
            add(S3(ids, D, wt),
                np.clip(e, -8, 8) * wt)
    for ids, rad, w in ((ch["water"], T.RE + .0002, .5), (ch["lash"], T.RE + .0013, .3)):
        ids = ids[(P[ids, 0] > .0215) & (P[ids, 0] < .0405)]
        for s in (ids, mir[ids]):
            d = P[s] - T.EYE * [np.sign(P[s[0], 0]), 1, 1]
            l = np.linalg.norm(d, axis=1)
            D = d / l[:, None] * T.F0
            wt = np.full(len(s), w)
            add(S3(s, D, wt), (rad - l) * T.F0 * wt)
    dE = P - T.EYE
    lE = np.linalg.norm(dE, axis=1)
    low_ = np.flatnonzero((lE < T.RE + .0016) & (dE[:, 2] > .001) & free
                          & ~np.isin(np.arange(N), np.r_[ch["water"], ch["lash"]]))
    for s in (low_, mir[low_]):  # no skin nearer than 1.6 mm to the ball
        if len(s):
            d = P[s] - T.EYE * [np.sign(P[s[0], 0]), 1, 1]
            l = np.linalg.norm(d, axis=1)
            D = d / l[:, None] * T.F0
            wt = np.full(len(s), .35)
            add(S3(s, D, wt), (T.RE + .0019 - l) * T.F0 * wt)
    if SH > 0:
        O, out = shade(P)
        [add(J, e) for J, e in O]
    A = sp.vstack(A).tocsr() @ Z
    b = np.concatenate(b)
    lam = (.02 + .5 * (1 / np.maximum(soft, .02)**2 - 1).clip(0, 60)) * T.F0 * (ln / .0045)
    pr = sp.diags(np.repeat(lam, 3)) @ Z
    KK = (A.T @ A + La3.T @ La3 + pr.T @ pr).tocsc()
    y = splu(KK, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.,
             options=dict(SymmetricMode=True)).solve(A.T @ b)
    step = (Z @ y).reshape(N, 3)
    dP = P0 + step - P
    dn = np.linalg.norm(dP, axis=1, keepdims=True)
    dP *= np.minimum(1, .002 / np.maximum(dn, 1e-9))
    P = P + dP * (.8 if it < RUN - 1 else 1.)
    print(
        "round",
        it,
        f"{time.time()-t0:.0f} s, moved mean {np.linalg.norm(P-P0,axis=1)[free].mean()*1e3:.2f} max {np.linalg.norm(P-P0,axis=1).max()*1e3:.2f} mm",
        *(out if SH > 0 else []),
        flush=True)
for v, c in cams.items():
    ids, w, r, ok = T.meet(v, c, P, T.normals(P), 30)
    cu = [
        np.abs(((tq[(k := np.linalg.norm(T.see(c, P[i_])[:, None] - tq[None], axis=2).argmin(1))] -
                 T.see(c, P[i_])) * tn[k]).sum(1)) for i_, tq, tn, _ in C[v]
    ]
    print(
        v,
        f"outline mm mean {np.abs(r[ok]).mean()*T.S*1e3:.2f} 95% {np.percentile(np.abs(r[ok]),95)*T.S*1e3:.2f} ({ok.sum()}/{len(ok)}); lines mean {np.concatenate(cu).mean()*T.S*1e3:.2f} max",
        *[f"{x.max()*T.S*1e3:.1f}" for x in cu])
np.savez(H / sys.argv[3], P=P, P0=P0, Q=q, F=F, mir=mir, free=free, **{"c_" + k: v for k, v in ch.items()})
