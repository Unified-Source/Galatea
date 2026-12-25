"""where each point of the base net lies in the skin's picture: the base's own flat layout (CC0), the face as large as in the paintings, the back of the head drawn together (hair lies on it), the throat in a corner.
    import layout -> net(P3, Q3) gives .uv (points of the flat net at every level), .T (quads of the flat net), .levels [(Q, T, n points, n flat points)]     raster(uv, T, V, Q, N) -> texel arrays"""
import numpy as np
from pathlib import Path
import base, subdiv

K = Path(__file__).resolve().parent
C = K / "uv0.npz"
ss = lambda x: (lambda t: t * t * (3 - 2 * t))(np.clip(x, 0, 1))


def flat():
    if not C.exists():
        p = base.D.parent / "3dobjs/base.obj"
        vt, fv, ft = [], [], []
        for l in open(p):
            if l[:3] == "vt ": vt.append([float(a) for a in l.split()[1:3]])
            elif l[:2] == "f ":
                q = [a.split("/") for a in l.split()[1:]]
                fv.append([int(a[0]) - 1 for a in q])
                ft.append([int(a[1]) - 1 for a in q])
        key = {tuple(sorted(q)): i for i, q in enumerate(fv)}
        T = np.full_like(base.Q, -1)
        for k, q in enumerate(base.Q.tolist()):
            i = key.get(tuple(sorted(q)))
            if i is not None:
                d = dict(zip(fv[i], ft[i]))
                T[k] = [d[a] for a in q]
        np.savez_compressed(C, vt=np.array(vt), T=T)
    z = np.load(C)
    return z["vt"], z["T"]


def warp(
    u, head
):  # u: the base's own layout.  The face turned upright, its middle kept, what lies outside drawn together
    out = np.zeros_like(u)
    c = np.array([.8135, .5145])
    q = (u - c) @ np.array([[0, 1.], [-1., 0]])
    q = np.c_[q[:, 0], -q[:, 1]]
    r = np.linalg.norm(q, axis=1)
    r0, r1, cap = .155, .370, .222
    t = np.clip((r - r0) / (r1 - r0), 0, 2)
    a = cap - r0
    s = np.where(r > r0,
                 r0 + (r1 - r0) * (t - (1 - a / (r1 - r0)) * np.where(t < 1, t * t / 2 * 1.0, t - .5) * 1.25),
                 r)
    return q * (s / np.maximum(r, 1e-9))[:, None]


def net(skin):
    vt, T = flat()
    Q0 = base.Q[skin]
    T0 = T[skin]
    assert (T0 >= 0).all()
    pid, Qc = np.unique(Q0, return_inverse=True)
    Qc = Qc.reshape(-1, 4)
    tid, Tc = np.unique(T0, return_inverse=True)
    Tc = Tc.reshape(-1, 4)
    u = vt[tid]
    # which island a flat point belongs to
    lab = np.arange(len(u))
    for _ in range(400):
        m = lab[Tc].min(1)
        new = lab.copy()
        np.minimum.at(new, Tc.ravel(), np.repeat(m, 4))
        if (new == lab).all(): break
        lab = new
    main = lab == np.bincount(lab).argmax()
    w = np.zeros_like(u)
    w[main] = warp(u[main], True) * [1, -1]
    w[main] -= w[main].min(0)
    size = np.ptp(w[main][:, 0])
    w[main] /= size
    h = w[main][:, 1].max()
    r = u[~main]
    r = (r - r.min(0)) * .92 / size
    r = np.c_[r[:, 0], r[:, 1].max() - r[:, 1]]
    w[~main] = r + [.5 - r[:, 0].max() / 2, h + .012 - .0]
    w = w * .984 + .008
    return pid, Qc, tid, Tc, w, main


def levels(skin, k=3):  # flat points of every level; quads correspond one to one with the net's
    pid, Q, tid, T, u, main = net(skin)
    n, m = len(pid), len(tid)
    out = [(Q, T, u)]
    for _ in range(k):
        M, Q = subdiv.divide(Q, n)
        n = M.shape[0]
        Mt, T = subdiv.divide(T, m)
        m = Mt.shape[0]
        u = Mt @ u
        out.append((Q, T, u))
    return out


def raster(
        u, T, V, F, vn, N
):  # u flat points (0..1), T flat triangles, F the same triangles in the net -> place, direction, filled
    a = u[T] * N - .5
    lo = np.floor(a.min(1)).astype(int)
    hi = np.ceil(a.max(1)).astype(int)
    s = (hi - lo).max(1) + 1
    pos = np.zeros((N * N, 3), "f")
    nrm = np.zeros((N * N, 3), "f")
    on = np.zeros(N * N, bool)
    d = (a[:, 1, 0] - a[:, 0, 0]) * (a[:, 2, 1] - a[:, 0, 1]) - (a[:, 2, 0] - a[:, 0, 0]) * (a[:, 1, 1] -
                                                                                             a[:, 0, 1])
    good = np.abs(d) > 1e-9
    for m in np.unique(s):
        gy, gx = [g.ravel() for g in np.mgrid[:m, :m]]
        for t in np.array_split(np.flatnonzero((s == m) & good),
                                max(1,
                                    int((s == m).sum() * m * m // 3000000) + 1)):
            X, Y = lo[t, :1] + gx, lo[t, 1:] + gy
            A = a[t]
            w1 = ((X - A[:, :1, 0]) * (A[:, 2:, 1] - A[:, :1, 1]) - (A[:, 2:, 0] - A[:, :1, 0]) *
                  (Y - A[:, :1, 1])) / d[t, None]
            w2 = ((A[:, 1:2, 0] - A[:, :1, 0]) * (Y - A[:, :1, 1]) - (X - A[:, :1, 0]) *
                  (A[:, 1:2, 1] - A[:, :1, 1])) / d[t, None]
            w = np.stack([1 - w1 - w2, w1, w2], -1)
            ok = (w > -.02).all(-1) & (X >= 0) & (Y >= 0) & (X < N) & (Y < N)
            i, j = np.nonzero(ok)
            at = (Y * N + X)[ok]
            f = F[t[i]]
            b = w[ok]
            pos[at] = np.einsum("pk,pkd->pd", b, V[f])
            nrm[at] = np.einsum("pk,pkd->pd", b, vn[f])
            on[at] = True
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)
    return pos.reshape(N, N, 3), nrm.reshape(N, N, 3), on.reshape(N, N)


tri = lambda Q: np.concatenate([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]])
