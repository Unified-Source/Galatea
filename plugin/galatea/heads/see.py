"""a quick grey picture of a mesh through one of the solved cameras, on the processor.  grey(cam, V, F, box, scale[, colour per point]) -> picture (h, w, 3), depth"""
import numpy as np


def rot(yaw, pitch, roll):
    cy, sy, cp, sp, cr, sr = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch), np.cos(roll), np.sin(
        roll)
    return np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]]) @ np.array(
        [[1, 0, 0], [0, cp, -sp], [0, sp, cp]]) @ np.array([[cy, 0, -sy], [0, 1, 0], [sy, 0, cy]])


def normals(V, F):
    c = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    n = np.zeros_like(V)
    [np.add.at(n, F[:, k], c) for k in range(3)]
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-15)


def grey(c,
         V,
         F,
         box,
         k=1.0,
         col=None,
         N=None,
         light=((-.45, .55, .75, .62), (.8, .1, .5, .22), (0, 0, 1, .22)),
         amb=.10,
         bg=(205, 205, 206)):
    x0, y0, x1, y1 = box
    w, h = int((x1 - x0) * k), int((y1 - y0) * k)
    R = rot(*c[:3])
    q = V @ R.T
    s = 1 / (1 - q[:, 2] * c[6])
    p = (c[3] * q[:, :2] * [1, -1] * s[:, None] + c[4:6] - [x0, y0]) * k
    z = q[:, 2]
    n = (normals(V, F) if N is None else N) @ R.T
    a = p[F]
    ok = (a[:, :, 0].max(1) > 0) & (a[:, :, 0].min(1) < w) & (a[:, :, 1].max(1) > 0) & (a[:, :, 1].min(1) < h)
    area = (a[:, 1, 0] - a[:, 0, 0]) * (a[:, 2, 1] - a[:, 0, 1]) - (a[:, 1, 1] - a[:, 0, 1]) * (a[:, 2, 0] -
                                                                                                a[:, 0, 0])
    F = F[ok & (area < 0)]
    a = p[F]
    L = np.ceil(
        np.maximum(
            np.linalg.norm(a[:, 1] - a[:, 0], axis=1),
            np.maximum(np.linalg.norm(a[:, 2] - a[:, 1], axis=1), np.linalg.norm(a[:, 0] - a[:, 2], axis=1)))
        * 1.35).astype(int) + 1
    I, Z, W, T = [], [], [], []
    for m in np.unique(L):
        t = np.flatnonzero(L == m)
        g = np.array([(i, j, m - i - j) for i in range(m + 1) for j in range(m + 1 - i)], "d") / m
        for tt in np.array_split(t, max(1, len(t) * len(g) // 2000000 + 1)):
            f = F[tt]
            xy = np.einsum("gk,tkd->tgd", g, p[f])
            ix = np.floor(xy).astype(int)
            good = (ix[..., 0] >= 0) & (ix[..., 0] < w) & (ix[..., 1] >= 0) & (ix[..., 1] < h)
            I.append((ix[..., 1] * w + ix[..., 0])[good])
            Z.append(np.einsum("gk,tk->tg", g, z[f])[good])
            a_, b_ = np.nonzero(good)
            W.append(g[b_])
            T.append(f[a_])
    I, Z, W, T = map(np.concatenate, (I, Z, W, T))
    o = np.lexsort((Z, I))
    I = I[o]
    last = np.r_[I[1:] != I[:-1], True]
    o = o[last]
    I = I[last]
    nn = np.einsum("pk,pkd->pd", W[o], n[T[o]])
    nn /= np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-9)
    sh = np.full(len(I), amb)
    for lx, ly, lz, st in light:
        l = np.array([lx, ly, lz])
        l = l / np.linalg.norm(l)
        sh += st * np.clip(nn @ l, 0, 1)
    base = np.array([200, 196, 192.]) if col is None else np.einsum("pk,pkd->pd", W[o],
                                                                    np.asarray(col, "d")[T[o]])
    im = np.empty((h * w, 3))
    im[:] = bg
    im[I] = 255 * np.clip((base / 255)**2.2 * sh[:, None] * 1.0, 0, 1)**(1 / 2.2)
    d = np.full(h * w, -np.inf)
    d[I] = Z[o]
    return im.reshape(h, w, 3).astype("u1"), d.reshape(h, w)
