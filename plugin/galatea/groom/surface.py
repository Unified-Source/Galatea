"""A surface that hair can be combed over: a sculpt or a fitted head, with what the portraits say about each point (how much hair, which way it runs). Millimetres, y up, the face to +z."""
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def normals(v, f):
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    return unit(np.stack([np.bincount(f.ravel(), np.repeat(n[:, k], 3), len(v)) for k in range(3)], 1))


def links(f, n):
    i, j = f[:, [0, 1, 2]].ravel(), f[:, [1, 2, 0]].ravel()
    A = coo_matrix((np.ones(2 * len(i)), (np.r_[i, j], np.r_[j, i])), shape=(n, n)).tocsr()
    A.data[:] = 1
    return A


def relax(f, values, rounds):
    """values at the points, evened out with their neighbours"""
    A = links(f, len(values))
    many = np.maximum(np.asarray(A.sum(1)).ravel(), 1)
    for _ in range(rounds):
        values = .5 * values + .5 * ((A @ values).T / many).T
    return values


def between(tree, p, reach, k=20):
    """the nearest places of a coarse net and their shares at p. A share runs out before the place leaves the list, or the values would jump there, and a jump of a hundredth of a millimetre is seen in the light"""
    d, i = tree.query(p, min(k, tree.n))
    if d.ndim < 2 or d.shape[1] < 3:
        return i.reshape(len(p), -1), np.full((len(p), 1 if d.ndim < 2 else d.shape[1]), 1. / (1 if d.ndim < 2 else d.shape[1]))
    w = np.exp(-(d / reach) ** 2) * (1 - (d / d[:, -1:]) ** 2) ** 2 + 1e-9 * (d == d[:, :1])
    return i, w / w.sum(1, keepdims=True)


def even(p, values, mm, trust=None):
    """values at points, evened out over about `mm` in space"""
    values = np.asarray(values, float).reshape(len(p), -1)
    trust = np.ones(len(p)) if trust is None else trust
    key, node = np.unique(np.floor(p / (mm * .45)).astype(int), axis=0, return_inverse=True)
    node = node.ravel()
    many, t = np.bincount(node), np.bincount(node, trust)
    at = np.stack([np.bincount(node, c) for c in p.T], 1) / many[:, None]
    mean = np.stack([np.bincount(node, trust * c) for c in values.T], 1)
    tree = cKDTree(at)
    d, i = tree.query(at, min(40, len(at)))
    d, i = d.reshape(len(at), -1), i.reshape(len(at), -1)
    w = np.exp(-(d / mm) ** 2)
    up, down = (mean[i] * w[..., None]).sum(1), (t[i] * w).sum(1)
    i, w = between(tree, p, .8 * mm)
    return ((up[i] * w[..., None]).sum(1) / np.maximum((down[i] * w).sum(1), 1e-6)[:, None]).squeeze()


def spread(v, f, values, trust, cell=3.):
    """Values that only some points know, for all points: where nothing is known (the back of the head is in no portrait) they run on evenly over the surface from what is known round it.
    Worked out on cells of 3 mm, or a million points would take minutes."""
    key, node = np.unique(np.floor(v / cell).astype(int), axis=0, return_inverse=True)
    node, n = node.ravel(), len(key)
    values = values.reshape(len(v), -1)
    t = np.bincount(node, trust, n) / np.bincount(node, minlength=n)
    known = np.stack([np.bincount(node, trust * c, n) for c in values.T], 1) / np.maximum(np.bincount(node, trust, n), 1e-9)[:, None]
    i, j = node[f[:, [0, 1, 2]].ravel()], node[f[:, [1, 2, 0]].ravel()]
    use = i != j
    A = coo_matrix((np.ones(2 * use.sum()), (np.r_[i[use], j[use]], np.r_[j[use], i[use]])), shape=(n, n)).tocsr()
    A.data[:] = 1
    solve = splu((diags(np.asarray(A.sum(1)).ravel() + 60 * t + 1e-5) - A).tocsc())
    whole = np.stack([solve.solve(60 * t * c) for c in known.T], 1)
    at = np.stack([np.bincount(node, c, n) for c in v.T], 1) / np.bincount(node, minlength=n)[:, None]
    k, w = between(cKDTree(at), v, 1.1 * cell)
    whole = (whole[k] * w[..., None]).sum(1)
    trust = np.clip(trust, 0, 1)[:, None]
    return trust * values + (1 - trust) * whole


class Surface:
    """Local planes that move with a hair over the surface. hair: 0..1 at every point; way: the direction the hair runs in at every point, from the root on.
    ends: mm beside its points where a surface with open edges is over; without it a hair runs on over the edge, through whatever is there"""

    def __init__(self, v, f, hair, way, ends=None):
        self.p, self.f, self.hair, self.n, self.ends = v, f, hair, normals(v, f), ends
        self.way = unit(way - self.n * (way * self.n).sum(1, keepdims=True))
        self.area = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1) / 2
        self.tree = cKDTree(v)

    def at(self, p, k=8):
        """the place on the surface, its direction outwards, the way of the hair, and how much hair"""
        d, i = self.tree.query(p, k)
        w = 1 / (.15 + d * d)
        w /= w.sum(1, keepdims=True)
        mean = lambda a: (a[i] * w[..., None]).sum(1)
        n = unit(mean(self.n))
        h = (self.hair[i] * w).sum(1)
        if self.ends:
            h = h * smooth(1.6 * self.ends, self.ends, d[:, 0])
        return p + n * ((mean(self.p) - p) * n).sum(1, keepdims=True), n, unit(mean(self.way)), h

    def roots(self, rng, count, weight):
        """places all over the surface, more of them where `weight` (at the points) is larger"""
        w = self.area * weight[self.f].mean(1)
        t = self.p[self.f[rng.choice(len(w), count, p=w / w.sum())]]
        a, b = np.sqrt(rng.random((count, 1))), rng.random((count, 1))
        return t[:, 0] * (1 - a) + t[:, 1] * a * (1 - b) + t[:, 2] * a * b
