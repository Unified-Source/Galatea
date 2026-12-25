"""Catmull-Clark division of a quad net, as sparse matrices, so that shapes and weights go along with the points.  divide(Q, n) -> (M, Q2): new points = M @ old points"""
import numpy as np, scipy.sparse as sp


def divide(Q, n):
    Q = np.asarray(Q)
    f = len(Q)
    e = np.sort(np.concatenate([Q[:, [i, (i + 1) % 4]] for i in range(4)]), 1)
    E, inv, cnt = np.unique(e, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    fe = inv.reshape(4, f).T
    ne = len(E)
    r = lambda k: np.arange(k)
    Fp = sp.csr_matrix((np.full(4 * f, .25), (np.repeat(r(f), 4), Q.ravel())), (f, n))
    mid = sp.csr_matrix((np.full(2 * ne, .5), (np.repeat(r(ne), 2), E.ravel())), (ne, n))
    EF = sp.csr_matrix((np.ones(4 * f), (fe.ravel(), np.repeat(r(f), 4))), (ne, f))
    inside = cnt == 2
    Ep = sp.diags(np.where(inside, .5, 1.)) @ mid + sp.diags(np.where(inside, .25, 0.)) @ EF @ Fp
    val = np.bincount(E.ravel(), minlength=n).astype(float)
    VE = sp.csr_matrix((np.ones(2 * ne), (E.ravel(), np.repeat(r(ne), 2))), (n, ne))
    VF = sp.csr_matrix((np.ones(4 * f), (Q.ravel(), np.repeat(r(f), 4))), (n, f))
    nf = np.maximum(np.asarray(VF.sum(1)).ravel(), 1)
    bd = np.zeros(n, bool)
    bd[E[~inside].ravel()] = True
    used = val > 0
    v = np.maximum(val, 1)
    inn = used & ~bd
    I = sp.identity(n, format="csr")
    Vi = sp.diags(np.where(inn, 1 / v / nf, 0)) @ VF @ Fp + sp.diags(np.where(
        inn, 2 / v / v, 0)) @ VE @ mid + sp.diags(np.where(inn, (v - 3) / v, 0)) @ I
    BE = sp.csr_matrix(
        (np.ones(2 * (~inside).sum()), (E[~inside].ravel(), np.repeat(np.flatnonzero(~inside), 2))), (n, ne))
    nb = np.maximum(np.asarray(BE.sum(1)).ravel(), 1)
    two = bd & (np.asarray(BE.sum(1)).ravel() == 2)
    Vb = sp.diags(np.where(two, .5 / nb, 0)) @ BE @ mid + sp.diags(np.where(two, .5, np.where(inn, 0,
                                                                                              1.))) @ I
    M = sp.vstack([Vi + Vb, Ep, Fp]).tocsr()
    a = n + fe
    c = n + ne + r(f)
    Q2 = np.concatenate([np.c_[Q[:, i], a[:, i], c, a[:, (i - 1) % 4]] for i in range(4)])
    return M, Q2


def times(Q, n, k):
    M = sp.identity(n, format="csr")
    for _ in range(k):
        m, Q = divide(Q, n)
        M = m @ M
        n = m.shape[0]
    return M, Q
