"""the lower end of a head: one clean round line across chest and shoulders, not the steps of the net"""
import numpy as np

HALF, FROM, LOW, BACK = .078, -.10, .118, .060  # metres: half the width kept, where the rounding starts under the pupils, how far below that the chest ends, and the back, which would hang there as a thin sheet


def inside(P):
    """above 0: stays"""
    low = BACK + (LOW - BACK) * np.clip((P[:, 2] + .125) / .055, 0, 1)
    return 1 - (np.abs(P[:, 0]) / HALF)**4 * (P[:, 1] < FROM) - (np.maximum(FROM - P[:, 1], 0) / low)**4


def cut(X, N, U, G):
    """points, normals, picture places and triangles -> the same, with every triangle that crosses the line cut along it"""
    s = inside(X)
    keep = s[G] > 0
    n = keep.sum(1)
    out, new, at = [G[n == 3]], [], {}

    def between(a, b):  # the point where the edge a-b meets the line; both its triangles get the same one
        k = (min(a, b), max(a, b))
        if k not in at:
            lo, hi, up = 0., 1., s[k[0]] > 0
            for _ in range(24):  # the line is bent, the net's edges are long: looked for, not reckoned from the two ends
                t = (lo + hi) / 2
                if (inside(X[k[0]][None] * (1 - t) + X[k[1]][None] * t)[0] > 0) == up:
                    lo = t
                else:
                    hi = t
            at[k] = len(X) + len(new)
            new.append((k[0], k[1], t))
        return at[k]

    for t, k in zip(G[(n > 0) & (n < 3)], keep[(n > 0) & (n < 3)]):
        if k.sum() == 1:
            a, b, c = np.roll(t, -int(k.argmax()))
            out.append([[a, between(a, b), between(a, c)]])
        else:
            a, b, c = np.roll(t, -int(k.argmin()))  # a goes
            p, q = between(a, b), between(a, c)
            out.append([[p, b, c], [p, c, q]])
    G = np.concatenate([np.asarray(o).reshape(-1, 3) for o in out]).astype(int)
    if new:
        i, j, t = (np.array(v) for v in zip(*new))
        mix = lambda A: np.r_[A, A[i] * (1 - t[:, None]) + A[j] * t[:, None]]
        X, N, U = mix(X), mix(N), mix(U)
        N = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    used, G = np.unique(G, return_inverse=True)
    return X[used], N[used], U[used], G.reshape(-1, 3)
