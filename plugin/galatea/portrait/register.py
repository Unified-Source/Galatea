"""Brings the sculpt's face to the place, the size and the turn of the head that was fitted to the same three portraits. Only the bare face counts: the sculpted hair makes a head look larger than it is.
Millimetres, y up, the face to +z.
"""
import numpy as np
from scipy.ndimage import binary_closing
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def normals(v, f):
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    out = np.stack([np.bincount(f.ravel(), np.repeat(n[:, k], 3), len(v)) for k in range(3)], 1)
    return out / np.maximum(np.linalg.norm(out, axis=1), 1e-12)[:, None]


def face(p):
    """what both have: the bare face from the brows to the chin, without the eyes; no hair, no neck, no ear"""
    x, y, z = np.abs(p[:, 0]), p[:, 1], p[:, 2]
    eye = np.hypot((x - 31) / 19, (y - 1) / 13) < 1
    return (x < 62) & (y > -112) & (y < 34) & (z > -48) & ~eye


def similar(a, b, w):
    """the scale, turn and shift that lay `a` on `b` best (Umeyama)"""
    w = w / w.sum()
    ma, mb = w @ a, w @ b
    U, S, Vt = np.linalg.svd(((a - ma) * w[:, None]).T @ (b - mb))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    s = (S * [1, 1, d]).sum() / (w @ ((a - ma) ** 2).sum(1))
    return s, R, mb - s * R @ ma


def tip_of_nose(v):
    """the foremost point near the middle, away from hair above and chest below; the sculpt has no landmarks of its own"""
    lo, hi = v[:, 1].min(), v[:, 1].max()
    mid = np.median(v[v[:, 1] > lo + .6 * (hi - lo), 0])
    band = (np.abs(v[:, 0] - mid) < .05 * (hi - lo)) & (v[:, 1] > lo + .3 * (hi - lo)) & (v[:, 1] < lo + .8 * (hi - lo))
    q = v[band]
    # chin, forelock and nose can all lead; the nose is the one that stands out most from what lies just beside it
    rows = np.linspace(q[:, 1].min(), q[:, 1].max(), 90)
    front = np.array([q[np.abs(q[:, 1] - y) < .006 * (hi - lo), 2].max(initial=-9) for y in rows])
    side = v[(np.abs(np.abs(v[:, 0] - mid) - .085 * (hi - lo)) < .012 * (hi - lo)) & (v[:, 2] > np.median(v[:, 2]))]
    beside = np.array([side[np.abs(side[:, 1] - y) < .01 * (hi - lo), 2].max(initial=-9) for y in rows])
    k = int(np.argmax(np.where((front > -9) & (beside > -9), front - beside, -9)))
    row = q[np.abs(q[:, 1] - rows[k]) < .006 * (hi - lo)]
    return row[row[:, 2].argmax()]


def outlines(v, start, nose, scales, views, low=-98., cell=2.):
    """The seat of the sculpt by its outline with all its hair: it was made from these pictures, so it has to fill the same places in them. A face alone does not tell the size: a drawn one is not built like the fitted head, and a smaller copy, tilted, lies nearer to it.
    views: (mm -> picture places, 0..1 the person in the picture, picture places to a mm, how much it counts); low: mm, the picture counts down to there, shoulders and shirt are the sculptor's own -> scale, turn, shift, and how well the outlines agree (0..1)"""
    a = v[np.random.default_rng(5).choice(len(v), min(len(v), 30_000), replace=False)]
    mid = a.mean(0)
    seen = []
    for see, on, k, much in views:
        step = cell * k
        rows = int(np.clip(see(np.array([[0, low, 0.]]))[0, 1], step, len(on)) / step)
        cols = int(on.shape[1] / step)
        y, x = ((np.arange(n) + .5) * step for n in (rows, cols))
        seen.append((see, on[np.minimum(y.astype(int), len(on) - 1)][:, x.astype(int)] > .5, step, much))

    def miss(p):
        R = Rotation.from_rotvec(p[4:7] * .1).as_matrix()
        q = p[0] * (a - mid) @ R.T + p[1:4] * 10
        out = 0.
        for see, on, step, much in seen:
            xy = (see(q) / step).astype(int)
            ok = (xy >= 0).all(1) & (xy[:, 0] < on.shape[1]) & (xy[:, 1] < on.shape[0])
            got = np.zeros(on.shape, bool)
            got[xy[ok, 1], xy[ok, 0]] = True
            got = binary_closing(np.pad(got, 2), np.ones((3, 3)))[2:-2, 2:-2]
            out -= much * (got & on).sum() / max((got | on).sum(), 1)
        return out / sum(s[3] for s in seen)

    first = min((np.r_[s, (nose - s * (start - mid)) / 10, 0, 0, 0] for s in scales), key=miss)
    for size in (.08, -.05, .04, -.025, .012):  # begun again from the best place each time: a search in seven directions stops too early
        simplex = first + np.r_[[np.zeros(7)], np.diag(np.r_[first[0], np.full(3, 10.), np.full(3, 15.)] * size)]
        got = minimize(miss, first, method="Nelder-Mead", options=dict(initial_simplex=simplex, maxfev=420, xatol=1e-4, fatol=1e-5))
        first = got.x
    R = Rotation.from_rotvec(first[4:7] * .1).as_matrix()
    return first[0], R, first[1:4] * 10 - first[0] * R @ mid, -got.fun


def lay(v, f, P, F, scales=None, views=()):
    """v, f: the sculpt as it came; P, F: the fitted head in mm; views: the portraits, see `outlines`
    -> the sculpt in mm with its face in its place, what is left between the two faces, and the sculpt with its hair in its place (the same without views). These are two: the sculptor makes a face 2 to 8 % smaller under its hair than it is painted, and a jaw taken over as it is would be too narrow"""
    use = face(P)
    goal, gn = P[use], normals(P, F)[use]
    nose = P[use][P[use][:, 2].argmax()]
    start = tip_of_nose(v)
    vn = normals(v, f)
    pick = np.random.default_rng(4).choice(len(v), min(len(v), 160_000), replace=False)
    a, an = v[pick], vn[pick]
    best, seat = None, None
    scales = scales if scales is not None else np.ptp(P[:, 1]) / np.ptp(v[:, 1]) * np.array([.70, .78, .86, .94, 1.02, 1.12, 1.24])
    if views:
        *seat, agree = outlines(v, start, nose, scales, views)
        seat = seat if agree > .85 else None  # else it is another figure than the painted one
    starts = [(s0, np.eye(3), nose - s0 * start) for s0 in scales] + ([] if seat is None else [seat])
    for s, R, t in starts:
        for reach in (26, 18, 12, 9, 7, 6, 5, 4.5, 4, 4, 3.5, 3.5):
            q = s * a @ R.T + t
            near = (np.abs(q - goal.mean(0)) < [90, 100, 90]).all(1)
            tree = cKDTree(q[near])
            d, i = tree.query(goal, distance_upper_bound=reach)
            ok = np.isfinite(d)
            if ok.sum() < 300:
                break
            m = np.flatnonzero(near)[i[ok]]
            facing = np.clip((an[m] @ R.T * gn[ok]).sum(1), 0, 1)
            s, R, t = similar(a[m], goal[ok], facing / (1 + (d[ok] / (.35 * reach)) ** 2) + 1e-9)
        else:
            if seat is not None and not .97 < s / seat[0] < 1.14:
                continue  # the face of another size than the head it belongs to
            q = s * a @ R.T + t
            d = np.minimum(cKDTree(q).query(goal)[0], 12)
            if best is None or np.mean(d) < best[0]:
                best = np.mean(d), s, R, t, d
    if best is None:
        raise ValueError("the sculpt could not be laid on the fitted head: its face was not found")
    _, s, R, t, _ = best
    # the last millimetres: only the distance across the skin counts, so the faces may slide along each other until size and turn agree as well
    mid = goal.mean(0)
    for k in range(40):
        q = s * a @ R.T + t
        near = np.flatnonzero((np.abs(q - mid) < [90, 100, 90]).all(1))
        reach = max(4 * .9 ** k, 2.)
        d, i = cKDTree(q[near]).query(goal, distance_upper_bound=reach)
        ok = np.isfinite(d)
        m = near[i[ok]]
        w = np.clip((an[m] @ R.T * gn[ok]).sum(1), 0, 1) / (1 + (d[ok] / (.35 * reach)) ** 2)
        c, n = q[m] - mid, gn[ok]
        J = np.concatenate([np.cross(c, n), n, (c * n).sum(1, keepdims=True)], 1)
        x = np.linalg.solve((J * w[:, None]).T @ J + 1e-6 * np.eye(7), (J * w[:, None]).T @ ((goal[ok] - q[m]) * n).sum(1))
        turn = Rotation.from_rotvec(x[:3]).as_matrix()
        s, R, t = s * (1 + x[6]), turn @ R, (1 + x[6]) * turn @ (t - mid) + mid + x[3:6]
        if np.abs(x[:3]).max() < 1e-6 and np.abs(x[3:]).max() < 1e-5:
            break
    d = np.minimum(cKDTree(s * a @ R.T + t).query(goal)[0], 12)
    turn = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
    more = {}
    if views:
        more["outline"] = round(float(agree), 3)
    if seat is not None:
        more["face_smaller_than_painted"] = round(1 - float(seat[0] / s), 3)
    return s * v @ R.T + t, dict(**more, scale_mm=float(s), turned_degrees=round(float(turn), 2), face_mm=dict(
        middle=round(float(np.median(d)), 2), nine_tenths=round(float(np.percentile(d, 90)), 2), mean=round(float(d.mean()), 2))), (s * v @ R.T + t if seat is None else seat[0] * v @ seat[1].T + seat[2])
