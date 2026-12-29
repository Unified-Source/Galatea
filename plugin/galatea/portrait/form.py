"""The grey head takes on the sculpt's form. The sculpt has the better form, but it is a rough skin of a million triangles, with walls inside, closed eyes and no places for a picture;
the fitted head has clean lids, ears, lips and a skin map. So the head keeps its net and gets the form in two parts:

    cut_face      only the face is used; the sculpted hair, ears and neck are thrown away
    align         first the sculpt's nose, mouth and folds slide along the skin to where the head has them: both were made from the same portraits, but they differ by millimetres,
                  and a crease beside its painted line looks wrong at once
    restructure   the middle form (folds, bags, cheeks, lips) moves the head's points; the large form is the head's own, for it was measured on the portraits
    maps          lines and pores come from the painting's own shading: colour and relief from the same points cannot lie apart

Millimetres, y up, the face to +z. The head's points P, its triangles F; the sculpt v, f.
"""
import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from surface import even, normals, relax, smooth, spread, unit

EYE = np.array([31.2, 5.])  # the middle of the eye's opening, mm; the same on every head: all are brought to one height


def eye(p):
    """0 in the middle of an eye, 1 round the lids"""
    x, y = np.abs(p[:, 0]) - EYE[0], p[:, 1] - EYE[1]
    return np.hypot(x / np.where(x > 0, 21., 17.), y / np.where(y > 0, 12., 12.)) + 9 * (p[:, 2] < -45)


def brow(p):
    """1 on the brow and just round it, 0 further off: a sculpted brow is a ridge of clay, but the single hairs need the plain skin under it"""
    x, y = np.abs(p[:, 0]), p[:, 1]
    return smooth(1.5, 1., np.hypot((x - 33) / 32, (y - 23) / 12)) * smooth(-56, -44, p[:, 2])


def outside(v, f, cell=.7):
    """the sculpt without its walls inside: only triangles that can be seen from somewhere -> points, triangles"""
    m = v[f].mean(1)
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    seen = np.zeros(len(f), bool)
    k = np.arange(40) + .5  # 40 directions, evenly over the ball
    up, turn = 1 - 2 * k / 40, k * np.pi * (1 + 5 ** .5)
    for z, t in zip(up, turn):
        d = np.array([np.cos(t) * np.sqrt(1 - z * z), z, np.sin(t) * np.sqrt(1 - z * z)])
        x = unit(np.cross([0, 1, 0], d))
        y = np.cross(d, x)
        a, b = ((m @ q / cell) for q in (x, y))
        a, b = (a - a.min()).astype(int) + 1, (b - b.min()).astype(int) + 1
        Z = np.full((b.max() + 2, a.max() + 2), -1e4, "f4")
        high = (m @ d).astype("f4")
        np.maximum.at(Z, (b, a), high)
        Z = cv2.dilate(Z, np.ones((3, 3), "u1"))
        seen |= (n @ d > .1) & (high > Z[b, a] - 1.6)
    share = relax(f, np.bincount(f.ravel(), np.repeat(seen, 3), len(v)) / np.maximum(np.bincount(f.ravel(), minlength=len(v)), 1), 2)
    f = f[share[f].mean(1) > .3]  # small gaps in deep folds are closed again
    kind = connected_components(coo_matrix((np.ones(f.size), (f.ravel(), f[:, [1, 2, 0]].ravel())), shape=(len(v), len(v))), directed=False)[1][f[:, 0]]
    f = f[np.bincount(kind)[kind] > .004 * len(f)]
    used, g = np.unique(f, return_inverse=True)
    return v[used], g.reshape(-1, 3)


def above(P, Pn, v, vn, reach=9.):
    """how far the sculpt lies above each point of the head, along the head's own direction; and where that can be said at all. Walls inside the sculpt look the other way and do not count"""
    d, i = cKDTree(np.c_[v, 8 * vn]).query(np.c_[P, 8 * Pn], 5)
    w = 1 / (d * d + .05)
    w /= w.sum(1, keepdims=True)
    s = (((v[i] - P[:, None]) * Pn[:, None]).sum(2) * w).sum(1)
    side = np.linalg.norm((v[i[:, 0]] - P) - Pn * ((v[i[:, 0]] - P) * Pn).sum(1, keepdims=True), axis=1)
    return s, ((vn[i[:, 0]] * Pn).sum(1) > .6) & (side < 3) & (np.abs(s) < reach)


def cut_face(v, f):
    """the front of the face from the hairline to under the chin -> points, triangles"""
    keep = (v[:, 2] > -78) & (np.abs(v[:, 0]) < 82) & (v[:, 1] > -132) & (v[:, 1] < 78)
    f = f[keep[f].all(1)]
    used, g = np.unique(f, return_inverse=True)
    return v[used], g.reshape(-1, 3)


def relief(p, f, step=.3, wide=62., low=-122., high=62.):
    """a face as a picture of its heights, seen straight from the front: what stands out from or lies in the skin round it (mm); and where there is a face"""
    w, h = int(2 * wide / step), int((high - low) / step)
    t = p[f]
    t = t[(t[:, :, 2].min(1) > -70) & (np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])[:, 2] > 0)]  # only what looks to the front: no wall inside
    share = np.array([(a / 4, b / 4, 1 - (a + b) / 4) for a in range(5) for b in range(5 - a)])
    q = np.einsum("kj,tjc->tkc", share, t).reshape(-1, 3)
    x, y = ((q[:, 0] + wide) / step).astype(int), ((high - q[:, 1]) / step).astype(int)
    ok = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    z = np.full((h, w), -99., "f4")
    np.maximum.at(z, (y[ok], x[ok]), q[ok, 2].astype("f4"))
    have = z > -90
    m = have.astype("f4")
    g = lambda a, s: cv2.GaussianBlur(a, (0, 0), s / step)
    z = np.where(have, z, 0)
    z = np.where(have, z, g(z, .6) / np.maximum(g(m, .6), 1e-4))
    return g(z, .5) - g(z, 5.), cv2.erode(m, np.ones((9, 9), "u1"))


ROWS = np.array([0, -14, -26, -36, -46, -56, -66, -76, -88, -104.])  # mm below the pupils: here the rows of the face may shift and widen; the first and the last stay


def rows(x, p):
    """a way for places p (mm, seen from the front): every row of the face shifts up or down and widens or narrows from the middle, the rows between go along. x: shifts, then widths"""
    n = len(ROWS) - 2
    r = lambda a: PchipInterpolator(-ROWS, np.r_[0, a, 0])(np.clip(-p[:, 1], 0, -ROWS[-1]))
    side = smooth(74, 40, np.abs(p[:, 0]))
    return np.stack([r(x[n:]) * p[:, 0] * side, r(x[:n]) * side], 1)


def align(P, F, v, f, face, step=.8, wide=62., high=62.):
    """face: 0..1 at the head's points, where both show bare skin -> the sculpt with its nose and mouth where the head has them, and how well the two reliefs agree before and after (1 = the same).
    The two faces are compared as pictures of their heights: the line of the mouth, the wings of the nose and the folds are lines there. The form of a feature is not touched, only its place and width"""
    (a, ma), (b, _) = relief(P, F, step), relief(v, f, step)
    y, x = np.mgrid[:a.shape[0], :a.shape[1]]
    at = np.stack([(x.ravel() + .5) * step - wide, high - (y.ravel() + .5) * step], 1)
    zone = (smooth(42, 34, np.abs(at[:, 0])) * smooth(-10, -18, at[:, 1]) * smooth(-98, -90, at[:, 1])).reshape(a.shape) * ma
    use = zone.ravel() > .02
    at, weight = at[use], np.sqrt(zone.ravel()[use])
    n = len(ROWS) - 2

    def differ(x, one, two):
        q = at + rows(x, at)
        got = cv2.remap(two, ((q[:, 0] + wide) / step - .5).astype("f4")[:, None], ((high - q[:, 1]) / step - .5).astype("f4")[:, None], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).ravel()
        return one.ravel()[use], got

    def agree(x, one, two):
        p, q = (k - np.average(k, weights=weight ** 2) for k in differ(x, one, two))
        return float((p * q * weight ** 2).sum() / np.sqrt((p * p * weight ** 2).sum() * (q * q * weight ** 2).sum()))

    level = lambda k: np.tanh(k / 1.8).astype("f4")  # a deep nostril counts no more than the line of the mouth
    best, way = -9., np.zeros(2 * n)
    for start in (0., -5., 5., -9.):  # the mouth of a sculpt can lie up to a centimetre too high or too low
        x = np.r_[start * smooth(-14, -56, ROWS[1:-1]), np.zeros(n)]
        for blur in (3.5, 2., 1.):
            one, two = (cv2.GaussianBlur(level(k), (0, 0), blur / step) for k in (a, b))
            stiff = lambda x: np.r_[.035 * np.diff(np.r_[0, x[:n], 0], 2), 1.6 * np.diff(np.r_[0, x[n:], 0], 2), .012 * x[:n], .5 * x[n:]] * 8

            def rest(x):
                p, q = differ(x, one, two)
                return np.r_[(p - q) * weight * step / 2, stiff(x)]

            x = least_squares(rest, x, diff_step=1e-3, x_scale=np.r_[np.ones(n), .02 * np.ones(n)], max_nfev=25).x
        got = agree(x, level(a), level(b))
        if got > best:
            best, way = got, x
    # `rows` leads from a place on the head to the same feature on the sculpt; the sculpt's points go the other way
    d, i = cKDTree(P).query(v)
    much = face[i] * smooth(16, 10, d)
    near = np.flatnonzero((much > 0) & (v[:, 1] < 0) & (v[:, 1] > ROWS[-1]))
    go = np.zeros((len(near), 2))
    for _ in range(12):
        go = -rows(way, v[near, :2] + go)
    out = v.copy()
    out[near, :2] += go * much[near, None]
    return out, dict(mouth_moved_mm=round(float(-rows(way, np.array([[0., -64.]]))[0, 1]), 2), most_mm=round(float(np.linalg.norm(go, axis=1).max()), 2), agree=[round(agree(np.zeros(2 * n), level(a), level(b)), 3), round(best, 3)])


LARGE = 20.  # mm: wider forms are the head's own
FOLDS = .6  # the sculptor cuts bags and wrinkles deeper than they are, and the painted skin has their shade already


def restructure(P, F, v, f, skin, rims, fur=0., mm=5.5, large=0., views=()):
    """skin: 0..1, where the head is bare skin that the sculpt shows as well; rims: the lines (points) that were fitted to the painted ones and must stay clean, each with how far round it; fur: 0..1, a beard, which the sculpt has as a lump of clay -> the head in the sculpt's form"""
    Pn = normals(P, F)
    s, ok = above(P, Pn, v, normals(v, f))
    keep = skin * smooth(1.05, 1.7, eye(P))
    trust = keep * ok * (1 - brow(P)) * (1 - .9 * np.clip(fur, 0, 1))
    for line, far in rims:
        trust = trust * smooth(.4 * far, far, cKDTree(line).query(P)[0])
    s = np.where(trust > 0, s, 0)
    mean = even(P, s, 6., trust)
    trust = trust * smooth(3., 1.8, np.abs(s - mean))  # beside the nose a line can meet the wrong side
    s = np.where(trust > 0, s, 0)
    keep = even(P, keep, 5.) * smooth(1., 1.35, eye(P)) * (1 - .85 * smooth(10, 30, P[:, 1]))  # it fades out over a centimetre, or the end is seen as a ridge; a forehead is nearly all large form, and its lines come from the painting
    much = float(large)  # a drawn face is made of few clean forms, and the sculptor finds them; a person's skin he only guesses
    low = even(P, spread(P, F, s, trust, 3.)[:, 0], mm * (1 - .5 * much))
    # the head's large form was measured on the three portraits and meets their outlines within half a millimetre; the sculptor's is off by two or three. So it gives only what lies between: folds, bags, cheeks, lips
    wide = even(P, low, 9.)
    for d in views:  # a sculptor tends to draw a jaw too narrow. Where a portrait shows the head's edge, the head was laid on that edge, and there the sculpt's large form has no say
        large = large * smooth(.05, .75, np.abs(Pn @ d))
    large = even(P, large, 9.) if len(views) else large  # over centimetres, or the cheek gets a line where one form takes over from the other
    low = wide - (1 - large) * even(P, low, LARGE) + (FOLDS + (1 - FOLDS) * much) * (low - wide)  # large: a drawn face is not built like a person's, and the head's own form is only as near as a person's comes
    line = np.exp(-(P[:, 0] / 3.) ** 2) * (P[:, 2] > -45)  # and the profile stays
    low = low - even(P, low, 7., line + 1e-6) * np.exp(-(P[:, 0] / 13.) ** 2) * (P[:, 2] > -60)
    way = even(P, Pn, 3.)
    apart = np.median(np.linalg.norm(P[F[::7, 0]] - P[F[::7, 1]], axis=1))
    move = relax(F, unit(way) * (low * keep)[:, None], int(np.clip(4 * (1.2 / apart) ** 2, 1, 60)))  # evened out over a good millimetre along the net itself: no step is left for the light to find
    out = P + move * smooth(1., 1.12, eye(P))[:, None]
    size = lambda a: [round(float(x), 2) for x in np.percentile(np.abs(a[trust > .8]), [50, 90])]
    return out, dict(moved_mm=size(low * keep), known=round(float(ok[skin > .8].mean()), 3))


def drawn(uv, F3, values, n):
    """values of the points in the places of the picture (n x n); uv: triangles x 3 x 2, F3: the triangles' points"""
    values = np.asarray(values, "f4").reshape(len(values), -1)
    m = 5
    a, b = np.meshgrid(np.arange(m) + .3, np.arange(m) + .3, indexing="ij")
    k = (a + b) < m
    a, b = a[k] / m, b[k] / m
    share = np.stack([1 - a - b, a, b], 1)
    total, weight = np.zeros((n * n, values.shape[1]), "f4"), np.zeros(n * n, "f4")
    for s in range(0, len(F3), 60_000):
        at = np.einsum("kj,tjc->tkc", share, uv[s:s + 60_000]).reshape(-1, 2) * n
        x = np.einsum("kj,tjc->tkc", share, values[F3[s:s + 60_000]]).reshape(-1, values.shape[1])
        i = np.clip(at[:, 1].astype(int), 0, n - 1) * n + np.clip(at[:, 0].astype(int), 0, n - 1)
        weight += np.bincount(i, minlength=n * n).astype("f4")
        for c in range(x.shape[1]):
            total[:, c] += np.bincount(i, x[:, c], n * n).astype("f4")
    total, weight = total.reshape(n, n, -1), weight.reshape(n, n)
    out = np.where(weight[..., None] > 0, total / np.maximum(weight, 1)[..., None], 0)
    have = weight > 0
    for r in (1.2, 3., 8.):  # small gaps and the margin round the islands
        near = cv2.GaussianBlur(have.astype("f4"), (0, 0), r)
        blur = cv2.GaussianBlur(out * have[..., None], (0, 0), r).reshape(n, n, -1) / np.maximum(near, 1e-6)[..., None]
        out = np.where(have[..., None], out, blur)
        have = have | (near > .02)
    return out.squeeze()


def maps(P, F, uv, relief_mm, n=2048):
    """height (mm) and normal map (OpenGL, green up) of the skin. The sculpt has no part in it: its small wrinkles are guesses and lie beside the painted ones"""
    big = relief_mm.shape[0]
    up = lambda a: cv2.resize(a.astype("f4"), (big, big), interpolation=cv2.INTER_CUBIC)
    place = drawn(uv, F, P, n)
    long = [cv2.GaussianBlur(np.linalg.norm(cv2.Sobel(place.astype("f4"), cv2.CV_32F, *d, scale=.125), axis=2), (0, 0), 3) * n / big for d in ((1, 0), (0, 1))]  # mm to a point of the large picture
    long = [up(np.clip(a, .02 * n / big, 1.2 * n / big)) for a in long]
    height = relief_mm.astype("f4")
    x, y = (cv2.Sobel(height, cv2.CV_32F, *d, ksize=3, scale=.125) / a for d, a in (((1, 0), long[0]), ((0, 1), long[1])))
    normal = unit(np.dstack([-x, y, np.ones_like(x)]))
    return height, normal


def shine(p):
    """roughness by place, mm: lids moist, nose, brow and chin a little shinier; the lips follow in maps.py"""
    x, y, z = np.abs(p[:, 0]), p[:, 1], p[:, 2]
    g = lambda cx, cy, sx, sy: np.exp(-((x - cx) / sx) ** 2 - ((y - cy) / sy) ** 2) * (z > -40)
    r = .50 - .12 * g(0, -30, 14, 22) - .09 * g(0, 45, 35, 20) - .06 * g(0, -92, 14, 10) - .07 * g(45, -30, 16, 14) - .10 * (np.hypot((x - 30.5) / 19, (y - 5) / 9) < 1)
    return r
