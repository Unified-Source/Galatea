"""From where, and from how far, was the picture taken? Found by laying the outline of a first shape over the outline in the picture.

Shapes are z up with the front to -y. Pixal3D wants the camera as an angle of view and a distance, for a shape one unit large.
"""
import numpy as np

SIDE = 160


def basis(azimuth, elevation):
    a, e = np.deg2rad([azimuth, elevation])
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, s, 0], [-s * np.cos(e), c * np.cos(e), -np.sin(e)], [-s * np.sin(e), c * np.sin(e), np.cos(e)]])


def turned(v, azimuth, elevation):
    """as the camera sees it, centred, one unit large"""
    p = v @ basis(azimuth, elevation).T
    return (p - (p.max(0) + p.min(0)) / 2) * (.99999 / np.ptp(p, axis=0).max())


def outline(alpha):
    """the subject of the picture, filling a square of SIDE"""
    import cv2
    y, x = np.nonzero(alpha > 204)
    r = max(np.ptp(x), np.ptp(y)) / 2
    m = np.float32([[SIDE / 2 / r, 0, SIDE / 2 - (x.min() + x.max()) / 2 * SIDE / 2 / r], [0, SIDE / 2 / r, SIDE / 2 - (y.min() + y.max()) / 2 * SIDE / 2 / r]])
    return cv2.warpAffine(alpha, m, (SIDE, SIDE), flags=cv2.INTER_AREA) > 128


def drawn(p, distance, fill):
    """outline of the points through a camera at this distance; without a fill it is centred and fills the square, as outline() does with the picture"""
    import cv2
    q = p[:, [0, 2]] * [1, -1] if distance is None else p[:, [0, 2]] * [1, -1] * (fill or 1) * distance / (distance + p[:, 1:2])
    if not fill:
        q = (q - (q.max(0) + q.min(0)) / 2) * (.999 / np.ptp(q, axis=0).max())
    i = np.rint((q + .5) * SIDE - .5).astype(int)
    i = i[((i >= 0) & (i < SIDE)).all(1)]
    m = np.zeros((SIDE, SIDE), np.uint8)
    m[i[:, 1], i[:, 0]] = 1
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0


def same(a, b):
    return np.count_nonzero(a & b) / max(1, np.count_nonzero(a | b))


def fit(v, alpha, front=False):
    """front: the picture is known to show the front, turned a little. A box looks the same from four sides"""
    want = outline(alpha)
    p = v[::max(1, len(v) // 60000)]

    def near(a, e):  # through a real camera at some distances: legs and head in front are larger
        q = turned(p, a, e)
        return max(same(drawn(q, d, None), want) for d in (1.3, 1.6, 2.2, 3.5, 8.))

    # from behind a thing has almost the outline it has from the front; only perspective tells the two apart, so it is in from the first look round
    seen = [(near(a, e), a, e) for a in range(-180, 180, 15) for e in (-10, 0, 10, 20, 35, 50)]
    ends = []
    for half in (True,) if front else (True, False):  # the first look is too coarse to choose between front and back, so both are followed up
        best = max(x for x in seen if (abs(x[1]) <= 60 if front else (-90 <= x[1] < 90) == half))
        for r, step in ((8, 4), (2, 2)):
            best = max((near(a, e), a, e) for a in range(best[1] - r, best[1] + r + 1, step) for e in range(best[2] - r, best[2] + r + 1, step))
        ends.append(best)
    best = max(ends)
    if best[0] < near(0, 0) + .03:  # a few degrees off is no better reason than the front itself
        best = (0, 0, 0)
    q = turned(p, *best[1:])
    got = max((same(drawn(q, d, f), want), d, f) for d in (1.3, 1.6, 2., 2.5, 3., 4., 5., 7., 10.) for f in np.linspace(.86, 1.08, 12))
    a = (best[1] + 180) % 360 - 180
    return dict(azimuth=a, elevation=best[2], distance=got[1], angle=float(2 * np.arctan(.5 / (got[1] * got[2]))), overlap=round(float(got[0]), 3))
