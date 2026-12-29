"""What the portraits say about the hair: where it is, its colour, and which way it runs. Read in every picture and laid on the surface through that picture's camera.

    hair     nearer to the colour of the crown than to the skin; a shaved side comes out in between, and gets shorter and thinner hair
    shade    its colour at that place: grey at the temples, dark on top
    way      the fine lines of the painted hair (structure tensor), turned into a direction on the surface; from the root on, as `comb` says: back, down or up
"""
import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

import eyes
import see as SEE

from surface import normals, relax, smooth, spread, unit


def through(c, p):
    """points in metres -> places in the picture and depth"""
    q = p @ SEE.rot(*c[:3]).T
    k = 1 / (1 - q[:, 2] * c[6])
    return np.c_[c[3] * q[:, 0] * k + c[4], -c[3] * q[:, 1] * k + c[5]], q[:, 2]


def in_front(xy, z, f, shape, slack=.0035):
    """which points this camera sees: nothing lies more than `slack` metres before them"""
    h, w = (np.array(shape) // 2 + 1)
    t = xy[f].mean(1) / 2
    x, y = np.clip(t[:, 0].astype(int), 0, w - 1), np.clip(t[:, 1].astype(int), 0, h - 1)
    Z = np.full((h, w), -9., "f4")
    np.maximum.at(Z, (y, x), z[f].mean(1).astype("f4"))
    Z = cv2.dilate(Z, np.ones((3, 3), "u1"))
    a, b = np.clip((xy[:, 0] / 2).astype(int), 0, w - 1), np.clip((xy[:, 1] / 2).astype(int), 0, h - 1)
    return z > Z[b, a] - slack


def look(a, xy):
    """a picture's values at places between its points"""
    n = 30000
    rows = [cv2.remap(a, *(xy[i:i + n, k].astype("f4")[:, None] for k in (0, 1)), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).reshape(min(n, len(xy) - i), -1) for i in range(0, len(xy), n)]
    return np.concatenate(rows)


def colours(seen, tone, cams):
    """the hair's own colour, from the top of the head in all pictures; None when the head is bald there"""
    got = []
    for v, (im, a) in seen.items():
        rows = np.flatnonzero((a > .9).sum(1) > 60)
        top = rows[0]
        band = slice(top + 25, int(top + .4 * (cams[v][5] - top)))
        l = eyes.lab(im)[band]
        got.append(l[(a[band] > .98)])
    got = np.concatenate(got)
    skin = np.array([tone["L"], tone["a"], tone["a"] * np.tan(np.radians(tone["hue"]))])
    far = np.linalg.norm((got - skin) * [.7, 1.2, 1.2], axis=1)
    if np.mean(far > 16) < .5:
        return None, skin, None
    hair = got[far > 16]
    return np.median(hair, 0), skin, linear(np.percentile(hair, [50, 75, 92], axis=0))


def share_of(im, proto, skin, l=None):
    """0..1, a picture's points: skin .. hair"""
    l = cv2.GaussianBlur(eyes.lab(im), (0, 0), 1.6) if l is None else l
    near = [np.linalg.norm((l - q) * [.7, 1.2, 1.2], axis=2) for q in (skin, proto)]
    # the skin's own shadow is dark too, but it keeps the skin's colour: along the line from skin to hair only the part near the hair counts
    share = smooth(.16, .74, near[0] / np.maximum(near[0] + near[1], 1e-6))
    if np.hypot(*proto[1:]) < .5 * np.hypot(*skin[1:]):  # black and grey hair turns lighter at shaved temples and in white strands, but it never takes the skin's colour
        share = np.maximum(share, smooth(.66, .36, np.hypot(l[..., 1], l[..., 2]) / np.hypot(*skin[1:])))
    return share


def lines(im, a):
    """the direction of the fine lines at every point as cos and sin of twice its angle (a line has no head and no tail), and how clear it is, 0..1"""
    L = eyes.lab(im)[..., 0]
    L = cv2.GaussianBlur(L, (0, 0), 1.1) - cv2.GaussianBlur(L, (0, 0), 7)
    x, y = cv2.Sobel(L, cv2.CV_32F, 1, 0), cv2.Sobel(L, cv2.CV_32F, 0, 1)
    s = lambda q: cv2.GaussianBlur(q * a, (0, 0), 5)
    xx, yy, xy = s(x * x), s(y * y), s(x * y)
    big = np.maximum(xx + yy, 1e-3)
    clear = np.hypot(xx - yy, 2 * xy) / big
    return -(xx - yy) / big, -2 * xy / big, clear * smooth(.2, 1.5, np.sqrt(big))  # a line runs across its gradient


def linear(l):
    """Lab -> linear light"""
    return np.clip(cv2.cvtColor(np.atleast_2d(l)[None].astype("f4"), cv2.COLOR_LAB2RGB)[0], 0, 1) ** 2.2


def comb_of(p, kind):
    """the side of a line that is the tip: a rough direction, only its sign counts"""
    if kind == "back":
        return np.stack([-.25 * np.sign(p[:, 0]), .35 * smooth(-10, 60, p[:, 1]) * smooth(-90, 0, p[:, 2]) + .1 - 1.2 * smooth(-125, -160, p[:, 2]), -np.ones(len(p))], 1)  # over the crown, and down the back of the head
    if kind == "up":
        return np.stack([np.zeros(len(p)), np.ones(len(p)), -.3 * np.ones(len(p))], 1)
    crown = np.array([0, 95., -105.])  # down: away from the whorl on all sides
    return p - crown + [0, -60., 0]


def parting(seen, cams, tone):
    """mm from the middle of the head to a parting in the front picture: a narrow streak of skin that runs up through the hair above the forehead. None when there is none"""
    proto, skin, _ = colours(seen, tone, cams)
    if proto is None:
        return None
    (im, a), c = seen["front"], cams["front"]
    k, share = c[3] / 1000, share_of(im, proto, skin)
    mid, wide = c[4], int(50 * k)
    share = share[:, int(mid) - wide:int(mid) + wide]
    top = np.flatnonzero((a > .9).sum(1) > 60)[0]
    bare_ = np.median(cv2.blur(share, (1, int(3 * k) | 1))[:, int(15 * k):int(85 * k)], 1) < .4
    below = np.flatnonzero(bare_[top + int(8 * k):])
    if not len(below) or below[0] < 6 * k:
        return None
    s = cv2.GaussianBlur(share[top + int(4 * k):top + int(6 * k) + below[0]], (0, 0), .5 * k, sigmaY=1.2 * k)
    far = int(6 * k)
    depth = np.minimum(np.roll(s, far, 1), np.roll(s, -far, 1)) - s
    depth[:, :far], depth[:, -far:] = 0, 0
    at, deep = depth.argmax(1), depth.max(1) > .14
    if deep.mean() < .45:
        return None
    middle = np.median(at[deep])
    return float((middle - wide) / k) if np.median(np.abs(at[deep] - middle)) < 2.5 * k else None


def wanted(v, kind, hair, part=None):
    """which way the hair runs, roughly, at every point (its sign is what counts), and how much this counts against the painted lines"""
    want, sure = unit(comb_of(v, kind)), np.full(len(v), .25)
    if kind != "down":  # hair that is combed back or up leaves the hairline: it grows away from the forehead
        want[:, 0] = 0
        face = v[(hair < .35) & (v[:, 2] > -80) & (v[:, 1] > 15)]
        if len(face) > 30:
            d, i = cKDTree(face).query(v, 24)
            want = want + 2.2 * smooth(34, 8, d[:, 0])[:, None] * unit(v - face[i].mean(1))
    elif part is not None:  # from a parting it falls to both sides. The streak of skin is no line of hair
        x, top = v[:, 0] - part, smooth(35, 80, v[:, 1])[:, None]
        want = (1 - top) * want + top * np.stack([np.tanh(x / 2.5), np.full(len(v), -.1), np.full(len(v), -.3)], 1)
        sure = sure + 3 * np.exp(-(x / 9) ** 2) * top[:, 0]
    return unit(want), sure


CELL = 3.  # mm


def cells(v, *values):
    """the points in cells -> each point's cell, the cells' places, and the mean of the values in each"""
    _, node = np.unique(np.floor(v / CELL).astype(int), axis=0, return_inverse=True)
    node = node.ravel()
    many = np.bincount(node)
    return node, *(np.stack([np.bincount(node, c) for c in a.T], 1) / many[:, None] for a in (v, *values))


def agreed(v, way, want, hair, rounds=60):
    """a painted line does not say which of its ends is the root. `want` says it roughly; where it lies across the line the neighbours decide, so no hair runs against those beside it"""
    T = way[:, :, None] * way[:, None, :]
    _, at, M, w0, much = cells(v, T.reshape(-1, 9), want, hair[:, None])
    line = np.linalg.eigh(M.reshape(-1, 3, 3))[1][:, :, 2]
    lean = (line * unit(w0)).sum(1)
    u = line * lean[:, None]
    d, i = cKDTree(at).query(at, min(26, len(at)))
    g = np.exp(-(d / (1.6 * CELL)) ** 2) * (.05 + much[i, 0])
    g /= g.sum(1, keepdims=True)
    for _ in range(rounds):
        a = (u[i] * g[..., None]).sum(1) + .10 * line * lean[:, None]
        s = (line * a).sum(1)
        u = line * np.sign(s + 1e-12)[:, None] * np.minimum(np.abs(s) * 2 + .1, 1)[:, None]
    u = unit(u)
    sure = smooth(.35, .8, np.linalg.norm((u[i] * g[..., None]).sum(1), axis=1))
    # where two ways meet, the hair beside it says how it runs
    near = np.exp(-(d / (2.6 * CELL)) ** 2) * (sure[i] ** 2 + 1e-4) * (.05 + much[i, 0])
    u = unit(sure[:, None] * u + (1 - sure[:, None]) * unit((u[i] * near[..., None]).sum(1)))
    d, k = cKDTree(at).query(v, min(8, len(at)))
    w = np.exp(-(d / CELL) ** 2) + 1e-9
    w /= w.sum(1, keepdims=True)
    about, known = (u[k] * w[..., None]).sum(1), (sure[k] * w).sum(1)
    own = way * np.where((way * about).sum(1) < 0, -1, 1)[:, None]
    return unit(own * known[:, None] + unit(about) * (1 - known[:, None]))


def from_the_head(v, f, hair):
    """0 where something of the hair's colour lies apart from it: a dark collar or a gleam on the forehead is no hair"""
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    e = e[(hair[e] > .2).all(1)]
    n, part = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (len(v), len(v))), directed=False)
    high = np.full(n, -1e9)
    np.maximum.at(high, part, v[:, 1])
    return (high[part] > np.percentile(v[:, 1], 99.5) - 45).astype(float)


def strange(C, w):
    """0..1 for every picture and point (C: Lab, w: how surely it is hair): 1 where red, blond or brown hair would be grey: the ground that shines through at the crown, or a dark collar"""
    rich = np.hypot(C[..., 1], C[..., 2]) / np.maximum(C[..., 0], 8)
    if (w > .02).sum() < 500 or (usual := np.median(rich[w > .02])) < .35:
        return np.zeros(w.shape)
    return smooth(.6, .4, rich / usual)


def closed(v, f, hair, own, most=1500.):
    """hair without small holes (up to most mm2 each): a gleam on a lock is as light as skin"""
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    e = e[(hair[e] <= .5).all(1)]
    n, part = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (len(v), len(v))), directed=False)
    t = v[f]
    size = np.bincount(part[f[:, 0]], .5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) * (hair[f] <= .5).all(1), n)
    face = np.zeros(n, bool)
    face[part[own > .5]] = True
    hole = (hair <= .5) & (size < most)[part] & ~face[part] & (v[:, 1] > 0)
    return np.where(hole, 1., hair)


def read(v, f, seen, cams, tone, own, kind="back", part=None):
    """v: the surface in mm; own: 0..1 where a point is face or ear and can carry no hair -> hair, way, shade (linear, at every point), colour (linear, middle and light)"""
    proto, skin, colour = colours(seen, tone, cams)
    n = normals(v, f)
    if proto is None:
        return np.zeros(len(v)), comb_of(v, kind), None, None
    total, weight, T, clear_, tones = np.zeros(len(v)), np.zeros(len(v)), np.zeros((len(v), 6)), np.zeros(len(v)), []
    for name, (im, a) in seen.items():
        c, l = cams[name], cv2.GaussianBlur(eyes.lab(im), (0, 0), 1.6)
        share = share_of(im, proto, skin, l)
        cos, sin, clear = lines(im, (a > .9).astype("f4") * (share > .5))
        inside = cv2.erode((a > .95).astype("f4"), np.ones((13, 13), "u1"))  # at the very edge the ground shines through
        R = SEE.rot(*c[:3])
        for side in ((1, -1) if name != "front" else (1, )):  # the side no picture shows is taken from the one that is shown
            xy, z = through(c, v * [side * .001, .001, .001])
            m = n * [side, 1, 1]
            facing = np.clip(m @ R[2], 0, 1)
            ok = in_front(xy, z, f, im.shape[:2]) & (facing > .12)
            use = np.flatnonzero(ok)
            got = look(np.dstack([share, inside, cos, sin, clear, l]).astype("f4"), xy[use])
            w = facing[use] ** 2 * (got[:, 1] > .9)
            if name == "front":  # it shows both temples, each as it is; where it sees well the hairline is its own
                w = w * (1 + 4 * smooth(.3, .5, facing[use]))
            total[use] += w * got[:, 0]
            weight[use] += w
            tones.append((np.full((len(v), 3), 99.), np.zeros(len(v))))
            tones[-1][0][use], tones[-1][1][use] = got[:, 5:], w * smooth(.55, .9, got[:, 0])
            half = .5 * np.arctan2(got[:, 3], got[:, 2])
            d = np.cos(half)[:, None] * R[0] - np.sin(half)[:, None] * R[1]
            d = unit(d - (m[use] * d).sum(1, keepdims=True) / facing[use][:, None] * R[2]) * [side, 1, 1]
            q = w * got[:, 4] * got[:, 0]
            T[use] += q[:, None] * np.stack([d[:, 0] ** 2, d[:, 1] ** 2, d[:, 2] ** 2, d[:, 0] * d[:, 1], d[:, 0] * d[:, 2], d[:, 1] * d[:, 2]], 1)
            clear_[use] += q
    hair = spread(v, f, total / np.maximum(weight, 1e-9), np.clip(weight / .25, 0, 1))[:, 0]
    hair = relax(f, hair, 3) * (1 - own)
    C, C_ = (np.stack(a) for a in zip(*tones))
    grey = strange(C, C_)
    all_, C_ = C_.sum(0), C_ * (1 - grey)
    if grey.any():  # below the chin only what has the hair's own colour is hair: the rest is a collar
        hair = hair * (1 - smooth(.6, .3, spread(v, f, C_.sum(0) / np.maximum(all_, 1e-9), np.clip(all_ / .05, 0, 1))[:, 0]) * smooth(-90, -108, v[:, 1]))
    hair = closed(v, f, hair * from_the_head(v, f, hair), own)
    C_ = C_ * np.exp(-np.maximum(C[..., 0] - np.where(C_ > .02, C[..., 0], 999.).min(0), 0) / 5)  # shine lies elsewhere in every picture, grey hair does not: the darker picture knows the hair's own colour
    C, C_ = (C * C_[..., None]).sum(0), C_.sum(0)
    shade = spread(v, f, C / np.maximum(C_, 1e-9)[:, None], np.clip(C_ / .2, 0, 1))
    shade = linear(relax(f, shade, 6)) * np.minimum(colour[1] / np.maximum(colour[0], 1e-4), 1.6)  # the painted hair holds its own shadows, and these come again in the picture
    T = spread(v, f, T / np.maximum(clear_, 1e-9)[:, None], np.clip(clear_ / .2, 0, 1))
    T = relax(f, T, 4)
    M = T[:, [0, 3, 4, 3, 1, 5, 4, 5, 2]].reshape(-1, 3, 3)
    want, sure = wanted(v, kind, hair, parting(seen, cams, tone) if kind == "down" and part is None else part)
    flat = unit(want - n * (want * n).sum(1, keepdims=True))
    way = np.linalg.eigh(M + sure[:, None, None] * flat[:, :, None] * flat[:, None, :])[1][:, :, 2]
    way = unit(way - n * (way * n).sum(1, keepdims=True))
    way = agreed(v, way, want, hair)
    way = unit(way - n * (way * n).sum(1, keepdims=True))
    return np.clip(hair, 0, 1), way, shade, colour
