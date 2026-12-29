"""How far the hair stands off the head, from the outlines of the portraits: the skin of the head is pushed out until it fills the painted hair in all three pictures. The strands grow on that surface.
Where there is a sculpt of the head, its waves and locks come from there: the outlines say how much hair there is, the sculpt what form it has, on the back of the head too, which no portrait shows.

    grown(P, F, hair, own, around, seen, cams, tone, comb, sculpt=(v, f)) -> the surface (the head's own triangles), hair, way and shade on it, thickness in mm, and how far the sculpt's hair has to be pulled
    shell(...) -> the same with the locks of the sculpt, for the strands to grow on
"""
import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree

import painted
from surface import even, normals, relax, smooth, spread, unit

SHEEN = .05  # linear light
STEEP = .8  # mm the hair rises on each mm from its edge
DEEP = 2.5  # mm: no groove between two locks is deeper
LOW, MOST = -158., 75.  # mm: the pictures end there; nothing stands off further


def outwards(P):
    """the direction hair fills up in: from the middle of the skull, and level below the ears, so the ways never cross"""
    c = np.stack([np.zeros(len(P)), np.minimum(P[:, 1], 25.), np.full(len(P), -88.)], 1)
    return unit(P - c)


def rays(p):
    """every point as a place on its way out of the head (one way has one place, however far out a point lies on it), how far out it lies, and where the way begins"""
    c = np.stack([np.zeros(len(p)), np.minimum(p[:, 1], 25.), np.full(len(p), -88.)], 1)
    r = np.linalg.norm(p - c, axis=1)
    d = (p - c) / np.maximum(r, 1e-6)[:, None]
    return np.c_[d * 95, np.minimum(p[:, 1] - 25., 0)], r, c, d


def sculpted(P, v, most=1.2):
    """how far the sculpt's outermost surface lies beyond each point of the head, along `outwards`, mm, and whether it has one there"""
    v = v[(v[:, 1] > LOW - 5)]
    (a, ra), (b, rb) = rays(v)[:2], rays(P)[:2]
    d, i = cKDTree(a).query(b, k=24, distance_upper_bound=most)
    known = np.isfinite(d)
    r = np.where(known, np.r_[ra, 0.][np.minimum(i, len(ra))], -1.)
    q = np.sort(r, 1)
    top = np.where(q[:, -1] - q[:, -3] > 4, q[:, -3], q[:, -1])[:, None]  # one stray point is no hair
    w = np.exp(-(np.where(known, d, 9) / .5) ** 2) * (np.abs(r - top) < 2)  # only the outermost layer, and its middle, or the grooves would fill up
    far = (r * w).sum(1) / np.maximum(w.sum(1), 1e-12)
    return far - rb, known.any(1) & (w.sum(1) > 1e-9)


def finer(P, F, on):
    """the triangles whose corners are all `on`, each cut in four -> triangles, and the matrix that takes values at P to values at the new points"""
    g = F[on[F].all(1)]
    used, g = np.unique(g, return_inverse=True)
    g = g.reshape(-1, 3)
    e, k = np.unique(np.sort(np.concatenate([g[:, [0, 1]], g[:, [1, 2]], g[:, [2, 0]]]), 1), axis=0, return_inverse=True)
    x, y, z = (len(used) + k.ravel()).reshape(3, -1)
    f = np.concatenate([np.c_[g[:, 0], x, z], np.c_[g[:, 1], y, x], np.c_[g[:, 2], z, y], np.c_[x, y, z]])
    n, m = len(used), len(e)
    M = coo_matrix((np.r_[np.ones(n), np.full(2 * m, .5)], (np.r_[np.arange(n), n + np.arange(m), n + np.arange(m)], np.r_[used, used[e[:, 0]], used[e[:, 1]]])), shape=(n + m, len(P)))
    return f, M.tocsr()


def shell(P, F, v, off, rise, much, edge, run):
    """The hair with the locks of the sculpt: the scalp's net has a point every 2 mm and cannot carry a lock 3 mm wide, so it is made finer, and only the height of the sculpt's hair is read there. The sculpt's own triangles are not used: they are a thin sheet with holes.
    off: how much further out (mm) the painted hair lies than the sculpted, rise: how far the hair stands off the scalp, much: 0..1 hair, edge: mm from where the hair begins, run: the way the hair is painted, all at the head's points P
    -> points, triangles, the matrix that takes values at P there, how high each lies over what is round it (mm; the grooves between the locks are below 0), and the way the hair runs"""
    g, M = finer(P, F, much > .3)
    base, plain, rim = M @ P, M @ rise, M @ edge
    out = outwards(base)
    s, there = sculpted(base, v.astype(float))
    more = s + M @ off - plain
    there &= np.abs(more) < 8  # further off it is another head, not another lock
    wide = even(base, np.where(there, more, 0), 9.) / np.maximum(even(base, 1. * there, 9.), .05)
    more = np.where(there, np.clip(more - wide, -DEEP, 4), 0)  # its locks only: the portraits say how much hair there is
    more = more * smooth(.55, .97, even(base, 1. * there, 9.))  # and they run out where he has none
    high = plain + more * smooth(1.5, 8, rim)  # at the hairline it lies down on the scalp
    for _ in range(3):
        mean = relax(g, high, 2)
        high = np.where(np.abs(high - mean) > 1.2, mean, high)  # single peaks and pits
    high = np.maximum(high, 1.8 * smooth(3, 10, rim))  # never below the scalp
    q = base + out * high[:, None]
    over = lambda q: ((q - even(q, q, 5.)) * normals(q, g)).sum(1)
    way = unit(M @ run)
    for _ in range(2):
        side, clear = locks(q, g, over(q), 2.5)
        same = (side * way).sum(1)
        clear = .85 * clear * smooth(.45, .85, np.abs(same))  # a groove across the painted hair is the sculptor's noise
        way = relax(g, unit(way * (1 - clear)[:, None] + side * (np.where(same < 0, -1., 1.) * clear)[:, None]), 6)
        way = unit(way - (n := normals(q, g)) * (way * n).sum(1, keepdims=True))
        q = combed(q, g, way)
    return q, g, M, over(q), way


def combed(q, g, way, long=5., rounds=40):
    """the surface evened out along the hairs only, over about `long` mm: a lock keeps its edges, and lumps across it go"""
    e = np.unique(np.sort(np.concatenate([g[:, [0, 1]], g[:, [1, 2]], g[:, [2, 0]]]), 1), axis=0)
    d = q[e[:, 1]] - q[e[:, 0]]
    size = np.maximum(np.linalg.norm(d, axis=1), 1e-6)
    a, b = (np.abs((d * way[e[:, k]]).sum(1) / size) ** 12 + 1e-5 for k in (0, 1))
    W = coo_matrix((np.r_[a, b], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(len(q), len(q))).tocsr()
    W = W.multiply(1 / np.maximum(np.asarray(W.sum(1)), 1e-9)).tocsr()
    rounds = int(np.clip((long / np.median(size)) ** 2 / 1.5, 4, rounds * 3))
    out = np.unique(np.sort(np.concatenate([g[:, [0, 1]], g[:, [1, 2]], g[:, [2, 0]]]), 1), axis=0, return_counts=True)
    rim = np.zeros(len(q), bool)
    rim[out[0][out[1] == 1]] = True
    n = normals(q, g)
    for _ in range(rounds):
        step = .6 * (W @ q - q)
        q = q + np.where(rim[:, None], 0, n * (step * n).sum(1, keepdims=True))
    return q


def locks(P, F, high, wide=3.5):
    """the way the locks run: along the grooves of the relief `high` (mm) -> direction (its sign says nothing) and 0..1 how clear it is"""
    n = normals(P, F)
    e1, e2 = P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]
    m = np.cross(e1, e2)
    area = np.maximum((m ** 2).sum(1), 1e-9)[:, None]
    g = (np.cross(m, e2) * -(high[F[:, 1]] - high[F[:, 0]])[:, None] + np.cross(m, e1) * (high[F[:, 2]] - high[F[:, 0]])[:, None]) / area  # the slope on every triangle
    T = np.einsum("ti,tj->tij", g, g).reshape(-1, 9)
    at = np.stack([np.bincount(F.ravel(), np.repeat(T[:, k], 3), len(P)) for k in range(9)], 1) / np.maximum(np.bincount(F.ravel(), minlength=len(P)), 1)[:, None]
    at = np.stack([even(P, at[:, k], wide) for k in range(9)], 1).reshape(-1, 3, 3)
    big = np.trace(at, axis1=1, axis2=2)
    at = at + np.einsum("ti,tj->tij", n, n) * (big[:, None, None] * 9 + 1e-9)  # the way out of the skin is no way for a lock
    w, q = np.linalg.eigh(at)
    return q[:, :, 0], np.clip((w[:, 1] - w[:, 0]) / np.maximum(w[:, 1] + w[:, 0], 1e-9), 0, 1) * smooth(.0008, .01, big)


def reach(a, share, xy, way, k):
    """from places in a picture along `way` to the edge of the person, mm (negative: back to it), and whether that way runs through hair"""
    d = way / np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-9)
    step = 2.
    t = np.arange(-24 * k, MOST * k, step)
    p = xy[:, None] + t[None, :, None] * d[:, None]
    at = lambda m: cv2.remap(m, p[..., 0].astype("f4"), p[..., 1].astype("f4"), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    on, fur = at(a) > .5, at(share) > .5
    zero = int(np.searchsorted(t, 0))
    inside = on[:, zero]
    out = np.where(on[:, zero:].all(1), len(t) - zero, (~on[:, zero:]).argmax(1))  # the first step outside the person
    back = np.where(on[:, :zero + 1].any(1), on[:, :zero + 1][:, ::-1].argmax(1), zero)  # or back to the last one inside
    end = np.where(inside, zero + out, zero - back).clip(0, len(t) - 1)
    run, row = np.cumsum(fur, 1), np.arange(len(p))
    much = (run[row, end] - run[row, np.minimum(zero, end)]) / np.maximum(end - zero, 1)
    ok = np.where(inside & (end > zero + 2), much > .7, True) & (end < len(t) - 1)
    return t[end] / k, ok & fur[row, np.maximum(end - 3, 0)]


def grown(P, F, hair, own, around, seen, cams, tone, comb, bumps=2.2, rounds=5, part=None, sculpt=None):
    proto, skin, _ = painted.colours(seen, tone, cams)
    skull = spread(P, F, P, 1. * (around < .02), 3.)  # the head as if it had no ears: at an ear's root the skin looks every way
    out, t = outwards(skull), np.zeros(len(P))
    ear = cKDTree(P[around > .5]).query(P)[0] if (around > .5).any() else np.full(len(P), 99.)
    can = smooth(.02, .3, 1 - own) * (P[:, 1] > LOW)
    shares = {name: painted.share_of(im, proto, skin).astype("f4") for name, (im, a) in seen.items()}
    for turn in range(rounds):
        Q = skull + out * t[:, None]
        n = normals(Q, F)
        want, trust = np.zeros(len(P)), np.zeros(len(P))
        for name, (im, a) in seen.items():
            c, R = cams[name], painted.SEE.rot(*cams[name][:3])
            k = c[3] / 1000
            for side in ((1, -1) if name != "front" else (1, )):
                m, o = n * [side, 1, 1], out * [side, 1, 1]
                flat = np.stack([o @ R[0], -(o @ R[1])], 1)
                use = np.flatnonzero((np.abs(m @ R[2]) < .22) & (np.linalg.norm(flat, axis=1) > .5) & (can > .5) & (P[:, 1] > LOW) & ((ear > 18) | (P[:, 2] < -100)))  # beside an ear the outline is the ear's, or that of hair behind it
                xy, _ = painted.through(c, Q[use] * [side * .001, .001, .001])
                far, ok = reach(a, shares[name], xy, flat[use], k)
                step = far / np.linalg.norm(flat[use], axis=1)
                w = ok * (1 - np.abs(m[use] @ R[2]) / .22) + 1e-9
                want[use] += w * (t[use] + step)
                trust[use] += w
        t = spread(P, F, np.clip(want / np.maximum(trust, 1e-9), 0, MOST), np.clip(trust, 0, 1) * (trust > .05), 3.)[:, 0]
        t = even(P, t, 9.) * can
    relief = off = None
    if sculpt is not None:
        s, there = sculpted(skull, sculpt)
        there = there & (can > .5) & (np.abs(s - t) < 25)
        share = even(P, 1. * there, 14.)
        off = even(P, np.where(there, t - s, 0), 14.) / np.maximum(share, .05)  # the outlines hold: where the sculptor made more or less hair than is painted, his form is moved, not bent
        waves = np.where(there, np.clip(s + off - t, -8, 8), 0)
        t = np.maximum(t + even(P, waves, 1.) * smooth(.55, .97, share), 0) * can  # where he has none, the form from the outlines goes on without a step
        relief = t - even(P, t, 7.)
    Q = P + out * (t * smooth(.15, .85, hair))[:, None]  # the first look at where hair is was taken on the bare skull; now again, in its place
    for _ in range(2):
        hair, way, shade, colour = painted.read(Q, F, seen, cams, tone, own, comb, part)
        rise = relax(F, np.minimum(t, STEEP * cKDTree(P[(hair < .4) & (P[:, 2] > -74) & (P[:, 1] > -30)]).query(P)[0]), 8)  # at its edge hair comes out of the skin; it never stands there like a wall. Behind the ears and beside the neck it hangs free
        Q = P + out * rise[:, None]
    if relief is not None:
        side, clear = locks(P, F, relief)
        clear = clear * smooth(.4, .8, hair) * smooth(1., 4., rise)
        side = side * np.where((side * way).sum(1) < 0, -1., 1.)[:, None]
        way = unit(way * (1 - .85 * clear)[:, None] + side * (.85 * clear)[:, None])
        bumps = bumps * .3  # the paint's light tells locks only where nothing else does
    # locks and braids: what is lighter than the hair round it lies higher
    shade = spread(P, F, shade, smooth(.8, .97, hair), 2.)  # in a parting the skin shines through; the hairs beside it have their own colour
    middle = np.median(shade[hair > .9], 0)
    more = np.maximum(shade - middle, 0)
    shade = np.minimum(shade, middle) + more * more ** 2 / (more ** 2 + SHEEN ** 2)  # the shine on black hair is light, not grey hair
    light = np.log(np.maximum(shade.sum(1), 1e-4))
    light = even(Q, light, 1.6) - even(Q, light, 7.)
    rise = rise + bumps * np.tanh(light * 1.6) * smooth(1.5, 6, rise) * smooth(.6, .95, hair)
    rise = np.maximum(rise, 0)
    return P + out * rise[:, None], hair, way, shade, rise, off
