"""Lines in a picture: the cheapest way along a line, evening out, and the jaw where its own shade hides its end."""
import cv2
import numpy as np


def path(cost, stiff):  # the cheapest way along the line (columns: places along, rows: how far off)
    n, m = cost.shape
    D = np.empty_like(cost)
    B = np.zeros((n, m), int)
    D[0] = cost[0]
    k = np.arange(-3, 4)
    pen = stiff * k**2
    for i in range(1, n):
        pad = np.pad(D[i - 1], 3, constant_values=1e9)
        c = np.stack([pad[3 + q:3 + q + m] for q in k]) + pen[:, None]
        j = c.argmin(0)
        B[i] = np.clip(np.arange(m) + k[j], 0, m - 1)
        D[i] = cost[i] + c[j, np.arange(m)]
    o = np.empty(n, int)
    o[-1] = D[-1].argmin()
    for i in range(n - 1, 0, -1):
        o[i - 1] = B[i, o[i]]
    return o


def soft(x, sg):
    return cv2.GaussianBlur(np.asarray(x, "d"), (1, 2 * int(3 * sg) + 1),
                            .01,
                            sigmaY=sg,
                            borderType=cv2.BORDER_REPLICATE).reshape(np.shape(x))


def past_shade(lab, on, rim, c, tone, mouth, way=lambda *a: None, stubble=False, mm=.2245):
    """The jaw in the front picture where its own shade or a grey stubble ends the skin too early. lab: the picture; on: the person against the plain ground; rim: the line read so far; c: the middle it is seen from.
    Down to the corner where the neck begins, the person's own edge against the ground is the jaw's, however dark it is there. From that corner on the neck lies behind the jaw, and its edge is the one sharp fall of light
    that goes on from the corner; soft shading on the cheek is none.  -> the line, and 0..1 where it was found this way"""
    see = lambda m, P: cv2.remap(m, P[..., 0].astype("f"), P[..., 1].astype("f"), 1, borderMode=cv2.BORDER_REPLICATE)
    TL_, g = tone["L"], np.arange(-100, 100.1, 1.)
    d = np.c_[np.sin(np.radians(g)), np.cos(np.radians(g))]
    q = rim - c
    an = np.degrees(np.arctan2(q[:, 0], q[:, 1]))
    o = np.argsort(an)
    R0 = np.interp(g, an[o], np.linalg.norm(q, axis=1)[o])
    r = np.arange(0, 520.)
    off = see(on.astype("f"), c + d[:, None] * r[None, :, None]) < .5
    end = np.full(len(g), 999.)
    for i, a in enumerate(off):
        f = np.flatnonzero((np.convolve(a, np.ones(8), "valid") >= 8) & (r[:len(r) - 7] > .6 * R0[i]))
        end[i] = f[0] if len(f) else 999.
    y, at, sure, corner = c[1] + end * d[:, 1], np.zeros(len(g)), np.zeros(len(g)), []
    for side in (-1, 1):
        k = np.flatnonzero((g * side > 25) & (y > mouth - 45) & (end < 900))
        k = k[np.argsort(-g[k] * side)]  # from the ear down
        if len(k) < 4:
            continue
        line = soft(c + end[k][:, None] * d[k], 1.5)
        way_in = np.degrees(np.arctan2(-side * np.gradient(line[:, 0]), np.gradient(line[:, 1])))  # 0: straight down, more: towards the middle. Round a jaw it only grows; where the neck begins it falls back
        most = np.maximum.accumulate(way_in)
        back = np.flatnonzero(way_in < most - 14)
        if not len(back):
            continue
        k = k[:int(np.argmax(way_in[:back[0] + 1])) + 1]
        more = end[k] - R0[k]
        P = c + d[k][:, None] * (R0[k][:, None] + np.clip(more, 2, None)[:, None] * np.linspace(.1, .85, 8)[None])[..., None]
        between = np.median(see(lab, P), 1)  # what lies between the old line and the ground: shaded skin or a stubble, not a lock of hair
        good = (more > -14) & (more < 46) & (((np.abs(between[:, 1] - tone["a"]) < (16 if stubble else 11)) & (between[:, 0] > .35 * TL_)) | (more < 6))
        if len(k) >= 4 and good.mean() > .5:
            at[k[good]], sure[k[good]] = more[good] - 1.5 - (1.5 / mm if stubble else 0), 1.
            corner.append((g[k[-1]], at[k[good]][-1]))
    if not corner:
        return rim, np.zeros(len(rim))
    t = np.arange(-22, 45.)
    i = np.arange(8, len(t) - 8)
    l = cv2.GaussianBlur(see(cv2.GaussianBlur(lab[..., 0], (0, 0), 1.3), c + d[:, None] * (R0[:, None] + t)[..., None]), (1, 9), .01, sigmaY=2.)
    m = lambda lo, hi: np.mean([l[:, i + j] for j in range(lo, hi)], 0)
    fall = np.clip((m(-6, -1) - m(2, 7)) / (.07 * TL_), -1, 1.4) - (t[i] / 30)**2
    cost = -fall
    for a, much in corner:
        near = np.abs(g - a) <= 2
        cost[near] = ((t[i] - much) / 3)**2
    k = np.flatnonzero(np.abs(g) <= max(abs(a) for a, _ in corner))
    j = path(cost[k], .03)
    fresh = sure[k] == 0
    side = np.array([any(a * x > 0 for a, _ in corner) for x in g[k]])  # only on a side where the corner was seen
    w = np.clip((fall[k, j] - .2) / .4, 0, 1) * np.clip((np.abs(g[k]) - 14) / 12, 0, 1) * side  # the chin was read well before
    at[k[fresh]], sure[k[fresh]] = t[i][j][fresh], w[fresh]
    for a, _ in corner:  # one line round the corner itself, where the neck's edge begins and none of the two rules is clear
        lost = np.flatnonzero((np.abs(g - a) <= 9) & (sure < .7))
        known = np.flatnonzero((np.abs(g - a) <= 20) & (sure >= .7) & (g * a > 0))
        if len(lost) and len(known) > 4:
            at[lost], sure[lost] = np.interp(g[lost], g[known], at[known]), 1.
    much = soft((at * sure)[:, None], 1.5)[:, 0] / np.maximum(soft(sure[:, None], 1.5)[:, 0], 1e-3)
    sure = soft(sure[:, None], 1.5)[:, 0]
    a, b = np.interp(an, g, much, 0, 0), np.interp(an, g, sure, 0, 0)
    way(a * b * mm)
    return rim + q / np.linalg.norm(q, axis=1)[:, None] * (a * b)[:, None], b
