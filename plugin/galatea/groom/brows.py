"""Eyebrows as single hairs that grow out of the surface: their outline and density are the painted brow's, read in the front portrait; a hair never starts nearer to another than `gap`.

Along the brow the hairs turn as they do on a face: up at the inner end, then along it, and down a little towards the tail.
"""
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

import eyes

from painted import look, through
from surface import normals, smooth, unit

STEPS = 10


def painted(im, outline, tone):
    """0..1 in the picture: how much of the brow is painted there; hair is what is darker than the skin round the brow"""
    L = cv2.GaussianBlur(eyes.lab(im)[..., 0], (0, 0), 1.)
    zone = np.zeros(L.shape, "u1")
    cv2.fillPoly(zone, [np.round(outline).astype("i4")], 1)
    wide = cv2.dilate(zone, np.ones((13, 13), "u1"))
    ring = (cv2.dilate(wide, np.ones((23, 23), "u1")) > 0) & (wide == 0)
    skin, hair = np.percentile(L[ring], 60), np.percentile(L[zone > 0], 12)
    share = np.clip((skin - 3 - L) / max(skin - 3 - hair, 4), 0, 1)
    return cv2.GaussianBlur((share * wide).astype("f4"), (0, 0), 1.6), zone


def middle(share, side):
    """the brow's middle line in the picture, from the inner end to the tail"""
    cols = np.flatnonzero(share.sum(0) > 1.5)
    x = np.arange(cols[0], cols[-1] + 1)
    s = share[:, x] + 1e-6
    y = gaussian_filter1d((s * np.arange(len(share))[:, None]).sum(0) / s.sum(0), 9)
    return (x, y) if side > 0 else (x[::-1], y[::-1])


def brows(v, f, im, cam, outlines, tone, rng, W=None):
    """v, f: the surface in mm; cam: the front camera; outlines: the traced brows of the front picture -> places, half thickness, tone (as strands.hair), the brows' colour (linear), and the colour of every hair: mostly the darkest that is painted, white ones where white ones are painted"""
    W = dict(dict(count=780, gap=.24, long=[3.4, 7.2], thick=.09, dense=1.), **(W or {}))
    out, colour, tones = [], [], []
    look3 = eyes.lab(im)
    n = normals(v, f)
    xy, _ = through(cam, v * .001)
    lines = {(1 if np.mean(np.asarray(o)[:, 0]) > cam[4] else -1): np.asarray(o, float) for o in outlines if len(o) >= 5}
    for side in (1, -1):
        if side not in lines and -side not in lines:
            continue
        own = side if side in lines else -side  # a brow hidden by hair is the other one's mirror picture
        share, zone = painted(im, lines[own], tone)
        c = im[share > .7] if (share > .7).sum() > 50 else im[zone > 0]
        light = c.astype(float).sum(1)
        mx, my = middle(share, own)
        inside = look3[zone > 0]
        chroma = np.hypot(inside[:, 1], inside[:, 2]) / np.maximum(inside[:, 0], 8)
        rich = np.hypot(look3[..., 1], look3[..., 2]) / np.maximum(look3[..., 0], 8)
        around = (cv2.dilate(zone, np.ones((41, 41), "u1")) > 0) & (cv2.dilate(zone, np.ones((15, 15), "u1")) == 0)
        pale = im[zone > 0][(chroma < .45 * np.median(rich[around])) & (inside[:, 0] > .75 * np.median(look3[around][:, 0]))]
        white = min(.45, 5. * len(pale) / len(inside)) if len(pale) > 60 else 0.
        full = np.ptp(c.astype(float), axis=1) / np.maximum(c.max(1), 1)  # of red or fair brows the hairs are the colourful places, and the dark ones without colour are shade
        darkest = c[(light <= np.percentile(light, 30)) & (full >= np.percentile(full, 50))] if np.median(full) > .5 else c[light <= np.percentile(light, 5)]
        colour.append((darkest if np.median(full) > .5 else c[light <= np.percentile(light, 14)]).mean(0))  # the hairs themselves; the rest is skin that shows between them
        where = v * [side * own, 1, 1]
        uv = xy if side == own else through(cam, where * .001)[0]
        near = (v[:, 1] > 4) & (v[:, 1] < 48) & (v[:, 2] > -60) & (n[:, 2] > .12) & (v[:, 0] * side > 1)
        keep = near[f].all(1)
        g = f[keep]
        t = v[g]
        area = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
        dark = np.clip(look(share, uv[g].mean(1))[:, 0], 0, 1)
        w = area * smooth(.10, .55, dark) * W["dense"]
        if w.sum() <= 0:
            raise ValueError("the brow of the front picture does not lie on this surface")
        k = rng.choice(len(g), 60 * W["count"], p=w / w.sum())
        b = rng.dirichlet([1, 1, 1], len(k))
        p = (t[k] * b[..., None]).sum(1)
        m = unit((n[g[k]] * b[..., None]).sum(1))
        tree, free, take = cKDTree(p), np.ones(len(p), bool), []
        for i in range(len(p)):
            if free[i]:
                take.append(i)
                free[tree.query_ball_point(p[i], W["gap"])] = False
                if len(take) >= W["count"]:
                    break
        p, m = p[take], m[take]
        q = through(cam, p * [side * own, 1, 1] * .001)[0]
        a = np.clip((q[:, 0] - mx[0]) / (mx[-1] - mx[0]), 0, 1)  # 0 at the nose, 1 at the tail
        order = np.argsort(mx)
        yy = np.interp(q[:, 0], mx[order], my[order])
        slope = np.interp(q[:, 0], mx[order], np.gradient(my[order], mx[order])) * own  # down along the brow is positive
        up = (yy - q[:, 1]) / 14  # how far above the middle line a hair stands
        angle = -np.arctan(slope) + np.interp(a, [0, .10, .28, .6, 1], [1.15, .85, .42, .20, .05]) - .38 * np.clip(up, -1, 1) * np.interp(a, [0, .2, .5, 1], [.2, .6, 1, .7]) + rng.normal(0, .10, len(p))
        d = lambda z: unit((lambda e: e - m * (e * m).sum(1, keepdims=True))(np.cos(z)[:, None] * [side, 0, 0] + np.sin(z)[:, None] * [0, 1., 0]))
        d0, d1 = d(angle), d(angle * .45 - .10)  # it bends into the brow's own line
        size = np.interp(a, [0, .15, .6, 1], [W["long"][0] * 1.25, W["long"][1], W["long"][1] * .85, W["long"][0]]) * rng.uniform(.65, 1.05, len(p))
        s = np.linspace(0, 1, STEPS)[None, :, None]
        line = p[:, None] + size[:, None, None] * (d0[:, None] * (s - .5 * s ** 2) + d1[:, None] * .5 * s ** 2)
        line += m[:, None] * (.42 * np.sin(np.pi * s ** .8) + .16 * s - .15 * np.exp(-12 * s)) * rng.uniform(.6, 1.2, (len(p), 1, 1))
        flat = line.reshape(-1, 3)  # over the curve of the brow, never through it
        _, i = cKDTree(v[near]).query(flat)
        deep = ((flat - v[near][i]) * n[near][i]).sum(1)
        need = (np.linspace(-.15, .10, STEPS)[None] * np.ones((len(p), 1))).ravel()
        flat += n[near][i] * np.maximum(need - deep, 0)[:, None]
        thick = W["thick"] / 2 * rng.uniform(.7, 1.15, (len(p), 1)) * (1 - .9 * s[..., 0] ** 2.5) * np.interp(a, [0, .1, .8, 1], [.7, 1, 1, .7])[:, None]
        tone_ = darkest[rng.integers(0, len(darkest), len(p))].astype(float) * .85
        if white:
            of = rng.random(len(p)) < white
            tone_[of] = pale[rng.integers(0, len(pale), of.sum())]
        tones.append((tone_ / 255.) ** 2.2)
        out.append((flat.reshape(-1, STEPS, 3), thick, np.clip(rng.normal(.5, .18, len(p)), 0, 1)))
    if not out:
        raise ValueError("no brow was traced in the front picture")
    return *(np.concatenate(k) for k in zip(*out)), (np.mean(colour, 0) / 255.) ** 2.2, np.concatenate(tones)
