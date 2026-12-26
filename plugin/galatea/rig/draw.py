"""Pictures of the model without a graphics card: the plan with a grid for reading the joints, and poses."""
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from bones import END, NAMES


def letters(px):
    try:
        return ImageFont.load_default(px)
    except TypeError:
        return ImageFont.load_default()


def view(P, F, C, high=720, yaw=0., title="", wide=None, N=360000, span=None, tint=None):
    """the painted model from the side `yaw`, degrees; span: how many metres of height the picture shows"""
    span = span or P[:, 1].max() * 1.06
    S = (high - 60) / span
    c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
    Q = np.c_[P[:, 0] * c - P[:, 2] * s, P[:, 1], P[:, 0] * s + P[:, 2] * c]
    wide = wide or int(np.ptp(Q[:, 0]) * S + 90)
    A, rng = Q[F], np.random.default_rng(1)
    nn = np.cross(A[:, 1] - A[:, 0], A[:, 2] - A[:, 0])
    ar = np.linalg.norm(nn, axis=1)
    nn /= ar[:, None] + 1e-12
    t = rng.choice(len(F), N, p=ar / ar.sum())
    r = rng.random((N, 2))
    r = np.where(r.sum(1)[:, None] > 1, 1 - r, r)
    b = np.c_[1 - r.sum(1), r]
    q, col = (A[t] * b[..., None]).sum(1), ((C if tint is None else tint)[F[t]] * b[..., None]).sum(1)
    light = .5 + .7 * np.clip(nn[t] @ np.array([.3, .5, .81]), 0, 1)
    im = np.full((high, wide, 3), [46, 50, 58], np.uint8)
    x, y = (q[:, 0] * S + wide / 2).astype(int), (high - 34 - q[:, 1] * S).astype(int)
    ok = (x >= 0) & (x < wide - 1) & (y >= 1) & (y < high)
    o = np.argsort(q[:, 2])
    o = o[ok[o]]
    v = np.clip(col[o] * light[o][:, None] * 1.35, 0, 255)
    d = np.array([(0, 0), (1, 0), (0, -1)])  # each point covers three places; all of them together from the back to the front, or what lies behind shines through
    im[(y[o][:, None] + d[:, 1]).ravel(), (x[o][:, None] + d[:, 0]).ravel()] = np.repeat(v, 3, axis=0)
    I = Image.fromarray(im)
    ImageDraw.Draw(I).text((8, 6), title, fill="white", font=letters(16))
    return I


def plan(P, F, C, J):
    """front, left side, back and right side with a grid in metres, the joints and their names on them"""
    H, high = P[:, 1].max(), 1500
    S = (high - 60) / (H * 1.06)
    step = min((.05, .1, .2, .5, 1., 2., 5.), key=lambda s: abs(H / s - 18))
    out = []
    for yaw, title, ax, sg, keep in ((0, "front (its own left is on the right)", 0, 1, "LR"), (90, "its left side", 2, -1, "L"), (180, "back", 0, -1, "LR"), (-90, "its right side", 2, 1, "R")):
        half = np.abs(P[:, ax]).max() + .06 * H
        w = int(2 * half * S)
        I = view(P, F, C, high, yaw, title, w, 1300000)
        d, f = ImageDraw.Draw(I), letters(15)
        for i in range(int(H / step) + 2):
            y = high - 34 - i * step * S
            d.line((0, y, w, y), fill=(110, 125, 140))
            d.text((3, y - 17), f"y {i * step:.2f}", fill=(255, 255, 130), font=f)
        for i in range(-int(half / step), int(half / step) + 1):
            x = w / 2 + i * step * S
            d.line((x, 0, x, high), fill=(110, 125, 140) if i else (190, 200, 90))
            d.text((x + 3, high - 20), f"{'xz'[ax == 2]} {i * step * sg:.2f}", fill=(255, 255, 130), font=f)
        at = lambda k: (w / 2 + J[k][ax] * sg * S, high - 34 - J[k][1] * S)
        for k in NAMES:
            if k[-2:] in (".L", ".R") and k[-1] not in keep:
                continue
            a, b = at(k), at(END[k])
            d.line((a, b), fill=(0, 230, 255), width=3)
            d.ellipse((a[0] - 5, a[1] - 5, a[0] + 5, a[1] + 5), fill=(255, 70, 70))
            if title[0] != "b":
                d.text((a[0] + 8, a[1] - 8), k, fill="white", font=f, stroke_width=2, stroke_fill="black")
        out.append(I)
    return row(out)


def row(L, cols=None):
    cols = cols or len(L)
    w, h = max(i.width for i in L), max(i.height for i in L)
    if len(L) <= cols:
        o = Image.new("RGB", (sum(i.width for i in L) + 6 * (len(L) - 1), h), (20, 20, 24))
        x = 0
        for i in L:
            o.paste(i, (x, 0))
            x += i.width + 6
        return o
    o = Image.new("RGB", ((w + 6) * cols, (h + 6) * ((len(L) + cols - 1) // cols)), (20, 20, 24))
    for n, i in enumerate(L):
        o.paste(i, (n % cols * (w + 6), n // cols * (h + 6)))
    return o
