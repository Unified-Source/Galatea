"""Materials, regions and the small marks. Numpy, scipy and Pillow only; no Blender, no card.

Small relief comes from the accepted paint (darker = deeper) and, where the paint is blank, from a swatch. Its depth
belongs to the MATERIAL (materials.json) and has a hard limit; nothing here can go past it.
The swatches are sampled so that nothing repeats: every hexagon cuts its own piece.
"""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as nd

HOME = Path(__file__).resolve().parent
LUM = np.array([.299, .587, .114], np.float32)
MATERIALS = {
    k: v
    for k, v in json.loads((HOME / "materials.json").read_text(encoding="utf-8")).items() if k != "comment"
}
CONTRAST = .12  # a paint difference this large (0 to 1) gives three quarters of the depth; faint paint gives faint relief
FINE_MM, WIDE_MM = 1.5, 6.0


def lum(a):
    return a @ LUM


def check_recipe(r):
    """a recipe is {"material": NAME, "regions": [{"material": NAME, "box": [[x,y,z],[x,y,z]], "light": [lo,hi],
    "saturation": [lo,hi], "red_minus_blue": [lo,hi], "green_over_red": [lo,hi], "metal": [lo,hi], "paint": "keep"|"library"}]}; box in metres, the
    model as glTF has it (Y up, +Z front); metal is what the paint run itself called metal, 0 to 1. "colour_times": [r,g,b] on a material holds the PICTURE's
    colour when leather or cloth loses a false metal shine: measured in the engine's light, never guessed. The first region that fits a point wins, else the main material."""
    bad = []
    for k, part in [("main", r)] + [("region %d" % i, q) for i, q in enumerate(r.get("regions", []), 1)]:
        if part.get("material") not in MATERIALS:
            bad.append("%s: unknown material %r, known: %s" % (k, part.get("material"), ", ".join(MATERIALS)))
        if part.get("paint", "keep") not in ("keep", "library"):
            bad.append("%s: paint is keep or library" % k)
        if part.get("paint") == "library" and part.get(
                "material") in MATERIALS and not MATERIALS[part["material"]]["library"]:
            bad.append("%s: %s has no library picture" % (k, part["material"]))
        extra = set(part) - {
            "material", "paint", "box", "light", "saturation", "red_minus_blue", "green_over_red", "metal",
            "regions", "kind", "note", "triangles", "id", "colour_times"
        }
        times = part.get("colour_times", [1, 1, 1])
        if len(times) != 3 or min(times) < .6 or max(times) > 1.4:
            bad.append("%s: colour_times is three numbers from .6 to 1.4 (red, green, blue)" % k)
        if extra:
            bad.append("%s: not understood: %s" % (k, ", ".join(sorted(extra))))
        if k != "main" and not set(
                part) & {"box", "light", "saturation", "red_minus_blue", "green_over_red", "metal"}:
            bad.append("%s: says nothing about where it is" % k)
    if bad:
        raise ValueError("RECIPE: " + "; ".join(bad))
    return r


def where(recipe, on, pos_mm, colour, metal):
    """the number of the material part each place belongs to, one by one; the arrays may be a picture or a list of points"""
    parts = [recipe] + list(recipe.get("regions", []))
    out = np.where(on, 0, -1).astype(np.int16)
    free = on.copy()
    hi, lo = colour.max(-1), colour.min(-1)
    # judged on a slightly calmed colour, so that one dark fleck does not become another material
    signal = {
        "light": lum(colour),
        "saturation": (hi - lo) / np.maximum(hi, 1),
        "red_minus_blue": colour[..., 0] - colour[..., 2],
        "green_over_red": colour[..., 1] / np.maximum(colour[..., 0], 1),
        "metal": metal
    }
    for i, r in enumerate(parts[1:], 1):
        m = free.copy()
        if "box" in r:
            a, b = np.array(r["box"], np.float32) * 1000
            m &= ((pos_mm >= a) & (pos_mm <= b)).all(-1)
        for k in signal:
            if k in r:
                m &= (signal[k] >= r[k][0]) & (signal[k] <= r[k][1])
        out[m] = i
        free &= ~m
    return out, parts


def regions(recipe, pos_mm, colour, label, px_mm, metal):
    """per pixel the number of its material part (0 main, 1.. regions, -1 nothing there)"""
    on = label > 0
    out, parts = where(recipe, on, pos_mm, colour, metal)
    # a material does not come in flecks: every pixel follows the majority of its neighbourhood, some 5 mm wide, inside its own
    # piece of the layout (the neighbour in the picture may be another place on the thing: patchy buckles)
    if len(parts) > 1:
        votes = np.stack([
            island_blur((out == i).astype(np.float32), label, (max(1., 1.5 * px_mm), ))[0]
            for i in range(len(parts))
        ])
        out = np.where(on, votes.argmax(0), -1).astype(np.int16)
    # a buckle's rim lies in its own shade and fails the colour's test: metal goes on for 2.5 mm where the paint run says metal too
    for i, r in enumerate(parts[1:], 1):
        if MATERIALS[r["material"]]["metal"] and "metal" in r and (out == i).any():
            may = on & (metal >= r["metal"][0]) & (out == 0)
            grown = out == i
            for _ in range(max(1, int(round(2.5 * px_mm)))):
                step = grown.copy()
                step[1:] |= grown[:-1] & (label[1:] == label[:-1])
                step[:-1] |= grown[1:] & (label[1:] == label[:-1])
                step[:, 1:] |= grown[:, :-1] & (label[:, 1:] == label[:, :-1])
                step[:, :-1] |= grown[:, 1:] & (label[:, 1:] == label[:, :-1])
                grown |= step & may
            out[grown] = i
    return out, parts


def island_blur(x, label, sigmas):
    """gaussian means that never cross from one piece of the layout into its neighbour"""
    out = [x.copy() for _ in sigmas]
    pad = int(3 * max(sigmas)) + 2
    for k, box in enumerate(nd.find_objects(label), 1):
        if box is None:
            continue
        m = label[box] == k
        m = np.pad(m, pad).astype(np.float32)
        v = np.pad(x[box], pad) * m
        inside = m[pad:-pad, pad:-pad] > 0
        for o, s in zip(out, sigmas):
            a, b = nd.gaussian_filter(v, s, truncate=3), nd.gaussian_filter(m, s, truncate=3)
            o[box][inside] = (a / np.maximum(b, 1e-5))[pad:-pad, pad:-pad][inside]
    return out


def broad_colour(col, label, px_mm, mm=9, keep=.10):
    """the colour without its drawn grain, but with the drawn borders (a honed edge, a band) left sharp: a guided filter.
    keep: brightness steps (0 to 1) clearly larger than this stay"""
    s = (max(3., mm * px_mm), )
    g = lum(col) / 255
    mean = lambda a: island_blur(a, label, s)[0]
    m = mean(g)
    var = np.maximum(mean(g * g) - m * m, 0)
    out = []
    for c in range(3):
        v = col[..., c] / 255
        mv = mean(v)
        a = (mean(g * v) - m * mv) / (var + keep * keep)
        b = mv - a * m
        out.append(mean(a) * g + mean(b))
    return np.dstack(out).astype(np.float32) * 255


def noise3(p, mm, seed, oct=3, gain=.55):
    """soft noise in space, so it runs over the cuts of the layout; p in mm; spread about one"""
    rng = np.random.default_rng(seed)
    t, amp, tot = 0, 1., 0
    for o in range(oct):
        g = rng.standard_normal((40, 40, 40)).astype(np.float32)
        q = (p / (mm * .5**o) + rng.uniform(0, 40, 3)) % 40
        t = t + amp * nd.map_coordinates(g, [q[:, 0], q[:, 1], q[:, 2]], order=1, mode="grid-wrap")
        tot += amp * amp * .35
        amp *= gain
    return (t / np.sqrt(tot)).astype(np.float32)


@lru_cache(None)
def swatch(name):
    a = np.asarray(Image.open(HOME / "swatches" / (name + ".png")), np.float32) - 128
    return (a - a.mean()) / a.std()


def library(name, x, y, seed, px_mm, cell=70):
    """the library picture (4 px per mm) laid over a surface; x, y in mm along the layout"""
    sw = swatch(name)
    blur = max(0, 4 / px_mm * .45 - .3)
    if blur > .3:
        sw = nd.gaussian_filter(sw, blur, mode="reflect")
    turn = name != "wool"  # cloth has a direction, hide and metal have none
    H, W = sw.shape
    a, b = x / cell + y / cell / np.sqrt(3), 2 * y / cell / np.sqrt(3)
    ia, ib = np.floor(a), np.floor(b)
    fa, fb = a - ia, b - ib
    up = fa + fb > 1
    out, n2 = 0, 0
    for k in range(3):
        da, db, w = [(np.where(up, 1, 0), np.where(up, 1, 0), np.where(up, fa + fb - 1, 1 - fa - fb)),
                     (np.where(up, 0, 1), np.where(up, 1, 0), np.where(up, 1 - fa, fa)),
                     (np.where(up, 1, 0), np.where(up, 0, 1), np.where(up, 1 - fb, fb))][k]
        ca, cb = ia + da, ib + db
        w = np.clip(w, 0, 1)**5
        h = ca * 127.1 + cb * 311.7 + seed * 74.7
        r = lambda s: np.modf(np.abs(np.sin(h * s) * 43758.5453))[0]
        dx, dy = (x - (ca - cb / 2) * cell) * 4, (y - cb * cell * np.sqrt(3) / 2) * 4
        if turn:
            t = r(1.13) * 2 * np.pi
            c, s = np.cos(t), np.sin(t)
        else:
            c = np.where(r(1.13) > .5, 1., -1.)
            s = 0 * c
        R = cell * 4 * .62
        mx, my = W / 2 + (r(1.71) - .5) * max(W - 2 * R, 20), H / 2 + (r(2.37) - .5) * max(H - 2 * R, 20)
        v = nd.map_coordinates(sw, [s * dx + c * dy + my, c * dx - s * dy + mx], order=1, mode="mirror")
        out, n2 = out + w * v, n2 + w * w
    return (out / np.sqrt(np.maximum(n2, 1e-9))).astype(np.float32)


def marks(L, label, px_mm, lib, wave, lib_share):
    """the small marks without a depth yet, -1 to 1: the paint's lines and patches, and the library where it was used"""
    b1, b2 = island_blur(L, label, (FINE_MM * px_mm, WIDE_MM * px_mm))
    paint = .35 * np.tanh((L - b1) / CONTRAST) + .65 * np.tanh((b1 - b2) / CONTRAST)
    return (1 - .6 * lib_share) * paint + .6 * lib_share * (.5 * np.tanh(lib / 1.5) +
                                                            .5 * np.tanh(wave / 1.5))


def height(raw, part, depths, most_gain=3.):
    """marks in mm. Every part uses the depth it was given (lowest to highest, 99 per cent of the pixels) and no pixel goes
    past it; faint paint is not blown up more than most_gain times, so a blank surface stays honest"""
    H = np.zeros_like(raw)
    for i, deep in enumerate(depths):
        m = part == i
        if m.any():
            v = raw[m]
            v = v - np.median(v)
            used = float(np.subtract(*np.percentile(v, (99.5, .5))))
            H[m] = np.clip(v * min(most_gain, 2 / max(used, 1e-4)), -1, 1) * deep / 2
    return H


def slopes(H, label, px_mm):
    """rise per mm to the right and downwards in the picture, never across a cut"""
    gx, gy = np.zeros_like(H), np.zeros_like(H)
    same = (label[:, 1:] == label[:, :-1]) & (label[:, 1:] > 0)
    d = np.where(same, H[:, 1:] - H[:, :-1], 0) * px_mm / 2
    gx[:, 1:] += d
    gx[:, :-1] += d
    same = (label[1:] == label[:-1]) & (label[1:] > 0)
    d = np.where(same, H[1:] - H[:-1], 0) * px_mm / 2
    gy[1:] += d
    gy[:-1] += d
    return gx, gy


def add_relief(base, gx, gy):
    """small relief on top of the carried form (reoriented normals); green up, as glTF and Godot want it"""
    d = np.dstack([-gx, gy, np.ones_like(gx)])
    d /= np.linalg.norm(d, axis=2, keepdims=True)
    t = base + np.array([0, 0, 1], np.float32)
    u = d * np.array([-1, -1, 1], np.float32)
    r = t * (t * u).sum(2, keepdims=True) / np.maximum(t[..., 2:3], 1e-3) - u
    return r / np.maximum(np.linalg.norm(r, axis=2, keepdims=True), 1e-6)
