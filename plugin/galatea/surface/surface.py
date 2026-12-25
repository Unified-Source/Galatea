"""The surface stage: a model that looks flat gets real relief, shade and shine, inside the triangle budget.

    python galatea.py surface ACCEPTED.glb [--fine geometry.npz] --kind prop --material iron

What it does, in order:
  1 bake     the form of the fine shape and the paint of the accepted model onto the game mesh (bake_gear.py, Blender, no graphics card)
  2 mend     pixels the bake missed take the nearest good one of the same piece
  3 marks    small relief out of the paint, as deep as the material may have it (materials.json), a swatch where the paint is blank
  4 shine    roughness from material, worn edges, hollows and paint; metal only where the recipe or the paint says metal
  5 check    flat.py on the written file, limits untouched
It starts at the material's usual depth and goes at most to its limit. If the check still refuses, the verdict is FOR A PERSON.
Writes only below --out; the accepted model is never changed.
"""
import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import numpy as np
from PIL import Image
from scipy import ndimage as nd
from scipy.spatial import cKDTree

import flat
import materials as M
import places
import surface_glb as G

HERE = Path(__file__).resolve().parent
OUT = places.out("surface")
# triangles, colour, relief, shade and shine pictures
KINDS = {
    "one_hand": (8000, 1024, 1024, 512),
    "two_hand": (10000, 2048, 1024, 1024),
    "shield": (10000, 2048, 1024, 1024),
    "focus": (4000, 512, 512, 256),
    "worn": (12000, 2048, 2048, 1024),
    "prop": (10000, 2048, 1024, 1024),
    "figure": (30000, 2048, 2048, 1024),  # gets bones later: one closed skin, no long thin triangles
    "hair": (18000, 2048, 2048, 1024),  # locks: thin, curled, on top of each other
    "keep": (None, None, 2048, 1024),
}
SHADE_FLOOR = .25  # a fold is never painted black: the engine's own light darkens it once more
SMALL_SHARE = .03  # a metal part covering less than this is hardware (buckle, stud, ring) and gets triangles of its own
STEPS = (0., .5, 1.)  # 0 the usual depth, 1 the limit
COLOUR_OFF = .01  # share of the skin whose colour may be far from the accepted one at the same place (good ones .001, a broken blade .044)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))


def save(p, value):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    part = p.with_name(p.name + ".part")
    part.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    part.replace(p)


def right_side(way, face):
    """where the bake met a skin that looks the way the mesh looks there, and not the inside of the other side of a thin cloth.
    way: 0..1 a channel, Blender's axes (Z up); face: a direction a pixel, the file's axes (Y up)"""
    w = way[..., [0, 2, 1]] * (2, 2, -2) + (-1, -1, 1)
    return (w * face).sum(2) > 0


def nearest_good(label, good, pos, px_mm):
    """for every pixel of a piece the index of the pixel to read; far: the good one was more than 2 mm (at least three pixels) away"""
    n, near = len(label), max(2., 3 / px_mm)
    src = np.arange(n * n).reshape(n, n)
    # the outermost pixel of a piece is half outside it and the bake is not to be trusted there (it showed as dotted seams)
    whole = np.pad(label, 1)
    inner = np.logical_and.reduce(
        [whole[1 + y:n + 1 + y, 1 + x:n + 1 + x] == label for y in (-1, 0, 1) for x in (-1, 0, 1)])
    has = np.bincount(label[good & inner], minlength=label.max() + 1) > 0
    good = good & (inner | ~has[label])
    bad = (label > 0) & ~good
    lost = np.zeros_like(bad)
    if bad.any():
        same = {}
        for k, box in enumerate(nd.find_objects(label), 1):
            if box is None or not bad[box][label[box] == k].any():
                continue
            m = label[box] == k
            ok, no = np.argwhere(m & good[box]), np.argwhere(m & bad[box])
            if not len(ok):
                same[k] = True
                continue
            at = np.array([box[0].start, box[1].start])
            hit = ok[cKDTree(ok).query(no)[1]] + at
            no = no + at
            src[tuple(no.T)] = hit[:, 0] * n + hit[:, 1]
            lost[tuple(no.T)] = np.linalg.norm(pos[tuple(no.T)] - pos[tuple(hit.T)], axis=1) > near
        if same:  # a piece with no hit at all: nearest place on the model
            no = np.argwhere(np.isin(label, list(same)))
            ok = np.argwhere(good)
            d, i = cKDTree(pos[good]).query(pos[tuple(no.T)])
            src[tuple(no.T)] = ok[i][:, 0] * n + ok[i][:, 1]
            lost[tuple(no.T)] = d > near
    return src, lost


def bleed(a, label, reach=16):
    """carry the edge of every piece outwards, so that smaller copies of the picture show no seams"""
    d, ij = nd.distance_transform_edt(label == 0, return_indices=True)
    out = a[ij[0], ij[1]]
    far = d > reach
    out[far] = np.median(a[label > 0], axis=0)
    return out


def scaled(a, n):
    """one channel to n by n"""
    if len(a) == n:
        return a.astype(np.float32)
    im = Image.fromarray(np.asarray(a, np.float32), "F")
    return np.asarray(im.resize((n, n), Image.Resampling.BOX if len(a) > n else Image.Resampling.BILINEAR),
                      np.float32)


def rgb(im, n=None):
    im = im.convert("RGB")
    return np.asarray(im if n is None or im.size == (n, n) else im.resize((n, n), Image.Resampling.BOX),
                      np.float32)


def fill_paint(col, label, pos, px, parts, part, seed):
    """the library where the paint is blank, or everywhere on parts whose recipe says so; the mean colour is held"""
    n = len(label)
    on = label > 0
    L = M.lum(col)
    smooth, = M.island_blur(L, label, (max(2., 7 * px), ))
    var, = M.island_blur((L - smooth)**2, label, (max(2., 7 * px), ))
    share = np.where(on, np.clip((4.5 - np.sqrt(np.maximum(var, 0))) / 2.5, 0, 1),
                     0)  # 1: nothing to see there
    ys, xs = np.nonzero(on)
    x, y, k = xs / px + label[on] * 331., ys / px + label[on] * 173., part[on]
    P = pos[on]
    lib, use, new, facts = np.zeros(len(ys), np.float32), share[on].copy(), col[on].copy(), []
    wave = M.noise3(P, 20, seed + 2, 2)  # hammer dents, the slack of hide and cloth
    big, mid = M.noise3(P, 90, seed), M.noise3(P, 32, seed + 1)
    for i, r in enumerate(parts):
        m, mat = k == i, M.MATERIALS[r["material"]]
        if not m.any():
            continue
        if not mat["library"]:
            use[m] = 0
            continue
        lib[m] = M.library(mat["library"], x[m], y[m], seed + i, px)
        l0, base = L[on][m], new[m]
        if r.get("paint"
                 ) == "library":  # the drawn grain is wrong for this material: keep only its broad colour
            use[m] = 1
            calm = M.broad_colour(col, label, px)[on][m]
            base, l0 = calm, M.lum(calm)
        d = use[m] * mat["light"] * (lib[m] + .55 * mid[m] + .55 * big[m])
        c = base * (np.clip(l0 + d, 4, 250) / np.maximum(l0, 4))[:, None]
        c *= new[m].mean(0) / np.maximum(c.mean(0), 1)
        facts.append({
            "material": r["material"],
            "part": i,
            "library": mat["library"],
            "share_filled": round(float(use[m].mean()), 3),
            "colour_moved_p95": round(float(np.percentile(np.abs(c - new[m]).max(1), 95)), 1)
        })
        new[m] = c
    out, (a, b, w) = col.copy(), np.zeros((3, n, n), np.float32)
    out[on], a[on], b[on], w[on] = np.clip(new, 0, 255), lib, use, wave
    return out, a, b, w, facts


def shine(raw_rough, raw_metal, shade, edge, L, label, pos, parts, part, px, seed):
    on = label > 0
    P, k = pos[on], part[on]
    e, = M.island_blur(edge, label, (max(.8, .7 * px), ))
    e = e[on]
    e = np.clip((e - np.median(e)) / max(1e-4, np.subtract(*np.percentile(e, (95, 50)))), -1.5,
                1.5)  # + worn edge, - hollow
    b, = M.island_blur(L, label, (max(1., 3 * px), ))
    dark = np.clip((b - L)[on] / .10, -1, 1)
    wide = M.noise3(P, 45, seed + 7, 3)
    hollow = 1 - shade[on]
    r0, m0 = raw_rough[on], raw_metal[on]
    rough, metal, facts = np.zeros(len(P), np.float32), np.zeros(len(P), np.float32), []
    for i, r in enumerate(parts):
        m = k == i
        if not m.any():
            continue
        mat = M.MATERIALS[r["material"]]
        lo, mid, hi = mat["rough"]
        s = -.55 * np.maximum(e[m], 0) + .25 * np.maximum(-e[m],
                                                          0) + .7 * hollow[m] + .30 * dark[m] + .28 * wide[m]
        own = r0[m]
        spread = float(np.subtract(*np.percentile(own, (95, 5))))
        if spread > .12:  # the paint already says where it is worn: listen to it
            s = .6 * s + 1.1 * (own - np.median(own)) / spread
        rough[m] = np.where(s < 0, mid + np.maximum(s, -1) * (mid - lo), mid + np.minimum(s, 1) * (hi - mid))
        metal[m] = np.maximum(m0[m], .85) if mat["metal"] else 0
        facts.append({
            "material": r["material"],
            "part": i,
            "metal_was": round(float(m0[m].mean()), 2),
            "metal": round(float(metal[m].mean()), 2),
            "rough_was": [round(float(v), 2) for v in np.percentile(own, (5, 50, 95))],
            "rough": [round(float(v), 2) for v in np.percentile(rough[m], (5, 50, 95))]
        })
    a, c = np.ones(label.shape, np.float32), np.zeros(label.shape, np.float32)
    a[on], c[on] = rough, metal
    return a, c, facts


def finished(path, out):
    """flat.py on the written file. Its limits are not changed to make a model pass."""
    r = flat.check(path)
    save(out, r)
    return r


def moved(new, old):
    """how far the new skin is from the accepted one, and how far its colour is (every pixel of both, in place)"""
    def cloud(p, n=60000):
        j, b = G.parse(Path(p).read_bytes())
        x, uv, f = G.mesh(j, b)
        rng = np.random.default_rng(11)
        a = np.linalg.norm(np.cross(x[f[:, 1]] - x[f[:, 0]], x[f[:, 2]] - x[f[:, 0]]), axis=1)
        t = rng.choice(len(f), n, p=a / a.sum())
        w = rng.random((n, 2))
        w[w.sum(1) > 1] = 1 - w[w.sum(1) > 1]
        w = np.c_[1 - w.sum(1), w][..., None]
        at, tx = (x[f[t]] * w).sum(1) * 1000, (uv[f[t]] * w).sum(1)
        c = rgb(G.picture(j, b, G.one(j)[1]["pbrMetallicRoughness"]["baseColorTexture"]))
        h, wd = c.shape[:2]
        nrm = np.cross(x[f[t, 1]] - x[f[t, 0]], x[f[t, 2]] - x[f[t, 0]])
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
        return at, nrm, c[np.floor(tx[:, 1] * h).astype(int) % h, np.floor(tx[:, 0] * wd).astype(int) % wd]

    a, na, ca = cloud(new)
    b, nb, cb = cloud(old)
    # the distance along the skin's own direction; sideways the two clouds of points differ anyway
    way = lambda p, q, n: np.abs(((p - q[(i := cKDTree(q).query(p, workers=1)[1])]) * n[i]).sum(1))
    d, e = way(a, b, nb), way(b, a, na)

    def colour_off(p, q, n, m, c1, c2, k=6):
        """the same small spot on both (same place, same side), its colour averaged: how far apart?"""
        spot = lambda x, y, u, v, c: (c[i := cKDTree(np.c_[y, v * 60]).query(np.c_[x, u * 60], k=k, workers=1)
                                        [1]].mean(1), i[:, 0])
        old, near = spot(p, q, n, m, c2)
        new, _ = spot(p, p, n, n, c1)
        same = (np.linalg.norm(p - q[near], axis=1) < 15) & ((n * m[near]).sum(1) > .5)
        return np.abs(old - new).max(1)[same]

    o = colour_off(b, a, nb, na, cb, ca)
    return {
        "colour_off": [round(float(v), 1) for v in np.percentile(o, (50, 95, 99))],
        "colour_off_share": round(float((o > 40).mean()), 4),
        "new_to_old_mm": [round(float(v), 2) for v in np.percentile(d, (50, 95, 99))],
        "old_to_new_mm": [round(float(v), 2) for v in np.percentile(e, (50, 95, 99))],
        "mean_colour_old": cb.mean(0).round(1).tolist(),
        "mean_colour_new": ca.mean(0).round(1).tolist()
    }


def skin_of(j, b, n):
    """n places on a model's skin: where (mm), which way it looks there, and the colour, roughness and metal"""
    x, uv, f = G.mesh(j, b)
    q = G.one(j)[1]["pbrMetallicRoughness"]
    m = np.cross(x[f[:, 1]] - x[f[:, 0]], x[f[:, 2]] - x[f[:, 0]])
    a = np.linalg.norm(m, axis=1)
    rng = np.random.default_rng(4)
    t = rng.choice(len(f), n, p=a / a.sum())
    w = rng.random((n, 2))
    w[w.sum(1) > 1] = 1 - w[w.sum(1) > 1]
    w = np.c_[1 - w.sum(1), w][..., None]
    tx = (uv[f[t]] * w).sum(1)

    def look(ref):
        c = rgb(G.picture(j, b, ref))
        h, wd = c.shape[:2]
        return c[np.floor(tx[:, 1] * h).astype(int) % h, np.floor(tx[:, 0] * wd).astype(int) % wd]

    ref = q.get("metallicRoughnessTexture")
    o = look(ref) / 255 if ref else np.ones((n, 3), np.float32)
    return (x[f[t]] * w).sum(1) * 1000, m[t] / np.maximum(a[t, None], 1e-20), look(
        q["baseColorTexture"]), o[:, 1] * q.get("roughnessFactor", 1), o[:, 2] * q.get("metallicFactor", 1)


def hardware(j, b, recipe, budget, n=400000):
    """buckles, studs and rings: where they are on the accepted model (metres, Z up) and how many triangles they need. Shared out
    evenly, three buckles would get sixty."""
    x, uv, f = G.mesh(j, b)
    q = G.one(j)[1]["pbrMetallicRoughness"]
    a = np.linalg.norm(np.cross(x[f[:, 1]] - x[f[:, 0]], x[f[:, 2]] - x[f[:, 0]]), axis=1) / 2
    rng = np.random.default_rng(3)
    t = rng.choice(len(f), n, p=a / a.sum())
    w = rng.random((n, 2))
    w[w.sum(1) > 1] = 1 - w[w.sum(1) > 1]
    w = np.c_[1 - w.sum(1), w][..., None]
    at, tx = (x[f[t]] * w).sum(1), (uv[f[t]] * w).sum(1)

    def look(ref):
        c = rgb(G.picture(j, b, ref))
        h, wd = c.shape[:2]
        return c[np.floor(tx[:, 1] * h).astype(int) % h, np.floor(tx[:, 0] * wd).astype(int) % wd]

    ref = q.get("metallicRoughnessTexture")
    metal = (look(ref)[:, 2] / 255 if ref else np.ones(n)) * q.get("metallicFactor", 1)
    k, parts = M.where(recipe, np.ones(n, bool), at * 1000, look(q["baseColorTexture"]), metal)
    small = np.zeros(n, bool)
    for i, r in enumerate(parts[1:], 1):
        if M.MATERIALS[r["material"]]["metal"] and 0 < (k == i).mean() < SMALL_SHARE:
            small |= k == i
    want = int(min(.12 * budget, small.mean() * a.sum() * 1e6 / 7))  # a triangle of some 4 mm
    return at[small][:, [0, 2, 1]] * [1, -1, 1], want


def name_of(accepted, recipe):
    """`make` calls every model painted.glb: there the folder has the name"""
    return recipe.get("id") or (accepted.parent.name if accepted.name == "painted.glb" else accepted.stem)


def may_lie_off(accepted):
    """how far, in mm, a place of the accepted model may lie off the fine shape: 2 mm, and 2 mm a metre for things larger than that"""
    P = G.mesh(*G.parse(Path(accepted).read_bytes()))[0]
    return max(2., 2 * float(np.ptp(P, axis=0).max()))


def surface(accepted,
            fine,
            kind,
            recipe,
            out,
            points=None,
            triangles=None,
            fresh=False,
            far_mm=None,
            was=None):
    t0 = time.time()
    accepted, out = Path(accepted).resolve(), Path(out).resolve()
    M.check_recipe(recipe)
    tri, *sizes = KINDS[kind]
    keep = kind == "keep"
    name = name_of(accepted, recipe)
    out = out / name
    if accepted.is_relative_to(out):
        raise SystemExit("REFUSED: the accepted model lies in the folder this stage writes to: %s" % out)
    j, b = G.parse(accepted.read_bytes())
    _, mat = G.one(j)
    q = mat.get("pbrMetallicRoughness", {})
    if "baseColorTexture" not in q:
        raise SystemExit("REFUSED: %s has no colour picture; it needs paint first" % accepted.name)
    if keep:
        sizes[0] = G.picture(j, b, q["baseColorTexture"]).size[0]
    size = dict(zip(("colour", "normal", "surface"), sizes))
    job = {
        "id": name,
        "accepted": str(accepted),
        "accepted_sha256": sha(accepted),
        "fine": str(Path(fine).resolve()) if fine else None,
        "fine_sha256": sha(fine) if fine else None,
        "mode": "keep" if keep else "light",
        "triangles": triangles or tri,
        "textures": size,
        "points": points or {},
        "out": str(out / "bake"),
        "shade_reach": .12 if keep else .3,
        "far_mm": far_mm or may_lie_off(accepted),
        "was": str(Path(was).resolve()) if was else None,
        "was_sha256": sha(was) if was else None,
        "script": sha(HERE / "bake_gear.py"),
        "apart": sha(HERE / "apart.py")
    }
    if kind == "hair":
        job["hair"], job["padding"] = True, 3
    if kind == "figure":
        job["padding"] = 3  # ragged cloth falls into thousands of pieces; wider margins would eat the picture
        job["even"] = {"python": str(places.python("figures")), "script": sha(HERE / "evenly.py")}
    points_, want = hardware(j, b, recipe, job["triangles"]) if not keep and kind != "figure" else ([], 0)
    if want >= 20:
        job["hardware"] = {"at": [[round(float(v), 4) for v in p] for p in points_[:3000]], "triangles": want}
    done = out / "bake/job.json"
    if fresh or not done.exists() or read(done) != job or not (out / "bake/raw.npz").exists():
        (out / "bake").mkdir(parents=True, exist_ok=True)
        for old in ("job.json", "raw.npz", "low.glb", "bake.json"):
            (out / "bake" / old).unlink(missing_ok=True)
        save(out / "bake/order.json", job)
        with (out / "bake/bake.log").open("w", encoding="utf-8") as log:
            try:
                subprocess.run(places.in_blender(HERE / "bake_gear.py", out / "bake/order.json", threads=1),
                               env=places.quiet_env(CUDA_VISIBLE_DEVICES="-1"),
                               check=True,
                               stdout=log,
                               stderr=subprocess.STDOUT)
            except subprocess.CalledProcessError:
                said = [
                    x.strip()
                    for x in (out /
                              "bake/bake.log").read_text(encoding="utf-8", errors="replace").splitlines()
                    if x.strip()
                ]
                why = [
                    x for x in said if re.match(r"\w*(Error|Exception): ", x) and "script failed" not in x
                ] or said[-4:]
                raise SystemExit("REFUSED, nothing was made: %s (all of it: %s)" %
                                 (why[-1], out / "bake/bake.log"))
        save(done, job)
    raw = {k: v.astype(np.float32) for k, v in np.load(out / "bake/raw.npz").items()}
    baked = read(out / "bake/bake.json")
    if not keep:
        j, b = G.parse((out / "bake/low.glb").read_bytes())
    xyz, uv, f = G.mesh(j, b)
    seed = int(hashlib.sha256(name.encode()).hexdigest()[:6], 16) % 9973

    label, pos, px, lost = {}, {}, {}, {}
    for n in sorted(set(size.values())):
        label[n], pos[n], px[n] = G.spread(xyz, uv, f, n)
    N, S, C = size["normal"], size["surface"], size["colour"]
    n_ = np.cross(xyz[f[:, 1]] - xyz[f[:, 0]], xyz[f[:, 2]] - xyz[f[:, 0]])
    vn = np.stack([np.bincount(f.ravel(), np.repeat(n_[:, k], 3), len(xyz)) for k in range(3)], 1)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-20)
    look = {
        n: G.spread(vn, uv, f, n)[1] / 1000
        for n in sorted(set(size.values()))
    }  # which way the mesh looks at every pixel
    side = {
        k: right_side(raw["way_" + k], look[n])
        for k, n in (("normal", N), ("surface", S), *(() if keep else (("colour", C), ("paint", S))))
    }

    # 2 mend
    form = raw["normal"] * 2 - 1
    good = (label[N] > 0) & (raw["hit_normal"] > .95) & side["normal"] & (form[..., 2] >= .35)
    src, far = nearest_good(label[N], good, pos[N], px[N])
    form = form.reshape(-1, 3)[src]
    form[far] = (0, 0, 1)  # nothing carried there: flat, never a copy from elsewhere
    form /= np.maximum(np.linalg.norm(form, axis=2, keepdims=True), 1e-6)
    lost["relief"] = round(float(far.sum() / max((label[N] > 0).sum(), 1)), 4)
    lost["relief_mended"] = round(float(((label[N] > 0) & ~good).sum() / max((label[N] > 0).sum(), 1)), 4)
    good = (label[S] > 0) & (raw["hit_surface"] > .95) & side["surface"]
    src, far = nearest_good(label[S], good, pos[S], px[S])
    shade, edge = raw["shade"].ravel()[src], raw["edge"].ravel()[src]
    shade[far] = 1
    if keep:
        col = rgb(G.picture(j, b, q["baseColorTexture"]))
        ref = G.picture(j, b, q.get("metallicRoughnessTexture"))
        o = rgb(ref, S) / 255 if ref else np.dstack([np.ones((S, S), np.float32)] * 3) * (0, 1, 0)
        rough, metal = o[..., 1] * q.get("roughnessFactor", 1), o[..., 2] * q.get("metallicFactor", 1)
    else:
        lost["wrong_side"] = round(
            float(((label[C] > 0) & (raw["hit_colour"] > .95) & ~side["colour"]).sum() / max(
                (label[C] > 0).sum(), 1)), 4)
        good = (label[C] > 0) & (raw["hit_colour"] > .95) & side["colour"]
        src, far = nearest_good(label[C], good, pos[C], px[C])
        lost["colour_mended"] = round(float(((label[C] > 0) & ~good).sum() / max((label[C] > 0).sum(), 1)), 4)
        col = raw["colour"].reshape(-1, 3)[src] * 255
        miss = (label[C] > 0) & ~good
        if lost["colour_mended"] > .01:  # not from the neighbour in the picture: from the same place on the accepted model, same side
            at, way, c_, _, _ = skin_of(*G.parse(accepted.read_bytes()), 3000000)
            face = look[C][miss]
            d_, i_ = cKDTree(np.c_[at, way * 12]).query(np.c_[pos[C][miss], face * 12], workers=1)
            here = np.linalg.norm(at[i_] - pos[C][miss], axis=1) < 12
            put = col[miss]
            put[here] = c_[i_[here]]
            col[miss] = put
            lost["colour_mended"] = round(float((~here).sum() / max((label[C] > 0).sum(), 1)), 4)
            lost["colour_from_nearest"] = round(float(here.sum() / max((label[C] > 0).sum(), 1)), 4)
        good = (label[S] > 0) & (raw["hit_paint"] > .95) & side["paint"]
        src, _ = nearest_good(label[S], good, pos[S], px[S])
        rough, metal = raw["rough"].ravel()[src], raw["metal"].ravel()[src]

    def to(a, n, whole=False):
        if len(a) == n:
            return a
        if whole:  # numbers of parts are picked, never mixed
            i = np.minimum(((np.arange(n) + .5) * len(a) / n).astype(int), len(a) - 1)
            return a[np.ix_(i, i)]
        return scaled(a, n)

    # 3 what is it made of; the library where nothing is painted
    calm = np.dstack([nd.median_filter(col[..., c], 5) for c in range(3)])
    part, parts = M.regions(recipe, pos[C], calm, label[C], px[C], to(metal, C))
    parts_facts = [{
        "part": i,
        "material": r["material"],
        "share": round(float((part[part >= 0] == i).mean()), 3)
    } for i, r in enumerate(parts)]
    empty = [p for p in parts_facts if p["share"] == 0]
    if empty:
        raise SystemExit("REFUSED: these regions of the recipe hit nothing: %s" % empty)
    none = np.zeros((C, C), np.float32)
    colour, lib, use, wave, filled = fill_paint(col, label[C], pos[C], px[C], parts, part,
                                                seed) if not keep else (col, none, none, none, [])

    for i, r in enumerate(parts):
        if "colour_times" in r and not keep:
            here = (part == i) & (label[C] > 0)
            colour[here] = 255 * ((colour[here] / 255)**2.2 * r["colour_times"])**(1 / 2.2)
            filled.append({"material": r["material"], "part": i, "colour_times": r["colour_times"]})
    full = bleed(colour, label[C])
    L = to(M.lum(full) / 255, N)
    pn = np.where(label[N] > 0, np.maximum(to(part, N, True), 0), -1)
    ps = np.where(label[S] > 0, np.maximum(to(part, S, True), 0), -1)
    shade = np.clip(shade, 0, 1)
    r_, m_, shine_facts = shine(rough, metal, shade, edge, to(M.lum(full) / 255, S), label[S], pos[S], parts,
                                ps, px[S], seed)
    shade = np.where(shade < 2 * SHADE_FLOOR, SHADE_FLOOR + shade * shade / (4 * SHADE_FLOOR),
                     shade)  # soft, never below the floor
    orm = bleed(np.dstack([shade, r_, m_]), label[S])
    maps = {
        "surface": G.pack(Image.fromarray(np.clip(orm * 255 + .5, 0, 255).astype(np.uint8), "RGB"), "png")
    }
    if not keep:
        maps["colour"] = G.pack(Image.fromarray(np.clip(full + .5, 0, 255).astype(np.uint8), "RGB"), "jpeg")

    # 4 the small marks: the usual depth first, never past the limit
    usual = np.array([M.MATERIALS[r["material"]]["usual_mm"] for r in parts] + [0], np.float32)
    limit = np.array([M.MATERIALS[r["material"]]["limit_mm"] for r in parts] + [0], np.float32)
    raw_marks = M.marks(L, label[N], px[N], to(lib, N), to(wave, N), to(use, N))
    tried, verdict = [], None
    (out / "maps").mkdir(exist_ok=True)
    target = out / (name + ".glb")
    for step in STEPS:
        deep = usual + (limit - usual) * step
        H = M.height(raw_marks, pn, deep[:-1])
        nrm = M.add_relief(form, *M.slopes(H, label[N], px[N]))
        nrm = bleed(np.where((label[N] > 0)[..., None], nrm, (0, 0, 1)), label[N])
        maps["normal"] = G.pack(
            Image.fromarray(np.clip((nrm + 1) * 127.5 + .5, 0, 255).astype(np.uint8), "RGB"), "png")
        target.write_bytes(G.write(j, b, maps, name))
        got = finished(target, out / "check.json")
        row = {
            "depth": "usual" if step == 0 else "limit" if step == 1 else "between",
            "refused": got["refused"],
            "materials": []
        }
        for i, r in enumerate(parts):
            h = H[pn == i]
            if len(h):
                row["materials"].append({
                    "material": r["material"],
                    "allowed_mm": round(float(deep[i]), 2),
                    "limit_mm": round(float(limit[i]), 2),
                    "used_mm": round(float(np.subtract(*np.percentile(h, (99.5, .5)))), 3)
                })
        tried.append(row)
        print(name, row["depth"], "PASS" if not got["refused"] else got["refused"], flush=True)
        if not got["refused"]:
            verdict = "PASS (maps)"
            break
        if not any("relief" in b
                   for b in got["refused"]):  # blank paint or missing shade: deeper marks cannot cure it
            break
    for role, data in maps.items():
        (out / "maps" / (role + (".jpg" if data[:2] == b"\xff\xd8" else ".png"))).write_bytes(data)
    away = moved(target, accepted)
    if away["colour_off_share"] > COLOUR_OFF:  # the finished-check cannot see this: it has never met the accepted model
        verdict = None
        tried[-1]["refused"] = tried[-1]["refused"] + [
            "colour: %.1f per cent of the skin has another colour than the accepted model at the same place" %
            (away["colour_off_share"] * 100)
        ]
        print(name, tried[-1]["refused"][-1], flush=True)
    twice = float((baked.get("layout") or {}).get("twice", 0))
    if twice > .002:  # one place in the picture for two pieces of skin: one of them shows the other's paint
        verdict = None
        tried[-1]["refused"] = tried[-1]["refused"] + [
            "layout: %.1f per cent of the skin shares its place in the picture with another piece" %
            (twice * 100)
        ]
        print(name, tried[-1]["refused"][-1], flush=True)
    notes = [
        "how it looks in the light it will be used in, near and far", "how it sits when worn or held, and in motion",
        "whether the accepted paint is right for the thing (compare with its concept)"
    ]
    if lost.get("colour_from_nearest"):
        notes.append(
            "%.1f per cent of the colour was read from the nearest place on the accepted model, not straight above"
            % (lost["colour_from_nearest"] * 100))
    if not fine:
        notes.append("no fine shape was given: relief is only from the accepted mesh and its paint")
    if lost.get("colour_mended", 0) > .01:
        notes.append(
            "%.1f per cent of the colour was filled from its neighbours (the bake missed there); look at it" %
            (lost["colour_mended"] * 100))
    if baked.get("mended_share", 0) > .002:
        notes.append(
            "%.1f per cent of the accepted model is not in the fine shape (mended since); its relief there is only its own"
            % (baked["mended_share"] * 100))
    was_, now_ = [float((v[label[S] > 0] > .5).mean()) for v in (metal, m_)]
    if abs(was_ - now_) > .01:
        notes.append(
            "metal covers %.1f per cent, the accepted paint said %.1f: the recipe decided that, look at the border"
            % (now_ * 100, was_ * 100))
    if not keep and baked.get("open_edges", 0) > .002 * len(f):
        notes.append("%d edges of the mesh are open (so was the accepted model); look for hairline cracks" %
                     baked["open_edges"])
    if "TANGENT" not in G.parse(target.read_bytes())[0]["meshes"][0]["primitives"][0]["attributes"]:
        notes.append(
            "the file carries no tangents (kept as it was): the importer must make them, or the relief shows flecks"
        )
    if baked.get("cut_off_share"):
        notes.append(
            "%.1f per cent of the fine shape was left out (cut off the accepted model since) and the holes closed; look there"
            % (baked["cut_off_share"] * 100))
    if lost["relief"] > .002:
        notes.append(
            "%.1f per cent of the surface has no carried form (the accepted model was mended there); it is flat, look at it"
            % (lost["relief"] * 100))
    res = {
        "tool": "galatea surface",
        "made": time.strftime("%Y-%m-%d %H:%M"),
        "id": name,
        "verdict": verdict or "FOR A PERSON",
        "file": str(target),
        "sha256": sha(target),
        "bytes": target.stat().st_size,
        "kind": kind,
        "triangles": len(f),
        "pictures": size,
        "accepted": {
            "file": str(accepted),
            "sha256": job["accepted_sha256"]
        },
        "fine": {
            "file": job["fine"],
            "sha256": job["fine_sha256"]
        },
        "recipe": recipe,
        "parts": parts_facts,
        "small_marks": tried,
        "shine": shine_facts,
        "library": filled,
        "carried": baked,
        "lost": lost,
        "against_accepted": away,
        "check": {
            k: read(out / "check.json").get(k)
            for k in ("maps_ok", "refused", "named", "materials")
        },
        "not_looked_at": notes,
        "seconds": round(time.time() - t0, 1)
    }
    res["check"]["refused"] = tried[-1]["refused"]
    save(out / "result.json", res)
    print("==", name, res["verdict"], res["sha256"][:12], len(f), "triangles", round(res["bytes"] / 1024),
          "KB", res["seconds"], "s")
    print("NOT LOOKED AT:", "; ".join(notes))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(prog="galatea surface",
                                 description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("accepted", help="the model you accepted (GLB); its colour is the truth")
    ap.add_argument("--fine", help="the fine shape: geometry.npz, or the folder `make` wrote")
    ap.add_argument(
        "--was",
        help=
        "the file as the run delivered it, when the accepted model was bent or re-posed since (same net and layout)"
    )
    ap.add_argument("--kind",
                    choices=KINDS,
                    help="budget; keep = same mesh, same layout, same colour, only relief, shade and shine")
    ap.add_argument(
        "--recipe",
        help="JSON with the materials; <model name>.recipe.json beside the model is found by itself")
    ap.add_argument("--material", help="one material for the whole thing, instead of a recipe")
    ap.add_argument(
        "--points",
        help=
        "JSON with grip, tip and so on (metres, as in the GLB); points in the accepted file are kept anyway")
    ap.add_argument("--triangles", type=int)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--fresh", action="store_true", help="bake again even if the same bake is there")
    a = ap.parse_args(argv)
    for f in (a.accepted, a.fine, a.was, a.recipe, a.points):
        if f and not Path(f).exists():
            raise places.Missing(f"There is no file {Path(f).resolve()}")
    book = Path(a.accepted).with_suffix(".recipe.json")
    if a.material:
        recipe = {"material": a.material}
    elif a.recipe or book.exists():
        recipe = read(a.recipe or book)
    else:
        ap.error("say what it is made of: --material or --recipe (materials: %s)" % ", ".join(M.MATERIALS))
    kind = a.kind or recipe.get("kind")
    if kind not in KINDS:
        ap.error("--kind is one of " + ", ".join(KINDS))
    fine = Path(a.fine) if a.fine else None
    if fine and fine.is_dir():
        fine = fine / ("clean/geometry.npz" if (fine / "clean").is_dir() else "geometry.npz")
    res = surface(a.accepted,
                  fine,
                  kind,
                  recipe,
                  a.out,
                  read(a.points) if a.points else None,
                  a.triangles or recipe.get("triangles"),
                  a.fresh,
                  was=a.was)
    return 0 if res["verdict"].startswith("PASS") else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except places.Missing as e:
        raise SystemExit(f"MISSING\n{e}")
