"""Does a model still look flat? Measured on the file itself: its colour, relief, roughness and shade maps, and which way the relief leans.

    python galatea.py check FILE.glb [FILE.glb ...]

Points are spread evenly over the triangles, about one a square millimetre, and every map is read there. Two scales count, so
that fine noise alone cannot pass:
  colour fine / wide    spread (5 to 95 per cent) of brightness, 0 to 255, inside patches of 30 mm / of 10 mm means inside 100 mm
  blank share           how much of the surface lies in 30 mm patches with hardly any spread
  unpainted             how much is pure black: places a bake missed; they look like holes
  relief wide           tilt of the relief in degrees after averaging over 5 mm (90 per cent): noise averages away
  relief form           the same over the tilt before averaging
  relief share          how much of the surface has any relief
  shade                 the darkest 5 per cent of the shade map, and how much of the surface is shaded at all
The limits come from three models that people had already accepted. A pass says the maps are good. It never says "finished":
nobody has looked at the model yet.

Which way the relief leans: glTF, Godot, Blender and Unity read green as "up" (OpenGL); a DirectX map has green turned round, and
every bump becomes a pit. A height field has no curl, so the slope to the right changes going up exactly as the slope up changes
going right. In an OpenGL map the two agree, in a DirectX map they are opposite.
"""
import io
import json
import struct
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
BLANK = 6.0  # brightness spread under which a patch counts as blank
STICK = 12.0  # a pole, bow or wand: at least this many times as long as thick
STICK_SHADE = 0.02  # a stick has little to shade itself with
SMALL_CM2 = 15.0  # a material smaller than this is measured and named, not judged
FLAT_LEVELS = 0.35  # spread of red and green, in 8-bit levels, under which there is nothing to read
SURE = 5.0  # standard errors
DT = {5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


class Glb:
    def __init__(self, path):
        b = Path(path).read_bytes()
        if b[:4] != b"glTF":
            raise ValueError(f"{path} is not a GLB")
        n = struct.unpack("<I", b[12:16])[0]
        self.j, self.b = json.loads(b[20:20 + n]), memoryview(b)[28 + n:]

    def acc(self, i):
        a = self.j["accessors"][i]
        v = self.j["bufferViews"][a["bufferView"]]
        dt, c = np.dtype(DT[a["componentType"]]), NC[a["type"]]
        x = np.ndarray((a["count"], c), dt, self.b,
                       v.get("byteOffset", 0) + a.get("byteOffset", 0),
                       (v.get("byteStride", dt.itemsize * c), dt.itemsize))
        return x / float(np.iinfo(dt).max) if a.get("normalized") else np.array(x)

    def image(self, tex):
        im = self.j["images"][self.j["textures"][tex]["source"]]
        if "bufferView" not in im:
            raise ValueError("the image is not inside the GLB")
        v = self.j["bufferViews"][im["bufferView"]]
        o = v.get("byteOffset", 0)
        return np.asarray(Image.open(io.BytesIO(bytes(self.b[o:o + v["byteLength"]]))).convert("RGB"))


def used(prims, g, uvset, h, w):
    """the texels the mesh uses"""
    m = np.zeros((h, w), np.uint8)
    for p in prims:
        uv = g.acc(p["attributes"][f"TEXCOORD_{uvset}"]).astype(float)
        f = g.acc(p["indices"]).reshape(-1, 3)
        t = uv[f]
        t = t - np.floor(t.min(1, keepdims=True) + 1e-6)  # a triangle in another tile reads the same texels
        px = np.round(t * [w, h] * 16 - 8).astype(np.int32)
        for q in px:
            cv2.fillConvexPoly(m, q, 1, cv2.LINE_8, 4)
    return m


def vote(img, m):
    """away from every island edge, in blocks of 64; a mesh cut into small islands is read in blocks of 16 closer to the edges"""
    for block, edge in ((64, 7), (16, 5), (16, 3)):
        r = vote_at(
            img,
            cv2.erode(m, np.ones((edge, edge), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0,
            block)
        if r.pop("whole", True):
            break
    return r


def vote_at(img, mask, BLOCK):
    n = img.astype(np.float32) / 255 * 2 - 1
    lv = [float(img[..., k][mask].std()) for k in (0, 1)] if mask.any() else [0, 0]
    out = dict(levels=[round(x, 2) for x in lv], texels=int(mask.sum()))
    if max(lv) < FLAT_LEVELS or min(img.shape[:2]) <= 16:
        return {**out, "verdict": "FLAT"}
    z = np.maximum(n[..., 2], 0.05)
    p, q = (cv2.GaussianBlur(-n[..., k] / z, (0, 0), 1.0)
            for k in (0, 1))  # slope towards +U, slope towards image-up
    a = -cv2.Sobel(p, cv2.CV_32F, 0, 1, ksize=3)  # d(slope right)/d(up): rows run down
    b = cv2.Sobel(q, cv2.CV_32F, 1, 0, ksize=3)  # d(slope up)/d(right)
    a, b = np.where(mask, a, 0).astype(float), np.where(mask, b, 0).astype(float)
    h, w = (s // BLOCK * BLOCK for s in mask.shape)

    def blocks(x):
        return x[:h, :w].reshape(h // BLOCK, BLOCK, w // BLOCK, BLOCK).sum((1, 3)).ravel()

    ab, ss, n_ = blocks(2 * a * b), blocks(a * a + b * b), blocks(mask.astype(float))
    ok = (n_ > BLOCK * BLOCK / 16) & (ss > 0)
    if ok.sum() < 8:
        return {**out, "verdict": "UNCLEAR", "why": "too few whole blocks", "whole": False}
    r = ab[ok] / ss[ok]
    err = max(r.std(ddof=1) / np.sqrt(len(r)), 1e-9)
    out.update(agreement=round(float(ab[ok].sum() / ss[ok].sum()), 3),
               blocks_for_opengl=round(float((r > 0).mean()), 3),
               sure=round(float(r.mean() / err), 1))
    s, t = out["sure"], out["agreement"]
    out["verdict"] = "OPENGL" if s > SURE and t > 0 else "DIRECTX" if s < -SURE and t < 0 else "UNCLEAR"
    return out


def tangents(prims, g, uvset):
    """share of the surface whose TANGENTs run along +U and whose bitangent runs along image-up; None without TANGENTs"""
    good = np.zeros(2)
    area = 0.0
    for p in prims:
        at = p["attributes"]
        if "TANGENT" not in at:
            return None
        P, N, T, uv = (g.acc(at[k]).astype(float)
                       for k in ("POSITION", "NORMAL", "TANGENT", f"TEXCOORD_{uvset}"))
        f = g.acc(p["indices"]).reshape(-1, 3)
        e, d = P[f[:, 1:]] - P[f[:, :1]], uv[f[:, 1:]] - uv[f[:, :1]]
        det = d[:, 0, 0] * d[:, 1, 1] - d[:, 0, 1] * d[:, 1, 0]
        k = np.abs(det) > 1e-14
        e, d, det, f = e[k], d[k], det[k][:, None], f[k]
        du, dv = (e[:, 0] * d[:, 1, 1:] - e[:, 1] * d[:, 0, 1:]) / det, (e[:, 1] * d[:, 0, :1] -
                                                                         e[:, 0] * d[:, 1, :1]) / det
        t = T[f].mean(1)
        bit = np.cross(N[f].mean(1), t[:, :3]) * np.sign(t[:, 3:])
        w = np.linalg.norm(np.cross(e[:, 0], e[:, 1]), axis=1)
        good += [(w * ((t[:, :3] * du).sum(1) > 0)).sum(),
                 (w * ((bit * -dv).sum(1) > 0)).sum()]  # V runs down the image
        area += w.sum()
    return [round(float(x / area), 4) for x in good] if area else None


def direction(path):
    """which way every relief map of the file leans"""
    g = Glb(path)
    rows = []
    for mi, m in enumerate(g.j.get("materials", [])):
        nt = m.get("normalTexture")
        if nt is None:
            continue
        prims = [p for x in g.j["meshes"] for p in x["primitives"] if p.get("material") == mi]
        if not prims:
            continue
        s = nt.get("texCoord", 0)
        if m.get("normalTexture", {}).get("extensions", {}).get("KHR_texture_transform"):
            raise ValueError("a texture transform is not read")
        img = g.image(nt["index"])
        r = vote(img, used(prims, g, s, *img.shape[:2]))
        r["tangents"] = tangents(prims, g, s)
        if r["tangents"] and min(r["tangents"]) < 0.98:
            r["verdict"] = "TANGENTS WRONG"
        rows.append(dict(material=m.get("name", str(mi)), size=[img.shape[1], img.shape[0]], **r))
    return rows


def picture(g, ref):
    """The map as float 0..255 RGB, or None."""
    if ref is None:
        return None
    j = g.j
    t = j["textures"][ref["index"]]
    src = t.get("source", t.get("extensions", {}).get("EXT_texture_webp", {}).get("source"))
    im = j["images"][src]
    v = j["bufferViews"][im["bufferView"]]
    o = v.get("byteOffset", 0)
    p = Image.open(io.BytesIO(g.b[o:o + v["byteLength"]]))
    if p.mode.startswith("I;16") or p.mode == "I":
        a = np.asarray(p, np.float32) / 257.0
        return np.repeat(a[..., None], 3, 2)
    return np.asarray(p.convert("RGB"), np.float32)


def look(img, ref, uvs):
    uv = uvs[ref.get("texCoord", 0)]
    x = ref.get("extensions", {}).get("KHR_texture_transform")
    if x:
        uv = uv * np.array(x.get("scale", [1, 1])) + np.array(x.get("offset", [0, 0]))
    h, w = img.shape[:2]
    return img[np.floor(uv[:, 1] * h).astype(int) % h, np.floor(uv[:, 0] * w).astype(int) % w]


def spread_in(key, val, least):
    """5..95 per cent spread of val inside each group of key; returns spread and size of the groups with `least` members."""
    o = np.lexsort((val, key))
    k, v = key[o], val[o]
    at = np.flatnonzero(np.r_[True, k[1:] != k[:-1]])
    n = np.diff(np.r_[at, len(k)])
    ok = n >= least
    a, m = at[ok], n[ok]
    return v[a + np.round((m - 1) * .95).astype(int)] - v[a + np.round((m - 1) * .05).astype(int)], m


def cells(p, side, mm):
    q = np.floor(p * 1000 / mm).astype(np.int64) + 4096
    return ((q[:, 0] << 40) | (q[:, 1] << 24) | (q[:, 2] << 8) | side)


def wmedian(v, w, q=.5):
    if not len(v):
        return None
    o = np.argsort(v)
    c = np.cumsum(w[o])
    return float(v[o][np.searchsorted(c, q * c[-1])])


def measure(path, most=500000):
    g = Glb(path)
    j = g.j
    rng = np.random.default_rng(7)
    by = {}
    for m in j["meshes"]:
        for pr in m["primitives"]:
            by.setdefault(pr.get("material", -1), []).append((m.get("name", "?"), pr))
    out = []
    for mi, prims in by.items():
        P, N, U0, U1 = [], [], [], []
        for _, pr in prims:
            at = pr["attributes"]
            if pr.get("mode", 4) != 4:
                continue
            x = g.acc(at["POSITION"]).astype(np.float64)
            f = g.acc(pr["indices"]).reshape(-1, 3).astype(np.int64) if "indices" in pr else np.arange(
                len(x)).reshape(-1, 3)
            P.append(x[f])
            for k, box in (("TEXCOORD_0", U0), ("TEXCOORD_1", U1)):
                box.append(g.acc(at[k]).astype(np.float64)[f] if k in at else np.zeros((len(f), 3, 2)))
        P, U0, U1 = np.concatenate(P), np.concatenate(U0), np.concatenate(U1)
        cr = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
        A = np.linalg.norm(cr, axis=1) / 2
        n = int(min(most, max(20000, A.sum() * 1e6)))
        t = rng.choice(len(A), n, p=A / A.sum())
        b = rng.random((n, 2))
        b[b.sum(1) > 1] = 1 - b[b.sum(1) > 1]
        w = np.c_[1 - b.sum(1), b][..., None]
        pos = (P[t] * w).sum(1)
        uvs = [(U0[t] * w).sum(1), (U1[t] * w).sum(1)]
        cn = cr[t]
        ax = np.abs(cn).argmax(1)
        side = ax * 2 + (cn[np.arange(n), ax] > 0)
        mat = j["materials"][mi] if mi >= 0 else {}
        q = mat.get("pbrMetallicRoughness", {})
        r = {
            "material": mat.get("name", "none"),
            "meshes": sorted({a
                              for a, _ in prims}),
            "area_cm2": round(float(A.sum()) * 1e4, 1),
            "samples": n,
            "lacks": [],
            "tangents": all("TANGENT" in pr["attributes"] for _, pr in prims)
        }
        along = (pos - pos.mean(0)) @ np.linalg.svd(np.cov((pos - pos.mean(0)).T))[0][:, 0]
        whole = np.histogram(along, 40)[0].min() > 0  # a pair of gloves is not one stick
        r["stick"] = bool(
            whole and np.pi * float(np.ptp(along))**2 / A.sum() >= STICK)  # length over the mean thickness
        c30, c10, c100 = cells(pos, side, 30), cells(pos, side, 10), cells(pos, side, 100)
        dense = n / (A.sum() * 1e6)
        few30, few10 = max(12, 90 * dense), max(4, 15 * dense)

        def two(val):
            """fine: spread inside 30 mm patches; wide: spread of 10 mm means inside 100 mm patches; and the fine list itself"""
            s, m = spread_in(c30, val, few30)
            u, inv, cnt = np.unique(c10, return_inverse=True, return_counts=True)
            mean = np.bincount(inv, val) / cnt
            first = np.full(len(u), 0, np.int64)
            first[inv] = np.arange(n)
            ok = cnt >= few10
            s2, m2 = spread_in(c100[first[ok]], mean[ok], 8)
            return wmedian(s, m), wmedian(s2, m2), s, m

        img = picture(g, q.get("baseColorTexture"))
        if img is None:
            r["lacks"].append("no colour map")
        else:
            col = look(img, q["baseColorTexture"], uvs) * np.array(q.get("baseColorFactor", [1, 1, 1, 1])[:3])
            lum = col @ np.array([.299, .587, .114])
            f, wd, s, m = two(lum)
            r["colour"] = [round(float(x), 1) for x in np.percentile(lum, [5, 50, 95])]
            r["colour_fine"], r["colour_wide"] = f, wd
            r["unpainted"] = float((lum < 4).mean())
            r["blank_share"] = float(m[s < BLANK].sum() / m.sum()) if len(m) else None
            e1, e2 = U0[:, 1] - U0[:, 0], U0[:, 2] - U0[:, 0]
            ua = np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]) / 2 * img.shape[0] * img.shape[1]
            r["px_per_mm"] = wmedian(np.sqrt(ua / np.maximum(A * 1e6, 1e-9)), A)
            r["map"] = [img.shape[1], img.shape[0]]
        nt = mat.get("normalTexture")
        img = picture(g, nt)
        if img is None:
            r["lacks"].append("no relief map")
        else:
            x = look(img, nt, uvs) / 127.5 - 1
            sc = nt.get("scale", 1)
            tilt = np.degrees(np.arctan2(np.hypot(x[:, 0], x[:, 1]) * sc, np.maximum(x[:, 2], .01)))
            r["relief_p50"], r["relief_p90"] = [float(v) for v in np.percentile(tilt, [50, 90])]
            _, inv, cnt = np.unique(cells(pos, side, 5), return_inverse=True, return_counts=True)
            ok = cnt >= max(4, 6 * dense)
            mean = [np.bincount(inv, x[:, k] * sc / np.maximum(x[:, 2], .01))[ok] / cnt[ok] for k in (0, 1)]
            r["relief_wide"] = float(np.percentile(np.degrees(np.arctan(np.hypot(
                *mean))), 90)) if ok.any() else None
            r["relief_form"] = r["relief_wide"] / max(r["relief_p90"], .1) if ok.any() else None
            _, inv, cnt = np.unique(c30, return_inverse=True, return_counts=True)
            ok = cnt >= few30
            r["relief_share"] = float(cnt[ok & (np.bincount(inv, tilt > 3) > .1 * cnt)].sum() /
                                      max(cnt[ok].sum(), 1))
        rt = q.get("metallicRoughnessTexture")
        img = picture(g, rt)
        if img is None:
            r["lacks"].append("no roughness map")
        else:
            x = look(img, rt, uvs) / 255
            r["rough"] = [
                round(float(v) * q.get("roughnessFactor", 1), 2) for v in np.percentile(x[:, 1], [5, 50, 95])
            ]
            r["rough_fine"], r["rough_wide"] = two(x[:, 1].astype(np.float64) *
                                                   q.get("roughnessFactor", 1))[:2]
            r["metal_share"] = float((x[:, 2] * q.get("metallicFactor", 1) > .5).mean())
        ot = mat.get("occlusionTexture")
        img = picture(g, ot)
        if img is None:
            r["lacks"].append("no shade map")
        else:
            x = 1 - (1 - look(img, ot, uvs)[:, 0] / 255) * ot.get("strength", 1)
            r["shade_p05"], r["shade_share"] = float(np.percentile(x, 5)), float((x < .95).mean())
        for k, v in list(r.items()):
            if isinstance(v, float):
                r[k] = round(v, 3)
        out.append(r)
    return out


# name: (limit, which way, why)
LIMITS = {
    "colour_fine":
    (10.0, "least",
     "the weakest accepted model had 21; half of it, because worn leather and wool are darker"),
    "colour_wide": (9.0, "least", "the weakest accepted model had 18; this is what is left at play distance"),
    "blank_share": (0.15, "most", "accepted models 0.00 to 0.01; room for a plain lining"),
    "unpainted":
    (0.005, "most", "pure black that no paint has; accepted models up to .0034, a broken one .024"),
    "relief_wide": (4.5, "least", "accepted models 5.7 to 17"),
    "relief_form": (0.35, "least", "accepted models .70 to 1.2; pure noise .23"),
    "relief_share": (0.6, "least", "accepted models .93 or more"),
    "shade_p05": (0.97, "most", "the weakest accepted model .969; 1.00 is an empty map"),
    "shade_share": (0.10, "least", "accepted models .16 to .68; shade in a few spots does not pass"),
}
# said in the result, not refused
NAMED = {
    "rough_fine": (0.05, "least", "even roughness: worn and dull places shine alike"),
    "px_per_mm": (1.5, "least", "too few pixels for grain or weave to show close up"),
}


def judge(r):
    bad = list(r["lacks"])
    for k, (lim, way, _) in LIMITS.items():
        v = r.get(k)
        if k == "shade_share" and r.get("stick"):
            lim = STICK_SHADE
        if v is None:
            if not r["lacks"]:
                bad.append(f"{k} could not be read")
        elif (v < lim) if way == "least" else (v > lim):
            bad.append(f"{k} {v:g}, needs {'at least' if way == 'least' else 'at most'} {lim:g}")
    return bad


def named(r):
    return [
        f"{r['material']}: {k} {r[k]:g}, better {'at least' if way == 'least' else 'at most'} {lim:g} ({why})"
        for k, (lim, way, why) in NAMED.items()
        if r.get(k) is not None and ((r[k] < lim) if way == "least" else (r[k] > lim))
    ]


def is_head(j):
    """a head made by `galatea.py head`: skin is smoother than the things the limits were read from, and lids and mouth are plain colours on purpose"""
    return j.get("asset", {}).get("generator") == "galatea" and {"face", "mouth", "lids"} <= {m.get("name") for m in j.get("materials", [])}


def check(path):
    """{"maps_ok": bool, "refused": [why, ...], "named": [...], "materials": [the numbers]}"""
    rows, refused, said = measure(path), [], []
    head = is_head(Glb(path).j)
    if head:
        said.append("a head made by Galatea: its skin must have every map, turned the right way. The limits for relief and colour are for things and are not laid on skin")
    big = [r for r in rows if r["area_cm2"] >= SMALL_CM2] or sorted(rows, key=lambda r: -r["area_cm2"])[:1]
    for r in rows:
        if head:
            if r["material"] == "face":
                refused += [f"maps: face: {b}" for b in r["lacks"]]
        elif r in big:
            refused += [f"maps: {r['material']}: {b}" for b in judge(r)]
            said += named(r)
        else:
            said.append(f"{r['material']}: only {r['area_cm2']:g} cm2, measured and not judged")
    for r in direction(path):
        if r["verdict"] in ("DIRECTX", "TANGENTS WRONG", "UNCLEAR"):
            refused.append(f"direction: {r['material']}: {r['verdict']}")
    return {"maps_ok": not refused, "refused": refused, "named": said, "materials": rows}


def main(paths):
    """for a person: one block a file. Leaves with 1 when a map is refused, 2 when a file cannot be read"""
    code = 0
    for p in paths:
        try:
            r = check(p)
        except (OSError, ValueError, KeyError, struct.error) as e:
            print(f"{Path(p).name}: cannot be read ({e})")
            code = 2
            continue
        print(f"{Path(p).name}: " + ("PASS (maps). Nobody has looked at it yet." if r["maps_ok"] else "REFUSED"))
        for x in r["refused"]:
            print("  wrong:", x)
        for x in r["named"]:
            print("  worth knowing:", x)
        code = max(code, 0 if r["maps_ok"] else 1)
    return code


if __name__ == "__main__":
    import sys
    sys.exit(main(sys.argv[1:]))
