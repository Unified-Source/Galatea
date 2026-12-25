"""Read a GLB, lay its triangles out over a picture, write it back with new pictures. Numpy and Pillow only."""
import io
import json
import struct

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
KIND = {5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
WIDE = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def parse(data):
    if data[:4] != b"glTF":
        raise ValueError("not a GLB")
    n = struct.unpack("<I", data[12:16])[0]
    return json.loads(data[20:20 + n]), data[28 + n:]


def array(j, b, i):
    a = j["accessors"][i]
    v = j["bufferViews"][a["bufferView"]]
    o, c, t = v.get("byteOffset", 0) + a.get("byteOffset", 0), WIDE[a["type"]], np.dtype(
        KIND[a["componentType"]])
    step = v.get("byteStride", 0) or c * t.itemsize
    raw = np.frombuffer(b, np.uint8, (a["count"] - 1) * step + c * t.itemsize, o)
    at = np.arange(a["count"])[:, None] * step + np.arange(c * t.itemsize)
    return raw[at].tobytes() and np.frombuffer(raw[at].tobytes(), t).reshape(-1, c)


def one(j):
    """the one mesh part with its one material; anything else is refused, so nothing is half done"""
    p = [q for m in j["meshes"] for q in m["primitives"]]
    if len(p) != 1 or len(j.get("materials", [])) != 1:
        raise ValueError("One mesh with one material needed: %d parts, %d materials" %
                         (len(p), len(j.get("materials", []))))
    return p[0], j["materials"][0]


def mesh(j, b):
    p, _ = one(j)
    at = p["attributes"]
    return (array(j, b, at["POSITION"]).astype(np.float64), array(j, b, at["TEXCOORD_0"]).astype(np.float64),
            array(j, b, p["indices"]).astype(np.int64).reshape(-1, 3))


def picture(j, b, ref):
    if ref is None:
        return None
    v = j["bufferViews"][j["images"][j["textures"][ref["index"]]["source"]]["bufferView"]]
    o = v.get("byteOffset", 0)
    return Image.open(io.BytesIO(b[o:o + v["byteLength"]]))


def pieces(uv, f):
    """triangles that hang together in the layout (shared corners; a cut has its own copies of the points)"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    _, same = np.unique(np.round(uv * 1e6).astype(np.int64), axis=0, return_inverse=True)
    g = same.ravel()[f]
    e = np.r_[g[:, [0, 1]], g[:, [1, 2]]]
    n = int(g.max()) + 1
    _, lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)),
                                  directed=False)
    return lab[g[:, 0]]


def spread(xyz, uv, f, n):
    """for an n by n picture, top row first: which piece (1.., 0 none) and which place in mm every pixel belongs to"""
    label, pos = np.zeros((n, n), np.int32), np.zeros((n, n, 3), np.float32)
    lab = pieces(uv, f)
    _, lab = np.unique(lab, return_inverse=True)
    p, mm = uv[f] * n - .5, xyz[f] * 1000
    for u, x, k in zip(p, mm, lab.ravel() + 1):
        x0, y0 = np.maximum(0, np.ceil(u.min(0) - 1e-9)).astype(int)
        x1, y1 = np.minimum(n, np.floor(u.max(0) + 1e-9).astype(int) + 1)
        if x1 <= x0 or y1 <= y0:
            continue
        a, c = u[1] - u[0], u[2] - u[0]
        det = a[0] * c[1] - c[0] * a[1]
        if abs(det) < 1e-9:
            continue
        yy, xx = np.ogrid[y0:y1, x0:x1]
        s = ((xx - u[0, 0]) * c[1] - (yy - u[0, 1]) * c[0]) / det
        t = ((yy - u[0, 1]) * a[0] - (xx - u[0, 0]) * a[1]) / det
        m = (s >= -1e-6) & (t >= -1e-6) & (s + t <= 1.000001)
        label[y0:y1, x0:x1][m] = k
        pos[y0:y1, x0:x1][m] = x[0] + s[m, None] * (x[1] - x[0]) + t[m, None] * (x[2] - x[0])
    e1, e2 = uv[f[:, 1]] - uv[f[:, 0]], uv[f[:, 2]] - uv[f[:, 0]]
    ua = np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]) / 2 * n * n
    A = np.linalg.norm(np.cross(xyz[f[:, 1]] - xyz[f[:, 0]], xyz[f[:, 2]] - xyz[f[:, 0]]), axis=1) / 2 * 1e6
    o = np.argsort(d := np.sqrt(ua / np.maximum(A, 1e-9)))
    c = np.cumsum(A[o])
    return label, pos, float(d[o][np.searchsorted(c, c[-1] / 2)])


def pack(im, kind):
    o = io.BytesIO()
    if kind == "jpeg":
        im.convert("RGB").save(o, "JPEG", quality=93, subsampling=0)
    else:
        im.save(o, "PNG", compress_level=7)
    return o.getvalue()


def write(j, b, maps, name=None):
    """maps: {"colour" | "normal" | "surface": bytes}. A picture that is not given stays byte for byte, and so does every
    other part of the file. The shade reads the red of the surface picture."""
    j = json.loads(json.dumps(j))
    views = [b[v.get("byteOffset", 0):v.get("byteOffset", 0) + v["byteLength"]] for v in j["bufferViews"]]
    _, mat = one(j)
    q = mat.setdefault("pbrMetallicRoughness", {})
    if name:
        mat["name"] = name
    j.setdefault("images", [])
    j.setdefault("textures", [])
    if not j.get("samplers"):
        j["samplers"] = [{"magFilter": 9729, "minFilter": 9987}]
    for role, holder, key in (("colour", q, "baseColorTexture"), ("normal", mat, "normalTexture"),
                              ("surface", q, "metallicRoughnessTexture")):
        if role not in maps:
            continue
        data = maps[role]
        mime = "image/jpeg" if data[:2] == b"\xff\xd8" else "image/png"
        if key in holder:
            im = j["images"][j["textures"][holder[key]["index"]]["source"]]
            views[im["bufferView"]] = data
            im["mimeType"] = mime
        else:
            views.append(data)
            j["bufferViews"].append({"buffer": 0})
            j["images"].append({
                "bufferView": len(views) - 1,
                "mimeType": mime,
                "name": (name or "model") + "_" + role
            })
            j["textures"].append({"sampler": 0, "source": len(j["images"]) - 1})
            holder[key] = {"index": len(j["textures"]) - 1}
    if "colour" in maps:
        q.pop("baseColorFactor", None)
    if "normal" in maps:
        mat["normalTexture"].pop("scale", None)
    if "surface" in maps:
        q.pop("roughnessFactor", None)
        q.pop("metallicFactor", None)
        mat["occlusionTexture"] = {"index": q["metallicRoughnessTexture"]["index"]}
    buf = bytearray()
    for v, d in zip(j["bufferViews"], views):
        v.update(byteOffset=len(buf), byteLength=len(d))
        buf += d + b"\0" * (-len(d) % 4)
    j["buffers"] = [{"byteLength": len(buf)}]
    js = json.dumps(j, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    return struct.pack("<4sII", b"glTF", 2, 28 + len(js) + len(buf)) + struct.pack(
        "<I4s", len(js), b"JSON") + js + struct.pack("<I4s", len(buf), b"BIN\0") + bytes(buf)
