"""The model as a thing that stands somewhere: loose bits dropped, tipped back to level, on the ground, centred. numpy only.

Shapes are z up with the front to -y, metres. Triangles are f, corners v.
"""
import json

import numpy as np


def drop(v, f, share=1e-4):
    """without the bits that hold less than this share of the skin; numpy in, numpy out"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    i, j = f.ravel(), f[:, [1, 2, 0]].ravel()
    n, lab = connected_components(coo_matrix((np.ones(len(i), np.int8), (i, j)), shape=(len(v), len(v))), directed=False)
    area = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)
    keep = np.bincount(lab[f[:, 0]], area, n)[lab[f[:, 0]]] >= share * area.sum()
    used, g = np.unique(f[keep], return_inverse=True)
    return v[used], g.reshape(-1, 3), int(len(np.unique(lab[f[:, 0]])) - len(np.unique(lab[f[keep][:, 0]])))


def pieces(v, f):
    """what a person should know about the skin"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    i, j = f.ravel(), f[:, [1, 2, 0]].ravel()
    n, lab = connected_components(coo_matrix((np.ones(len(i), np.int8), (i, j)), shape=(len(v), len(v))), directed=False)
    _, many = np.unique(np.minimum(i, j).astype(np.int64) * len(v) + np.maximum(i, j), return_counts=True)
    return dict(triangles=len(f), open_edges=int((many == 1).sum()), crowded_edges=int((many > 2).sum()), pieces=int(len(np.unique(lab[f[:, 0]]))))


def normals(v, f):
    """a smooth direction for every corner; corners at one place (split for the texture) share it, so that no seam shows"""
    same = np.unique(np.round((v - v.min(0)) / np.ptp(v, axis=0).max() * 2e6).astype(np.int64), axis=0, return_inverse=True)[1].ravel()
    face = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    n = np.stack([np.bincount(same[f].ravel(), np.repeat(face[:, k], 3), same.max() + 1) for k in range(3)], 1)
    n = n[same]
    return n / np.maximum(np.linalg.norm(n, axis=1), 1e-30)[:, None]


def ground(v):
    v = v - np.r_[(v[:, :2].max(0) + v[:, :2].min(0)) / 2, v[:, 2].min()]
    return v


def tip(degrees):
    """the turn that brings a thing seen from so many degrees above back to level: its top, which leans to the viewer at -y, points up again"""
    e = np.deg2rad(degrees)
    return np.array([[1, 0, 0], [0, np.cos(e), np.sin(e)], [0, -np.sin(e), np.cos(e)]])


def spin(degrees):
    a = np.deg2rad(degrees)
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])


def seen_from(v):
    """A picture is often taken a little from above and from one side; the shape then leans in the same way. How much, in degrees: read from the flat
    bottom it must have to stand (none: 0), and from the rectangle its plan fills best."""
    p = v[::max(1, len(v) // 45000)].astype(float)
    p = (p - p.mean(0)) / np.ptp(p, axis=0).max()

    def footing(e):
        q = p @ tip(e).T
        low = q[:, 2] <= np.percentile(q[:, 2], .3) + .012
        wide = np.ptp(q[low, :2], axis=0)
        return 0. if wide.min() < .09 else low.mean() * np.sqrt(wide.prod())

    e = max(range(-4, 53, 2), key=footing)
    if footing(e) < max(.003, 1.1 * footing(0), 1.4 * footing(e - 8), 1.4 * footing(e + 8)):  # a flat bottom shows at one lean only; an egg rests on any side
        e = 0
    q = p @ tip(e).T

    def plan(a):
        return np.ptp((q @ spin(a).T)[:, :2], axis=0).prod()

    a = min(range(-44, 46, 2), key=plan)
    return e, a if plan(a) <= .94 * plan(0) else 0


def level(v):
    """the last degrees: a plane through the lowest points of the footprint is made flat"""
    p = v[::max(1, len(v) // 60000)]
    wide = np.ptp(p, axis=0)
    p = p[p[:, 2] < p[:, 2].min() + .16 * wide[2]]
    n = np.array([0., 0., 1.])
    for _ in range(4):
        z = p @ n
        low = p[z <= np.percentile(z, 24)] if len(p) >= 40 else p[:0]
        if len(low) < 10 or np.any(np.ptp(low[:, :2], axis=0) < .4 * wide[:2]):
            return v
        a, b, _ = np.linalg.lstsq(np.c_[low[:, :2], np.ones(len(low))], low[:, 2], rcond=None)[0]
        n = np.array([-a, -b, 1.]) / np.linalg.norm([a, b, 1.])
    if n[2] < .97:  # more than 14 degrees is no small error: leave it for a person
        return v
    x = np.cross(n, [0, 0, 1.])
    s, c = np.linalg.norm(x), n[2]
    if s < 1e-6:
        return v
    k = np.array([[0, -x[2], x[1]], [x[2], 0, -x[0]], [-x[1], x[0], 0]])
    return v @ (np.eye(3) + k + k @ k * ((1 - c) / s**2)).T


def stand(v, look=True):
    e, a = seen_from(v) if look else (0, 0)
    v = v @ tip(e).T @ spin(a).T
    return ground(level(ground(v))), dict(tipped=e, turned=a)


def turn_glb(path, way):
    """turns every point and direction of a GLB by `way` (3 x 3, z up; the file itself is y up). Pictures and layout stay byte for byte"""
    with open(path, "rb") as f:
        raw = bytearray(f.read())
    n = int.from_bytes(raw[12:16], "little")
    j = json.loads(raw[20:20 + n])
    start = 20 + n + 8
    up = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)
    m = up @ way @ up.T
    done = set()
    for p in (p for k in j["meshes"] for p in k["primitives"]):
        for name in ("POSITION", "NORMAL"):
            i = p["attributes"].get(name)
            if i is None or i in done:
                continue
            done.add(i)
            a = j["accessors"][i]
            b = j["bufferViews"][a["bufferView"]]
            if b.get("byteStride", 12) != 12:
                raise ValueError("points and other data are mixed in this file")
            at = start + b.get("byteOffset", 0) + a.get("byteOffset", 0)
            v = np.frombuffer(raw, "<f4", a["count"] * 3, at).reshape(-1, 3) @ m.T
            raw[at:at + v.size * 4] = v.astype("<f4").tobytes()
            if "min" in a:
                a["min"], a["max"] = v.astype("<f4").min(0).tolist(), v.astype("<f4").max(0).tolist()
    h = json.dumps(j, separators=(",", ":")).encode()
    h += b" " * (-len(h) % 4)
    body = raw[20 + n:]
    out = b"glTF" + (2).to_bytes(4, "little") + (20 + len(h) + len(body)).to_bytes(4, "little") + len(h).to_bytes(4, "little") + b"JSON" + h + bytes(body)
    with open(path, "wb") as f:
        f.write(out)
