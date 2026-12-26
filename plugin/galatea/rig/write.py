"""The same mesh and the same pictures, plus joints, weights and movements, as one GLB."""
import copy
import json
import struct
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Ro

from bones import NAMES, PARENTS


def glb(m, w, J, clips, out, fps=30):
    """clips: {name: (turns in the room, places, loop)}"""
    d = copy.deepcopy(m["d"])
    B = bytearray(m["B"][:d["buffers"][0]["byteLength"]])
    at = np.array([J[k] for k in NAMES])

    def add(a, kind, target=None, ends=False):
        while len(B) % 4:
            B.append(0)
        a = np.ascontiguousarray(a)
        v = dict(buffer=0, byteOffset=len(B), byteLength=a.nbytes)
        if target:
            v["target"] = target
        B.extend(a.tobytes())
        d["bufferViews"].append(v)
        c = dict(bufferView=len(d["bufferViews"]) - 1, componentType={"f": 5126, "u": 5121}[a.dtype.kind], count=len(a), type=kind)
        if ends:
            c.update(min=[float(a.min())], max=[float(a.max())])
        d["accessors"].append(c)
        return len(d["accessors"]) - 1

    A = d["meshes"][0]["primitives"][0]["attributes"]
    A["JOINTS_0"], A["WEIGHTS_0"] = add(w[0], "VEC4", 34962), add(w[1], "VEC4", 34962)
    first, holder = len(d["nodes"]), next(i for i, n in enumerate(d["nodes"]) if "mesh" in n)
    for i, k in enumerate(NAMES):
        d["nodes"].append(dict(name=k, translation=[float(x) for x in at[i] - (at[PARENTS[i]] if i else 0)]))
    for i, p in enumerate(PARENTS):
        if p >= 0:
            d["nodes"][first + p].setdefault("children", []).append(first + i)
    inv = np.tile(np.eye(4, dtype="f4"), (len(NAMES), 1, 1))
    inv[:, 3, :3] = -at
    d["skins"] = [dict(joints=list(range(first, first + len(NAMES))), skeleton=first, inverseBindMatrices=add(inv.reshape(-1, 16), "MAT4"))]
    d["nodes"][holder]["skin"] = 0
    d["nodes"].append(dict(name="Armature", children=[first, holder]))
    d["scenes"][d.get("scene", 0)]["nodes"] = [len(d["nodes"]) - 1]
    d["animations"] = []
    for name, (R, X, loop) in clips.items():
        root = X[:, 0].copy()
        if loop:  # the last picture is the first one again
            R, root = np.concatenate([R, R[:1]]), np.concatenate([root, root[:1]])
        time = add((np.arange(len(R)) / fps).astype("f4"), "SCALAR", ends=True)
        sam, ch = [], []
        for i, p in enumerate(PARENTS):
            q = Ro.from_matrix(R[:, i] if p < 0 else np.swapaxes(R[:, p], 1, 2) @ R[:, i]).as_quat()
            for t in range(1, len(q)):
                if q[t] @ q[t - 1] < 0:
                    q[t] = -q[t]
            sam.append(dict(input=time, output=add(q.astype("f4"), "VEC4"), interpolation="LINEAR"))
            ch.append(dict(sampler=i, target=dict(node=first + i, path="rotation")))
        sam.append(dict(input=time, output=add(root.astype("f4"), "VEC3"), interpolation="LINEAR"))
        ch.append(dict(sampler=len(sam) - 1, target=dict(node=first, path="translation")))
        d["animations"].append(dict(name=name, samplers=sam, channels=ch))
    while len(B) % 4:
        B.append(0)
    d["buffers"][0]["byteLength"] = len(B)
    j = json.dumps(d, separators=(",", ":")).encode()
    j += b" " * (-len(j) % 4)
    Path(out).write_bytes(struct.pack("<4sII", b"glTF", 2, 28 + len(j) + len(B)) + struct.pack("<II", len(j), 0x4E4F534A) + j + struct.pack("<II", len(B), 0x004E4942) + bytes(B))
