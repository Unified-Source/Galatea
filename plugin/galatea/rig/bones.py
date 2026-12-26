"""The skeleton of a creature on two legs: 24 joints, their first places guessed from the model, and the model itself read from its GLB.
The model stands on y = 0 and looks along +z, so its own left is at +x, as in every GLB that `make` writes."""
import io
import json
import struct
from pathlib import Path

import numpy as np

TRUNK = ["spine", "spine.001", "spine.002", "spine.003", "spine.003.001", "spine.004", "spine.004.001", "spine.005"]
PARENT = dict(zip(TRUNK[1:], TRUNK[:-1]))
END = dict(zip(TRUNK, TRUNK[1:] + ["head_end"]))
ARM, LEG = ["upper_arm", "forearm", "hand"], ["thigh", "shin", "foot", "toe"]
for s_ in "LR":
    PARENT.update({f"shoulder.{s_}": "spine.003.001", f"thigh.{s_}": "spine"})
    for chain, first in ((ARM, f"shoulder.{s_}"), (LEG, None)):
        for a, b in zip(chain, chain[1:]):
            PARENT[f"{b}.{s_}"] = f"{a}.{s_}"
            END[f"{a}.{s_}"] = f"{b}.{s_}"
    PARENT[f"upper_arm.{s_}"] = f"shoulder.{s_}"
    END.update({f"shoulder.{s_}": f"upper_arm.{s_}", f"hand.{s_}": f"hand_end.{s_}", f"toe.{s_}": f"toe_end.{s_}"})
NAMES = TRUNK + [f"{b}.{s_}" for s_ in "LR" for b in ["shoulder"] + ARM + LEG]
INDEX = {k: i for i, k in enumerate(NAMES)}
PARENTS = [-1 if k == "spine" else INDEX[PARENT[k]] for k in NAMES]
POINTS = NAMES + ["head_end"] + [f"{e}.{s_}" for s_ in "LR" for e in ("hand_end", "toe_end")]  # what joints.json has to name
KIND = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
WIDE = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


class Unfit(Exception):
    """the model or the joints cannot be used as they are; the text says why"""


def read(path):
    b = Path(path).read_bytes()
    if b[:4] != b"glTF":
        raise Unfit(f"{path} is not a GLB file")
    n = struct.unpack("<I", b[12:16])[0]
    return json.loads(b[20:20 + n]), b[28 + n:]


def values(d, B, i):
    a = d["accessors"][i]
    v = d["bufferViews"][a["bufferView"]]
    t, k = np.dtype(KIND[a["componentType"]]), WIDE[a["type"]]
    return np.ndarray((a["count"], k), t, B, v.get("byteOffset", 0) + a.get("byteOffset", 0), (v.get("byteStride", 0) or t.itemsize * k, t.itemsize)).copy()


def model(path):
    """points, triangles and the paint at each point of a GLB with one mesh"""
    from PIL import Image
    d, B = read(path)
    parts = [(m, p) for m in d["meshes"] for p in m["primitives"]]
    if d.get("skins"):
        raise Unfit("this model has a skeleton already")
    if len(parts) != 1:
        raise Unfit(f"the rig step takes a model of one piece, as `make` writes it; this one has {len(parts)}")
    holder = next(n for n in d["nodes"] if "mesh" in n)
    if any(k in holder for k in ("translation", "rotation", "scale", "matrix")):
        raise Unfit("the model is moved or turned inside its file; apply that to its points first")
    q = parts[0][1]
    P = values(d, B, q["attributes"]["POSITION"]).astype(float)
    F = values(d, B, q["indices"]).reshape(-1, 3).astype(int)
    C = np.full((len(P), 3), 170.)
    tex = d["materials"][q["material"]].get("pbrMetallicRoughness", {}).get("baseColorTexture") if "material" in q else None
    if tex and "TEXCOORD_0" in q["attributes"]:
        U = values(d, B, q["attributes"]["TEXCOORD_0"])
        v = d["bufferViews"][d["images"][d["textures"][tex["index"]]["source"]]["bufferView"]]
        o = v.get("byteOffset", 0)
        im = np.asarray(Image.open(io.BytesIO(B[o:o + v["byteLength"]])).convert("RGB"))
        h, w = im.shape[:2]
        C = im[np.clip((U[:, 1] % 1 * h).astype(int), 0, h - 1), np.clip((U[:, 0] % 1 * w).astype(int), 0, w - 1)].astype(float)
    if abs(P[:, 1].min()) > .03 * np.ptp(P[:, 1]):
        raise Unfit("the model does not stand on the ground (its lowest point must be at y = 0)")
    return dict(P=P, F=F, C=C, d=d, B=B)


def guess(P):
    """first places for the joints, from the outline alone. They are a start: a person or Claude looks at them on PLAN.jpg and moves what is off."""
    H = P[:, 1].max()
    J = {}

    def centre(p, r=.055):
        """the middle of the limb around a guessed place"""
        for _ in range(3):
            near = P[(np.abs(P[:, 1] - p[1]) < .02 * H) & (np.hypot(P[:, 0] - p[0], P[:, 2] - p[2]) < r * H)]
            if len(near) < 8:
                break
            p = np.array([(near[:, 0].min() + near[:, 0].max()) / 2, p[1], (near[:, 2].min() + near[:, 2].max()) / 2])
        return p

    def middle(y):
        near = P[np.abs(P[:, 1] - y * H) < .015 * H]
        near = near[np.abs(near[:, 0]) < .11 * H] if (np.abs(near[:, 0]) < .11 * H).sum() > 8 else near
        return np.array([0., y * H, float(np.median(near[:, 2])) if len(near) else 0.])
    for k, y in zip(TRUNK + ["head_end"], (.55, .61, .665, .72, .785, .845, .875, .90, 1.)):
        J[k] = middle(y)
    for s, sg in (("L", 1), ("R", -1)):
        side = P[P[:, 0] * sg > 0]
        low = side[side[:, 1] < .05 * H]
        ankle = side[np.abs(side[:, 1] - .07 * H) < .02 * H]
        ax, az = (float(np.median(ankle[:, 0])), float(np.median(ankle[:, 2]))) if len(ankle) else (sg * .07 * H, 0.)
        J[f"foot.{s}"] = np.array([ax, .065 * H, az])
        front = low[np.abs(low[:, 0] - ax) < .08 * H]
        tip = front[np.argmax(front[:, 2])] if len(front) else np.array([ax, 0, az + .12 * H])
        J[f"toe_end.{s}"] = np.array([tip[0], .01 * H, tip[2]])
        J[f"toe.{s}"] = np.array([ax + (tip[0] - ax) * .6, .022 * H, az + (tip[2] - az) * .6])
        hip = np.array([sg * max(.045 * H, abs(ax) * .6), .53 * H, J["spine"][2]])
        J[f"thigh.{s}"] = hip
        J[f"shin.{s}"] = centre(np.array([hip[0] * .4 + ax * .6, .345 * H, az * .5 + hip[2] * .5]))
        # the hand is far out and low, but never inside the leg: what is nearer than the leg's own outside is left out
        leg = side[(np.abs(side[:, 1] - .2 * H) < .03 * H) & (np.abs(side[:, 0] - ax) < .08 * H)]
        rim = np.abs(leg[:, 0]).max() if len(leg) else abs(ax)
        reach = side[(side[:, 1] > .22 * H) & (side[:, 1] < .9 * H) & (side[:, 0] * sg > rim + .035 * H)]
        reach = reach if len(reach) > 20 else side[side[:, 1] > .3 * H]
        end = reach[np.argmax(reach[:, 0] * sg - .45 * reach[:, 1])]
        top = np.array([sg * .10 * H, .805 * H, J["spine.003.001"][2]])
        way = end - top
        J[f"shoulder.{s}"] = np.array([sg * .03 * H, .815 * H, top[2]])
        J[f"upper_arm.{s}"], J[f"hand_end.{s}"] = top, end
        J[f"forearm.{s}"], J[f"hand.{s}"] = centre(top + way * .42), centre(top + way * .79, .04)
    return {k: [round(float(x), 4) for x in J[k]] for k in POINTS}


def sound(J, H):
    """joints.json as places; stops where a place is missing or cannot be right"""
    missing = [k for k in POINTS if k not in J]
    if missing:
        raise Unfit("joints.json does not name: " + ", ".join(missing))
    J = {k: np.array(J[k], float) for k in POINTS}
    bad = [k for k, v in J.items() if v.shape != (3,) or not np.isfinite(v).all() or not -.05 * H <= v[1] <= 1.05 * H]
    bad += [k for k in NAMES if np.linalg.norm(J[END[k]] - J[k]) < .004 * H]
    for s, sg in (("L", 1), ("R", -1)):
        if (J[f"thigh.{s}"][0] - J["spine"][0]) * sg <= 0:
            bad.append(f"thigh.{s} (the model's own left is at +x)")
        for a, b in (("thigh", "shin"), ("shin", "foot")):
            if J[f"{a}.{s}"][1] <= J[f"{b}.{s}"][1]:
                bad.append(f"{b}.{s} (stands higher than {a}.{s})")
    if bad:
        raise Unfit("these places cannot be right: " + ", ".join(dict.fromkeys(bad)))
    return J
