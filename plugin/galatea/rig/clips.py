"""A clip made by somebody else, on another skeleton of a person -> a movement as moves.py knows it."""
import re
import subprocess

import numpy as np
from scipy.spatial.transform import Rotation as Ro

import places
from bones import NAMES, POINTS, Unfit

# our joint: the names other skeletons give it, letters only, without left and right
SAME = {"spine": "hips hip pelvis root", "spine.001": "spine spine1 spine01 spinelower abdomen lowerback", "spine.002": "spine1 spine2 spine02 spine01 spine03 chest",
        "spine.003": "spine2 spine3 spine4 spine03 spine04 spine05 upperchest chest2 chest", "spine.004": "neck neck1 neck01", "spine.005": "head",
        "shoulder": "shoulder clavicle collar", "upper_arm": "arm upperarm uparm", "forearm": "forearm lowerarm elbow lowarm", "hand": "hand wrist",
        "thigh": "upleg thigh upperleg hip upleg", "shin": "leg calf shin lowerleg knee lowleg", "foot": "foot ankle", "toe": "toebase ball toe toes"}


def tidy(n):
    """'mixamorig:LeftForeArm' -> ('L', 'forearm')"""
    s = re.sub(r"^.*[:|]", "", n)
    s = re.sub(r"^(mixamorig\d*_?|bip\d*[ _]|def-|j_bip_[lrc]_)", lambda m: {"l": "l_", "r": "r_"}.get(m[0].lower()[-2:-1], "") if m[0].lower().startswith("j_") else "", s, flags=re.I)
    side = ""
    for pat, sd in ((r"left", "L"), (r"right", "R"), (r"(?:^|[ _.\-])l(?=$|[ _.\-])", "L"), (r"(?:^|[ _.\-])r(?=$|[ _.\-])", "R")):
        if not side and re.search(pat, s, re.I):
            side, s = sd, re.sub(pat, "", s, count=1, flags=re.I)
    return side, re.sub(r"[^a-z0-9]", "", s.lower())


def numbered(names):
    """Blender's own way to name a back: spine, spine.001, spine.002 ... from the hips up to the head, without a word for neck and head"""
    row = {}
    for i, n in enumerate(names):
        m = re.fullmatch(r"(?:DEF-|ORG-)?spine(?:\.(\d{3}))?", n)
        if m:
            row.setdefault(int(m[1] or 0), i)
    if 0 not in row or len(row) < 5 or any(tidy(n)[1] in ("hips", "pelvis", "head") for n in names):
        return {}
    row = [row[k] for k in sorted(row)]
    got = {"spine": row[0], "spine.005": row[-1]}
    neck = row[4:-1] or row[-2:-1]  # Rigify: four for the trunk, then the neck, then the head
    got["spine.004"] = neck[0]
    for k, i in zip(("spine.001", "spine.002", "spine.003"), [i for i in row[1:-1] if i not in neck]):
        got[k] = i
    return got


def match(names):
    """which bone of the file is which of our joints -> {ours: number in the file}"""
    if set(NAMES) <= set(names):
        return {k: names.index(k) for k in NAMES}
    have = {}
    for i, n in enumerate(names):
        have.setdefault(tidy(n), i)
    got = numbered(names)
    for k in NAMES:
        if k in got:
            continue
        b, _, s = k.partition(".") if k[-2:] in (".L", ".R") else (k, "", "")
        for word in SAME.get(b, "").split():
            i = have.get((s, word))
            if i is not None and i not in got.values():
                got[k] = i
                break
    must = ["spine", "spine.005"] + [f"{b}.{s}" for b in ("upper_arm", "forearm", "hand", "thigh", "shin", "foot") for s in "LR"]
    lost = [k for k in must if k not in got]
    if lost:
        raise Unfit("the movement's skeleton has bones I cannot place: nothing found for " + ", ".join(lost) + ". Its bones are: " + ", ".join(names[:80]))
    return got


def read(path, work, action=None):
    f = work / "clip.npz"
    f.unlink(missing_ok=True)
    r = subprocess.run([str(places.blender()), "--background", "--factory-startup", "--disable-autoexec", "--python-exit-code", "1", "--python",
                        str(places.CODE / "rig/clip_bl.py"), "--", str(path), str(f), *([action] if action else [])],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    if not f.is_file():
        said = [x[6:] for x in (r.stdout + r.stderr).splitlines() if x.startswith("STOP: ")]
        raise Unfit(said[0] if said else "Blender could not read the movement:\n" + (r.stdout + r.stderr)[-1200:])
    return movement(np.load(f))


def movement(z):
    names = [str(x) for x in z["names"]]
    got = match(names)
    C = np.array([[1., 0, 0], [0, 0, 1], [0, -1, 0]])  # Blender's z up -> y up, the front at +z
    H, T = z["heads"] @ C.T, z["tails"] @ C.T
    rows = C @ z["rows"][:, :, :3, :3] @ C.T
    way = z["rows"][:, :, :3, 3] @ C.T
    U = lambda i: np.linalg.svd(rows[:, i])  # some files carry a size in their bones
    turn = {}
    for k, i in got.items():
        u, _, v = U(i)
        turn[k] = u @ v
    at = {k: H[i] for k, i in got.items()}
    left = at["thigh.L"] - at["thigh.R"]
    yaw = -np.arctan2(-left[2], left[0])  # a skeleton that looks another way at rest is turned to the front
    Y = Ro.from_euler("y", yaw).as_matrix()
    at = {k: Y @ v for k, v in at.items()}
    turn = {k: Y @ v @ Y.T for k, v in turn.items()}
    end = {k: Y @ T[i] for k, i in got.items()}
    for s in "LR":
        at.setdefault(f"hand_end.{s}", at[f"hand.{s}"] + (at[f"hand.{s}"] - at[f"forearm.{s}"]) * .7)
        fore = np.array([0, -at[f"foot.{s}"][1] * .7, np.linalg.norm(at[f"shin.{s}"] - at[f"foot.{s}"]) * .3])
        at.setdefault(f"toe.{s}", at[f"foot.{s}"] + fore)
        at.setdefault(f"toe_end.{s}", at[f"toe.{s}"] + fore * [0, .2, .6])
    at.setdefault("head_end", end["spine.005"])
    R = np.zeros((len(rows), len(NAMES), 3, 3))
    from bones import PARENT, TRUNK
    for i, k in enumerate(NAMES):
        up = k
        while up not in turn:
            up = PARENT[up]
        R[:, i] = turn[up]
    known = [k for k in TRUNK + ["head_end"] if k in at]
    for k in POINTS:
        if k not in at:
            if k in TRUNK:
                n = TRUNK.index(k)
                a = max((q for q in known if q in TRUNK and TRUNK.index(q) < n), key=TRUNK.index)
                at[k] = at[a]
            else:
                at[k] = at[PARENT[k]]
    i = got["spine"]
    hips = np.einsum("tab,b->ta", rows[:, i], H[i]) + way[:, i] - H[i]
    return dict(heads=at, turns=R, hips=hips @ Y.T)
