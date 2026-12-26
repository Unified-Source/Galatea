"""The rig step on a figure made of tubes. No card and no Blender. `python -I tests/test_rig.py` (some seconds).

What must never break: mesh and pictures stay as they were, every point of the skin is held wholly, a movement that repeats closes,
no foot goes through the ground, the step does not bind before a person has looked, and an unfit model or joint stops with a sentence.
"""
import contextlib
import io
import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

CODE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE), str(CODE / "rig")]
import numpy as np

import bind
import bones
import clips
import draw
import moves
import rig


def tube(a, b, r, n=12, rings=14):
    """a closed tube from a to b"""
    a, b = np.array(a, float), np.array(b, float)
    d = (b - a) / np.linalg.norm(b - a)
    u = np.cross(d, [0, 0, 1.] if abs(d[2]) < .9 else [1., 0, 0])
    u /= np.linalg.norm(u)
    v, t = np.cross(d, u), np.arange(n) / n * 2 * np.pi
    P = [a + (b - a) * k / (rings - 1) + r * (np.cos(q) * u + np.sin(q) * v) for k in range(rings) for q in t] + [a, b]
    F = []
    for k in range(rings - 1):
        for i in range(n):
            p, q, r_, s = k * n + i, k * n + (i + 1) % n, (k + 1) * n + i, (k + 1) * n + (i + 1) % n
            F += [[p, q, s], [p, s, r_]]
    for i in range(n):
        F += [[len(P) - 2, (i + 1) % n, i], [len(P) - 1, (rings - 1) * n + i, (rings - 1) * n + (i + 1) % n]]
    return np.array(P), np.array(F)


def man():
    """1.8 m high, arms a little away from the body, looks along +z"""
    parts = [tube((0, .9, 0), (0, 1.5, 0), .13), tube((0, 1.5, 0), (0, 1.6, 0), .05), tube((0, 1.58, 0), (0, 1.8, 0), .09)]
    for s in (1, -1):
        parts += [tube((s * .1, .95, 0), (s * .1, .07, 0), .06, rings=30), tube((s * .1, .045, -.05), (s * .1, .045, .17), .045), tube((s * .15, 1.45, 0), (s * .45, .85, .02), .045, rings=26)]
    P, F, n = [], [], 0
    for p, f in parts:
        P.append(p)
        F.append(f + n)
        n += len(p)
    P = np.concatenate(P)
    P[:, 1] -= P[:, 1].min()
    return P, np.concatenate(F)


def write(path, P, F, node=None):
    p, f = P.astype("<f4").tobytes(), F.astype("<u4").tobytes()
    d = dict(asset=dict(version="2.0"), scene=0, scenes=[dict(nodes=[0])], nodes=[dict(mesh=0, **(node or {}))], meshes=[dict(primitives=[dict(attributes=dict(POSITION=0), indices=1)])],
             buffers=[dict(byteLength=len(p) + len(f))], bufferViews=[dict(buffer=0, byteOffset=0, byteLength=len(p)), dict(buffer=0, byteOffset=len(p), byteLength=len(f))],
             accessors=[dict(bufferView=0, componentType=5126, count=len(P), type="VEC3", min=P.min(0).tolist(), max=P.max(0).tolist()), dict(bufferView=1, componentType=5125, count=F.size, type="SCALAR")])
    j = json.dumps(d).encode()
    j += b" " * (-len(j) % 4)
    Path(path).write_bytes(struct.pack("<4sIIII", b"glTF", 2, 28 + len(j) + len(p + f), len(j), 0x4E4F534A) + j + struct.pack("<II", len(p + f), 0x004E4942) + p + f)


class Rig(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.old = os.environ.get("GALATEA_OUT")
        os.environ["GALATEA_OUT"] = str(cls.root / "out")
        full = draw.view  # the pictures are drawn with few points here: nobody looks at them, and drawing takes most of the time
        few = patch.object(draw, "view", lambda *a, **k: full(*a[:7], **{**k, "N": 3000}))
        few.start()
        cls.addClassCleanup(few.stop)
        cls.P, cls.F = man()
        write(cls.root / "man.glb", cls.P, cls.F)
        cls.codes = [cls.say("man.glb")[0]]
        cls.before = sorted(p.name for p in (cls.root / "out/rig/man").iterdir())
        cls.codes.append(cls.say("man", "--joints-right")[0])
        cls.W = cls.root / "out/rig/man"

    @classmethod
    def tearDownClass(cls):
        os.environ.pop("GALATEA_OUT") if cls.old is None else os.environ.__setitem__("GALATEA_OUT", cls.old)
        cls.tmp.cleanup()

    @classmethod
    def say(cls, what, *more):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            code = rig.main([str(cls.root / what) if what.endswith(".glb") else what, *more])
        return code, out.getvalue()

    def test_stops_for_a_look(self):
        self.assertEqual(self.codes, [0, 0])
        self.assertIn("PLAN.jpg", self.before)
        self.assertNotIn("man.glb", self.before)

    def test_guess_is_near(self):
        J = json.loads((self.W / "joints.json").read_text(encoding="utf-8"))["joints"]
        for s, sg in (("L", 1), ("R", -1)):
            self.assertLess(abs(J[f"foot.{s}"][0] - sg * .1), .03)
            self.assertLess(np.linalg.norm(np.array(J[f"hand_end.{s}"]) - [sg * .45, .85, .02]), .12)

    def test_mesh_stays(self):
        d, B = bones.read(self.W / "man.glb")
        q = d["meshes"][0]["primitives"][0]
        self.assertTrue(np.array_equal(bones.values(d, B, q["attributes"]["POSITION"]), self.P.astype("f4")))
        self.assertTrue(np.array_equal(bones.values(d, B, q["indices"]).reshape(-1, 3), self.F))
        self.assertEqual(len(d["skins"][0]["joints"]), 24)
        self.assertEqual({a["name"] for a in d["animations"]}, {"wait", "walk"})
        w = bones.values(d, B, q["attributes"]["WEIGHTS_0"])
        w = w / 255. if w.dtype == np.uint8 else w / 65535. if w.dtype == np.uint16 else w
        self.assertLess(abs(w.sum(1) - 1).max(), .01)

    def test_walk(self):
        m = bones.model(self.W / "model.glb")
        J = bones.sound(json.loads((self.W / "joints.json").read_text(encoding="utf-8"))["joints"], m["P"][:, 1].max())
        w = bind.weights(m["P"], m["F"], m["C"], J, None)
        R, X = moves.lay(moves.walk(), J)
        X = moves.stand(m["P"], w, R, X, J)
        low = [moves.skin(m["P"], w, R[t], X[t], J)[:, 1].min() for t in range(len(R))]
        self.assertGreater(min(low), -.01)
        self.assertLess(max(low), .03)
        self.assertGreater(moves.pace(X), .7)  # a calm walk of a person 1.8 m tall
        self.assertLess(moves.pace(X), 1.6)
        step = [abs(R[t] - R[t - 1]).max() for t in range(1, len(R))]
        self.assertLess(abs(R[0] - R[-1]).max(), 1.5 * max(step))  # from the last picture to the first is a step like the others
        self.assertLess(abs(moves.pace(moves.lay(moves.wait(), J)[1])), .02)
        left = R[:, bones.INDEX["thigh.L"]][:, 2, 1]
        self.assertGreater(np.ptp(left), .4)

    def test_unfit(self):
        write(self.root / "high.glb", self.P + [0, .5, 0], self.F)
        write(self.root / "moved.glb", self.P, self.F, dict(translation=[0, 1, 0]))
        (self.root / "none.glb").write_bytes(b"not a model at all, only words")
        for f, word in (("high.glb", "stand on the ground"), ("moved.glb", "moved or turned"), ("none.glb", "not a GLB")):
            code, said = self.say(f)
            self.assertEqual(code, 1, f)
            self.assertIn(word, said)
        self.assertIn("skeleton already", self.say(str(self.W / "man.glb"))[1])
        J = json.loads((self.W / "joints.json").read_text(encoding="utf-8"))["joints"]
        J["thigh.L"], J["thigh.R"] = J["thigh.R"], J["thigh.L"]
        with self.assertRaisesRegex(bones.Unfit, "own left"):
            bones.sound(J, 1.8)

    def test_names_of_others(self):
        limbs = [f"{b}.{s}" for s in "LR" for b in ("shoulder", "upper_arm", "forearm", "hand", "thigh", "shin", "foot", "toe")]
        for n, head, neck in ((6, "spine.005", "spine.004"), (7, "spine.006", "spine.004")):  # a plain Blender back, and Rigify's
            names = ["spine"] + [f"spine.{i:03d}" for i in range(1, n)] + ["head_end"] + limbs
            got = {k: names[i] for k, i in clips.match(names).items()}
            self.assertEqual((got["spine"], got["spine.001"], got["spine.005"], got["spine.004"]), ("spine", "spine.001", head, neck))
        mix = ["mixamorig:" + x for x in "Hips Spine Spine1 Spine2 Neck Head".split()] + [f"mixamorig:{s}{b}" for s in ("Left", "Right") for b in "Shoulder Arm ForeArm Hand UpLeg Leg Foot ToeBase".split()]
        got = {k: mix[i] for k, i in clips.match(mix).items()}
        self.assertEqual((got["spine"], got["spine.005"], got["thigh.L"], got["shin.R"], got["upper_arm.R"]), ("mixamorig:Hips", "mixamorig:Head", "mixamorig:LeftUpLeg", "mixamorig:RightLeg", "mixamorig:RightArm"))
        with self.assertRaisesRegex(bones.Unfit, "cannot place"):
            clips.match(["root", "a", "b"])

    def test_kept_joints(self):
        code, said = self.say("man.glb")
        self.assertEqual(code, 1)
        self.assertIn("--again", said)


if __name__ == "__main__":
    unittest.main()
