"""the head pipeline without a picture, a card or Blender.   python -I tests/test_heads.py"""
import importlib
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

CODE = Path(__file__).resolve().parents[1]
HEADS = CODE / "heads"
sys.path[:0] = [str(HEADS), str(CODE)]
import places


class Names(unittest.TestCase):
    """a user's folder may be called José or Łódź"""

    def test_pictures_are_read_and_written_there(self):
        import cv2
        import numpy as np
        import pics
        with tempfile.TemporaryDirectory(suffix=" José Łódź") as d:
            im = np.zeros((9, 7, 3), "u1")
            im[2:5, 1:4] = (10, 120, 250)
            pics.imwrite(Path(d) / "é.png", im)
            self.assertTrue(np.array_equal(pics.imread(str(Path(d) / "é.png")), im))
            self.assertEqual(pics.imread(Path(d) / "é.png", 0).shape, (9, 7))
            pics.imwrite(Path(d) / "é.jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 88])
            self.assertEqual(pics.imread(Path(d) / "é.jpg").shape, (9, 7, 3))
            (Path(d) / "no.png").write_bytes(b"no picture")
            with self.assertRaises(SystemExit):
                pics.imread(Path(d) / "no.png")

    def test_no_part_uses_opencvs_own_way_to_the_disk(self):
        for f in CODE.rglob("*.py"):
            if f.name != Path(__file__).name:
                self.assertNotRegex(f.read_text(encoding="utf-8"), r"cv2\.(imread|imwrite)\(", f.name)

    def test_the_command_says_a_folder_right(self):
        with tempfile.TemporaryDirectory(suffix=" José") as d:
            env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
            said = subprocess.run([sys.executable, str(CODE / "galatea.py"), "doctor"], env=dict(env, GALATEA_HOME=d), capture_output=True).stdout
            self.assertIn("José", said.decode("utf-8"))


class Beard(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global np, eyes
        import eyes
        import numpy as np

    TN = {"L": 60.}

    def face(self):
        y, x = np.mgrid[.10:-.17:-.0005, -.08:.08:.0005]
        W = np.dstack([x, y, np.zeros_like(x)])
        L = np.full(x.shape, 60.)
        return W, L, np.ones(x.shape, bool)

    def test_a_short_beard_is_found_and_the_hair_above_it_is_not(self):
        W, L, ok = self.face()
        jaw = (W[..., 1] < -.07) & (W[..., 1] > -.13)
        L[jaw | (W[..., 1] > .005)] = 25.
        f = eyes.beard_on(L, W, ok, self.TN)
        self.assertGreater(f[(W[..., 1] < -.08) & (W[..., 1] > -.12)].min(), .9)
        self.assertEqual(f[W[..., 1] > .029].max(), 0)
        self.assertLess(f[(abs(W[..., 0]) < .03) & (abs(W[..., 1] + .058) < .002)].max(), .1)

    def test_the_hair_before_the_ears_thins_out_bit_by_bit(self):
        W, L, ok = self.face()
        L[abs(W[..., 0]) > .046] = 25.
        for thin, top in ((True, 0.), (False, .9)):
            f = eyes.beard_on(L, W, ok, self.TN, thin=thin)
            self.assertAlmostEqual(float(f[(W[..., 1] > .025) & (W[..., 1] < .03) & (abs(W[..., 0]) > .06)].max()), top, delta=.1)
        t = eyes.thins(np.arange(-.03, .04, .001))
        self.assertEqual((t[0], t[-1]), (1, 0))
        self.assertLess(-np.diff(t).min(), .05)  # no edge: never a twentieth of it in a millimetre

    def test_dark_brows_and_a_mole_are_no_beard(self):
        W, L, ok = self.face()
        L[(abs(W[..., 1] - .022) < .005) & (abs(abs(W[..., 0]) - .03) < .015)] = 20.
        L[np.hypot(W[..., 0] - .03, W[..., 1] + .07) < .003] = 20.
        L[np.hypot((abs(W[..., 0]) - .028) / .017, (W[..., 1] + .012) / .022) < 1] = 40.  # shaded eyes
        self.assertEqual(eyes.beard_on(L, W, ok, self.TN).max(), 0)


class Bust(unittest.TestCase):
    def test_the_line_across_the_shoulders_is_clean_and_closed(self):
        import bust
        import numpy as np
        y, x = np.mgrid[-.05:-.24:-.013, -.12:.121:.013]
        n, m = y.shape
        X = np.c_[x.ravel(), y.ravel(), 0 * x.ravel()]
        i = np.arange(n * m).reshape(n, m)
        a, b, c, d = i[:-1, :-1].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel(), i[:-1, 1:].ravel()
        P, N, U, G = bust.cut(X, np.tile([0, 0, 1.], (len(X), 1)), X[:, :2], np.r_[np.c_[a, b, c], np.c_[a, c, d]])
        e, k = np.unique(np.sort(np.concatenate([G[:, [0, 1]], G[:, [1, 2]], G[:, [2, 0]]]), 1), axis=0, return_counts=True)
        rim = np.unique(e[k == 1])
        rim = rim[P[rim, 1] < bust.FROM - .001]
        self.assertGreater(len(rim), 20)
        self.assertLess(np.abs(bust.inside(P[rim])).max(), 1e-4)
        np.testing.assert_allclose(U, P[:, :2], atol=1e-9)  # the picture stays where it was
        self.assertTrue((np.cross(P[G[:, 1]] - P[G[:, 0]], P[G[:, 2]] - P[G[:, 0]])[:, 2] > 0).all())  # no triangle turned over

    def test_the_back_ends_with_the_shoulders_and_the_chest_lower(self):
        import bust
        import numpy as np
        y = np.arange(-.23, -.10, .001)
        end = lambda z: y[bust.inside(np.c_[0 * y, y, 0 * y + z]) > 0].min()
        self.assertLess(end(-.02), -.21)
        self.assertGreater(end(-.14), -.18)


class Heads(unittest.TestCase):
    def modules(self, *names):
        return [importlib.import_module(n) for n in names]

    def test_the_free_net_is_whole_and_its_two_halves_match(self):
        b, = self.modules("base")
        self.assertEqual((len(b.b), len(b.Q), len(b.names)), (13380, 13378, 181))
        self.assertTrue((b.mir[b.mir] == range(13380)).all())
        self.assertLess(abs(b.B0 - b.B0[b.mir] * [-1, 1, 1]).max(), 1e-9)
        self.assertLess(abs(b.T - b.T[:, b.mir] * [-1, 1, 1]).max(), 1e-6)

    def test_every_step_of_the_head_command_has_its_script(self):
        t = (HEADS / "head.py").read_text(encoding="utf-8")
        names = set(re.findall(r'"([a-z]+\.py)"', t))
        self.assertGreater(len(names), 15)
        for n in names:
            self.assertTrue((HEADS / n).exists(), n)

    def test_a_camera_turned_to_the_side_sees_the_side(self):
        import numpy as np
        see, = self.modules("see")
        R = see.rot(np.pi / 2, 0, 0)
        self.assertTrue(np.allclose(R @ R.T, np.eye(3)))
        self.assertTrue(np.allclose(see.rot(0, 0, 0), np.eye(3)))
        nose = R @ [0, 0, 1.]
        self.assertLess(nose[0], -.99)  # in the profile her nose points to the left edge of the picture
        for a in ((.3, .1, -.2), (1.4, -.1, .1)):
            self.assertAlmostEqual(float(np.linalg.det(see.rot(*a))), 1.)

    def test_the_glb_that_is_written_reads_back(self):
        import json, struct, numpy as np
        g, = self.modules("glb")
        w = g.Glb()
        v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], "d")
        w.part("face", v, np.tile([0, 0, 1.], (3, 1)), v[:, :2], np.array([[0, 1, 2]]), {})
        p = Path(tempfile.mkdtemp()) / "a.glb"
        w.write(p)
        b = p.read_bytes()
        n = struct.unpack("<I", b[12:16])[0]
        j = json.loads(b[20:20 + n])
        self.assertEqual(struct.unpack("<I", b[8:12])[0], len(b))
        self.assertEqual(j["meshes"][0]["name"], "face")
        self.assertEqual(np.frombuffer(b[28 + n:], "<f4", 9).reshape(3, 3).tolist(), v.tolist())

    def test_the_skin_gain_goes_the_way_the_picture_is_off(self):
        import json, numpy as np
        from PIL import Image
        tone, = self.modules("tone")
        d = Path(tempfile.mkdtemp())
        (d / "views").mkdir()
        (d / "shot").mkdir()
        (d / "cams.json").write_text(json.dumps(dict(front=[0, 0, 0, 4454., 512., 595., .7])))
        Image.new("RGB", (1024, 1536), (200, 140, 100)).save(d / "views/front.png")
        Image.new("RGB", (900, 1100), (200, 140, 100)).save(d / "shot/front.png")
        self.assertTrue(np.allclose(tone.read(d, d / "shot")[2], 1))
        Image.new("RGB", (900, 1100), (220, 140, 80)).save(d / "shot/front.png")
        r = tone.read(d, d / "shot")[2]
        self.assertGreater(r[0], 1.1)
        self.assertAlmostEqual(r[1], 1)
        self.assertLess(r[2], .9)

    def test_a_side_view_in_another_light_gets_the_fronts_skin_and_a_near_one_is_left_alone(self):
        import numpy as np
        prep, = self.modules("prep")
        im = lambda c: np.full((1536, 1024, 3), c, "u1")
        tone = lambda a: prep.tone(a, (100, 400), (600, 900), 1.)
        want = tone(im((200, 140, 100)))
        near, far = im((204, 144, 106)), im((225, 185, 160))
        self.assertIs(prep.alike(near, tone(near), want, "side"), near)
        o = prep.alike(far, tone(far), want, "side")
        self.assertIsNot(o, far)
        self.assertTrue(np.allclose(tone(o), want, atol=1.))
        grey = im((200, 200, 200))
        self.assertIs(prep.alike(grey, tone(grey), want, "side"), grey)
        face = im((215, 215, 215))
        face[300:1200, 300:] = (200, 140, 100)
        face[700:760, 240:300] = (200, 140, 100)
        x, y = prep.nose(face, 1.)
        self.assertLess(abs(x - 240), 4)
        self.assertLess(abs(y - 730), 12)

    def test_the_neck_grows_to_the_width_asked_for_and_the_face_and_shoulders_stay(self):
        import numpy as np
        n, = self.modules("neck")
        t, y = np.meshgrid(np.linspace(0, 2 * np.pi, 180, endpoint=False), np.arange(-.240, -.030, .001))
        tube = np.c_[.047 * np.sin(t).ravel(),
                     y.ravel(), -.095 + .050 * np.cos(t).ravel()]
        g = np.arange(-.05, .051, .002)
        X, Y = np.meshgrid(g, np.arange(-.10, .05, .002))
        face = np.c_[X.ravel(), Y.ravel(), np.full(X.size, .01)]
        P = np.r_[tube, face]
        k = len(tube)
        a = n.widen(P, .112, .118)
        self.assertLess(abs(np.ptp(a[:k][abs(P[:k, 1] + .122) < .002, 0]) * 1e3 - 112), 3)
        self.assertLess(abs(n.across(a)[1] * 1e3 - 118), 3)
        self.assertEqual(abs(a - P)[k:].max(), 0)
        d = abs(a - P)[:k]
        self.assertLess(d[P[:k, 1] < -.193, 2].max(), 1e-9)
        self.assertLess(d[(P[:k, 1] < -.10) & (P[:k, 2] > -.046), 2].max(), .001)  # shoulders and throat
        self.assertLess(abs(n.widen(P, .080, n.across(P)[1]) - P).max(), .0015)  # never thinner than it was
        w = [np.ptp(a[:k][abs(P[:k, 1] - y) < .0011, 0]) for y in np.arange(-.080, -.160, -.004)]
        self.assertLess(max(p - q for p, q in zip(w, w[1:15])), .0004)
        self.assertLess(w[0], w[10] - .003)  # from the jaw down it only opens: no bulge under the jaw

    def test_the_ears_are_read_where_no_hair_hides_them(self):
        import cv2
        import numpy as np
        e, = self.modules("ears")
        on, sk = np.zeros((1536, 1024), "u1"), np.zeros((1536, 1024), "u1")
        cv2.ellipse(on, (512, 620), (290, 420), 0, 0, 360, 1, -1)
        for s in (-1, 1):
            cv2.ellipse(on, (512 + s * 310, 670), (60, 125), 0, 0, 360, 1, -1)
        sk[:] = on
        sk[:540] = 0  # hair
        got = e.painted(on > 0, sk > 0, 512.)
        for top, lobe, out in got:
            self.assertLess(abs(top - 545), 12)
            self.assertLess(abs(lobe - 795), 14)
            self.assertLess(abs(out - 370), 8)
        sk[:, 700:] = 0  # hair over the ear on one side
        left, right = e.painted(on > 0, sk > 0, 512.)
        self.assertIsNotNone(left)
        self.assertIsNone(right)

    def test_an_ear_moves_as_one_piece_and_leaves_no_fold_and_the_face_stays(self):
        import numpy as np
        from scipy.spatial import cKDTree
        e, base, subdiv = self.modules("ears", "base", "subdiv")
        used = np.unique(base.Q[(base.B0[base.Q][:, :, 1] > -.16).all(1)])
        at = np.full(len(base.B0), -1)
        at[used] = np.arange(len(used))
        P, Q = base.B0[used], at[base.Q[(base.B0[base.Q][:, :, 1] > -.16).all(1)]]
        seed = (abs(P[:, 0]) > .0665) & (P[:, 2] < -.058) & (P[:, 1] > -.088) & (P[:, 1] < .026)
        self.assertGreater(seed.sum(), 10)
        for _ in range(2):
            M, Q = subdiv.divide(Q, len(P))[:2]
            P = M @ P
        seed = np.r_[seed, np.zeros(len(P) - len(seed), bool)]
        mir = cKDTree(P).query(P * [-1, 1, 1])[1]
        E = e.Ear(P, Q, mir, seed)
        self.assertLess(abs(E.at() - P).max(), 2e-4)
        R = E.at(up=.010, back=.003, out=.006, size=1.08)
        ear = E.i[E.high > .6 * E.high.max()]
        self.assertGreater(len(ear), 10)
        self.assertLess(abs((R - P)[ear, 1].mean() - .010), .003)
        self.assertEqual(abs(R - P)[P[:, 2] > -.008].max(), 0)
        self.assertLess(abs(R[mir] * [-1, 1, 1] - R).max(), 1e-4)
        F = np.concatenate([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]])
        n = lambda V: np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        a, b = n(P), n(R)
        turned = (a * b).sum(1) < .5 * np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
        self.assertLess(turned.sum(), 30)

    def test_a_neck_much_thicker_than_the_nets_comes_straight_down_beside_the_jaw_and_has_no_crease(self):
        import numpy as np
        n, = self.modules("neck")
        h, a = np.arange(-.240, -.0205, .001), 180
        t, y = np.meshgrid(np.linspace(0, 2 * np.pi, a, endpoint=False), h)
        P = np.c_[.047 * np.sin(t).ravel(), y.ravel(), -.095 + .050 * np.cos(t).ravel()]
        i = np.arange(len(h) * a).reshape(len(h), a)
        j = np.roll(i, -1, 1)
        F = np.r_[np.c_[i[:-1].ravel(), j[:-1].ravel(), j[1:].ravel()], np.c_[i[:-1].ravel(), j[1:].ravel(), i[1:].ravel()]]
        N = n.widen(P, .130, .128, F)
        wide = np.array([np.ptp(N[abs(P[:, 1] - v) < .0006, 0]) for v in np.arange(-.078, -.150, -.004)]) * 1e3
        self.assertLess(np.ptp(wide), 5)  # straight
        self.assertLess(abs(wide.mean() - 129), 3)
        self.assertLess(abs(N - P)[n.under(P) < -.0125, 0].max(), 1e-9)  # jaw and ear are not widened
        x = N[i[:, 45], 0]  # one line down the side: no kink in it
        self.assertLess(abs(np.diff(x, 2))[abs(h[1:-1] + .085) < .045].max(), .00012)
        self.assertLess(abs(n.widen(P, .100, .102, F) - n.widen(P, .100, .102)).max(), 1e-12)  # an ordinary neck is as before

    def test_the_neck_is_read_under_a_beard_and_its_nape_from_the_side(self):
        import numpy as np
        n, see, eyes = self.modules("neck", "see", "eyes")
        t, y = np.meshgrid(np.linspace(0, 2 * np.pi, 180, endpoint=False), np.arange(-.240, -.030, .001))
        P = np.c_[.047 * np.sin(t).ravel(), y.ravel(), -.095 + .050 * np.cos(t).ravel()]
        skin, dark, plain = (200, 140, 100), (32, 26, 24), (205, 205, 208)
        front, side = [0., 0, 0, 4454., 512., 595., .7], [np.pi / 2, 0, 0, 4454., 60., 595., .7]
        im = np.full((1536, 1024, 3), plain, "u1")
        im[300:800, 220:800] = skin
        im[800:960, 220:800] = dark  # a beard from ear to ear
        px = lambda mm: int(mm / 1e3 * front[3] / (1 + .095 * front[6]))  # a cut through the neck's middle
        im[960:1240, 512 - px(62):512 + px(62)] = skin
        tone = eyes.lab(im)[500, 500]
        tone = dict(L=float(tone[0]), hue=float(np.degrees(np.arctan2(tone[2], tone[1]))), rel=float(np.hypot(*tone[1:]) / tone[0]), a=float(tone[1]))
        wide, rows = n.painted(im, tone, front, P)
        self.assertGreater(min(rows), 20)
        self.assertLess(abs(wide * 1e3 - 124), 4)
        q = P @ see.rot(*side[:3]).T
        own = side[4] + (side[3] * q[:, 0] / (1 - q[:, 2] * side[6]))[abs(P[:, 0]) < .03].max()
        im = np.full((1536, 1024, 3), plain, "u1")
        im[500:1300, 100:int(own + 90)] = skin
        self.assertLess(abs(n.behind(im, tone, side, P) * 1e3 - 90 / 4.454), 1.5)
        im[500:1300, int(own):int(own + 90)] = dark  # hair down the nape: nothing is known
        self.assertIsNone(n.behind(im, tone, side, P))

    def test_a_yes_never_passes_on_to_a_new_shape(self):
        import head
        with tempfile.TemporaryDirectory() as d, patch.object(head, "folder", lambda n: Path(d) / n):
            with self.assertRaisesRegex(head.Stop, "somebody has looked at"):
                head.head("ada", ["a.png", "b.png", "c.png"], approved=True)
            H = Path(d) / "ada"
            H.mkdir(exist_ok=True)
            head.settings(H, shape_approved=True)
            with patch.object(head, "shape", lambda *a: None), patch.object(head, "finish", lambda *a: None):
                head.head("ada", first="neck")  # the shape is worked on again
            self.assertFalse(head.settings(H)["shape_approved"])

    def test_the_depths_round_the_eyes_are_those_of_the_free_face(self):
        import numpy as np
        o, = self.modules("orbit")
        z = np.load(HEADS / "orbit.npz")["z"]
        self.assertLess(abs(o.grid(o.free()) - z).max(), 1e-6)  # nobody's own face is in the table

    def test_the_skin_round_the_eyes_is_held_near_a_measured_surface_and_the_rest_stays(self):
        import numpy as np
        from scipy.interpolate import RegularGridInterpolator
        o, = self.modules("orbit")
        z = np.load(HEADS / "orbit.npz")["z"]
        X, Y = np.meshgrid(np.arange(.008, .070, .001), np.arange(-.064, .054, .001), indexing="ij")
        a, b = X.shape
        R = RegularGridInterpolator((o.GX, o.GY), z.astype("d"))(np.c_[X.ravel(), Y.ravel()])
        i = np.arange(a * b).reshape(a, b)
        Q = np.c_[i[:-1, :-1].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel(), i[:-1, 1:].ravel()]
        P = np.c_[X.ravel(), Y.ravel(), R]
        lids = np.array([i[23, 65]])
        self.assertLess(abs(o.hold(P, Q, lids, z)[1]).max(), 1e-6)
        deep = P - [0, 0, .004]
        N, m = o.hold(deep, Q, lids, z)
        c = i[25, 44]
        self.assertGreater(N[c, 2] - deep[c, 2], .0015)
        self.assertLess(m.max(), .0045)
        self.assertLess(abs(m[(X.ravel() > .062) | (Y.ravel() < -.056)]).max(), .0008)
        self.assertLess(abs(m[lids]).max(), .0008)

    def test_the_middle_of_an_iris_is_found_though_the_lid_hides_its_top(self):
        import numpy as np, cv2
        e, = self.modules("eyes")
        im = np.full((1536, 1024, 3), (205, 150, 120), "u1")
        y, x = np.mgrid[0:1536, 0:1024]
        at = {
            "r": (378., 590.),
            "l": (654., 590.)
        }
        st = {}
        for k, (X, Y) in at.items():
            slit = (np.abs(x - X) < 58) & (y > Y - 10) & (y < Y + 24)
            im[slit] = (225, 220, 215)
            disc = (np.hypot(x - X, y - Y) < 26) & slit
            im[disc] = (70, 45, 30)
            st[k] = [X, float(y[disc].mean()), 26.]  # what a reader of dark pixels finds: too low
        self.assertGreater(st["l"][1] - 590, 4)
        m = e.middle(cv2.GaussianBlur(im, (0, 0), 1.2), st)
        for k in "lr":
            self.assertLess(abs(m[k][0] - at[k][0]), 1)
            self.assertLess(abs(m[k][1] - 590), 1.5)
        flat = np.full((1536, 1024, 3), 128, "u1")
        self.assertEqual(e.middle(flat, st), st)  # nothing to see: nothing changed

    def test_a_dark_corner_beside_a_dim_eye_is_not_taken_for_the_eye(self):
        import cv2
        import numpy as np
        eyes = self.modules("eyes")[0]
        im = np.full((1536, 1024, 3), 205, np.uint8)
        cv2.ellipse(im, (512, 700), (270, 400), 0, 0, 360, (120, 78, 52), -1, cv2.LINE_AA)
        for x, white in ((386, (70, 70, 70)), (638, (214, 208, 200))):  # the left one of the picture lies in shade
            cv2.ellipse(im, (x, 605), (56, 24), 0, 0, 360, white, -1, cv2.LINE_AA)
            cv2.circle(im, (x, 605), 23, (48, 32, 24), -1, cv2.LINE_AA)
            cv2.ellipse(im, (x, 540), (85, 16), 0, 0, 360, (30, 22, 20), -1, cv2.LINE_AA)
        cv2.line(im, (410, 880), (614, 880), (80, 40, 36), 10, cv2.LINE_AA)
        cv2.circle(im, (310, 605), 24, (20, 16, 14), -1, cv2.LINE_AA)  # lashes and shade at its outer corner, with a light spot beside them
        cv2.ellipse(im, (272, 605), (14, 18), 0, 0, 360, (214, 208, 200), -1, cv2.LINE_AA)
        o = eyes.front(cv2.GaussianBlur(im, (0, 0), 1.6))
        self.assertAlmostEqual(o["r_iris"][0], 386, delta=3)
        self.assertAlmostEqual(o["l_iris"][0], 638, delta=4)

    def test_a_pale_iris_does_not_lose_to_the_shaded_corner_of_the_eye(self):
        import cv2
        import numpy as np
        eyes = self.modules("eyes")[0]
        im = np.full((768, 512, 3), 200, np.uint8)
        cv2.ellipse(im, (256, 350), (135, 200), 0, 0, 360, (205, 150, 110), -1, cv2.LINE_AA)
        for x, side in ((208, 1), (304, -1)):
            cv2.ellipse(im, (x, 280), (24, 10), 0, 0, 360, (222, 214, 206), -1, cv2.LINE_AA)
            cv2.circle(im, (x, 280), 9, (120, 118, 92), -1, cv2.LINE_AA)
            cv2.circle(im, (x, 280), 3, (20, 18, 16), -1, cv2.LINE_AA)
        l = eyes.lab(cv2.GaussianBlur(im, (0, 0), 1.))
        a, b = (219., 280., 9., 6.), (300., 280., 5.5, 12.)  # as they were read on a painted face: one on the corner of the eye, one on the pupil
        u, v = eyes.settle(l, a, b)
        for e, x in ((u, 208), (v, 304)):
            self.assertAlmostEqual(e[0], x, delta=1.5)
            self.assertAlmostEqual(e[2], 9, delta=1.6)
        right = [eyes.limbus(l[..., 0], x, 280, 9.5, .85, 1.15) for x in (208, 304)]
        self.assertEqual(eyes.settle(l, *right), tuple(right))  # what is right stays to the last digit

    def test_the_mouth_ends_where_the_lips_end_though_the_line_between_them_fades(self):
        import cv2
        import numpy as np
        eyes = self.modules("eyes")[0]
        im = np.full((1536, 1024, 3), (205, 160, 120), np.uint8)
        cv2.ellipse(im, (516, 900), (120, 34), 0, 0, 360, (190, 105, 105), -1, cv2.LINE_AA)
        line = [[x, 900.] for x in range(436, 630, 6)]
        ends = np.array([436., 900.]), np.array([632., 900.])  # 18 mm short on the left, right on the other side
        (a, b), more = eyes.lips(im, line, ends)
        self.assertAlmostEqual(a[0], 398, delta=6)
        self.assertAlmostEqual(a[1], 900, delta=3)
        self.assertIs(b, ends[1])
        self.assertGreater(more[0], 7)
        self.assertEqual(more[1], 0)
        plain = np.full_like(im, (205, 160, 120))
        self.assertIs(eyes.lips(plain, line, ends)[0][0], ends[0])  # lips of the skin's colour: what was read stands

    def test_a_nose_with_a_hidden_edge_is_measured_from_the_other_one(self):
        t, = self.modules("trim")
        l, r = [[590., 700.], [594., 730.]], [[440., 700.], [436., 730.]]
        self.assertAlmostEqual(t.painted_nose(dict(l_wing=l, r_wing=r), 516.), 158.)
        self.assertAlmostEqual(t.painted_nose(dict(l_wing=l), 516.), 156.)
        self.assertAlmostEqual(t.painted_nose(dict(r_wing=r), 516.), 160.)
        self.assertIsNone(t.painted_nose({}, 516.))
        self.assertIsNone(t.painted_nose(dict(l_wing=[[530., 700.]]), 516.))  # an edge in the middle of the face is none

    def test_a_corner_that_shade_cut_short_takes_the_place_of_the_other_eyes(self):
        eyes = self.modules("eyes")[0]
        l, r = [653.75, 595.5, 26.], [378.25, 595.5, 26.]
        p = dict(l_in=[591.9, 611.6], r_in=[419.9, 602.1], l_out=[708.2, 597.4], r_out=[317.1, 597.4])  # 17.0 and 21.6 mm from the middle
        self.assertEqual(eyes.corners(p, l, r), ["r_in"])
        self.assertAlmostEqual(p["r_in"][0], 2 * 516 - 591.9, delta=.11)
        self.assertAlmostEqual(p["r_in"][1], 611.6, delta=.11)
        self.assertEqual(p["l_in"], [591.9, 611.6])
        even = dict(l_in=[590.4, 615.4], r_in=[441.6, 615.4], l_out=[708., 601.6], r_out=[324., 602.7])
        was = json.loads(json.dumps(even))
        self.assertEqual(eyes.corners(even, l, r), [])
        self.assertEqual(even, was)
        wild = dict(l_in=[520., 611.], r_in=[441.6, 615.4], l_out=[708., 601.6], r_out=[324., 602.7])  # a mask that ran out over the nose is no corner
        self.assertEqual(eyes.corners(wild, l, r), ["l_in"])
        self.assertAlmostEqual(wild["l_in"][0], 590.4, delta=.11)

    def test_a_beard_is_seen_and_a_shaved_chin_with_a_shaded_throat_is_none(self):
        import cv2
        import numpy as np
        eyes = self.modules("eyes")[0]
        tn = dict(L=48.)
        shaved = np.full((1536, 1024), 85., "f")
        cv2.ellipse(shaved, (516, 700), (290, 400), 0, 0, 360, 48., -1)
        cv2.rectangle(shaved, (330, 1000), (700, 1535), 48., -1)
        throat = shaved.copy()
        cv2.ellipse(throat, (516, 1170), (150, 60), 0, 0, 360, 27., -1)  # shade under the chin
        self.assertFalse(eyes.bearded(throat, tn, 890, 516))
        beard = shaved.copy()
        cv2.ellipse(beard, (516, 1150), (170, 60), 0, 0, 360, 38., -1)  # shade on the throat, far lighter than hair
        cv2.rectangle(beard, (100, 1200), (930, 1535), 12., -1)  # a dark shirt
        cv2.rectangle(beard, (500, 1100), (530, 1210), 12., -1)  # and a dark cord from it up to the beard
        cv2.ellipse(beard, (516, 940), (230, 170), 0, 0, 360, 15., -1)
        self.assertTrue(eyes.bearded(beard, tn, 890, 516))
        g = np.where(beard > 80, 0., 40.).astype("f")
        m = eyes.beard(beard, tn, 890, g)
        self.assertTrue(m[1050, 516] and m[900, 330])
        self.assertFalse(m[1150, 600] or m[1250, 516] or m[700, 516] or m[900, 900])

    def test_the_lower_lip_rises_from_the_line_of_the_mouth_without_a_wall(self):
        import numpy as np
        t, = self.modules("trim")
        g = np.arange(0, .0231, .0005)
        d = np.arange(0, .0141, .00025)
        X, D = np.meshgrid(g, d, indexing="ij")
        wall = .0015
        Z = np.where(D < wall, .010, .010 + .003 * np.sin(np.clip((D - wall) / .005, 0, 1) * np.pi / 2))
        P = np.c_[X.ravel(), -.064 - D.ravel(), Z.ravel()]
        i = np.arange(P.shape[0]).reshape(X.shape)
        seL, loB = i[:, 0], i[:, 44]
        A, m = t.under(P, seL, loB)
        q = A[i[10]][:, 2]
        self.assertGreater(m, .0008)
        self.assertEqual(abs(A[:, :2] - P[:, :2]).max(), 0)
        self.assertEqual(abs(A[seL] - P[seL]).max(), 0)
        self.assertLess(P[i[10], 2][4] - q[0], 1e-9)
        self.assertGreater(q[4] - q[0], .0006)
        self.assertGreater(np.diff(q[:16]).min(), -2e-5)
        self.assertLess(abs(A - P)[i[10, 20:]].max(), 1e-9)

    def test_the_corner_is_evened_and_the_lips_stay_closed(self):
        import numpy as np
        t, = self.modules("trim")
        g = np.arange(-.012, .0121, .0005)
        c = np.array([.025, -.064, .002])
        n = len(g)
        up = np.array([(c[0] + a, c[1] + b,
                        c[2] + .0012 * np.exp(-((a - .001)**2 + (b + .0005)**2) / .0012**2)) for a in g
                       for b in g[g >= 0]])
        lo = up * [1, 1, 1]
        k = len(g[g >= 0])
        lo = np.array([(c[0] + a, c[1] + b,
                        c[2] + .0012 * np.exp(-((a - .001)**2 + (b + .0005)**2) / .0012**2)) for a in g
                       for b in -g[g >= 0]])
        P = np.r_[up, lo]
        I = np.arange(n * k).reshape(n, k)
        f = lambda o: np.r_[np.c_[I[:-1, :-1].ravel(), I[1:, :-1].ravel(), I[1:, 1:].ravel()], np.c_[
            I[:-1, :-1].ravel(), I[1:, 1:].ravel(), I[:-1, 1:].ravel()]] + o
        F = np.r_[f(0), f(n * k)]
        s = I[g <= 1e-9, 0]
        seam = np.r_[s, s + n * k]
        A = t.corner(P, F, c, seam, 60)
        self.assertLess(np.linalg.norm(A[s] - A[s + n * k], axis=1).max(), 2e-5)
        self.assertGreater(P[:, 2].max() - A[:, 2].max(), .0002)
        far = np.linalg.norm(P - c, axis=1) > .014
        self.assertLess(abs(A - P)[far].max(), 1e-9)


class Portraits(unittest.TestCase):
    """what is said about a picture that cannot work; the good pictures are in test_sample.py"""
    def setUp(self):
        import cv2
        import numpy as np
        self.cv2, self.np, self.t = cv2, np, tempfile.TemporaryDirectory()
        self.at = Path(self.t.name)

    def tearDown(self):
        self.t.cleanup()

    def write(self, name, im):
        self.cv2.imencode(".png", im)[1].tofile(str(self.at / name))
        return self.at / name

    def wrong(self, *paths):
        import portraits
        return portraits.check(paths)[2]

    def test_a_missing_picture_is_named(self):
        g = self.write("g.png", self.np.full((900, 600, 3), 220, "u1"))
        w = self.wrong(g, self.at / "no.png", g)
        self.assertEqual(len(w), 1)
        self.assertIn("half picture is not there", w[0])

    def test_a_file_that_is_no_picture_is_named(self):
        (self.at / "a.png").write_text("words")
        w = self.wrong(self.at / "a.png", self.at / "a.png", self.at / "a.png")
        self.assertEqual(len(w), 3)
        self.assertIn("cannot be opened", w[0])

    def test_a_busy_ground_and_a_picture_without_a_face_are_named(self):
        busy = self.write("b.png", self.np.random.default_rng(1).integers(0, 255, (900, 600, 3), "u1"))
        plain = self.write("p.png", self.np.full((900, 600, 3), 220, "u1"))
        w = self.wrong(busy, plain, plain)
        self.assertTrue(any("front picture has no plain ground" in x for x in w), w)
        self.assertTrue(any("eyes were not found" in x for x in w), w)

    def test_a_cut_out_gets_a_plain_ground(self):
        import portraits
        im = self.np.zeros((80, 60, 4), "u1")
        im[20:60, 20:40] = (40, 80, 160, 255)
        q = portraits.load(self.write("c.png", im), "front")
        self.assertEqual(q[0, 0].tolist(), [235, 235, 235])
        self.assertEqual(q[40, 30].tolist(), [160, 80, 40])

    def test_a_folder_with_other_letters_can_be_read(self):
        d = self.at / "Bjørk é"
        d.mkdir()
        self.cv2.imencode(".png", self.np.full((90, 60, 3), 200, "u1"))[1].tofile(str(d / "a.png"))
        import portraits
        self.assertEqual(portraits.load(d / "a.png", "front").shape, (90, 60, 3))


class Command(unittest.TestCase):
    def setUp(self):
        self.t = tempfile.TemporaryDirectory()
        self.old = dict(os.environ)
        os.environ.update(GALATEA_OUT=self.t.name, GALATEA_HOME=self.t.name + "/home")
        import head
        self.head = head

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self.old)
        self.t.cleanup()

    def test_the_skin_waits_for_a_yes(self):
        d = Path(self.t.name) / "heads/ada"
        d.mkdir(parents=True)
        (d / "character.json").write_text(json.dumps(dict(name="ada", ears="human", pupils=62.)))
        with self.assertRaisesRegex(self.head.Stop, "no yes yet"):
            self.head.head("ada")
        with self.assertRaisesRegex(self.head.Stop, "no yes yet"):
            self.head.head("ada", first="game")

    def test_new_pictures_take_the_yes_back(self):
        d = Path(self.t.name) / "heads/ada"
        d.mkdir(parents=True)
        (d / "character.json").write_text(json.dumps(dict(name="ada", shape_approved=True)))
        with self.assertRaises(self.head.Stop):
            self.head.head("ada", ["a.png", "b.png", "c.png"])
        self.assertFalse(json.loads((d / "character.json").read_text())["shape_approved"])

    def test_a_wrong_picture_is_said_in_a_sentence_and_nothing_else_runs(self):
        with self.assertRaises(self.head.Stop) as e:
            self.head.head("ada", ["a.png", "b.png", "c.png"])
        self.assertIn("front picture is not there", str(e.exception))
        self.assertEqual([p.name for p in (Path(self.t.name) / "heads/ada/log").iterdir()], ["portraits.txt"])

    def test_a_yes_needs_a_grey_head_to_belong_to(self):
        d = Path(self.t.name) / "heads/ada"
        d.mkdir(parents=True)
        (d / "character.json").write_text(json.dumps(dict(name="ada", ears="human", pupils=62.)))
        with self.assertRaisesRegex(self.head.Stop, "nothing to say yes to"):
            self.head.head("ada", approved=True)

    def test_no_pictures_and_no_head(self):
        with self.assertRaisesRegex(self.head.Stop, "Give its three pictures"):
            self.head.head("nobody", approved=True)


if __name__ == "__main__":
    unittest.main(verbosity=1)
