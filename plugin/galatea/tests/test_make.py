"""make: the cut-out, the camera, the closed skin, standing upright, and the list of what is fetched. No card, no weights.   python -I tests/test_make.py"""
import hashlib
import io
import json
import struct
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

CODE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE), str(CODE / "make")]
import camera
import cutout
import models
import places
import upright

try:
    import torch
except ImportError:
    torch = None


def box(a, b):
    v = np.array([[x, y, z] for x in (a[0], b[0]) for y in (a[1], b[1]) for z in (a[2], b[2])], float)
    f = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    return v, f


def filled(v, f):
    return float((v[f[:, 0]] * np.cross(v[f[:, 1]], v[f[:, 2]])).sum() / 6)


def points(n=30000, legs=True):
    """a table: a flat top on four legs, turned and tipped by the caller"""
    r = np.random.default_rng(1)
    top = r.uniform((-.5, -.3, .4), (.5, .3, .45), (n, 3))
    out = [top]
    for x in (-.45, .45):
        for y in (-.25, .25):
            out.append(r.uniform((x - .04, y - .04, 0), (x + .04, y + .04, .4), (n // 6, 3)))
    return np.concatenate(out)


class Picture(unittest.TestCase):
    def setUp(self):
        self.t = tempfile.TemporaryDirectory()
        self.at = Path(self.t.name)

    def tearDown(self):
        self.t.cleanup()

    def draw(self, where, ground=(210, 212, 215), size=(1200, 1000)):
        im = Image.new("RGB", size, ground)
        d = ImageDraw.Draw(im)
        d.rectangle(where, fill=(90, 50, 30))
        return im, d

    def save(self, im):
        im.save(self.at / "p.png")
        return self.at / "p.png"

    def test_the_thing_fills_the_square_and_keeps_its_light_middle_but_not_an_opening(self):
        im, d = self.draw((200, 100, 999, 699))
        d.rectangle((400, 300, 500, 400), fill=(244, 244, 242))  # a white label
        d.rectangle((700, 300, 800, 400), fill=(210, 212, 215))  # an opening: the background shows
        a = np.array(cutout.cut(self.save(im)).getchannel("A")) > 128
        y, x = np.nonzero(a)
        self.assertAlmostEqual(np.ptp(x) / 2048, .95, delta=.01)
        self.assertAlmostEqual(np.ptp(y) / np.ptp(x), .75, delta=.01)
        inside = a[y.min():y.max(), x.min():x.max()]
        self.assertAlmostEqual(inside.mean(), 1 - 101 * 101 / (800 * 600), delta=.004)
        self.assertTrue(inside[int(inside.shape[0] * .42), int(inside.shape[1] * .31)])

    def test_the_shadow_on_the_floor_goes_and_a_black_smooth_thing_stays(self):
        import cv2
        r = np.random.default_rng(4)
        for deep, name in ((62, "dark shade between legs"), (150, "soft shade")):
            im = np.full((1000, 1200, 3), 212., "f")
            shade = np.zeros((1000, 1200), "f")
            cv2.ellipse(shade, (600, 800), (330, 60), 0, 0, 360, 1., -1)
            im += (deep - 212) * cv2.GaussianBlur(shade, (0, 0), 14)[..., None]
            grain = np.repeat(cv2.GaussianBlur(r.normal(size=(1000, 1200)).astype("f"), (0, 0), 1.5)[..., None] * 90, 3, 2)
            for a, b in (((250, 200), (950, 520)), ((260, 500), (380, 830)), ((820, 500), (940, 830))):  # a table on two legs
                im[a[1]:b[1], a[0]:b[0]] = (np.array([95, 80, 50.]) + grain)[a[1]:b[1], a[0]:b[0]]
            a = cutout.apart(im.clip(0, 255).astype(np.uint8)) > 127
            with self.subTest(name):
                self.assertLess(a[560:900, 400:800].mean(), .01)
                self.assertGreater(a[560:800, 275:365].mean(), .995)
        pot = np.full((1000, 1200, 3), 212., "f")
        shade = np.zeros((1000, 1200), "f")
        cv2.ellipse(shade, (640, 800), (330, 50), 0, 0, 360, 1., -1)
        pot += (42 - 212) * cv2.GaussianBlur(shade, (0, 0), 14)[..., None]  # its own shade is as dark as itself: no line between them
        cv2.ellipse(pot, (600, 550), (260, 260), 0, 0, 360, (38, 38, 40), -1)
        a = cutout.apart(pot.astype(np.uint8)) > 127
        self.assertGreater(a[400:780, 520:680].mean(), .995)

    def test_a_picture_that_is_only_nearly_opaque_has_no_clear_background(self):
        im = Image.new("RGB", (900, 900), (214, 214, 216))
        ImageDraw.Draw(im).rectangle((100, 120, 800, 780), fill=(120, 70, 30))
        im.putalpha(253)
        with tempfile.TemporaryDirectory() as d:
            im.save(Path(d) / "x.png")
            a = np.array(cutout.cut(Path(d) / "x.png"))[..., 3]
        self.assertEqual((a[1024, 1024], a[0, 0]), (255, 0))

    def test_faulty_pictures_are_refused_with_the_reason(self):
        for where, words in (((0, 100, 900, 900), "cut off"), ((500, 400, 600, 500), "crop closer")):
            with self.assertRaisesRegex(cutout.Refused, words):
                cutout.cut(self.save(self.draw(where)[0]))
        busy = Image.fromarray(np.random.default_rng(0).integers(0, 255, (900, 900, 3), np.uint8))
        with self.assertRaisesRegex(cutout.Refused, "not plain"):
            cutout.cut(self.save(busy))


class Stand(unittest.TestCase):
    def test_a_thing_seen_from_above_and_from_the_side_is_brought_back(self):
        v = points()
        s, c = np.sin(np.radians(24)), np.cos(np.radians(24))  # the camera stands at -y and 24 degrees higher: the table top leans towards it
        leans = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
        self.assertLess((leans @ [0, 0, 1])[1], -.4)
        seen = upright.ground(v) @ upright.spin(-20).T @ leans.T
        got, how = upright.stand(seen)
        self.assertAlmostEqual(how["tipped"], 24, delta=3)
        self.assertAlmostEqual(how["turned"], 20, delta=3)
        self.assertAlmostEqual(np.ptp(got[:, 2]), .45, delta=.02)
        self.assertAlmostEqual(got[:, 2].min(), 0, delta=1e-6)

    def test_another_front_turns_the_file_and_leaves_its_pictures(self):
        sys.path.insert(0, str(CODE / "heads"))
        import glb
        v = np.array([[-1., 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0]])  # z up: the first point stands on the left of the front view
        up = lambda p: p[:, [0, 2, 1]] * [1, 1, -1]
        g = glb.Glb()
        pic = g.image(b"\xff\xd8 a picture")
        g.part("thing", up(v), up(v), v[:, :2], np.array([[0, 1, 2], [0, 2, 3]]), dict(pbrMetallicRoughness=dict(baseColorTexture=pic)))
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "a.glb"
            g.write(p)
            upright.turn_glb(p, np.round(upright.spin(90)))
            raw = p.read_bytes()
            self.assertEqual(int.from_bytes(raw[8:12], "little"), len(raw))
            n = int.from_bytes(raw[12:16], "little")
            j = json.loads(raw[20:20 + n])
            a = j["accessors"][j["meshes"][0]["primitives"][0]["attributes"]["POSITION"]]
            b = j["bufferViews"][a["bufferView"]]
            got = np.frombuffer(raw, "<f4", 12, 28 + n + b["byteOffset"]).reshape(-1, 3)
            np.testing.assert_allclose(got[0], [0, 0, 1], atol=1e-6)  # y up: now in front
            np.testing.assert_allclose(a["max"], got.max(0), atol=1e-6)
            self.assertIn(b"\xff\xd8 a picture", raw)
            for _ in range(3):
                upright.turn_glb(p, np.round(upright.spin(90)))
            again = p.read_bytes()
            n = int.from_bytes(again[12:16], "little")
            np.testing.assert_allclose(np.frombuffer(again, "<f4", 12, 28 + n + b["byteOffset"]).reshape(-1, 3), up(v), atol=1e-6)  # four quarter turns: as it was

    def test_the_shading_points_outwards_and_shows_no_seam(self):
        v, f = box((0, 0, 0), (1, 1, 1))
        v, f = np.concatenate([v, v]), np.concatenate([f[:6], f[6:] + 8])  # split in two halves, as a texture layout does
        n = upright.normals(v, f)
        used = np.unique(f)
        self.assertGreater(((v - .5) * n).sum(1)[used].min(), .7)
        self.assertLess(np.abs(n[:8] - n[8:]).max(), 1e-12)

    def test_a_thing_without_a_flat_bottom_is_left_as_it_is(self):
        r = np.random.default_rng(2).normal(size=(40000, 3))
        r /= np.linalg.norm(r, axis=1)[:, None]
        for name, size in (("ball", (1, 1, 1)), ("egg on its end", (1, .8, 1.3)), ("pebble", (1, .8, .5))):
            with self.subTest(name):
                self.assertEqual(upright.stand(r * size)[1], dict(tipped=0, turned=0))

    def test_specks_go_and_parts_stay(self):
        a, b, c = box((0, 0, 0), (1, 1, 1)), box((2, 0, 0), (2.3, .3, .3)), box((3, 0, 0), (3.004, .004, .004))
        v, f = np.concatenate([a[0], b[0], c[0]]), np.concatenate([a[1], b[1] + 8, c[1] + 16])
        v, f, n = upright.drop(v, f)
        self.assertEqual((n, len(f)), (1, 24))
        self.assertEqual(upright.pieces(v, f), dict(triangles=24, open_edges=0, crowded_edges=0, pieces=2))

    def test_a_sliver_cut_loose_by_thinning_is_not_painted(self):
        import engine
        v, f = box((0, 0, 0), (1, 1, 1))
        w = np.concatenate([v, [[2, 0, 0], [2.02, 0, 0], [2, .004, 0]]])
        g = np.concatenate([f, [[8, 9, 10]]])
        with tempfile.TemporaryDirectory() as t, patch.object(engine, "fewer", lambda *a: (w, g)):
            engine.finish(None, Path(t), dict(kind="creature", size=("z", 1.)), {}, 12, v, f, 0)
            z = dict(np.load(io.BytesIO((Path(t) / "paint.npz").read_bytes())))
            self.assertEqual((len(z["v"]), len(z["f"])), (8, 12))


class Reading(unittest.TestCase):
    def test_a_flat_card_is_drawn_again_and_a_body_is_kept(self):
        import engine
        card, body = np.argwhere(np.ones((1, 2, 30, 28))), np.argwhere(np.ones((1, 9, 30, 28)))
        drawn = iter([card, card, body, card])
        self.assertIs(engine.no_card(lambda x: next(drawn))(0), body)
        self.assertIs(engine.no_card(lambda x: card)(0), card)  # a ray or a leaf insect is flat: after some tries it is believed


class Camera(unittest.TestCase):
    def test_the_side_a_picture_was_taken_from_is_found(self):
        v = np.concatenate([points() - (0, 0, .2), np.random.default_rng(3).uniform((.1, -.3, .25), (.5, .3, .7), (20000, 3))])  # a table with a crate at one end
        for a, e in ((0, 0), (-40, 20)):
            m = camera.drawn(camera.turned(v, a, e), 3., .95)
            alpha = np.array(Image.fromarray(m.astype(np.uint8) * 255).resize((800, 800)))
            got = camera.fit(v, alpha)
            self.assertAlmostEqual(got["azimuth"], a, delta=6)
            self.assertAlmostEqual(got["elevation"], e, delta=6)
            self.assertGreater(got["overlap"], .8)

    def test_the_front_is_told_from_the_back_by_perspective(self):
        r = np.random.default_rng(5)
        part = lambda lo, hi: r.uniform(lo, hi, (12000, 3))
        # a beast with its head towards +y, so that the way round that is tried first shows it from behind
        v = np.concatenate([part((-.3, -.5, .3), (.3, .4, .6))] + [part((x - .07, y - .07, 0), (x + .07, y + .07, .3)) for x in (-.22, .22) for y in (-.4, .3)] + [part((-.1, .4, .4), (.1, .55, .62))])
        for around, up in ((180, 15), (0, 15)):  # 15 lies between two steps of the first look
            m = camera.drawn(camera.turned(v, around, up), 1.6, None)
            got = camera.fit(v, np.array(Image.fromarray(m.astype(np.uint8) * 255).resize((800, 800))))
            self.assertLess(abs((got["azimuth"] - around + 180) % 360 - 180), 5)
            self.assertAlmostEqual(got["elevation"], up, delta=3)
            self.assertLess(abs(camera.fit(v, np.array(Image.fromarray(m.astype(np.uint8) * 255).resize((800, 800))), front=True)["azimuth"]), 91)


@unittest.skipUnless(torch, "PyTorch is not in this Python")
class Skin(unittest.TestCase):
    def close(self, v, f, **k):
        import solid
        from scipy.spatial import cKDTree
        v, f = torch.tensor(v).float(), torch.tensor(f)
        p = torch.cat(list(solid.samples(v, f, .004))).numpy()
        tree = cKDTree(p)

        def nearest(q):
            d, i = tree.query(q.numpy())
            return torch.tensor(d).float(), torch.tensor(p[i])

        v, f, step = solid.close(v, f, nearest, cells=96, **k)
        return solid.soften(v, f).numpy().astype(float), f.numpy(), step

    def test_walls_inside_go_and_the_skin_is_closed(self):
        a, b = box((-.5, -.3, -.4), (.5, .3, .4)), box((-.2, -.1, -.1), (.2, .1, .1))
        v, f, step = self.close(np.concatenate([a[0], b[0]]), np.concatenate([a[1], b[1] + 8]))
        self.assertEqual({k: x for k, x in upright.pieces(v, f).items() if k != "triangles"}, dict(open_edges=0, crowded_edges=0, pieces=1))
        self.assertAlmostEqual(filled(v, f), .48, delta=.012)  # also says that the outside is out
        self.assertLess(np.abs(np.ptp(v, axis=0) - (1, .6, .8)).max(), 1.2 * step)

    def test_a_small_hole_is_bridged_and_an_open_top_stays_open(self):
        v, f = box((-.5, -.5, -.3), (.5, .5, .3))
        top = [i for i, t in enumerate(f) if (v[t][:, 2] > 0).all()]
        bucket = self.close(v, np.delete(f, top, 0))
        self.assertLess(filled(*bucket[:2]), .1)  # a thin wall, not a block of .6
        w = np.array([[-.5, .5], [-.02, .5], [.02, .5], [.5, .5]])[:, 0]  # the top as a grid with one small gap in the middle
        g = np.array([[x, y, .3] for x in w for y in w])
        cells = [(i, j) for i in range(3) for j in range(3) if (i, j) != (1, 1)]
        lid = np.array([t for i, j in cells for t in ((4 * i + j, 4 * i + 4 + j, 4 * i + 5 + j), (4 * i + j, 4 * i + 5 + j, 4 * i + 1 + j))]) + 8
        v, f, _ = self.close(np.concatenate([v, g]), np.concatenate([np.delete(f, top, 0), lid]))
        self.assertAlmostEqual(filled(v, f), .6, delta=.03)

    def test_what_is_bridged_in_a_slant_has_no_notches(self):
        w = np.array([-.5, -.025, .025, .5])  # a leaning sheet with a slit running askew over it
        turn = np.linalg.qr(np.array([[1, .6, .5], [-.7, 1, .4], [-.2, -.7, 1.]]))[0]
        v = np.array([[x, y, 0] for x in w for y in (-.5, .5)]) @ turn.T
        f = np.array([t for i in (0, 2) for t in ((2 * i, 2 * i + 2, 2 * i + 3), (2 * i, 2 * i + 3, 2 * i + 1))])
        v, _, step = self.close(v, f)
        x, y, off = (v @ turn).T
        mid = (np.abs(x) < .012) & (np.abs(y) < .4)
        self.assertGreater(np.histogram(y[mid], 40, (-.4, .4))[0].min(), 0)  # bridged all along, without notches
        self.assertLess(np.abs(off[mid]).max(), .5 * step)

    def test_a_house_without_a_floor_is_filled_and_what_is_open_stays_open(self):
        v, f = box((-.5, -.5, -.3), (.5, .5, .3))
        side = lambda up: [i for i, t in enumerate(f) if (v[t][:, 2] * up > 0).all()]
        house = v, np.delete(f, side(-1), 0)
        self.assertLess(filled(*self.close(*house)[:2]), .1)
        self.assertAlmostEqual(filled(*self.close(*house, standing=True)[:2]), .6, delta=.03)
        bucket, ring = np.delete(f, side(1), 0), np.delete(f, side(1) + side(-1), 0)
        for g in (bucket, ring):
            self.assertAlmostEqual(filled(*self.close(v, g, standing=True)[:2]), filled(*self.close(v, g)[:2]), delta=1e-3)
        table = [box((-.5, -.4, .3), (.5, .4, .36))] + [box((x - .04, y - .04, -.3), (x + .04, y + .04, .32)) for x in (-.44, .44) for y in (-.34, .34)]
        w, g = np.concatenate([t[0] for t in table]), np.concatenate([t[1] + 8 * i for i, t in enumerate(table)])
        self.assertAlmostEqual(filled(*self.close(w, g, standing=True)[:2]), filled(*self.close(w, g)[:2]), delta=1e-3)

    def test_a_room_behind_a_narrow_slit_is_filled(self):
        w = np.array([-.5, -.02, .02, .5])
        front = np.array([[x, -.5, z] for x in w for z in (-.3, .3)])
        v, f = box((-.5, -.5, -.3), (.5, .5, .3))
        f = np.array([t for t in f if not (v[t][:, 1] < 0).all()])
        slit = np.array([t for i in (0, 2) for t in ((2 * i, 2 * i + 2, 2 * i + 3), (2 * i, 2 * i + 3, 2 * i + 1))]) + 8
        v, f = np.concatenate([v, front]), np.concatenate([f, slit])
        self.assertLess(filled(*self.close(v, f, gap=0)[:2]), .1)
        self.assertAlmostEqual(filled(*self.close(v, f, gap=0, standing=True)[:2]), .6, delta=.03)

    def test_the_rasteriser_covers_every_pixel_once(self):
        import stand_ins
        uv = torch.tensor([[-1., -1], [1, -1], [1, 1], [-1, 1]])
        pos = torch.cat([uv, torch.zeros(4, 1), torch.ones(4, 1)], 1)[None]
        tri = torch.tensor([[0, 1, 2], [0, 2, 3]])
        r, _ = stand_ins.rasterize(None, pos, tri, (16, 16))
        self.assertTrue(bool((r[..., 3] > 0).all()))
        at, _ = stand_ins.interpolate(uv[None], r, tri)
        want = (torch.arange(16) + .5) / 8 - 1
        self.assertLess(float((at[0, 0, :, 0] - want).abs().max()), 1e-5)
        self.assertLess(float((at[0, :, 0, 1] - want).abs().max()), 1e-5)
        with self.assertRaises(NotImplementedError):
            stand_ins.rasterize(None, pos * 1. + torch.tensor([0, 0, .5, 0]), tri, (16, 16))

    def test_the_paint_has_no_pure_black_and_keeps_white(self):
        import engine
        from PIL import Image
        got = np.asarray(engine.no_black(Image.fromarray(np.uint8([[[0, 0, 0], [255, 255, 255], [128, 60, 20]]]))))
        self.assertEqual(got[0, 0].tolist(), [12, 12, 12])
        self.assertEqual(got[0, 1].tolist(), [255, 255, 255])
        self.assertTrue((abs(got[0, 2].astype(int) - [128, 60, 20]) < 12).all())

    def test_a_changed_sharpener_file_is_refused_unread(self):
        import naf
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / naf.WEIGHTS
            p.parent.mkdir(parents=True)
            p.write_bytes(b"not the authors' file")
            read = []
            with patch.object(naf.torch, "load", lambda *a, **k: read.append(k) or {"module.a": 1}):
                with self.assertRaises(ValueError):
                    naf.weights(d)
                self.assertEqual(read, [])
                row = (hashlib.sha256(p.read_bytes()).hexdigest(), 21, naf.WEIGHTS, "-")
                with patch.object(places, "weights", lambda: [row]):
                    self.assertEqual(naf.weights(d), {"a": 1})
            self.assertTrue(read[0]["weights_only"])  # numbers only, never a program

    def test_without_the_sharpeners_weights_the_picture_is_only_drawn_larger(self):
        import naf
        with tempfile.TemporaryDirectory() as d:
            net = naf.load("cpu", d)
        x = naf.torch.arange(16.).view(1, 1, 4, 4)
        y = net(None, x, (8, 8))
        self.assertEqual(tuple(y.shape), (1, 1, 8, 8))
        self.assertAlmostEqual(float(y.mean()), float(x.mean()), 5)
        self.assertLess(float(y[0, 0, 0, 0]), float(y[0, 0, 7, 7]))

    @unittest.skipUnless((places.models() / "valeoai/NAF/naf_release.pth").is_file() and any("naf_release" in r[2] for r in places.weights()), "the sharpener's weights are not fetched here")
    def test_the_sharpener_loads_and_leaves_an_even_picture_even(self):
        import naf
        net = naf.load("cpu", places.models())
        got = net(torch.full((1, 3, 64, 64), .5), torch.ones((1, 8, 16, 16)), (32, 32))
        self.assertEqual((tuple(got.shape), got.dtype), ((1, 8, 32, 32), torch.float32))  # the next step samples it with a float grid
        self.assertLess(float((got[..., 12:20, 12:20] - 1).abs().max()), 1e-4)  # the middle: every weight adds up to one


@unittest.skipUnless(torch, "PyTorch is not in this Python")
class Sides(unittest.TestCase):
    """a network that answers every question with the picture it was shown: what comes out says which picture was looked at for which place"""
    COLOUR = dict(front=1., back=2., left=3., right=4.)

    def setUp(self):
        import sides

        class Asks:
            def _inference_model(self, model, x, t, cond=None, **k):
                return x.replace(feats=x.feats * 0 + cond.max()) if hasattr(x, "feats") else x * 0 + cond.max()

        class Reads:
            def preprocess_image(self, im):
                return im

            def get_cond(self, images, resolution, **k):
                c = torch.full((1, resolution, 2), images[0])
                return dict(cond=c, neg_cond=c * 0)

        self.p, self.s = Reads(), Asks()
        sides.look(torch, self.p, Asks, {k: self.COLOUR[k] for k in ("right", "back", "left")}, 40.)
        self.cond = self.p.get_cond([self.COLOUR["front"]], 8)

    def test_every_place_is_asked_of_the_picture_that_shows_it(self):
        out = self.s._inference_model(None, torch.ones(1, 1, 9, 9, 3), 1., self.cond["cond"])[0, 0, ..., 1]
        got = dict(front=out[4, 0], back=out[4, 8], left=out[0, 4], right=out[8, 4])  # x to the right, y away from the camera
        self.assertEqual({k: round(float(v), 2) for k, v in got.items()}, self.COLOUR)
        self.assertEqual(float(self.s._inference_model(None, torch.ones(1, 1, 9, 9, 3), 1., self.cond["neg_cond"]).abs().max()), 0.)

    def test_a_narrow_thing_beside_the_middle_is_shared_out_from_its_own_middle(self):
        class Cells:
            def __init__(self, coords, feats):
                self.coords, self.feats, self.shape = coords, feats, feats.shape

            def replace(self, feats):
                return Cells(self.coords, feats)

        at = torch.tensor([[0, 20, y, 5] for y in (3, 60)] + [[0, x, 31, 5] for x in (14, 26)])
        out = self.s._inference_model(None, Cells(at, torch.ones(4, 1)), 1., self.cond["cond"])
        self.assertEqual([round(float(v), 1) for v in out.feats[:, 0]], [1., 2., 3., 4.])


class Four(unittest.TestCase):
    """the sheet with four level views of a prop or a building"""

    def sheet(self, high=(200, 200, 200, 200), wide=(300, 150, 300, 150), more=()):
        im = Image.new("RGBA", (1400, 400), (0, 0, 0, 0))
        d, x = ImageDraw.Draw(im), 40
        for i, (h, w) in enumerate(zip(high, wide)):
            d.rectangle((x, 300 - h, x + w - 1, 299), fill=(40 + 50 * i, 90, 60, 255))
            x += w + 60
        for r in more:
            d.rectangle(r, fill=(9, 9, 9, 255))
        return im

    def test_the_views_come_apart_in_their_order_and_a_speck_is_no_view(self):
        import four
        got = four.apart(self.sheet(more=[(1380, 10, 1390, 20)]))
        self.assertEqual({k: im.size + im.getpixel((9, 9))[:1] for k, im in got.items()}, dict(front=(300, 200, 40), right=(150, 200, 90), back=(300, 200, 140), left=(150, 200, 190)))

    def test_a_sheet_that_is_not_four_in_a_row_is_refused(self):
        import four
        for im in (self.sheet(high=(200,) * 3, wide=(300, 150, 300)), self.sheet(more=[(1250, 100, 1380, 299)]), self.sheet(wide=(300, 150, 300, 80), more=[(60, 10, 330, 80)])):
            with self.assertRaises(cutout.Refused):
                four.apart(im)

    def test_views_that_disagree_are_refused_and_never_stretched(self):
        import four
        cut, facts = four.fair(four.apart(self.sheet(wide=(300, 150, 306, 150))), True)
        self.assertEqual((cut["back"].size, facts["front_back_differ"]), ((306, 200), .02))
        for bad, word in ((self.sheet(high=(200, 212, 200, 200)), "equally high"), (self.sheet(wide=(300, 150, 330, 150)), "front and back"), (self.sheet(wide=(300, 150, 300, 165)), "right and left")):
            with self.assertRaisesRegex(cutout.Refused, word):
                four.fair(four.apart(bad), True)

    def test_a_back_that_is_no_mirror_of_the_front_is_refused(self):
        import four
        def house(chimney):
            im = Image.new("RGBA", (300, 260), (0, 0, 0, 0))
            d = ImageDraw.Draw(im)
            d.rectangle((0, 100, 299, 259), fill=(90, 60, 40, 255))
            d.rectangle((chimney, 0, chimney + 70, 110), fill=(90, 60, 40, 255))
            return im
        side = self.sheet().crop((0, 0, 150, 260))
        ImageDraw.Draw(side).rectangle((0, 0, 149, 259), fill=(90, 60, 40, 255))
        four.fair(dict(front=house(220), right=side, back=house(9), left=side), True)
        with self.assertRaisesRegex(cutout.Refused, "mirror image of front"):
            four.fair(dict(front=house(220), right=side, back=house(220), left=side), True)

    def test_only_a_paint_that_is_clearly_darker_is_raised_and_keeps_its_hue(self):
        import cv2
        import four
        lab = lambda im: cv2.cvtColor(np.asarray(im).astype(np.float32) / 255, cv2.COLOR_RGB2LAB)[0, 0]
        dark = Image.new("RGB", (8, 8), (120, 60, 30))
        self.assertIs(four.lighter(dark, 40., 37.)[0], dark)
        up, by = four.lighter(dark, 46., 40.)
        self.assertAlmostEqual(by, 1.15)
        self.assertAlmostEqual(float(lab(up)[0] / lab(dark)[0]), 1.15, delta=.02)
        self.assertAlmostEqual(four.lighter(dark, 99., 80.)[1], 1.15)  # 12 steps are the most
        self.assertAlmostEqual(four.lighter(dark, 33., 20.)[1], 1.2)
        np.testing.assert_allclose(lab(up)[1:], lab(dark)[1:], atol=1.)

    def test_single_pictures_get_one_scale_by_their_height(self):
        import four
        one = four.apart(self.sheet())
        one["left"] = one["left"].resize((300, 400))
        cut, _ = four.fair(one, False)
        self.assertEqual([im.height for im in cut.values()], [400] * 4)
        self.assertEqual(cut["left"].width, cut["right"].width)
        big = four.on_canvas(cut, 512)
        self.assertEqual(max(np.ptp(np.nonzero(np.asarray(big[0])[..., 3] > 128)[1]) for _ in "1") // 10, int(512 * four.FILL) // 10)

    def test_each_view_is_taken_from_its_own_side(self):
        """a cube with one knob at the front, one at +x: `right` sees the front knob on its left"""
        import four
        m = four.ring(10.)
        place = {k: (np.linalg.inv(c) @ [0, -1, 0, 1])[:2] for k, c in zip(four.ORDER, m)}  # where the front stands in each picture
        self.assertAlmostEqual(place["right"][0], -1)
        self.assertAlmostEqual(place["left"][0], 1)
        for c in m:
            self.assertAlmostEqual((np.linalg.inv(c) @ [0, 0, 0, 1])[2], -10)
            self.assertAlmostEqual((np.linalg.inv(c) @ [0, 0, 1, 1])[1], 1)
            self.assertAlmostEqual(np.linalg.det(c[:3, :3]), 1)

    @unittest.skipUnless(torch, "needs PyTorch")
    def test_packed_weights_come_back(self):
        import four
        from safetensors.torch import save_file
        m = four.turner(torch, 256, "cpu") * 16
        self.assertEqual((m[0, :8].tolist(), m[255, 252:].tolist()), ([1, 1, 1, -1, 1, 1, 1, -1], [-1, 1, 1, 1]))
        self.assertTrue(torch.equal(m @ m, torch.eye(256) * 256))
        want = torch.randn(6, 512, generator=torch.Generator().manual_seed(1))
        turned = (want.view(6, 2, 256) @ four.turner(torch, 256, "cpu")).reshape(6, 512)
        scale = turned.abs().amax(1, keepdim=True) / 127
        how = torch.tensor(list(json.dumps(dict(format="int8_tensorwise", convrot=True, convrot_groupsize=256)).encode()), dtype=torch.uint8)
        with tempfile.TemporaryDirectory() as d:
            save_file({"model.a.x.weight": (turned / scale).round().to(torch.int8), "model.a.x.weight_scale": scale, "model.a.x.comfy_quant": how, "model.a.x.bias": torch.ones(6),
                       "model.ab.y": torch.ones(1)}, d + "/w.safetensors")
            got = four.read(torch, d + "/w.safetensors", "a")
            with self.assertRaises(KeyError):
                four.read(torch, d + "/w.safetensors", "c")
        self.assertEqual(sorted(got), ["x.bias", "x.weight"])
        self.assertLess(float((got["x.weight"] - want).abs().max()), .05)

    def test_make_wants_all_four_or_the_sheet(self):
        with tempfile.TemporaryDirectory() as d:
            pic = Path(d) / "a.png"
            self.sheet().save(pic)
            for more, word in ((["--back", pic], "--front, --right, --left"), (["--views", pic, "--back", pic], "not both"), (["--kind", "creature", "--views", pic], "props and buildings")):
                r = subprocess.run([sys.executable, "-I", "-B", str(CODE / "make/make.py"), str(pic), "--kind", "prop", *map(str, more)], capture_output=True, text=True)
                self.assertNotEqual(r.returncode, 0)
                self.assertIn(word, r.stderr)

    def test_a_smaller_card_is_told_what_fits_and_a_small_one_refused(self):
        for gb, no, notes in ((24., 0, 0), (15.99, 0, 1), (12., 1, 0)):
            with patch.object(models, "card", lambda: ("a card", gb)), patch.object(places, "WINDOWS", True), patch.object(models, "PYTHONS", [sys.version_info[:2]]):
                self.assertEqual((len(models.fits()), len(models.tight())), (no, notes), gb)

    def test_four_views_ask_for_more_room_on_the_card(self):
        import make
        with tempfile.TemporaryDirectory() as d:
            at = Path(d)
            (at / "order.json").write_text(json.dumps({"level": {"views": "x.png"}}), encoding="utf-8")
            self.assertGreaterEqual(make.needs("shape", at), 21)
            (at / "order.json").write_text(json.dumps({"level": None}), encoding="utf-8")
            self.assertEqual(make.needs("shape", at), make.NEEDS_GB)


class StandIns(unittest.TestCase):
    """in a process of its own, because it changes what an import finds"""
    CODE = """
import sys
sys.path.insert(0, sys.argv[1])
import stand_ins
stand_ins.install('weights')
import meshlib.mrmeshnumpy as mesh
from plyfile import PlyData
from easydict import EasyDict
import folder_paths, comfy.utils
d = EasyDict({'samples': None, 'steps': []})
d.samples = 3
assert d.samples == d['samples'] == 3 and d.steps == [] and folder_paths.models_dir == 'weights'
for use in (lambda: mesh.meshFromFacesVerts(1, 2), lambda: PlyData([1]), lambda: PlyData.read('x')):
    try:
        use()
    except ImportError as e:
        assert 'not part of Galatea' in str(e)
    else:
        raise SystemExit('used')
for name in ('nvdiffrec_render', 'xformers', 'mmgp'):
    try:
        __import__(name)
    except ImportError:
        pass
    else:
        raise SystemExit(name + ' could be loaded')
print('fine')
"""

    def test_what_is_only_named_can_be_imported_but_not_used(self):
        r = subprocess.run([sys.executable, "-I", "-B", "-c", self.CODE, str(CODE / "make")], capture_output=True, text=True)
        self.assertEqual(r.stdout.strip(), "fine", r.stderr[-400:])

    def test_small_holes_are_filled_and_larger_ones_stay(self):
        import stand_ins
        a = np.ones((9, 9), bool)
        a[1, 1] = a[4:6, 4:6] = False
        for limit, left in ((0, 5), (1, 4), (3, 4), (4, 0)):
            self.assertEqual(int((~stand_ins.remove_small_holes(a, area_threshold=limit)).sum()), left)

    def test_the_package_list_names_nothing_that_may_not_be_used(self):
        said = (CODE / "setup" / "models.txt").read_text(encoding="utf-8").lower()
        for name in ("nvdiffrast", "nvdiffrec", "meshlib", "plyfile", "easydict", "pymeshlab", "rembg", "open3d"):
            self.assertNotIn(name, said)


class Broken(BaseHTTPRequestHandler):
    """gives half of the file, then nothing; the second time it goes on where it was asked to"""
    data, asked = bytes(range(256)) * 4000, []

    def do_GET(self):
        start = int(self.headers.get("Range", "bytes=0-")[6:-1])
        self.asked.append(start)
        self.send_response(206 if start else 200)
        self.send_header("Content-Length", str(len(self.data) - start))
        self.end_headers()
        self.wfile.write(self.data[start:] if start else self.data[:len(self.data) // 2])

    def log_message(self, *a):
        pass


class Fetch(unittest.TestCase):
    def setUp(self):
        self.t = tempfile.TemporaryDirectory()
        self.at = Path(self.t.name)
        self.server = HTTPServer(("127.0.0.1", 0), Broken)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url, self.sleep, Broken.asked = f"http://127.0.0.1:{self.server.server_port}/x", models.time.sleep, []
        models.time.sleep = lambda s: None

    def tearDown(self):
        models.time.sleep = self.sleep
        self.server.shutdown()
        self.server.server_close()
        self.t.cleanup()

    def test_it_goes_on_after_a_break(self):
        import hashlib
        models.fetch(self.url, self.at / "f", len(Broken.data), hashlib.sha256(Broken.data).hexdigest(), say=lambda *a: None)
        self.assertEqual((self.at / "f").read_bytes(), Broken.data)
        self.assertEqual([p.name for p in self.at.iterdir()], ["f"])
        self.assertGreater(Broken.asked[-1], 0)

    def test_a_wrong_file_is_never_put_in_place(self):
        with self.assertRaises(places.Missing):
            models.fetch(self.url, self.at / "f", len(Broken.data), "0" * 64, say=lambda *a: None)
        self.assertFalse((self.at / "f").exists())

    def test_a_web_page_is_not_taken_for_dinov3(self):
        (self.at / "config.json").write_text("<html>please log in</html>")
        (self.at / "model.safetensors").write_text("<html>please log in</html>")
        self.assertIn("web page", models.dino_fault(self.at))
        head = json.dumps({f"t{i}": dict(dtype="F32", shape=[1], data_offsets=[4 * i, 4 * i + 4]) for i in range(400)}).encode()
        (self.at / "config.json").write_text('{"model_type": "dinov3_vit"}')
        (self.at / "model.safetensors").write_bytes(struct.pack("<Q", len(head)) + head + bytes(1600))
        self.assertIsNone(models.dino_fault(self.at))

    def test_every_address_names_a_fixed_version_and_dinov3_none(self):
        rows = places.weights()
        self.assertGreater(len(rows), 100)
        for sha, size, name, url in rows:
            self.assertRegex(sha, "^[0-9a-f]{64}$")
            self.assertGreaterEqual(size, 0)
            if name.startswith("facebook/"):
                self.assertEqual(url, "-")
            else:
                self.assertRegex(url, r"^https://(huggingface\.co/.+/resolve|raw\.githubusercontent\.com/[^/]+/[^/]+)/[0-9a-f]{40}/")
            self.assertNotRegex(name.lower(), "nvdiffrast|nvdiffrec|rmbg|moge|\\.\\.")


if __name__ == "__main__":
    unittest.main()
