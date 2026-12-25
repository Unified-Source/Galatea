"""The surface stage without a card. `python -I tests/test_surface.py` (seconds); `--blender` adds one real bake (a minute).

What must never break: the depth limit of a material, the accepted colour, the direction of the relief, the other bytes of a
kept model, the folders this stage may not touch, and an honest verdict when a model cannot pass inside its limits.
"""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

CODE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE / "surface"), str(CODE)]
import numpy as np
from PIL import Image

import apart as A
import flat
import places
import materials as M
import surface as S
import surface_glb as G

WITH_BLENDER = "--blender" in sys.argv


def block(n=48, size=(.30, .30, .06), bumps=0.):
    """a closed slab with every side a grid, its own layout, points in metres (Y up), optional dents of `bumps` metres"""
    P, U, F, k = [], [], [], 0
    size = np.array(size)
    for side in range(6):
        ax, sign = side // 2, 1 if side % 2 else -1
        a, b = [(1, 2), (2, 0), (0, 1)][ax]
        g = np.linspace(0, 1, n)
        s, t = np.meshgrid(g, g, indexing="ij")
        p = np.zeros((n * n, 3))
        p[:, a], p[:, b], p[:,
                            ax] = (s.ravel() - .5) * size[a], (t.ravel() - .5) * size[b], sign * size[ax] / 2
        if bumps:
            soft = np.sin(np.pi * s.ravel()) * np.sin(np.pi * t.ravel())
            p[:, ax] += sign * bumps * soft * np.sin(s.ravel() * 40) * np.sin(t.ravel() * 40)
        cell = np.array([side % 3, side // 3]) / [3, 2]
        P.append(p)
        U.append(np.c_[s.ravel(), t.ravel()] * [.31, .47] + cell + .01)
        i = np.arange(n * n).reshape(n, n)
        q = np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4)
        t3 = np.r_[q[:, [0, 1, 2]], q[:, [0, 2, 3]]]
        F.append((t3 if sign > 0 else t3[:, ::-1]) + k)
        k += n * n
    v = np.concatenate(P)
    v[:, 1] += size[1] / 2
    return v.astype("<f4"), np.concatenate(U).astype("<f4"), np.concatenate(F).astype("<u4")


def glb(v,
        uv,
        f,
        colour,
        rough=200,
        metal=0,
        name="slab",
        relief=np.full((16, 16, 3), (128, 128, 255), np.uint8)):
    nrm = np.zeros((len(v), 3))
    c = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    for i in range(3):
        np.add.at(nrm, f[:, i], c)
    nrm = (nrm / np.linalg.norm(nrm, axis=1, keepdims=True)).astype("<f4")
    o = np.zeros((16, 16, 3), np.uint8) + np.array([255, rough, metal], np.uint8)
    blobs = [
        v.tobytes(),
        nrm.tobytes(),
        uv.tobytes(),
        f.tobytes(),
        G.pack(Image.fromarray(colour), "png"),
        G.pack(Image.fromarray(relief), "png"),
        G.pack(Image.fromarray(o), "png")
    ]
    acc = [(0, 5126, len(v), "VEC3"), (1, 5126, len(v), "VEC3"), (2, 5126, len(v), "VEC2"),
           (3, 5125, f.size, "SCALAR")]
    j = {
        "asset": {
            "version": "2.0"
        },
        "scene":
        0,
        "scenes": [{
            "nodes": [0, 1]
        }],
        "bufferViews": [{
            "buffer": 0
        } for _ in blobs],
        "nodes": [{
            "mesh": 0,
            "name": name + "_mesh"
        }, {
            "name": "point.grip",
            "translation": [0, .1, 0]
        }],
        "accessors": [dict(bufferView=a, componentType=b, count=c, type=t) for a, b, c, t in acc],
        "images": [{
            "bufferView": k,
            "mimeType": "image/png"
        } for k in (4, 5, 6)],
        "textures": [{
            "source": k
        } for k in range(3)],
        "materials": [{
            "name": name,
            "normalTexture": {
                "index": 1
            },
            "pbrMetallicRoughness": {
                "baseColorTexture": {
                    "index": 0
                },
                "metallicRoughnessTexture": {
                    "index": 2
                }
            }
        }],
        "meshes": [{
            "primitives": [{
                "attributes": {
                    "POSITION": 0,
                    "NORMAL": 1,
                    "TEXCOORD_0": 2
                },
                "indices": 3,
                "material": 0
            }]
        }]
    }
    j["accessors"][0].update(min=v.min(0).tolist(), max=v.max(0).tolist())
    buf = bytearray()
    for w, d in zip(j["bufferViews"], blobs):
        w.update(byteOffset=len(buf), byteLength=len(d))
        buf += d + b"\0" * (-len(d) % 4)
    j["buffers"] = [{"byteLength": len(buf)}]
    return G.write(j, bytes(buf), {})


def grain(n=512, seed=1, deep=28):
    rng = np.random.default_rng(seed)
    from scipy import ndimage as nd
    a = nd.gaussian_filter(rng.standard_normal((n, n)),
                           (12, 2)) + .6 * nd.gaussian_filter(rng.standard_normal((n, n)), 5)
    a = a / a.std() * deep
    return np.clip(np.array([150, 105, 70]) + a[..., None], 0, 255).astype(np.uint8)


class Materials(unittest.TestCase):
    def test_every_material_is_whole(self):
        for k, m in M.MATERIALS.items():
            self.assertLess(0, m["usual_mm"], k)
            self.assertLessEqual(m["usual_mm"], m["limit_mm"], k)
            self.assertEqual(sorted(m["rough"]), m["rough"], k)
            self.assertIn(m["metal"], (0, 1), k)
            if m["library"]:
                self.assertTrue((M.HOME / "swatches" / (m["library"] + ".png")).is_file(), k)

    def test_no_pixel_goes_past_its_depth(self):
        rng = np.random.default_rng(2)
        part = rng.integers(0, 2, (200, 200))
        for wild in (.01, 1, 50):
            H = M.height(rng.standard_normal((200, 200)).astype(np.float32) * wild, part, [.5, .2])
            for i, d in enumerate((.5, .2)):
                self.assertLessEqual(np.ptp(H[part == i]), d + 1e-6)

    def test_a_blank_surface_is_not_blown_up(self):
        H = M.height(
            np.random.default_rng(3).standard_normal((100, 100)).astype(np.float32) * .001,
            np.zeros((100, 100), int), [1.])
        self.assertLess(np.ptp(H), .02)

    def test_recipe_faults_are_named(self):
        for r, word in (({
                "material": "cheese"
        }, "unknown material"), ({
                "material": "wood",
                "regions": [{
                    "material": "iron"
                }]
        }, "nothing about where"), ({
                "material": "wood",
                "paint": "library"
        }, "no library"), ({
                "material": "wood",
                "colour": 3
        }, "not understood")):
            with self.assertRaises(ValueError) as e:
                M.check_recipe(r)
            self.assertIn(word, str(e.exception))

    def test_a_colour_nudge_has_bounds(self):
        M.check_recipe({"material": "leather", "colour_times": [.8, .8, .6]})
        for bad in ([.8, .8, .2], [.8, .8]):
            with self.assertRaises(ValueError):
                M.check_recipe({"material": "leather", "colour_times": bad})

    def test_blur_does_not_cross_a_cut(self):
        label = np.ones((40, 40), np.int32)
        label[:, 20:] = 2
        x = np.where(label == 2, 1., 0.).astype(np.float32)
        b, = M.island_blur(x, label, (6, ))
        self.assertLess(np.abs(b - x).max(), 1e-4)

    def test_broad_colour_loses_grain_and_keeps_the_edge(self):
        c = grain(200, deep=8).astype(np.float32)
        c[:, 150:] += 90
        b = M.broad_colour(np.clip(c, 0, 255), np.ones((200, 200), np.int32), 1.)
        self.assertLess(b[20:180, 20:120, 0].std(), .5 * c[20:180, 20:120, 0].std())
        self.assertGreater(b[20:180, 160:, 0].mean() - b[20:180, 100:140, 0].mean(), 70)
        self.assertGreater(np.abs(np.diff(b[100, 146:154, 0])).max(), 25)


class Pictures(unittest.TestCase):
    def test_kept_model_keeps_every_other_byte(self):
        d = glb(*block(8), grain())
        j, b = G.parse(d)
        j2, b2 = G.parse(G.write(j, b, {"normal": G.pack(Image.new("RGB", (64, 64),
                                                                   (128, 128, 255)), "png")}))
        for k in (0, 1, 2, 3, 4, 6):
            old, new = j["bufferViews"][k], j2["bufferViews"][k]
            self.assertEqual(b[old["byteOffset"]:old["byteOffset"] + old["byteLength"]],
                             b2[new["byteOffset"]:new["byteOffset"] + new["byteLength"]])
        self.assertEqual(j["nodes"], j2["nodes"])

    def test_a_pit_leans_the_right_way(self):
        """green up: the lower slope of a bump (picture rows below its top) must look down, so its green is under the middle"""
        H = np.zeros((64, 64), np.float32)
        y, x = np.mgrid[:64, :64]
        H += np.exp(-((x - 32)**2 + (y - 32)**2) / 60.)
        n = M.add_relief(np.dstack([H * 0, H * 0, H * 0 + 1]), *M.slopes(H, np.ones((64, 64), np.int32), 1.))
        self.assertLess(n[42, 32, 1], -.01)
        self.assertGreater(n[22, 32, 1], .01)
        self.assertGreater(n[32, 42, 0], .01)

    def test_layout_places(self):
        v, uv, f = block(12)
        label, pos, px = G.spread(v.astype(float), uv.astype(float), f.astype(int), 256)
        self.assertEqual(label.max(), 6)
        self.assertLess(np.abs(pos[label > 0].max(0) - v.max(0) * 1000).max(), 3)
        self.assertGreater(px, .1)


class Walls(unittest.TestCase):
    def test_the_accepted_model_is_not_written_over(self):
        with tempfile.TemporaryDirectory() as t:
            (Path(t) / "slab").mkdir()
            (Path(t) / "slab/slab.glb").write_bytes(glb(*block(8), grain()))
            with self.assertRaises(SystemExit):
                S.surface(Path(t) / "slab/slab.glb", None, "prop", {"material": "wood"}, t)

    def test_a_house_may_lie_further_off_than_a_sword(self):
        with tempfile.TemporaryDirectory() as t:
            f = Path(t) / "a.glb"
            for metres, mm in ((.5, 2.), (7., 14.)):
                x, uv, n = block(8)[:3]
                x = np.asarray(x) * metres / np.ptp(np.asarray(x), axis=0).max()
                f.write_bytes(glb(x, *block(8)[1:], grain()))
                self.assertAlmostEqual(S.may_lie_off(f), mm, 3)

    def test_two_made_models_do_not_share_a_name(self):
        self.assertEqual([S.name_of(Path(p), {}) for p in ("make/chest/painted.glb", "make/bakery/painted.glb", "old/axe.glb")], ["chest", "bakery", "axe"])

    def test_two_materials_in_one_file_are_refused(self):
        j, b = G.parse(glb(*block(8), grain()))
        j["materials"].append(dict(j["materials"][0]))
        with self.assertRaises(ValueError):
            G.one(j)


class Flat(unittest.TestCase):
    """the check itself: a blank model, relief that is only noise, and relief turned inside out are all refused"""
    def relief(self, soft, turned=False, n=1024):
        rng = np.random.default_rng(3)
        from scipy import ndimage as nd
        h = sum(nd.gaussian_filter(rng.standard_normal((n, n)), s, mode="wrap") * s * s for s in soft)
        d = np.dstack([
            -(np.roll(h, -1, 1) - np.roll(h, 1, 1)),
            np.roll(h, -1, 0) - np.roll(h, 1, 0),
            np.full((n, n), 5.)
        ])
        d /= np.linalg.norm(d, axis=2, keepdims=True)
        if turned:
            d[..., 1] *= -1
        return np.round((d * .5 + .5) * 255).astype(np.uint8)

    def said(self, relief):
        with tempfile.TemporaryDirectory() as t:
            f = Path(t) / "a.glb"
            f.write_bytes(glb(*block(24), grain(), relief=relief))
            return flat.check(f)["refused"]

    def test_a_head_is_not_measured_like_a_thing_but_its_skin_needs_every_map(self):
        face = dict(material="face", area_cm2=900, lacks=[], colour_fine=1.)
        lids = dict(material="lids", area_cm2=900, lacks=["no colour map"])
        j = dict(asset=dict(generator="galatea"), materials=[dict(name=n) for n in ("face", "mouth", "lids")])
        for lacks, who, ok in (([], "galatea", True), (["no relief map"], "galatea", False), ([], "somebody", False)):
            j["asset"]["generator"] = who
            with patch.object(flat, "Glb", lambda p: type("G", (), dict(j=j))), patch.object(flat, "measure", lambda p: [dict(face, lacks=lacks), lids]), patch.object(flat, "direction", lambda p: []):
                self.assertIs(flat.check("x.glb")["maps_ok"], ok, (lacks, who))

    def test_real_relief_is_not_what_is_refused(self):
        self.assertFalse([x for x in self.said(self.relief((3, 8))) if "relief" in x or "direction" in x])

    def test_a_blank_relief_is_refused(self):
        self.assertTrue(
            [x for x in self.said(np.full((1024, 1024, 3), (128, 128, 255), np.uint8)) if "relief_wide" in x])

    def test_relief_turned_inside_out_is_refused(self):
        self.assertTrue([x for x in self.said(self.relief((3, 8), turned=True)) if "DIRECTX" in x])


    def test_the_command_says_it_and_leaves_with_a_code(self):
        with tempfile.TemporaryDirectory() as t, contextlib.redirect_stdout(io.StringIO()) as said:
            f, n = Path(t) / "a.glb", Path(t) / "b.glb"
            f.write_bytes(glb(*block(24), grain(), relief=np.full((1024, 1024, 3), (128, 128, 255), np.uint8)))
            n.write_text("no model")
            self.assertEqual(flat.main([f]), 1)
            self.assertEqual(flat.main([n, Path(t) / "none.glb"]), 2)
        self.assertIn("a.glb: REFUSED", said.getvalue())
        self.assertIn("b.glb: cannot be read", said.getvalue())


class Side(unittest.TestCase):
    def test_the_lining_met_from_behind_is_no_hit(self):
        file = np.array([[0, 0, 1.], [0, 1, 0], [1, 0, 0], [0, 0, -1]])  # the file's axes
        blender = np.stack([file[:, 0], -file[:, 2], file[:, 1]], 1)
        way = (blender * .5 + .5)[None]
        self.assertTrue(S.right_side(way, file[None]).all())
        self.assertFalse(S.right_side(way, -file[None]).any())


class Command(unittest.TestCase):
    def test_a_file_that_is_not_there_is_said_in_a_sentence(self):
        with tempfile.TemporaryDirectory() as t:
            here = Path(t) / "here.glb"
            here.write_bytes(b"")
            for more in ([str(Path(t) / "gone.glb")], [str(here), "--fine", str(Path(t) / "gone")], [str(here), "--recipe", str(Path(t) / "gone.json")]):
                with self.assertRaisesRegex(places.Missing, "There is no file .*gone"):
                    S.main([*more, "--kind", "prop"])


class Apart(unittest.TestCase):
    def folded(self, turns=2.5, steps=24):
        """a ribbon wound flat two and a half times, as an unwrap leaves torn cloth: one sheet, its turns on top of each other"""
        at = lambda k, r: (.5 + (r - .0005 * k) * np.cos(2 * np.pi * k / steps), .5 +
                           (r - .0005 * k) * np.sin(2 * np.pi * k / steps))
        uv = []
        for k in range(int(turns * steps)):
            uv += [[at(k, .4), at(k + 1, .4), at(k + 1, .3)], [at(k, .4), at(k + 1, .3), at(k, .3)]]
        return np.array(uv)

    def test_a_folded_sheet_is_taken_apart(self):
        uv = self.folded()
        self.assertGreater((A.shared(uv, 1024)[1] > .5).mean(), .3)
        piece = A.split(uv, 1024)
        pairs, _ = A.shared(uv, 1024)
        self.assertTrue((piece[pairs[:, 0]] != piece[pairs[:, 1]]).all())
        moved = uv + piece[:, None, None] * np.array([0, 3.])
        moved = moved / moved.max()
        self.assertEqual(len(A.shared(moved, 8192)[0]), 0)

    def test_a_sound_layout_is_left_alone(self):
        _, uv, f = block(24)
        self.assertEqual(A.split(uv[f], 1024).max(), 0)
        self.assertEqual(A.shared(uv[f], 1024)[1].max(), 0)

    def test_each_of_many_layers_is_told_from_every_other(self):
        t = np.array([[(.1, .1), (.6, .1), (.1, .6)]] * 4)
        self.assertEqual(len(A.shared(t, 256)[0]), 6)


@unittest.skipUnless(WITH_BLENDER, "one real bake: --blender")
class Bake(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t = tempfile.TemporaryDirectory()
        cls.at = Path(cls.t.name)
        v, uv, f = block(60, bumps=.004)
        (cls.at / "slab.glb").write_bytes(glb(v, uv, f, grain()))
        w, _, g = block(200, bumps=.004)
        z = np.c_[w[:, 0], -w[:, 2], w[:, 1]]  # metres, Z up, as clean/geometry.npz
        key, back = np.unique(np.round(z * 1e5).astype(int), axis=0, return_inverse=True)
        first = np.zeros(len(key), int)
        first[back.ravel()] = np.arange(len(z))
        np.savez(cls.at / "geometry.npz", v=z[first].astype("f4"), f=back.ravel()[g].astype("i4"))

    @classmethod
    def tearDownClass(cls):
        cls.t.cleanup()

    def test_light(self):
        r = S.surface(self.at / "slab.glb", self.at / "geometry.npz", "one_hand", {"material": "wood"},
                      self.at / "out")
        self.assertLessEqual(r["triangles"], 8000)
        self.assertEqual(r["carried"]["points"], ["point.grip"])
        self.assertLess(
            np.abs(
                np.subtract(r["against_accepted"]["mean_colour_new"],
                            r["against_accepted"]["mean_colour_old"])).max(), 4)
        for step in r["small_marks"]:
            for m in step["materials"]:
                self.assertLessEqual(m["used_mm"], m["limit_mm"] + 1e-6)
        self.assertEqual(r["verdict"], "PASS (maps)", r["small_marks"][-1]["refused"])
        d = json.loads((self.at / "out/slab/check.json").read_text(encoding="utf-8"))
        self.assertTrue(d["maps_ok"], d["refused"])

    def test_keep(self):
        r = S.surface(self.at / "slab.glb", self.at / "geometry.npz", "keep", {
            "material": "wood",
            "id": "kept"
        }, self.at / "out")
        j, b = G.parse((self.at / "slab.glb").read_bytes())
        j2, b2 = G.parse(Path(r["file"]).read_bytes())
        for k in range(5):
            old, new = j["bufferViews"][k], j2["bufferViews"][k]
            self.assertEqual(b[old["byteOffset"]:old["byteOffset"] + old["byteLength"]],
                             b2[new["byteOffset"]:new["byteOffset"] + new["byteLength"]])

    def write_fine(self, name, v, f):
        z = np.c_[v[:, 0], -v[:, 2], v[:, 1]]
        key, back = np.unique(np.round(z * 1e5).astype(int), axis=0, return_inverse=True)
        first = np.zeros(len(key), int)
        first[back.ravel()] = np.arange(len(z))
        np.savez(self.at / (name + ".npz"), v=z[first].astype("f4"), f=back.ravel()[f].astype("i4"))
        return self.at / (name + ".npz")

    def test_the_margins_of_many_small_pieces_do_not_eat_the_picture(self):
        """a roof of 900 tiles: with the usual margins only 21 per cent of the picture were skin; on a real house 8, and its paint turned to blocks"""
        v, uv, f = block(2, size=(.03, .03, .01))
        at = [(.04 * a, .04 * b, 0) for a in range(30) for b in range(30)]
        (self.at / "tiles.glb").write_bytes(glb(np.concatenate([v + np.array(p, "<f4") for p in at]).astype("<f4"), np.tile(uv, (900, 1)), np.concatenate([f + len(v) * i for i in range(900)]), grain(), name="tiles"))
        r = S.surface(self.at / "tiles.glb", None, "prop", {"material": "wood", "id": "tiles"}, self.at / "out", triangles=30000)
        w = r["carried"]["layout"]
        self.assertGreater(w["fill"], .25, w)
        self.assertLess(w["margin"], 6)

    def test_a_thin_blade_keeps_its_two_sides_apart(self):
        """front one colour, back another, 6 mm thick, and the accepted skin 1.2 mm off the fine one"""
        c = grain(600, deep=16).astype(int)
        c[300:, 200:400] = np.clip(c[300:, 200:400] + [-90, -40, 60], 0, 255)  # one big face
        v, uv, f = block(40, size=(.05, .6, .0064))
        (self.at / "thin.glb").write_bytes(glb(v, uv, f, c.astype(np.uint8), name="thin"))
        w, _, g = block(160, size=(.0476, .5976, .004), bumps=.0002)
        w[:, 1] += .0012
        r = S.surface(self.at / "thin.glb", self.write_fine("thinfine", w, g), "focus", {
            "material": "wood",
            "id": "thin"
        }, self.at / "out")
        self.assertLess(r["against_accepted"]["colour_off_share"], .01, r["against_accepted"])
        self.assertLess(r["lost"]["colour_mended"], .05)

    def test_a_part_cut_off_later_does_not_shift_the_rest(self):
        w, _, g = block(160, bumps=.004)
        x, _, h = block(20, size=(.06, .06, .2))
        x += [0, .1, .14]
        r = S.surface(self.at / "slab.glb", self.write_fine("caped", np.r_[w, x], np.r_[g, h + len(w)]),
                      "one_hand", {
                          "material": "wood",
                          "id": "caped"
                      }, self.at / "out")
        self.assertLess(np.abs(r["carried"]["fine_shift_mm"]).max(), .5)
        self.assertLess(r["carried"]["accepted_to_fine_mm"][1], 1.6)
        self.assertEqual(r["carried"]["outline"], "accepted")

    def test_a_model_open_along_its_seams_comes_out_closed(self):
        """pieces that lie .1 mm apart: made lighter, the ground shone through the cracks"""
        v, uv, f = block(60, bumps=.004)
        v = v + np.repeat(
            np.array([[-1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0], [0, 0, -1], [0, 0, 1]]) * 1e-4, 3600,
            0).astype("<f4")
        (self.at / "loose.glb").write_bytes(glb(v, uv, f, grain(), name="loose"))
        r = S.surface(self.at / "loose.glb", self.at / "geometry.npz", "one_hand", {
            "material": "wood",
            "id": "loose"
        }, self.at / "out")
        self.assertGreater(r["carried"]["accepted_open_edges"], 500)
        self.assertEqual((r["carried"]["outline"], r["carried"]["open_edges"]), ("fine", 0))
        self.assertLess(r["against_accepted"]["colour_off_share"], .01)
        self.assertLess(r["lost"]["relief"], .01)

    @unittest.skipUnless(places.has_modules(sys.executable, ["pymeshlab"]), "pymeshlab is not installed (setup figures)")
    def test_a_figure_is_even_and_stays_in_its_pose(self):
        """what bends must have no long thin triangles, and its points stay where the accepted model has its skin"""
        v, uv, f = block(60, bumps=.004)
        v = v + np.repeat(
            np.array([[-1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0], [0, 0, -1], [0, 0, 1]]) * 1e-4, 3600,
            0).astype("<f4")
        (self.at / "bends.glb").write_bytes(glb(v, uv, f, grain(), name="bends"))
        r = S.surface(self.at / "bends.glb", self.at / "geometry.npz", "figure", {
            "material": "wood",
            "id": "bends"
        }, self.at / "out")
        d = np.load(self.at / "out/bends/bake/even.npz")
        p, t = d["v"], d["f"]
        e = np.stack([np.linalg.norm(p[t[:, i]] - p[t[:, i - 1]], axis=1) for i in range(3)], 1)
        high = np.linalg.norm(np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]), axis=1) / e.max(1)
        self.assertLess(np.percentile(e.max(1) / np.maximum(high, 1e-9), 99), 9)
        self.assertLessEqual(r["triangles"], 30000)
        self.assertLess(r["carried"]["low_to_accepted_mm"], 2)
        self.assertEqual(r["carried"]["open_edges"], 0)

    def test_a_model_bent_after_its_run(self):
        """stood up straight after it was made: 60 mm at the top, more than any lining up can mend"""
        v, uv, f = block(60, bumps=.004)
        v[:, 2] += .06 * (v[:, 1] / .3)**2
        (self.at / "bent.glb").write_bytes(glb(v, uv, f, grain(), name="bent"))
        with self.assertRaises(SystemExit):
            S.surface(self.at / "bent.glb", self.at / "geometry.npz", "keep", {
                "material": "wood",
                "id": "bent0"
            }, self.at / "out")
        r = S.surface(self.at / "bent.glb",
                      self.at / "geometry.npz",
                      "keep", {
                          "material": "wood",
                          "id": "bent"
                      },
                      self.at / "out",
                      was=self.at / "slab.glb")
        self.assertLess(r["carried"]["accepted_to_fine_mm"][1], .6, r["carried"])
        self.assertLess(r["lost"]["relief"], .01)

    def test_a_foreign_fine_shape_is_refused(self):
        d = dict(np.load(self.at / "geometry.npz"))
        d["v"] = d["v"] * [1, 2.2, 1]
        np.savez(self.at / "foreign.npz", **d)
        with self.assertRaises(SystemExit) as e:
            S.surface(self.at / "slab.glb", self.at / "foreign.npz", "focus", {
                "material": "wood",
                "id": "foreign"
            }, self.at / "out")
        self.assertIn("not this model", str(e.exception))


if __name__ == "__main__":
    unittest.main(argv=[a for a in sys.argv if a != "--blender"], verbosity=2)
