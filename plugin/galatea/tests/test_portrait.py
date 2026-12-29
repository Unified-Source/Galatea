"""the portrait and its hair without a picture of a person, a card or Blender.   python -I tests/test_portrait.py"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

CODE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE / "portrait"), str(CODE / "groom"), str(CODE / "heads"), str(CODE)]
import cv2
import numpy as np

import places


def ball(r=90., n=120):
    """a ball, mm; outside is outside"""
    a, b = np.meshgrid(np.linspace(0, np.pi, n), np.linspace(0, 2 * np.pi, 2 * n, endpoint=False), indexing="ij")
    v = r * np.stack([np.sin(a) * np.sin(b), np.cos(a), np.sin(a) * np.cos(b)], -1).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(n - 1), np.arange(2 * n), indexing="ij")
    k = lambda i, j: (i * 2 * n + j % (2 * n)).ravel()
    f = np.concatenate([np.c_[k(i, j), k(i + 1, j), k(i + 1, j + 1)], np.c_[k(i, j), k(i + 1, j + 1), k(i, j + 1)]])
    t = v[f]
    return v, f[np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) > 1e-9]


def head():
    """something with a face: a ball with a nose, a chin and a dent for each eye"""
    v, f = ball()
    g = lambda x, y, s, h: h * np.exp(-(((v[:, 0] - x) ** 2 + (v[:, 1] - y) ** 2) / (2 * s * s))) * (v[:, 2] > 0)
    v = v * [.85, 1.15, 1]
    v[:, 2] += g(0, -28, 8, 24) + g(0, -92, 16, 8) - g(31, 2, 12, 7) - g(-31, 2, 12, 7) - 40
    return v, f


class Laid(unittest.TestCase):
    """the sculpt comes in a size and place of its own"""

    def test_it_finds_its_place_although_it_has_hair(self):
        import register
        P, F = head()
        v = P * (1 + .12 * np.clip((P[:, 1:2] - 30) / 40, 0, 1))  # a head of hair the fitted head does not have
        a = np.radians(3.)
        R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        got, facts, _ = register.lay((v @ R.T + [4, -9, 2]) / 240, F, P, F)
        use = register.face(P)
        self.assertLess(np.linalg.norm(got - v, axis=1)[use].max(), .6)
        self.assertAlmostEqual(facts["scale_mm"], 240, delta=1)

    def test_its_form_is_never_changed(self):
        import register
        P, F = head()
        got, facts, _ = register.lay(P / 200, F, P, F)
        a, b = np.linalg.norm(P[::97] - P[5], axis=1) / 200, np.linalg.norm(got[::97] - got[5], axis=1)
        self.assertLess(np.ptp(b[a > .1] / a[a > .1]), 1e-6)


    def test_its_hair_is_seated_by_the_painted_outline_and_its_smaller_face_grows(self):
        import register
        P, F = head()
        hair = np.clip((P[:, 1:2] - 20) / 40, 0, 1) + np.clip((-60 - P[:, 2:3]) / 30, 0, 1)
        painted = P * (1 + .14 * hair)
        face = np.clip((P[:, 2:3] + 60) / 30, 0, 1)
        mid = P[P[:, 2] > -40].mean(0)
        sculpt = painted + (mid - painted) * .05 * face  # the sculptor's face is 5 % smaller than the painted one, his hair is not
        views = []
        for turn in (0., 45.):
            a = np.radians(turn)
            R = np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]])
            see = lambda q, R=R: (q @ R.T)[:, :2] * [3, -3] + [500, 480]
            on = np.zeros((1000, 1000), "u1")
            for t in see(painted)[F].astype("i4"):
                cv2.fillConvexPoly(on, t, 1)
            views.append((see, on.astype("f4"), 3., 2. if turn == 0 else 1.))
        got, facts, seat = register.lay((sculpt + [4, -9, 2]) / 240, F, P, F, views=views)
        self.assertGreater(facts["outline"], .95)
        crown = P[:, 1] > 60
        self.assertLess(np.median(register.cKDTree(painted).query(seat[crown])[0]), 3)  # its points lie up to 4 mm apart
        self.assertAlmostEqual(facts["face_smaller_than_painted"], .05, delta=.025)


class Shaped(unittest.TestCase):
    """the head takes the soft forms of the sculpt and keeps all that is its own"""

    def take(self, change):
        import form
        P, F = head()
        v = P + change(P)[:, None] * [0, 0, 1.]
        lip = P[np.argmin(np.linalg.norm(P - [0, -62, 60], axis=1))][None]
        skin = ((P[:, 2] > -20) & (np.abs(P[:, 0]) < 60) & (P[:, 1] > -100) & (P[:, 1] < 60)).astype(float)
        out, facts = form.restructure(P, F, v, F, skin, [(lip, 6.)])
        return P, F, (out - P)[:, 2], skin

    def test_a_cheek_comes_through_and_the_size_of_the_head_does_not(self):
        P, F, got, skin = self.take(lambda p: 2. + 1.5 * np.exp(-((np.abs(p[:, 0]) - 36) ** 2 + (p[:, 1] + 38) ** 2) / 72) * (p[:, 2] > 0))  # everything 2 mm too far out, and two cheeks
        at = lambda x, y: got[np.argmin(np.linalg.norm(P[:, :2] - [x, y], axis=1) + 99 * (P[:, 2] < 0))]
        self.assertGreater(at(36, -38), .38)
        self.assertLess(abs(at(0, -28)), .5)  # the profile stays
        self.assertLess(np.abs(got[skin == 0]).max(), .8)

    def test_lids_and_what_is_not_skin_stay(self):
        import form
        P, F, got, skin = self.take(lambda p: 1.5 * np.sin(p[:, 0] / 5))
        self.assertEqual(np.abs(got[form.eye(P) < 1]).max(), 0)
        self.assertLess(np.abs(got[P[:, 2] < -60]).max(), .01)

    def test_a_wall_inside_is_left_out(self):
        import form
        v, f = ball(25, 140)  # as fine as a sculpt: half a millimetre from point to point
        w = np.r_[v, v * .85]
        out, g = form.outside(w, np.r_[f, f[:, ::-1] + len(v)])
        self.assertGreater(np.linalg.norm(out, axis=1).min(), 24.9)
        self.assertGreater(len(g), .97 * len(f))

    def test_only_the_face_is_cut_out(self):
        import form
        P, F = head()
        v, f = form.cut_face(P, F)
        self.assertLess(len(f), .6 * len(F))
        self.assertGreater(v[:, 2].min(), -78)
        self.assertEqual(f.max() + 1, len(v))


class Eyes(unittest.TestCase):
    """the eyeball lies where the painted eye wants it, not where it lay in another head"""

    def painted(self, ball, lid=0):
        cam = [0, .02, 0, 3000., 512., 604., 1.2]
        import see as SEE
        R = SEE.rot(*cam[:3])
        eye, im, start = R[2] / cam[6], np.full((1200, 1024, 3), (196, 150, 128), "u1"), {}
        for k, s in (("l", 1), ("r", -1)):
            B = np.array(ball) * [s, 1, 1]
            q = R @ (B + .01036 * (eye - B) / np.linalg.norm(eye - B))
            x, y = cam[3] * q[:2] * [1, -1] / (1 - q[2] * cam[6]) + cam[4:6]
            c = (int(round(x * 16)), int(round(y * 16)))
            cv2.ellipse(im, c, (42 * 16, 19 * 16), 0, 0, 360, (236, 232, 230), -1, cv2.LINE_AA, 4)
            cv2.circle(im, c, 18 * 16, (70, 48, 34), -1, cv2.LINE_AA, 4)
            im[:int(y) - 18 + lid, int(x) - 60:int(x) + 60] = (196, 150, 128)  # the upper lid
            start[k] = [x, y + lid / 2, 18.]  # the dark part's own middle, as it is first read
        return im, start, cam

    def test_a_ball_is_found_again_wherever_it_lies(self):
        import eyes
        for ball in ([.0312, .0028, -.0107], [.0322, .0074, -.0107], [.0300, .0051, -.0107]):
            at, to = eyes.place(*self.painted(ball, lid=5))
            self.assertLess(np.abs(at - ball).max(), .0004, ball)
            self.assertLess(abs(np.degrees(np.arcsin(to[1]))), 3.)  # it looks at the painter without rolling up


class Even(unittest.TestCase):
    def test_what_is_evened_out_has_no_steps(self):
        from surface import even, relax, spread
        v, f = ball(60., 220)
        x = np.sin(v[:, 0] / 9) * np.cos(v[:, 1] / 7) + np.random.default_rng(2).normal(0, .3, len(v))
        middle = np.abs(v[:, 1]) < 40
        for got, most in ((even(v, x, 5.), .045), (spread(v, f, x, np.zeros(len(v)) + (v[:, 0] > 0) * 1e-3, 3.)[:, 0], .065)):
            self.assertLess(np.abs(got - relax(f, got, 2))[middle].max(), most * got[middle].std())


class Maps(unittest.TestCase):
    def test_an_ear_lets_light_through_and_a_skull_does_not(self):
        import maps
        from surface import normals
        v, f = ball(80., 90)
        thin = v * [1, 1, .03]
        self.assertGreater(np.median(maps.thickness(v, normals(v, f))), 2 * np.median(maps.thickness(thin, normals(thin, f))))

    def test_hairs_are_counted_where_they_begin(self):
        import maps
        v, f = ball(80., 90)
        uv = (np.stack([np.arctan2(v[:, 0], v[:, 2]) / 7 + .5, .5 - v[:, 1] / 200], 1))[f].astype("f4")
        root = v[(v[:, 0] > 30) & (v[:, 2] > 20)]
        hairs = root[:, None] + np.linspace(0, 1, 6)[None, :, None] * [0., -30., 0.]
        got = maps.groom(v, f, uv, 256, hairs, np.tile([.1, .1, .1], (len(root), 1)), np.zeros(len(v)))
        density = got["density"]
        self.assertGreater(density[:, 160:].max(), 4 * max(density[:, 40:110].max(), 1e-6))
        self.assertAlmostEqual(float(got["length"].max()), 30 / maps.LONGEST, delta=.05)

    def test_every_map_says_what_it_is(self):
        import maps
        self.assertTrue(all(len(x) > 10 for x in maps.WHAT.values()))


class Skin(unittest.TestCase):
    def test_lips_come_from_the_heads_line_even_when_the_painted_ones_lie_beside_it(self):
        import complexion
        from scipy.spatial import cKDTree
        P, F = head()
        U = np.stack([.5 + P[:, 0] / 300, .5 - P[:, 1] / 300], 1)
        front = (P[F][:, :, 2] > -30).all(1)
        F = F[front]
        far = np.where(P[:, 2] > -30, 0, 999)
        ring = lambda x, y, a, b, n=64: np.array([np.argmin(np.hypot(P[:, 0] - x - a * np.cos(t), P[:, 1] - y - b * np.sin(t)) + far) for t in np.linspace(0, 2 * np.pi, n, endpoint=False)])
        z = dict(c_border=ring(0, -62, 25, 9), c_seam=ring(0, -62, 22, 1.2), c_nosr=ring(9, -40, 4, 3), c_lash=ring(30, 3, 13, 5), c_fold=ring(30, 3, 16, 8), c_crease=ring(13, -42, 4, 5)[:20], c_edge=ring(14, -42, 3, 5)[:20])
        z["mir"] = cKDTree(P).query(P * [-1, 1, 1])[1]
        n = 1024
        im = np.full((n, n, 3), (150, 175, 215), "f4") / 255
        to = lambda x, y: (int((.5 + x / 300) * n), int((.5 - y / 300) * n))
        cv2.ellipse(im, to(4, -58), (int(25 / 300 * n), int(9 / 300 * n)), 0, 0, 360, (.4, .4, .75), -1)  # painted 4 mm too high and too far right
        cv2.circle(im, to(-40, -30), 4, (.2, .25, .35), -1)  # a mole
        got, plain, cut_at, height = complexion.drawn_skin(im, P, F, U[F], z, np.zeros(len(P)))
        red = lambda x, y: float(got[to(x, y)[1], to(x, y)[0], 2] - got[to(x, y)[1], to(x, y)[0], 1])
        self.assertGreater(red(0, -68), red(40, -10) + .025)  # the lower lip, where no paint was
        self.assertLess(got[to(-40, -30)[1], to(-40, -30)[0]].mean(), .5)  # the mole stays
        self.assertLess(got[to(9, -40)[1], to(9, -40)[0]].mean(), .35)  # the nostril is dark although none was painted
        skin = plain[to(4, -58)[1] - 20:to(4, -58)[1] + 20, to(4, -58)[0] - 60:to(4, -58)[0] + 60]
        self.assertLess(np.ptp(cv2.GaussianBlur(skin, (0, 0), 3).mean(2)), .06)  # nothing is left of the painted lips under the drawn ones
        self.assertTrue(np.isfinite(got).all() and np.isfinite(height).all())
        self.assertLess(np.abs(height).max(), .3)


class Volume(unittest.TestCase):
    def test_the_way_out_of_hair_is_measured_to_the_painted_edge(self):
        import volume
        a, share = np.zeros((400, 400), "f4"), np.zeros((400, 400), "f4")
        cv2.circle(a, (200, 200), 150, 1., -1)
        cv2.circle(share, (200, 200), 150, 1., -1)
        cv2.rectangle(share, (0, 230), (399, 399), 0., -1)  # below, the person's edge is skin
        far, ok = volume.reach(a, share, np.array([[200., 100.], [200., 320.], [200., 30.]]), np.array([[0, -1.], [0, 1.], [0, -1.]]), 4.)
        self.assertAlmostEqual(far[0], 50 / 4, delta=.8)
        self.assertTrue(ok[0])
        self.assertFalse(ok[1])  # an edge of skin says nothing about hair
        self.assertLess(far[2], 0)  # the head is too large there: back to the edge


class Locks(unittest.TestCase):
    """a ball as the skull (points 2 mm apart), and a sculpt round it: 10 mm of hair with grooves 4 mm apart that run from front to back"""

    @classmethod
    def setUpClass(cls):
        def ball(n, high):
            a, b = np.meshgrid(np.linspace(-1.1, 1.1, n), np.linspace(-.9, .9, n))
            d = np.stack([np.sin(b), np.cos(b) * np.cos(a), np.cos(b) * np.sin(a)], -1).reshape(-1, 3)
            i = np.arange(n * n).reshape(n, n)
            f = np.concatenate([np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:]], -1).reshape(-1, 3), np.stack([i[:-1, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 3)])
            return np.array([0, 25., -88.]) + d * (90 + high(d))[:, None], f
        cls.P, cls.F = ball(100, lambda d: 0 * d[:, 0])
        cls.v, cls.f = ball(320, lambda d: 10 + 1.2 * np.cos(2 * np.pi * d[:, 0] * 90 / 4))

    def shell(self, v):
        import volume
        n, run = len(self.P), np.tile([0., 0, -1], (len(self.P), 1))
        return volume.shell(self.P, self.F, v, np.zeros(n), np.full(n, 10.), np.ones(n), np.full(n, 40.), run)

    def grooves(self, q):
        x = q[:, 0]
        r = np.linalg.norm(q - [0, 25, -88], axis=1)
        inside = (np.abs(x) < 40) & (np.abs(q[:, 2] + 88) < 40)
        w = np.cos(2 * np.pi * x / r * 90 / 4)[inside]
        return np.polyfit(w, r[inside], 1)

    def test_the_sculpts_locks_come_through_and_its_holes_do_not(self):
        q, g, M, high, way = self.shell(self.v)
        self.assertGreater(self.grooves(q)[0], .55)
        self.assertAlmostEqual(self.grooves(q)[1], 100, delta=.4)
        self.assertGreater(np.median(np.abs(way[:, 2])), .7)
        self.assertEqual(M.shape, (len(q), len(self.P)))
        hole = self.v[np.linalg.norm(self.v - self.v[self.v[:, 1].argmax()], axis=1) > 9]
        r = np.linalg.norm(self.shell(hole)[0] - [0, 25, -88], axis=1)
        self.assertGreater(r.min(), 97)
        self.assertLess(r.max(), 103)

    def test_a_lump_across_the_hairs_goes_and_a_lock_stays(self):
        import volume
        q, g, *_ = self.shell(self.v)
        d = (q - [0, 25, -88]) / np.linalg.norm(q - [0, 25, -88], axis=1)[:, None]
        rough = q + d * (.8 * np.cos(2 * np.pi * d[:, 2] * 90 / 5))[:, None]
        way = np.array([0, 0, -1.]) - d * -d[:, 2:3]
        got = volume.combed(rough, g, way / np.linalg.norm(way, axis=1)[:, None])
        inside = (np.abs(q[:, 0]) < 40) & (np.abs(q[:, 2] + 88) < 40)
        r = np.linalg.norm(got - [0, 25, -88], axis=1)[inside]
        self.assertLess(abs(np.polyfit(np.cos(2 * np.pi * d[inside, 2] * 90 / 5), r, 1)[0]), .3)
        self.assertGreater(self.grooves(got)[0], .4)


class Hair(unittest.TestCase):
    def surface(self, hair):
        from surface import Surface
        v, f = ball()
        return Surface(v, f, hair(v), np.tile([0, -1., .01], (len(v), 1)))

    def test_it_grows_only_where_there_is_hair_and_stops_there(self):
        import strands
        S = self.surface(lambda v: (v[:, 1] > 20).astype(float))
        for name in strands.STYLES:
            p, r, t = strands.hair(S, dict(strands.style(dict(style=name)), count=4000), np.random.default_rng(1))
            self.assertTrue(np.isfinite(p).all() and (r > 0).all(), name)
            self.assertGreater(p[:, 0, 1].min(), 8, name)
            self.assertGreater(p[..., 1].min(), 4, name)  # it does not lie down on the forehead
            high = np.linalg.norm(p, axis=2) - 90
            self.assertGreater(high[:, 3:].min(), -.6, name)  # and not in the skin
            self.assertLess(np.abs(high[:, 0]).max(), .6, name)

    def test_shaved_sides_get_short_hair(self):
        import strands
        long = lambda h: (lambda p: np.median(np.linalg.norm(np.diff(p, axis=1), axis=2).sum(1)))(
            strands.hair(self.surface(lambda v: np.full(len(v), h)), dict(strands.style(dict(style="short")), count=3000), np.random.default_rng(1))[0])
        self.assertLess(long(.4), .35 * long(1.))

    def test_the_same_seed_gives_the_same_hair(self):
        import strands
        S, W = self.surface(lambda v: np.ones(len(v))), dict(strands.style(dict(style="curls")), count=1500)
        a, b = (strands.hair(S, W, np.random.default_rng(3))[0] for _ in "ab")
        self.assertTrue(np.array_equal(a, b))

    def test_what_is_not_there_is_named(self):
        import strands
        with self.assertRaisesRegex(ValueError, "no hair style 'mohawk'"):
            strands.style(dict(style="mohawk"))
        with self.assertRaisesRegex(ValueError, "no setting lenght"):
            strands.style(dict(style="short", lenght=3))
        self.assertEqual(strands.style(dict(style="short", count=5))["count"], 5)

    def test_unknown_places_are_filled_from_round_them(self):
        from surface import spread
        v, f = ball()
        got = spread(v, f, (v[:, 0] > 0).astype(float), (np.abs(v[:, 0]) > 50).astype(float))[:, 0]
        self.assertGreater(got[v[:, 0] > 50].min(), .99)
        self.assertLess(got[v[:, 0] < -50].max(), .01)
        self.assertLess(abs(got[np.abs(v[:, 0]) < 3].mean() - .5), .1)

    def test_painted_lines_are_read_the_way_they_run(self):
        import painted
        y, x = np.mgrid[:300, :300]
        for want in (0, 30, 80, 135):
            a = np.radians(want)
            im = (120 + 90 * np.sin((x * np.sin(a) - y * np.cos(a)) * .9))[..., None].repeat(3, 2).clip(0, 255).astype("u1")
            c, s, clear = painted.lines(im, np.ones((300, 300), "f4"))
            got = np.degrees(.5 * np.arctan2(s[150, 150], c[150, 150])) % 180
            self.assertLess(min(abs(got - want), 180 - abs(got - want)), 2)
            self.assertGreater(clear[150, 150], .9)


class Combed(unittest.TestCase):
    """a painted line has two ends: which of them is the root is decided for the whole head together"""

    def dome(self):
        a, b = np.meshgrid(np.linspace(-1.2, 1.2, 60), np.linspace(-.5, 1.5, 60))
        v = np.stack([95 * np.sin(a) * np.cos(b), 100 * np.sin(b) + 5, 95 * np.cos(a) * np.cos(b) - 90], -1).reshape(-1, 3)
        return v, ((v[:, 1] > 45) | (v[:, 2] < -80)).astype(float)

    def test_hair_combed_back_leaves_the_forehead(self):
        import painted
        v, hair = self.dome()
        want, _ = painted.wanted(v, "back", hair)
        front = (hair > .5) & (v[:, 1] < 70) & (v[:, 2] > -40)
        self.assertGreater(front.sum(), 40)
        self.assertGreater((want[front] @ [0, .8, -.6]).min(), .2)

    def test_hair_combed_back_falls_down_the_back_of_the_head(self):
        import painted
        way = painted.comb_of(np.array([[0, 70., -175], [0, 30., -180], [0, -10., -175], [0, 110., -80]]), "back")
        self.assertTrue((way[:3, 1] < -.5).all())
        self.assertLess(way[3, 2], 0)

    def test_from_a_parting_it_falls_to_both_sides(self):
        import painted
        v, hair = self.dome()
        want, sure = painted.wanted(v, "down", hair, 6.)
        top = v[:, 1] > 85
        for side in (-1, 1):
            beside = top & (side * (v[:, 0] - 6) > 5)
            self.assertGreater((side * want[beside, 0]).min(), .5)
        self.assertGreater(sure[top & (np.abs(v[:, 0] - 6) < 3)].min(), 2 * sure[top & (np.abs(v[:, 0] - 6) > 30)].max())

    def test_a_collar_of_the_hairs_colour_is_no_hair(self):
        import painted
        v, f = ball()
        hair = ((v[:, 1] > 40) | (v[:, 1] < -40)).astype(float)
        got = painted.from_the_head(v, f, hair) * hair
        self.assertEqual(got[v[:, 1] > 45].min(), 1)
        self.assertEqual(got[v[:, 1] < 0].max(), 0)

    def test_a_gleam_on_a_lock_leaves_no_bald_hole(self):
        import painted
        v, f = ball()
        own = (v[:, 2] > 40) & (v[:, 1] < 10)
        hair = ((v[:, 1] > 20) & (np.linalg.norm(v - v[v[:, 1].argmax()], axis=1) > 9)).astype(float)
        self.assertLess(hair[v[:, 1].argmax()], .5)
        got = painted.closed(v, f, hair, own.astype(float))
        self.assertEqual(got[v[:, 1] > 25].min(), 1)
        self.assertEqual(got[own].max(), 0)

    def test_grey_is_strange_in_red_hair_and_at_home_in_grey_hair(self):
        import painted
        red, grey = np.tile([35., 18, 22], (2, 1000, 1)), np.tile([35., 1, 1], (2, 1000, 1))
        red[0, :50] = [60, 1, 1]
        got = painted.strange(red, np.ones((2, 1000)))
        self.assertEqual((got[0, :50].min(), got[0, 50:].max(), got[1].max()), (1, 0, 0))
        self.assertEqual(painted.strange(grey, np.ones((2, 1000))).max(), 0)

    def test_neighbours_decide_where_a_line_lies_across(self):
        import painted
        rng = np.random.default_rng(1)
        v = np.c_[rng.uniform(0, 60, (6000, 2)), np.zeros(6000)]
        line = np.tile([1., 0, 0], (6000, 1)) * rng.choice([-1, 1], 6000)[:, None]
        want = np.c_[np.where(v[:, 0] < 15, 1., 0), np.ones(6000), np.zeros(6000)]  # only a quarter of them is told
        self.assertGreater((painted.agreed(v, line, want, np.ones(6000))[:, 0] > .8).mean(), .97)

    def test_a_parting_is_found_and_a_face_without_one_has_none(self):
        import painted
        k, cams = 4.4, dict(front=[0, 0, 0, 4400, 400, 500, 0])
        tone = dict(L=70., a=14., hue=52., rel=.32)
        lab = lambda *c: (painted.linear(np.array(c, "f4"))[0] ** (1 / 2.2) * 255).astype("u1")
        for at in (7, None):
            im, a = np.full((900, 800, 3), 200, "u1"), np.zeros((900, 800), "f4")
            cv2.circle(a, (400, 420), 330, 1, -1)
            im[a > 0] = lab(18, 1, 2)
            cv2.ellipse(im, (400, 520), (230, 220), 0, 0, 360, lab(70, 14, 18).tolist(), -1)
            if at is not None:
                cv2.line(im, (int(400 + at * k), 110), (int(400 + at * k), 310), lab(66, 13, 17).tolist(), 9)
            got = painted.parting(dict(front=(im, a)), cams, tone)
            self.assertIsNone(got) if at is None else self.assertAlmostEqual(got, at, delta=1.5)


class Told(unittest.TestCase):
    """what a picture shows: hair or skin, a stubble or a shaved chin, an ear or something else"""

    def setUp(self):
        import eyes
        self.eyes, self.tone = eyes, dict(L=60., a=14.)
        self.rng = np.random.default_rng(1)

    def test_red_hair_beside_brown_skin_is_hair(self):
        l, on = np.zeros((600, 400, 3), "f4"), np.zeros((600, 400), bool)
        on[50:580, 60:340] = True
        l[50:200] = 38, 22, 24
        l[200:] = 60, 14, 20
        got = self.eyes.as_crown(l, on, self.tone)
        self.assertTrue(got[100, 200])
        self.assertFalse(got[400, 200])
        l[50:200] = 14, 1, 1  # black hair: the usual tests know it, and this one would call shaded skin hair
        self.assertFalse(self.eyes.as_crown(l, on, self.tone).any())
        l[50:200] = 60, 14, 20  # a bald head: nothing on it is hair
        self.assertFalse(self.eyes.as_crown(l, on, self.tone).any())

    def test_a_jaw_in_its_own_shade_reaches_to_the_ground(self):
        import edge
        y, x = np.mgrid[:900, :900].astype("f4")
        jaw = np.hypot((x - 450) / 210, (y - 420) / 250) < 1
        neck = (np.abs(x - 450) < 150) & (y > 420)
        im = np.zeros((900, 900, 3), "f4") + np.float32([80, 0, 0])
        im[neck] = 38, 13, 15
        im[jaw] = 62, 14, 18
        im[jaw, 0] -= 18 * np.clip((400 - x[jaw]) / 110, 0, 1)  # the left cheek lies in its own shade, and the reader stopped where that begins
        a = np.radians(np.arange(-117, 118, 3.))
        c = np.array([450., 420.])
        true = 1 / np.hypot(np.sin(a) / 210, np.cos(a) / 250)
        short = true - np.interp(np.degrees(a), [-95, -80, -52, -26], [0, 28, 28, 0])
        line = lambda r: c + np.c_[np.sin(a), np.cos(a)] * r[:, None]
        got, sure = edge.past_shade(im, jaw | neck, line(short), c, dict(L=62., a=14.), 480.)
        off = np.linalg.norm(got - c, axis=1) - true
        where = (np.degrees(a) < -34) & (np.degrees(a) > -76)
        self.assertGreater((short - true)[where].min(), -29)
        self.assertLess(np.abs(off[where]).max(), 9)
        self.assertLess(np.abs(off[np.degrees(a) > 0]).max(), 6)  # the lit side was right and stays
        self.assertGreater(sure[where].mean(), .8)
        got, sure = edge.past_shade(im, np.ones_like(jaw), line(short), c, dict(L=62., a=14.), 480.)  # hair all round: no ground, no word
        self.assertTrue(np.allclose(got, line(short)))

    def test_a_brow_is_told_from_shade_gloss_and_lashes(self):
        l = np.zeros((1200, 1032, 3), "f4") + np.float32([62, 14, 18]) + self.rng.normal(0, .6, (1200, 1032, 3)).astype("f4")
        y, x = np.mgrid[:1200, :1032]
        l[..., 0] -= 14 * np.exp(-((x - 516) ** 2 + (y - 560) ** 2) / 3000)  # shade beside the nose
        brow = (np.abs(y - (490 + (x - 660) ** 2 / 500)) < 24) & (np.abs(x - 660) < 90)
        l[brow] = [42, 13, 34]
        l[brow & (np.abs(x - 620) < 15), 0] = 54  # gloss
        lash = [[x, 565 + (x - 654) ** 2 / 200] for x in range(590, 720, 5)]
        got, = self.eyes.brows(l, [lash], 516)
        m = np.zeros(brow.shape, "u1")
        cv2.fillPoly(m, [np.array(got)], 1)
        self.assertGreater((brow & (m > 0)).sum() / (brow | (m > 0)).sum(), .8)
        l[(x > 560) & (y < 535)] = 25, 10, 12  # a lock of hair over it: this brow is left to the other one
        self.assertEqual(self.eyes.brows(l, [lash], 516), [])

    def test_a_grey_stubble_is_seen_by_its_single_hairs(self):
        L = np.full((1200, 1032), 60, "f4") + self.rng.normal(0, 1.2, (1200, 1032)).astype("f4")
        self.assertFalse(self.eyes.stubbled(L, 900, 516))
        y, x = self.rng.integers(930, 1100, 9000), self.rng.integers(400, 640, 9000)
        L[y, x], L[y + 1, x] = 95, 25
        self.assertTrue(self.eyes.stubbled(L, 900, 516))

    def test_what_cannot_be_an_ear_is_not_taken_for_one(self):
        import ears
        o = lambda up, down, out: (595 + up / ears.MM, 595 + down / ears.MM, out / ears.MM)
        edge = [np.zeros(3), np.ones(3)]
        got = ears.likely([o(-4, 52, 82), o(-4, 52, 118)], edge)  # the second is long hair beside the head
        self.assertEqual(len(got), 1)
        self.assertIs(got[0][1], edge[0])
        self.assertEqual(ears.likely([None, o(-60, 52, 82)], edge), [])


class Brows(unittest.TestCase):
    CAM = [0, 0, 0, 4454., 950, 1080, .7]

    def drawn(self, sides=(1, -1)):
        """a front picture with painted brows, and their outlines"""
        im, lines = np.full((1880, 1900, 3), (205, 165, 140), "u1"), []
        for s in sides:
            o = np.array([(950 + s * x, 1080 - y) for x, y in ((50, 85), (100, 105), (170, 112), (240, 92), (170, 92), (100, 80), (52, 68))])
            cv2.fillPoly(im, [o.astype("i4")], (60, 40, 32))
            lines.append(o.tolist())
        return cv2.GaussianBlur(im, (0, 0), 2), lines

    def grow(self, sides=(1, -1)):
        import brows
        P, F = head()
        im, lines = self.drawn(sides)
        return (P, F, *brows.brows(P, F, im, self.CAM, lines, dict(L=71.), np.random.default_rng(5)))

    def test_single_hairs_in_the_painted_outline(self):
        from scipy.spatial import cKDTree
        P, F, p, r, t, colour, tones = self.grow()
        self.assertGreater(len(p), 500)
        for side in (1, -1):
            q = p[p[:, 0, 0] * side > 0]
            self.assertGreater(len(q), 250)
            self.assertGreaterEqual(cKDTree(q[:, 0]).query(q[:, 0], 2)[0][:, 1].min(), .23)
            self.assertGreater(np.abs(q[:, 0, 0]).min(), 8)
            self.assertLess(np.abs(q[:, 0, 0]).max(), 58)
            self.assertGreater((np.diff(q[:, [0, -1], 0], axis=1)[:, 0] * side > 0).mean(), .95)  # outwards
        self.assertLess(colour.mean(), .06)
        self.assertEqual(tones.shape, (len(p), 3))
        self.assertLess(tones.mean(), .06)

    def test_a_hidden_brow_is_the_other_ones_mirror_picture(self):
        p = self.grow((1, ))[2]
        left, right = p[p[:, 0, 0] > 0][:, 0], p[p[:, 0, 0] < 0][:, 0] * [-1, 1, 1]
        self.assertLess(np.abs(left.mean(0) - right.mean(0)).max(), 1.)


class Stubble(unittest.TestCase):
    def test_single_hairs_are_dark_or_white_and_not_the_mixture(self):
        with mock.patch.dict(os.environ, HEAD="."):
            import build
        rng = np.random.default_rng(1)
        mixed = np.r_[rng.normal([50, 6, 8], [9, 1, 1], (3000, 3)), rng.normal([76, 2, 3], [4, 1, 1], (1000, 3))]
        none = np.zeros((0, 4))
        got = build.single(mixed, 70., 24., none)
        self.assertEqual(got.shape, (4000, 3))
        self.assertLess(((got[:, 0] > 35) & (got[:, 0] < 72)).mean(), .02)
        self.assertGreater((got[:, 0] > 72).mean(), .15)
        dark = build.single(mixed[:3000] * [.6, 1, 1], 70., 24., none)
        self.assertLess(dark[:, 0].max(), 30)
        lines = np.c_[np.tile([88., 2, 3], (1000, 1)), np.full(1000, 15.)]  # white hairs with brown skin between them, which is all a softened picture shows
        white = build.single(mixed[:3000] * [.6, 1, 1], 70., 24., np.r_[lines, lines * [.4, 1, 1, -1]])
        self.assertAlmostEqual((white[:, 0] > 85).mean(), .5, delta=.05)


class Pictures(unittest.TestCase):
    def test_a_person_before_a_ground_that_grows_darker(self):
        import pictures
        h, w = 900, 800
        im = np.broadcast_to(np.linspace(215, 185, w)[None, :, None], (h, w, 3)).astype("u1").copy()
        cv2.ellipse(im, (400, 400), (170, 230), 0, 0, 360, (150, 100, 80), -1)
        im[600:, 150:650] = (60, 60, 66)
        cv2.circle(im, (350, 350), 12, (200, 200, 200), -1)  # the white of an eye, as grey as the ground
        a = pictures.apart(im, np.ones((h, w), bool))
        self.assertGreater(a[350, 350], .95)
        self.assertGreater(a[850, 400], .95)
        self.assertLess(a[100, 100], .05)
        self.assertLess(abs((a > .5).sum() / ((np.hypot((np.mgrid[:h, :w][1] - 400) / 170, (np.mgrid[:h, :w][0] - 400) / 230) < 1) | ((np.mgrid[:h, :w][0] >= 600) & (np.abs(np.mgrid[:h, :w][1] - 400) < 250))).sum() - 1), .02)


class Command(unittest.TestCase):
    def say(self, *a, out):
        r = subprocess.run([sys.executable, "-B", str(CODE / "portrait/portrait.py"), *a], env=places.quiet_env(GALATEA_OUT=out), capture_output=True, text=True, encoding="utf-8")
        return r.returncode, r.stderr

    def test_it_wants_a_finished_head(self):
        with tempfile.TemporaryDirectory() as d:
            code, said = self.say("nobody", out=d)
            self.assertEqual(code, 1)
            self.assertIn("no finished head 'nobody'", said)
            self.assertFalse((Path(d) / "heads").exists())

    def test_a_sculpt_too_large_for_the_card_is_tried_a_step_coarser(self):
        import portrait
        import make
        names = [(portrait, "run"), (make, "card"), (make, "engine_env"), (places, "models_ready"), (places, "script")]
        tried, was = [], [getattr(*n) for n in names]
        with tempfile.TemporaryDirectory() as d:
            def run(at, *a):
                tried.append(json.loads((at / "order.json").read_text()))
                if len(tried) < fails:
                    raise portrait.Stop("The step 'sculpt' did not finish: the card ran out of memory.")
            for n, to in zip(names, (run, lambda: (0, "a card", 24), lambda i: {}, lambda: Path(d), lambda *a, **k: [])):
                setattr(*n, to)
            try:
                fails = 2
                portrait.sculpt(Path(d), 5)
                self.assertEqual(tried, [dict(seed=5, asked=5, fine=1536), dict(seed=5, asked=5, fine=1024)])
                fails = 99
                with self.assertRaises(portrait.Stop):
                    portrait.sculpt(Path(d), 5)
                self.assertEqual(len(tried), 4)
            finally:
                for n, to in zip(names, was):
                    setattr(*n, to)

    def test_every_light_is_known_to_the_scene(self):
        import portrait
        scene = (CODE / "portrait" / "scene_bl.py").read_text(encoding="utf-8")
        for k in portrait.LIGHTS:
            self.assertTrue(not k or f"{k}=" in scene or f'"{k}"' in scene, k)

    def test_a_wrong_step_is_named(self):
        with tempfile.TemporaryDirectory() as d:
            H = Path(d) / "heads/one"
            H.mkdir(parents=True)
            for f in ("skin.png", "hairs.npz"):
                (H / f).write_bytes(b"")
            (H / "character.json").write_text(json.dumps(dict(name="one")))
            self.assertIn("no step 'shave'", self.say("one", "--from", "shave", out=d)[1])


if __name__ == "__main__":
    unittest.main()
