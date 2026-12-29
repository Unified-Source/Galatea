"""The skin picture of the portrait. The painting gives what makes the person: the skin's tone, freckles, moles, wrinkles on forehead, cheeks, chin and the bridge of the nose.
Lips, nostrils, lids, ears, brows, beard, neck and scalp are cut out of it, because a painted edge never lies exactly on the head's own edge. They are drawn from the head's own lines instead,
which every head has at the same points, and from the painting only their colour is taken, as a number.

    drawn_skin(im, P, F, uv, z, around, much, brow, lip) -> the picture (BGR 0..1), the same without lips, lids and brows (for its relief), the cut at the points (1 = not from the painting),
    height of the general skin in mm
much: 0..1 at the points, the beard. brow: how close its hairs stand at the points, 0..1, and their colour (linear). lip: the lips' colour against the skin's (lip_colour)
"""
import cv2
import numpy as np
from scipy.spatial import cKDTree

import form
from surface import smooth

LINES = ("c_nosr", "c_lash", "c_fold", "c_crease", "c_edge")  # on one half; the other half is their mirror
NOSTRIL, WET = np.array([24., 17., 12.]), np.array([-1., 4., 0.])  # Lab: the dark of a nostril; the rim of a lid against the skin


def blur(a, s, w=None):
    """evened out over s points; w: only what counts is looked at"""
    if w is None:
        return cv2.GaussianBlur(a.astype("f4"), (0, 0), s)
    k = max(1, int(s / 6))  # wide blurs on a smaller picture
    small = lambda x: cv2.resize(x.astype("f4"), None, fx=1 / k, fy=1 / k, interpolation=cv2.INTER_AREA)
    w = np.maximum(w, 1e-5)
    up, down = cv2.GaussianBlur(small(a * w[..., None]), (0, 0), s / k), cv2.GaussianBlur(small(w), (0, 0), s / k)
    return cv2.resize(up / down[..., None], a.shape[1::-1], interpolation=cv2.INTER_CUBIC)


def filled(lab, keep):
    """what is not kept is filled from the skin at its own edge: a small gap from right beside it, only the middle of a wide one from further away. So no edge can be seen"""
    out = blur(lab, 160, keep + 1e-4)
    for s in (80, 40, 20, 10, 5, 2.5):
        w = np.clip(blur(keep, s) * 2.5, 0, 1)[..., None]
        out = out * (1 - w) + blur(lab, s, keep) * w
    k = keep[..., None]
    return lab * k + out * (1 - k)


def signed(loop, n):
    """points of the picture: how far inside a closed line each place lies (outside negative)"""
    inside = np.zeros((n, n), "u1")
    cv2.fillPoly(inside, [np.round(loop * 16).astype("i4")], 1, shift=4)
    return cv2.distanceTransform(inside, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - inside, cv2.DIST_L2, 5)


def mottled(n, sizes, seed):
    """even noise of several sizes, about -1..1"""
    r, out = np.random.default_rng(seed), np.zeros((n, n), "f4")
    for s, w in sizes:
        k = max(1, int(s))
        a = cv2.GaussianBlur(r.standard_normal((n // k + 2, n // k + 2)).astype("f4"), (0, 0), 1)
        out += w * cv2.resize(a / a.std(), (n, n), interpolation=cv2.INTER_CUBIC)
    return out


def general(p):
    """how skin differs by place on every face, Lab: redder cheeks, nose and ears, a yellower forehead, darker round the eyes"""
    x, y, z = np.abs(p[..., 0]), p[..., 1], p[..., 2]
    g = lambda cx, cy, sx, sy: np.exp(-((x - cx) / sx) ** 2 - ((y - cy) / sy) ** 2) * smooth(-70, -40, z)
    cheek, nose, brow, eye, chin = g(42, -32, 20, 18), g(0, -32, 15, 13), g(0, 50, 48, 24), g(31, 0, 23, 13), g(0, -92, 18, 12)
    return np.stack([.8 * brow - 2.2 * eye, 3. * cheek + 3.4 * nose + 1.6 * chin + .8 * eye, 1.2 * brow - 1. * eye - .6 * nose], -1)


def lip_colour(front, cam, P, z, look, through):
    """the lips against the skin round them, Lab: seen in the front portrait itself, halfway between the lip's edge and the line where the lips meet"""
    a, b = P[z["c_border"]], P[z["c_seam"]]
    near = cKDTree(b[:, :2]).query(a[:, :2])[1]
    side = a + (a - b[near]) * .9  # as far outside the lip as the other is inside
    got = [np.median(look(front, through(cam, q[np.abs(q[:, 0]) < 14] * .001)[0]), 0) for q in ((a + b[near]) / 2, side)]
    return got[0] - got[1]


def drawn_skin(im, P, F, uv, z, around, much=None, brow=None, lip=None, strokes=None, seed=5):
    n = im.shape[0]
    lab = cv2.cvtColor(im.astype("f4"), cv2.COLOR_BGR2LAB)
    place = form.drawn(uv, F, P, n).astype("f4")
    at = np.zeros((len(P), 2))
    at[F.ravel()] = uv.reshape(-1, 2) * n  # each point's place in the picture
    both = lambda k: [at[z[k]], at[z["mir"][z[k]]]]
    length = lambda q: np.linalg.norm(np.diff(q, axis=0), axis=1).sum()
    mm = {k: length(P[z[k]]) / length(at[z[k]]) for k in LINES + ("c_border", "c_seam")}  # mm to a point of the picture there
    border, seam = signed(at[z["c_border"]], n) * mm["c_border"], signed(at[z["c_seam"]], n) * mm["c_seam"]
    holes = np.maximum(*[signed(q, n) for q in both("c_nosr")]) * mm["c_nosr"]
    lash = np.maximum(*[signed(q, n) for q in both("c_lash")]) * mm["c_lash"]
    fold = np.maximum(*[signed(q, n) for q in both("c_fold")]) * mm["c_fold"]
    wing = np.ones((n, n), "u1")
    for k in ("c_crease", "c_edge"):
        for q in both(k):
            cv2.polylines(wing, [np.round(q).astype("i4")], False, 0, 1)
    wing = cv2.distanceTransform(wing, cv2.DIST_L2, 5) * mm["c_edge"]  # how far from the crease round the nostril's wing

    x, y, depth = place[..., 0], place[..., 1], place[..., 2]
    ear, hairs = form.drawn(uv, F, around, n), form.drawn(uv, F, much, n) if much is not None else np.zeros((n, n), "f4")
    brow, under = (brow[0], brow[1]) if brow else (None, None)
    brow = form.drawn(uv, F, brow, n) if under is not None else np.zeros((n, n), "f4")
    # first widely round every feature, for the skin that would lie there; then only what differs from that skin is cut: the painted lip, the shadow of a nostril, single painted hairs
    beard = smooth(.02, .1, blur(hairs, 8)) if hairs.any() else hairs
    zones = [smooth(-6., -4., border), np.maximum(smooth(-5., -3.5, holes), smooth(4.5, 3., wing)), smooth(-4., -2.5, fold), smooth(.02, .3, form.drawn(uv, F, form.brow(P), n)), beard]
    far = np.maximum.reduce([smooth(.03, .6, ear), smooth(-40, -64, depth), smooth(-96, -116, y), smooth(62, 84, y)])
    rest = lambda cut: np.clip(1 - np.maximum(far, cut), 0, 1).astype("f4")
    away = blur(lab, .8) - filled(lab, rest(np.maximum.reduce(zones[:4])))
    dark, odd = -away[..., 0], np.hypot(away[..., 1], away[..., 2])
    local = blur(lab, .8) - blur(lab, 9)  # a beard is wide: its hairs are looked for against what is right beside them
    found = [zones[0] * smooth(2.5, 6., np.maximum(away[..., 1], .5 * dark)), zones[1] * smooth(3., 8., dark), zones[2] * smooth(3., 8., dark), zones[3] * smooth(2., 5., np.maximum(dark, .8 * odd)),
             beard * smooth(1.2, 3., np.abs(local[..., 0])), smooth(.35, .8, hairs)]
    found = blur(cv2.dilate(np.maximum.reduce(found).astype("f4"), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))), 1.3)
    cut = 1 - rest(np.maximum.reduce([found, smooth(-.6, .1, border), smooth(-.8, -.1, holes), smooth(-.5, .2, fold)]))

    skin = filled(lab, 1 - cut)
    inner = cut < .05
    detail = lab - blur(lab, 22)
    spread = 1.4826 * np.median(np.abs(detail[inner] - np.median(detail[inner], 0)), 0)
    grain = mottled(n, ((1.5, .5), (4, .6), (11, .5)), seed)[..., None] * np.clip(spread, .3, 1.6)
    skin = skin + grain * blur(cut, 2)[..., None]
    even_tone = np.median(lab[inner], 0) + general(place)
    out = skin - .45 * np.clip(blur(skin, 60) - even_tone, -12, 12)  # about half of the painted light goes; the rest is also the person's colour
    tone = np.median(out[inner], 0)
    out[..., 0] -= 2.5 * blur(hairs, 4)
    out[..., 1:] -= 1.5 * blur(hairs, 4)[..., None]
    out += (np.array([-1., 3., 0.]) * (blur(ear, 8) * smooth(-58, -74, depth))[..., None]).astype("f4")
    plain = out.copy()

    if brow.any():  # between the single hairs lies their shadow
        soft = cv2.cvtColor(np.clip(np.asarray(under, "f4").reshape(1, 1, 3)[..., ::-1] ** (1 / 2.2), 0, 1), cv2.COLOR_BGR2LAB)[0, 0]
        share = (.26 * np.clip(blur(brow, 5), 0, 1))[..., None]
        out = out * (1 - share) + soft * share

    # lids: a darker crease, a rosy lid, the wet rim
    out[..., 0] -= 3.2 * np.exp(-(fold / .7) ** 2) + 1.6 * smooth(-.5, 1.5, fold)
    out[..., 1] += 2. * smooth(-.5, 1.5, fold)
    out += WET * smooth(-.3, .5, lash)[..., None]

    # nostrils
    dark = (.9 * smooth(-.2, 4., holes))[..., None]
    out[..., 1] += 2.5 * smooth(-3., 0, holes)
    out = out * (1 - dark) + NOSTRIL * dark

    # lips; their edge is never a drawn line
    border = border + .22 * mottled(n, ((3, .7), (7, .7)), seed + 3)
    colour = tone + np.clip([-7, 12, 2] if lip is None else lip * [.6, .9, 1], [-15, 6, -8], [-2, 22, 10])  # the light of the scene darkens them once more
    deep = np.clip(border / np.maximum(border - np.minimum(seam, 0), 1e-3), 0, 1)  # 0 at the lip's edge, 1 where the lips meet
    q = at[z["c_border"]]
    way = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[z["c_border"]], axis=0), axis=1))]
    near = np.argwhere(border > -3)
    d, i = cKDTree(q).query(near[:, ::-1] + .5, 3)
    w = 1 / (d + .5)
    w /= w.sum(1, keepdims=True)
    w[np.ptp(way[i], axis=1) > 8] = [1, 0, 0]
    s = (way[i] * w).sum(1)
    r = np.random.default_rng(seed + 1)
    line = sum(a * np.interp(s, np.arange(0, way[-1] + 2 * step, step), r.uniform(-1, 1, len(np.arange(0, way[-1] + 2 * step, step)))) for step, a in ((.55, .5), (1.2, .7)))
    crease = np.zeros((n, n), "f4")
    crease[near[:, 0], near[:, 1]] = line
    crease = blur(crease, .7) * smooth(.05, .3, deep) * smooth(-3., -1., border)
    upper = smooth(-66, -63, y)
    lips = colour + np.stack([-1.6 * upper + 2.4 * crease - 8. * smooth(.72, 1., deep), 2.5 * smooth(.7, 1., deep) + .5 * crease, 0 * deep], -1) + .5 * grain
    # full lips or thin ones: the outer half of the lip is only as red as the painting is round there, and to the corners the red runs out
    full = np.maximum(smooth(.2, .6, deep), np.clip(1.5 * blur(zones[0] * smooth(2., 5., away[..., 1]), 4), 0, 1))
    share = (.88 * smooth(-.5, 1.1, border) * full * smooth(26., 18.5, np.abs(x)))[..., None]
    out[..., 0] += 1.5 * np.exp(-((border + 1.1) / .8) ** 2)  # the light rim round the lips
    out = out * (1 - share) + lips * share
    mouth = smooth(-.2, 1.4, seam)[..., None]
    out = out * (1 - mouth) + np.array([30., 24., 12.]) * mouth

    pores = mottled(n, ((1.3, .55), (2.6, .6)), seed + 2)
    height = -.008 * np.abs(pores) * cut * (1 - smooth(-1, .5, border)) * (1 - smooth(-1, 1, holes)) + .11 * crease * smooth(0, 1, border) * (1 - mouth[..., 0])
    if strokes is not None:  # the painted lines are relief where the painting itself stays
        height = height + strokes * (1 - blur(cut, 1.5)) * (1 - .6 * blur(hairs, 4))
    picture = lambda a: np.clip(cv2.cvtColor(np.clip(a, [2, -60, -60], [98, 80, 80]).astype("f4"), cv2.COLOR_LAB2BGR), 0, 1)
    pick = np.clip(at.astype(int), 0, n - 1)
    return picture(out), picture(plain), cut[pick[:, 1], pick[:, 0]], height.astype("f4")
