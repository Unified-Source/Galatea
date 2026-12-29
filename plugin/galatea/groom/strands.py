"""Single hairs over a surface that knows how much hair it carries and which way it runs (painted.py): guides are combed along the surface, and every guide gets a small lock of hairs round it.

    hair(surface, settings, rng) -> places (hairs x steps x 3, mm), half thickness (mm), tone (0 dark .. 1 light)

The settings, all in mm (STYLES holds sets of them; character.json "hair" changes single ones):
    count       how many hairs              each    how many of them to a lock
    long        length of a hair, from to   lift    how far it stands off the surface in its middle
    lock        width of a lock at its root, and at its tips
    curl        radius and length of one turn of a curl; 0 0 for none
    wild        how far a lock turns out of the combed way, radians
    stray       share of hairs that leave their lock
    thick       thickness of a hair
    relief      how far locks and braids stand out: what the portraits show lighter lies higher (volume.py)
"""
import numpy as np

from surface import smooth, unit

STYLES = {
    "swept": dict(comb="back", count=140000, each=6, long=[26, 46], lift=.55, lock=[2., 1.3], curl=[0, 0], wild=.05, stray=.07, thick=.075, relief=3.),  # hair drawn back, pinned up or braided: it lies on the sculpted form
    "short": dict(comb="down", count=110000, each=6, long=[9, 17], lift=1.6, lock=[1.8, .9], curl=[0, 0], wild=.22, stray=.10, thick=.075, relief=.8),  # a crop, or tousled hair on its sculpted form
    "loose": dict(comb="down", count=130000, each=8, long=[75, 135], lift=.8, lock=[2.8, 1.8], curl=[.4, 45], wild=.035, stray=.05, thick=.075, relief=1.2),  # longer hair that falls
    "curls": dict(comb="down", count=80000, each=8, long=[13, 22], lift=1.5, lock=[.9, .5], curl=[1.25, 4.6], wild=1.4, stray=.10, thick=.07, relief=2.),  # small tight curls
}
STEPS = 24


def guides(S, rng, count, long, wild, thin, steps=STEPS):
    weight = smooth(.06, .7, S.hair) * thin
    p, n, way, h = S.at(S.roots(rng, count, weight))
    size = rng.uniform(*long, count) * (.10 + .90 * smooth(.35, .95, h))  # where the sides are shaved the hair is short
    turn = rng.normal(0, wild, count)
    line, out, held = [p], [n], [h]
    last = None
    for k in range(1, steps):
        c, s = np.cos(turn)[:, None], np.sin(turn)[:, None]
        d = unit(way * c + np.cross(n, way) * s)
        d = d if last is None else unit(.55 * last + .45 * d)
        last = unit(d - n * (d * n).sum(1, keepdims=True))
        p, n, way, h = S.at(p + last * (size / (steps - 1))[:, None])
        line.append(p), out.append(n), held.append(h)
    line, out = np.stack(line, 1), np.stack(out, 1)
    for _ in range(2):
        line[:, 1:-1] = .25 * line[:, :-2] + .5 * line[:, 1:-1] + .25 * line[:, 2:]
    ends = np.minimum.accumulate(np.stack(held, 1) > .30, axis=1)  # a hair stops where the hair stops: it does not lie down on a forehead or an ear
    ends[:, 0] = True
    last = ends.sum(1) - 1
    return line, unit(out), last, size


def along(a, i, at):
    """the values of guide i at the steps `at`, which may lie between two"""
    lo = np.clip(at.astype(int), 0, a.shape[1] - 2)
    t = (at - lo)[..., None]
    return a[i[:, None], lo] * (1 - t) + a[i[:, None], lo + 1] * t


def hair(S, W, rng, thin=1.):
    """thin: 0..1 at the points, how much of the full hair grows there; at a hairline it gets less and finer"""
    n_ = max(1, int(W["count"] / W["each"]))
    line, out, last, size = guides(S, rng, n_, W["long"], W["wild"], thin)
    good = np.flatnonzero(last >= 3)
    i = np.repeat(good, W["each"])
    n = len(i)
    if not n:
        return np.zeros((0, STEPS, 3)), np.zeros((0, STEPS)), np.zeros(0)
    t = np.linspace(0, 1, STEPS)[None]
    one = lambda a=0., b=1.: rng.uniform(a, b, (n, 1))
    stray = one() < W["stray"]
    at = last[i, None] * one(.72, 1.) * t
    p, o = along(line, i, at), unit(along(out, i, at))
    side = unit(np.cross(o, unit(np.gradient(p, axis=1))))
    short = smooth(1.5, 10, size)[i, None]  # a hair of 2 mm has no lock and no lift
    wide = W["lock"][0] * (1 - t) + W["lock"][1] * t
    a, r = one(0, 2 * np.pi), np.sqrt(one())
    x = r * np.cos(a) * wide * .5 + stray * rng.normal(0, 1.1, (n, 1)) * t ** 2 * short
    y = np.abs(r * np.sin(a)) * wide * .3
    lock = lambda a=0., b=1.: rng.uniform(a, b, len(line))[i, None]  # one number for a whole lock
    y = y + W["lift"] * lock(.35, 1.) * np.sin(np.pi * np.clip(t * 1.05, 0, 1) ** .8) * short + .10 + stray * one(.2, 1.3) * t * short
    x = x + .35 * np.sin(lock(0, 6.28) + 5 * t) * W["lift"] * short * t
    R, turn = W["curl"]
    if R:
        coil = lock(0, 6.28) + lock(.8, 1.25) * 2 * np.pi * at / (STEPS - 1) * size[i, None] / turn * np.where(lock() < .5, -1, 1)
        grow = R * smooth(0, .18, t) * lock(.65, 1.25) * short
        x, y = x + grow * np.cos(coil), y + grow * (1 + np.sin(coil))
    p = p + side * x[..., None] + o * y[..., None]
    root, m, _, h = S.at(p[:, 0])
    if np.ndim(thin):
        h = h * (.35 + .65 * thin[S.tree.query(p[:, 0])[1]])
    p += (root - .3 * m - p[:, 0])[:, None] * np.exp(-9 * t)[..., None]  # it grows out of the skin
    thick = W["thick"] / 2 * one(.75, 1.15) * (1 - .25 * t - .67 * t ** 5) * (.55 + .45 * smooth(.2, .8, h)[:, None])
    tone = np.clip(.5 + rng.normal(0, .16, len(line))[i] + rng.normal(0, .15, n), 0, 1)
    return p, thick, tone


def style(given):
    """a style's settings with the person's own changes"""
    given = dict(given or {})
    name = given.pop("style", "short")
    if name not in STYLES:
        raise ValueError(f"There is no hair style '{name}'. There are: {', '.join(STYLES)}")
    lost = set(given) - set(STYLES[name]) - {"color", "seed", "off", "part"}
    if lost:
        raise ValueError(f"hair has no setting {', '.join(sorted(lost))}. It has: {', '.join(STYLES[name])}, color, seed, part, off")
    return dict(STYLES[name], seed=1, **given) if "seed" not in given else dict(STYLES[name], **given)
