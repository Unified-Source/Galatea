"""Which joint holds which point of the skin. Limbs are stiff along the bone and give way only close to a joint; cloth gives way over a longer
stretch and follows its neighbours, so a cloak or a rag goes along without being torn."""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from bones import ARM, END, INDEX, LEG, NAMES, TRUNK

STANDARD = dict(limb=.062, skirt=.5, bare=None, cloak=False)
# limb   how far from an arm's bone its skin or sleeve reaches, as a share of the height
# skirt  how much of a robe's hem goes with the thighs (0: hangs from the hips, 1: goes with them wholly)
# bare   [dark, light]: on a skeleton or a pale body the brightness, 0 to 255, between which cloth ends and bare limb begins; None: all of it is one matter
# cloak  true: the cloth over the arms hangs from the shoulders and is not a sleeve; the bare arm moves under it (needs `bare`)


def ramp(x, a, b):
    u = np.clip((x - a) / (b - a), 0, 1)
    return u * u * (3 - 2 * u)


def weights(P, F, C, J, ways=None):
    o = {**STANDARD, **(ways or {})}
    H = P[:, 1].max()
    key = np.round(P / (1e-5 * H)).astype(np.int64)
    first, back = np.unique(key, axis=0, return_inverse=True)  # points that lie on one another move together
    back, n, m = back.ravel(), len(first), len(NAMES)
    count = np.bincount(back, minlength=n)
    join = lambda v: np.stack([np.bincount(back, v[:, i], n) / count for i in range(v.shape[1])], 1)
    Q, light = join(P), join(C).mean(1)
    E = np.concatenate([back[F[:, [0, 1]]], back[F[:, [1, 2]]], back[F[:, [2, 0]]]])
    E = np.unique(np.sort(E[E[:, 0] != E[:, 1]], 1), axis=0)
    A = sp.coo_matrix((np.ones(len(E) * 2), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), (n, n)).tocsr()
    deg = np.maximum(np.asarray(A.sum(1)).ravel(), 1)[:, None]
    bare = np.ones(n)
    if o["bare"]:  # read over the neighbourhood: a dark speck on a bone is no cloth
        bare = ramp(light, *o["bare"])
        for _ in range(12):
            bare = .5 * bare + .5 * (A @ bare) / deg[:, 0]
        bare = ramp(bare, .2, .5)
    x, y, z = Q.T

    def far(name):
        """distance to a bone"""
        a, b = J[name], J[END[name]]
        d = b - a
        t = np.clip((Q - a) @ d / (d @ d), 0, 1)
        return np.linalg.norm(Q - a - t[:, None] * d, axis=1)

    def chain(names, s, soft):
        """along a limb: each joint hands over to the next one within `soft` on both sides of the plane that halves the bend"""
        c, rest = np.zeros((n, m)), np.ones(n)
        for a, b in zip(names[::-1][:-1], names[::-1][1:]):
            j = J[f"{a}.{s}"]
            u, v = J[END[f"{a}.{s}"]] - j, j - J[f"{b}.{s}"]
            k = u / np.linalg.norm(u) + v / np.linalg.norm(v)
            t = ramp((Q - j) @ (k / np.linalg.norm(k)), -soft, soft)
            c[:, INDEX[f"{a}.{s}"]] = rest * t
            rest = rest * (1 - t)
        c[:, INDEX[f"{names[0]}.{s}"]] = rest
        return c

    # the trunk, by height; the head by the nearest of its bones, so that a stoop or a hood does no harm
    cols = TRUNK[:5]
    w = np.zeros((n, m))
    t = np.interp(y, [J[k][1] for k in cols], range(5))
    lo = np.clip(np.floor(t).astype(int), 0, 3)
    np.add.at(w, (np.arange(n), [INDEX[cols[i]] for i in lo]), 1 - (t - lo))
    np.add.at(w, (np.arange(n), [INDEX[cols[i + 1]] for i in lo]), t - lo)
    neck, head = J["spine.004"], J["spine.005"]
    up = J["head_end"] - neck
    along = (Q - neck) @ (up / np.linalg.norm(up)) / np.linalg.norm(up)
    mid = (np.abs(x - neck[0]) < .16 * H)
    at = (head - neck) @ up / (up @ up)
    hold = ramp(along, -.12, max(at, .05)) * mid
    top = ramp(along, max(at, .05) - .12, max(at, .05) + .12) * mid
    w *= (1 - hold)[:, None]
    w[:, INDEX["spine.004"]] += hold * (1 - top)
    w[:, INDEX["spine.005"]] += hold * top
    arms = {s: np.minimum.reduce([far(f"{b}.{s}") for b in ARM]) for s in "LR"}
    legs = {s: np.minimum.reduce([far(f"{b}.{s}") for b in LEG]) for s in "LR"}
    # whose skin is it: measured along the skin, not through the air, so that long fingers beside a knee stay with their hand
    L = sp.coo_matrix((np.linalg.norm(Q[E[:, 0]] - Q[E[:, 1]], axis=1) + 1e-9, (E[:, 0], E[:, 1])), (n, n)).tocsr()
    core = {}
    for s, sg in (("L", 1), ("R", -1)):
        lower = np.minimum(far(f"forearm.{s}"), far(f"hand.{s}"))
        core["arm", s] = (lower < .03 * H) & (lower < .5 * np.minimum(legs[s], legs["R" if s == "L" else "L"]))
        core["leg", s] = (np.minimum(far(f"shin.{s}"), far(f"foot.{s}")) < .05 * H) & (legs[s] < .5 * lower)
    core["trunk", ""] = (np.abs(x - J["spine.002"][0]) < .05 * H) & (y > J["spine"][1]) & (y < J["spine.003.001"][1])
    who = list(core)
    way = np.stack([dijkstra(L, directed=False, indices=np.flatnonzero(core[k]), min_only=True) if core[k].any() else np.full(n, np.inf) for k in who], 1)
    owner = np.where(np.isfinite(way).any(1), way.argmin(1), -1)
    scrap = owner < 0  # a piece that touches nothing goes with whatever is next to it
    if scrap.any() and (~scrap).any():
        owner[scrap] = owner[~scrap][cKDTree(Q[~scrap]).query(Q[scrap])[1]]
    hem = J["spine"][1] - .02 * H
    for s, sg in (("L", 1), ("R", -1)):
        a = ramp((x - J["spine"][0]) * sg, -.015 * H, .045 * H) * ramp(hem - y, -.01 * H, .11 * H) * o["skirt"]
        w *= (1 - a)[:, None]
        w[:, INDEX[f"thigh.{s}"]] += a
        ja = J[f"upper_arm.{s}"]
        a = ramp(x * sg, abs(ja[0]) * .5, abs(ja[0]) * 1.2) * ramp(y, ja[1] - .055 * H, ja[1]) * (1 - hold) * .5
        w *= (1 - a)[:, None]
        w[:, INDEX[f"shoulder.{s}"]] += a
    for s, sg in (("L", 1), ("R", -1)):
        own = x * sg > -.01 * H
        ja = J[f"upper_arm.{s}"]
        ax = J[f"forearm.{s}"] - ja
        go = (Q - ja) @ (ax / np.linalg.norm(ax))
        mine = owner == who.index(("arm", s))
        nearer = ~np.isin(owner, [who.index(("leg", q)) for q in "LR"]) & (mine | (arms[s] < legs[s]))
        h = J[f"hand_end.{s}"] - J[f"hand.{s}"]
        h = h / np.linalg.norm(h)
        off = np.linalg.norm(np.cross(Q - J[f"hand.{s}"], h), axis=1)
        finger = mine & ((Q - J[f"hand.{s}"]) @ (J[f"hand_end.{s}"] - J[f"hand.{s}"]) > 0) & (off < .22 * H)
        body = np.abs(x - J["spine.003"][0]) - abs(ja[0] - J["spine.003"][0]) * .82  # what lies further in is the chest, not the arm
        a = (1 - ramp(arms[s], .8 * o["limb"] * H, 1.12 * o["limb"] * H)) * ramp(go, -.01 * H, .05 * H) * ramp(body, -.012 * H, .012 * H) * own
        out = (arms[s] < 1.5 * o["limb"] * H) & (np.abs(x) > np.abs(J[f"forearm.{s}"][0]) * .95) & (y < J["spine.002"][1]) & own
        a = np.where(nearer, np.maximum(a, out), 0)
        a = np.where(finger, 1, a)
        if o["cloak"]:
            a = a * np.maximum(np.where(finger, ramp(bare, 0, .4), bare), .3 * (1 - ramp(np.linalg.norm(Q - ja, axis=1), .04 * H, .10 * H)))
        c = chain(ARM, s, .014 * H) * bare[:, None] + chain(ARM, s, .035 * H) * (1 - bare)[:, None]
        w = w * (1 - a)[:, None] + c * a[:, None]
        knee = J[f"shin.{s}"][1]
        naked = (bare > .5) if o["bare"] else (legs[s] < .055 * H)
        b = ((legs[s] < .07 * H) & naked & own & (y < J["spine"][1] - .03 * H) & ~nearer).astype(float)
        b[(y < knee * .8) & own & ~nearer] = 1
        q = b.copy()
        for _ in range(4):
            q = .5 * q + .5 * (A @ q) / deg[:, 0]
        q = np.where(b > 0, 1, ramp(q, .45, .9)) if o["bare"] else q
        w = w * (1 - q)[:, None] + chain(LEG, s, .014 * H) * q[:, None]
    bone = np.minimum.reduce([far(f"{b}.{s}") for b in ARM[1:] + LEG[1:] for s in "LR"])
    free = (1 - bare * (bone < .055 * H))[:, None]
    for _ in range(10):
        w = w * (1 - free) + free * (.5 * w + .5 * (A @ w) / deg)
    w = (w / w.sum(1, keepdims=True))[back]
    best = np.argsort(-w, 1)[:, :4]
    v = np.take_along_axis(w, best, 1)
    return best.astype("u1"), (v / v.sum(1, keepdims=True)).astype("f4")
