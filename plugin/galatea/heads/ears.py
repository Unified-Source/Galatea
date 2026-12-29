"""the ears where the portraits show them. The lines that shape the head leave the ears alone, so they stood where the net has them: up to 12 mm too low on one of the samples.
    HEAD=folder ears.py        head.npz -> head.npz (the points before stay in it as P_ear)
The front picture gives the lobe and how far they stand out, against the plain ground, and the top where no hair lies on it; the side picture gives the back edge and the top. Every ear moves as one piece, and the skin within six
centimetres follows it in one smooth field, so there is no fold and no edge; the face in front of the temples stays as it is. What hair covers is not read; then the net's ear stays, and it says so.
character.json "ear": false (leave them), or any of {"up": mm, "back": mm, "out": mm, "size": 1.0} instead of what is read."""
import os, sys, json, numpy as np, cv2
from pathlib import Path

K = Path(__file__).resolve().parent
sys.path.insert(0, str(K))
import pics
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
import see as SEE, eyes, prep

ss = lambda x: (lambda t: t * t * (3 - 2 * t))(np.clip(x, 0, 1))
MM = .2245  # one point of the front picture at the eyes
ROWS = (430, 880)  # an ear is looked for between these rows; the pupils stand at 595
HIGH = (42, 82)  # mm: what an ear may measure from top to lobe
WHERE = ((-22, 18), (34, 72), (66, 96))  # mm from the pupils' height and the middle: where a top, a lobe and an outer edge can be; anything else was hair, a jaw or a shadow
FAR = .060  # so far round the ear the skin slides; nearer, and it lies in folds


def through(c, P):
    q = P @ SEE.rot(*c[:3]).T
    return c[3] * q[:, :2] * [1, -1] / (1 - q[:, 2:] * c[6]) + c[4:6]


def outline(on, mid):  # how far the person reaches to the left and to the right of the middle, row by row
    x = np.arange(on.shape[1])
    return [np.array([(s * (x[r] - mid)).max() if (r & (s * (x - mid) > 0)).any() else 0. for r in on]) for s in (-1, 1)]


def jump(e, a, b, k=10):  # between rows a and b: the row where the outline steps in most, over k rows
    r = np.arange(max(a, 0), min(b, len(e) - k))
    d = e[r] - e[r + k]
    i = d.argmax()
    at = r[i] + np.argmin(np.diff(e[r[i]:r[i] + k + 1]))  # inside the k rows, where the step itself is
    return int(at), float(d[i])


def bare(sk, e, mid, s):  # rows whose outermost points are skin, not hair
    r = np.zeros(len(e), bool)
    for y in range(len(e)):
        x = mid + s * (e[y] - np.arange(4, 16))
        x = np.round(x[(x > 0) & (x < sk.shape[1])]).astype(int)
        r[y] = len(x) > 6 and sk[y, x].mean() > .6
    return r


def longest(r):
    d = np.flatnonzero(np.diff(np.r_[0, r.astype(int), 0]))
    a, b = d[::2], d[1::2]
    return (0, 0) if not len(a) else (int(a[(b - a).argmax()]), int(b[(b - a).argmax()]))


def painted(on, sk, mid):  # each ear of the front picture: top, lobe (rows), how far out (points); None where it cannot be seen
    got = []
    for s, e in zip((-1, 1), outline(on, mid)):
        r = cv2.morphologyEx(bare(sk, e, mid, s).astype("u1")[:, None], cv2.MORPH_CLOSE, np.ones((9, 1), "u1"))[:, 0] > 0
        r[:ROWS[0]] = r[ROWS[1]:] = False
        a, b = longest(r)
        if b - a < 20 / MM: got.append(None); continue
        lobe, step = jump(e, a + int(16 / MM), min(b + 25, a + int(HIGH[1] / MM)))
        ok = step > 2.5 / MM
        got.append((a, lobe, float(np.percentile(e[a:lobe], 97))) if ok else None)
    return got


def skin_edge(sk, mid):  # the outline of the skin alone, without its single specks
    m = cv2.morphologyEx(sk.astype("u1"), cv2.MORPH_CLOSE, np.ones((9, 9), "u1"))
    n, part, size, _ = cv2.connectedComponentsWithStats(m)
    return outline(np.isin(part, 1 + np.flatnonzero(size[1:, 4] > 700)), mid)


def before_hair(sk, mid):  # ears that stand before long hair: there the skin's own outline steps out at the top and in at the lobe
    got = []
    for e in skin_edge(sk, mid):
        up = e[:ROWS[1]][::-1]
        top, out = jump(up, ROWS[1] - 1 - int(595 + 14 / MM), ROWS[1] - ROWS[0])  # looked for from a little under the pupils upwards
        top = ROWS[1] - 1 - top
        lobe, step = jump(e, top + int(HIGH[0] / MM), top + int(HIGH[1] / MM))
        got.append((top, lobe, float(np.percentile(e[top:lobe], 97))) if min(out, step) > 2.5 / MM else None)
    return got


def likely(got, edges):  # the ears that can be ears, each with the outline it was read from
    return [(g, e) for g, e in zip(got, edges) if g and all(a < (x - o) * MM < b for x, o, (a, b) in zip(g, (595, 595, 0), WHERE))]


def ends(line):  # where every run of skin begins and ends
    d = np.diff(np.r_[0, line.astype(int), 0])
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def side(sk, top, lobe, back):  # the ear in the side picture, looked for round the model's: its back edge before the hair, and its top under the hair
    m = cv2.morphologyEx(sk.astype("u1"), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    hi, x, y = lobe - top, [], []
    for k in range(int(top + .15 * hi), int(top + .45 * hi), 3):
        b = ends(m[k])[1]
        x += [b[np.abs(b - back).argmin()]] if len(b) else []
    x = np.array(x, float)
    if len(x) < 8 or np.subtract(*np.percentile(x, [80, 20])) > 5 / MM or abs(np.percentile(x, 85) - back) > 18 / MM: return None, None
    back = float(np.percentile(x, 85))
    for k in range(int(back - .32 * hi), int(back - .12 * hi), 3):
        a, b = ends(m[:, k])
        i = np.flatnonzero((a < top + .4 * hi) & (b > top + .4 * hi))
        y += [a[i[0]]] if len(i) else []
    ok = len(y) > 5 and abs(np.percentile(y, 15) - top) < 20 / MM
    return back, float(np.percentile(y, 15)) if ok else None


class Ear:
    """the ears as one piece each, and how far the skin round them goes along"""

    def __init__(self, P, Q, mir, seed):
        N = len(P)
        e = np.concatenate([Q[:, [a, (a + 1) % 4]] for a in range(4)])
        A = sp.csr_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (N, N))
        A = (A > 0).astype(float)
        on = seed & (P[:, 0] > 0)
        for _ in range(14): on = on | (A @ on > 0)
        for _ in range(6): on = on & ~(A @ ~on > 0)
        on &= P[:, 0] > 0
        L = sp.diags(1 / np.asarray(A.sum(1)).ravel()) @ A - sp.identity(N)
        i, o = np.flatnonzero(on), np.flatnonzero(~on)
        flat = splu(L[i][:, i].tocsc()).solve(-(L[i][:, o] @ P[o]))  # the head as it would be without the ear
        self.high = P[i, 0] - flat[:, 0]  # how far each point of the ear stands out
        self.P, self.mir, self.i, self.mid = P, mir, i, flat.mean(0)
        self.k = np.flatnonzero((cKDTree(P[i]).query(P)[0] < FAR) & ~on & (P[:, 0] > .004) & (P[:, 2] < -.008))
        B = (L @ L).tocsr()  # smooth at the ear and smooth where it ends
        cap = P.copy()
        cap[i] = flat
        F = np.concatenate([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]])
        c = cap[F].mean(1)
        F = F[(c[:, 0] > 0) & (cKDTree(flat).query(c)[0] < FAR + .02)]
        self.flat, self.T, self.tree = flat, cap[F], cKDTree(cap[F].mean(1))
        self.lu, self.Bi = splu(B[self.k][:, self.k].tocsc()), B[self.k][:, i]

    def onto(self, p):  # the nearest place on the head without ears
        t = self.T[self.tree.query(p, k=10)[1]]
        a, b, c = t[:, :, 0], t[:, :, 1], t[:, :, 2]
        dot = lambda x, y: (x * y).sum(-1)
        u, v, g = b - a, c - a, p[:, None] - a
        uu, uv, vv, gu, gv = dot(u, u), dot(u, v), dot(v, v), dot(g, u), dot(g, v)
        k = np.maximum(uu * vv - uv * uv, 1e-30)
        s, r = (vv * gu - uv * gv) / k, (uu * gv - uv * gu) / k
        q = [np.where(((s >= 0) & (r >= 0) & (s + r <= 1))[..., None], a + s[..., None] * u + r[..., None] * v, 1e3)]
        for x, y in ((a, b), (b, c), (c, a)):  # or the nearest place on a side
            e = y - x
            q.append(x + np.clip(dot(p[:, None] - x, e) / np.maximum(dot(e, e), 1e-30), 0, 1)[..., None] * e)
        q = np.concatenate(q, 1)
        return q[np.arange(len(p)), np.linalg.norm(q - p[:, None], axis=-1).argmin(1)]

    def at(self, up=0., back=0., out=0., size=1.):  # metres
        d = np.array([0, up, -back]) + (size - 1) * (self.flat - self.mid)
        lift = self.onto(self.flat + d) - self.flat - d  # the head is wider or narrower where the ear goes
        rim = np.exp(-self.high / .002)[:, None]
        d = d + (lift * rim).sum(0) / rim.sum() + (size - 1) * (self.P[self.i] - self.flat)
        d[:, 0] += out * np.clip(self.high / max(np.percentile(self.high, 99), 1e-4), 0, 1.2)
        R = self.P.copy()
        for a, b in ((self.i, d), (self.k, self.lu.solve(-(self.Bi @ d)))):
            R[a] += b
            R[self.mir[a]] += b * [-1, 1, 1]
        return R


def drawn(P, F, c):  # the model's own outline, filled
    p = through(c, P)
    on = np.zeros((prep.H_, prep.W), "u1")
    for k in range(0, len(F), 4096):
        for t in np.round(p[F[k:k + 4096]] * 8).astype("i4"): cv2.fillConvexPoly(on, t, 1, 8, 3)
    return on > 0


def model(P, F, c, mid):  # the same reading on it
    got = []
    for e in outline(drawn(P, F, c), mid):
        up = e[ROWS[0]:ROWS[1]][::-1]
        top = ROWS[1] - 1 - jump(up, 60, len(up) - 60)[0]
        lobe, _ = jump(e, top + int(HIGH[0] / MM * .6), top + int(HIGH[1] / MM * 1.15))
        got.append((top, lobe, float(np.percentile(e[top:lobe], 97))))
    return np.mean(got, 0)


def rim(E, P, F, c, mid, see):  # the ear's outer edge from the top to the lobe as it is painted, row by row: a lobe that hangs free or grows straight into the cheek is a matter of millimetres
    y = through(c, P)[:, 1]
    own = np.mean(outline(drawn(P, F, c), mid), 0)
    rows = np.arange(len(own))
    top, lobe = np.mean([g[0] for g, _ in see]), np.mean([g[1] for g, _ in see])
    d = np.mean([e for _, e in see], 0) - own
    d = cv2.GaussianBlur(np.clip(d * MM, -9, 3)[:, None].astype("f4"), (1, 41), 9)[:, 0] * ss((rows - top) / (9 / MM)) * ss((lobe + 3 / MM - rows) / (3 / MM))
    R = P.copy()
    x = np.interp(y[E.i], rows, d) * ss((E.high * 1e3 - 1) / 8) * 1e-3
    R[E.i, 0] += x
    R[E.mir[E.i], 0] -= x
    return R, d


def main():
    H = Path(os.environ["HEAD"])
    W = json.loads((H / "character.json").read_text(encoding="utf8")) if (H / "character.json").exists() else {}
    say = W.get("ear", {})
    if say is False or W.get("ears", "human") != "human":
        print("ears left as they are")
        return
    z = dict(np.load(H / "head.npz"))
    P = z.get("P_ear", z["P"])
    st, cams = json.loads((H / "start.json").read_text()), json.loads((H / "cams.json").read_text())
    im = {v: cv2.cvtColor(pics.imread(H / f"views/{v}.png"), cv2.COLOR_BGR2RGB) for v in ("front", "side")}
    lab = {v: eyes.lab(im[v]) for v in im}
    sk = {v: eyes.skin(cv2.GaussianBlur(lab[v], (0, 0), 2.), st["tone"], 1.35) for v in im}
    on = cv2.morphologyEx((prep.ground(im["front"], lab["front"]) > 9).astype("u1"), cv2.MORPH_OPEN, np.ones((7, 7), "u1")) > 0
    for v in sk:  # hair of nearly the skin's colour is no ear
        sk[v] &= ~eyes.as_crown(cv2.GaussianBlur(lab[v], (0, 0), 2.), cv2.morphologyEx((prep.ground(im[v], lab[v]) > 9).astype("u1"), cv2.MORPH_OPEN, np.ones((7, 7), "u1")) > 0, st["tone"])
    mid = float(through(cams["front"], np.array([[0, 0, -.09]]))[0, 0])
    see = likely(painted(on, sk["front"], mid), outline(on, mid)) or likely(before_hair(sk["front"], mid), skin_edge(sk["front"], mid))
    if not see and not say:
        print("NOTE hair or the ground hides the ears in the front picture: they stay where the net has them. \"ear\" in character.json moves them.")
    f0 = np.load(H / "fit.npz")
    V0 = f0["V0"]
    import base
    skin = np.unique(base.Q[f0["skin"]])
    seed = np.zeros(len(P), bool)
    seed[np.flatnonzero((np.abs(V0[skin, 0]) > .0665) & (V0[skin, 2] < -.058) & (V0[skin, 1] > -.088) & (V0[skin, 1] < .026))] = True
    E = Ear(P, z["Q"], z["mir"], seed)
    now = dict(up=0., back=0., out=0., size=1.)
    was = model(P, z["F"], cams["front"], mid)
    if see:
        want = np.mean([g for g, _ in see], 0)
        c, R = cams["side"], SEE.rot(*cams["side"][:3])
        ear = E.i[E.high > .005]  # what stands out from the head
        ear = np.r_[ear, z["mir"][ear]]

        def near(Q_):  # the model's near ear in the side picture: top, lobe, back edge of its upper half
            d = (Q_[ear] @ R.T)[:, 2]
            p = through(c, Q_[ear][d > np.median(d)])
            a, b = np.percentile(p[:, 1], [1, 99])
            p = p[(p[:, 1] > a + .15 * (b - a)) & (p[:, 1] < a + .45 * (b - a))]
            return a, b, p[:, 0].max()

        clip = lambda k, d, lo, hi: float(np.clip(now[k] + d * MM * 1e-3, lo, hi))
        for _ in range(6):
            M = E.at(**now)
            t, l, o = model(M, z["F"], cams["front"], mid)
            a, b, x = near(M)
            back, top = side(sk["side"], a, b, x)
            tops = [g[0] for g, _ in see if g[1] - g[0] > HIGH[0] / MM] + ([top] if top is not None else [])
            goal = [np.mean(tops), want[1]] if tops and HIGH[0] < (want[1] - np.mean(tops)) * MM < HIGH[1] else [want[1] - (l - t + b - a) / 2, want[1]]
            now["size"] = float(np.clip(now["size"] * 2 * (goal[1] - goal[0]) / (l - t + b - a), .85, 1.18))
            seen = np.mean([g[:2] for g, _ in see])  # the front picture shows the ear against the ground from top to lobe, the side picture its top under the hair
            there = top + (b - a) / 2 if top is not None else seen
            now["up"] = clip("up", .7 * ((t + l) / 2 - seen) + .3 * ((a + b) / 2 - there), -.02, .02)  # heads are never held alike in two pictures: the front one counts more
            now["out"] = clip("out", want[2] - o, -.008, .012)
            if back is not None: now["back"] = clip("back", (back - x) * np.sign(-R[0, 2]), -.0035, .010)  # forward only a little: the temple would push up into a ridge
        want = np.array([*goal, want[2]])
    now.update({k: float(say[k]) * (1 if k == "size" else 1e-3) for k in say if k in now})
    z["P_ear"], z["P"] = P, E.at(**now)
    if see and not say:
        z["P"], d = rim(E, z["P"], z["F"], cams["front"], mid, see)
        print("ears: the outer edge moved by %.1f to %.1f mm" % (d.min(), d.max()))
    z["ear"] = np.zeros(len(P), bool)  # the portrait keeps its sculpt and its hair away from these
    on = E.i[E.high > .003]
    z["ear"][np.r_[on, z["mir"][on]]] = True
    z["ear_high"] = np.zeros(len(P), "f4")  # mm, how far each point stands out from the head: at its root hair may grow
    z["ear_high"][np.r_[E.i, z["mir"][E.i]]] = np.tile(E.high * 1000, 2)
    a, b = was, model(z["P"], z["F"], cams["front"], mid)
    np.savez(H / "head.npz", **z)
    if see:
        print("ears: top, lobe, reach in mm from the pupils and the middle: painted", *np.round((want - [595, 595, 0]) * MM, 1), "| before", *np.round((a - [595, 595, 0]) * MM, 1), "| now", *np.round((b - [595, 595, 0]) * MM, 1))
    print("ears moved: up %.1f mm, back %.1f mm, out %.1f mm, size x %.2f" % (now["up"] * 1e3, now["back"] * 1e3, now["out"] * 1e3, now["size"]))


if __name__ == "__main__": main()
