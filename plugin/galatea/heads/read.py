"""reads a character's face lines off the three pictures by itself: a neutral head is laid over them, its lines look for the painted ones nearby, the head is fitted, and again.
    HEAD=character folder (after prep.py)  read.py [turns]   -> marks.json, read.jpg, fit.npz, cams.json"""
import os, sys, json, time

t0 = time.time()
sys.argv, _a = [sys.argv[0]], sys.argv
import numpy as np, cv2
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pics
import fit as T, eyes, prep

H = T.H
st = json.loads((H / "start.json").read_text())
V0 = T.V0
VIEWS = ("front", "half", "side")
TN = st['tone']
TL, TA = TN['L'], TN['a']
KL = max(.45, TL / 74)  # her own skin sets what counts as dark, as red
IM = {v: cv2.cvtColor(pics.imread(str(H / f"views/{v}.png")), cv2.COLOR_BGR2RGB) for v in VIEWS}
LB = {
    v: eyes.lab(IM[v])
    for v in VIEWS
}
L1 = {
    v: cv2.GaussianBlur(LB[v], (0, 0), 1.2)
    for v in VIEWS
}
SK = {
    v: cv2.GaussianBlur(prep.skin_(LB[v], TN).astype("f"), (0, 0), 2)
    for v in VIEWS
}
GR = {
    v: prep.ground(IM[v], LB[v])
    for v in VIEWS
}
BEARD = {}  # view -> where the hair is
if st.get("beard"):
    BEARD = {v: eyes.beard(LB[v][..., 0], TN, st[v].get("mouth_y", st["front"]["mouth_y"]), GR[v]) for v in VIEWS}
    print("a beard: the face's edge is looked for", eyes.THICK, "mm inside it")
look = lambda m, P: cv2.remap(
    m, P[..., 0].astype("f"), P[..., 1].astype("f"), 1, borderMode=cv2.BORDER_REPLICATE)


def path(cost, stiff):  # the cheapest way along the line (columns: places along, rows: how far off)
    n, m = cost.shape
    D = np.empty_like(cost)
    B = np.zeros((n, m), int)
    D[0] = cost[0]
    k = np.arange(-3, 4)
    pen = stiff * k**2
    for i in range(1, n):
        pad = np.pad(D[i - 1], 3, constant_values=1e9)
        c = np.stack([pad[3 + q:3 + q + m] for q in k]) + pen[:, None]
        j = c.argmin(0)
        B[i] = np.clip(np.arange(m) + k[j], 0, m - 1)
        D[i] = cost[i] + c[j, np.arange(m)]
    o = np.empty(n, int)
    o[-1] = D[-1].argmin()
    for i in range(n - 1, 0, -1):
        o[i - 1] = B[i, o[i]]
    return o


# what the paint does across each line, from the line's outer side (minus) to its inner side (plus); L brightness, a redness
def score(v, kind, P, n):  # P (places, offsets, 2), n (places, 1, 2) towards the inner side
    L, a = L1[v][..., 0], L1[v][..., 1]
    s = lambda m, d: look(m, P + n * d)
    dark = lambda d: ((s(L, -d) + s(L, d)) / 2 - s(L, 0)) / KL
    if kind == "lash":
        return dark(6) / 14 + .5 * np.clip(s(a, -5) - s(a, 6), -2, 10) / 8 + .4 * np.clip(
            (s(L, 9) - s(L, 0)) / KL, 0, 25) / 20 + .5 * np.clip(
                (s(a, -6) - .62 * TA) / (.34 * TA), -1, .6)  # over the lash line lies skin, never the iris
    if kind == "low": return (s(a, 4) - s(a, -4)) / 11 + .3 * np.clip((s(L, 1) - .61 * TL) / KL, -20, 15) / 15
    if kind == "fold": return dark(6) / 12 + .3 * (s(a, 0) - (s(a, -7) + s(a, 7)) / 2) / 4
    if kind == "mouth": return dark(7) / 18
    if kind == "top": return ((s(a, 5) - s(a, -5)) / 11 + (s(L, -5) - s(L, 5)) / 16 / KL) / 2
    if kind == "bottom": return (s(a, -5) - s(a, 5)) / 9 + .25 * np.clip((s(a, -8) - TA - 7.4) / 6, -1, .5)
    if kind == "wing": return (dark(5) / 7 + (s(L, 6) - s(L, 0)) / 12 / KL) / 2 + .2 * (s(a, 0) - s(a, 9)) / 4
    if kind == "crease": return dark(5) / 7 + .4 * (s(a, 0) - (s(a, -8) + s(a, 8)) / 2) / 4
    if kind == "hole": return (s(L, -3) - s(L, 3)) / 28
    if kind == "rim":
        k, g = SK[v], np.clip(GR[v] / 9 - .5, 0, 1).astype("f")
        return 1.0 * (s(k, 8) - s(k, -8)) + .8 * np.clip(
            (s(L, 8) - s(L, -7)) / 14, -1, 1) + .7 * (s(g, 6) - s(g, -6))


KIND = dict(l_up="lash",
            r_up="lash",
            l_low="low",
            r_low="low",
            l_fold="fold",
            r_fold="fold",
            mouth="mouth",
            lip_top="top",
            lip_low="bottom",
            l_wing="wing",
            r_wing="wing",
            l_crease="crease",
            l_nos="hole",
            r_nos="hole")
INNER = dict(lash=(0, 1), low=(0, 1), fold=(0, 1), mouth=(0, 1), top=(0, 1), bottom=(0, 1), hole=(0, 1))


def soft(x, sg):
    return cv2.GaussianBlur(np.asarray(x, "d"), (1, 2 * int(3 * sg) + 1),
                            .01,
                            sigmaY=sg,
                            borderType=cv2.BORDER_REPLICATE).reshape(np.shape(x))


def comb(p, step, smooth):  # an even line through the points and its way in
    d = np.r_[0, np.cumsum(np.maximum(np.linalg.norm(np.diff(p, axis=0), axis=1), 1e-3))]
    t = np.linspace(0, d[-1], max(4,
                                  int(d[-1] / step) + 1))
    q = np.stack([T.PchipInterpolator(d, p[:, k])(t) for k in (0, 1)], 1)
    g = np.stack([soft(np.gradient(q[:, k])[:, None], smooth)[:, 0] for k in (0, 1)], 1)
    g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)
    return q, np.c_[-g[:, 1], g[:, 0]]


def snap(v, kind, p, wide, near, stiff=.05, inner=None, step=3., avoid=None):
    q, n = comb(p, step, 2.)
    inn = np.array(inner if inner is not None else INNER[kind], "d")
    n = n * np.where((n * (inn if inner is None else inn - q)).sum(1) < 0, -1, 1)[:, None]
    o = np.arange(-wide, wide + .1, 1.)
    P = q[:, None] + n[:, None] * o[None, :, None]
    s = score(v, kind, P, n[:, None])
    s = s if avoid is None else s - 6 * np.clip(
        1 - np.abs(P[:, :, None] - avoid[None, None, ::2]).__pow__(2).sum(-1).min(2)**.5 / 9, 0, 1)
    nr = near if np.isscalar(near) else near[np.linalg.norm(q[:, None] - p[None], axis=2).argmin(1)][:, None]
    j = path(-s + (o[None] / nr)**2 * .5, stiff)
    r = q + n * o[j][:, None]
    r = np.stack([soft(r[:, k:k + 1], 1.2)[:, 0] for k in (0, 1)], 1)
    return r, s[np.arange(len(j)), j]


# ---- which points of the net make each line, in order
m_ = T.m_
both = lambda r: m_(r[::-1]) + r[1:]
mouthR = T.seU + [T.cor]
CH = dict(front=dict(l_up=T.lashU,
                     r_up=m_(T.lashU),
                     l_low=T.waterL,
                     r_low=m_(T.waterL),
                     l_fold=T.foldU,
                     r_fold=m_(T.foldU),
                     mouth=both(mouthR),
                     lip_top=both(T.toU),
                     lip_low=both(T.loB),
                     l_wing=T.edge,
                     r_wing=m_(T.edge),
                     l_nos=T.nos,
                     r_nos=m_(T.nos)),
          half=dict(l_crease=T.crease,
                    l_nos=T.nos,
                    mouth=both(mouthR),
                    l_up=T.RING["half"]["l_up"][0],
                    l_low=T.RING["half"]["l_low"][0],
                    l_fold=T.RING["half"]["l_fold"][0],
                    r_up=T.RING["half"]["r_up"][0],
                    r_low=T.RING["half"]["r_low"][0],
                    r_fold=T.RING["half"]["r_fold"][0]),
          side=dict(l_crease=T.crease,
                    l_nos=T.nos,
                    l_up=T.RING["side"]["l_up"][0],
                    l_low=T.RING["side"]["l_low"][0],
                    l_fold=T.RING["side"]["l_fold"][0]))
MY = {v: st[v].get("mouth_y", 888.) for v in VIEWS}
my = MY["front"]


def face_edge(v, V, a0,
              a1):  # the head's own outline round the face (no neck), seen from the middle of the face
    u = np.unique(T.FR)
    chin = V[u][V[u, 2] > -.022, 1]
    chin = chin[chin > -.135].min()
    u = u[(V[u, 1] > chin - .001) & ((V[u, 1] > chin + .020) | (V[u, 2] > -.045))]
    u = u[V[u, 2] > -.085]
    p = T.see(T.cam[v], V[u])
    c = np.array(T.MID[v], "d")
    d = p - c
    h = cv2.convexHull(d.astype("f"))[:, 0].astype("d")
    h = np.r_[h, h[:1]]
    h = np.concatenate([np.linspace(h[i], h[i + 1], 60) for i in range(len(h) - 1)])
    an = np.degrees(np.arctan2(h[:, 0], h[:, 1]))
    o = np.argsort(an)
    g = np.arange(a0, a1 + .1, 3.)
    R = soft(np.interp(g, an[o],
                       np.linalg.norm(h, axis=1)[o])[:, None], 1.5)[:, 0]
    return c + np.c_[np.sin(np.radians(g)), np.cos(np.radians(g))] * R[:, None]


SKC = {
    v: cv2.morphologyEx((SK[v] > .5).astype("u1"), cv2.MORPH_CLOSE, np.ones((13, 13), "u1")).astype("f")
    for v in VIEWS
}
CHAR = json.loads((H / "character.json").read_text(encoding="utf8")) if (H / "character.json").exists() else {}
OWN_EARS = CHAR.get("ears", "human") == "human"


def start_edge(v, V, k, a0, a1):
    """where the outline is looked for: at the end of the skin, seen from the middle of the face, where that is near; else where it was read before, or where the head has it.  Gives the curve and how sure it is (points)"""
    c = np.array(T.MID[v], "d")
    e = face_edge(v, V, a0, a1)
    g = np.arange(a0, a1 + .1, 3.)
    Rm = np.linalg.norm(e - c, axis=1)
    d = np.c_[np.sin(np.radians(g)), np.cos(np.radians(g))]
    R, sure = Rm.copy(), np.full(len(g), [22, 13, 8, 6][min(k, 3)], "d")
    if v in PREV and k > 0:
        r, w = PREV[v]
        q = r - c
        an = np.degrees(np.arctan2(q[:, 0], q[:, 1]))
        o = np.argsort(an)
        Rp = np.interp(g, an[o],
                       np.linalg.norm(q, axis=1)[o])
        wp = soft(np.interp(g, an[o], w[o])[:, None], 1.)[:, 0]
        R = Rm + (Rp - Rm) * np.clip(wp * 1.4 - .3, 0, 1)
    rr = np.arange(0, 1.5, .004)
    S_ = look(SKC[v], c + d[:, None] * (Rm[:, None] * rr)[..., None])
    lim = [70, 34, 24, 16][min(k, 3)]
    for i in range(len(g)):
        if (abs(g[i]) < 35) if v == 'front' else (g[i] > -20):
            continue  # there the neck, skin too, lies behind the jaw
        off = S_[i] < .5
        n = np.convolve(off, np.ones(6), "valid") >= 6
        f = np.flatnonzero(n & (rr[:len(n)] > .74))
        if len(f) and abs(rr[f[0]] * Rm[i] - Rm[i]) < lim:
            R[i] = rr[f[0]] * Rm[i] - 1.
            sure[i] = min(sure[i], 9.)
    m = np.array([np.median(R[max(0, i - 2):i + 3]) for i in range(len(R))])
    R = np.where(np.abs(R - m) > 8, m, R)
    return c + d * soft(R[:, None], .8), sure


def thick():
    return {**eyes.THICK, **(CHAR.get("beard") or {})}


def beard_edge(v, r, sc):
    """the outer edge of a beard, seen from the middle of the face, on every ray: the last place that is nearly as dark as the hair before it (the shade under the chin is dark too, but far
    lighter than hair).  The skin lies the hair's thickness further in"""
    c, mm, y = np.array(T.MID[v], "d"), .2245, MY[v]
    g = np.arange(-120, 121., 2.)
    d = np.c_[np.sin(np.radians(g)), np.cos(np.radians(g))]
    t = np.arange(40, 430.)
    P = c + d[:, None] * t[None, :, None]
    on = look(BEARD[v].astype("f"), P) > .5
    last = np.where(on.any(1), len(t) - 1 - on[:, ::-1].argmax(1), 0)
    L = look(cv2.GaussianBlur(LB[v][..., 0], (0, 0), 3.5), P) / TL
    R, w = np.zeros(len(g)), np.zeros(len(g))
    for i, e in enumerate(last):
        if e < 60:
            continue
        a, b = max(0, e - 110), min(len(t), e + 16)
        hair, behind = np.percentile(L[i, a:e - 8], 12), np.median(L[i, e:min(len(t), e + 26)])
        dark = np.flatnonzero(L[i, a:b] < hair + .33 * (behind - hair))
        if len(dark) and behind - hair > .15:
            R[i], w[i] = t[a + dark[-1]], 1.
    R = np.array([np.median(q[q > 0]) if (q := R[max(0, i - 3):i + 4]).any() else 0. for i in range(len(R))])
    at_ = c + d * R[:, None]
    w *= at_[:, 1] > y - 110
    if v == "half":  # over the moustache comes the cheek: there the skin itself is the edge
        bare = look(GR[v], (c + d * (R + 25)[:, None])[:, None])[:, 0] > 9
        w *= (g > -20) | (at_[:, 1] > y + 20) | ~bare
    w = np.minimum.reduce([np.roll(w, q) for q in (-2, -1, 0, 1, 2)])
    how = thick()
    T_ = how["cheek"] + (how["chin"] - how["cheek"]) * np.clip((at_[:, 1] - (y + 60)) / 130, 0, 1)
    if v == "half":  # the far side of the mouth stands against the ground: there the hair of the lip is the edge
        T_ = np.where((g < -20) & (at_[:, 1] < y + 40), how["lip"], T_)
    on = R > 0
    if on.sum() < 12:
        return r, sc
    R = soft(np.interp(g, g[on], R[on])[:, None], 2.)[:, 0] - soft(T_[:, None], 2.)[:, 0] / mm
    if v == "front":  # a jaw is as wide on the left as on the right; what differs is the hair
        both = np.minimum(w, w[::-1])
        R = np.where(both > 0, (R + R[::-1]) / 2, R)
    w = soft(w[:, None], 2.)[:, 0]
    q = r - c
    an = np.degrees(np.arctan2(q[:, 0], q[:, 1]))
    rr = np.linalg.norm(q, axis=1)
    a = np.interp(an, g, w, 0, 0)
    out = c + q / rr[:, None] * (rr + (np.interp(an, g, R) - rr) * a)[:, None]
    return out, sc * (1 - a) + a * .9


def profile_edge():  # the profile against the plain ground, from the hairline to the throat
    g = GR["side"]
    on = (g > 9).astype("u1")
    thin = cv2.morphologyEx(on, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
    on[470:650] = thin[470:650]  # lashes of the far eye that stand out before the nose are no outline
    n, lab, stt, _ = cv2.connectedComponentsWithStats(on)
    on = (lab == 1 + stt[1:, 4].argmax()).astype("u1")
    c = max(cv2.findContours(on, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)[:, 0].astype("d")
    c = c[(c[:, 0] > 1) & (c[:, 1] > 1) & (c[:, 1] < 1534)]
    tip = np.flatnonzero((c[:, 1] > 660) & (c[:, 1] < 820))
    tip = tip[c[tip, 0].argmin()]
    c = np.roll(c, -tip, 0)
    q = np.stack([soft(np.r_[c[-9:, k], c[:, k], c[:9, k]][:, None], 2.)[9:-9, 0] for k in (0, 1)], 1)
    G = cv2.GaussianBlur(g, (0, 0), 3)
    gx, gy = cv2.Sobel(G, cv2.CV_32F, 1, 0), cv2.Sobel(G, cv2.CV_32F, 0, 1)
    n2 = np.c_[look(gx, q[:, None])[:, 0], look(gy, q[:, None])[:, 0]]
    n2 /= np.maximum(np.linalg.norm(n2, axis=1, keepdims=True), 1e-9)
    sk = look(SK["side"], (q + n2 * 11)[:, None])[:, 0] > .5
    L_, a_ = (look(L1["side"][..., j], (q + n2 * 11)[:, None])[:, 0] for j in (0, 1))
    sk |= (q[:, 1] > MY["side"] + 100) & (L_ > .24 * TL) & (a_ > .41 * TA) & (a_ < 1.9 * TA)
    sk |= (q[:, 1] < 595) & (L_ > .8 * TL) & (a_ > .41 * TA) & (a_ < 1.9 * TA)
    hairy = look(BEARD["side"].astype("f"), (q + n2 * 11)[:, None])[:, 0] > .5 if BEARD else np.zeros(len(q), bool)
    sk |= hairy
    out = []  # the forehead against the ground is paler than the cheek
    for way in (1, -1):
        r, bad = [0], 0
        for k in range(1, 1500):
            i = (way * k) % len(q)
            bad = 0 if sk[i] else bad + 1
            if bad > (130 if 450 < q[i, 1] < 610 or abs(q[i, 1] - MY["side"]) < 75 else
                      55) or q[i, 1] > MY["side"] + 240 or q[i, 1] < 595 - 335 or q[i, 0] > 470:
                break
            r.append(i)
        r = r[:len(r) - bad] if bad else r
        r = r[:-32] if len(r) > 200 and q[r[-1], 1] < 595 else r
        out.append(np.array(r))
    if min(map(len, out)) < 60:
        sys.exit(
            "the profile was lost at the nose: the side picture's skin has another colour than the front's. Match the pictures' colours over the whole face first, not at one spot"
        )
    up, down = (out if q[out[0][-1], 1] < q[out[1][-1], 1] else out[::-1])
    r = np.r_[up[::-1], down[1:]]
    p = q[r]
    if BEARD:  # the skin lies under the hair
        how = thick()
        deep = np.where(p[:, 1] < MY["side"], how["lip"], np.interp(p[:, 1], [MY["side"] + 60, MY["side"] + 120], [how["lip"], how["chin"]]))
        front = p[p[:, 1] > MY["side"] + 60, 0].min() if (p[:, 1] > MY["side"] + 60).any() else 0
        deep *= np.where(p[:, 1] > MY["side"] + 60, np.interp(p[:, 0] - front, [90, 220], [1., .1]), 1.)  # to the throat the hair gets short
        p = p + n2[r] * soft((hairy[r] * deep / .2245)[:, None], 9.)[:, 0][:, None]
    w = np.where(p[:, 1] < 330, .4, np.where(
        (p[:, 1] > 488) & (p[:, 1] < 560), .25, 1.)) * np.where(sk[r], 1., .3)
    return p, w, q


def opening(v, x, y, r):  # the open eye: white and iris are not red, the skin is; gives its two ends
    a, L = L1[v][..., 1], L1[v][..., 0]
    near = np.median(a[int(y + 1.5 * r):int(y + 2.2 * r),
                       int(x - r):int(x + r)])
    t = np.median(a[int(y - .4 * r):int(y + .3 * r),
                    int(x - 1.5 * r):int(x + 1.5 * r)])
    m = (a < (near * .55 + t * .45)).astype("u1")
    X, Y = np.meshgrid(np.arange(1024), np.arange(1536))
    m &= ((np.abs(X - x) < 3.1 * r) & (np.abs(Y - y) < 1.2 * r)).astype("u1")
    m &= (L > .54 * TL).astype('u1')
    cv2.circle(m, (int(x), int(y)), int(r * .9), 1, -1)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), "u1"))
    lab = cv2.connectedComponents(m)[1]
    m = lab == lab[int(y), int(x)]
    ys, xs = np.nonzero(m)
    e = []
    for s in (-1, 1):
        k = np.argsort(s * xs)[-14:]
        e.append((float(xs[k].mean()), float(ys[k].mean())))
    return e


def ends(v, r, strength=.5):  # the two ends of the line of the mouth: where the dark ridge stops
    q = np.r_[[r[0] + (r[0] - r[4]) / np.linalg.norm(r[0] - r[4]) * d for d in range(30, 0, -3)], r,
              [r[-1] + (r[-1] - r[-5]) / np.linalg.norm(r[-1] - r[-5]) * d for d in range(3, 31, 3)]]
    q, n = comb(q, 1.5, 2.)
    o = np.arange(-6, 6.1, 1.)
    s = score(v, "mouth", q[:, None] + n[:, None] * o[None, :, None], n[:, None]).max(1)
    s = soft(s[:, None], 1.5)[:, 0]
    m = np.median(s[len(s) // 3:2 * len(s) // 3])
    on = s > strength * m
    i = len(s) // 2
    a = i - next((k for k in range(i) if not on[i - k]), i)
    b = i + next((k for k in range(len(s) - i) if not on[i + k]),
                 len(s) - i - 1)
    return q[a], q[b]


def brows(v):  # hair of the brows: darker than the skin round it, over the eye
    L = L1[v][..., 0]
    base = cv2.GaussianBlur(
        cv2.medianBlur(np.clip(L * 2.55, 0, 255).astype("u1"), 101).astype("f") / 2.55, (0, 0), 9)
    m = (L < base - 7 * KL).astype("u1")
    m[:440] = 0
    m[566:] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 15), "u1"))
    n, lab, s, _ = cv2.connectedComponentsWithStats(m)
    o = []
    for i in range(1, n):
        if s[i, 4] > 500 and s[i, 2] > 2 * s[i, 3] and SK[v][440:566,
                                                             max(0, s[i, 0]):s[i, 0] + s[i, 2]].mean() > .4:
            c = max(cv2.findContours((lab == i).astype("u1"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0],
                    key=cv2.contourArea)
            o.append(cv2.approxPolyDP(c, 2, True)[:, 0].tolist())
    return o


def wing(
    v, p, side
):  # a nose much wider than the net's: its side is looked for outwards as one line, where the shade beside the wing ends and the cheek begins (upper half; the foot moves half as far)
    q, n = comb(p, 3., 2.)
    n = n * np.where(n[:, :1] * side > 0, -1, 1)
    o = np.arange(-4, 36, 1.)
    m = q[:, 1] <= np.median(q[:, 1])
    s = np.array(
        [score(v, "wing", q[:, None] + np.array([[[side * d, 0]]]), n[:, None])[:, 0][m].mean() for d in o])
    w = np.array([s[i] - s[i + 3:i + 8].min() for i in range(len(o) - 8)]) - .015 * np.abs(o[:-8])
    i = int(w.argmax())
    d = o[i] if w[i] > w[4] + .3 else 0.
    if os.environ.get("SAY"):
        print("   wing", side, "moved", d, "score", round(float(w[i]), 2), "against", round(float(w[4]), 2))
    return p + np.c_[side * d * np.interp(p[:, 1], [np.median(p[:, 1]), p[:, 1].max()], [1., .5]),
                     np.zeros(len(p))]


def jaw(v, r, sc):
    """where the neck behind the jaw is skin too, a shadow low on the neck (front) or the back of the neck (half view) draws the outline away from the jaw.  The jaw ends at a dark crease with skin on both sides: that is looked for as one line, inwards, and the outline goes there where it is clear"""
    c = np.array(T.MID[v], "d")
    d = r - c
    an = np.degrees(np.arctan2(d[:, 0], d[:, 1]))
    R = np.linalg.norm(d, axis=1)
    q = np.argsort(an)
    out, sc = r.copy(), sc.copy()
    L = cv2.GaussianBlur(LB[v][..., 0].astype("f"), (0, 0), 2.5)
    ss = lambda x: np.clip(x, 0, 1)**2 * (3 - 2 * np.clip(x, 0, 1))
    for a, b, deep in (((-68, -8, 34), (8, 68, 34)) if v == "front" else ((8, 100, 110), )):
        g = np.arange(a, b + .1, 1.)
        R0 = np.interp(g, an[q], R[q])
        t = np.arange(-deep - 27, 43.)
        P = c + np.c_[np.sin(np.radians(g)), np.cos(np.radians(g))][:, None] * (R0[:, None] + t)[..., None]
        l = look(L, P)
        k = look(SKC[v], P)
        i = np.arange(27, 27 + deep + 15)
        hi = lambda way: np.max([l[:, i + way * j] for j in range(7, 26)], 0)
        D = np.minimum(hi(-1), hi(1)) - l[:, i]
        D = np.where(np.min([k[:, i + j] for j in (8, 14, 20)], 0) > .5, D, 0)
        j = path(-np.clip(D / 6, 0, 1.3), .04)
        D = D[np.arange(len(g)), j]
        w = soft(np.clip((D - 2.5) / 3, 0, 1)[:, None], 3.)[:, 0] * (ss((g - a - 2) / 8) * ss(
            (b - 4 - g) / 8) if v == "half" else ss((np.abs(g) - 10) / 8) * ss((64 - np.abs(g)) / 8))
        up = 1. if b > -a else -1.
        ga = np.arange(a - 30 * (up < 0), b + 30 * (up > 0) + .1, 1.)
        wa, ma = np.interp(ga, g, w, 0, 0), np.interp(ga, g, t[i][j] - 5)
        near = soft((wa * ma)[:, None], 9.)[:, 0] / np.maximum(soft(wa[:, None], 9.)[:, 0], 1e-4)
        sure = ga[wa > .6]
        top = (sure.max() if up > 0 else -sure.min()) if len(sure) else 999.
        on = np.where((ga * up > top - 6) & (len(sure) > 8), 1 - ss((ga * up - top) / 30), 0) * (1 - wa)
        g, w, move = ga, wa, soft((ma * wa + near * on)[:, None], 2.)[:, 0]
        a, b = ga[0], ga[
            -1]  # past the last clear crease, towards the ear, the line keeps the way it had and comes back slowly, so that the jaw's corner gets no step; nothing is meant there
        m = (an >= a) & (an <= b)
        out[m] += (d / R[:, None])[m] * np.interp(an[m], g, move)[:, None]
        wm = np.interp(an[m], g, w)
        sc[m] = np.maximum(sc[m] * (1 - 3.4 * wm * (1 - wm)), 1.3 * np.clip(2 * wm - 1, 0, 1)) * (
            1 - np.interp(an[m], g, on))  # between the two, no line is meant
    g = np.arange(-120, 121., 1.)
    d = out - c
    an = np.degrees(np.arctan2(d[:, 0], d[:, 1]))
    R = np.linalg.norm(d, axis=1)
    q = np.argsort(an)
    R0 = np.interp(g, an[q], R[q])
    e = np.abs(g) if v == "front" else g
    w = ss((e - 10) / 12 if v == "front" else (e + 25) / 15) * ss((98 - e) / 12)
    Rs = soft(R0[:, None], 5.)[:, 0]
    out = c + d * (np.interp(an, g, R0 + (Rs - R0) * w) / np.interp(
        an, g, R0))[:, None]  # one even line round the jaw: small steps in it became creases under the chin
    return out, sc


GROUP = dict(l_up="el",
             l_low="el",
             r_up="er",
             r_low="er",
             l_wing="nl",
             l_nos="nl",
             l_crease="nl",
             r_wing="nr",
             r_nos="nr",
             mouth="m",
             lip_top="m",
             lip_low="m")


def slide(
    v, V, reach, base
):  # each part (an eye, a side of the nose, the mouth) is first moved as a whole to where all its lines fit best
    c = T.cam[v]
    out = {}
    for g in sorted(set(GROUP.values())):
        L_ = []
        for n in CH[v]:
            if GROUP.get(n) != g: continue
            p = T.see(c, V[CH[v][n]]) + base.get(g, 0)
            kind = KIND[n]
            if g == "m": p = p[np.argsort(p[:, 0])]
            q, nn = comb(p, 5., 2.)
            inn = (T.see(c, V[[302]])[0] - q) if kind in ("wing",
                                                          "crease") else np.array(INNER[kind], "d")[None]
            nn = nn * np.where((nn * inn).sum(1) < 0, -1, 1)[:, None]
            L_.append((kind, q, nn))
        if not L_: continue
        r = reach.get(g[0], 0)
        if r < 2:
            out[g] = np.array(base.get(g, [0, 0]), "d")
            continue
        st_ = max(1., r / 14)
        d = np.arange(-r, r + .1, st_)
        X, Y = np.meshgrid(d, d)
        D = np.c_[X.ravel(), Y.ravel()]
        tot = np.zeros(len(D))
        w = 0
        for kind, q, nn in L_:
            P = q[:, None] + D[None]
            s = np.clip(score(v, kind, P, nn[:, None]), -.6, 1.6)
            tot += s.mean(0) * len(q)**.5
            w += len(q)**.5
        t = tot / w - .25 * (D**2).sum(1) / r**2
        out[g] = np.array(base.get(g, [0, 0]), "d") + D[t.argmax()]
    return out


PREV = {}
SURE = {}
SIDE = profile_edge()
f1 = lambda p: np.round(np.asarray(p, "d"), 1).tolist()


def turn(k, V, wide):
    J = {}
    for v in VIEWS:
        c = T.cam[v]
        m = dict(lines={}, points={}, trust={}, brows=brows(v))
        eye = {}
        mc = T.see(c, V[[474]])[0]
        s0 = st[v]
        for e in "lr":
            if e in s0:
                E = T.see(c, (T.EYE * ([1, 1, 1] if e == "l" else [-1, 1, 1]))[None] +
                          T.rot(*c[:3])[2] * .0095)[0]
                eye[e] = np.array(s0[e][:2]) - E if k == 0 else np.zeros(2)
        bs = {}
        if k == 0:
            bs = {"e" + e: eye[e] for e in eye}
            bs["m"] = np.array([0, MY[v] - mc[1]])
        mv = slide(v, V, {
            0: dict(e=6, n=0, m=8),
            1: dict(e=22 if v == "side" else 6, n=26, m=6),
            2: dict(e=8, n=10, m=0)
        }.get(k, dict(e=3, n=4)), bs)
        for n, ids in CH[v].items():
            p = T.see(c, V[ids])
            kind = KIND[n]
            avoid = None
            if v == "side" and k == 0: continue
            if kind == "fold":  # over the lash line, never on it
                la = np.array(m["lines"][n[0] + "_up"])
                avoid = la
                p = la[::3] - [0, 18] if k == 0 else p + mv.get("e" + n[0], 0)
            p = p + mv.get(GROUP.get(n), 0)
            if k == 0 and kind in ("wing", "crease", "hole"): continue
            if kind == "wing" and v == "front": p = wing(v, p, 1 if n[0] == "l" else -1)
            if (np.diff(p[:, 0]) < -2).any() and n in ("mouth", "lip_top", "lip_low"):
                p = p[np.argsort(p[:, 0])]
            w = min(wide, dict(fold=11, wing=14, hole=12, crease=14).get(kind, 40))
            inner = None
            if kind in ("wing", "crease"): inner = T.see(c, V[[302]])[0] + [0, 0]
            r, sc = snap(v, kind, p, w, max(4., w * .9), inner=inner, avoid=avoid)
            m["lines"][n] = f1(r)
            SURE[n] = float(np.median(sc))
            m["trust"][n] = float(np.clip((np.median(sc) - .15) / .6, 0., 1.))
        if v == "side":
            p, w, _ = SIDE
            m["rim"] = [dict(p=f1(p[::4]), w=np.round(w[::4], 2).tolist())]
            m["trust"][".sub"] = .4
            tipy = p[p[:, 0].argmin(), 1]
            a = p[(p[:, 1] > tipy + 25) & (p[:, 1] < tipy + 78)]
            q_ = np.flatnonzero((p[:, 1] > tipy + 28) & (p[:, 1] < tipy + 85)
                                & (p[:, 0] > p[:, 0].min() + 25))
            q_ = q_[(q_ > 20) & (q_ < len(p) - 20)]
            u, z_ = p[q_ - 20] - p[q_], p[q_ + 20] - p[q_]
            m["points"]["sub"] = f1(p[q_[((u * z_).sum(1) / np.linalg.norm(u, axis=1) /
                                          np.linalg.norm(z_, axis=1)).argmax()]])
        else:
            a0, a1 = dict(front=(-117, 117), half=(-120, 104))[v]
            r, sure = start_edge(v, V, k, a0, a1)
            r, sc = snap(v, "rim", r, [45, 26, 16, 12][min(k, 3)], sure, stiff=.12, inner=T.MID[v], step=5.)
            r, sc = beard_edge(v, r, sc) if BEARD else jaw(v, r, sc) if k else (r, sc)
            an = np.degrees(np.arctan2(*(r - T.MID[v]).T))
            w = np.clip(sc / 1.2, .1, 1.) * (np.where(an > 40, .5, 1.) if v == "half" else 1.)
            w = w * np.where(
                OWN_EARS & (r[:, 1] < MY[v] - (92 if v == 'front' else 130)) &
                ((np.abs(r[:, 0] - T.MID[v][0]) > 150) if v == 'front' else (r[:, 0] > T.MID[v][0])), .15, 1.)
            PREV[v] = (r, np.clip(sc / 1.2, 0, 1))
            m["rim"] = [dict(p=f1(r), w=np.round(w, 2).tolist())]
            q = np.array(m["lines"]["mouth"])
            A, B = ends(v, q)
            if v == "front":  # only here: in the half view the lips hide the far corner, and in the first turns the line does not lie well enough yet to judge its colour
                (A, B), more = eyes.lips(IM[v], q, (A, B))
                if any(more) and (k == 9 or os.environ.get("SAY")):
                    print("   corners of the mouth further out by the colour of the lips, mm:", more)
            m["points"]["m_l"] = f1(B)
            m["trust"][".m_l"] = .7
            if v == "front":
                m["points"]["m_r"] = f1(A)
                m["trust"][".m_r"] = .7
                t = np.array(m["lines"]["lip_top"])
                m["points"]["bow"] = [
                    round(float(t[:, 0].mean()), 1),
                    round(float(t[np.abs(t[:, 0] - t[:, 0].mean()).argmin(), 1]), 1)
                ]
            q = q[(q[:, 0] > A[0] - 3) & (q[:, 0] < B[0] + 3)]
            m["lines"]["mouth"] = f1(q) if len(q) > 4 else m["lines"]["mouth"]
            for e in ("l", "r"):
                x, y, rr = (list(s0[e]) + [27.4 if e == "l" else 25.])[:3]
                a, b = opening(v, x, y, rr)
                i, o = (a, b) if e == "l" else (b, a)
                s_ = 1 if e == "l" else -1
                if v == "front":
                    m["points"][e + "_out"] = f1((o[0] + 9 * s_, o[1]))
                    m["points"][e + "_in"] = f1((i[0] - 20 * s_, i[1] + 7))
                    m["trust"]["." + e + "_out"] = m["trust"]["." + e + "_in"] = .6
                elif e == "l":
                    m["points"]["l_out"] = f1((o[0] + 9, o[1]))
                    m["trust"][".l_out"] = .6
            if v == "front":
                e = eyes.corners(m["points"], s0["l"], s0["r"])
                if e and k == 0:
                    print("   corners of the eyes taken from the other side:", ", ".join(e))
        if v == "side" and k > 0:  # the outer corner of the eye: where white and iris end
            y = (np.mean(m["lines"]["l_up"], 0)[1] + np.mean(m["lines"]["l_low"], 0)[1]) / 2
            o = opening("side", st["side"]["cornea"][0] + 8, y, 27)[1]
            m["points"]["l_out"] = f1((o[0] + 8, o[1]))
            m["trust"][".l_out"] = .6
        if os.environ.get("SAY"):
            print("   sureness", v, {n: round(x, 2) for n, x in SURE.items()})
            SURE.clear()
        for n in [n for n, t in m['trust'].items() if t == 0 and n in m['lines']]:
            m['unclear'] = m.get('unclear', []) + [n]
            m['guess'] = {
                **m.get('guess', {}), n: m['lines'].pop(n)
            }  # what the picture does not show is not asked for
        J[v] = m
    return J


def show(J, V, out):  # what was read (green) and, if there are hand marks, those (red)
    hand = json.loads(
        (Path(os.environ["HAND"]) / "marks.json").read_text()) if os.environ.get("HAND") else None
    strips = []
    if hand:  # hand marks stand in the pictures as they came
        for v in VIEWS:
            M = np.array(st[v]["M"])
            f = lambda p: (np.array(p, "d") @ M[:, :2].T + M[:, 2]).tolist()
            hand[v] = dict(rim=[dict(r_, p=f(r_["p"])) for r_ in hand[v]["rim"]],
                           lines={
                               n: f(p)
                               for n, p in hand[v]["lines"].items()
                           },
                           points={
                               n: f(p)
                               for n, p in hand[v]["points"].items()
                           })
    for v in VIEWS:
        q = cv2.resize(IM[v], None, fx=2, fy=2, interpolation=3)
        for S_, col in ((hand, (255, 40, 40)), (J, (0, 255, 0))):
            if S_ is None: continue
            for p in [r["p"] for r in S_[v]["rim"]] + list(S_[v]["lines"].values()):
                cv2.polylines(q, [np.round(np.array(p) * 2 * 8).astype(int)], False, col, 1, cv2.LINE_AA, 3)
            for p in S_[v]["points"].values():
                cv2.circle(q, (int(p[0] * 2), int(p[1] * 2)), 5, col, 1, cv2.LINE_AA)
        strips.append(q[900:2280, 100:1720])
    pics.imwrite(str(out), cv2.cvtColor(np.hstack(strips), cv2.COLOR_RGB2BGR), [1, 88])
    tot = []
    if hand:
        for v in VIEWS:
            o = []
            for n, p in J[v]["lines"].items():
                h = hand[v]["lines"].get(n)
                if h is None: continue
                h = comb(np.array(h, "d"), 1., 1.)[0]
                p = np.array(p)
                d = np.linalg.norm(p[:, None] - h[None], axis=2)
                j = d.argmin(1)
                inside = (j > 0) & (j < len(h) - 1)
                d = d.min(1)[inside]
                o.append(f"{n} {d.mean() * .2245:.2f}")
                tot += d.tolist()
            h = np.concatenate([comb(np.array(r["p"], "d"), 2., 1.)[0] for r in hand[v]["rim"]])
            p = np.concatenate([np.array(r["p"]) for r in J[v]["rim"]])
            d = np.linalg.norm(h[:, None] - p[None], axis=2).min(1)
            o.append(f"outline {d.mean() * .2245:.2f}")
            o += [
                f".{n} {(p[0] - hand[v]['points'][n][0]) * .2245:+.1f} {(p[1] - hand[v]['points'][n][1]) * .2245:+.1f}"
                for n, p in J[v]["points"].items() if n in hand[v]["points"]
            ]
            print("   against hand, mm", v, "|", ", ".join(o), flush=True)
        print("   all lines: mean", round(float(np.mean(tot)) * .2245, 2), "95%",
              round(float(np.percentile(tot, 95)) * .2245, 2), "mm")


if __name__ == "__main__":
    T.cam["front"][:] = [0, 0, 0, T.F0, 516, 595, .7]
    T.cam["half"][:] = [np.radians(np.clip(st["yaw"], 28, 48)), 0, 0, T.F0, 370, 595, .7]
    T.cam["side"][4] = st["side"]["cornea"][0] - 2
    V, X = V0.copy(), np.zeros(T.nP)
    only = int(_a[1]) if len(_a) > 1 else 4
    for v in ("half", ):
        e = T.see(T.cam[v], T.EYE[None] + T.rot(*T.cam[v][:3])[2] * .0095)[0]
        T.cam[v][4] += st[v]["l"][0] - e[0]
    T.pictures()
    for _ in range(2):  # the cameras first, by lids and mouth alone; the outline after that
        J = turn(0, V, 26)
        for v in ("front", "half"):
            J[v]["rim"][0]["w"] = [.02] * len(J[v]["rim"][0]["w"])
        T.marks(J)
        vn = T.normals(V)
        for v in VIEWS:
            T.cam[v] = T.solve(v, V, vn, 90)
    if only == 0:
        J = turn(0, V, 26)
        show(J, V, H / "read0.jpg")
        T.marks(J)
        T.told("cameras alone", V)
        print(round(time.time() - t0), "s")
        sys.exit()
    plan = [(26, range(0, 3)), (14, range(3, 7)), (8, range(7, 11)), (6, range(11, 14))][:only]
    for k, (w, its) in enumerate(plan):
        J = turn(k, V, w)
        T.marks(J)
        T.told("before", V) if os.environ.get("SAY") else 0
        print("turn", k, round(time.time() - t0), "s")
        show(J, V, H / f"read{k}.jpg")
        V, X = T.go(V, X, its)
        T.told(f"after turn {k}", V)
    J = turn(9, V, 5)
    (H / "marks.json").write_text(json.dumps(J))
    show(J, V, H / "read.jpg")
    T.keep(V, X)
    print("done", round(time.time() - t0), "s")
