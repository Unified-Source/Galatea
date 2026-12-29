"""the skin's colour from the three pictures: laid on the solved head through the solved cameras, their light taken out, freckles kept, hair and lashes closed with her own skin.
    HEAD=folder python -I -B -X utf8 skin.py [2048]     -> skin.png (colour), texel.npz (place and direction of every picture point)"""
import os, sys, json, numpy as np, cv2
from pathlib import Path

K = Path(__file__).resolve().parent
H = Path(os.environ["HEAD"])
sys.path.insert(0, str(K))
import pics
import layout, eyes, see as SEE, time

cv2.setNumThreads(2)
t0 = time.time()
N = int(sys.argv[1]) if len(sys.argv) > 1 else 2048
z = np.load(H / "head.npz")
V, F = z["P"], z["F"]
vn = SEE.normals(V, F)
lv = layout.levels(np.load(H / "fit.npz")["skin"])
Q, T, u = lv[-1]
assert (Q == z["Q"]).all()
cams = json.loads((H / "cams.json").read_text())
TONE = json.loads((H / "start.json").read_text())["tone"]
pos, nrm, on = layout.raster(u, layout.tri(T), V, layout.tri(Q), vn, N)
np.savez(H / "surf.npz", u=u.astype("f"), T=layout.tri(T).astype("i"), F=layout.tri(Q).astype("i"))
np.savez(H / "texel.npz", pos=pos, nrm=nrm, on=on)
print("picture points filled", round(on.mean(), 3), "seconds", round(time.time() - t0, 1))
p, n = pos[on].astype("d"), nrm[on].astype("d")
d = np.linalg.norm(np.diff(pos, axis=1)[600:800, 900:1100], axis=2)
print("points per mm in the face", round(1e-3 / np.median(d[d > 0]), 2))
import light as LI
from scipy import ndimage as nd

lin = lambda c: (np.clip(c, 0, 255) / 255.).astype("f")**2.2
srgb = lambda c: np.clip(c, 0, 1)**(1 / 2.2) * 255
ss = lambda x: (lambda t: t * t * (3 - 2 * t))(np.clip(x, 0, 1))
g = lambda a, s: cv2.GaussianBlur(a.astype("f"), (0, 0), s)
LUM = np.array([.21, .72, .07], "f")
EYE = z["ball"] if "ball" in z.files else np.array([.0312, .0028, -.0107])
near_eye = lambda P, a, b, dy=0: np.hypot((np.abs(P[..., 0]) - .0305) / a,
                                          (P[..., 1] - .001 - dy) / b) * np.where(P[..., 2] > -.04, 1, 9)
lash = np.concatenate([V[z["c_lashU"]], V[z["c_lashL"]]])
line = np.concatenate([lash, lash * [-1, 1, 1]])
seam = V[z["c_seam"]]
lipE = V[z["c_border"]]
from scipy.spatial import cKDTree


def closed(im, k):
    return np.stack([
        cv2.morphologyEx(im[..., c], cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        for c in range(3)
    ], -1)


def rings(im, c):  # painted gold rings near where the ears' rings hang: they are not skin
    h, w = im.shape[:2]
    l = g(eyes.lab(im), 1.2)
    hue = np.degrees(np.arctan2(l[..., 2], l[..., 1]))
    ch = np.hypot(l[..., 1], l[..., 2])
    gold = (hue > TONE["hue"] + 9) & (ch > 17) & (l[..., 0] > 14)
    zone = np.zeros((h, w), "u1")
    for s in (1, -1):
        q = (z["v_gold"] * [s, 1, 1]) @ SEE.rot(*c[:3]).T
        k = 1 / (1 - q[:, 2] * c[6])
        cv2.fillConvexPoly(
            zone,
            cv2.convexHull(np.c_[c[3] * q[:, 0] * k + c[4], -c[3] * q[:, 1] * k + c[5]].round().astype("i4")),
            1)
    zone = cv2.dilate(zone, np.ones((130, 130), "u1")) > 0
    m = nd.binary_opening(gold & zone, iterations=2)
    la, n_ = nd.label(m)
    big = np.flatnonzero(np.bincount(la.ravel()) > 150)[1:]
    m = np.isin(la, big)
    m = nd.binary_closing(np.pad(m, 9), iterations=8)[9:-9, 9:-9]
    return nd.binary_dilation(m, iterations=9)


def has_beard():
    c, L = cams["front"], eyes.lab(cv2.cvtColor(pics.imread(str(H / "views/front.png")), cv2.COLOR_BGR2RGB))[..., 0]
    q = seam.mean(0) @ SEE.rot(*c[:3]).T
    k = 1 / (1 - q[2] * c[6])
    return eyes.bearded(L, TONE, -c[3] * q[1] * k + c[5], c[4])


def view(
    v
):  # -> colour without light (linear), how much it is to be trusted, both in the picture; the camera; depth
    im = cv2.cvtColor(pics.imread(str(H / f"views/{v}.png")), cv2.COLOR_BGR2RGB)
    h, w = im.shape[:2]
    c = cams[v]
    Nn, W, ok = LI.maps(c, V, F, w, h)
    W[~ok] = 9
    Zc = np.where(ok, W @ SEE.rot(*c[:3]).T[:, 2] if False else (W @ SEE.rot(*c[:3])[2]), -9.)
    l2 = g(eyes.lab(im), 1.5)
    sk = eyes.skin(l2, TONE, 1.15) & ok
    gold = rings(im, c) if 'v_gold' in z.files else np.zeros((h, w), bool)
    sk &= ~gold
    sk = nd.binary_opening(sk, iterations=2)
    la, n_ = nd.label(sk)
    sk = la == np.bincount(la.ravel())[1:].argmax() + 1
    bare = nd.binary_fill_holes(nd.binary_closing(sk, iterations=5)) & ok
    strict = nd.binary_opening(eyes.skin(g(eyes.lab(im), 3.), TONE, .62), iterations=6)
    bare &= ~gold
    bare &= (W[..., 1] > -.105) | nd.binary_erosion(
        strict, iterations=6)  # brows, eyes, lips are holes in it; hair is not
    fur = eyes.beard_on(l2[..., 0], W, ok, TONE) if BEARD else np.zeros((h, w), "f")
    bare |= fur > .3  # a short beard is painted on the skin as it is
    e = near_eye(W, .0235, .0125)
    a = im.astype("f")
    lid = np.clip((1.25 - e) / .25, 0, 1)[..., None]
    a = a * (1 - lid) + g(closed(
        im, 15), 1.6) * lid  # painted lashes off the lids: thin dark lines are closed with what lies between
    if not BEARD:  # so are the single hairs in front of the ears
        wisp = (ss((np.abs(W[..., 0]) - .050) / .008) * ss((W[..., 1] + .060) / .010) * ok)[..., None]
        a = a * (1 - wisp) + g(closed(im, 21), 1.6) * wisp
    ball = np.zeros((h, w), "u1")
    for s in (1, -1):
        q = V[z["c_water"]] * [s, 1, 1]
        r = q @ SEE.rot(*c[:3]).T
        k = 1 / (1 - r[:, 2] * c[6])
        cv2.fillPoly(ball,
                     [np.c_[c[3] * r[:, 0] * k + c[4], -c[3] * r[:, 1] * k + c[5]].round().astype(np.int32)],
                     1)
    ball = cv2.dilate(ball, np.ones((7, 7), "u1"))
    u8 = cv2.inpaint(a.clip(0, 255).astype("u1"), ball, 7, cv2.INPAINT_TELEA).astype("f")
    a = np.where(cv2.dilate(ball, np.ones((5, 5), "u1"))[..., None] > 0, u8, a)
    I = lin(a)
    Y = I @ LUM
    med = lin(cv2.medianBlur(a.clip(0, 255).astype("u1"), 31)) @ LUM
    hi = np.clip(Y - g(med, 4) * 1.04, 0, None)
    I = I * (1 - .8 * hi / np.maximum(Y, 1e-3))[..., None]
    Y = I @ LUM  # small glints
    x, y = np.abs(W[..., 0]), W[..., 1]
    lip = cv2.dilate((np.hypot(W[..., 0] / .027, (y + .0625) / .0125) < 1).astype("u1"), np.ones((3, 3),
                                                                                                 "u1")) > 0
    brow = (y > .012) & (y < .034) & (x > .006) & (x < .064) & (W[..., 2] > -.06) & (l2[..., 0]
                                                                                     < .86 * TONE["L"])
    fit = bare & sk & (fur < .05) & ~lip & ~brow & (e > 1.15) & (Nn[..., 2] > .28)
    B = LI.sh9(Nn[fit][::5])
    Yf = Y[fit][::5]
    wt = np.ones(len(Yf))
    for _ in range(10):
        k = np.linalg.solve((B * wt[:, None]).T @ B + np.eye(9) * 2, (B * wt[:, None]).T @ Yf)
        wt = 1 / np.maximum(1,
                            np.abs(Yf - B @ k) / .04)
    Ns = np.stack([g(Nn[..., c_], 5) for c_ in range(3)], -1)
    Ns /= np.maximum(np.linalg.norm(Ns, axis=2, keepdims=True), 1e-6)
    L = np.ones((h, w), "f")
    L[ok] = LI.sh9(Ns[ok]) @ k
    mid = float(np.median(Yf))
    L = np.clip(L / mid, .55, 1.6)
    A = I / L[..., None]
    as_it_is = A.copy()
    S = 26
    m = (bare & sk & ~lip & ~brow & (fur < .05)).astype("f")
    gw = np.maximum(g(m, S), 1e-4)
    low = np.stack([g(A[..., c_] * m, S) / gw for c_ in range(3)], -1)
    there = np.clip(gw / .22, 0, 1)[..., None]
    YL = low @ LUM
    mc = np.median(A[fit], 0)
    YM = mc @ LUM
    hue = low / np.maximum(YL, 1e-4)[..., None] / (mc / YM)
    f_ = np.clip((YM / np.maximum(YL, 1e-4))**.85, .6, 1.8)[..., None] * np.where((hue[..., 2:] > 1),
                                                                                  np.maximum(hue, .2)**-.95,
                                                                                  np.maximum(hue, .2)**-.35)
    A = A * (1 + (f_ - 1) * there)  # what broad light is left goes, most of her own flush stays
    m2 = (bare & (fur < .05) & ~lip & ~brow & (ball == 0) & (sk | (e < 1.25))).astype("f")
    S2 = 11
    g2 = np.maximum(g(m2, S2), 1e-4)
    lo2 = np.stack([g(A[..., c_] * m2, S2) / g2 for c_ in range(3)], -1)
    Y2 = np.maximum(lo2 @ LUM, 1e-4)
    h2 = lo2 / Y2[..., None] / (mc / YM)
    near_ = np.clip((1.75 - e) / .5, 0, 1)
    f2 = np.clip(1.05 * YM / Y2, .6, 1.) * np.clip(.95 * YM / Y2, 1., 1.6)**(.75 - .2 * near_)
    A = A * (1 + (f2[..., None] - 1) * np.clip(g2 / .3, 0, 1)[..., None]
             )  # the lids, and small places the head's own light could not explain
    # the painter's own fine strokes and shine: bright ones go, dark ones too unless they are browner than the skin beside them (freckles); nowhere paler in colour than the person is, lips as lips
    q = cv2.cvtColor((np.clip(A, 0, 1)**(1 / 2.2)).astype("f"), cv2.COLOR_RGB2LAB)
    lo3 = g(q, 4.5)
    dl = q[..., 0] - lo3[..., 0]
    dc = np.hypot(q[..., 1], q[..., 2]) / np.maximum(q[..., 0], 5) - np.hypot(
        lo3[..., 1], lo3[..., 2]) / np.maximum(lo3[..., 0], 5)
    keep = np.where(dl > 0, .22, .30 + .70 * ss((g(dc, .8) - .015) / .06))
    free = (brow | cv2.dilate(brow.astype("u1"), np.ones((15, 15), "u1")).astype(bool))
    keep = np.where(free, 1., np.where(lip, np.maximum(keep, .65), keep))
    lo4 = g(q, 15)
    d4 = lo3[..., 0] - lo4[..., 0]
    c4 = np.hypot(lo3[..., 1], lo3[..., 2]) / np.maximum(lo3[..., 0], 5) - np.hypot(
        lo4[..., 1], lo4[..., 2]) / np.maximum(lo4[..., 0], 5)
    k4 = np.where((d4 < 0) & ~free & ~lip & (e > 1.5) & (x > .040), .25 + .75 * ss((c4 - .03) / .06), 1.)
    q[..., 0] = lo3[..., 0] - d4 * (1 - k4) + dl * keep
    tn = eyes.lab((srgb(mc)[None, None]).astype("f"))[0, 0]
    tl = np.median(q[lip & bare & ~(ball > 0)], 0) if v != "side" else np.median(q[lip & bare], 0)
    lw_ = g(lip.astype("f"), 3)[..., None]
    lipcol = np.hypot(tl[1], tl[2]) / tl[0]
    skcol = np.hypot(tn[1], tn[2]) / tn[0]
    red = np.clip(
        (lo3[..., 1] / np.maximum(lo3[..., 0], 5) - tn[1] / tn[0]) / max(tl[1] / tl[0] - tn[1] / tn[0], .02),
        0, 1) * lw_[..., 0]
    want = skcol * (1 - red) + lipcol * red
    ha = np.arctan2(tn[2], tn[1]) * (1 - red) + np.arctan2(tl[2], tl[1]) * red
    have = g(np.hypot(lo3[..., 1], lo3[..., 2]) / np.maximum(lo3[..., 0], 5), 3)
    miss = np.clip(want * .97 - have, 0, 1) * q[..., 0] * np.where(free, 0, 1)
    q[..., 1] += miss * np.cos(ha)
    q[..., 2] += miss * np.sin(ha)
    A = np.clip(cv2.cvtColor(q.astype("f"), cv2.COLOR_LAB2RGB), 0, 1)**2.2
    f_ = (fur * (1 - g(lip.astype("f"), 2)))[..., None]
    A = A * (1 - f_) + as_it_is * f_
    wide = 8 + 26 * ss((W[..., 1] - .022) / .02) * (1 - np.clip(fur * 4, 0, 1))  # wider off the hairline than elsewhere: single hairs stand far into the forehead
    trust = ss((nd.distance_transform_edt(bare) - wide).astype("f") / 22) * ss(
        (Nn[..., 2] - .22) / .45)
    if BEARD:  # above the ear the hair gives way to skin no picture shows; its dark is not taken for skin
        end = ((y > .010) & (y < .024) & (x < .0595) & (W[..., 2] > -.050)).astype("f")  # the outer end of the brow is no beard
        hair = eyes.beard_on(l2[..., 0], W, ok, TONE, thin=False) * (1 - g(cv2.dilate(end, np.ones((9, 9), "u1")), 4))
        trust = np.where((hair > .02) & (eyes.thins(W[..., 1]) < 1), np.minimum(trust, .35 * eyes.thins(W[..., 1])), trust)
    print(v, "light read on", int(fit.sum()), "px; bare skin", int(bare.sum()), "mean colour",
          np.round(srgb(mc)).astype(int))
    return A, trust, c, Zc, fur


def take(v, P, D):  # what this view says about the places P (directions D)
    A, tr, c, Zc, fur = VIEWS[v]
    R = SEE.rot(*c[:3])
    q = P @ R.T
    k = 1 / (1 - q[:, 2] * c[6])
    x, y = (c[3] * q[:, 0] * k + c[4]).astype("f"), (-c[3] * q[:, 1] * k + c[5]).astype("f")
    pad = -len(x) % 2048
    sq_ = lambda a: np.pad(a, (0, pad), "edge").reshape(-1, 2048)
    mx, my = sq_(x), sq_(y)
    m = lambda a, i=1: (lambda o: o.reshape(
        (-1, ) + o.shape[2:])[:len(x)])(cv2.remap(a.astype("f"), mx, my, i, borderValue=0))
    r = np.array([0, 0, 1 / c[6]]) - q
    r /= np.linalg.norm(r, axis=1, keepdims=True)
    face = ((D @ R.T) * r).sum(1)
    return m(A, cv2.INTER_CUBIC).clip(1e-4, 1), m(tr) * ss(
        (face - .28) / .42) * (q[:, 2] > m(Zc.astype("f"), 0) - .004), m(fur)


def spots(
    donor, good, m
):  # her own freckles, cut out one by one where they are clean, strewn at random where nobody saw her skin; the fine grain from a clean patch
    rng = np.random.default_rng(7)
    k = N / 2048
    Y = g(donor @ LUM, .7 * k)
    la, n_ = nd.label((Y < -.10) & (good > .5))
    sl = nd.find_objects(la)
    st = []
    for i, s_ in enumerate(sl):
        a, b = s_[0].stop - s_[0].start, s_[1].stop - s_[1].start
        if 2 * k <= max(a, b) <= 8 * k and min(a, b) > 1 and (
                la[s_]
                == i + 1).sum() > .45 * a * b:  # small round ones; a mole is hers alone, where it is painted
            y0, x0 = (s_[0].start + s_[0].stop) // 2, (s_[1].start + s_[1].stop) // 2
            R_ = int(10 * k)
            q = donor[y0 - R_:y0 + R_ + 1, x0 - R_:x0 + R_ + 1]
            st.append(q * np.clip(
                g((la[y0 - R_:y0 + R_ + 1, x0 - R_:x0 + R_ + 1] == i + 1).astype("f"), 1.1 * k) *
                1.8, 0, 1)[..., None]) if q.shape[:2] == (2 * R_ + 1, ) * 2 else None
    dens = len(st) / max(float((good > .5).sum()), 1)
    out = np.zeros((N, N, 3), "f")
    num = int(dens * .55 * N * N)
    print("own freckles", len(st), "strewn", num)
    R_ = int(10 * k)
    for x, y, i, t in zip(rng.integers(R_, N - R_ - 1, num), rng.integers(R_, N - R_ - 1, num),
                          rng.integers(0, len(st), num), rng.integers(0, 8, num)):
        if m[y, x] > .98: continue
        q = np.rot90(st[i], t % 4)
        q = q[:, ::-1] if t > 3 else q
        w = out[y - R_:y + R_ + 1, x - R_:x + R_ + 1]
        np.minimum(w, q, out=w)
    fine = g(rng.standard_normal((N, N)).astype("f"), .9 * k)
    fine /= fine.std()
    q = donor[good > .5] @ LUM
    return out + (fine * np.percentile(np.abs(q), 40) * .9)[..., None]


if __name__ == "__main__":
    vs_ = ("front", "half", "side")
    BEARD = has_beard()
    VIEWS = {v: view(v) for v in vs_}
    mirr = lambda a: a * np.where(p[:, :1] < 0, [-1, 1, 1], [1, 1, 1])
    C, WT, FU = {}, {}, {}
    for v in VIEWS:
        C[v], WT[v], FU[v] = take(v, p if v == "front" else mirr(p),
                              n if v == "front" else n * np.where(p[:, :1] < 0, [-1, 1, 1], [1, 1, 1]))
    if BEARD and "ear" in z.files:  # hair the picture shows beside the ear is not laid on the ear
        ear = z["ear"][cKDTree(V).query(p, workers=2)[1]]
        for v in VIEWS:
            WT[v] = WT[v] * (1 - ear * ss(FU[v] / .15))
    for v in ("half", "side"):
        b = (WT[v] > .6) & (WT["front"] > .6) & (near_eye(p, .03, .02) > 1) & (p[:, 1] > -.05)
        r = np.median(C["front"][b], 0) / np.median(C[v][b], 0) if b.sum() > 3000 else np.ones(3)
        C[v] = C[v] * r
        print(v, "to front's tone", r.round(3), int(b.sum()))
    up = lambda a: (lambda o: (o.__setitem__(on, a), o)[1])(np.zeros((N, N) + a.shape[1:], "f"))
    w = {
        "front": WT["front"],
        "half": WT["half"] * (1 - .97 * ss(WT["front"] / .75)),
        "side": WT["side"] * (1 - .97 * ss(np.maximum(WT["front"], WT["half"]) / .75))
    }
    W = np.stack([w[v] for v in VIEWS], 1)
    X = np.log(np.stack([C[v] for v in VIEWS], 1).clip(2e-3, 1))
    s = 9. * N / 2048
    low, high = [], []
    for i in range(3):
        m = up((W[:, i] > .02).astype("f"))
        lo = g(up(X[:, i]) * m[..., None], s) / np.maximum(g(m, s), 1e-3)[..., None]
        low.append(lo[on])
        high.append(X[:, i] - lo[on])
    wl = np.stack([g(up(W[:, i]), s * .8)[on] for i in range(3)], 1) * (W > .02) + 1e-9
    wh = (W + 1e-9)**5
    sure = ss(W.max(1) / .35)
    L_ = (np.stack(low, 1) * wl[..., None]).sum(1) / wl.sum(1, keepdims=True)
    H_ = (np.stack(high, 1) * wh[..., None]).sum(1) / wh.sum(1, keepdims=True)
    np.savez(H / "skin-parts.npz",
             L=L_.astype("f"),
             H=H_.astype("f"),
             sure=sure.astype("f"),
             who=W.argmax(1).astype("u1"))
    # what no picture shows: her tone runs on, with freckles of her own kind from the forehead and cheek
    skin_ = 1 - ss((W * np.stack([FU[v] for v in VIEWS], 1)).sum(1) / np.maximum(W.sum(1), 1e-3) / .3)  # a beard's colour does not run on
    beard = nd.binary_closing(np.pad(up((skin_ < .5).astype("f"))[::4, ::4] > 0, 40), iterations=int(22 * N / 2048))[40:-40, 40:-40]
    beard = g(cv2.resize(beard.astype("f"), (N, N)), 5)[..., None] * up(eyes.thins(p[:, 1]))[..., None]  # but it does fill the gaps within the beard, under the chin
    m = up(sure * skin_)
    base_ = up(L_) * m[..., None]
    inner = g(up(L_ * (sure * (1 - skin_))[:, None]), 24) / np.maximum(g(up(sure * (1 - skin_)), 24), 1e-4)[..., None]
    acc = np.zeros((N, N, 3), "f")
    aw = np.zeros((N, N), "f")
    mean = (L_ * (sure * skin_)[:, None]).sum(0) / (sure * skin_).sum()
    for s_ in (6, 14, 32, 70, 150):
        a_ = g(base_, s_)
        b_ = g(m, s_)
        f_ = np.clip(b_ / .25, 0, 1) * (1 - aw)
        acc += (a_ / np.maximum(b_, 1e-4)[..., None]) * f_[..., None]
        aw += f_
    acc += mean * (1 - aw)[..., None]
    acc = acc * (1 - beard) + inner * beard
    m = up(sure)
    donor = up(H_)
    good = up((sure * skin_ > .95).astype("f") * (near_eye(p, .034, .024) > 1) *
              (np.hypot(p[:, 0] / .032, (p[:, 1] + .0625) / .018) > 1) * (np.abs(p[:, 1] - .023) > .012))
    k = int(200 * N / 2048)
    I_ = cv2.boxFilter(good, -1, (k, k))
    y, x = np.unravel_index(I_.argmax(), I_.shape)
    tile = donor[y - k // 2:y + k // 2, x - k // 2:x + k // 2] * good[y - k // 2:y + k // 2,
                                                                      x - k // 2:x + k // 2, None]
    tile = np.block(
        [[[tile], [tile[:, ::-1]]], [[tile[::-1]], [tile[::-1, ::-1]]]]) if False else np.concatenate(
            [np.concatenate([tile, tile[:, ::-1]], 1),
             np.concatenate([tile[::-1], tile[::-1, ::-1]], 1)], 0)
    r = np.tile(tile, (N // tile.shape[0] + 1, N // tile.shape[1] + 1, 1))[:N, :N]
    print("freckles for the unseen from", x, y, "clean", round(float(I_.max()), 2))
    r = spots(donor, good, m)
    out = np.where(
        m[..., None] > .999, up(L_ + H_),
        up(L_) * m[..., None] + acc * (1 - m[..., None]) + donor * m[..., None] + r * (1 - m[..., None]))
    out[~on] = 0
    f = on.astype("f")
    e_ = cv2.dilate(f, np.ones((3, 3)))
    ix = nd.distance_transform_edt(~on, return_distances=False, return_indices=True)
    out = out[ix[0], ix[1]]
    pics.imwrite(str(H / "skin.png"), cv2.cvtColor(srgb(np.exp(out)).round().astype("u1"), cv2.COLOR_RGB2BGR))
    print("seen by a picture", round(float((sure > .5).mean()), 3), "| seconds", round(time.time() - t0, 1))
