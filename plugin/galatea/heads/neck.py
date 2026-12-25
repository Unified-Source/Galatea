"""the neck as thick as it is painted. The outlines that shape the head stop at the jaw, so every head kept the slim neck of the net (93 to 99 mm wide on three very different people); here it is read from the front picture and widened.
    HEAD=folder neck.py        head.npz -> head.npz (the points before stay in it as P_slim)
character.json "neck": {"wide": mm, "deep": mm} or {"round": mm} where hair hides it or a thickness has its yes. Never thinner than the net's; as deep as the side picture shows it,
and where hair or a collar covers the nape there, at least as deep as it is wide."""
import os, sys, json, numpy as np, cv2
from pathlib import Path

K = Path(__file__).resolve().parent
sys.path.insert(0, str(K))
import pics
import scipy.sparse as sp
from scipy.sparse.linalg import splu
import see as SEE, eyes, prep

ss = lambda x: (lambda t: t * t * (3 - 2 * t))(np.clip(x, 0, 1))
ip = np.interp
half = lambda p: np.percentile(np.abs(p[:, 0]), 99.5)
JZ, JY = np.array([[-.200, -.020], [-.140, -.026], [-.100, -.034], [-.080, -.046], [-.062, -.068],
                   [-.040, -.084], [-.020, -.096], [0, -.108], [.030, -.114]]).T
under = lambda P: ip(P[:, 2], JZ, JY) - P[:, 1]  # how far under the jaw, the ear and the edge of the skull
FROM, TO = -.012, .045  # the same for a neck much thicker than the net's, behind the jaw's corners
RAMP = .045  # under the jaw the new width sets in this softly: shorter, and the skin under the jaw stands out as a roll
side_ = lambda P: (P[:, 2] < -.072) & (under(P) > .010)  # the neck's own sides, behind the jaw's corners
ring = lambda P: (P[:, 2] < -.050) & (under(P) > .012) & (np.abs(P[:, 1] + .100) < .010)


def across(p, y=-.120, tip=-10):  # wide, deep and round of the neck, cut across it, metres
    t = np.radians(tip)
    n = np.array([0, np.cos(t), np.sin(t)])
    c = np.array([0, y, -.095])
    d = (p - c) @ n
    u = np.c_[p[:, 0], (p - c) @ [0, -np.sin(t), np.cos(t)]][np.abs(d) < .0012]
    u = u[(np.abs(u[:, 0]) < .098) & (u[:, 1] < .055)]
    return np.ptp(u[:, 0]), np.ptp(u[:, 1]), cv2.arcLength(cv2.convexHull(u.astype("f")), True)


def painted(
    im, tone, c, P
):  # skin on both sides from under the jaw to the collar, each side for itself: the neck's width where it is narrowest, metres
    sk = eyes.skin(cv2.GaussianBlur(eyes.lab(im), (0, 0), 2.5), tone, 1.35).astype("u1")
    sk = cv2.morphologyEx(cv2.morphologyEx(sk, cv2.MORPH_OPEN, np.ones((7, 7), "u1")), cv2.MORPH_CLOSE,
                          np.ones((15, 15), "u1"))
    l, s = cv2.connectedComponentsWithStats(sk)[1:3]
    n_ = np.bincount(l[1040:1200, 200:830].ravel(), minlength=len(s))
    n_[0] = 0
    sk = (l == 1 + s[1:, 4].argmax()) | (l == n_.argmax()) & (n_.max() > 8000)  # a beard parts the neck's skin from the face's
    q = P @ SEE.rot(*c[:3]).T
    px = c[3] * q[:, :2] * [1, -1] / (1 - q[:, 2:] * c[6]) + c[4:6]
    back = (P[:, 2] < -.050) & (under(P) > .012)
    r = {
        -1: [],
        1: []
    }
    for y in range(980, 1130, 4):
        m = back & (np.abs(px[:, 1] - y) < 5)
        on = np.flatnonzero(sk[y])
        if m.sum() < 20 or len(on) < 200: continue
        a, b = px[m, 0].min(), px[m, 0].max()
        mid, hw = (a + b) / 2, (b - a) / 2
        mm = np.ptp(P[m, 0]) / 2 / hw
        for side, e in ((-1, mid - on.min()), (1, on.max() - mid)):
            if .85 * hw < e < 1.8 * hw: r[side].append(e * mm)
    k = [np.percentile(v, 30) for v in r.values() if len(v) >= 6]
    return 2 * float(np.mean(k)) if k else 0., [len(v) for v in r.values()]


def behind(im, tone, c, P):
    """how much further back than the net's the nape stands in the side picture, metres; None where hair or a collar covers it"""
    L = eyes.lab(im)
    g = prep.ground(im, L)
    sk = eyes.skin(cv2.GaussianBlur(L, (0, 0), 2.5), tone, 1.35)
    q = P @ SEE.rot(*c[:3]).T
    k = c[3] / (1 - q[:, 2] * c[6])
    x, y = k * q[:, 0] + c[4], c[5] - k * q[:, 1]
    back = (P[:, 2] < -.050) & (under(P) > .012) & (np.abs(P[:, 0]) < .03)
    d = []
    for r in range(980, 1260, 4):
        m = back & (np.abs(y - r) < 5)
        on = np.flatnonzero(g[r] > 9)
        if m.sum() < 4 or len(on) < 200 or on[-1] > im.shape[1] - 12:
            continue
        e, own = on[-1], x[m].max()
        if sk[r, e - 26:e - 5].mean() > .8 and abs(e - own) < 160:
            d.append((e - own) / k[m].mean())
    return float(np.median(d)) if len(d) >= 12 else None


def blend(u, F, held):
    """u goes on smoothly over the net between the points that are held"""
    i, j = F[:, [0, 1, 1, 2, 2, 0]].T.reshape(-1), F[:, [1, 0, 2, 1, 0, 2]].T.reshape(-1)
    A = sp.csr_matrix((np.ones(len(i)), (i, j)), (len(u), len(u)))
    A.data[:] = 1
    L = sp.identity(len(u)) - sp.diags(1 / np.maximum(A.sum(1).A1, 1)) @ A
    free = np.flatnonzero(~held & (A.sum(1).A1 > 0))
    B = (L.T @ L).tocsr()[free]
    o = u.copy()
    o[free] = splu(B[:, free].tocsc()).solve(-(B[:, np.flatnonzero(held)] @ u[held]))
    return o


def widen(
    P,
    wide,
    deep=None,
    F=None
):  # metres, wide = at the throat; the throat stays where the profile has it, the shoulders stay: the sides grow, the nape goes back
    P = np.asarray(P, "d")
    low = under(P)
    w = ss(low / RAMP)
    yb = np.arange(-.215, -.035, .004)
    sm = lambda v: cv2.GaussianBlur(
        np.asarray(v, "d")[None], (0, 0), sigmaX=2., sigmaY=.01, borderType=cv2.BORDER_REPLICATE)[0]
    hw = np.array(
        [half(P[m]) if (m := (np.abs(P[:, 1] - y) < .004) & side_(P)).sum() > 12 else .2 for y in yb])
    strong = float(ss((wide / 2 / hw.min() - 1.15) / .15)) if F is not None else 0.  # much thicker than the net's: it is seen beside the jaw and comes straight down from behind the ear
    want = wide / 2 * (1 - .055 * (1 - strong) * ss((yb + .122) / .040))
    r_ = want / hw
    r_ = 1 + np.log1p(np.exp((r_ - 1) / .012)) * .012
    r_ = r_ + strong * (cv2.dilate(r_[None], np.ones((1, 5)))[0] - r_)
    fx = ip(
        P[:, 1], yb, sm(r_)
    )  # tucked in a little behind the jaw, then only opening on the way down; where jaw or shoulder is as wide already nothing moves
    zt = P[(np.abs(P[:, 0]) < .006) & (np.abs(P[:, 1] + .122) < .003), 2].max()
    d0 = across(P)[1]
    D = deep or max(d0, wide * 1.02)
    low_ = float(np.clip((D - d0 - .010) * 1.5, 0, .030))  # a nape that goes far back sets out right under the skull and comes home to the shoulders later
    wz = ss((zt - P[:, 2]) / d0) * ss((-.035 + .9 * low_ - P[:, 1]) / (.045 + .4 * low_)) * ss((P[:, 1] + .180 + low_) / (.055 + low_))
    N = P.copy()
    u = (fx - 1) * w
    if strong:
        near = (P[:, 2] < -.045) & (P[:, 2] > -.150) & (low > FROM) & (low < TO)
        full = np.where(near | (low <= FROM), 0, fx - 1)
        s_ = ss((-.045 - P[:, 2]) / .030)
        full = np.where(low >= TO, u + (full - u) * s_, 0)
        u = u + strong * (blend(np.where(P[:, 2] >= -.045, u, full), F, ~near) - u)
    N[:, 0] *= 1 + u
    N[:, 2] -= (D - d0) * wz
    return N


def round_(P, cm, deep=None):  # as thick as a yes says: the width that gives this many metres round
    a, b = .080, .135
    for _ in range(18):
        m = (a + b) / 2
        a, b = (m, b) if across(widen(P, m, deep))[2] < cm else (a, m)
    return (a + b) / 2


if __name__ == "__main__":
    H = Path(os.environ["HEAD"])
    z = dict(np.load(H / "head.npz"))
    P = z.get("P_slim", z["P"]).astype("d")
    say = json.loads((H / "character.json").read_text(
        encoding="utf8")).get("neck", {}) if (H / "character.json").exists() else {}
    slim = lambda Q: min(2 * half(Q[side_(P) & (np.abs(P[:, 1] - y) < .004)])
                         for y in np.arange(-.130, -.095, .004))
    t, n = painted(cv2.cvtColor(pics.imread(str(H / "views/front.png")), cv2.COLOR_BGR2RGB),
                   json.loads((H / "start.json").read_text())["tone"],
                   json.loads((H / "cams.json").read_text())["front"], P)
    D = say["deep"] / 1e3 if "deep" in say else None
    if D is None and (far := behind(cv2.cvtColor(pics.imread(str(H / "views/side.png")), cv2.COLOR_BGR2RGB), json.loads((H / "start.json").read_text())["tone"],
                                    json.loads((H / "cams.json").read_text())["side"], P)) is not None:
        D = across(P)[1] + max(far, 0.)
    W = say["wide"] / 1e3 if "wide" in say else round_(P, say["round"] /
                                                       1e3, D) if "round" in say else max(slim(P), t)
    N = widen(P, W, D, z["F"])
    z.pop("P_ear", None)  # the ears are set anew on the new neck
    z["P_slim"], z["P"] = P.astype(z["P"].dtype), N.astype(z["P"].dtype)
    np.savez(H / "head.npz", **z)
    a, b = across(P), across(N)
    if not say and not sum(n):
        print("NOTE the neck could not be read in the front picture (hair, a collar or a scarf beside it), so the model has the slim neck of the free net."
              " Look at it on the sheet; a width of your own goes into character.json: \"neck\": {\"wide\": mm}")
    print(
        f"neck: painted {t * 1e3:.0f} mm wide at its narrowest (rows read left {n[0]}, right {n[1]}); the net's {slim(P) * 1e3:.0f} -> {slim(N) * 1e3:.0f} mm; in the middle {a[1] * 1e3:.0f} -> {b[1] * 1e3:.0f} deep, {a[2] * 100:.1f} -> {b[2] * 100:.1f} cm round; moved at most {np.linalg.norm(N - P, axis=1).max() * 1e3:.1f} mm"
    )
