"""the last touch on the shape, after sculpt: what the lines alone don't carry.
    HEAD=folder trim.py sc.npz trim.npz        character.json "trim": {"roll": mm or false, "nose": mm or false, "corner": rounds}
nose   the wings to the width that is painted (two pictures can pull it wider);
roll   the lip's ridge stands on the light rim over the red, not on the edge of the red: without this the upper lip looks thin in grey although the red has its height;
corner the skin beside the corners of the mouth lies even: no small pad that makes a calm mouth smile."""
import os, sys, json, numpy as np, cv2
from pathlib import Path

K = Path(__file__).resolve().parent
sys.path.insert(0, str(K))
import pics
import see as SEE, eyes

ss = lambda x: (lambda t: t * t * (3 - 2 * t))(np.clip(x, 0, 1))
MM = .2245


def view(c):
    return lambda q: (lambda r: c[3] * r[:, :2] * [1, -1] /
                      (1 - r[:, 2:] * c[6]) + c[4:6])(np.atleast_2d(q) @ SEE.rot(*c[:3]).T)


def nose(P, edge, mir, px, want, most=.0025):  # want in picture points
    A = P.copy()
    wide = lambda q: px(q[edge])[:, 0].max() - px(q[mir[edge]])[:, 0].min()
    x = np.abs(P[:, 0])
    w = ss((x - .004) / .010) * (1 - ss((x - .0195) / .012)) * np.exp(-((P[:, 1] + .0385) / .0085)**2) * ss(
        (P[:, 2] + .004) / .010)
    was = wide(P)
    for _ in range(12):
        d = (want - wide(A)) / 2 * MM * 1e-3
        A[:, 0] += np.sign(P[:, 0]) * w * d
    m = A[:, 0] - P[:, 0]
    f = min(1., most / max(np.abs(m).max(), 1e-9))
    return P + np.c_[m * f, 0 * m, 0 * m], was * MM, wide(P + np.c_[m * f, 0 * m, 0 * m]) * MM


def eyes_middle(H):  # the middle of the face in the front view, picture points
    s = json.loads((H / "start.json").read_text())["front"]
    return (s["l"][0] + s["r"][0]) / 2


def painted_nose(lines, mid):
    """how wide the nose is painted, picture points.  An edge that shade or light hides is missing in what was read: the other one, mirrored at the middle of the face, stands for both; with none there is nothing to go by"""
    l, r = (np.array(lines[n])[:, 0] if n in lines else None for n in ("l_wing", "r_wing"))
    if l is not None and r is not None:
        return l.max() - r.min()
    half = l.max() - mid if l is not None else mid - r.min() if r is not None else 0
    return 2 * half if 12 < half * MM < 26 else None


def rim(im, top, tone):  # how far over the edge of the red the light rim lies, picture points, along the line
    L = cv2.GaussianBlur(eyes.lab(im)[..., 0].astype("f"), (0, 0), 1.6)
    x = np.arange(top[:, 0].min(), top[:, 0].max(), 2.)
    y = np.interp(x, *top[np.argsort(top[:, 0])].T)
    o = np.arange(0, 15.)
    I = np.stack([cv2.remap(L,
                            x.astype("f")[None], (y - k).astype("f")[None], 1)[0] for k in o], 1)
    I = cv2.GaussianBlur(I, (1, 0), sigmaX=.01, sigmaY=3.) if False else cv2.blur(I, (1, 7))
    j = I[:, 2:13].argmax(1) + 2
    good = (I[np.arange(len(x)), j] - I[:, 0] > 2.) & (j > 2) & (j < 12)
    m = np.abs(x - x.mean()) < .30 * np.ptp(x)
    return (float(np.median(j[good & m])) if (good & m).sum() > 10 else 0.), int(
        (good & m).sum()), int(m.sum())


def roll(
        P, F, toU, seU, mir, up
):  # up in metres; nothing at the line of the mouth, all of it on the ridge, fading into the skin above
    r, s = P[toU], P[seU]
    i, k = np.argsort(r[:, 0]), np.argsort(s[:, 0])
    x = np.abs(P[:, 0])
    yr = np.interp(x, r[i, 0], r[i, 1])
    ys = np.interp(x, s[k, 0], s[k, 1])
    t = (P[:, 1] - ys) / np.maximum(yr - ys, 5e-4)
    zr = np.interp(x, r[i, 0], r[i, 2])
    w = np.where(t < 1, ss(t / 1.), 1 - ss((P[:, 1] - yr) / .0085)) * (t > 0) * (1 - ss(
        (x - .012) / .009)) * ss((P[:, 2] - zr + .010) / .005)
    N = P.copy()
    N[:, 1] += up * w
    return N, w


def under(P,
          seL,
          loB,
          deep=.0040,
          power=2.3):  # the lower lip rises in one curve from the line of the mouth: no flat wall under it
    from scipy.interpolate import LinearNDInterpolator
    a, b = P[seL], P[loB]
    a, b = a[np.argsort(a[:, 0])], b[np.argsort(b[:, 0])]
    x = P[:, 0]
    ys, zs = (np.interp(x, a[:, 0], a[:, k]) for k in (1, 2))
    D = np.minimum(deep, .5 * np.maximum(ys - np.interp(x, b[:, 0], b[:, 1]), 1e-4))
    d = ys - P[:, 1]
    reg = (x > -.004) & (x < a[-1, 0]) & (d > -1e-4) & (d < 2.2 * deep) & (P[:, 2] > zs -
                                                                           .004) & (P[:, 2] < zs + .012)
    q = np.flatnonzero(reg)
    at = LinearNDInterpolator(np.c_[P[q, 0], d[q]] * 1e3, P[q, 2])
    g = .0007
    zD, z2 = at(np.c_[P[q, 0], D[q]] * 1e3), at(np.c_[P[q, 0], D[q] + g] * 1e3)
    ok = np.isfinite(zD + z2) & (d[q] < D[q]) & (P[q, 0] >= -1e-7)
    q, zD, z2 = q[ok], zD[ok], z2[ok]
    Dq = D[q]
    u = np.clip(d[q] / Dq, 0, 1)
    h = zD - zs[q]
    m1 = (z2 - zD) / g * Dq
    m0 = power * np.maximum(h, 0)
    z = zs[q] + h * u * u * (3 - 2 * u) + m0 * u * (1 - u)**2 - m1 * u * u * (1 - u)
    w = 1 - ss((P[q, 0] - a[-1, 0] + .0016) / .0014)
    N = P.copy()
    N[q, 2] += np.maximum(z - P[q, 2], 0) * w
    return N, float((N[:, 2] - P[:, 2]).max())


def corner(
        P,
        F,
        c,
        seam,
        rounds,
        wide=.0042):  # c: the corner; the lips stay closed: both sides of the line of the mouth move as one
    keep = seam[P[seam, 0] < c[0] - .0030]
    sq = seam[P[seam, 0] >= c[0] - .0030]
    m = c + [.0012, -.0006, 0]
    d = np.linalg.norm(P - m, axis=1)
    act = (d < 3 * wide) & (P[:, 0] > 0)
    act[keep] = False
    e = np.r_[F[:, :2], F[:, 1:], F[:, ::2]]
    e = np.r_[e, e[:, ::-1]]
    e = np.unique(e[act[e[:, 0]]], axis=0)
    n = np.maximum(np.bincount(e[:, 0], minlength=len(P)), 1)
    w = np.exp(-(d / wide)**2) * act * ss((P[:, 0] - c[0] + .0035) / .003)
    N = P.copy()
    G = np.exp(-((P[sq, 0][:, None] - P[sq, 0][None]) / .00025)**2)
    G /= G.sum(1, keepdims=True)
    base = G @ P[sq]
    for _ in range(rounds):
        N += (np.stack([np.bincount(e[:, 0], N[e[:, 1], k], len(P))
                        for k in range(3)], 1) / n[:, None] - N) * (w * .6)[:, None]
        N[sq] = P[sq] + (G @ N[sq] - base)
    return N


def floor(
    im, mid
):  # where the painted iris ends below: the inner rim of the lower lid, in picture points, for both eyes
    L = cv2.GaussianBlur(eyes.lab(im)[..., 0].astype("f"), (0, 0), 1.0)
    o = {}
    for e in "lr":
        X, Y, R = mid[e]
        q = []
        for x in np.arange(X - 6, X + 6.1, 1.):
            y = np.arange(Y + .55 * R, Y + 1.25 * R, .25)
            v = cv2.remap(L, np.full((1, len(y)), x, "f"),
                          y.astype("f")[None], 1)[0]
            g = np.gradient(v)
            j = int(g.argmax())
            q.append(y[j] if v[min(j + 16,
                                   len(v) - 1)] - v[max(j - 16, 0)] > 12 else np.nan)
        q = np.array(q)
        o[e] = float(np.nanmedian(q)) if np.isfinite(q).sum() > 7 else None
    return o


def lowlid(
    P,
    rim,
    px,
    want,
    reach=.0024,
    most=.0010
):  # the rim of the lower lid comes up to where the paint has it; nothing at the corners of the eye
    r = P[rim]
    r = r[np.argsort(r[:, 0])]
    mid = np.array(
        [eyes.BALL[0],
         np.interp(eyes.BALL[0], r[:, 0], r[:, 1]),
         np.interp(eyes.BALL[0], r[:, 0], r[:, 2])])
    up = float(np.clip((px(mid)[0, 1] - want) * MM * 1e-3, 0, most))
    if up < 1e-4: return P, up
    x = P[:, 0]
    t = np.clip((x - r[0, 0]) / np.ptp(r[:, 0]), 0, 1)
    ry, rz = np.interp(x, r[:, 0], r[:, 1]), np.interp(x, r[:, 0], r[:, 2])
    d = np.hypot(np.minimum(P[:, 1] - ry, 0), (P[:, 2] - rz) * .5)
    w = np.sin(np.pi * t)**.8 * np.exp(-(d / reach)**2) * (P[:, 1] < ry + .0006) * (P[:, 2] > rz - .004)
    N = P.copy()
    N[:, 1] += up * w
    return N, up


def clear(P,
          g,
          gap=.00035,
          soft=.0022
          ):  # the lids lie over the cornea, wherever it looks: nothing of the eye comes through the skin
    u = P - eyes.BALL
    r = np.linalg.norm(u, axis=1)
    u = u / r[:, None]
    co = u @ g
    near = (co > .25) & (r < .0165) & (r > .0100)
    need = np.where(near,
                    eyes.ball(co) + gap - r, 0).clip(0)
    q = np.flatnonzero(need > 1e-5)
    if not len(q): return P, 0.
    k = np.flatnonzero((np.linalg.norm(P - eyes.BALL, axis=1) < .022) & (P[:, 0] > 0))
    push = np.zeros(len(P))
    for a in np.array_split(k, max(1, len(k) // 2000)):
        push[a] = (need[q][None] *
                   np.exp(-(np.linalg.norm(P[a][:, None] - P[q][None], axis=2) / soft)**2)).max(1)
    return P + u * push[:, None], float(need.max())


if __name__ == "__main__":
    H = Path(os.environ["HEAD"])
    z = dict(np.load(H / sys.argv[1]))
    P, F, mir = z["P"].astype("d"), z["F"], z["mir"]
    say = json.loads((H / "character.json").read_text(
        encoding="utf8")).get("trim", {}) if (H / "character.json").exists() else {}
    J = json.loads((H / "marks.json").read_text(encoding="utf8"))["front"]
    px = view(json.loads((H / "cams.json").read_text())["front"])
    im = cv2.cvtColor(pics.imread(str(H / "views/front.png")), cv2.COLOR_BGR2RGB)
    A = P.copy()
    out = []
    c_ = lambda k: z["c_" + k]
    w = say["nose"] / MM if say.get("nose", True) not in (True, False) else painted_nose(J["lines"], eyes_middle(H))
    if say.get("nose", True) is not False and w is None:
        out.append("nose left as it is: neither of its edges was clear in the front picture")
    elif say.get("nose", True) is not False:
        A, a, b = nose(A, c_("edge"), mir, px, w)
        out.append(f"nose {a:.1f} -> {b:.1f} mm, painted {w * MM:.1f}")
    if say.get("roll", True) is not False:
        o, n, m = rim(im, np.array(J["lines"]["lip_top"]), None)
        up = min(o * MM, 1.8) if say.get("roll", True) is True else say["roll"]
        A, _ = roll(A, F, c_("toU"), c_("seU"), mir, up * 1e-3)
        out.append(
            f"light rim over the red {o * MM:.1f} mm (clear in {n} of {m} places), ridge lifted {up:.1f}")
    st = json.loads((H / "start.json").read_text())["front"]
    fl = floor(im, eyes.middle(im, st))
    fl = [v for v in fl.values() if v]
    if say.get("lowlid", True) and fl:
        A, m = lowlid(A, c_("waterL"), px, float(np.mean(fl)))
        out.append(f"lower lids up by {m * 1e3:.1f} mm")
    g, _ = eyes.gaze(im,
                     json.loads((H / "start.json").read_text())["front"],
                     json.loads((H / "cams.json").read_text())["front"])
    A, m = clear(A, g)
    if say.get("lowlid", True) and fl:
        A, n_ = lowlid(A, c_("waterL"), px, float(np.mean(fl)))
        A, _ = clear(A, g)
    out.append(f"lids lifted over the cornea by {m * 1e3:.2f} mm at most")
    if say.get("under", True):
        A, m = under(A, c_("seL"), c_("loB"))
        out.append(f"lower lip rounded into the line of the mouth, at most {m * 1e3:.1f} mm")
    r = int(say.get("corner", 60))
    if r:
        s = c_("seam")
        C = A[s[A[s, 0].argmax()]]
        her = P[:, 0] > 0
        B = corner(A, F, C, s, r)
        m = np.linalg.norm((B - A)[her], axis=1).max()
        A[her] = B[her]
        out.append(f"corner evened, at most {m * 1e3:.1f} mm")
    her = np.flatnonzero(P[:, 0] > 1e-7)
    A[mir[her]] = A[her] * [-1, 1, 1]
    mid = np.abs(P[:, 0]) < 1e-7
    A[mid, 0] = 0
    (H / "trim.json").write_text(
        json.dumps({
            "rim": round(o * MM, 2) if say.get("roll", True) is not False else 0,
            "say": out
        }))
    z["P"] = A.astype(z["P"].dtype)
    np.savez(H / sys.argv[2], **z)
    print("; ".join(out))
