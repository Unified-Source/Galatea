"""finds the two irises and the line of the mouth in a front portrait, with nothing given.  import eyes; eyes.front(picture RGB) -> dict; or: eyes.py PICTURE ... prints and draws
HEAD=folder eyes.py place -> eye.json: where this head's eyeballs lie, so that they look at the painter and their irises stand where they are painted"""
import json, os, sys, numpy as np, cv2
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pics

cv2.setNumThreads(2)


def lab(im):
    return cv2.cvtColor(im.astype("f") / 255, cv2.COLOR_RGB2LAB)


def tone(im):
    """the person's own skin in the front portrait: lightness, hue (degrees), colour against lightness, redness"""
    h, w = im.shape[:2]
    l = lab(cv2.resize(im, (256, int(256 * h / w)), interpolation=cv2.INTER_AREA))
    H = l.shape[0]
    q = l[int(.28 * H):int(.66 * H), 90:166].reshape(-1, 3)
    hu = np.degrees(np.arctan2(q[:, 2], q[:, 1]))
    c = np.hypot(q[:, 1], q[:, 2])
    g = (hu > 15) & (hu < 85) & (c > 8) & (q[:, 0] > 15)
    for _ in range(4):
        L, u, r = np.median(q[g, 0]), np.median(hu[g]), np.median(c[g] / q[g, 0])
        g = (np.abs(hu - u) < 14) & (np.abs(np.log(np.maximum(c, .1) / np.maximum(q[:, 0], 1) / r))
                                     < .5) & (q[:, 0] > .55 * L) & (q[:, 0] < 1.5 * L)
    return dict(L=float(L), hue=float(u), rel=float(r), a=float(np.median(q[g, 1])))


def skin(l, t, wide=1.):  # l: Lab picture, already a little soft
    c = np.hypot(l[..., 1], l[..., 2])
    L = np.maximum(l[..., 0], 1.)
    return (np.abs(np.degrees(np.arctan2(l[..., 2], l[..., 1])) - t["hue"])
            < 24 * wide) & (np.abs(np.log(np.maximum(c, .1) / L / t["rel"])) < .62 *
                            wide) & (L > .50 * t["L"]) & (L < 1.6 * t["L"]) & (c > .35 * t["rel"] * t["L"])


def as_crown(l, on, t):  # points nearer to the colour of the hair on top of the head than to the skin's: brown skin and auburn hair pass one another's tests. on: the person; t: the skin's tone (L, a)
    top = np.flatnonzero(on.any(1))
    band = slice(top[0] + 25, top[0] + 100) if len(top) else slice(0)
    c = l[band][cv2.erode(on.astype("u1"), np.ones((21, 21), "u1"))[band] > 0]
    if len(c) < 500: return np.zeros(on.shape, bool)
    tone = np.array([t["L"], t["a"]])
    c = np.median(c[:, :2], 0) / tone - 1
    if np.hypot(*c) < .2 or c[1] < -.6: return np.zeros(on.shape, bool)  # a bald head, or hair and skin of one colour; and black, brown-black or grey hair, which the usual tests tell from skin better than this one does
    at = l[..., :2] / tone - 1
    return np.linalg.norm(at - c, axis=2) < np.linalg.norm(at, axis=2)


def within(
    sk, u, sides
):  # an eye lies in the skin: some of it on every side (u = the iris' radius); a hairline or a collar does not
    b = cv2.blur(sk, (int(2.2 * u) | 1, ) * 2)
    up = cv2.blur(sk, (int(2.2 * u) | 1, int(4 * u) | 1))
    sh = lambda m, x, y: cv2.warpAffine(m, np.float32([[1, 0, -x], [0, 1, -y]]), m.shape[::-1])
    o = [sh(up, 0, -3.4 * u), sh(b, 0, 2.6 * u)
         ] + ([sh(b, 2.9 * u, 0)] if "r" in sides else []) + ([sh(b, -2.9 * u, 0)] if "l" in sides else [])
    return np.clip((np.minimum.reduce(o) - .06) / .2, 0, 1)


def symmetry(L, radii):  # every edge votes for the middle of a dark disc
    gx, gy = cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3)
    g = np.hypot(gx, gy)
    h, w = L.shape
    t = np.percentile(g, 80)
    y, x = np.nonzero((g > t) & (np.abs(gx) > .5 * np.abs(gy)))
    m = np.minimum(g[y, x], np.percentile(g, 99))
    ux, uy = gx[y, x] / g[y, x], gy[y, x] / g[y, x]
    out = []
    for r in radii:
        a, b = np.round(x - ux * r).astype(int), np.round(y - uy * r).astype(int)
        ok = (a >= 0) & (b >= 0) & (a < w) & (b < h)
        A = np.bincount(b[ok] * w + a[ok], m[ok], w * h).reshape(h, w).astype("f")
        out.append(cv2.GaussianBlur(A, (0, 0), max(1., r * .12)) / r)
    return np.stack(out)


def limbus(L, x, y, r0, lo=.7, hi=1.35):  # middle and radius of the iris from its left and right edges
    best = (-1, )
    a = np.radians(np.r_[np.arange(-38, 32, 4), np.arange(148, 218, 4)])
    ca, sa = np.cos(a), np.sin(a)
    G = cv2.GaussianBlur(L, (0, 0), 1.5)
    at = lambda X, Y: cv2.remap(G, X.astype("f"), Y.astype("f"), 1)
    for st in (2., .5):
        rs = np.arange(max(5, r0 * lo), r0 *
                       hi, st) if best[0] < 0 else np.arange(best[3] - 2, best[3] + 2.1, st)
        xs = np.arange(-r0 * .4, r0 * .41, st) + x if best[0] < 0 else best[1] + np.arange(-2, 2.1, st)
        ys = np.arange(-r0 * .4, r0 * .41, st) + y if best[0] < 0 else best[2] + np.arange(-2, 2.1, st)
        XX, YY, RR = np.meshgrid(xs, ys, rs, indexing="ij")
        s = np.zeros(XX.shape)
        d = np.clip(RR * .1, 1.5, 4)
        for c, q in zip(ca, sa):
            s += np.clip(
                at(
                    XX.reshape(len(xs), -1) + ((RR + d) * c).reshape(len(xs), -1),
                    YY.reshape(len(xs), -1) + ((RR + d) * q).reshape(len(xs), -1)) - at(
                        XX.reshape(len(xs), -1) + ((RR - d) * c).reshape(len(xs), -1),
                        YY.reshape(len(xs), -1) + ((RR - d) * q).reshape(len(xs), -1)), -5,
                25).reshape(XX.shape)
        k = np.unravel_index(s.argmax(), s.shape)
        best = (float(s.max() / len(a)), float(XX[k]), float(YY[k]), float(RR[k]))
    return best[1:] + (best[0], )


def mirror(l, a, b):
    """how much the face round two eyes is its own mirror picture, -1 to 1; two lashes or an eye and a shadow are not"""
    d = float(np.hypot(b[0] - a[0], b[1] - a[1]))
    k, t = 64 / d, np.arctan2(b[1] - a[1], b[0] - a[0])
    c, s, mx, my = k * np.cos(t), k * np.sin(t), (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
    q = cv2.warpAffine(l, np.float32([[c, s, 64 - c * mx - s * my], [-s, c, 30 + s * mx - c * my]]), (129, 100), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
    q = cv2.GaussianBlur(q, (0, 0), 2.)
    q -= cv2.GaussianBlur(q, (0, 0), 14)
    return float(np.corrcoef(q.ravel(), q[:, ::-1].ravel())[0, 1])


THICK = dict(chin=7., cheek=3., lip=2.5)  # millimetres of hair between a short beard's outer edge and the skin; character.json "beard" says otherwise


def bearded(L, tn, mouth_y, mid):
    """does hair cover the chin of a front view (L: its lightness, 275.5 points between the pupils)?  Shaved chins measured 1.02 to 1.10 of the cheek's lightness, a short beard .66"""
    q = cv2.GaussianBlur(L, (0, 0), 6)[int(mouth_y) + 75:int(mouth_y) + 130, int(mid) - 60:int(mid) + 60]
    return bool(q.size and np.median(q) < .85 * tn["L"])


def brows(l, lashes, mid, mm=.2245):
    """the outline of each brow in a view (l: the picture in Lab; lashes: the upper lash lines; mid: the middle of the face, None in the side view).  A brow is darker than what lies within 9 mm round it,
    it lies over an eye, clear of the lashes, and it has a colour of its own: what sets it off best from the skin beside it, lightness or colour, is measured on the brow itself, so that neither gloss on it nor shade beside it counts"""
    if not lashes:
        return []
    k = int(9 / mm) * 2 + 1
    soft = cv2.GaussianBlur(l.astype("f4"), (0, 0), 2)
    f = soft[..., 0]
    look_ = np.dstack([np.log(np.maximum(f, 3)), soft[..., 1] / np.maximum(f, 8), soft[..., 2] / np.maximum(f, 8)])
    small = cv2.resize(f, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
    skin_ = cv2.GaussianBlur(cv2.morphologyEx(small, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k // 2 | 1, k // 2 | 1))), (0, 0), 6)
    dark = 1 - f / np.maximum(cv2.resize(skin_, f.shape[::-1], interpolation=cv2.INTER_LINEAR), 1)
    x, y, out = np.arange(l.shape[1]), np.arange(l.shape[0])[:, None], []
    for lash in lashes:
        q = np.array(sorted(map(list, lash)), float)
        low = np.interp(x, q[:, 0], q[:, 1]) - 3.4 / mm
        zone = (y < low) & (y > q[:, 1].min() - 34 / mm) & (x > q[0, 0] - 14 / mm) & (x < q[-1, 0] + 14 / mm)
        if mid is not None:  # each brow on its own side, also where they meet
            zone &= ((x - mid) * np.sign(q[:, 0].mean() - mid) > 1.5 / mm)[None]
        t, _ = cv2.threshold(np.clip(dark[zone] * 400, 0, 255).astype("u1")[:, None], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        first = m = (dark > max(t / 400, .09)) & zone
        at = look_[zone]
        for _ in range(4):
            a, b = at[m[zone]], at[~m[zone]]
            if min(len(a), len(b)) < 400:
                break
            way = np.linalg.solve(np.cov(a.T) + np.cov(b.T) + np.diag([4e-3, 4e-4, 4e-4]), a.mean(0) - b.mean(0))
            m = zone & (look_ @ way > (a.mean(0) + b.mean(0)) @ way / 2) & (dark > .03)
        for m in (m, first):
            m = cv2.morphologyEx(cv2.morphologyEx(m.astype("u1"), cv2.MORPH_CLOSE, np.ones((9, 15), "u1")), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
            n, lab_, s, c = cv2.connectedComponentsWithStats(m)
            good = [i for i in range(1, n) if s[i, 2] > 12 / mm and s[i, 1] > q[:, 1].min() - 34 / mm + 3 and q[0, 0] - 4 / mm < c[i, 0] < q[-1, 0] + 4 / mm]
            if not good:  # nothing, or hair of the head that hangs over it: the other brow stands for both
                continue
            m = lab_ == max(good, key=lambda i: s[i, 4])
            on = np.flatnonzero(m.any(0))  # a brow is about as high at the nose as over the eye: what hangs from it there is shade
            top = m[:, on].argmax(0)
            high = np.median(len(m) - m[::-1, on].argmax(0) - top)
            m[:, on] &= y < cv2.GaussianBlur(top[None].astype("f4"), (31, 1), 6)[0] + 1.25 * high
            if np.ptp(on) > 1.5 * high:
                c = max(cv2.findContours(m.astype("u1"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
                out.append(cv2.approxPolyDP(c, 1.5, True)[:, 0].tolist())
                break
    return out


def stubbled(L, mouth_y, mid):
    """single hairs on a chin that is as light as the skin: they show as fine grain. Shaved chins measured .6 to 1.3, grey stubble 4.5, a full beard 3.2"""
    fine = cv2.GaussianBlur(L, (0, 0), 1) - cv2.GaussianBlur(L, (0, 0), 4)
    a, b = (np.std(fine[int(y0):int(y1), int(mid) - w:int(mid) + w]) for y0, y1, w in ((mouth_y + 75, mouth_y + 130, 60), (430, 480, 75)))
    return bool(a > 2.2 and a > 1.3 * b)


def thins(y):
    """1 on the cheek, 0 above the ear: how thick the hair in front of the ears still is at the height y, on a head whose own hair is not there"""
    t = np.clip((.024 - y) / .036, 0, 1)
    return t * t * (3 - 2 * t)


def beard_on(L, W, ok, tn, thin=True):
    """0..1, how much each point of a view is beard, for a head whose places W (metres, the pupils at height 0) are known: hair round and below the mouth
    and in front of the ears, fading out where the hair of the head begins"""
    x, y, z = np.abs(W[..., 0]), W[..., 1], W[..., 2]
    zone = ok & (y > -.150) & (y < .045) & (z > -.085) & ((y < -.040) | (x > .046))
    dark = cv2.GaussianBlur(((L < .86 * tn["L"]) & zone).astype("f"), (0, 0), 9) / np.maximum(cv2.GaussianBlur(zone.astype("f"), (0, 0), 9), 1e-3)
    m = ((dark > .35) & zone).astype("u1")
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))) & zone
    n, lab, s, _ = cv2.connectedComponentsWithStats(m)
    m = np.isin(lab, [i for i in range(1, n) if s[i, 4] > 4000])
    return np.clip(cv2.GaussianBlur(cv2.dilate(m.astype("f"), np.ones((9, 9), "u1")), (0, 0), 7), 0, 1) * ok * (thins(y) if thin else 1)


def beard(L, tn, mouth_y, ground):
    """where the hair of the beard is in one view: darker than the skin, round and below the mouth, in one piece with the most of it"""
    m = ((cv2.GaussianBlur(L, (0, 0), 4) < .7 * tn["L"]) & (ground > 9)).astype("u1")
    m[:max(0, int(mouth_y - 170))] = 0
    m[int(mouth_y + 300):] = 0
    m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((21, 21), "u1")), cv2.MORPH_OPEN, np.ones((11, 11), "u1"))
    n, lab, s, c = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return m > 0
    k = 1 + max(range(n - 1), key=lambda i: (lab[int(mouth_y) + 40:int(mouth_y) + 190] == i + 1).sum() - 3 * (lab[int(mouth_y) + 270:int(mouth_y) + 300] == i + 1).sum())
    return lab == k


def lips(im, line, ends, mm=.2245, least=2.):
    """the two ends of the mouth by the colour of the lips, which is redder than the skin's.  The dark line between them can turn light far before the corner;
    an end moves only where the lips go on for more than least mm.  line: the line as read; ends: its two ends (left, right in the picture) -> ends, mm each was moved"""
    q = np.array(line)
    x0, x1, y = int(q[:, 0].min()), int(q[:, 0].max()), int(np.median(q[:, 1]))
    left, top, same = max(0, x0 - 110), max(0, y - 80), (tuple(ends), [0., 0.])
    l = cv2.GaussianBlur(lab(im[top:y + 80, left:x1 + 110]), (0, 0), 1.8)
    hue = np.degrees(np.arctan2(l[..., 2], l[..., 1]))
    c, m = (x0 + x1) // 2 - left, y - top
    if m < 40 or hue.shape[0] < m + 40:
        return same
    lip = np.median(hue[m + 6:m + 20, c - 20:c + 20])
    skin_ = np.median(np.r_[hue[:12, c - 40:c + 40].ravel(), hue[-12:, c - 40:c + 40].ravel()])
    if skin_ - lip < 10:  # lips of the skin's own colour say nothing
        return same
    n, la, st, _ = cv2.connectedComponentsWithStats((hue < skin_ - .42 * (skin_ - lip)).astype("u1"))
    k = la[m + 13, c]
    if not k or st[k, 2] > 330 or st[k, 3] > 130:  # not a mouth: the colour runs on into the face
        return same
    a, b = int(st[k, 0]) + 2, int(st[k, 0] + st[k, 2]) - 3
    new = [np.array([x + left, np.flatnonzero(la[:, x] == k).mean() + top]) for x in (a, b)]
    far = [float((e[0] - o[0]) * s * mm) for o, e, s in zip(new, ends, (1, -1))]
    return tuple(o if d > least else e for o, e, d in zip(new, ends, far)), [round(d, 1) if d > least else 0. for d in far]


def corners(p, l, r, mm=.2245):
    """the corners of both eyes in a level front view.  Shade or a lash can end the white of one eye too early: the two sides then differ by more than 2 mm,
    and the side that reaches further, if it is a place a corner can have, is right for both.  -> the names that were moved"""
    mid, moved = (l[0] + r[0]) / 2, []
    for n, sign, most in (("_in", -1, 13.), ("_out", 1, 49.)):  # mm from the middle of the face: no inner corner nearer, no outer one further out
        a, b = p["l" + n], p["r" + n]
        d = [(a[0] - mid) * mm, (mid - b[0]) * mm]
        if abs(d[0] - d[1]) <= 2.:
            continue
        ok = [sign * x <= sign * most for x in d]
        keep = int(np.argmax([sign * x if o else -1e9 for x, o in zip(d, ok)])) if any(ok) else None
        if keep is None:
            continue
        if keep == 0:
            p["r" + n] = [round(2 * mid - a[0], 1), round(a[1] - l[1] + r[1], 1)]
        else:
            p["l" + n] = [round(2 * mid - b[0], 1), round(b[1] - r[1] + l[1], 1)]
        moved.append("rl"[keep] + n)
    return moved


def settle(l, u, v):
    """two eyes looked at once more, an iris' width to both sides: a pale iris beside a shaded corner of the eye can lose to that corner.
    A better pair has clearer edges, two irises of one size, that size a tenth of the distance between them, and a face more even on both sides.
    u, v: (x, y, radius, clearness) of the left and the right one in the picture -> the same two, moved only where another pair is clearly better"""
    r, tried = (v[0] - u[0]) / 10.1, []
    for e in (u, v):
        one = {}
        for k in (-1.2, -.8, -.4, 0, .4, .8, 1.2):
            q = limbus(l[..., 0], e[0] + k * r, e[1], r, .85, 1.3)
            one[tuple(np.round(q[:3]).tolist())] = q
        tried.append(sorted(one.values(), key=lambda q: -q[3])[:4])

    def good(a, b):
        d = b[0] - a[0]
        if d < 40 or abs(b[1] - a[1]) > .12 * d:
            return -1e9
        off = sum(abs(np.log(q[2] / (d / 10.1))) for q in (a, b))
        return min(a[3], b[3]) + .3 * max(a[3], b[3]) - 12 * abs(np.log(a[2] / b[2])) - 10 * off + 15 * mirror(l[..., 0], a, b)

    was = good(u, v)
    t, a, b = max(((good(a, b), a, b) for a in tried[0] for b in tried[1]), key=lambda q: q[0])
    return (a, b) if t > was + 4 else (u, v)


def front(im, half=False):
    tn = tone(im)
    h, w = im.shape[:2]
    k = 512 / w
    l = lab(cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA))
    L = cv2.GaussianBlur(l[..., 0], (0, 0), 1.2)
    H, W_ = L.shape
    ch = np.hypot(l[..., 1], l[..., 2])
    sk_ = skin(cv2.GaussianBlur(l, (0, 0), 1.2), tn).astype("f")
    near = cv2.blur(sk_, (91, 61))
    A = symmetry(L, np.arange(7, 23))
    white = cv2.blur(((L > .55 * tn['L']) & (ch < .55 * tn['rel'] * L)).astype('f'), (31, 9))
    S = A.max(0) * (near > .35) * within(sk_, 11, 'r' if half else 'lr') * (.3 + np.minimum(white * 4, 1))
    S[:int(.12 * H)] = 0
    S[int(.75 * H):] = 0
    c = []
    for _ in range(24):
        y, x = np.unravel_index(S.argmax(), S.shape)
        c.append((S[y, x], x, y, 7 + int(A[:, y, x].argmax())))
        cv2.circle(S, (int(x), int(y)), 14, 0, -1)
    full = cv2.morphologyEx(sk_, cv2.MORPH_CLOSE, np.ones((9, 9))) > 0

    def fits(
        mid, yy, d
    ):  # the cheeks under a true pair of eyes: twice as wide as the eyes are apart, and just as far to the left as to the right
        e = []
        for y in range(int(yy + .25 * d), min(H - 1, int(yy + .65 * d)), 4):
            row = full[y]
            x = int(mid)
            if not row[x]: continue
            a = x - np.flatnonzero(~row[x::-1])[:1]
            b = x + np.flatnonzero(~row[x:])[:1]
            e.append((a[0] if len(a) else 0, b[0] if len(b) else W_))
        if len(e) < 3: return 0.
        a, b = np.median(np.array(e), 0)
        return np.exp(-(((b - a) / d - 2.) / .4)**2) * np.exp(-(((a + b) / 2 - mid) / d / .16)**2)

    pairs = []
    for i in range(len(c)):
        for j in range(len(c)):
            a, b = c[i], c[j]
            d = b[1] - a[1]
            if d < 50 or d > 260 or abs(b[2] - a[2]) > (.2 if half else .12) * d: continue
            r = (a[3] + b[3]) / 2
            mid = (a[1] + b[1]) / 2
            yy = (a[2] + b[2]) / 2
            below = sk_[int(yy + .25 * d):int(yy + .9 * d),
                        max(0, int(mid - .4 * d)):int(mid + .4 * d)]
            form = np.exp(-(((d / max(r, 1)) - (8.6 if half else 10.4)) / 9.)**2) * np.exp(-(
                (mid / W_ -
                 (.36 if half else .5)) / (.16 if half else .12))**2) * (below.mean() if below.size else 0)
            form = form if half else form * (.02 + fits(mid, yy, d))
            pairs.append(((a[0] + b[0]) * form, a, b))
    if not pairs: return None
    # the best dozen are looked at closely: a dark disc of the right size with something lighter left and right of it, in both places
    LL = lab(im)[..., 0]
    pairs = sorted(pairs, key=lambda p: -p[0])[:12]
    best = (-1e9, )
    for s0, a, b in pairs:
        r1 = (b[1] - a[1]) / 10.1
        u, v = (limbus(l[..., 0], e[1], e[2], r1, .85, 1.15) for e in (a, b))
        t = min(u[3], v[3]) + .3 * max(u[3], v[3]) - 12 * abs(np.log(u[2] / v[2])) + 12 * s0 / pairs[0][0] + (0 if half else 15 * mirror(l[..., 0], u, v))
        if t > best[0]: best = (t, u, v)
    _, a, b = best
    if not half:
        a, b = settle(l, a, b)
    a, b = (0, *a[:3]), (0, *b[:3])
    d = (b[1] - a[1]) / k
    o = {}
    for n, e in (("r", a), ("l", b)):
        o[n + "_iris"] = [round(v, 1) for v in limbus(LL, e[1] / k, e[2] / k, d / 10.1, .85, 1.15)]
    o['tone'] = tn
    r = (o["r_iris"][2] + o["l_iris"][2]) / 2
    D = o["l_iris"][0] - o["r_iris"][0]
    mid = (o["l_iris"][0] + o["r_iris"][0]) / 2
    yy = (o["l_iris"][1] + o["r_iris"][1]) / 2
    o["D"], o["mid"], o["y"] = round(D, 1), round(mid, 1), round(yy, 1)
    # the line of the mouth: the darkest level ridge between .75 and 1.35 eye distances below the eyes
    G = cv2.GaussianBlur(LL, (0, 0), D * .008)
    y0, y1 = int(yy + .72 * D), int(yy + 1.40 * D)
    x0, x1 = int(mid - (.10 if half else .22) * D), int(mid + (.40 if half else .22) * D)
    s = int(D * .03)
    R = (np.roll(G, s, 0) + np.roll(G, -s, 0)) / 2 - G
    row = R[y0:y1, x0:x1].mean(1)
    o["mouth_y"] = int(y0 + row.argmax())
    return o


def half(im, r0, mouth, tn):
    """a half view turned to the picture's left; r0 = the iris of the front view in this picture's points, mouth = how far the mouth lies under the pupils there"""
    h, w = im.shape[:2]
    k = 12. / r0
    l = lab(cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA))
    L = cv2.GaussianBlur(l[..., 0], (0, 0), 1.)
    H, W_ = L.shape
    ch = np.hypot(l[..., 1], l[..., 2])
    sk = skin(cv2.GaussianBlur(l, (0, 0), 1.), tn).astype("f")
    near = cv2.blur(sk, (61, 41))
    A = symmetry(L, np.arange(8, 15))
    S = A.max(0) * (near > .3) * within(sk, 12, 'r')
    e = np.concatenate(
        [l[int(.03 * H):int(.2 * H), :6].reshape(-1, 3), l[int(.03 * H):int(.2 * H), -6:].reshape(-1, 3)])
    gr = (np.linalg.norm((l - np.median(e, 0)) * [.6, 1.6, 1.6], axis=2) < 7).astype("u1")
    n_, la, st_, _ = cv2.connectedComponentsWithStats(gr)
    gr = np.isin(la, 1 + np.flatnonzero(st_[1:, 4] > 1500)).astype("f")  # the plain ground, in large pieces
    white = cv2.blur(((L > .55 * tn['L']) & (ch < .55 * tn['rel'] * L) & (gr < .5)).astype("f"), (31, 9))
    S = S * (.3 + np.minimum(white * 4, 1)) * np.clip(1 - 3 * cv2.blur(gr, (13, 13)), 0, 1)
    S[:int(.1 * H)] = 0
    S[int(.75 * H):] = 0
    c = []  # an eye has white beside the iris
    for _ in range(26):
        y, x = np.unravel_index(S.argmax(), S.shape)
        c.append((float(S[y, x]), int(x), int(y)))
        cv2.circle(S, (int(x), int(y)), 10, 0, -1)
    G = cv2.GaussianBlur(L, (0, 0), 1.)
    R = (np.roll(G, 4, 0) + np.roll(G, -4, 0)) / 2 - G
    best = None
    LM = {}
    D0 = 275.5 / 27.4 * 12
    for i in range(26):
        for j in range(26):
            a, b = c[i], c[j]
            d = b[1] - a[1]
            if not .62 * D0 < d < .97 * D0 or abs(b[2] - a[2]) > .15 * d: continue
            yy = (a[2] + b[2]) / 2
            mm = int(yy + mouth * k)
            x0, x1 = int(a[1] + .3 * d), int(a[1] + .95 * d)
            win = R[mm - 12:mm + 13, x0:x1]
            if win.shape[0] < 25 or not win.size: continue
            row = win.mean(1)
            u, v = (LM.setdefault(q[1:], limbus(l[..., 0], q[1], q[2], 12, .85, 1.15))
                    if q[1:] not in LM else LM[q[1:]] for q in (a, b))
            t = (min(u[3], v[3]) + .3 * max(u[3], v[3]) + 3 * (a[0] + b[0]) /
                 (2 * c[0][0])) * (.4 + max(0, row.max()) / 6) * (.3 + sk[int(yy + 8):mm, x0:x1].mean())
            if best is None or t > best[0]: best = (t, a, b, mm - 12 + int(row.argmax()))
    LL = lab(im)[..., 0]
    _, a, b, m = best
    o = dict(r_iris=list(limbus(LL, a[1] / k, a[2] / k, r0 * .95, .9, 1.08)),
             l_iris=list(limbus(LL, b[1] / k, b[2] / k, r0 * .97, .9, 1.08)),
             mouth_y=m / k)
    o["D"] = o["l_iris"][0] - o["r_iris"][0]
    o["y"] = (o["l_iris"][1] + o["r_iris"][1]) / 2
    return o


def middle(im, start):
    """where the middle of each painted iris really is: the upper lid hides its top, so the dark disc's own middle lies too low and the head would stare.  A circle through the edges to the white at both sides and below.  start: {"l": [x, y, r], "r": ...}; gives the same with x, y, r mended where the edges are clear"""
    from scipy.optimize import least_squares
    L = cv2.GaussianBlur(lab(im)[..., 0].astype("f"), (0, 0), 1.6)
    out = {}
    for e in "lr":
        X, Y, R = start[e][:3]
        q = []
        for y in range(int(Y) - 6, int(Y) + 22):
            for s in (-1, 1):
                x = X + s * np.arange(R * .55, R * 1.35, .5)
                v = cv2.remap(L,
                              x.astype("f")[None], np.full((1, len(x)), y, "f"), 1)[0]
                i = int(np.gradient(v).argmax())
                if 0 < i < len(x) - 1 and v[min(i + 6, len(v) - 1)] - v[max(i - 6, 0)] > 18:
                    q.append((x[i], y, s))
        out[e] = [X, Y, R]
        q = np.array(q)
        if len(q) < 16 or min((q[:, 2] < 0).sum(), (q[:, 2] > 0).sum()) < 6: continue
        f = lambda p: np.r_[np.hypot(q[:, 0] - p[0], q[:, 1] - p[1]) - p[2], p[2] - R]
        r = least_squares(f, [X, Y, R], loss="soft_l1", f_scale=1.)
        if np.abs(f(r.x)[:-1]).mean() < .8 and abs(r.x[1] - Y) < 12: out[e] = [float(v) for v in r.x]
    return out


def home(H=None):
    """the middle of the left eyeball, metres: this head's own (eye.json), or where it lies on the net's own face"""
    f = Path(H or os.environ.get("HEAD", ".")) / "eye.json"
    return np.array(json.loads(f.read_text())["ball"] if f.exists() else [.0312, .0028, -.0107])


BALL = home()  # its radius .0119, the cornea a second ball in front


def place(im, start, cam):
    """the middle of the left eyeball and where it looks. One height for every head left the balls 3 to 5 mm too low on four of four:
    the irises could reach their painted place only by rolling up, and the lids lay on the wrong part of the ball. Depth is kept: a front picture does not show it"""
    import see as SEE
    m, R, at = middle(im, start), SEE.rot(*cam[:3]), np.array([.0312, .0028, -.0107])
    eye = R[2] / cam[6]  # the painter's eye, in the head's frame
    for _ in range(6):
        step = []
        for k, s in (("l", 1), ("r", -1)):
            B = at * [s, 1, 1]
            q = R @ (B + .01036 * (eye - B) / np.linalg.norm(eye - B))
            px = cam[3] * q[:2] * [1, -1] / (1 - q[2] * cam[6]) + cam[4:6]
            step.append(((np.array(m[k][:2]) - px) / cam[3] * [1, -1]) @ R[:2] * [s, 1, 0])
        at = at + np.clip(np.mean(step, 0), -.004, .004)
    return np.clip(at, [.0275, -.004, -.0107], [.0355, .012, -.0107]), (lambda g: g / np.linalg.norm(g))(eye * [0, 1, 1] - at)


def ball(co):  # how far the eye's surface lies from its middle, by the cosine to where it looks
    zc, rc, co = .00545, .0078, np.asarray(co, "d")
    b = co * zc
    return np.maximum(np.where(co > 0, b + np.sqrt(np.maximum(b * b - zc * zc + rc * rc, 0)), 0), .0119)


def gaze(im, start, cam):
    """where the eyes look so that the irises stand in the head where they are painted; also how much higher their middle lies than that of their dark part, in picture points"""
    import see as SEE
    m = middle(im, start)
    dy = float(np.mean([m[k][1] - start[k][1] for k in "lr"]))
    f = Path(os.environ.get("HEAD", ".")) / "eye.json"
    if f.exists():
        return np.array(json.loads(f.read_text())["gaze"]), -dy
    to = np.array(start["l"][:2]) + [0, dy]
    a = np.linspace(-.24, .24, 97)
    g = np.stack(np.meshgrid(a, a, indexing="ij"), -1).reshape(-1, 2)
    g = np.c_[g, np.ones(len(g))]
    g /= np.linalg.norm(g, axis=1, keepdims=True)
    q = (BALL + g * .01036) @ SEE.rot(*cam[:3]).T
    p = cam[3] * q[:, :2] * [1, -1] / (1 - q[:, 2:] * cam[6]) + cam[4:6]
    return g[np.linalg.norm(p - to, axis=1).argmin()], -dy


if __name__ == "__main__" and sys.argv[1:] == ["place"]:
    H = Path(os.environ["HEAD"])
    at, to = place(cv2.cvtColor(pics.imread(str(H / "views/front.png")), cv2.COLOR_BGR2RGB), json.loads((H / "start.json").read_text())["front"], json.loads((H / "cams.json").read_text())["front"])
    (H / "eye.json").write_text(json.dumps(dict(ball=at.round(6).tolist(), gaze=to.round(6).tolist())))
    print("the eyeball's middle, mm from the head's:", (at * 1e3).round(2).tolist(), "it looks up by", round(float(np.degrees(np.arcsin(to[1]))), 1), "degrees")
elif __name__ == "__main__":
    out = []
    for p in sys.argv[2:]:
        im = cv2.cvtColor(pics.imread(p), cv2.COLOR_BGR2RGB)
        o = front(im)
        print(Path(p).name, im.shape[1::-1], o)
        q = im.copy()
        if o:
            for n in ("r_iris", "l_iris"):
                x, y, r, _ = o[n]
                cv2.circle(q, (round(x * 8), round(y * 8)), round(r * 8), (0, 255, 0), 2, cv2.LINE_AA, 3)
            cv2.line(q, (int(o["mid"] - .4 * o["D"]), o["mouth_y"]),
                     (int(o["mid"] + .4 * o["D"]), o["mouth_y"]), (0, 255, 0), 2)
        out.append(cv2.resize(q, (300, int(300 * q.shape[0] / q.shape[1])))[:450])
    m = max(a.shape[0] for a in out)
    pics.imwrite(
        sys.argv[1],
        cv2.cvtColor(np.hstack([cv2.copyMakeBorder(a, 0, m - a.shape[0], 0, 4, 0) for a in out]),
                     cv2.COLOR_RGB2BGR))
