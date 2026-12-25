"""brings a character's three portraits into one frame, so that every later number means the same: pupils 275.5 points apart in the front view (= .2245 mm a point), pupils' line at y 595, canvas 1024 x 1536.
    prep.py CHARACTER front.png half.png side.png [pupils in mm, 62]   -> CHARACTER/views/{front,half,side}.png, start.json
The three must be of one scale (the picture order says so); what is left of it the cameras take."""
import sys, json, numpy as np, cv2
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pics
import eyes

W, H_ = 1024, 1536


def ground(im, lab):  # how far every point is from the plain ground
    h, w = im.shape[:2]
    b = np.concatenate([
        lab[int(.02 * h):int(.20 * h), :int(.05 * w)].reshape(-1, 3), lab[int(.02 * h):int(.20 * h),
                                                                          -int(.05 * w):].reshape(-1, 3)
    ])
    return cv2.GaussianBlur(
        np.linalg.norm((lab - np.median(b, 0)) * [.6, 1.6, 1.6], axis=2).astype("f"), (0, 0), 1.2)


def skin_(lab, tn):
    return eyes.skin(cv2.GaussianBlur(lab, (0, 0), 2), tn)


def tone(
    im, x, y, k
):  # the skin's colour in a box of the face (x, y: from, to in points of the frame; k points a pixel), shine and dark left out
    y0, y1, x0, x1 = (int(max(0, v / k)) for v in (*y, *x))
    q = cv2.cvtColor((im[y0:y1, x0:x1] / 255.).astype("f"), cv2.COLOR_RGB2LAB).reshape(-1, 3)
    q = q[(q[:, 1] > 5) & (q[:, 2] > 8) & (q[:, 0] > 35)]
    if len(q) < 500: return None
    return np.median(q[q[:, 0] <= np.percentile(q[:, 0], 85)], 0)


def nose(im,
         k):  # the nose's tip of a profile by the plain ground alone, before anything is known of the skin
    on = cv2.morphologyEx((ground(im, eyes.lab(im)) > 9).astype("u1"), cv2.MORPH_OPEN,
                          np.ones((int(24 / k) | 1, ) * 2, "u1"))
    h = len(on)
    y0, y1 = int(.2 * h), int(.66 * h)
    e = np.where(on[y0:y1].any(1), on[y0:y1].argmax(1), 1e9)
    return float(e.min()) * k, float(y0 + np.flatnonzero(e <= e.min() + 2).mean()) * k


def alike(
    im,
    c,
    want,
    name,
    most=.15
):  # the reader knows skin by the FRONT's colour. A half or side view painted in another light gets the front's; what is within 15 % stays as it is, point for point
    if c is None or want is None or np.abs(c / want - 1).max() <= most: return im
    L = cv2.cvtColor((im / 255.).astype("f"), cv2.COLOR_RGB2LAB)
    w = np.clip(np.hypot(L[..., 1], L[..., 2]) / 12, 0, 1)[..., None]
    L *= want / c * w + 1 - w
    L[..., 0] = np.clip(L[..., 0], 0, 100)
    print(name, "skin was",
          c.round(1).tolist(), "the front's is",
          want.round(1).tolist(), ": matched")
    return np.clip(cv2.cvtColor(L.astype("f"), cv2.COLOR_LAB2RGB) * 255 + .5, 0, 255).astype("u1")


def main(d, f, ha, si, pupils=62.):
    d = Path(d)
    (d / "views").mkdir(parents=True, exist_ok=True)
    rd = lambda p: cv2.cvtColor(pics.imread(str(p)), cv2.COLOR_BGR2RGB)
    A, B, C = map(rd, (f, ha, si))
    o = eyes.front(A)
    k = 275.5 / o["D"]
    at = lambda im, x, y, dx, dy: tone(im, (x + dx[0], x + dx[1]), (y + dy[0], y + dy[1]), k)
    want = at(A, o["mid"] * k, o["y"] * k, (-170, 170), (40, 330))
    st = dict(pupils=float(pupils), scale=k, tone=o['tone'])

    def put(im, k, x, y, X, Y, name):
        M = np.float32([[k, 0, X - k * x], [0, k, Y - k * y]])
        pics.imwrite(
            str(d / f"views/{name}.png"),
            cv2.cvtColor(
                cv2.warpAffine(im,
                               M, (W, H_),
                               flags=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_REPLICATE), cv2.COLOR_RGB2BGR))
        return M.tolist()

    st["front"] = dict(M=put(A, k, o["mid"], o["y"], 516, 595.5, "front"),
                       r=[516 - 137.75, 595.5, o["r_iris"][2] * k],
                       l=[516 + 137.75, 595.5, o["l_iris"][2] * k],
                       mouth_y=595.5 + (o["mouth_y"] - o["y"]) * k)
    q = eyes.half(B, (o['r_iris'][2] + o['l_iris'][2]) / 2, o['mouth_y'] - o['y'], o['tone'])
    print('half', {
        a: np.round(b, 1).tolist()
        for a, b in q.items()
    })
    B = alike(B, at(B, q["l_iris"][0] * k, q["y"] * k, (-200, 130), (40, 330)), want, "half")
    st["half"] = dict(M=put(B, k, q["l_iris"][0], q["y"], 467.5, 596, "half"),
                      l=[467.5, 596 + (q["l_iris"][1] - q["y"]) * k],
                      r=[467.5 - q["D"] * k, 596 + (q["r_iris"][1] - q["y"]) * k],
                      mouth_y=596 + (q["mouth_y"] - q["y"]) * k)
    C = alike(C, at(C, *nose(C, k), (40, 330), (-110, 180)), want, "side")
    p = profile(C, k, o['tone'])
    print('side', p)
    st["side"] = dict(M=put(C, k, p["tip"][0], p["eye_y"], 77, 594.5, "side"),
                      tip=[77, 594.5 + (p["tip"][1] - p["eye_y"]) * k],
                      cornea=[77 + (p["cornea"] - p["tip"][0]) * k, 594.5])
    st["yaw"] = float(np.degrees(np.arccos(np.clip(q["D"] * k / 275.5, .4, .98))))
    F_ = cv2.cvtColor(pics.imread(str(d / "views/front.png")), cv2.COLOR_BGR2RGB)
    st["beard"] = eyes.bearded(eyes.lab(F_)[..., 0], st["tone"], st["front"]["mouth_y"], 516)
    (d / "start.json").write_text(json.dumps(st))
    print({
        v: st[v] if not isinstance(st[v], dict) else {
            a: (np.round(b, 1).tolist() if a != "M" else "")
            for a, b in st[v].items()
        }
        for v in st
    })


def profile(im, k, tn):
    """nose's tip and height of the eye in a profile that looks to the left"""
    L_ = eyes.lab(im)
    far = ground(im, L_)
    h, w = far.shape
    sk = skin_(L_, tn)
    on = far > 9
    e = np.full(h, w)
    s = int(12 / k)
    for y in range(h):
        x = np.flatnonzero(on[y])
        if len(x) and x[0] + s < w and on[y, x[0]:x[0] + s].mean() > .9 and sk[y, x[0] + s // 3:x[0] +
                                                                               s].mean() > .6:
            e[y] = x[0]
    y0, y1 = int(.2 * h), int(.72 * h)
    y = y0 + int(e[y0:y1].argmin())
    tip = (float(e[y]), float(y))
    # the eye stands 100 to 175 points over the tip and 130 to 215 behind it: the strongest dark left-facing arc beside white
    G = cv2.GaussianBlur(L_[..., 0], (0, 0), 2 / k)
    ya, yb = int(y - 185 / k), int(y - 95 / k)
    xa, xb = int(tip[0] + 125 / k), int(tip[0] + 235 / k)
    box = G[ya:yb, xa:xb]
    r = 27 / k
    best = (-1e9, )
    for cy in range(ya, yb, max(1, int(2 / k))):
        for cx in range(xa, xb, max(1, int(2 / k))):
            a = G[cy - int(.35 * r):cy + int(.35 * r) + 1, cx:cx + int(.45 * r) + 1].mean()
            b = G[cy - int(.3 * r):cy + int(.3 * r) + 1, cx + int(.75 * r):cx + int(1.35 * r) + 1].mean()
            c = G[cy - int(1.8 * r):cy - int(1.4 * r), cx:cx + int(r)].mean()
            t = (b - a) + .3 * (c - a)
            if t > best[0]: best = (float(t), cx, cy)
    return dict(tip=tip, cornea=float(best[1]), eye_y=float(best[2]))


if __name__ == "__main__": main(*sys.argv[1:5], *map(float, sys.argv[5:6]))
