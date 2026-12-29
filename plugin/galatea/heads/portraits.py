"""looks at the three portraits before anything is built: cuts wide pictures to the face, and says in one sentence which picture is wrong and why.
    portraits.py FOLDER front.png half.png side.png       -> FOLDER/in/{front,half,side}.png and FOLDER/in/said.json
Leaves with 2 when a picture has to be made again (the lines that begin with "PICTURE"), lines that begin with "NOTE" are only told."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eyes

LEAST, GOOD = 120, 190  # how many pixels the pupils of the front picture must be, and should be, apart
VIEWS = ("front", "half", "side")


class Wrong(ValueError):
    """a picture that has to be made again; the text is for the person"""


def load(path, name):
    try:
        data = np.fromfile(str(path), "u1")
    except OSError:
        raise Wrong(f"the {name} picture is not there: {path}")
    im = cv2.imdecode(data, cv2.IMREAD_COLOR) if len(data) else None
    if im is None:
        raise Wrong(f"the {name} picture cannot be opened as a picture: {path}")
    clear = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if clear.ndim == 3 and clear.shape[2] == 4 and clear.shape[:2] == im.shape[:2] and clear[..., 3].min() < 250:
        a = clear[..., 3:].astype("f") / np.iinfo(clear.dtype).max
        im = (im * a + 235 * (1 - a) + .5).astype("u1")  # a cut-out gets the plain light ground the reader expects
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def small(im, w=320):
    return cv2.resize(im, (w, max(1, round(im.shape[0] * w / im.shape[1]))), interpolation=cv2.INTER_AREA)


def subject(im):
    """what is not the plain ground (the commonest colour along the upper edges), and how much of those edges has it"""
    l = eyes.lab(im)
    h, w = l.shape[:2]
    e = max(2, w // 40)
    b = np.concatenate([l[:e].reshape(-1, 3), l[:int(.5 * h), :e].reshape(-1, 3), l[:int(.5 * h), -e:].reshape(-1, 3)])
    key, n = np.unique(np.round(b / [6, 6, 6]).astype(int), axis=0, return_counts=True)
    c = key[n.argmax()] * 6.
    for _ in range(3):
        c = np.median(b[np.linalg.norm((b - c) * [.6, 1.6, 1.6], axis=1) < 9], 0)
    far = np.linalg.norm((l - c) * [.6, 1.6, 1.6], axis=2)
    plain = float((np.linalg.norm((b - c) * [.6, 1.6, 1.6], axis=1) < 9).mean())
    return cv2.morphologyEx((far > 9).astype("u1"), cv2.MORPH_OPEN, np.ones((3, 3), "u1")), plain


def finder(name):
    c = cv2.CascadeClassifier(str(Path(cv2.data.haarcascades) / f"haarcascade_{name}.xml"))
    return lambda im: [tuple(map(float, b)) for b in c.detectMultiScale(im, 1.08, 4, minSize=(50, 50))]


FACE, PROFILE = finder("frontalface_alt2"), finder("profileface")


def grey(im, w=700):
    return cv2.cvtColor(small(im, w), cv2.COLOR_RGB2GRAY)


def face(im):
    """the largest face that looks at the camera: x of its middle, y of its middle, its width, in the picture's own pixels"""
    for w in (700, 1400):  # a small face in a wide picture needs the second look
        o = FACE(grey(im, min(w, im.shape[1])))
        if o:
            x, y, s, _ = (v * im.shape[1] / min(w, im.shape[1]) for v in max(o, key=lambda b: b[2]))
            return x + s / 2, y + s / 2, s
    return None


def find(im):
    """eyes.front, but a picture without eyes gives None and no fault"""
    try:
        return eyes.front(im)
    except (cv2.error, ValueError, IndexError, ZeroDivisionError):
        return None


def crop(im, x, y, s):
    """a square of side s with its middle at x and its top at y; what lies outside goes on as the edge does"""
    s = int(round(s))
    M = np.float32([[1, 0, -(x - s / 2)], [0, 1, -y]])
    return cv2.warpAffine(im, M, (s, s), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def front(im):
    """the picture, cut to the face where that is needed, the eyes in it, and whether it was cut"""
    box = face(im)
    if not box:
        return im, None, False
    x, y, s = box
    h, w = im.shape[:2]

    def look(im, x, y):
        o = find(im)
        # the eyes must lie where that face has them: two fifths of its width apart, a little over its middle, round and clear
        ok = o and .31 < o["D"] / s < .50 and abs(o["mid"] - x) < .12 * s and -.24 < (o["y"] - y) / s < .02 and min(o["r_iris"][3], o["l_iris"][3]) > 6
        return o if ok else None

    if not (s < .42 * w or abs(x / w - .5) > .1):
        o = look(im, x, y)
        if o:
            return im, o, False
    # cut to the face: a small face needs it, and with less hair and shirt in the picture nothing else is taken for an eye
    im = crop(im, x, y - .95 * s, 2.1 * s)
    o = look(im, 1.05 * s, .95 * s)
    return im, o, True


def alike(im, o):
    """how much the left half of the face is the mirror of the right one: .5 and more = it looks at the camera"""
    k = 64 / o["D"]
    g = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype("f")
    q = cv2.warpAffine(g, np.float32([[k, 0, 64 - o["mid"] * k], [0, k, 30 - o["y"] * k]]), (129, 120), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
    q = cv2.GaussianBlur(q, (0, 0), 2.5)
    q -= cv2.GaussianBlur(q, (0, 0), 14)
    return float(np.corrcoef(q.ravel(), q[:, ::-1].ravel())[0, 1])


def looks_left(im):
    """does the head look to the left edge?  1 = yes, -1 = no, to the right, 0 = cannot be told"""
    g = grey(im)
    a, b = (max([v[2] for v in PROFILE(q)], default=0) for q in (g, g[:, ::-1].copy()))
    if max(a, b) > 1.3 * min(a, b):
        return 1 if a > b else -1
    # a full profile may be missed: there the face's edge falls steeply and far out at the nose, the back of the head is round
    on, _ = subject(small(im))
    rows = on[int(.2 * len(on)):int(.6 * len(on))]
    if rows.sum() < 400:
        return 0
    first, last = rows.argmax(1), rows.shape[1] - 1 - rows[:, ::-1].argmax(1)
    rough = [np.abs(np.diff(e[rows.any(1)].astype("f"), 2)).mean() for e in (first, last)]
    return 0 if max(rough) < 1.2 * min(rough) else 1 if rough[0] > rough[1] else -1


def check(paths):
    said, bad, P = [], [], {}
    for n, p in zip(VIEWS, paths):
        try:
            P[n] = load(p, n)
        except Wrong as e:
            bad.append(str(e))
    if bad:
        return None, said, bad
    for n, im in P.items():
        if subject(small(im))[1] < .4:
            bad.append(f"the {n} picture has no plain ground: beside the head there must be one even, light colour and nothing else.")
    for n in ("half", "side"):
        if looks_left(P[n]) < 0:
            P[n] = P[n][:, ::-1].copy()
            said.append(f"the {n} picture looked to the right and was mirrored, so a mole or a scar on it now sits on the other cheek.")
    f, o, cut = front(P["front"])
    if not o:
        bad.append("in the front picture two open eyes were not found. The face must look straight at the camera, level, both eyes open and free of hair, glasses and shadow, "
                   "and fill a good third of the picture's width.")
        return P, said, bad
    if cut:
        said.append(f"the front picture was cut to the face ({f.shape[1]} pixels wide now).")
        P["front"] = f
    if o["D"] < LEAST:
        bad.append(f"the front picture is too small: the pupils are {o['D']:.0f} pixels apart, at least {LEAST} are needed and {GOOD} or more are good. "
                   "Make it again at a higher resolution, or closer; enlarging this one does not help.")
        return P, said, bad
    if o["D"] < GOOD:
        said.append(f"the pupils of the front picture are only {o['D']:.0f} pixels apart; the skin will be softer than it could be ({GOOD} or more are good).")
    h, e, _ = front(P["half"])
    if e and alike(h, e) > .5:
        bad.append("the half picture looks straight at the camera; the head must be turned about 30 to 40 degrees to the picture's left.")
        return P, said, bad
    r0, down = (o["r_iris"][2] + o["l_iris"][2]) / 2, o["mouth_y"] - o["y"]
    try:
        q = eyes.half(P["half"], r0, down, o["tone"])
    except Exception:
        q = None
    if q is None or min(q["r_iris"][3], q["l_iris"][3]) < 5:
        bad.append("in the half picture two open eyes of the same size as in the front picture were not found. The head must be turned about 30 to 40 degrees, both eyes still to be seen, "
                   "in the same scale as the front.")
        return P, said, bad
    turn = q["D"] / o["D"]
    if not .70 < turn < .95:
        bad.append(f"the head in the half picture is turned too {'little' if turn >= .95 else 'far'} (about {np.degrees(np.arccos(min(turn, 1))):.0f} degrees); 30 to 40 degrees are right.")
    size = (q["mouth_y"] - q["y"]) / down
    if abs(np.log(size)) > .12:
        bad.append(f"the half picture is not in the scale of the front one: from the eyes to the mouth it is {100 * size:.0f} % of the front's. All three pictures must show the head in one size.")
    return P, said, bad


def main(folder, *paths):
    H = Path(folder)
    P, said, bad = check(paths)
    (H / "in").mkdir(parents=True, exist_ok=True)
    if P and not bad:
        for n, im in P.items():
            cv2.imencode(".png", cv2.cvtColor(im, cv2.COLOR_RGB2BGR))[1].tofile(str(H / "in" / (n + ".png")))
    (H / "in/said.json").write_text(json.dumps(dict(notes=said, wrong=bad), indent=1) + "\n", encoding="utf8")
    for t in said:
        print("NOTE", t)
    for t in bad:
        print("PICTURE", t)
    return 2 if bad else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:5]))
