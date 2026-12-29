"""the eye's picture from the front portrait: her iris unwrapped from both eyes (what the lid covers comes from the other half), glints out, the white of the eye with its shade towards the corners.   HEAD=folder iris.py -> eye.png (512; middle = pupil, distance from the middle = angle from the line of sight)"""
import os, json, numpy as np, cv2
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pics

H = Path(os.environ["HEAD"])
N = 512
im = cv2.cvtColor(pics.imread(str(H / "views/front.png")), cv2.COLOR_BGR2RGB)
import eyes

st = eyes.middle(im, json.loads((H / "start.json").read_text())["front"])  # the lid hides the top: the dark part's own middle lies too low
J = json.loads((H / "marks.json").read_text())["front"]
ss = lambda x: (lambda t: t * t * (3 - 2 * t))(np.clip(x, 0, 1))
lab = cv2.cvtColor(im.astype("f") / 255, cv2.COLOR_RGB2LAB)
nr, na = 64, 360
r = np.linspace(.0, 1.12, nr)
a = np.radians(np.arange(na))
A, R = np.meshgrid(a, r)
P, M = [], []
for k, s in (("l", 1), ("r", -1)):
    x, y, q = st[k]
    X, Y = (x + s * R * q * np.cos(A)).astype("f"), (y - R * q * np.sin(A)).astype("f")
    p = cv2.remap(lab, X, Y, 1)
    L = J["lines"] if "lines" in J else J
    up, lo = np.array(L[k + "_up"]), np.array(L[k + "_low"])
    o = np.argsort(up[:, 0])
    o2 = np.argsort(lo[:, 0])
    top = np.interp(X, up[o, 0], up[o, 1])
    bot = np.interp(X, lo[o2, 0], lo[o2, 1])
    m = (Y > top + 8) & (Y < bot - 3)
    glint = (p[..., 0] > 58) & (R < .8)
    m &= cv2.dilate(glint.astype("u1"), np.ones((9, 25), "u1")) == 0
    m3 = np.concatenate([m, m, m], 1).astype("u1")
    m3[0] = m3[-1] = 1
    soft = ss(cv2.distanceTransform(m3, cv2.DIST_L2, 3)[:, na:2 * na] / 9) + 1e-3
    P.append(p)
    M.append(m * soft.astype("f"))
    print(k, "seen", round(float(M[-1].mean()), 2))
P, M = np.stack(P), np.stack(M)
low = (np.arange(na) > 200) & (np.arange(na) < 340)
prof = (P[:, :, low, 0] * M[:, :, low]).sum((0, 2)) / np.maximum(M[:, :, low].sum((0, 2)), 1e-6)
for i in range(len(P)):
    b_ = slice(20, 50)
    u = lambda v: np.convolve(np.r_[v, v, v], np.hanning(41), "same")[na:2 * na]
    g_ = (u((M[i, b_] * prof[b_, None]).sum(0)) + 5) / (u((M[i, b_] * P[i, b_, :, 0]).sum(0)) + 5)
    P[i, ..., 0] *= np.clip(
        g_, .6, 1.9
    )[None]  # the lid's shade on it goes, each eye by itself and before they are mixed: the game has its own
fl = (-np.arange(na)) % na
hf = (180 - np.arange(na)) % na
P = np.concatenate([P, P[:, :, fl], P[:, :, hf]])
M = np.concatenate([M, M[:, :, fl] * .22, M[:, :, hf] * .30])
w = M.sum(0)
I = (P * M[..., None]).sum(0) / np.maximum(w, 1e-6)[..., None]
ring = (I * w[..., None]).sum(1) / np.maximum(w.sum(1), 1e-6)[:, None]
t = np.clip(w / .02, 0, 1)[..., None]
I = I * t + ring[:, None] * (1 - t)
pup = np.interp(np.arange(nr), np.arange(nr), ring[:, 0])
print("iris from the pupil outwards, lightness", pup[::8].round(0), "colour", ring[24:52:7].round(0).tolist())
y, x = np.mgrid[:N, :N]
dx, dy = (x + .5) / N * 2 - 1, 1 - (y + .5) / N * 2
rr = np.hypot(dx, dy)
an = (np.degrees(np.arctan2(dy, dx)) % 360).astype("f")
T_ = rr / .60  # .60 of the half width = the edge of the iris (29.5 degrees)
wrap = np.concatenate([I, I[:, :1]], 1).astype("f")
pic = cv2.remap(wrap, an, (np.clip(T_, 0, 1.12) / 1.12 * (nr - 1)).astype("f"), cv2.INTER_CUBIC)
rng = np.random.default_rng(3)
f = cv2.GaussianBlur(np.tile(rng.standard_normal((1, 720)), (3, 1)).astype("f"), (0, 0), 1.3)[1]
f /= f.std()
fib = np.interp(an,
                np.arange(720) / 2, f)
pic[..., 0] += fib * 2.2 * ss((T_ - .42) / .1) * ss((.93 - T_) / .1)
pic[..., 0] *= 1 - .45 * np.exp(-((T_ - .97) / .055)**2)
rr_ = np.linspace(.12, .60, 49)
q_ = []
for k in 'lr':
    x_, y_0, r_ = st[k]
    a_ = np.radians(np.arange(200, 341, 3))
    q_.append([
        np.median(
            cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)[(y_0 - t_ * r_ * np.sin(a_)).round().astype(int),
                                                 (x_ + t_ * r_ * np.cos(a_)).round().astype(int)])
        for t_ in rr_
    ])
q_ = np.convolve(np.mean(q_, 0), np.ones(5) / 5, 'valid')
d_ = np.diff(q_)
pr = float(np.clip(rr_[2:-2][d_.argmax()] + .02, .24, .42)) if d_.max() > .8 else .34
print('pupil', round(pr, 2), 'of the iris')
pic[..., 0] = pic[..., 0] * ss((T_ - pr + .03) / .06) + 3 * (1 - ss((T_ - pr + .03) / .06))
pic[..., 1:] *= ss((T_ - pr + .05) / .08)[..., None]
white = np.zeros((N, N, 3), "f")
white[..., 0] = 72 - 8 * ss((rr - .7) / .3)
white[..., 1] = 2.5 + 5 * ss((rr - .72) / .25)
white[..., 2] = 5
e = ss((T_ - .955) / .10)[..., None]
out = cv2.cvtColor((pic * (1 - e) + white * e).astype("f"), cv2.COLOR_LAB2RGB)
pics.imwrite(str(H / "eye.png"),
            cv2.cvtColor((np.clip(out, 0, 1) * 255).round().astype("u1"), cv2.COLOR_RGB2BGR))
