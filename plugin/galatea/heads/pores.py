"""a small picture of pores that repeats without an edge: rg = the way the skin faces, b = depth (white = level).   python pores.py OUT.png     30 mm = 1024 points"""
import sys, numpy as np, cv2
from scipy.spatial import cKDTree
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pics

N, MM = 1024, 30.
g = np.random.default_rng(11)
y, x = np.mgrid[:N, :N] * MM / N
P = np.zeros((0, 2))  # pores at .75 to 1.5 mm from each other, on a sheet that closes on itself
for _ in range(9000):
    q = g.uniform(0, MM, 2)
    if len(P) == 0 or np.hypot(*((np.abs(P - q) + MM / 2) % MM -
                                 MM / 2).T if False else np.minimum(np.abs(P - q), MM -
                                                                    np.abs(P - q)).T).min() > g.uniform(
                                                                        .72, 1.25):
        P = np.r_[P, q[None]]
t = cKDTree(P, boxsize=MM)
Q = np.c_[x.ravel(), y.ravel()]
d, i = t.query(Q, 3)
r = g.uniform(.11, .24, len(P))[i[:, 0]]
dep = g.uniform(.35, 1, len(P))[i[:, 0]]
pit = -dep * np.exp(-(d[:, 0] / r)**2)
C = g.uniform(0, MM, (3200, 2))
c, _ = cKDTree(C, boxsize=MM).query(Q, 2)
line = -.22 * np.exp(-((c[:, 1] - c[:, 0]) / .07)**2)  # the fine net of lines between them
h = (pit + line).reshape(N, N)
w = lambda s: np.fft.ifft2(
    np.fft.fft2(g.standard_normal(
        (N, N))) * np.exp(-(np.hypot(np.fft.fftfreq(N)[None],
                                     np.fft.fftfreq(N)[:, None]) * s)**2)).real
n1 = w(26)
h = h + .10 * n1 / n1.std()
px = MM / N
hx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) / 2 / px * .055
hy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) / 2 / px * .055
n = np.dstack([-hx, hy, np.ones_like(h)])
n /= np.linalg.norm(n, axis=2, keepdims=True)
b = np.clip(1 + pit.reshape(N, N) * .8 + line.reshape(N, N) * .5, 0, 1)
im = np.dstack([n[..., 0] * .5 + .5, n[..., 1] * .5 + .5, b])
pics.imwrite(sys.argv[1], (im[..., ::-1] * 255).round().astype("u1"))
print(len(P), "pores, steepest",
      np.degrees(np.arccos(n[..., 2].min())).round(1), "nine tenths",
      np.degrees(np.arccos(np.percentile(n[..., 2], 10))).round(1))
