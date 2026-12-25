"""gold hoops through the lobes of the ears, written into head.npz as part "gold" (her left one; the right one is its mirror).
    HEAD=folder hoops.py      character.json "hoops": {"wide": 47.5, "thick": 3.3, "turn": 20, "colour": [..]}   wide over all and thick in mm; turn: the front edge outwards, degrees"""
import os, json, numpy as np
from pathlib import Path

H = Path(os.environ["HEAD"])
z = dict(np.load(H / "head.npz"))
C = json.loads((H / "character.json").read_text(encoding="utf8")).get("hoops", {})
P = z["P"].astype("d")
ear = P[(P[:, 0] > .066) & (P[:, 1] < -.030) & (P[:, 1] > -.075) & (P[:, 2] < -.05) & (P[:, 2] > -.13)]
low = ear[ear[:, 1] < ear[:, 1].min() + .0015].mean(0)
y = low[1] + .0048
near = ear[(np.abs(ear[:, 1] - y) < .0012)]
mid = near[:, 2].min() * .5 + near[:, 2].max() * .5
near = near[np.abs(near[:, 2] - mid) < .0025]
hole = np.array([(near[:, 0].min() + near[:, 0].max()) / 2, y, mid])
r = C.get("thick", 3.3) * .5e-3
R = C.get("wide", 47.5) * .5e-3 - r
a = np.radians(C.get("turn", 20))
h = np.array([np.sin(a), 0, np.cos(a)])
up = np.array([0, 1., 0])
n = np.cross(h, up)
c = hole - up * (R - r * .3)
m1, m2 = 128, 18
s, t = np.meshgrid(np.arange(m1) / m1 * 2 * np.pi, np.arange(m2) / m2 * 2 * np.pi, indexing="ij")
d = np.sin(s)[..., None] * h + np.cos(s)[..., None] * up
V = c + d * (R + r * np.cos(t))[..., None] + n * (r * np.sin(t))[..., None]
N = d * np.cos(t)[..., None] + n * np.sin(t)[..., None]
i = np.arange(m1 * m2).reshape(m1, m2)
j, k = np.roll(i, -1, 0), np.roll(i, -1, 1)
l = np.roll(j, -1, 1)
F = np.r_[np.c_[i.ravel(), j.ravel(), l.ravel()], np.c_[i.ravel(), l.ravel(), k.ravel()]]
V, N = V.reshape(-1, 3), N.reshape(-1, 3)
q = V[F]
if (np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]) * N[F[:, 0]]).sum() < 0: F = F[:, ::-1]
z["v_gold"], z["f_gold"] = V, F
np.savez(H / "head.npz", **z)
D = np.linalg.norm(P[None, ::7] - V[::11, None], axis=2).min(1)
print("lobe ends at", (low * 1e3).round(1), "hole", (hole * 1e3).round(1), "thickness there mm",
      round(float(np.ptp(near[:, 0]) * 1e3), 1), "| triangles", 2 * len(F))
