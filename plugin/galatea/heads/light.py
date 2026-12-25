"""judge the soft parts by light: the painting's own light is read on brow, nose, chin and forehead only, then the head is lit with it; what is left over on the cheeks is shape, not light.
    light.py HEAD.npz CAMS.json OUT.jpg   (left painting, middle head in the painting's light, right the difference: blue = head too dark there, red = too bright)"""
import os, sys, json, numpy as np, cv2
from pathlib import Path

HERE = Path(__file__).resolve().parent
H = Path(os.environ["HEAD"])
sys.path.insert(0, str(HERE))
import see as SEE, eyes

TONE = json.loads((H / 'start.json').read_text())['tone']
from PIL import Image

cv2.setNumThreads(2)
sh9 = lambda n: np.c_[np.ones(len(n)), n, n[:, 0] * n[:, 1], n[:, 0] * n[:, 2], n[:, 1] * n[:, 2], n[:, 0]**2
                      - n[:, 1]**2, 3 * n[:, 2]**2 - 1]


def maps(c, P, F, w, h):  # normals (camera frame), world points and what is seen, per pixel
    R = SEE.rot(*c[:3])
    q = P @ R.T
    k = 1 / (1 - q[:, 2] * c[6])
    s = np.c_[c[3] * q[:, 0] * k + c[4], -c[3] * q[:, 1] * k + c[5]]
    n = SEE.normals(P, F) @ R.T
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    f = F
    a, b, d = s[f[:, 0]], s[f[:, 1]], s[f[:, 2]]
    ar = (b[:, 0] - a[:, 0]) * (d[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (d[:, 0] - a[:, 0])
    keep = ar < 0
    f = f[keep]
    cen = s[f].mean(1)
    z = q[f, 2].mean(1)
    Z = np.full((h, w), -9.)
    I = np.full((h, w), -1)
    o = np.argsort(z)
    ix = np.round(cen).astype(int)
    g = (ix[:, 0] >= 0) & (ix[:, 0] < w) & (ix[:, 1] >= 0) & (ix[:, 1] < h)
    o = o[g[o]]
    I[ix[o, 1], ix[o, 0]] = o
    Z[ix[o, 1], ix[o, 0]] = z[o]
    for _ in range(
            4):  # holes between the middles of triangles are filled from their nearest neighbours in front
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            Zs = np.roll(Z, (dy, dx), (0, 1))
            Is = np.roll(I, (dy, dx), (0, 1))
            m = (I < 0) & (Is >= 0)
            I[m] = Is[m]
            Z[m] = Zs[m]
    ok = I >= 0
    N = np.zeros((h, w, 3))
    W = np.zeros((h, w, 3))
    N[ok] = n[f[I[ok]]].mean(1)
    W[ok] = P[f[I[ok]]].mean(1)
    return N, W, ok


def region(W):  # her cheeks, by place on the head
    x, y, z = np.abs(W[..., 0]), W[..., 1], W[..., 2]
    return (x > .024) & (x < .066) & (y < -.022) & (y > -.088) & (z > -.075)


def painted(v):
    im = np.array(Image.open(H / f"views/{v}.png").convert("RGB"))
    r = cv2.medianBlur(im[..., 0], 21).astype("f") / 255
    lab = cv2.cvtColor(im.astype("f") / 255, cv2.COLOR_RGB2LAB)
    l2 = cv2.GaussianBlur(lab, (0, 0), 2)
    ch = np.hypot(l2[..., 1], l2[..., 2])
    ok = eyes.skin(l2, TONE)
    hair = cv2.morphologyEx((~eyes.skin(l2, TONE, 1.1)).astype("u1"), cv2.MORPH_OPEN, np.ones((15, 15)))
    return im, r**2.2, ok & (cv2.dilate(hair, np.ones((25, 25))) == 0)


if __name__ == "__main__":
    z = np.load(H / sys.argv[1])
    P, F = z["P"], z["F"]
    cams = json.loads((H / sys.argv[2]).read_text())
    rows = []
    for v in ("front", "half", "side"):
        im, r, skin = painted(v)
        h, w = r.shape
        N, W, ok = maps(cams[v], P, F, w, h)
        x, y, zz = np.abs(W[..., 0]), W[..., 1], W[..., 2]
        eye = (np.hypot((x - .030) / .024, y / .017) < 1)
        lip = (x < .030) & (y < -.050) & (y > -.078)
        nos = (x < .018) & (y < -.030) & (y > -.046)
        brow = (y > .012) & (y < .032) & (x > .008) & (x < .062)
        good = ok & skin & ~eye & ~lip & ~nos & ~brow & (N[..., 2] > .25)
        ch = region(W)
        fit = good & ~ch & (zz > -.06)
        B = sh9(N[fit][::7])
        I = r[fit][::7]
        wt = np.ones(len(I))
        for _ in range(10):
            a = np.linalg.solve((B * wt[:, None]).T @ B + np.eye(9) * 2, (B * wt[:, None]).T @ I)
            e = I - B @ a
            wt = 1 / np.maximum(1,
                                np.abs(e) / .03)
        L = np.zeros((h, w), "f")
        L[ok] = sh9(N[ok]) @ a
        g = lambda m, M: cv2.GaussianBlur(np.where(M, m, 0).astype("f"),
                                          (0, 0), 7) / np.maximum(cv2.GaussianBlur(M.astype("f"),
                                                                                   (0, 0), 7), 1e-3)
        G = good & (ch | fit)
        D = np.where(G,
                     g(r, G) - g(L, G), 0)
        q = D[good & ch]
        print(v, "light read on", int(fit.sum()), "px, off there",
              np.abs(D[fit]).mean().round(3), "| cheeks", len(q), "px, painted minus head: mean",
              q.mean().round(3), "mean size",
              np.abs(q).mean().round(3), "worst tenth",
              np.percentile(np.abs(q), 90).round(3))
        t = lambda m: (np.clip(m, 0, 1)**(1 / 2.2) * 255).astype("u1")
        d3 = np.full((h, w, 3), 235, "u1")
        s = np.clip(D / .15, -1, 1)
        d3[G] = (np.stack([1 - np.maximum(s, 0), 1 - np.abs(s), 1 - np.maximum(-s, 0)], -1) *
                 255).astype("u1")[G]
        p3 = np.repeat(t(g(r, ok))[..., None], 3, 2)
        l3 = np.repeat(t(np.where(ok, L, .6))[..., None], 3, 2)
        rows.append(np.hstack([im, p3, l3, d3])[430:1120])
    k = min(a.shape[1] for a in rows)
    Image.fromarray(np.vstack([a[:, :k] for a in rows])).resize(
        (1640, int(690 * 3 * 1640 / k))).save(sys.argv[3], quality=88)
