"""how deep the skin round the eyes lies. No picture shows it (the brow's hairs are taken for the outline, the cheek under the eye has none), so it is held near a face that is known: the free MakeHuman face this tool starts from: what lies outside a band round that surface is brought back, softly and square to the skin.  Lids, nose, middle of the forehead and lower cheek stay.
    HEAD=folder orbit.py IN.npz OUT.npz      character.json "orbit": {"band": 1.0, "brow": 0 (mm the brow may stand out more; 2 for a man), "keep": true to leave it alone}
    orbit.py --learn [HEAD.npz]              orbit.npz anew, a net of 2 mm: from the free MakeHuman face, or from a head you measured yourself"""
import os, sys, json, numpy as np, scipy.sparse as sp
from pathlib import Path
from scipy.spatial import cKDTree
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter

K = Path(__file__).resolve().parent
sys.path.insert(0, str(K))
import see

ss = lambda x: (lambda t: t * t * (3 - 2 * t))(np.clip(x, 0, 1))
GX, GY = np.arange(.006, .0721, .002), np.arange(-.066, .0561, .002)


def grid(P):  # the foremost skin over the net, eyes' middle at 0
    f = P[(P[:, 2] > -.06) & (P[:, 0] > 0)]
    t = cKDTree(f[:, :2])
    g = np.full((len(GX), len(GY)), np.nan)
    for i, x in enumerate(GX):
        for j, y in enumerate(GY):
            n = t.query_ball_point((x, y), .0032)
            if n: g[i, j] = np.percentile(f[n, 2], 80)
    bad = np.isnan(g)
    xy = np.stack(np.meshgrid(GX, GY, indexing="ij"), -1)
    g[bad] = g[~bad][cKDTree(xy[~bad]).query(xy[bad])[1]]
    return gaussian_filter(g, 1.)


def free():
    """points close together all over the CC0 face of net.npz, in the frame of fit.py: only its outer skin that looks forward"""
    import base
    V = (base.B0 - [0, base.B0[:, 1].max() - .1078, .1275]) * 1.045
    F = np.concatenate([base.Q[:, [0, 1, 2]], base.Q[:, [0, 2, 3]]])
    F = F[(V[F][:, :, 1] > -.235).all(1) & (np.abs(V[F][:, :, 0]) < .115).all(1) & (V[F][:, :, 2] > -.06).all(1)]
    F = F[np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])[:, 2] > 0]
    n = 10
    w = np.array([(i, j, n - i - j) for i in range(n + 1) for j in range(n + 1 - i)]) / n
    P = np.einsum("ij,kjd->kid", w, V[F]).reshape(-1, 3)
    cell = np.round(P[:, :2] / .001).astype(int)  # the eyeball's bed and the mouth's inside lie behind the skin
    _, c = np.unique(cell, axis=0, return_inverse=True)
    top = np.full(c.max() + 1, -9.)
    np.maximum.at(top, c.ravel(), P[:, 2])
    return P[P[:, 2] > top[c.ravel()] - .002]


def hold(P,
         Q,
         lids,
         z,
         band=.001,
         brow=0.):  # P points, Q fours, lids the points of the lids' lines, z the measured surface; metres
    P = np.asarray(P, "d")
    n = len(P)
    a = np.concatenate([Q[:, i] for i in range(4)])
    b = np.concatenate([Q[:, (i + 1) % 4] for i in range(4)])
    A = sp.csr_matrix((np.ones(2 * len(a)), (np.r_[a, b], np.r_[b, a])), (n, n))
    A.data[:] = 1
    A = sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
    x, y = np.abs(P[:, 0]), P[:, 1]
    xy = np.c_[x.clip(GX[0], GX[-1]), y.clip(GY[0], GY[-1])]
    R = RegularGridInterpolator((GX, GY), np.asarray(z, "d"))(xy)
    d = cKDTree(np.c_[np.abs(P[lids, 0]), P[lids, 1:]]).query(np.c_[x, P[:, 1:]])[0]
    nn = see.normals(P, np.concatenate([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]]))
    out = ss((nn[:, 2] - .15) / .35)
    near = np.abs(P[:, 2] - R) < .011  # no point inside the head
    low = ss((-y - .012) / .014)
    w = ss((x - .014 - .008 * low) / .012) * ss((.060 - x) / .015) * ss((y + .054) / .024) * ss(
        (.050 - y) / .020) * (P[:, 2] > -.035) * ss((d - .0008) / .0045) * out * near
    N = P.copy()
    hi = band + np.where(y > .006, brow, 0)
    for _ in range(3):
        off = N[:, 2] - R
        e = np.where(off > hi, off - hi, np.where(off < -band, off + band, 0)) * near * (out > 0)
        s = np.clip(e, -.0045, .0045) * nn[:, 2]
        for _ in range(60):
            s = A @ s
        N -= nn * (s * w * .8)[:, None]
    m = ((N - P) * nn).sum(1)
    q = m.copy()
    for _ in range(50):
        q = A @ q
    k = ss((d - .0006) / .003)
    m = q * k + m * (1 - k)
    return P + nn * m[:, None], m  # one soft form, no ripple


if __name__ == "__main__":
    if sys.argv[1] == "--learn":
        np.savez_compressed(K / "orbit.npz", z=grid(np.load(sys.argv[2])["P"] if len(sys.argv) > 2 else free()).astype("f"))
        print("learned from", sys.argv[2] if len(sys.argv) > 2 else "the free face in net.npz")
        sys.exit()
    H = Path(os.environ["HEAD"])
    z = dict(np.load(H / sys.argv[1]))
    P = z.get("P_free", z["P"])
    say = json.loads((H / "character.json").read_text(
        encoding="utf8")).get("orbit", {}) if (H / "character.json").exists() else {}
    if say.get("keep"):
        np.savez(H / sys.argv[2], **z)
        print("round the eyes: left as read")
        sys.exit()
    N, m = hold(P, z["Q"], np.unique(np.concatenate([z["c_" + k] for k in ("lash", "water", "foldU")])),
                np.load(K / "orbit.npz")["z"],
                say.get("band", 1.) / 1e3,
                say.get("brow", 0.) / 1e3)
    print(
        f"round the eyes: brow back at most {-m.min() * 1e3:.1f} mm, cheek and lower lid forward at most {m.max() * 1e3:.1f} mm"
    )
    z["P_free"], z["P"] = P, N
    np.savez(H / sys.argv[2], **z)
