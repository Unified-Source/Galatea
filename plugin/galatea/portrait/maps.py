"""The portrait's maps: all that a material for real skin, eyes and hair needs, as pictures on the head's own flat layout. The render uses these files and nothing else, so what
is seen in the picture is what another program gets.

    HEAD=folder maps.py       portrait.npz, skin.png, height.png, facts.json, shade.png of portrait/, eye.png -> portrait/maps/*.png and maps.json

Normals are OpenGL (green up). Colours are sRGB, everything else is plain numbers. maps.json says of every picture what it holds and in which unit.
"""
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "heads"), str(HERE.parent / "groom")]
import form
import pics
from complexion import blur, mottled, signed
from surface import normals, relax, smooth, unit

THICKEST = 16.  # mm; white in the thickness map
LONGEST = 100.  # mm; white in the length map
TILE = 30.  # mm of skin on the repeating picture of pores


def srgb(a):
    a = np.clip(a, 0, 1)
    return np.where(a < .0031308, a * 12.92, 1.055 * np.maximum(a, 1e-9) ** (1 / 2.4) - .055)


def linear(a):
    return np.where(a < .04045, a / 12.92, ((a + .055) / 1.055) ** 2.4)


def thickness(P, n):
    """mm of flesh straight under every point, up to THICKEST: ears and the wings of the nose let light through, a cheek does not"""
    some = np.random.default_rng(1).permutation(len(P))[:60_000]
    tree, out, open_ = cKDTree(P[some]), np.full(len(P), THICKEST), np.ones(len(P), bool)
    for d in (1., 1.5, 2., 3., 4., 5.5, 7., 9., 12.):
        q = np.flatnonzero(open_)
        x = P[q] - n[q] * d
        _, i = tree.query(x, 4)
        beyond = (np.einsum("ijk,ijk->ij", x[:, None] - P[some][i], n[some][i]) > 0).mean(1) > .5  # that place is outside again
        facing = np.einsum("ijk,ik->ij", n[some][i], n[q]).mean(1) < 0
        hit = q[beyond & facing]
        out[hit], open_[hit] = d, False
    return out


def groom(P, F, uv, n, hairs, colour, no):
    """the hairs as maps on the skin: how many begin over a square centimetre, how long they are, which way they run, and their colour. no: 1 at the ears"""
    free = np.flatnonzero(no < .5)
    root = free[cKDTree(P[free]).query(hairs[:, 0])[1]]
    count = lambda w=None: relax(F, np.bincount(root, w, len(P)).astype(float), 40)
    area = np.linalg.norm(np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]), axis=1) / 6
    size = relax(F, sum(np.bincount(F[:, k], area, len(P)) for k in range(3)), 40)
    many = count()
    long = count(np.linalg.norm(np.diff(hairs, axis=1), axis=2).sum(1)) / np.maximum(many, 1e-3)
    way = hairs[:, min(3, hairs.shape[1] - 1)] - hairs[:, 0]
    way = unit(np.stack([count(way[:, k]) for k in range(3)], 1) + 1e-9)
    shade = np.stack([count(colour[:, k]) for k in range(3)], 1) / np.maximum(many, 1e-3)[:, None]
    here = smooth(.02, .15, form.drawn(uv, F, many, n))
    place = form.drawn(uv, F, P, n).astype("f4")
    along = [unit(cv2.GaussianBlur(cv2.Sobel(place, cv2.CV_32F, *d), (0, 0), 3) + 1e-9) for d in ((1, 0), (0, 1))]
    w3 = form.drawn(uv, F, way, n)
    flow = np.dstack([(w3 * along[0]).sum(2), -(w3 * along[1]).sum(2)])
    return dict(density=np.clip(form.drawn(uv, F, many / size * 100, n) / 400, 0, 1) * here, length=np.clip(form.drawn(uv, F, long, n) / LONGEST, 0, 1) * here,
                flow=np.dstack([flow * here[..., None] * .5 + .5, here]), colour=srgb(form.drawn(uv, F, shade, n)) * here[..., None])


def eye(picture, seed=4):
    """the eyeball's three maps. The iris is a shallow dish behind the clear cornea, not paint on its bulge: the relief under the wet coat says so"""
    n = 1024
    c = cv2.resize(picture, (n, n), interpolation=cv2.INTER_CUBIC).astype("f4") / 255
    y, x = (np.mgrid[:n, :n] + .5) / n * 2 - 1
    y = -y
    r = np.hypot(x, y)
    t, turn = r / .60, np.arctan2(y, x)  # .60 is the iris' edge, as in heads/iris.py
    rng = np.random.default_rng(seed)
    white = smooth(1., 1.1, t)
    lab = cv2.cvtColor(c, cv2.COLOR_BGR2LAB)
    # the white is warm and a little uneven, redder to both corners, with fine veins that come from there
    veins = np.zeros((n, n), "f4")
    for k in range(46):
        a, far = rng.choice([0, np.pi]) + rng.normal(0, .42), rng.uniform(.70, .84)
        q, steps = [], 60
        for s in np.linspace(1.0, far, steps):
            a += rng.normal(0, .012)
            q.append([(1 + s * np.cos(a)) * n / 2, (1 - s * np.sin(a)) * n / 2])
        layer = np.zeros((n, n), "u1")
        cv2.polylines(layer, [np.round(np.array(q) * 16).astype("i4")], False, 255, int(rng.integers(1, 3)), cv2.LINE_AA, 4)
        veins = np.maximum(veins, layer / 255 * rng.uniform(.25, .8))
    veins = cv2.GaussianBlur(veins, (0, 0), 1.1) * smooth(.66, .86, r)
    corner = smooth(.62, .98, np.abs(x)) * white
    lab[..., 0] += white * (mottled(n, ((30, 1.2), (9, .5)), seed) - 7 * veins + 2) - 5 * corner
    lab[..., 1] += white * (9 * veins + 5 * corner)
    lab[..., 2] += white * (2. * corner)
    colour = cv2.cvtColor(np.clip(lab, [0, -60, -60], [97, 80, 80]).astype("f4"), cv2.COLOR_LAB2BGR)
    # relief: over the iris the normal leaves the bulge (r 7.8 mm, the iris' edge at 5.9) and leans a little inwards; fibres run from the pupil outwards
    inside = smooth(1.02, .97, t)
    fibre = np.interp(turn, np.linspace(-np.pi, np.pi, 720), cv2.GaussianBlur(rng.standard_normal((1, 720)).astype("f4"), (0, 0), 1.2)[0] * 1.8)
    tilt = -(np.arcsin(np.clip(t * 5.9 / 7.8, 0, .8)) + .16 * t) * inside
    side = .22 * fibre * smooth(.35, .5, t) * inside
    normal = unit(np.dstack([np.sin(tilt) * np.cos(turn) - side * np.sin(turn), np.sin(tilt) * np.sin(turn) + side * np.cos(turn), np.cos(tilt)]))
    normal = normal * inside[..., None] + (np.dstack([.02 * mottled(n, ((14, .6),), seed + 1), .02 * mottled(n, ((14, .6),), seed + 2), np.ones((n, n))])) * (1 - inside[..., None])
    return colour, unit(normal), (.30 + .15 * white + .03 * mottled(n, ((6, .7),), seed + 3))


def lips(z, uv, F, n):
    """1 on the red of the lips: inside the head's own line round them, as the skin was drawn"""
    at = np.zeros((len(z["P"]), 2))
    at[F.ravel()] = uv.reshape(-1, 2) * n
    q, p = at[z["c_border"]], z["P"][z["c_border"]] * 1000
    return smooth(-.5, 1., signed(q, n) * np.linalg.norm(np.diff(p, axis=0), axis=1).sum() / np.linalg.norm(np.diff(q, axis=0), axis=1).sum())


def skin(D, height, picture, gain, shade, lip, own=None, amount=1.):
    """the skin's maps out of the build's: under the hair it lies in the hair's colour, in the lines it shines less, on the lips and lids more"""
    P, F, uv, n = D["v"].astype(float), D["f"].astype(int), D["uv"], picture.shape[0]
    on = lambda a: form.drawn(uv, F, a, n)
    N = normals(P, F)
    hair, rough, y, z = on(D["hair"]), on(D["rough"]), on(P[:, 1]), on(P[:, 2])
    hair = hair * smooth(-92, -70, y)  # no hair grows on the neck: what falls over it leaves the skin its own colour
    rough = np.where(rough > .1, rough, .50)  # between the islands of the layout
    oil = .40 + .40 * np.clip((.50 - rough) / .11, 0, 1)  # skin shines twice: broadly from its own rough cells, tightly from the film of oil on them; there is most of it on nose, forehead, chin and cheekbones
    rough = rough * (1 - lip) + .38 * lip
    beard = on(D["beard"]) if "beard" in D.files else 0 * hair
    edge = .39 + .07 * mottled(n, ((1.6, .6), (3.5, .6)), 7)  # broken up into single roots
    under = np.clip((hair - edge) * 2.6, 0, 1)
    colour = linear(picture[..., ::-1]) * gain
    if own is not None:
        colour = colour * (1 - under[..., None]) + .55 * np.asarray(own) * under[..., None]
    elif "shade" in D.files:
        colour = colour * (1 - under[..., None]) + .55 * on(D["shade"]) * under[..., None]
    small = height - blur(height.astype("f4"), 7)
    low, high = np.clip(-small / .05, 0, 1), np.clip(small / .05, 0, 1)
    rough = rough + .10 * low - .05 * high + .022 * mottled(n, ((2.2, .6), (9, .6)), 8)
    rough = rough * (1 - under) + .62 * under
    lid = smooth(1.5, .9, np.hypot((np.abs(on(P[:, 0])) - 31) / 20, (y - 5) / 13)) * (z > -45)
    pores = amount * (1 - lip) * (1 - .75 * lid) * (1 - under) * (.55 + .45 * smooth(-60, -20, z)) * (1 - .5 * smooth(-95, -120, y))
    thick = on(relax(F, thickness(P, N), 2))
    thick = np.where(thick > 0, thick, THICKEST)
    scatter = (1 - .85 * under) * (1 - .25 * beard)
    oil = (oil * (1 - lip) + .70 * lip) * (1 - .6 * low) * (1 - under) * (1 - .5 * beard) * np.clip(1 + .30 * mottled(n, ((.7, .5), (3.2, .5)), 9), .3, 1.7)  # never an even film
    return dict(colour=srgb(colour)[..., ::-1], roughness=rough, oil=oil, specular=.5 * (1 - .55 * low) * (1 - .55 * under), scatter=scatter, thickness=thick / THICKEST,
                areas=np.dstack([on(D["brow"]) if "brow" in D.files else 0 * hair, beard, lip]), orm=np.dstack([pores, rough, shade]))


WHAT = {
    "skin-colour": "colour, sRGB; light taken out; under the hair in the hair's shade", "skin-normal": "relief of lines, creases and lips; OpenGL, green up", "skin-height": "the same relief as height, 16 bit; 32768 = level, 16000 steps to a mm",
    "skin-roughness": "how rough the skin is; lips and the rims of the lids are moist", "skin-specular": "specular level, .5 = usual skin; less in lines and under hair", "skin-oil": "how strong the second, tight shine of the skin is, with three quarters of the roughness; for a clear coat or the second lobe of a skin shader", "skin-scatter": "how much of the light goes under the skin",
    "skin-thickness": f"flesh behind the surface; white = {THICKEST:.0f} mm or more", "skin-occlusion": "shade in the folds; for engines without traced light", "skin-orm": "red occlusion, green roughness, blue amount of pores (Galatea's skin shader)",
    "skin-areas": "red lips, green beard, blue brows", "pores": f"repeats every {TILE:.0f} mm: red and green the way the skin faces, blue depth", "eye-colour": "iris out of the portrait, white with veins, sRGB",
    "eye-normal": "the iris as a dish under the clear cornea; use it under the wet coat only", "eye-roughness": "roughness under the wet coat", "hair-density": "hairs that begin over this place; white = 400 to a square centimetre", "hair-length": f"white = {LONGEST:.0f} mm",
    "hair-flow": "red and green the way a hair leaves the skin, on the flat layout (green up); blue where there is hair", "hair-colour": "colour of the hairs that grow there, sRGB"}


def main():
    H = Path(os.environ["HEAD"])
    at, to = H / "portrait", H / "portrait/maps"
    to.mkdir(exist_ok=True)
    D, facts, who = np.load(at / "portrait.npz"), json.loads((at / "facts.json").read_text()), json.loads((H / "character.json").read_text(encoding="utf-8"))
    P, F, uv = D["v"].astype(float), D["f"].astype(int), D["uv"]
    read = lambda f, how=cv2.IMREAD_UNCHANGED: pics.imread(f, how)
    height = (read(at / "height.png").astype("f4") - 32768) / 16000
    n = len(height)
    shade = cv2.resize(read(at / "shade.png", 0), (n, n), interpolation=cv2.INTER_CUBIC) / 255. if (at / "shade.png").exists() else np.ones((n, n))
    out = {"skin-" + k: a for k, a in skin(D, height, read(at / "skin.png")[..., :3] / 255., np.asarray(facts.get("gain", [1, 1, 1])), shade, lips(np.load(H / "head.npz"), uv, F, n), who.get("hair", {}).get("color"), who.get("portrait", {}).get("pores", 1.)).items()}
    out["skin-occlusion"] = shade
    out["eye-colour"], out["eye-normal"], out["eye-roughness"] = eye(read(H / "eye.png")[..., :3])
    out["eye-normal"] = out["eye-normal"][..., ::-1] * .5 + .5
    if "hair_p" in D.files:
        c = D["hair_c"] if "hair_c" in D.files else np.tile(facts["colours"]["hair"], (len(D["hair_p"]), 1))
        g = groom(P, F, uv, 1024, D["hair_p"].astype(float) * 1000, c.astype(float), D["around"])
        out.update({"hair-density": g["density"], "hair-length": g["length"], "hair-flow": g["flow"][..., ::-1], "hair-colour": g["colour"][..., ::-1]})
    for k, a in out.items():
        pics.imwrite(to / f"{k}.png", (np.clip(a, 0, 1) * 255 + .5).astype("u1"))
    for a, b in ((at / "normal.png", "skin-normal"), (at / "height.png", "skin-height"), (HERE.parent / "heads/godot/pores.png", "pores")):
        (to / f"{b}.png").write_bytes(a.read_bytes())
    (to / "maps.json").write_text(json.dumps({k + ".png": WHAT[k] for k in WHAT if (to / f"{k}.png").exists()}, indent=1), encoding="utf-8")
    print(len(list(to.glob("*.png"))), "maps in", to)


if __name__ == "__main__":
    main()
