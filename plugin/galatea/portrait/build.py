"""Everything of a portrait between the sculptor and Blender: lays the sculpt on the fitted head, gives it skin, eyes, brows and hair. Needs no graphics card.

    HEAD=folder build.py       portrait/raw.npz, head.npz, skin.png, hairs.npz, in/ -> portrait/portrait.npz, portrait/skin.png, portrait/height.png, portrait/normal.png, portrait/facts.json
Without a raw.npz the hair grows on the fitted head itself.
"""
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
H = Path(os.environ["HEAD"])
sys.path[:0] = [str(HERE), str(HERE.parent / "groom"), str(HERE.parent / "heads")]
import brows
import complexion
import eyes
import form
import pics
import pictures
import painted
import register
import strands
import volume
from surface import Surface, normals, relax, smooth

cv2.setNumThreads(2)


def say(*a):
    print(*a, flush=True)


def core(a, c):
    return np.sign(a) * np.maximum(np.abs(a) - c, 0)


def strokes(H):
    """the painting's own pores and wrinkles, mm: what is darker than round it lies deeper. heads/paintback.py read them before the light was taken off the skin; None for a head from before that"""
    if not (H / "paintback.npz").exists() or "fold" not in (z := np.load(H / "paintback.npz")).files:
        return None
    on = np.load(H / "texel.npz")["on"]
    fine, fold = np.zeros(on.shape, "f4"), np.zeros(on.shape, "f4")
    fine[on], fold[on] = z["rel"], z["fold"]
    return .011 * np.clip(core(cv2.GaussianBlur(fine, (0, 0), .7), .5), -7, 4) + .021 * np.clip(core(cv2.GaussianBlur(fold, (0, 0), .8), 1.2), -9, 3)


def relief(im):
    """the same from the finished skin, much weaker, for what is darker there"""
    L = cv2.cvtColor(im, cv2.COLOR_BGR2LAB)
    fine = [cv2.GaussianBlur(L[..., k], (0, 0), .8) - cv2.GaussianBlur(L[..., k], (0, 0), 5) for k in range(3)]
    fine[0] = np.sign(fine[0]) * np.maximum(np.abs(fine[0]) - 1.2, 0)  # the brush's own grain is no relief
    return 1.3 * np.clip(fine[0], -6, 4) * np.clip(1.6 - np.hypot(fine[1], fine[2]) / 1.6, 0, 1) * .0125


def beard(v, f, seen, cams, tone, near, border):
    """0..1 on the surface: the beard or stubble, where the pictures show one, and colours of its hairs (linear); None when the chin is shaved.
    Hair is darker than the skin or has less colour: a grey stubble is as light as the skin, but it is grey. And a stubble of single hairs with skin between them is told by the hairs: thin lines without colour, darker or lighter than what is round them"""
    total, weight, tones, lines = np.zeros(len(v)), np.zeros(len(v)), [], []
    x, y, z = np.abs(near[:, 0]), near[:, 1], near[:, 2]
    zone = smooth(-26, -40, y) * smooth(-150, -128, y) + smooth(44, 52, x) * smooth(12, -4, y) * smooth(-140, -120, y)
    lips = np.zeros((400, 800), "u1")  # the head's own edge of the lips, seen from the front, 10 places to a mm
    cv2.fillPoly(lips, [np.round((border[:, :2] * [1, -1] + [40, -45]) * 10).astype("i4")], 1)
    lips = cv2.dilate(lips, np.ones((9, 9), "u1"))[np.clip((-y - 45) * 10, 0, 399).astype(int), np.clip((near[:, 0] + 40) * 10, 0, 799).astype(int)] > 0
    nose = (x < 17) & (y > -43)
    zone = np.clip(zone, 0, 1) * ~lips * ~nose * (z > -88)
    n = normals(v, f)
    rich = np.hypot(tone["a"], tone["a"] * np.tan(np.radians(tone["hue"])))
    for name, (im, a) in seen.items():
        l, c, R = eyes.lab(im), cams[name], painted.SEE.rot(*cams[name][:3])
        soft = cv2.GaussianBlur(l, (0, 0), 2.2)
        share = np.maximum(smooth(.86, .52, soft[..., 0] / tone["L"]) * smooth(1.15, .85, np.hypot(soft[..., 1], soft[..., 2]) / rich), smooth(.92, .55, np.hypot(soft[..., 1], soft[..., 2]) / rich))
        fine = l[..., 0] - cv2.GaussianBlur(l[..., 0], (0, 0), 4)
        line = (np.abs(fine) > 9) & (np.hypot(l[..., 1], l[..., 2]) / np.maximum(l[..., 0], 8) < .72 * rich / tone["L"]) & (cv2.erode((a > .5).astype("u1"), np.ones((9, 9), "u1")) > 0)
        share = np.maximum(share, smooth(.02, .09, cv2.GaussianBlur(line.astype("f4"), (0, 0), 9)))
        for side in ((1, -1) if name != "front" else (1, )):
            xy, depth = painted.through(c, v * [side * .001, .001, .001])
            facing = np.clip((n * [side, 1, 1]) @ R[2], 0, 1)
            use = np.flatnonzero(painted.in_front(xy, depth, f, im.shape[:2]) & (facing > .15))
            got = painted.look(np.dstack([share, l]).astype("f4"), xy[use])
            w = facing[use] ** 2
            total[use] += w * got[:, 0]
            weight[use] += w
            here = np.zeros(line.shape, "u1")
            i, j = np.round(xy[use][(zone[use] > .9) & (got[:, 0] > .5)]).astype(int).T
            here[j.clip(0, len(here) - 1), i.clip(0, here.shape[1] - 1)] = 1
            here = cv2.dilate(here, np.ones((13, 13), "u1")) > 0
            lines.append(np.c_[l[line & here], fine[line & here]])
            tones.append(got[(zone[use] > .9) & (got[:, 0] > .6) & (np.hypot(got[:, 2], got[:, 3]) < .7 * rich), 1:])
    much = np.clip(relax(f, np.clip(total / np.maximum(weight, 1e-6), 0, 1), 3) * zone, 0, 1)
    chin = (x < 24) & (y < -76) & (y > -104) & (z > -30)
    tones = np.concatenate(tones)
    print("beard on the chin and round it:", round(float(np.mean(much[chin])), 2), len(tones), flush=True)
    if np.mean(much[chin]) < .2 or len(tones) < 200:
        return None
    return much, painted.linear(single(tones, tone["L"], rich, np.concatenate(lines)))


def single(tones, skin, rich, lines, many=4000):
    """the colours of single hairs out of a picture of many (Lab): nearly every place of it is a mixture of hair, shade and skin, and hairs in that colour would not be seen on the skin.
    So the dark hairs are as dark as its darkest places, the white ones as light as its lightest grey ones, and there are as many of each as there are such places. skin, rich: the skin's lightness and colourfulness. lines: places on single hairs, and how much lighter each is than what is round it"""
    rng, light, grey = np.random.default_rng(3), tones[:, 0], np.hypot(tones[:, 1], tones[:, 2]) < .5 * rich
    dark, white = tones[light <= np.percentile(light, 8)] * [.7, .6, .6], tones[grey & (light > .92 * skin)]
    share = len(white) / max(len(white) + (light < .62 * skin).sum(), 1) if len(white) > 60 else 0.
    pale = lines[(lines[:, 3] > 9) & (lines[:, 0] > 1.05 * skin), :3]
    if len(pale) > 400:
        white, share = pale, max(share, len(pale) / len(lines))
    of = rng.random(many) < share
    out = dark[rng.integers(0, len(dark), many)]
    if of.any():
        best = white[white[:, 0] >= np.percentile(white[:, 0], 50)]
        out[of] = np.minimum(best[rng.integers(0, len(best), of.sum())] * [1.08, .7, .7], [95, 99, 99])
    print("white hairs in the beard:", round(float(share), 2), flush=True)
    return out


def scalp(picture, uv, F, much, shade):
    """the skin under the hair takes on its dark: roots and the shadow between them. So the hair begins softly and no bare skin shines through"""
    n = picture.shape[0]
    share = .8 * complexion.blur(form.drawn(uv, F, smooth(.15, .95, much), n), 3)[..., None]
    under = np.clip(form.drawn(uv, F, shade * .5, n), 0, 1)[..., ::-1] ** (1 / 2.2)
    return picture * (1 - share) + under.astype("f4") * share


def bare(p, ear):
    """0..1: where a point is face, ear or throat and can carry no hair"""
    x, y, k = np.abs(p[:, 0]), p[:, 1], p[:, 2]
    brow = smooth(-70, -52, k) * smooth(66, 56, x) * smooth(36, 27, y)
    front = smooth(-74, -56, k) * smooth(66, 56, x) * smooth(18, 8, y)
    low = smooth(-20, -34, y) * smooth(-100, -84, k)
    return np.clip(np.maximum.reduce([ear, brow, front, low]), 0, 1)


def main():
    t0, at = time.time(), H / "portrait"
    who = json.loads((H / "character.json").read_text(encoding="utf-8"))
    cams = {k: pictures.camera(c) for k, c in json.loads((H / "cams.json").read_text()).items() if k in pictures.VIEWS}
    seen, start = pictures.load(H)
    seen = {k: (im, a.astype("f4")) for k, (im, a) in seen.items()}
    tone = start["tone"]
    z = np.load(H / "head.npz")
    P = z["P"].astype(float) * 1000
    sf = np.load(H / "surf.npz")  # the same triangles as the head's, with their places in the skin picture
    F = sf["F"].astype(int)
    uv = sf["u"].astype("f4")[sf["T"].astype(int)]
    if "ear_high" not in z.files and who.get("ears") == "human" and who.get("ear") is not False:
        raise SystemExit("head.npz does not say where the ears are. Run the head's step once more: galatea.py head NAME --from ears")
    ears = z["ear"] > 0 if "ear" in z.files and who.get("ears") != "none" else np.zeros(len(P), bool)
    around = np.clip(relax(F, relax(F, ears.astype(float), 14) > .02, 4), 0, 1) if ears.any() else np.zeros(len(P))  # the ear with its root: this stays the head's own
    W = strands.style(who.get("hair"))
    rng, facts = np.random.default_rng(W["seed"]), dict()
    own = bare(P, relax(F, smooth(5, 8, z["ear_high"]) * ears if ears.any() else ears.astype(float), 3))  # at the ear's root the pictures say whether there is hair
    hair, way, shade, colour = painted.read(P, F, seen, cams, tone, own, W["comb"], W.get("part"))
    nape = np.ones(len(P)) if who.get("hair", {}).get("style", "swept") == "loose" else smooth(-98, -80, P[:, 1])  # hair that does not fall ends at the nape: what is dark below it is a collar
    hair = hair * nape
    say(f"{time.time() - t0:.0f} s  hair on {(hair > .5).mean() * 100:.0f} % of the head's points", W)
    chin = eyes.lab(cv2.cvtColor(pics.imread(H / "views/front.png"), cv2.COLOR_BGR2RGB))[..., 0]  # hair on it shows as grain; without grain what is dark there is shade
    found = None
    if who.get("beard_hairs", {"off": not eyes.stubbled(chin, json.loads((H / "start.json").read_text())["front"]["mouth_y"], 516)}).get("off") is not True:
        found = beard(P, F, seen, cams, tone, P, P[z["c_border"]])
    if found and ears.any():
        found = found[0] * (1 - relax(F, ears.astype(float), 2)), found[1]
    whole_v, drawn = None, float(who.get("sculpt", {}).get("large", 0))  # 0: a person, 1: a face drawn like in an animated film
    if (at / "raw.npz").exists():
        raw = np.load(at / "raw.npz")
        v, f = raw["v"].astype(float), raw["f"].astype(int)
        whole = len(f)
        v, f = form.outside(v / np.ptp(v[:, 1]) * 320, f)
        views = [(lambda q, c=cams[k]: painted.through(c, q / 1000)[0], a, cams[k][3] / 1000, 2. if k == "front" else 1.) for k, (_, a) in seen.items()]
        v, facts["laid"], whole_v = register.lay(v, f, P, F, views=views)
        v, f = form.cut_face(v, f)
        say(f"{time.time() - t0:.0f} s  the face cut out of the sculpt and laid on the head: {len(f)} of {whole} triangles", facts["laid"])
        skin = relax(F, smooth(.35, .05, relax(F, np.where(own > .5, 0, hair), 4)) * ~ears, 8) * smooth(-112, -88, P[:, 2]) * smooth(-150, -130, P[:, 1]) * (1 - around)
        v, facts["aligned"] = form.align(P, F, v, f, skin * smooth(-60, -44, P[:, 2]))
        say(f"{time.time() - t0:.0f} s  nose, mouth and folds slid to their places", facts["aligned"])
        P, facts["form"] = form.restructure(P, F, v, f, skin, [(np.concatenate([P[z[k]], P[z["mir"][z[k]]]]), far) for k, far in (("c_nos", 6.5), ("c_nosr", 6.5), ("c_seam", 6.), ("c_border", 6.))], found[0] if found else 0., large=drawn, views=[painted.SEE.rot(*cams[k][:3])[2] * [s, 1, 1] for k, s in (("front", 1), ("half", 1), ("half", -1))])
        say(f"{time.time() - t0:.0f} s  the head takes the sculpt's form", facts["form"])
    painted_skin = pics.imread(H / "skin.png")[..., :3].astype("f4") / 255
    lashes = json.loads((H / "marks.json").read_text())["front"]["lines"]
    lines = eyes.brows(eyes.lab(cv2.cvtColor(pics.imread(H / "views/front.png"), cv2.COLOR_BGR2RGB)), [lashes[k] for k in ("l_up", "r_up")], 516)
    *grown_brows, brow_colour, brow_tones = brows.brows(P, F, seen["front"][0], cams["front"], [np.add(o, [pictures.LEFT, pictures.TOP]) for o in lines], tone, rng, dict(dict(count=1100, thick=.115) if drawn > .3 else {}, **who.get("brows", {})))  # drawn brows are one full stroke
    thick = grown_brows[0][:, :5].reshape(-1, 3)
    close = np.clip(relax(F, np.bincount(cKDTree(P).query(thick)[1], minlength=len(P)).astype(float), 5) / .9, 0, 1)
    lip = complexion.lip_colour(eyes.lab(seen["front"][0]).astype("f4"), cams["front"], P, z, painted.look, painted.through)
    say("lips against the skin (Lab)", lip.round(1), "brow hairs", len(grown_brows[0]), "under them", round(float(close.max()), 2))
    picture, plain, cut_at, general = complexion.drawn_skin(painted_skin, P, F, uv, z, around, found[0] if found else None, (close, brow_colour), lip, strokes(H))
    say(f"{time.time() - t0:.0f} s  skin: {(1 - cut_at[P[:, 2] > -50]).mean() * 100:.0f} % of the face from the painting, the rest from the head's own lines")
    height, normal = form.maps(P, F, uv, (1.7 - .9 * drawn) * (general if "fold" in np.load(H / "paintback.npz").files else relief(plain) + general))  # as deep as the portraits show them under the same light
    pics.imwrite(at / "height.png", (32768 + height * 16000).clip(0, 65535).astype("u2"))
    pics.imwrite(at / "normal.png", ((normal[..., ::-1] * .5 + .5) * 255 + .5).clip(0, 255).astype("u1"))
    say(f"{time.time() - t0:.0f} s  height and normal map")
    v, f = P, F
    out = dict(v=v.astype("f4"), f=f.astype("i4"), uv=uv, hair=hair.astype("f4"))
    if colour is not None:
        on_v, much, run, on_shade, rise, off = volume.grown(P, F, hair, own, around, seen, cams, tone, W["comb"], W["relief"], part=W.get("part"), sculpt=whole_v)
        much = much * nape
        much = much * painted.from_the_head(P, F, much)
        on = Surface(on_v, F, much, run)
        edge = cKDTree(P[much < .4]).query(P)[0]  # mm from where the hair begins
        shell = volume.shell(P, F, whole_v, off, rise, much, edge, run) if off is not None else None
        if shell:
            hv, hf, M, high, way_s = shell
            rim = M @ edge
            on = Surface(hv, hf, M @ much, way_s, ends=2.2)
            groove = 1 - .62 * smooth(.15, 1.5, -high) * smooth(3, 9, rim)  # between two locks lies the dark of the hair
            say(f"{time.time() - t0:.0f} s  the sculpt's locks on {len(hf)} triangles, pulled to the painted outline by {np.round(np.percentile(off[much > .6], [5, 50, 95]), 1)} mm, locks {np.round(np.percentile(high, [5, 95]), 1)} mm")
        g = F[((rise > .4) & (edge > 8) & ((rise < 12) | (P[:, 1] > -40)))[F].all(1)]  # at the hairline there are only single hairs over skin, and beside the neck one looks at the hair from within
        long = np.linalg.norm(on_v[g] - on_v[np.roll(g, 1, 1)], axis=2).max(1)
        g = g[long < 5]  # beside the neck the hair hangs free: no sheet is drawn from it back to the skin
        w = F[((rise > .4) & (edge > 8) & (rise >= 12) & (P[:, 1] <= -30))[F].any(1)]
        w = w[np.linalg.norm(on_v[w] - on_v[np.roll(w, 1, 1)], axis=2).max(1) < 5]
        held, w = np.unique(w, return_inverse=True)
        out.update(fall_v=(on_v[held] + 2.5 * volume.outwards(P)[held]).astype("f4"), fall_f=w.reshape(-1, 3).astype("i4"))
        used, g = np.unique(g, return_inverse=True)
        cap = P[used] + volume.outwards(P)[used] * ((rise[used] - .6) * smooth(8, 15, edge[used]) - .5 * smooth(12, 8, edge[used]))[:, None]  # a little under the strands, and at its rim under the skin
        g = g.reshape(-1, 3)
        e = np.concatenate([g[:, [0, 1]], g[:, [1, 2]], g[:, [2, 0]]])
        _, i, many = np.unique(np.sort(e, 1), axis=0, return_index=True, return_counts=True)
        e = e[i[many == 1]]  # its open edge runs evenly, not from corner to corner
        for _ in range(40):
            total, n = np.zeros_like(cap), np.zeros(len(cap))
            for a, b in (e.T, e.T[::-1]):
                np.add.at(total, a, cap[b])
                np.add.at(n, a, 1)
            cap[n > 0] = .5 * cap[n > 0] + .5 * total[n > 0] / n[n > 0, None]
        out.update(hair=(np.maximum(hair, much) * (.42 + .58 * smooth(0, 8, edge))).astype("f4"), shade=on_shade.astype("f4"), cap_v=cap.astype("f4"), cap_f=g.reshape(-1, 3).astype("i4"), cap_shade=on_shade[used].astype("f4"))
        if shell:
            deep = (hv - on.n * (.5 + 2.2 * smooth(11, 4, rim))[:, None])  # a little under the strands
            below = cap - volume.outwards(P)[used] * (volume.DEEP * smooth(8, 15, edge[used]))[:, None]  # the plain form stays under it: a sculpt is a thin sheet and has holes
            out.update(cap_v=np.concatenate([below, deep]).astype("f4"), cap_f=np.concatenate([g, len(below) + hf[(rim > 3)[hf].all(1)]]).astype("i4"),
                       fall_v=np.zeros((0, 3), "f4"), fall_f=np.zeros((0, 3), "i4"))  # beside the neck the locks' own sheet has no holes and needs nothing behind it
        facts["hair_stands_off_mm"] = [round(float(x), 1) for x in np.percentile(rise[much > .6], [10, 50, 90])]
        say(f"{time.time() - t0:.0f} s  the hair's own form", facts["hair_stands_off_mm"])
        part = W["part"] if "part" in W else painted.parting(seen, cams, tone) if W["comb"] == "down" else None
        facts["parting_mm"] = part and round(part, 1)
        apart = np.zeros(len(P)) if part is None else np.exp(-((P[:, 0] - part + .7 * np.sin(P[:, 2] * .35)) / 1.5) ** 2) * smooth(45, 70, P[:, 1]) * smooth(-125, -95, P[:, 2])
        line = edge + 2.6 * np.sin(P[:, 0] * .9 + 2 * np.sin(P[:, 1] * .55)) * np.sin(P[:, 1] * .7 + P[:, 2] * .8)  # a hairline is never a drawn line
        picture = scalp(picture, uv, F, much * smooth(0, 13, line) * (1 - .8 * apart), on_shade)
        thin = (.20 + .80 * smooth(0, 6, line)) * (1 - .75 * apart)
        flesh = np.median(painted.linear(picture[..., ::-1][picture.sum(2) > .5]), axis=0)
        with_skin = on_shade + (flesh * 1.4 - on_shade) * .75 * apart[:, None]
        out["cap_shade"] = (np.concatenate([with_skin[used] * .75, (M @ with_skin) * groove[:, None]]) if shell else with_skin[used]).astype("f4")  # in a parting the skin shows
    pics.imwrite(at / "skin.png", (picture * 255 + .5).clip(0, 255).astype("u1"))
    rough = form.shine(P)
    out["rough"], out["brow"], out["around"] = rough.astype("f4"), close.astype("f4"), around.astype("f4")

    def keep(name, p, r, t, c=None):
        out.update({f"{name}_p": (p * .001).astype("f4"), f"{name}_r": (r * .001).astype("f4"), f"{name}_t": t.astype("f4")})
        if c is not None:
            out[f"{name}_c"] = c.astype("f4")
        facts[name] = len(p)
        say(f"{time.time() - t0:.0f} s  {name}: {len(p)} hairs")

    keep("brows", *grown_brows, None if who.get("brows", {}).get("color") else brow_tones)
    facts["colours"] = dict(brows=[round(float(c), 4) for c in who.get("brows", {}).get("color") or brow_colour])
    if found:
        m, tones = found
        s = Surface(v, f, m, np.stack([-.15 * np.sign(v[:, 0]), -np.ones(len(v)), .25 * np.ones(len(v))], 1))
        w = dict(dict(count=30000, each=1, long=[2.8, 6.2], lift=.45, lock=[.5, .5], curl=[0, 0], wild=.35, stray=.1, thick=.135), **who.get("beard_hairs", {}))
        p, r, t = strands.hair(s, w, rng)
        keep("beard", p, r, t, np.tile(w["color"], (len(p), 1)) if "color" in w else tones[rng.integers(0, len(tones), len(p))])
        out["beard"] = m.astype("f4")
    if colour is not None and not W.get("off"):
        p, r, t = strands.hair(on, W, rng, M @ thin if shell else thin)
        at_ = on.tree.query(p[:, p.shape[1] // 3])[1] if shell else cKDTree(on_v).query(p[:, p.shape[1] // 3])[1]
        c = (M @ on_shade)[at_] * groove[at_][:, None] if shell else on_shade[at_]
        beyond = np.where(much < .4, cKDTree(P[much >= .4]).query(P)[0], -edge)  # mm outside the hairline
        band = np.exp(-((beyond + .5) / 2.2) ** 2) * smooth(-100, -80, P[:, 2]) * smooth(-15, 5, P[:, 1]) * (1 - around) * (own < .5)
        soft = strands.hair(Surface(on_v, F, np.maximum(much, smooth(.15, .5, band)), run), dict(W, count=int(W.get("soft", 1600)), each=1, long=[3, 13], wild=.45, lift=.5, lock=[.3, .3], curl=[0, 0], stray=.35, thick=W["thick"] * .6), rng, band)
        p, r, t = (np.concatenate(x) for x in zip((p, r, t), soft))  # fine short hairs before the first full ones: no hair of a person begins at an edge
        c = np.concatenate([c, on_shade[cKDTree(on_v).query(soft[0][:, soft[0].shape[1] // 3])[1]]])
        keep("hair", p, r, t, None if W.get("color") else c)
        facts["colours"]["hair"] = [round(float(c), 4) for c in W.get("color") or colour[1]]
    elif colour is None:
        say("NOTE no hair was found on the crown in the pictures; the head stays bald")
    np.savez(at / "portrait.npz", **out)
    facts.update(triangles=len(f) + (len(out["cap_f"]) if "cap_f" in out else 0), seconds=round(time.time() - t0), style=who.get("hair", {}).get("style", "short"))
    (at / "facts.json").write_text(json.dumps(facts, indent=1), encoding="utf-8")
    say(json.dumps(facts))


if __name__ == "__main__":
    main()
