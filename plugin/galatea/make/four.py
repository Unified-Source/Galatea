"""Props and buildings: four level pictures (front, right, back, left) -> one shape.

1. Pixal3D's own model for several pictures looks at all four at once, each from its known side. That settles the form.
2. TRELLIS.2 goes over that form once more at 1536, with the picture of the whole thing before it. That brings the fine edges.

The four must be elevations: the camera level, square to one side, from far away, all at one scale. `apart` cuts a sheet with four in a row; `fair` measures them.
RIGHT is the side that lies on the right in the front picture (its front edge then points left); LEFT the other one.
"""
import json
import math

import numpy as np

ORDER = ("front", "right", "back", "left")
AROUND = (0, 90, 180, 270)
ANGLE = math.radians(1)  # as good as parallel
FILL = .89
WEIGHTS = "Comfy-Org/Pixal3D/pixal3d_multiview_int8_convrot.safetensors"
PARTS = dict(sparse_structure_flow_model="structure_model", shape_slat_flow_model_512="img2shape_512", shape_slat_flow_model_1024="img2shape")


# ---------------------------------------------------------------- the pictures

def box(alpha):
    y, x = np.nonzero(alpha > 128)
    return x.min(), y.min(), x.max() + 1, y.max() + 1


def apart(im):
    """a sheet, cut out already (RGBA), with four things in a row -> {front, right, back, left}, at the sheet's own scale"""
    import cv2
    import cutout
    from PIL import Image
    a = np.array(im)
    solid = cv2.morphologyEx((a[..., 3] > 128).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, part, facts, _ = cv2.connectedComponentsWithStats(solid, 8)
    big = sorted(range(1, n), key=lambda i: -facts[i, 4])[:4]
    if len(big) < 4 or facts[big[3], 4] < .15 * facts[big[0], 4] or (n > 5 and max(facts[i, 4] for i in range(1, n) if i not in big) > .15 * facts[big[0], 4]):
        raise cutout.Refused("The sheet must show exactly four views of the thing, in one row, with clear space between them: front, right side, back, left side.")
    big.sort(key=lambda i: facts[i, 0])
    if any(facts[a, 0] + facts[a, 2] > facts[b, 0] for a, b in zip(big, big[1:])):
        raise cutout.Refused("The four views on the sheet must stand in one row, none above another.")
    got = {}
    for name, i in zip(ORDER, big):
        x, y, w, h = facts[i, :4]
        one = a[y:y + h, x:x + w].copy()
        one[..., 3] = np.where(part[y:y + h, x:x + w] == i, one[..., 3], 0)
        got[name] = Image.fromarray(one, "RGBA")
    return got


def fair(pictures, one_sheet):
    """Do the four agree? -> (the same pictures at one scale, what was measured). What disagrees would come out as two halves that do not meet."""
    import cutout
    from PIL import Image
    cut = {k: im.crop(tuple(int(x) for x in box(np.asarray(im.getchannel("A"))))) for k, im in pictures.items()}
    high = [cut[k].height for k in ORDER]
    apart_by = max(high) / min(high) - 1
    if one_sheet and apart_by > .03:
        raise cutout.Refused(f"The four views are not equally high ({', '.join(f'{k} {h}' for k, h in zip(ORDER, high))} pixels; at most 3 % apart). Then one of them is seen from above, or drawn at "
                             "another scale. All four must be level elevations at one scale; have the sheet drawn again.")
    if not one_sheet:  # separate pictures have no common scale: the height, which every side shares, gives it
        cut = {k: im.resize((round(im.width * max(high) / im.height), max(high)), Image.Resampling.LANCZOS) for k, im in cut.items()}
    wide = {k: im.width for k, im in cut.items()}
    off = {}
    for a, b in (("front", "back"), ("right", "left")):
        off[a + "_" + b] = d = max(wide[a], wide[b]) / min(wide[a], wide[b]) - 1
        if d > .05 and abs(wide[a] - wide[b]) > 4:
            raise cutout.Refused(f"{a} and {b} are not equally wide ({wide[a]} and {wide[b]} pixels, {d:.0%} apart; at most 5 %). Seen from opposite sides the outline is the same, only mirrored. "
                                 "One of the two is turned, seen from above, or shows another thing; have it drawn again.")
    for a, b in (("front", "back"), ("right", "left")):
        off[a + "_" + b + "_mirror"] = m = mirrored(cut[a], cut[b])
        if m < .9:
            raise cutout.Refused(f"The outline of {b} is not the mirror image of {a} (only {m:.0%} the same; at least 90 %). What stands on one end in {a} must stand on the other end in {b}. "
                                 "Have the sheet drawn again, and say in the prompt at which end it stands.")
    return cut, dict(heights_differ=round(apart_by, 4), **{k + ("" if k.endswith("mirror") else "_differ"): round(v, 4) for k, v in off.items()})


def mirrored(a, b):
    """how much of the two outlines is the same, one of them turned over"""
    from PIL import Image, ImageOps
    x, y = (np.asarray(im.getchannel("A").resize((256, 256), Image.Resampling.BILINEAR)) > 128 for im in (a, ImageOps.mirror(b)))
    return round(np.count_nonzero(x & y) / max(1, np.count_nonzero(x | y)), 4)


def on_canvas(cut, size=1024):
    """all four at one scale, each in the middle of its square"""
    from PIL import Image
    side = math.ceil(max(max(im.size) for im in cut.values()) / FILL)
    got = []
    for k in ORDER:
        q = Image.new("RGBA", (side, side), (0, 0, 0, 0))
        q.paste(cut[k], ((side - cut[k].width) // 2, (side - cut[k].height) // 2))
        got.append(q.resize((size, size), Image.Resampling.LANCZOS))
    return got


# ---------------------------------------------------------------- the weights: one file, whole numbers of eight bits

def turner(torch, n, device):
    """the packed rows were turned by this matrix before rounding, so that no single value is far larger than the rest. It is its own inverse"""
    four = torch.tensor([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]], dtype=torch.float32, device=device)
    m = four
    while len(m) < n:
        m = torch.kron(m, four)
    if len(m) != n:
        raise ValueError(f"the packing uses groups of {n}, which is not a power of four")
    return m / n**.5


def unpack(torch, whole, scale, group):
    w = whole.float() * scale
    return (w.view(len(w), -1, group) @ turner(torch, group, w.device)).reshape(w.shape)


def read(torch, path, part, device="cpu"):
    """-> the weights of one of the networks in the file, under the names the authors' code uses"""
    from safetensors import safe_open
    head = f"model.{part}."
    got = {}
    with safe_open(str(path), framework="pt", device=str(device)) as f:
        names = [k for k in f.keys() if k.startswith(head)]
        if not names:
            raise KeyError(f"{path} holds no {part}")
        for k in names:
            if k.endswith((".comfy_quant", ".weight_scale")):
                continue
            x = f.get_tensor(k)
            if x.dtype == torch.int8:
                how = json.loads(bytes(f.get_tensor(k.removesuffix("weight") + "comfy_quant").cpu().tolist()))
                if how.get("format") != "int8_tensorwise" or not how.get("convrot"):
                    raise ValueError(f"{k} is packed in a way this reader does not know: {how}")
                x = unpack(torch, x, f.get_tensor(k + "_scale"), how["convrot_groupsize"])
            got[k.removeprefix(head)] = x.float()
    return got


# ---------------------------------------------------------------- the run

def ring(distance):
    """from where each of the four looks: z up, the front seen from -y"""
    m = np.zeros((4, 4, 4))
    for i, a in enumerate(np.deg2rad(AROUND)):
        back = np.array([math.sin(a), -math.cos(a), 0])
        right = np.array([math.cos(a), math.sin(a), 0])
        m[i, :3, 0], m[i, :3, 1], m[i, :3, 2], m[i, :3, 3], m[i, 3, 3] = right, np.cross(back, right), back, back * distance, 1
    return m


def see_all(torch, p, models, cut):
    """p: the pipeline of Pixal3D. Afterwards its usual run looks at the four pictures, with the networks made for several"""
    from trellis2 import models as nets
    from trellis2.utils.mv_camera import build_views
    seen = build_views(on_canvas(cut), ring(.5 / FILL / math.tan(ANGLE / 2)), ANGLE, view_names=list(ORDER))

    def put(name, part, load):
        def loaded():
            if p.models.get(name) is None:
                form = json.loads((models / "TencentARC/Pixal3D" / (p._pretrained_args["models"][name] + ".json")).read_text(encoding="utf-8"))
                net = getattr(nets, form["name"])(**form["args"])
                lost, more = net.load_state_dict(read(torch, models / WEIGHTS, part), strict=False)
                if more or set(lost) - {"rope_phases"}:  # that one is worked out, not learned
                    raise RuntimeError(f"{WEIGHTS} does not fit {name}: {len(lost)} missing, {len(more)} too many")
                p.models[name] = net.eval().to(p.device)
            load()
        return loaded

    for name, part in PARTS.items():
        way = "load_" + ("sparse_structure_model" if part == "structure_model" else name)
        setattr(p, way, put(name, part, getattr(p, way)))
    for stage in ("ss", "shape_512", "shape_1024"):
        setattr(p, f"load_pixal3d_image_cond_{stage}", lambda s=stage: p._load_pixal3d_mv_image_cond(s))
        setattr(p, f"unload_pixal3d_image_cond_{stage}", lambda s=stage: p._unload_pixal3d_mv_image_cond(s))
    p.get_proj_cond_ss = lambda images, image_cond_model=None, **k: p.get_proj_cond_ss_mv(seen, image_cond_model)
    p.get_proj_cond_shape = lambda net, images, coords, grid_resolution_override=None, **k: p.get_proj_cond_shape_mv(net, seen, coords, grid_resolution_override)
    first = p.sample_shape_slat
    p.sample_shape_slat = lambda cond, net, coords, more=None: first(cond, net, coords, {**(more or {}), "steps": 20})
    return seen


def refine(torch, p, v, f, picture, seed, fineness=1536):
    """p: the pipeline of TRELLIS.2.  v, f: z up -> the same shape with finer edges, z up"""
    import trimesh
    form = trimesh.Trimesh(v[:, [0, 2, 1]] * [1, 1, -1], f, process=False)  # it wants y up
    (m,), (_, _, got) = p.refine_mesh(form, p.preprocess_image(picture), seed=seed, resolution=fineness, generate_texture_slat=False, use_tiled=True, downsampling=16,
                                      max_num_tokens=60000, return_latent=True)
    if int(got) != fineness:
        raise RuntimeError(f"the refinement came back at {got} instead of {fineness}")
    return m


def outlines(v, cut):
    """how much of each level picture's outline the finished shape fills (1 is all of it, and nothing beside it)"""
    import camera
    got = {}
    for k, around in zip(ORDER, AROUND):
        got[k] = round(float(camera.same(camera.drawn(camera.turned(v, around, 0), None, None), camera.outline(np.asarray(cut[k].getchannel("A"))))), 3)
    return got


def nearest_paint(torch, glbs, picture, cam):
    """several paintings of one shape: which is closest in colour to the picture, seen from where the picture was taken? -> (its number, how far each is in CIE Lab, how
    bright the picture and that painting are there)"""
    import cv2
    import trimesh
    import camera
    n = 192
    side = np.array(picture.convert("RGBA"))
    x0, y0, x1, y1 = box(side[..., 3])
    r = max(x1 - x0, y1 - y0)
    m = np.float32([[n / r, 0, n / 2 - (x0 + x1) / 2 * n / r], [0, n / r, n / 2 - (y0 + y1) / 2 * n / r]])
    want = cv2.warpAffine(side, m, (n, n), flags=cv2.INTER_AREA)
    far, bright = [], []
    for path in glbs:
        g = trimesh.load(path, force="mesh", process=False)
        tri = np.random.default_rng(1).choice(len(g.faces), 600_000, p=g.area_faces / g.area_faces.sum())
        w = np.random.default_rng(2).dirichlet((1, 1, 1), len(tri))
        at = (g.vertices[g.faces[tri]] * w[..., None]).sum(1)[:, [0, 2, 1]] * [1, -1, 1]
        uv = (g.visual.uv[g.faces[tri]] * w[..., None]).sum(1)
        skin = np.asarray(g.visual.material.baseColorTexture.convert("RGB"))
        h, wd = skin.shape[:2]
        colour = skin[np.clip(((1 - uv[:, 1]) * h).astype(int), 0, h - 1), np.clip((uv[:, 0] * wd).astype(int), 0, wd - 1)]
        q = camera.turned(at, cam["azimuth"], cam["elevation"])
        i = np.clip(np.stack(((.5 - q[:, 2]) * n, (q[:, 0] + .5) * n), 1).astype(int), 0, n - 1)
        cell = i[:, 0] * n + i[:, 1]
        front = np.full(n * n, np.inf)
        np.minimum.at(front, cell, q[:, 1])
        near = q[:, 1] < front[cell] + .012
        total = np.zeros((n * n, 3))
        np.add.at(total, cell[near], colour[near])
        count = np.bincount(cell[near], minlength=n * n)
        both = (count > 0).reshape(n, n) & (want[..., 3] > 200)
        mine = (total / np.maximum(count, 1)[:, None]).reshape(n, n, 3).astype(np.float32) / 255
        lab = [cv2.cvtColor(c.astype(np.float32), cv2.COLOR_RGB2LAB)[both] for c in (mine, want[..., :3].astype(np.float32) / 255)]
        far.append(round(float(np.linalg.norm(lab[0] - lab[1], axis=1).mean()), 2))
        bright.append([round(float(x[:, 0].mean()), 1) for x in lab[::-1]])
    best = int(np.argmin(far))
    return best, far, bright[best]


def lighter(skin, want, got):
    """The painter often comes out darker than the picture. From 4 steps of lightness on (of 100) its lightness alone is raised by one factor, at most 12 steps on average and a fifth;
    hue and saturation stay. -> (the picture, the factor)"""
    import cv2
    from PIL import Image
    if want - got < 4:
        return skin, 1.
    by = min((got + min(want - got, 12)) / got, 1.2)  # more than a fifth is shine in the picture, not paint; it would turn dark wood grey
    lab = cv2.cvtColor(np.asarray(skin.convert("RGB")).astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    lab[..., 0] = np.minimum(lab[..., 0] * by, 98)
    return Image.fromarray((np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0, 1) * 255 + .5).astype(np.uint8)), round(by, 3)
