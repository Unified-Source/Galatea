"""The two steps that need the graphics card. Each runs once, in a process of its own, with the Python that `setup models` made.

    engine.py shape FOLDER       picture.png -> geometry.npz (fine, closed, standing, in metres) and paint.npz (the same with fewer triangles)
    engine.py paint FOLDER       paint.npz and picture.png -> painted.glb (colour, metal, roughness)

Props and buildings: four level pictures through Pixal3D's model for several, then TRELLIS.2 at 1536 over that form (four.py). With one picture only: Pixal3D alone, and the back is a guess. Creatures: TRELLIS.2 first, which knows how a body goes on where the picture does
not show it, then Pixal3D over that shape. A creature with pictures of its other sides (picture-back.png, -left, -right): TRELLIS.2 alone (sides.py). The paint is TRELLIS.2 for all. Nothing here can reach the network.
"""
import gc
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
FINE, PAINT = 700_000, 100_000
PLAIN = dict(angle=.34379546, distance=3.)  # for a thing pictured the usual way, from some distance
VIEW = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]  # Pixal3D's grid as the camera sees it


def offline(event, args):
    if event in ("socket.connect", "socket.sendto", "socket.getaddrinfo"):
        raise PermissionError("Galatea makes models without the network; something tried to reach it")


def ready(models):
    import stand_ins
    sys.addaudithook(offline)
    stand_ins.install(models)
    sys.path.insert(0, str(models / "code"))
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("REFUSED: PyTorch finds no NVIDIA card")
    torch.cuda.set_per_process_memory_fraction(.93)  # over that Windows moves the rest to the computer's own memory without a word, and everything crawls; with a limit PyTorch clears up instead
    torch.cuda.reset_peak_memory_stats()
    return torch


def pipeline(models, pixal):
    from trellis2.pipelines.trellis2_image_to_3d import Trellis2ImageTo3DPipeline
    home = models / ("TencentARC/Pixal3D" if pixal else "microsoft/TRELLIS.2-4B")
    p = Trellis2ImageTo3DPipeline.from_pretrained(str(home), keep_models_loaded=False, isPixal3D=pixal)
    p.low_vram = True
    if pixal:
        import naf
        from trellis2.trainers.flow_matching.mixins import image_conditioned_proj as way

        def sharpener(self):
            if self.naf_model is None:
                self.naf_model = naf.load(next(self.model.parameters()).device, models)

        for c in vars(way).values():
            if isinstance(c, type) and "_load_naf" in vars(c):
                c._load_naf = sharpener

    def none(*a, **k):
        raise PermissionError("no camera model: its licence does not allow commercial use")

    p.load_moge_model = none
    p.cuda()
    return p


def no_card(draw, tries=6):
    """now and then the first rough reading of a creature is a flat card with the picture on it: that one is drawn again (seconds, against minutes for the rest)"""
    import numpy as np

    def again(*a, **k):
        for i in range(tries):
            cells = draw(*a, **k)
            wide = np.ptp(np.asarray(cells.cpu() if hasattr(cells, "cpu") else cells)[:, 1:], axis=0) + 1
            if wide.min() > .2 * wide.max():
                break
            print(f"a flat card ({' x '.join(str(int(x)) for x in wide)} cells); drawn again", flush=True)
        return cells

    return again


def near_of(torch, v, f):
    import cumesh
    tree = cumesh.cuBVH(v, f.int())

    def nearest(points):
        d, who, w = tree.unsigned_distance(points, return_uvw=True)
        return d, (v[f[who.long()].long()] * w[..., None]).sum(1)

    return nearest


def fewer(torch, v, f, n):
    import cumesh
    if len(f) <= n:
        return v, f
    m = cumesh.CuMesh()
    m.init(torch.from_numpy(v).float().cuda(), torch.from_numpy(f).int().cuda())
    m.simplify(n)
    v, f = m.read()
    return v.cpu().numpy(), f.cpu().numpy()


def tidy(torch, v, f, standing=False):
    """-> the closed fine skin, z up"""
    import solid
    import upright
    v, f = v.float().cuda(), f.long().cuda()
    nearest = near_of(torch, v, f)
    v, f, step = solid.close(v, f, nearest, standing=standing)
    v = solid.soften(v, f)
    v, f, lost = upright.drop(v.cpu().numpy(), f.cpu().numpy())
    v, f = fewer(torch, v, f, FINE)
    v, f, more = upright.drop(v, f)
    return v.astype("f8"), f.astype("i4"), lost + more


def others(at, job):
    from PIL import Image
    return {n: Image.open(at / f"picture-{n}.png") for n in job.get("sides", {})}


def look_at(torch, p, at, job, sharp):
    if job.get("sides"):
        import sides
        from trellis2.pipelines.samplers.flow_euler import FlowEulerSampler
        sides.look(torch, p, FlowEulerSampler, others(at, job), sharp)


def shape(torch, at, job, models):
    import numpy as np
    from PIL import Image
    import camera
    import upright
    im = Image.open(at / "picture.png")
    cam = dict(PLAIN, azimuth=0, elevation=0)
    first = None
    if job.get("level"):
        return four_sided(torch, at, job, models, im)
    with torch.inference_mode():
        if job["kind"] == "creature":
            p = pipeline(models, False)
            look_at(torch, p, at, job, 3.)
            p.sample_sparse_structure = no_card(p.sample_sparse_structure)
            m, = p.run(im, seed=job["seed"], pipeline_type="1024_cascade", preprocess_image=True, generate_texture_slat=False, pbar=sys.modules["comfy.utils"].ProgressBar(6))
            if job.get("sides"):
                return finish(torch, at, job, cam, len(m.faces), *tidy(torch, m.vertices, m.faces))
            first, f, _ = tidy(torch, m.vertices, m.faces)
            del p, m
            torch.cuda.empty_cache()
            cam = camera.fit(first, np.array(im.getchannel("A")))
            print("seen from", cam, flush=True)
            np.savez(at / "first.npz", v=first.astype("f4"), f=f)
        p = pipeline(models, True)
        if first is not None:
            follow(torch, p, camera.turned(first, cam["azimuth"], cam["elevation"]) @ np.array(VIEW), f)
        m, = p.run_pixal3d(im, dict(camera_angle_x=cam["angle"], distance=cam["distance"], mesh_scale=1.), seed=job["seed"], preprocess_image=True,
                           pipeline_type="1024_cascade", generate_texture_slat=False)
    way = torch.tensor(np.array(VIEW).T @ camera.basis(cam["azimuth"], cam["elevation"]), device="cuda", dtype=torch.float32)
    v, f, lost = tidy(torch, m.vertices.cuda().float() @ way, m.faces)
    v = camera.turned(v, round(cam["azimuth"] / 90) * 90, 0)  # the side the picture shows is the front
    return finish(torch, at, job, cam, len(m.faces), v, f, lost)


def four_sided(torch, at, job, models, im):
    import numpy as np
    from PIL import Image
    import camera
    import four
    cut = {k: Image.open(at / f"level-{k}.png") for k in four.ORDER}
    with torch.inference_mode():
        p = pipeline(models, True)
        four.see_all(torch, p, models, cut)
        m, = p.run_pixal3d(im, dict(camera_angle_x=four.ANGLE, distance=1., mesh_scale=1.), seed=job["seed"], pipeline_type="1024_cascade", generate_texture_slat=False)
        v, f, _ = tidy(torch, m.vertices.cuda().float() @ torch.tensor(np.array(VIEW).T, device="cuda", dtype=torch.float32), m.faces, True)
        np.savez(at / "first.npz", v=v.astype("f4"), f=f)
        del p, m
        gc.collect()  # see_all ties the pipeline to itself; without this the first networks stay on the card, and the next step takes four times as long
        torch.cuda.empty_cache()
        p = pipeline(models, False)
        m = four.refine(torch, p, v, f, im, job["seed"])
        v, f, lost = tidy(torch, m.vertices, m.faces, True)
    cam = camera.fit(v, np.array(im.getchannel("A")), front=True)
    return dict(finish(torch, at, job, cam, len(m.faces), v, f, lost), agree=four.outlines(v, cut))


def finish(torch, at, job, cam, raw, v, f, lost):
    import numpy as np
    import upright
    v, stood = upright.stand(v, look=job["kind"] != "creature")
    axis, metres = job["size"]
    v *= metres / (np.ptp(v[:, "xyz".index(axis)]) if axis != "all" else np.ptp(v, axis=0).max())
    pv, pf, _ = upright.drop(*fewer(torch, v, f, PAINT), 5e-5)  # fewer triangles can cut a sliver loose; small real parts are larger
    np.savez(at / "geometry.npz", v=v.astype("f4"), f=f)
    np.savez(at / "paint.npz", v=pv.astype("f4"), f=pf.astype("i4"))
    return dict(raw_triangles=raw, bits_dropped=lost, camera=cam, standing=stood, size_m=[round(float(x), 3) for x in np.ptp(v, axis=0)], **upright.pieces(v, f))


def follow(torch, p, v, f):
    """Pixal3D's own first guess is left out; the cells the first shape fills take its place"""
    import o_voxel
    import numpy as np
    box = [[-.5] * 3, [.5] * 3]
    cells = o_voxel.convert.mesh_to_flexible_dual_grid(torch.from_numpy(np.ascontiguousarray(v)).float(), torch.from_numpy(np.ascontiguousarray(f)).long(), grid_size=512, aabb=box,
                                                       face_weight=1., boundary_weight=.2, regularization_weight=1e-2)[0]
    cells = torch.unique((cells.cpu().int() // 16).clamp(0, 31), dim=0)
    cells = torch.cat([torch.zeros_like(cells[:, :1]), cells], 1).contiguous()
    p.load_pixal3d_image_cond_ss = p.load_sparse_structure_model = p.unload_sparse_structure_model = lambda: None
    p.get_proj_cond_ss = lambda *a, **k: {}
    p.sample_sparse_structure = lambda *a, **k: cells


def no_black(picture, least=12):
    """dark iron and dark hollows come out as nought; nothing real is that black, and an engine's light could never show it"""
    return picture.point([round(least + x * (255 - least) / 255) for x in range(256)] * 3)


def paint(torch, at, job, models):
    import numpy as np
    import trimesh
    from PIL import Image
    from unittest.mock import patch
    from trellis2 import models as nets
    from trellis2.pipelines import Trellis2TexturingPipeline
    from trellis2.pipelines.trellis2_texturing import image_feature_extractor, rembg
    home = models / "microsoft/TRELLIS.2-4B"
    book = "texturing_pipeline.json"
    names = json.loads((home / book).read_text(encoding="utf-8"))["args"]["models"]
    dino = image_feature_extractor.DinoV3FeatureExtractor
    here = str(models / "facebook/dinov3-vitl16-pretrain-lvd1689m")
    with patch.object(image_feature_extractor, "DinoV3FeatureExtractor", lambda model_name, **k: dino(model_name=here, **k)), \
            patch.object(rembg, "BiRefNet", lambda **k: None):  # the background remover named there is not free to use; the picture comes cut out
        p = Trellis2TexturingPipeline.from_pretrained(str(home), config_file=book)
    for k in ("shape_slat_encoder", "tex_slat_flow_model_1024", "tex_slat_decoder"):
        if p.models.get(k) is None:
            p.models[k] = nets.from_pretrained(str(home / names[k])).eval()
    p.cuda()
    look_at(torch, p, at, job, 5.)
    d = np.load(at / "paint.npz")
    v = d["v"][:, [0, 2, 1]] * [1, 1, -1]  # y up, as in a GLB
    middle, large = (v.max(0) + v.min(0)) / 2, np.ptp(v, axis=0).max()
    tries, im = 3 if job.get("level") else 1, Image.open(at / "picture.png")
    names = [at / (f"painted-{i}.glb" if tries > 1 else "painted.glb") for i in range(tries)]
    for i, name in enumerate(names):
        with torch.inference_mode():
            got = p.run(trimesh.Trimesh(v, d["f"], process=False), im, seed=job["seed"] + i, resolution=1024, texture_size=job["pictures"])
        out = painted(got, job["name"], large, middle)
        trimesh.Scene({job["name"]: out}).export(str(name))
    if tries == 1:
        return dict(triangles=len(out.faces), pictures=job["pictures"])
    import four
    best, far, (want, got) = four.nearest_paint(torch, names, im, json.loads((at / "shape.json").read_text(encoding="utf-8"))["camera"])
    g = trimesh.load(names[best], process=False)
    thing, = g.geometry.values()
    thing.visual.material.baseColorTexture, by = four.lighter(thing.visual.material.baseColorTexture, want, got)
    g.export(str(at / "painted.glb"))
    for name in names:
        name.unlink(missing_ok=True)
    return dict(triangles=len(out.faces), pictures=job["pictures"], paint_seed=job["seed"] + best, colour_off_lab=far, lightness=dict(picture=want, painted=got, raised_by=by))


def painted(got, name, large, middle):
    import numpy as np
    import trimesh
    import upright
    m = got.visual.material
    skin = trimesh.visual.material.PBRMaterial(name=name, baseColorTexture=no_black(m.baseColorTexture.convert("RGB")), metallicRoughnessTexture=m.metallicRoughnessTexture,
                                               metallicFactor=1., roughnessFactor=1., doubleSided=False)
    v = np.asarray(got.vertices) * large / .99999 + middle
    return trimesh.Trimesh(v, got.faces, vertex_normals=upright.normals(v, np.asarray(got.faces)), process=False,  # the ones it brings point anywhere
                           visual=trimesh.visual.TextureVisuals(uv=got.visual.uv, material=skin))


def main(word, folder, models):
    t = time.time()
    at = Path(folder)
    job = json.loads((at / "order.json").read_text(encoding="utf-8"))
    torch = ready(Path(models))
    facts = dict(shape=shape, paint=paint)[word](torch, at, job, Path(models))
    facts.update(seconds=round(time.time() - t), card=torch.cuda.get_device_name(), card_memory_gb=round(torch.cuda.max_memory_reserved() / 1e9, 1))
    if os.environ.get("GALATEA_LOADED"):  # which packages did this run really use? for the licence table
        roots = sorted({m.partition(".")[0] for m, x in list(sys.modules.items()) if x is not None and "site-packages" in str(getattr(x, "__file__", ""))})
        facts["packages"] = roots
    (at / (word + ".json")).write_text(json.dumps(facts, indent=1), encoding="utf-8")
    print("DONE", word, facts, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:4])
