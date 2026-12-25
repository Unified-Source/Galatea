"""Blender only: carry a model's real form, shade, worn edges and accepted paint onto the mesh the game uses.

    blender --background --factory-startup --offline-mode --disable-autoexec --python-exit-code 1 -P bake_gear.py -- JOB.json

Two sources, never mixed up:
  accepted   the model you accepted (GLB). Its COLOUR, roughness and metal are the truth. It may have been repainted by
             hand since Galatea made it, so the paint is never taken from the run folder.
  fine       the clean 270,000 to 700,000 triangle shape of the same run (clean/geometry.npz, metres, Z up). Its FORM is the
             truth: dents, planks, folds and edges come from here. Without it the accepted mesh is its own fine shape.
Two ways out:
  light      a new mesh inside the triangle budget with a new layout of its pictures, everything carried onto it
  keep       the accepted mesh, its layout, skin and colour picture stay byte for byte; only relief and shade are carried

Writes OUT/raw.npz (pictures as arrays, top row first), OUT/low.glb (light only), OUT/bake.json. CPU, no network.
"""
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

_spec = importlib.util.spec_from_file_location("apart", str(Path(__file__).resolve().with_name(
    "apart.py")))  # by its place: the folder must not hide Blender's own modules
apart = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(apart)

T0 = time.time()


def coords(me):
    c = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", c)
    return c.reshape(-1, 3)


def tris(me):
    me.calc_loop_triangles()
    f = np.empty(len(me.loop_triangles) * 3, np.int32)
    me.loop_triangles.foreach_get("vertices", f)
    return f.reshape(-1, 3)


def add_mesh(name, v, f):
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(v))
    me.vertices.foreach_set("co", np.asarray(v, np.float32).ravel())
    me.loops.add(f.size)
    me.loops.foreach_set("vertex_index", np.asarray(f, np.int32).ravel())
    me.polygons.add(len(f))
    me.polygons.foreach_set("loop_start", np.arange(0, f.size, 3, dtype=np.int32))
    me.update(calc_edges=True)
    me.validate()
    me.shade_smooth()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def only(ob):
    bpy.ops.object.select_all(action="DESELECT")
    bpy.context.view_layer.objects.active = ob
    ob.select_set(True)


def apply(ob, kind, **kw):
    only(ob)
    m = ob.modifiers.new("m", kind)
    for k, v in kw.items():
        setattr(m, k, v)
    bpy.ops.object.modifier_apply(modifier=m.name)


def loop_uv(me):
    uv = np.empty(len(me.loops) * 2, np.float32)
    me.uv_layers.active.data.foreach_get("uv", uv)
    return uv.reshape(-1, 3, 2)


def density(me, px):
    """pixels per millimetre of every triangle at a px picture, and its area"""
    p = coords(me)[tris(me)]
    area = np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1) / 2
    uv = loop_uv(me)
    a, b = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
    return np.sqrt(np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) / 2 * px * px /
                   np.maximum(area, 1e-15)), area


def filled(me):
    """how much of the picture the skin takes up"""
    uv = loop_uv(me)
    e1, e2 = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
    return float(np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]).sum() / 2)


def pack(me, px, pad):
    """Lay the pieces side by side. A house of roof tiles falls into so many pieces that their margins eat the picture and
    the paint turns to blocks: then narrower margins. Returns the margin taken"""
    for m in [pad] + [w for w in (3, 2) if w < pad]:
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.select_all(action="SELECT")
        bpy.ops.uv.average_islands_scale()
        bpy.ops.uv.pack_islands(rotate=True, margin_method="FRACTION", margin=m / px, shape_method="CONCAVE")
        bpy.ops.object.mode_set(mode="OBJECT")
        if filled(me) > .3:
            break
    return m


def layout(low, px, pad, metres_per_unit):
    """Lay the pictures out: by projection, and for thin things also by its two faces; long pieces are cut across so that
    they lie side by side instead of shrinking to the length of the picture. The one with the most pixels per mm wins."""
    me = low.data
    v, f = coords(me), tris(me)
    size = v.max(0) - v.min(0)
    longest, thin = int(size.argmax()), int(size.argmin())
    area = float(
        (np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1) / 2).sum())
    parts = min(6, max(1, round(size[longest] / math.sqrt(area / .55))))
    centre = v[f].mean(1)[:, longest]
    seg = np.minimum(((centre - v[:, longest].min()) / size[longest] * parts).astype(int), parts - 1)
    tries = [("projection", 1), ("projection", parts)] if parts > 1 else [("projection", 1)]
    if size[thin] < .4 * np.sort(size)[1]:
        tries += [("two faces", 1), ("two faces", parts)] if parts > 1 else [("two faces", 1)]
    best = None
    only(low)
    for way, cut in tries:
        for layer in list(me.uv_layers):
            me.uv_layers.remove(layer)
        me.uv_layers.new(name="UVMap")
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        if way == "two faces":
            import bmesh
            bm = bmesh.from_edit_mesh(me)
            for e in bm.edges:
                n = e.link_faces
                e.seam = len(n) != 2 or (n[0].normal[thin] > 0) != (n[1].normal[thin] > 0)
            bmesh.update_edit_mesh(me)
            bpy.ops.uv.unwrap(method="ANGLE_BASED", margin=.001)
        else:
            bpy.ops.uv.smart_project(angle_limit=1.25, island_margin=.001, correct_aspect=False)
        bpy.ops.object.mode_set(mode="OBJECT")
        uv = loop_uv(me)
        piece = apart.split(uv)  # a sheet folded over itself: its two layers get places of their own
        if cut > 1 or piece.any():
            uv = uv + (seg if cut > 1 else 0 * seg)[:, None, None] * np.array(
                [3., 0.], np.float32) + piece[:, None, None] * np.array([0., 3.], np.float32)
            me.uv_layers.active.data.foreach_set("uv", uv.astype(np.float32).ravel())
        margin = pack(me, px, pad)
        d, a = density(me, px)
        d = d / (metres_per_unit * 1000)
        o = np.argsort(d)
        c = np.cumsum(a[o])
        q = lambda s: float(d[o][np.searchsorted(c, s * c[-1])])
        uv = loop_uv(me)
        row = dict(way=way,
                   cut=cut,
                   cut_apart=int((piece > 0).sum()),
                   twice=round(float((a * apart.shared(uv)[1]).sum() / a.sum()), 4),
                   fill=round(filled(me), 3),
                   margin=margin,
                   px_per_mm=[round(q(s), 2) for s in (.05, .25, .5)])
        print("LAYOUT", row, flush=True)
        ok = np.isfinite(uv).all() and uv.min() > -1e-3 and uv.max() < 1.001
        if ok and (best is None or q(.25) > best[0]):
            best = (q(.25), row, uv.copy())
    if best is None:
        raise ValueError("No usable layout")
    me.uv_layers.active.data.foreach_set("uv", best[2].astype(np.float32).ravel())
    return best[1]


def thickness(tree, low, count=4000):
    """how thin the thing is where it is thin (5 per cent), measured through the fine shape"""
    rng = np.random.default_rng(3)
    me = low.data
    out = []
    for k in rng.integers(0, len(me.polygons), count):
        p = me.polygons[int(k)]
        hit, n, _, _ = tree.find_nearest(p.center)
        if hit is None:
            continue
        r = tree.ray_cast(hit - n * 1e-5, -n)
        if r[3]:
            out.append(r[3])
    return float(np.percentile(out, 5)) if len(out) > 50 else 1e9


def joined(v, f):
    """a GLB cuts its skin at every seam of the layout: one point per place again"""
    key, back = np.unique(np.round(v * 1e5).astype(np.int64), axis=0, return_inverse=True)
    first = np.zeros(len(key), np.int64)
    first[back.ravel()] = np.arange(len(v))
    f = back.ravel()[f]
    return v[first], f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]


def open_edges(f):
    """how many edges have a triangle on one side only: a hole, or a seam that lies open"""
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1).astype(np.int64)
    return int((np.unique(e[:, 0] * (f.max() + 1) + e[:, 1], return_counts=True)[1] == 1).sum())


def settle(v, f, a):
    """size and place of the fine shape on the accepted model, from the skin both still share: a part that was mended, added or
    cut off since moves the box, so the box is only a first guess and the worst third of the points has no say"""
    tree = BVHTree.FromPolygons([Vector(x) for x in v], f.tolist())
    p = a[np.random.default_rng(7).integers(0, len(a), 6000)].astype(np.float64)
    lo, hi, l2, h2 = a.min(0), a.max(0), v.min(0), v.max(0)
    k = float((hi - lo)[2] / (h2 - l2)[2])
    box = (k,
           np.array([(lo[0] + hi[0] - k * (l2[0] + h2[0])) / 2, (lo[1] + hi[1] - k * (l2[1] + h2[1])) / 2,
                     lo[2] - k * l2[2]]))
    best = None
    for k, t in ((1., np.zeros(3)), box):
        for turn in range(25):
            q = np.array([tree.find_nearest(Vector(x))[0] for x in (p - t) / k])
            d = np.linalg.norm(q * k + t - p, axis=1)
            if best is None or np.median(d) < best[0]:
                best = (float(np.median(d)), k, t)
            m = d <= np.percentile(d, 65)
            qm, pm = q[m].mean(0), p[m].mean(0)
            k2 = float(((q[m] - qm) * (p[m] - pm)).sum() / ((q[m] - qm)**2).sum())
            t2 = pm - k2 * qm
            still = abs(k2 - k) < 1e-6 and np.abs(t2 - t).max() < 1e-6
            k, t = k2, t2
            if still or not .5 < k < 2:
                break
    return best[1], best[2]


def of_points(me):
    """layout place of every point (a GLB has one point per place in the layout)"""
    uv, at = np.empty(len(me.loops) * 2, np.float32), np.empty(len(me.loops), np.int32)
    me.uv_layers.active.data.foreach_get("uv", uv)
    me.loops.foreach_get("vertex_index", at)
    out = np.zeros((len(me.vertices), 2))
    out[at] = uv.reshape(-1, 2)
    return out


def follow(v, f, old, acc, a):
    """The accepted model was bent after its run (a figure stood up straight). `old` is the file as the run gave it: same net, same
    layout. Every point's way from old to accepted is known, and the fine shape goes the same way."""
    w, tri = coords(old.data).astype(np.float64), tris(old.data)
    key = lambda u: np.round(u * 1e5).astype(np.int64) @ np.array([1, 1 << 20])
    (ka, ia), (kb, ib) = (np.unique(key(of_points(o.data)), return_index=True) for o in (old, acc))
    first = {int(x): int(y) for x, y in zip(ka, ia)}
    n = np.isin(kb, ka).mean()
    if n < .98:
        raise ValueError("--was is not this model: only %.0f per cent of its layout is the same" % (n * 100))
    to = dict(zip(kb.tolist(), ib.tolist()))
    way, known = np.zeros_like(w), np.zeros(len(w), bool)
    for i, x in enumerate(key(of_points(old.data)).tolist()):
        if x in to:
            way[i], known[i] = a[to[x]] - w[i], True
    tri = tri[known[tri].all(1)]
    k, t = settle(v, f, w)
    v = v * k + t
    tree = BVHTree.FromPolygons([Vector(x) for x in w], tri.tolist())
    hit = [tree.find_nearest(Vector(x)) for x in v]
    p, c = np.array([h[0] for h in hit]), w[tri[[h[2] for h in hit]]]
    e1, e2, q = c[:, 1] - c[:, 0], c[:, 2] - c[:, 0], p - c[:, 0]
    d11, d12, d22, q1, q2 = ((x * y).sum(1) for x, y in ((e1, e1), (e1, e2), (e2, e2), (q, e1), (q, e2)))
    den = np.maximum(d11 * d22 - d12 * d12, 1e-20)
    b1, b2 = (d22 * q1 - d12 * q2) / den, (d11 * q2 - d12 * q1) / den
    g = np.clip(np.c_[1 - b1 - b2, b1, b2], 0, 1)
    g /= g.sum(1, keepdims=True)
    return v + (way[tri[[h[2] for h in hit]]] * g[..., None]).sum(1), k, t, float(
        np.percentile(np.linalg.norm(way[known], axis=1), 95))


def lighter(low, ratio, hardware, pre):
    """fewer triangles; buckles, studs and rings (points on them, metres) keep at least their own number"""
    if not hardware:
        apply(low, "DECIMATE", ratio=ratio, use_collapse_triangulate=True)
        return 0
    from mathutils.kdtree import KDTree
    tree = KDTree(len(hardware["at"]))
    for i, p in enumerate(hardware["at"]):
        tree.insert(Vector(p) * pre, i)
    tree.balance()
    near = lambda me: np.array([tree.find(v.co)[2] for v in me.vertices]) < .004 * pre
    group = low.vertex_groups.new(name="free")
    mine = near(low.data)
    group.add(np.flatnonzero(~mine).tolist(), 1.0, "REPLACE")
    group.add(np.flatnonzero(mine).tolist(), .1,
              "REPLACE")  # weight nought would not be thinned at all, whatever the factor
    whole = low.data
    want, low_, high, factor, count = hardware["triangles"], 0., None, 0., 0
    for _ in range(14):  # the pull that gives them their number, not half the model's
        low.data = whole.copy()
        apply(low,
              "DECIMATE",
              ratio=ratio,
              use_collapse_triangulate=True,
              vertex_group="free",
              vertex_group_factor=factor)
        count = int(near(low.data)[tris(low.data)].all(1).sum())
        print("HARDWARE", round(factor, 5), count, "of", want, flush=True)
        if want <= count <= 1.4 * want or (factor == 0 and count >= want):
            break
        if count < want:
            low_ = factor
        else:
            high = factor
        factor = (low_ +
                  high) / 2 if high is not None and low_ > 0 else high / 8 if high is not None else max(
                      .01, factor * 8)
    return count


def main(job):
    out = Path(job["out"])
    out.mkdir(parents=True, exist_ok=True)
    sizes, keep = job["textures"], job["mode"] == "keep"
    said = {}
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=job["accepted"], merge_vertices=False)
    sc = bpy.context.scene
    meshes = [o for o in sc.objects if o.type == "MESH" and len(o.data.polygons)]
    if len(meshes) != 1 or len(meshes[0].data.materials) != 1:
        raise ValueError("One mesh with one material needed, found %d" % len(meshes))
    acc = meshes[0]
    for m in list(acc.modifiers):
        acc.modifiers.remove(m)  # a skinned model is baked as it stands at rest
    w = acc.matrix_world.copy()
    acc.parent = None
    acc.data.transform(w)
    acc.matrix_world = Matrix.Identity(4)
    points = [(o.name, o.matrix_world.translation.copy()) for o in sc.objects
              if o.type == "EMPTY" and o.name.startswith("point.")]
    a = coords(acc.data)
    lo, hi = a.min(0), a.max(0)
    span = float((hi - lo).max())

    if job.get("fine"):
        d = np.load(job["fine"])
        v, f = d["v"].astype(np.float64), d["f"]
        if job.get("was"):
            there = set(sc.objects)
            bpy.ops.import_scene.gltf(filepath=job["was"], merge_vertices=False)
            old = next(o for o in sc.objects if o not in there and o.type == "MESH" and len(o.data.polygons))
            old.data.transform(old.matrix_world)
            v, k, t, moved = follow(v, f, old, acc, a)
            said["bent_after_the_run_mm"] = round(moved * 1000, 1)
            for o in set(sc.objects) - there:
                bpy.data.objects.remove(o)
        else:
            k, t = settle(v, f, a) if not job.get("hair") else (1.0, np.zeros(3))
            v = v * k + t
        said["fine_scale"], said["fine_shift_mm"] = k, (t * 1000).round(2).tolist()
    else:
        v, f = joined(a.astype(np.float64), tris(acc.data))
    said["fine_triangles"] = int(len(f))
    # does the fine shape still belong to the accepted model? (pieces may have been mended since)
    tree = BVHTree.FromPolygons([Vector(x) for x in v], f.tolist())
    rng = np.random.default_rng(5)
    away = np.array([tree.find_nearest(Vector(x))[3] for x in a[rng.integers(0, len(a), 20000)]]) * 1000
    said["accepted_to_fine_mm"] = [round(float(x), 3) for x in np.percentile(away, [50, 95, 99, 100])]
    said["mended_share"] = round(float((away > job["far_mm"]).mean()), 4)
    if said["mended_share"] > .15:
        raise ValueError("The fine shape is not this model: %.0f per cent of it lies more than %.1f mm off" %
                         (said["mended_share"] * 100, job["far_mm"]))
    fine = add_mesh("fine", v, f)

    pre = 1.0 if keep else 2.0 / span  # small things are laid out at 2 m: Blender's unwrap fails on millimetre faces
    if keep:
        low = acc.copy()
        low.data = acc.data.copy()
        low.name = "low"
        sc.collection.objects.link(low)
    else:
        for o in (fine, acc):
            o.data.transform(Matrix.Scale(pre, 4))
        # the ACCEPTED model gives the outline too: what was mended or cut off since the run stays so. The fine shape gives relief only.
        av, af = joined(a.astype(np.float64), tris(acc.data)) if job.get("fine") else (v, f)
        said["accepted_open_edges"], said["outline"] = open_edges(af), "accepted"
        if job.get("fine") and said["accepted_open_edges"] > .002 * len(af):
            # its pieces only lie side by side; made lighter they gape and the ground shines through. The fine shape is one closed
            # skin: it may give the outline when it is the same thing both ways (nothing mended on, nothing cut off since)
            side = BVHTree.FromPolygons([Vector(x) for x in av], af.tolist())
            gone = np.array([side.find_nearest(Vector(x))[3]
                             for x in v[rng.integers(0, len(v), 20000)]]) * 1000
            said["fine_to_accepted_mm"] = [round(float(x), 3) for x in np.percentile(gone, [50, 95, 99, 100])]
            if max(float((gone > job["far_mm"]).mean()),
                   said["mended_share"]) < .0005 and open_edges(f) < .0005 * len(f):
                av, af, said["outline"] = v, f, "fine"
            elif job.get(
                    "even"
            ):  # a figure has to be one closed skin: the fine shape without what was cut off since
                if said["mended_share"] > .005:
                    raise ValueError(
                        "%.1f per cent of the accepted model is not in the fine shape: a person has to join them first"
                        % (said["mended_share"] * 100))
                off = np.array([side.find_nearest(Vector(x))[3] for x in v]) * 1000 > job["far_mm"]
                drop = off[f].all(1)
                av, af, said["outline"], said["cut_off_share"] = v, f, "fine", round(float(drop.mean()), 4)
        if job.get("even"):  # evenly.py thins it so that it can bend
            import os
            import subprocess
            np.savez(out / "even-in.npz",
                     v=av,
                     f=af,
                     **({
                         "drop": drop
                     } if said["outline"] == "fine" and "cut_off_share" in said else {}))
            subprocess.run([
                job["even"]["python"], "-I", "-B",
                str(Path(__file__).with_name("evenly.py")),
                str(out / "even-in.npz"),
                str(out / "even.npz"),
                str(job["triangles"])
            ],
                           env=dict(os.environ, PYTHONNOUSERSITE="1"),
                           check=True)
            d = np.load(out / "even.npz")
            av, af = d["v"], d["f"]
            (out / "even-in.npz").unlink()
            if said["outline"] == "fine":  # same pose as the accepted model: no point further off it than 1.8 mm
                near = [side.find_nearest(Vector(x)) for x in av]
                to, off = np.array([k[0] for k in near]), np.array([k[3] for k in near])
                wide = off > .0018
                av[wide] = to[wide] + (av[wide] - to[wide]) * (.0018 / off[wide])[:, None]
                said["pulled_back"] = int(wide.sum())
        low = add_mesh("low", av * pre, af)
        n = len(low.data.polygons)
        if n > job["triangles"]:
            said["hardware_triangles"] = lighter(low, (job["triangles"] - 2) / n, job.get("hardware"), pre)
        apply(low, "TRIANGULATE")
        low.data.shade_smooth()
        low.data.set_sharp_from_angle(angle=math.radians(job.get("sharp", 40)))
        said["layout"] = layout(low, min(sizes["colour"], sizes["normal"]), job.get("padding", 6), 1 / pre)
        apply(low, "WEIGHTED_NORMAL", mode="FACE_AREA_WITH_ANGLE", weight=62, keep_sharp=True)
    me = low.data
    unit = 1000 / pre  # millimetres per scene unit
    tree = BVHTree.FromPolygons([Vector(x) for x in v * pre], f.tolist())
    verts = coords(me)
    far = np.array(
        [tree.find_nearest(Vector(x))[3] for x in verts[rng.permutation(len(verts))[:20000]]] +
        [tree.find_nearest(me.polygons[int(k)].center)[3] for k in rng.permutation(len(me.polygons))[:20000]])
    thin = thickness(tree, low)
    reach = float(np.percentile(far, 99.9))
    half = max(thin, .8 / unit) * .49  # never through to the other side
    ray = min(half, 2.2 * reach + .08 / unit)
    rays = {"fine": ray, "acc": ray}
    if not keep:  # the accepted skin may lie further off than the fine one: it has a ray of its own
        side = BVHTree.FromPolygons([Vector(x) for x in coords(acc.data)], tris(acc.data).tolist())
        off = float(
            np.percentile(
                [side.find_nearest(Vector(x))[3] for x in verts[rng.permutation(len(verts))[:20000]]] + [
                    side.find_nearest(me.polygons[int(k)].center)[3]
                    for k in rng.permutation(len(me.polygons))[:20000]
                ], 99.9))
        rays["acc"] = min(half, 2.2 * off + .08 / unit)
        if job.get(
                "even"
        ):  # its even triangles cut corners: the ray starts further out, the first thing it meets is the skin
            rays = {
                k: 2.04 * min(.9 * thin, 1.1 * r + .04 / unit)
                for k, r in (("fine", reach), ("acc", off))
            }
        if job.get("hair"):  # a ray that meets the next lock instead has still met hair
            rays = {k: 2.04 * (1.1 * r + .04 / unit) for k, r in (("fine", reach), ("acc", off))}
        said.update(low_to_accepted_mm=round(off * unit, 3), paint_ray_mm=round(rays["acc"] * unit, 3))
    said.update(triangles=len(me.polygons),
                open_edges=open_edges(joined(verts / pre, tris(me))[1]),
                low_to_fine_mm=[round(float(x) * unit, 3) for x in np.percentile(far, [50, 99, 99.9])],
                thin_mm=round(thin * unit, 2) if thin < 1e8 else None,
                ray_mm=round(ray * unit, 3),
                span_mm=round(span * 1000, 1))

    # ---- bakes
    sc.render.engine = "CYCLES"
    sc.cycles.device, sc.cycles.use_denoising = "CPU", False
    sc.world = bpy.data.worlds.new("w")
    sc.world.light_settings.distance = job["shade_reach"] * span * pre
    target = bpy.data.materials.new("target")
    target.use_nodes = True
    if keep:
        me.materials.clear()
    me.materials.append(target)
    g = target.node_tree

    def shader(ob):
        """an emission that can show one signal of ob's own material"""
        m = ob.data.materials[0] if ob.data.materials else None
        if m is None:
            m = bpy.data.materials.new("plain")
            m.use_nodes = True
            ob.data.materials.append(m)
        nt = m.node_tree
        out_ = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output)
        bs = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
        for link in list(bs.inputs["Normal"].links):
            nt.links.remove(link)
        return nt, out_, bs, nt.nodes.new("ShaderNodeEmission")

    def bake(src, kind, n, samples, colour=False):
        way = rays["acc" if src is acc else "fine"]
        im = bpy.data.images.new("bake", n, n, alpha=False, float_buffer=not colour)
        im.colorspace_settings.name = "sRGB" if colour else "Non-Color"
        t = g.nodes.new("ShaderNodeTexImage")
        t.image = im
        g.nodes.active = t
        bpy.ops.object.select_all(action="DESELECT")
        src.select_set(True)
        low.select_set(True)
        bpy.context.view_layer.objects.active = low
        for o in (acc, fine):
            o.hide_render = o is not src
        sc.cycles.samples = samples
        bpy.ops.object.bake(type=kind,
                            use_selected_to_active=True,
                            cage_extrusion=way * .49,
                            max_ray_distance=way,
                            margin=0,
                            normal_space="TANGENT",
                            normal_r="POS_X",
                            normal_g="POS_Y",
                            normal_b="POS_Z")
        buf = np.empty(n * n * 4, np.float32)
        im.pixels.foreach_get(buf)
        g.nodes.remove(t)
        bpy.data.images.remove(im)
        print("BAKED", src.name, kind, n, round(time.time() - T0), "s", flush=True)
        return buf.reshape(n, n, 4)[::-1, :, :3].copy()

    def faces(nt, glow, src, n):
        """which way the skin looks that the ray met (0..1 a channel). In cloth thinner than the light mesh is off, a ray can start
        between the two sides and meet the lining from behind: it is a hit, but the wrong one"""
        for link in list(glow.inputs["Color"].links):
            nt.links.remove(link)
        look = nt.nodes.new("ShaderNodeNewGeometry")
        half = nt.nodes.new("ShaderNodeVectorMath")
        half.operation = "MULTIPLY_ADD"
        half.inputs[1].default_value = half.inputs[2].default_value = (.5, .5, .5)
        nt.links.new(look.outputs["True Normal"], half.inputs[0])
        nt.links.new(half.outputs[0], glow.inputs["Color"])
        got = bake(src, "EMIT", n, 1)
        for link in list(glow.inputs["Color"].links):
            nt.links.remove(link)
        return got

    raw = {}
    nt, end, bs, glow = shader(fine)
    raw["normal"] = bake(fine, "NORMAL", sizes["normal"], job.get("samples", 8))
    raw["shade"] = bake(fine, "AO", sizes["surface"], job.get("shade_samples", 48))[..., 0]
    nt.links.new(glow.outputs[0], end.inputs["Surface"])
    glow.inputs["Color"].default_value = (1, 1, 1, 1)
    raw["hit_normal"] = bake(fine, "EMIT", sizes["normal"], 1)[..., 0]
    raw["hit_surface"] = bake(fine, "EMIT", sizes["surface"], 1)[..., 0]
    raw["way_normal"], raw["way_surface"] = (faces(nt, glow, fine, sizes[k]) for k in ("normal", "surface"))
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    nt.links.new(geo.outputs["Pointiness"], glow.inputs["Color"])
    raw["edge"] = bake(fine, "EMIT", sizes["surface"], 4)[..., 0]
    if not keep:
        nt, end, bs, glow = shader(acc)
        nt.links.new(glow.outputs[0], end.inputs["Surface"])

        def show(socket):
            for link in list(glow.inputs["Color"].links):
                nt.links.remove(link)
            i = bs.inputs[socket]
            if i.is_linked:
                nt.links.new(i.links[0].from_socket, glow.inputs["Color"])
            else:
                x = i.default_value
                glow.inputs["Color"].default_value = tuple(x) if hasattr(x, "__len__") else (x, x, x, 1)

        show("Base Color")
        raw["colour"] = bake(acc, "EMIT", sizes["colour"], job.get("samples", 8), colour=True)
        show("Roughness")
        raw["rough"] = bake(acc, "EMIT", sizes["surface"], 4)[..., 0]
        show("Metallic")
        raw["metal"] = bake(acc, "EMIT", sizes["surface"], 4)[..., 0]
        for link in list(glow.inputs["Color"].links):
            nt.links.remove(link)
        glow.inputs["Color"].default_value = (1, 1, 1, 1)
        raw["hit_colour"] = bake(acc, "EMIT", sizes["colour"], 1)[..., 0]
        raw["hit_paint"] = bake(acc, "EMIT", sizes["surface"], 1)[..., 0]
        raw["way_colour"], raw["way_paint"] = (faces(nt, glow, acc, sizes[k]) for k in ("colour", "surface"))
    np.savez(out / "raw.npz", **{k: v.astype(np.float16) for k, v in raw.items()})

    if not keep:
        me.transform(Matrix.Scale(1 / pre, 4))
        plain = bpy.data.materials.new(job["id"])
        plain.use_nodes = True
        plain.use_backface_culling = True
        me.materials.clear()
        me.materials.append(plain)
        me.name, low.name = job["id"], job["id"] + "_mesh"
        only(low)
        given = {
            k if k.startswith("point.") else "point." + k: Vector((x, -z, y))
            for k, (x, y, z) in job.get("points", {}).items()
        }
        for name, at in {**dict(points), **given}.items():
            for o in [o for o in sc.objects if o.name == name]:
                bpy.data.objects.remove(o)
            e = bpy.data.objects.new(name, None)
            e.location = at
            sc.collection.objects.link(e)
            e.select_set(True)
        said["points"] = sorted({**dict(points), **given})
        bpy.ops.export_scene.gltf(filepath=str(out / "low.glb"),
                                  export_format="GLB",
                                  use_selection=True,
                                  export_yup=True,
                                  export_apply=True,
                                  export_tangents=True,
                                  export_animations=False,
                                  export_cameras=False,
                                  export_lights=False,
                                  export_extras=False)
    said["seconds"] = round(time.time() - T0, 1)
    (out / "bake.json").write_text(json.dumps(said, indent=1), encoding="utf-8")
    print("BAKE", json.dumps(said), flush=True)


if __name__ == "__main__":
    main(json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text(encoding="utf-8-sig")))
