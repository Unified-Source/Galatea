"""blender -b --factory-startup -P shot.py -- FOLDER OUTDIR VIEW[:x0;y0;x1;y1:scale],.. samples [soft|side]: the head with its skin through the solved cameras, in soft light like the painter's (HAIR=file.npz: stand-in hair)"""
import bpy, sys, json, os, numpy as np
from pathlib import Path

K = Path(__file__).resolve().parent
sys.path.insert(0, str(K))
import see as SEE
from mathutils import Matrix

a = sys.argv[sys.argv.index("--") + 1:]
H = Path(a[0])
out = Path(a[1])
out.mkdir(parents=True, exist_ok=True)
z = np.load(H / "head.npz")
cams = json.loads((H / "cams.json").read_text())
spp = int(a[3])
light = a[4] if len(a) > 4 else "soft"
S = bpy.context.scene
EYE = z["ball"] if "ball" in z.files else np.array([.0312, .0028, -.0107])  # the middle of the eyeball, as in parts.py
[bpy.data.objects.remove(o) for o in list(bpy.data.objects)]


def mat(n, c=(.5, .5, .5), rough=.5, pic=None, sss=0., spec=.35, coat=0.):
    m = bpy.data.materials.new(n)
    m.use_nodes = True
    t = m.node_tree
    b = t.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*c, 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Specular IOR Level"].default_value = spec
    b.inputs["Coat Weight"].default_value = coat
    b.inputs["Coat Roughness"].default_value = .03
    if sss:
        b.inputs["Subsurface Weight"].default_value = sss
        b.inputs["Subsurface Radius"].default_value = (1, .35, .2)
        b.inputs["Subsurface Scale"].default_value = .0025
    if pic and Path(pic).exists():
        i = t.nodes.new("ShaderNodeTexImage")
        i.image = bpy.data.images.load(str(pic))
        i.interpolation = "Cubic"
        t.links.new(i.outputs[0], b.inputs["Base Color"])
    return m


def put(n, v, f, m, uv=None, tf=None, flip=False):
    if flip:
        v, f = v * [-1, 1, 1], f[:, ::-1]
        tf = tf[:, ::-1] if tf is not None else None
    me = bpy.data.meshes.new(n)
    me.vertices.add(len(v))
    me.vertices.foreach_set("co",
                            np.asarray(v, "f").ravel())
    me.loops.add(f.size)
    me.loops.foreach_set("vertex_index",
                         np.asarray(f, "i").ravel())
    me.polygons.add(len(f))
    me.polygons.foreach_set("loop_start", np.arange(0, f.size, 3, dtype="i"))
    me.polygons.foreach_set("loop_total", np.full(len(f), 3, "i"))
    me.update(calc_edges=True)
    me.polygons.foreach_set("use_smooth", np.ones(len(f), bool))
    me.materials.append(m)
    if uv is not None:
        u = me.uv_layers.new(name="u")
        w = np.asarray(uv[f if tf is None else tf], "f").reshape(-1, 2).copy()
        w[:, 1] = 1 - w[:, 1]
        u.data.foreach_set("uv", w.ravel())
    o = bpy.data.objects.new(n, me)
    S.collection.objects.link(o)
    return o


sf = np.load(H / "surf.npz")
SK = mat("skin",
         rough=.48,
         pic=H / ("skin-scalp.png" if (H / "skin-scalp.png").exists() else "skin.png"),
         sss=.25)
put("head", z["P"], sf["F"], SK, sf["u"], sf["T"])
WET, DARK, EYEM = mat("wet", (.52, .20, .16), .2), mat("dark", (.06, .012, .010), .5), mat("eye",
                                                                                           rough=.35,
                                                                                           pic=H / "eye.png",
                                                                                           coat=1.,
                                                                                           spec=.2)
LK = np.load(H / "looks.npz") if (H / "looks.npz").exists() else {}

for k in z.files:
    if not k.startswith("v_"): continue
    n = k[2:]
    v, f = z[k], z["f_" + n]
    if n == "eye":
        gz = z["gaze"]
        x_ = np.cross([0, 1, 0], gz)
        x_ /= np.linalg.norm(x_)
        y_ = np.cross(gz, x_)
        q = v - EYE
        q = q / np.linalg.norm(q, axis=1, keepdims=True)
        an = np.degrees(np.arccos(np.clip(q @ gz, -1, 1)))
        ph = np.arctan2(q @ y_, q @ x_)
        r = np.minimum(an / 29.5 * .30, .497)
        uv = np.c_[.5 + r * np.cos(ph), .5 - r * np.sin(ph)]
        f = f[(an[f] < 48.8).all(1)] if a[2] == 'ao' else f
        put(n, v, f, EYEM, uv)
        # the shade: only the ball's front has a place of its own in the picture, the back folds over it
        put(n + "_r", v, f, EYEM, uv, flip=True)
        continue
    m = DARK if n == 'mouth' else WET
    uv = LK['uv_' + n] if 'uv_' + n in LK else None
    tf = None
    if uv is not None and n == 'dark':
        uv = np.r_[uv, uv + [1., 0]]
        tf = f.copy()
        wide = np.ptp(uv[f][:, :, 0], axis=1) > .5
        tf[wide] = np.where(uv[f[wide]][:, :, 0] < .5, f[wide] + len(v), f[wide])
    put(n, v, f, m, uv, tf)
    if n != "mouth": put(n + "_r", v, f, m, uv, tf, flip=True)
for extra in (H / 'hairs.npz', ):
    if not extra.exists() or a[2] == 'ao': continue
    h = np.load(extra)
    for n in [k[2:] for k in h.files if k.startswith("v_")]:
        m = mat(n, rough=.7, spec=.12)
        t = m.node_tree
        at = t.nodes.new("ShaderNodeVertexColor")
        at.layer_name = "c"
        t.links.new(at.outputs[0], t.nodes["Principled BSDF"].inputs["Base Color"])
        o = put(n, h["v_" + n], h["f_" + n], m)
        c = o.data.color_attributes.new("c", "FLOAT_COLOR", "POINT")
        c.data.foreach_set("color", np.c_[h["c_" + n], np.ones(len(h["c_" + n]))].astype("f").ravel())
if a[2] == "ao":  # shade in the folds, for the light head's picture: shot.py -- FOLDER OUT ao 48 -> ao-head.png, ao-eye.png
    S.render.engine = "CYCLES"
    S.cycles.device = "CPU"
    S.cycles.samples = spp
    S.render.threads_mode = "FIXED"
    S.render.threads = int(os.environ.get("THREADS", "2"))
    w = bpy.data.worlds.new("w")
    S.world = w
    w.light_settings.distance = .045
    S.render.bake.margin = 8
    for n, size in (("head", 1024), ("eye", 256)):
        o = bpy.data.objects[n]
        i = bpy.data.images.new("ao", size, size)
        t = o.data.materials[0].node_tree
        x = t.nodes.new("ShaderNodeTexImage")
        x.image = i
        t.nodes.active = x
        [q.select_set(False) for q in bpy.data.objects]
        o.select_set(True)
        bpy.context.view_layer.objects.active = o
        bpy.ops.object.bake(type="AO")
        i.filepath_raw = str(out / f"ao-{n}.png")
        i.file_format = "PNG"
        i.save()
    print("done")
    sys.exit()
hair = os.environ.get("HAIR")
cams.setdefault("back", [np.pi, 0, 0, 4454, 512, 604, .35])
cams.setdefault("tall", [0, 0, 0, 4454, 512, 604, .35])
cams.setdefault("left", [np.pi / 2, 0, 0, 4454, 512, 604, .35])
cams.setdefault("behind", [2.4, 0, 0, 4454, 512, 604, .35])
if hair:
    h_ = np.load(hair)
    hm = mat("hair", (.20, .052, .016), .48)
    if "U2" in h_.files:  # strands: tone from the strand and the picture of hairs
        t = hm.node_tree
        b = t.nodes["Principled BSDF"]
        b.inputs["Roughness"].default_value = .42
        b.inputs["Specular IOR Level"].default_value = .45
        at = t.nodes.new("ShaderNodeVertexColor")
        at.layer_name = "c"
        mx = t.nodes.new("ShaderNodeMix")
        mx.data_type = "RGBA"
        mx.blend_type = "MULTIPLY"
        mx.inputs[0].default_value = 1.
        i = t.nodes.new("ShaderNodeTexImage")
        i.image = bpy.data.images.load(os.environ["HAIRS"])
        i.image.colorspace_settings.name = "Non-Color"
        i.image.alpha_mode = "CHANNEL_PACKED"
        se = t.nodes.new("ShaderNodeSeparateColor")
        t.links.new(i.outputs[0], se.inputs[0])
        rp = t.nodes.new("ShaderNodeMapRange")
        rp.inputs[3].default_value = .35
        rp.inputs[4].default_value = 1.5
        t.links.new(se.outputs[0], rp.inputs[0])
        t.links.new(at.outputs[0], mx.inputs[6])
        t.links.new(rp.outputs[0], mx.inputs[7])
        t.links.new(mx.outputs[2], b.inputs["Base Color"])
        g_ = t.nodes.new("ShaderNodeMath")
        g_.operation = "GREATER_THAN"
        g_.inputs[1].default_value = .4
        t.links.new(i.outputs[1], g_.inputs[0])
        t.links.new(g_.outputs[0], b.inputs["Alpha"])
        o = put("hair", h_["V"], h_["F"], hm, h_["U"])
        k_ = .45 + .9 * h_["U2"][:, 1:]
        c_ = np.array([.27, .062, .017]) * k_ * (h_["O"][:, None] if "O" in h_.files else 1)
        c = o.data.color_attributes.new("c", "FLOAT_COLOR", "POINT")
        c.data.foreach_set("color", np.c_[c_, np.ones(len(c_))].astype("f").ravel())
        o.data.normals_split_custom_set_from_vertices(h_["N"].tolist()) if hasattr(
            o.data, "normals_split_custom_set_from_vertices") else None
        S.cycles.transparent_max_bounces = 24
    else:
        put("hair", h_["V"], h_["F"], hm)
S.render.engine = "CYCLES"
S.cycles.device = "CPU"
S.cycles.samples = spp
S.cycles.use_denoising = True
S.render.use_persistent_data = True
S.render.threads_mode = "FIXED"
S.render.threads = int(os.environ.get("THREADS", "2"))
S.view_settings.view_transform = "Standard"
w = bpy.data.worlds.new("w")
S.world = w
w.use_nodes = True
bg = w.node_tree.nodes["Background"]
bg.inputs[0].default_value = (.62, .63, .65, 1)
bg.inputs[1].default_value = .62 if light == "soft" else .2


def lamp(c, way, size, watt):
    R = SEE.rot(*c[:3])
    p = np.array(way) @ R
    d = p / np.linalg.norm(p)
    l = bpy.data.lights.new("l", "AREA")
    l.size = size
    l.energy = watt
    o = bpy.data.objects.new("l", l)
    S.collection.objects.link(o)
    x = np.cross([0, 1, 0], d)
    x /= np.linalg.norm(x)
    y = np.cross(d, x)
    o.matrix_world = Matrix(np.r_[np.c_[x, y, d, p], [[0, 0, 0, 1]]].tolist())
    return o


for v0 in a[2].split(","):
    q = v0.split(":")
    v = q[0]
    c = cams[v]
    x0, y0, x1, y1 = map(int, q[1].split(";")) if len(q) > 1 else (0, 0, 1024, 1250)
    k = float(q[2]) if len(q) > 2 else 1.
    W_, H_ = x1 - x0, y1 - y0
    L = [lamp(c, (-.30, .60, 1.5), 1.6, 26),
         lamp(c, (.7, .15, 1.4), 1.4, 11)] if light == "soft" else [lamp(c, (-1.2, .35, .15), .25, 14)]
    D = 1 / c[6]
    F = c[3] * D
    R = SEE.rot(*c[:3])
    cam = bpy.data.cameras.new("c")
    cam.sensor_fit = "HORIZONTAL"
    cam.sensor_width = 36
    cam.lens = 36 * F / W_
    cam.shift_x = ((x0 + x1) / 2 - c[4]) / W_
    cam.shift_y = -((y0 + y1) / 2 - c[5]) / W_
    cam.clip_start = .01
    o = bpy.data.objects.new("c", cam)
    S.collection.objects.link(o)
    pos = R[2] * D
    o.matrix_world = Matrix(np.r_[np.c_[R[0], R[1], R[2], pos], [[0, 0, 0, 1]]].tolist())
    S.camera = o
    S.render.resolution_x, S.render.resolution_y = int(W_ * k), int(H_ * k)
    S.render.filepath = str(out / f"{v}{'-' + q[1].split(';')[1] if len(q) > 1 else ''}-{light}.png")
    bpy.ops.render.render(write_still=True)
    [bpy.data.objects.remove(l) for l in L]
print("done")
