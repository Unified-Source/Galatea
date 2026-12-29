"""blender -b --factory-startup -P clay.py -- HEAD.npz CAMS.json OUTDIR VIEW,VIEW samples [light front|side] [plain]: the grey head through the solved cameras, on the processor"""
import bpy, sys, json, os, numpy as np
from mathutils import Matrix
from pathlib import Path

HERE = Path(__file__).resolve().parent
H = Path(os.environ["HEAD"])
sys.path.insert(0, str(HERE))
import see as SEE

a = sys.argv[sys.argv.index("--") + 1:]
z = np.load(H / a[0])
cams = json.loads((H / a[1]).read_text())
out = Path(a[2])
views = a[3].split(",")
spp = int(a[4])
light = a[5] if len(a) > 5 else "front"
S = bpy.context.scene
[bpy.data.objects.remove(o) for o in list(bpy.data.objects)]


def mat(n, c, rough=.55, sub=0.):
    m = bpy.data.materials.new(n)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*c, 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Specular IOR Level"].default_value = .35
    return m


GREY, DARK, PALE = mat("skin", (.46, .44, .42)), mat("dark", (.10, .10, .105),
                                                     .42), mat("eye", (.46, .45, .44), .12)


def put(n, v, f, m, flip=False):
    if flip: v, f = v * [-1, 1, 1], f[:, ::-1]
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
    o = bpy.data.objects.new(n, me)
    S.collection.objects.link(o)
    return o


put("head", z["P"], z["F"], GREY)
for k in z.files:
    if k.startswith("v_"):
        n = k[2:]
        v, f = z[k], z["f_" + n]
        m = DARK if n == "dark" else GREY
        if n == "eye":  # iris and pupil as plain greys, by the angle from the front
            m = PALE
            me = put(n, v, f, m)
            q = v[f].mean(1) - (z['ball'] if 'ball' in z.files else np.array([.0312, .0028, -.0107]))
            an = np.degrees(np.arccos(np.clip((q @ z['gaze']) / np.linalg.norm(q, axis=1), -1, 1)))
            i1, i2 = mat("iris", (.045, .045, .047), .1), mat("pupil", (.015, .015, .015), .05)
            me.data.materials.append(i1)
            me.data.materials.append(i2)
            idx = np.where(an < 9.5, 2, np.where(an < 29.5, 1, 0))
            me.data.polygons.foreach_set("material_index", idx.astype("i"))
            o = me.copy()
            o.scale = (-1, 1, 1)
            S.collection.objects.link(o)
            continue
        put(n, v, f, m)
        if n != "mouth": put(n + "_r", v, f, m, True)
hair = os.environ.get("HAIR")
if hair:
    h_ = np.load(H / hair)
    hm = mat("hair", (.165, .060, .026), .48)
    hm.use_backface_culling = False
    put("hair", h_["V"], h_["F"], hm)
S.render.engine = "CYCLES"
S.cycles.device = "CPU"
S.cycles.samples = spp
S.cycles.use_denoising = True
S.render.use_persistent_data = True
S.render.threads_mode = "FIXED"
S.render.threads = 2
S.view_settings.view_transform = "Standard"
w = bpy.data.worlds.new("w")
S.world = w
w.use_nodes = True
bg = w.node_tree.nodes["Background"]
bg.inputs[0].default_value = (.62, .63, .65, 1)
bg.inputs[1].default_value = {
    "front": .55,
    "soft": .50
}.get(light, .18)


def lamp(c, way, size, watt):  # in the camera's own frame: right, up, towards the eye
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


BOX = dict(front=(0, -60, 1024, 1240), half=(0, -60, 1024, 1240), side=(0, -60, 1024, 1240))
for v0 in views:  # VIEW or VIEW:x0,y0,x1,y1:scale (with ; for ,)
    v = v0.split(':')[0]
    c = cams[v]
    part = v0.split(':')[1:]
    tag = v + ('-' + part[0].split(';')[1] if part else '')
    L = [lamp(c, (-.30, .60, 1.5), 1.6, 24),
         lamp(c, (.7, .15, 1.4), 1.4, 10)] if light == 'soft' else [
             lamp(c, (-.5, .7, 1.1), .5, 9), lamp(c, (.8, .1, .9), .8, 3.0)
         ] if light == "front" else [lamp(c, (-1.2, .35, .15), .25, 13)]
    x0, y0, x1, y1 = BOX[v] if not part else map(int, part[0].split(';'))
    W_, H_ = x1 - x0, y1 - y0
    k = float(part[1]) if part else float(__import__('os').environ.get('SIZE', '1'))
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
    S.render.filepath = str(out / f"clay-{tag}-{light}{'-hair' if hair else ''}.png")
    bpy.ops.render.render(write_still=True)
    [bpy.data.objects.remove(x) for x in L]
print("done")
