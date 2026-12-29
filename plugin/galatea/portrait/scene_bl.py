"""The portrait in Blender's Cycles: skin, eyes, lashes and real hair curves, seen through the cameras of the three pictures, and from behind.

    blender -b --factory-startup -P scene_bl.py -- HEAD OUT VIEWS SAMPLES THREADS SCALE [blend] [abc] [shade] [light=NAME,NAME] [only]
VIEWS: front,half,side,back, each with or without a frame: front:x0;y0;x1;y1 in points of the canvas (pictures.py).
blend: OUT/portrait.blend with everything packed.  abc: OUT/hair.abc, all hairs as Alembic curves (metres, y up), for engines with strand hair.  shade: OUT/shade.png for maps.py.
light: the views once more under other lights (LIGHTS), as OUT/VIEW-NAME.png. Skin that is right only in the light it was matched in is not right. only: without the studio's light, which is there already.
The environment variable GALATEA_RENDER_CARD, a part of a graphics card's name, renders on that card; without it the processor does.
"""
import json
import os
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "heads")]
import see as SEE

H, OUT, VIEWS, SPP, THREADS, SCALE, *MORE = sys.argv[sys.argv.index("--") + 1:]
H, OUT = Path(H), Path(OUT)
LEFT, TOP = 360, 480  # as in pictures.py, which needs packages Blender does not have
D = np.load(H / "portrait/portrait.npz")
FACTS = json.loads((H / "portrait/facts.json").read_text())
WHO = json.loads((H / "character.json").read_text(encoding="utf-8")).get("portrait", {})
[bpy.data.objects.remove(o) for o in list(bpy.data.objects)]
S = bpy.context.scene


def mesh(name, v, f, mat, uv=None, n=None, flip=False, **values):
    v, f = np.asarray(v, "f4"), np.asarray(f, "i4")
    if flip:
        v, f = v * np.float32([-1, 1, 1]), f[:, ::-1]
        uv = uv[:, ::-1] if uv is not None and uv.ndim == 3 else uv
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(v))
    me.vertices.foreach_set("co", v.ravel())
    me.loops.add(f.size)
    me.loops.foreach_set("vertex_index", np.ascontiguousarray(f).ravel())
    me.polygons.add(len(f))
    me.polygons.foreach_set("loop_start", np.arange(0, f.size, 3, dtype="i4"))
    me.polygons.foreach_set("loop_total", np.full(len(f), 3, "i4"))
    me.update(calc_edges=True)
    me.polygons.foreach_set("use_smooth", np.ones(len(f), bool))
    if uv is not None:
        w = np.array(uv if uv.ndim == 3 else uv[f], "f4").reshape(-1, 2)
        w[:, 1] = 1 - w[:, 1]
        me.uv_layers.new(name="skin").uv.foreach_set("vector", w.ravel())
    for k, a in values.items():
        if a.ndim == 2:
            me.color_attributes.new(k, "FLOAT_COLOR", "POINT").data.foreach_set("color", np.c_[a, np.ones(len(a))].astype("f4").ravel())
        else:
            me.attributes.new(k, "FLOAT", "POINT").data.foreach_set("value", np.asarray(a, "f4"))
    if n is not None:
        me.normals_split_custom_set_from_vertices((n * [-1, 1, 1] if flip else n).tolist())
    me.materials.append(mat)
    o = bpy.data.objects.new(name, me)
    S.collection.objects.link(o)
    return o


class Nodes:
    """a material's nodes, said shortly"""

    def __init__(s, name, **principled):
        s.m = bpy.data.materials.new(name)
        s.m.use_nodes = True
        s.t = s.m.node_tree
        s.b = s.t.nodes.get("Principled BSDF")
        s.set(s.b, **principled)

    def set(s, node, **values):
        for k, x in values.items():
            i = node.inputs[int(k[1:]) if k[0] == "_" else k.replace("_", " ")]
            if isinstance(x, bpy.types.NodeSocket):
                s.t.links.new(x, i)
            else:
                i.default_value = (*x, 1) if isinstance(x, (list, tuple)) and len(x) == 3 and i.type == "RGBA" else x

    def add(s, kind, out=0, how=None, **values):
        n = s.t.nodes.new("ShaderNode" + kind)
        for k, x in (how or {}).items():
            setattr(n, k, x)
        s.set(n, **values)
        return n.outputs[out]

    def picture(s, path, data=False):
        im = bpy.data.images.load(str(path))
        if data:
            im.colorspace_settings.name = "Non-Color"
        return s.add("TexImage", how=dict(image=im, interpolation="Cubic"))

    def value(s, name):
        return s.add("Attribute", 2, dict(attribute_name=name))

    def shade(s):
        return s.add("Attribute", 0, dict(attribute_name="shade"))

    def math(s, kind, a, b=0., clamp=False):
        return s.add("Math", how=dict(operation=kind, use_clamp=clamp), _0=a, _1=b)

    def mix(s, share, a, b, how="MIX"):
        return s.add("MixRGB", how=dict(blend_type=how), _0=share, _1=a, _2=b)


hair_colour = [float(c) for c in FACTS["colours"].get("hair", FACTS["colours"]["brows"])]
own_colour = "color" in WHO.get("hair", {})
MAPS = H / "portrait/maps"  # maps.py; nothing of the skin or the eye is made up here
SK = Nodes("skin", Subsurface_Scale=.001, Subsurface_Anisotropy=.8, Coat_IOR=1.45, Sheen_Weight=.06, Sheen_Roughness=.45)  # the sheen is the down on a cheek
SK.b.subsurface_method = "RANDOM_WALK_SKIN"
SK.b.inputs["Subsurface Radius"].default_value = (3.67, 1.37, .68)  # mm that red, green and blue light goes through skin, as measured by Jensen and others in 2001
plain = lambda k: SK.picture(MAPS / f"skin-{k}.png", True)
parts = SK.t.nodes.new("ShaderNodeSeparateColor")
SK.t.links.new(plain("orm"), parts.inputs[0])
PORES = bpy.data.images.load(str(MAPS / "pores.png"))
PORES.colorspace_settings.name = "Non-Color"


def grain(size):
    """the depth in the repeating picture of pores, laid so that it repeats every size metres"""
    tile = SK.t.nodes.new("ShaderNodeVectorMath")
    tile.operation = "SCALE"
    tile.inputs["Scale"].default_value = 1 / size
    SK.t.links.new(SK.add("TexCoord", 3), tile.inputs[0])
    pore = SK.t.nodes.new("ShaderNodeTexImage")
    pore.image, pore.projection, pore.projection_blend = PORES, "BOX", .35
    SK.t.links.new(tile.outputs[0], pore.inputs[0])
    deep = SK.t.nodes.new("ShaderNodeSeparateColor")
    SK.t.links.new(pore.outputs[0], deep.inputs[0])
    return deep.outputs[2]


relief = SK.add("NormalMap", how=dict(uv_map="skin"), Strength=float(WHO.get("relief", 1.)), Color=plain("normal"))
skin_way = SK.add("Bump", Strength=SK.math("MULTIPLY", parts.outputs[2], .9), Distance=.00016, Height=grain(.030), Normal=relief)  # pores break both shines
SK.set(SK.b, Base_Color=SK.picture(MAPS / "skin-colour.png"), Roughness=plain("roughness"), Coat_Weight=SK.math("MULTIPLY", plain("oil"), float(WHO.get("oil", 1.))), Coat_Roughness=SK.math("MULTIPLY", plain("roughness"), .75),
       Coat_Normal=SK.add("Bump", Strength=SK.math("MULTIPLY", parts.outputs[2], .9), Distance=.00006, Height=grain(.0097), Normal=skin_way),  # and the fine grain between the pores the tight one more
       Specular_IOR_Level=plain("specular"),
       Subsurface_Weight=SK.math("MULTIPLY", plain("scatter"), float(WHO.get("scatter", .85))),
       Normal=skin_way)

mm = np.float32(.001)
z = np.load(H / "head.npz")
sf = np.load(H / "surf.npz")
FACE = mesh("face", D["v"] * mm, D["f"], SK.m, D["uv"])
if "cap_v" in D.files:  # the hair's volume under the strands, in the hair's colour and shade
    CAP = Nodes("volume", Base_Color=[c * .55 for c in hair_colour], Roughness=.62, Specular_IOR_Level=.2)
    if not own_colour:
        CAP.set(CAP.b, Base_Color=CAP.mix(1., CAP.shade(), (.55, .55, .55), "MULTIPLY"))
    mesh("volume", D["cap_v"] * mm, D["cap_f"], CAP.m, shade=D["cap_shade"])
    if len(D["fall_f"]):  # long hair is many layers deep; behind its strands, seen from within beside the neck, lies its own dark and no light of the room. From outside it is not there
        FALL = Nodes("fall", Base_Color=(*[.8 * c for c in hair_colour], 1), Roughness=.9, Specular_IOR_Level=.05)
        out = next(n for n in FALL.t.nodes if n.type == "OUTPUT_MATERIAL")
        none, way = FALL.t.nodes.new("ShaderNodeBsdfTransparent"), FALL.t.nodes.new("ShaderNodeMixShader")
        FALL.t.links.new(FALL.add("NewGeometry", 6), way.inputs[0])
        FALL.t.links.new(none.outputs[0], way.inputs[1])
        FALL.t.links.new(FALL.b.outputs[0], way.inputs[2])
        FALL.t.links.new(way.outputs[0], out.inputs["Surface"])
        mesh("fall", D["fall_v"] * mm, D["fall_f"], FALL.m)

EYE = z["ball"] if "ball" in z.files else np.array([.0312, .0028, -.0107])  # the middle of the eyeball, as in heads/eyes.py
EY = Nodes("eye", Specular_IOR_Level=.03,  # the iris lies in water: only the clear skin over it shines, or a grey veil lies on it
            Coat_Weight=1., Coat_Roughness=.015, Coat_IOR=1.376, Subsurface_Weight=.08, Subsurface_Scale=.001)
EY.set(EY.b, Base_Color=EY.picture(MAPS / "eye-colour.png"), Roughness=EY.picture(MAPS / "eye-roughness.png", True),
       Normal=EY.add("NormalMap", how=dict(uv_map="skin"), Color=EY.picture(MAPS / "eye-normal.png", True)))  # under the coat only: the cornea itself stays smooth
WET = Nodes("wet", Base_Color=(.40, .19, .145), Roughness=.22, Subsurface_Weight=.4, Subsurface_Scale=.0008, Coat_Weight=.6, Coat_Roughness=.04)
TEAR = Nodes("tear")  # the thin line of tears along the lower lid: clear, seen only by its shine
clear, shine, both = (TEAR.t.nodes.new("ShaderNode" + k) for k in ("BsdfTransparent", "BsdfAnisotropic", "MixShader"))
shine.inputs["Roughness"].default_value = .06
TEAR.t.links.new(TEAR.add("Fresnel", IOR=1.38), both.inputs[0])
TEAR.t.links.new(clear.outputs[0], both.inputs[1])
TEAR.t.links.new(shine.outputs[0], both.inputs[2])
TEAR.t.links.new(both.outputs[0], next(n for n in TEAR.t.nodes if n.type == "OUTPUT_MATERIAL").inputs["Surface"])
gz = z["gaze"]
x_ = np.cross([0, 1, 0], gz)
x_ /= np.linalg.norm(x_)
y_ = np.cross(gz, x_)
for name in ("lids", "corner", "eye"):
    v, f = z["v_" + name], z["f_" + name]
    uv = None
    if name == "eye":
        q = (v - EYE) / np.linalg.norm(v - EYE, axis=1, keepdims=True)
        an, ph = np.degrees(np.arccos(np.clip(q @ gz, -1, 1))), np.arctan2(q @ y_, q @ x_)
        r = np.minimum(an / 29.5 * .30, .497)
        uv = np.c_[.5 + r * np.cos(ph), .5 - r * np.sin(ph)]
    for side in ("", "_r"):
        mesh(name + "_part" + side, v, f, EY.m if name == "eye" else WET.m, uv, flip=side == "_r")
if "c_waterL" in z.files:
    w = z["P"][z["c_waterL"]].astype(float)
    w = w[np.argsort(w[:, 0])][1:-1]
    w = w + (EYE - w) / np.linalg.norm(EYE - w, axis=1, keepdims=True) * .00010 + [0, .00006, 0]
    for side in (1, -1):
        c = bpy.data.curves.new("tears", "CURVE")
        c.dimensions, c.bevel_depth, c.bevel_resolution = "3D", .00020, 3
        line = c.splines.new("POLY")
        line.points.add(len(w) - 1)
        line.points.foreach_set("co", np.c_[w * [side, 1, 1], np.ones(len(w))].astype("f4").ravel())
        line.points.foreach_set("radius", np.sin(np.linspace(.12, np.pi - .12, len(w))).astype("f4"))
        c.materials.append(TEAR.m)
        S.collection.objects.link(bpy.data.objects.new("tears", c))
h = np.load(H / "hairs.npz")
strip = h["v_lashes"].reshape(-1, 6, 2, 3)  # heads/hairs.py: every lash is a strip of six pairs of points
LASH = strip.mean(2), np.maximum(np.linalg.norm(strip[:, :, 0] - strip[:, :, 1], axis=2) * .33, 5e-6), np.full(len(strip), .5)


def curves(name, colour, light=(.7, 1.5), rough=.30, made=None):
    """hairs as curves. The tone of each hair moves its colour between the two ends of `light`"""
    p, r, t = (a.astype("f4") for a in made or (D[f"{name}_{k}"] for k in "prt"))
    c = bpy.data.hair_curves.new(name)
    c.add_curves([p.shape[1]] * len(p))
    c.position_data.foreach_set("vector", p.ravel())
    c.attributes.new("radius", "FLOAT", "POINT").data.foreach_set("value", r.ravel()) if "radius" not in c.attributes else c.attributes["radius"].data.foreach_set("value", r.ravel())
    c.attributes.new("tone", "FLOAT", "CURVE").data.foreach_set("value", t)
    N = Nodes(name)
    out = next(n for n in N.t.nodes if n.type == "OUTPUT_MATERIAL")
    gain = N.add("MapRange", Value=N.value("tone"), _3=light[0], _4=light[1])
    col = N.add("VectorMath", how=dict(operation="SCALE"))
    col.node.inputs[0].default_value = colour
    if made is None and f"{name}_c" in D.files:  # every hair has the colour of its place in the portrait
        c.attributes.new("shade", "FLOAT_VECTOR", "CURVE").data.foreach_set("vector", D[f"{name}_c"].astype("f4").ravel())
        N.t.links.new(N.add("Attribute", 1, dict(attribute_name="shade")), col.node.inputs[0])
    N.t.links.new(gain, col.node.inputs["Scale"])
    b = N.t.nodes.new("ShaderNodeBsdfHairPrincipled")
    b.model, b.parametrization = "CHIANG", "COLOR"
    N.set(b, Color=col, Roughness=rough, Radial_Roughness=.42, Coat=.0, IOR=1.45, Random_Roughness=.15)
    N.t.links.new(b.outputs[0], out.inputs["Surface"])
    N.t.nodes.remove(N.b)
    c.materials.append(N.m)
    o = bpy.data.objects.new(name, c)
    S.collection.objects.link(o)
    return o


strands = [curves("brows", FACTS["colours"]["brows"], light=(.45, 1.15)), curves("lashes", (.012, .008, .006), made=LASH)]
if "beard_p" in D.files:
    strands.append(curves("beard", FACTS["colours"]["brows"]))
if "hair_p" in D.files:
    strands.append(curves("hair", hair_colour, rough=float(WHO.get("gloss", .28))))

S.render.engine = "CYCLES"
S.cycles.device, S.cycles.samples, S.cycles.seed = "CPU", int(SPP), 7
if os.environ.get("GALATEA_RENDER_CARD"):
    card = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("OPTIX", "CUDA", "HIP", "METAL", "ONEAPI"):
        try:
            card.compute_device_type = kind
        except TypeError:  # not on this system
            continue
        card.get_devices()
        for d in card.devices:
            d.use = d.type == kind and os.environ["GALATEA_RENDER_CARD"].lower() in d.name.lower()
        if any(d.use for d in card.devices):
            S.cycles.device = "GPU"
            break
    print("renders on", [d.name for d in card.devices if d.use] or "the processor")
S.cycles.use_denoising = True
S.cycles.denoising_prefilter = "ACCURATE"
S.cycles.max_bounces, S.cycles.diffuse_bounces, S.cycles.glossy_bounces, S.cycles.transmission_bounces = 8, 3, 4, 6
S.cycles.sample_clamp_indirect = 4.
S.cycles_curves.shape = "RIBBONS"
S.render.use_persistent_data = True
S.render.threads_mode, S.render.threads = "FIXED", int(THREADS)
S.view_settings.view_transform = "Standard"
W = bpy.data.worlds.new("room")
S.world = W
W.use_nodes = True
t = W.node_tree
light, seen, ray, both = t.nodes["Background"], t.nodes.new("ShaderNodeBackground"), t.nodes.new("ShaderNodeLightPath"), t.nodes.new("ShaderNodeMixShader")
light.inputs[0].default_value, light.inputs[1].default_value = (.62, .64, .68, 1), .34
GROUND = WHO.get("ground", [.30, .32, .35])
seen.inputs[0].default_value = (*GROUND, 1)
t.links.new(ray.outputs["Is Camera Ray"], both.inputs[0])
less = t.nodes.new("ShaderNodeMapRange")  # a studio is dark all round: in an eye or on hair the room shines less than it lights
less.inputs[3].default_value, less.inputs[4].default_value = .34, .10
t.links.new(ray.outputs["Is Glossy Ray"], less.inputs[0])
t.links.new(less.outputs[0], light.inputs[1])
t.links.new(light.outputs[0], both.inputs[1])
t.links.new(seen.outputs[0], both.inputs[2])
t.links.new(both.outputs[0], t.nodes["World Output"].inputs[0])


# every lamp: where from (right, up, to the camera; the first number turns with the portrait's own light), how wide in metres, watts, colour. room: what comes from all round, and its colour
LIGHTS = {
    "studio": dict(lamps=[((-.55, .55, 1.25), .42, 21, (1, 1, 1)), ((.95, .15, 1.), 1., 5, (1, 1, 1)), ((.5, .75, -.9), .5, 6, (1, 1, 1)), ((-.8, .5, -.8), .5, 3.5, (1, 1, 1))], room=.34, tint=(.62, .64, .68)),
    "side": dict(lamps=[((-1.35, .30, .35), .10, 26, (1, .97, .92))], room=.10, tint=(.62, .66, .74)),  # hard and low: relief, folds and pores
    "evening": dict(lamps=[((-1.1, .22, .75), .22, 24, (1, .62, .32)), ((1.0, .35, .5), 1.2, 4, (.42, .60, 1))], room=.12, tint=(.40, .52, .80)),  # a low sun and a blue sky
    "overcast": dict(lamps=[((0, 1.35, .35), 1.6, 26, (.92, .96, 1))], room=.62, tint=(.70, .76, .84)),  # from above, without an edge: the colour alone
    "behind": dict(lamps=[((-.75, .55, -1.05), .25, 34, (1, .95, .88)), ((.95, .45, -.95), .25, 18, (.85, .92, 1)), ((.2, .1, 1.4), 1.2, 3, (1, 1, 1))], room=.10, tint=(.60, .64, .70)),  # light through ears and single hairs
    # a photographer's studio, each with its own backdrop
    "beauty": dict(lamps=[((0, .72, 1.2), .5, 19, (1, .99, .97)), ((0, -.6, .95), .9, 4.5, (1, .98, .95)), ((.65, .6, -.9), .5, 3.5, (1, 1, 1)), ((-.65, .6, -.9), .5, 3.5, (1, 1, 1))], room=.20, tint=(.64, .64, .66), ground=(.42, .42, .43)),  # from the front and above, a white board under the chin
    "rembrandt": dict(lamps=[((-1.0, .85, .72), .28, 25, (1, .97, .93)), ((.95, .1, 1.), .85, 1.4, (1, 1, 1)), ((.6, .7, -.9), .3, 9, (1, 1, 1))], room=.06, tint=(.62, .64, .68), ground=(.050, .054, .062)),  # high and from the side: a triangle of light on the far cheek
    "window": dict(lamps=[((-1.25, .28, .55), .85, 25, (.94, .97, 1)), ((1.15, .1, .6), .85, 1.6, (1, .97, .93))], room=.09, tint=(.62, .66, .72), ground=(.13, .14, .16)),  # one wide soft light from the side
    "rim": dict(lamps=[((-.95, .35, -.70), .30, 24, (1, 1, 1)), ((.95, .35, -.70), .30, 24, (1, 1, 1)), ((0, .55, 1.3), .45, 5, (1, 1, 1))], room=.04, tint=(.62, .64, .68), ground=(.016, .018, .022)),  # two from behind: the outline of face, ear and hair
}


def lamp(R, way, size, watt, colour=(1, 1, 1)):
    p = np.array(way) @ R + [0, -.02, -.05]
    d = np.array(way) @ R
    d /= np.linalg.norm(d)
    l = bpy.data.lights.new("softbox", "AREA")
    l.size, l.energy, l.color = size, watt, colour
    o = bpy.data.objects.new("softbox", l)
    o.visible_glossy = size < .9  # a wide fill light is a pale veil on an eye
    S.collection.objects.link(o)
    x = np.cross([0, 1, 0], d)
    x /= np.linalg.norm(x)
    o.matrix_world = Matrix(np.r_[np.c_[x, np.cross(d, x), d, p], [[0, 0, 0, 1]]].tolist())
    return o


cams = json.loads((H / "cams.json").read_text())
cams["back"] = [np.pi, 0, 0, cams["front"][3], 512, 604, cams["front"][6]]
cams["three"] = [np.radians(-35), 0, 0, cams["front"][3], 540, 604, cams["front"][6]]  # the side no picture shows
OUT.mkdir(parents=True, exist_ok=True)
keep = []
for one in VIEWS.split(",") if VIEWS != "none" else ():
    name, *frame = one.split(":")
    c = cams[name]
    x0, y0, x1, y1 = map(int, frame[0].split(";")) if frame else (300, 330, 1500, 1700)
    w_, h_, far = x1 - x0, y1 - y0, 1 / c[6]
    R = SEE.rot(*c[:3])
    s = -FACTS.get("light_from", -1)  # 1: from the left, as in most portraits
    lit = lambda kind: [lamp(R, (way[0] * s, *way[1:]), *rest) for way, *rest in LIGHTS[kind]["lamps"]]
    cam = bpy.data.cameras.new(name)
    cam.sensor_fit, cam.sensor_width, cam.clip_start = "HORIZONTAL", 36, .01
    cam.lens = 36 * c[3] * far / w_
    cam.shift_x, cam.shift_y = ((x0 + x1) / 2 - c[4] - LEFT) / w_, -((y0 + y1) / 2 - c[5] - TOP) / w_
    o = bpy.data.objects.new(name, cam)
    S.collection.objects.link(o)
    o.matrix_world = Matrix(np.r_[np.c_[R[0], R[1], R[2], R[2] * far], [[0, 0, 0, 1]]].tolist())
    S.camera = o
    S.render.resolution_x, S.render.resolution_y = int(w_ * float(SCALE)), int(h_ * float(SCALE))
    lights = next((m[6:].split(",") for m in MORE if m.startswith("light=")), [])
    for kind in lights + ["studio"] * ("only" not in MORE):
        lamps, room = lit(kind), LIGHTS[kind]
        light.inputs[0].default_value = (*room["tint"], 1)
        seen.inputs[0].default_value = (*room.get("ground", GROUND), 1)
        less.inputs[3].default_value, less.inputs[4].default_value = room["room"], room["room"] * .3
        S.render.filepath = str(OUT / f"{name}{'-near' if frame else ''}{'' if kind == 'studio' else '-' + kind}.png")
        bpy.ops.render.render(write_still=True)
        if kind != "studio":
            [bpy.data.objects.remove(l) for l in lamps]
    if name != "front":
        [bpy.data.objects.remove(l) for l in lamps if kind == "studio"]
    elif kind == "studio":
        [setattr(l, "hide_render", True) for l in lamps]
        keep = lamps
if VIEWS != "none" and "front" in S.objects:
    S.camera = S.objects["front"]
    [setattr(l, "hide_render", False) for l in keep]  # the saved scene is lit from the front view's lamps
many = {o.name: len(o.data.curves) for o in strands}
if "shade" in MORE:  # the shade in the skin's folds, for engines that trace no light
    [setattr(o, "hide_render", o.name.startswith(("volume", "hair", "beard", "brows", "lashes", "softbox", "tears"))) for o in S.objects]
    im = bpy.data.images.new("shade", 1024, 1024)
    node = SK.t.nodes.new("ShaderNodeTexImage")
    node.image = im
    SK.t.nodes.active = node
    [o.select_set(o is FACE) for o in S.objects]
    bpy.context.view_layer.objects.active = FACE
    W.light_settings.distance, S.render.bake.margin, S.cycles.samples = .045, 8, 32
    S.render.use_persistent_data = False  # what the render before it kept makes the bake black
    bpy.ops.object.bake(type="AO")
    im.filepath_raw, im.file_format = str(OUT / "shade.png"), "PNG"
    im.save()
if "abc" in MORE:
    [o.select_set(o in strands) for o in S.objects]
    bpy.ops.wm.alembic_export(filepath=str(OUT / "hair.abc"), selected=True, start=1, end=1, export_hair=True)
if "blend" in MORE:
    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT / "portrait.blend"), compress=True)
    bpy.ops.wm.open_mainfile(filepath=str(OUT / "portrait.blend"), load_ui=False, use_scripts=False)
    if any(len(bpy.context.scene.objects[k].data.curves) != n for k, n in many.items()):
        raise SystemExit("the saved portrait lost hairs")
print("done", many)
