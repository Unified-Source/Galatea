"""Blender: eight stills of a model for a person to judge: painted and plain grey, from the front, three-quarter, side and back. No card needed."""
import math
import sys
from pathlib import Path

import bpy
from mathutils import Matrix, Vector

src, out = map(Path, sys.argv[sys.argv.index("--") + 1:][:2])
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(src))
things = [o for o in bpy.context.scene.objects if o.type == "MESH"]
pts = [o.matrix_world @ Vector(c) for o in things for c in o.bound_box]
lo, hi = (Vector(f(p[k] for p in pts) for k in range(3)) for f in (min, max))
mid, r = (lo + hi) / 2, (hi - lo).length / 2
s = bpy.context.scene
s.render.engine = "CYCLES"
s.cycles.device, s.cycles.samples, s.cycles.use_denoising = "CPU", 24, True
s.render.resolution_x = s.render.resolution_y = 640
s.view_settings.view_transform = "Standard"  # the colours as they are in the file; a film look would wash them out beside the picture
s.view_settings.exposure = -.9
w = s.world = bpy.data.worlds.new("sky")
w.use_nodes = True
w.node_tree.nodes["Background"].inputs[0].default_value = (.42, .45, .5, 1)
w.node_tree.nodes["Background"].inputs[1].default_value = .8
rig = bpy.data.objects.new("rig", None)
s.collection.objects.link(rig)
rig.location = mid
for at, power, size in (((-1.6, -2.2, 2.2), 260, 1.2), ((2.4, -1.4, 1.0), 80, 2.), ((.6, 2.2, 2.), 140, 1.5)):  # they turn with the camera
    lamp = bpy.data.objects.new("lamp", bpy.data.lights.new("lamp", "AREA"))
    lamp.data.energy, lamp.data.size = power * r * r, size * r
    s.collection.objects.link(lamp)
    lamp.parent, lamp.location = rig, Vector(at) * r
    lamp.rotation_euler = (-Vector(at)).to_track_quat("-Z", "Y").to_euler()
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
s.collection.objects.link(cam)
s.camera, cam.parent, cam.data.lens = cam, rig, 70
way = Vector((0, -1, .22)).normalized()
cam.location = way * r * 4.3
cam.rotation_euler = (-way).to_track_quat("-Z", "Y").to_euler()
up = (Vector((0, 0, 1)) - way * way.z).normalized()
wide = 0.
for turn in (0, 40, 90, 180):  # as large as it goes in all four views, the same in each
    back = Matrix.Rotation(-math.radians(turn), 3, "Z")
    for p in ((back @ (p - mid)) for p in pts):
        wide = max(wide, max(abs(p.x), abs(p.dot(up))) / (r * 4.3 - p.dot(way)))
cam.data.lens = cam.data.sensor_width / 2 / wide * .92
cam.data.clip_start, cam.data.clip_end = r * .05, r * 20
grey = bpy.data.materials.new("grey")
grey.use_nodes = True
b = grey.node_tree.nodes["Principled BSDF"].inputs
b["Base Color"].default_value, b["Roughness"].default_value = (.5, .5, .5, 1), .65
for how in ("painted", "grey"):
    s.view_layers[0].material_override = grey if how == "grey" else None
    for view, turn in (("front", 0), ("three_quarter", 40), ("side", 90), ("back", 180)):
        rig.rotation_euler.z = math.radians(turn)
        s.render.filepath = str(out / f"{how}-{view}.png")
        bpy.ops.render.render(write_still=True)
