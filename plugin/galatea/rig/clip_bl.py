"""Runs inside Blender: one movement file (FBX, BVH, GLB) -> clip.npz.   blender --background --python clip_bl.py -- FILE OUT.npz [NAME OF THE ACTION]
Every row is the turn and the way of a bone from its rest to its pose, in the room."""
import sys
from pathlib import Path

import bpy
import numpy as np

src, out, *want = sys.argv[sys.argv.index("--") + 1:]
bpy.ops.wm.read_factory_settings(use_empty=True)
kind = Path(src).suffix.lower()
if kind == ".fbx":
    bpy.ops.import_scene.fbx(filepath=src, use_anim=True, ignore_leaf_bones=False)
elif kind == ".bvh":
    bpy.ops.import_anim.bvh(filepath=src, update_scene_fps=True)
elif kind in (".glb", ".gltf"):
    bpy.ops.import_scene.gltf(filepath=src)
else:
    sys.exit(f"STOP: a movement comes as .fbx, .bvh, .glb or .gltf, not {kind}")
rigs = [o for o in bpy.data.objects if o.type == "ARMATURE"]
acts = sorted(bpy.data.actions, key=lambda a: a.name)
if len(rigs) != 1:
    sys.exit(f"STOP: the file holds {len(rigs)} skeletons; it has to be one")
if want:
    acts = [a for a in acts if a.name == want[0]] or sys.exit("STOP: no movement of that name; the file holds: " + ", ".join(a.name for a in acts))
if len(acts) != 1:
    sys.exit("STOP: the file holds " + (f"{len(acts)} movements, name one with --action: " + ", ".join(a.name for a in acts) if acts else "no movement"))
rig, act, scene = rigs[0], acts[0], bpy.context.scene
rig.animation_data_create()
for t in list(rig.animation_data.nla_tracks):
    rig.animation_data.nla_tracks.remove(t)
rig.animation_data.action = act
if getattr(rig.animation_data, "action_suitable_slots", None):
    rig.animation_data.action_slot = rig.animation_data.action_suitable_slots[0]
names = [b.name for b in rig.data.bones]
world = np.array(rig.matrix_world)
rest = np.array([world @ np.array(b.matrix_local) for b in rig.data.bones])
undo = np.linalg.inv(rest)
a, b = act.frame_range
fps = scene.render.fps / scene.render.fps_base
n = max(2, int(round((b - a) / fps * 30)) + 1)  # thirty pictures a second, whatever the file has
rows = np.zeros((n, len(names), 4, 4))
for k in range(n):
    f = a + (b - a) * k / (n - 1)
    scene.frame_set(int(f), subframe=f - int(f))
    here = np.array(rig.matrix_world)
    for i, bone in enumerate(names):
        rows[k, i] = here @ np.array(rig.pose.bones[bone].matrix) @ undo[i]
tails = np.array([(world @ np.r_[np.array(b.tail_local), 1])[:3] for b in rig.data.bones])
np.savez(out, names=np.array(names), heads=rest[:, :3, 3], tails=tails, rows=rows)
print("CLIP", act.name, n, "pictures at 30 a second,", len(names), "bones")
