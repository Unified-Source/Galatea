# A skeleton and movements

For a creature that stands on **two legs** and has two arms: a skeleton, a goblin, a golem. Not for four legs, wings, tails that have to move, single fingers, faces, or a
model that is a seated figure or has its arms grown to the body. The model needs no graphics card; Python and the packages of `setup heads` are enough. Blender is needed only for a movement file of the user's own.

## What the model must be

- One piece, as `make` and `surface` write it: stands on the ground at y = 0, looks to the front (+z). Take the light one that `surface` made, not the heavy one.
- Arms a little away from the body, legs apart, seen as one shape each. What touches in the model (a hand on the hip, a cloak over both arms) is bound together and is drawn out when it moves.
  This is decided in the picture the model is made from: ask for "standing upright, arms a little away from the body, legs apart".

## The steps

1. `galatea.py rig MODEL.glb --name NAME`. It guesses the 24 joints from the outline and stops. Under a minute.
2. **Look at `PLAN.jpg`**, all four sides. Each joint belongs in the middle of its limb: knee in the knee, wrist at the wrist, hips inside the pelvis. The guess is often off at elbows, wrists and the
   neck of a stooping creature. Correct the places in `joints.json` (metres; the model's own left is at +x, `.L`), draw nothing by hand. `rig MODEL.glb --name NAME --again` starts anew and drops your corrections.
3. `galatea.py rig NAME --joints-right`. Binds the skin and writes the model with two movements, `wait` and `walk`. One to two minutes. Run it again after each change of `joints.json`.
4. **Look at `POSES.jpg` and the films `walk.gif`, `wait.gif`**, then show them to the user. Look for cloth that is drawn out in long points, an arm that takes a piece of the chest along,
   legs that cross, feet that slide. The number of drawn-out edges finds torn skin only; it never says that a walk looks right. The user says yes or no.

## When cloth goes wrong

`ways` in `joints.json`, then step 3 again:

| Word | Means | Try |
|---|---|---|
| `limb` | how far from the arm's bone its skin or sleeve reaches, as a share of the height; as made, .062 | smaller when the arm takes the chest or the cloak along; larger for a wide sleeve |
| `skirt` | how much the hem of a robe goes with the thighs, 0 to 1; as made, .5 | smaller when the hem is torn at each step; larger when the legs come through it |
| `bare` | `[dark, light]`, brightness 0 to 255: on a skeleton, where cloth ends and bone begins | bones of a pale creature under dark rags: look at the picture's colours and set both, for example `[90, 140]` |
| `cloak` | `true`: the cloth over the arms hangs from the shoulders, the bare arm moves under it. Needs `bare` | a cloak or shawl that lies over the arms |

What two or three changes do not mend lies in the model: make it again from a picture with the arms further out. Say so instead of trying on.

## In the game

- `NAME.glb` holds mesh, pictures, skeleton and movements; the mesh and the pictures are the ones that went in. Tried in Godot 4.7. Other engines read the same standard, but nobody has tried them.
- The movements stay on the spot. `result.json` names `pace_m_a_second`: the game moves the creature ahead that fast, or the feet slide. For another speed, play the movement faster or slower by the same share.
- Both movements repeat; set them to repeat in the engine if it does not do so by itself.

## Movements of the user's own

`galatea.py rig NAME --move FILE.fbx --as attack` lays a movement of a person on the creature (FBX, BVH or GLB with a skeleton that has common names; needs Blender). `--loop` when it repeats, `--action NAME` when the file holds more
than one, `--travel` to leave the way it goes inside the movement. Several may be laid on, one after another; each run writes the model with all of them.

Ask where the file is from. Whether a movement may be given on inside a game is a matter of its own licence; Galatea reads the file and changes nothing about that.
