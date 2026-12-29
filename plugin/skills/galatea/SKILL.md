---
name: galatea
description: Makes 3D game assets on the user's own computer with Galatea. Use it to turn three portraits (front, half, side) of one person into a realistic 3D head with real skin, brows and lashes as a GLB; to give such a head hair, brows and beard hair by hair, close-up skin and eye maps, and pictures in studio light; to turn one picture of a prop, building or creature into a painted 3D model on their own NVIDIA card; to give a flat, plastic or blank-looking GLB model relief, roughness and metal maps; to give a two-legged creature a skeleton with a waiting and a walking movement; to check whether a GLB's texture maps are sound; or to write the picture prompts these need. Also use it when the user has changed Galatea's own code and it got better. Not for people's bodies, face movements, drawn animation, 2D art, or models that exist only in an online service.
---

# Galatea

One command does the work, everything runs on this computer, and Galatea itself uploads nothing:

```
python "${CLAUDE_PLUGIN_ROOT}/galatea/galatea.py" <doctor|setup|head|portrait|make|look|surface|rig|check|status|changes>
```

Results go to `galatea-out` in the folder the command is called from (or to `GALATEA_OUT`). Settings and packages live in
`~/.galatea` (or `GALATEA_HOME`), never in the plugin's folder: that is replaced at each update.

## First time

Run `doctor`. It changes nothing and says what is missing. If the packages are missing, run `setup heads`: it prints what would be
fetched, from where, how large it is and under which licences, and fetches nothing. **Show that to the user and wait for their yes.** Only
then run it again with `--yes`. `make` needs `setup models` besides, a much larger one, and an NVIDIA card: only when the user wants it. Blender is the user's own to install. Details: [references/setup.md](references/setup.md).

## Which way

| The user has or wants | Way |
|---|---|
| three portraits of one person | a head, below |
| a wish for a head, but no fitting portraits | [references/portraits.md](references/portraits.md): what the three pictures must be, with prompts |
| a finished head that needs hair, close-up skin or studio pictures | a portrait, below |
| one picture, but more sides are needed | [references/views.md](references/views.md): point the user to Qwen-Image 2.1 for the other sides, with prompts |
| one picture of a thing, a building or an animal | a model, below |
| a GLB that looks flat, plastic or blank | a surface, below |
| a creature on two legs that has to move | a skeleton, below |
| a GLB and the question whether its maps are sound | `check FILE.glb`. Its limits come from things with relief; a head from Galatea is only checked for whole, rightly turned maps |
| a person's body, a rig for four legs or wings, moving fingers or faces, a flat cartoon head | not in this version. Say so plainly |

## A head

1. **Look at the three pictures yourself** before you start, with the list in [references/portraits.md](references/portraits.md). The head can only be
   as good as they are. A faulty picture is made again; it is never "tried anyway".
2. `head NAME front.png half.png side.png`. Five to ten minutes. It checks the pictures and stops with a sentence for each one that is wrong:
   pass that sentence on, with a way to mend it. Use `--ears none` when the ears are hidden in the pictures.
3. It stops at a **grey head** and writes `SHEET.jpg`: each portrait beside the model, and the measures. Look at it yourself, then show it to the user.
   Name what differs. Do not call it good because the numbers are small.
4. **Wait for the user's yes to the shape.** Only then: `head NAME --approved`. That flag means a person has looked and agreed; never set it on your
   own judgement. It lays the skin, the eyes, brows and lashes and writes `NAME.glb`.
5. Show the result: `look NAME.glb FOLDER` makes stills when Godot is there. Say what is not in it: no hair on the scalp (that is the portrait, below),
   no teeth, no tongue, no face movements, no body.

Settings, the steps, mending a wrong line and what else can be changed: [references/heads.md](references/heads.md).

## A portrait: hair, close-up skin and eyes

1. It needs a finished head: the user has said yes to the grey head and `head NAME --approved` has run.
2. `portrait NAME --hair swept|short|loose|curls`. Look at the portraits to choose. About 15 minutes, ten of them for a sculpt of the face on an NVIDIA card (`setup models` first);
   `--no-sculpt` works without a card and leaves the softer forms of cheeks and folds out.
3. It writes `portrait/SHEET.jpg` (each portrait above the model) and `portrait/LIGHTS.jpg` (the head in five kinds of light), the maps for skin, eyes and hair, the hairs as Alembic curves and a Blender scene.
   Look at both sheets yourself, the hard light first; name what differs, show them to the user and wait for their yes.

Styles, settings, more studio lights and what each map holds: [references/hair-and-skin.md](references/hair-and-skin.md).

## A prop, a building or a creature from pictures

For props, buildings and creatures; not for people. Needs an NVIDIA card with at least 21 GB free for the sheet of four views (it took 16 to 23), 13 GB for one picture (measured on an RTX 3090 with 24 GB; 16 GB should do from one picture but is not tried, less is refused), and Windows. About ten minutes a model.

1. Look at the picture yourself, with the list in [references/make.md](references/make.md): one whole thing on a plain ground. A faulty picture is made again.
2. **Prop or building:** have a sheet with four level views made as well (front, right, back, left; the prompt is in make.md), then
   `make PICTURE --kind prop|building --views SHEET --name NAME`. Without the sheet the back is a guess; offer the sheet first.
   **Creature:** `make PICTURE --kind creature --name NAME`, better with `--back`, `--left` and `--right`. Add one real size (`--height`, `--width` or `--length` in metres) when the user knows it.
3. It ends with FOR A PERSON and `SHEET.jpg`: the picture beside the model, painted and grey. Compare part by part, the back too, name what differs, show it to the user.
   `--seed 2` gives another reading, `--turn 90` another front.
4. After their yes, `surface` makes the light game model from it; the command prints the line.

## A surface

For a model whose colour and outline the user likes but that looks flat.

1. Look at the model and at its concept picture, if there is one. Say what each part is made of.
2. `surface MODEL.glb --kind KIND --material MATERIAL`, or `--recipe FILE.json` when it has more than one material. With `--kind keep` the mesh, the
   layout and the colour stay as they are, so a skeleton keeps working. One to three minutes.
3. Read `result.json`, then look at both models, before and after, side by side and in the light they will be used in.

Kinds, materials, recipes and what the verdicts mean: [references/surfaces.md](references/surfaces.md).

## A skeleton and movements

For a creature on two legs with two arms, from its light game model. No card needed.

1. `rig MODEL.glb --name NAME` guesses the joints and stops. **Look at `PLAN.jpg` yourself** and correct `joints.json` until each joint sits inside its limb.
2. `rig NAME --joints-right` binds the skin and writes `NAME.glb` with the movements `wait` and `walk`. That flag means the plan was looked at; do not set it blindly.
3. Look at `POSES.jpg` and `walk.gif`, name what is drawn out or looks wrong, then show both to the user and wait for their yes. Pass on the pace it prints: the game needs it.

Cloaks and rags, movements of the user's own, use in a game: [references/rig.md](references/rig.md).

## Habits that keep the results honest

- A person says yes to a shape or a look. A number may stop a piece; it never passes one.
- Never raise a limit, loosen a check or edit a test to make a result pass. Report it as it is.
- The user's file is never written over. New files go to the results folder.
- When something stops, read its sentence and the log it names, then [references/faults.md](references/faults.md). Do not try blindly again.
- Pictures of real people: only of the user, or with that person's agreement. Ask when it is not clear.

## When the user has improved Galatea itself

When a task with this skill is done, run `changes --json`. If Galatea's own code was changed, in this session or an earlier one, the change made something
clearly better, and `may_ask` is true, read [references/contribute.md](references/contribute.md) before you finish. In short: when the tests pass and the gain
is shown, ask politely whether they would like to offer it as a pull request, and note the answer. After a no the question rests for three days; when the skill is
used again after that, ask again, and so on, until they say yes or ask not to be asked again. Nothing leaves the computer without their yes.
