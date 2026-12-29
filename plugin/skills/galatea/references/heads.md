# Heads: steps, settings, mending

`galatea.py head NAME front half side` builds the shape; `head NAME --approved` finishes it. Everything stands in `galatea-out/heads/NAME`:

| File | What it is |
|---|---|
| `SHEET.jpg` | each portrait beside the grey head, where the light still differs, the measures. This is what the user looks at |
| `read.jpg` | the lines that were read from the portraits: eyes, lips, nose, jaw, ears. Look here first when something is off |
| `NAME.glb` | the finished head down to the collar bones: about 76,000 triangles, 56,000 of them skin, the rest eyes, lids, mouth, lashes, brows; metres; the eyes' middle at `eye_height` |
| `character.json` | the settings below |
| `log/` | what every step said |

## Steps

| Step | What it does |
|---|---|
| portraits, prep | checks the pictures, cuts them to the face, brings them to one size and one skin tone |
| read | finds eyes, lips, nose and outlines, and at the same time the cameras and the face that fit them |
| fine, cheeks, orbit | the exact outlines; the fullness of the cheeks from the light in the portraits; the depth round the eyes |
| sculpt, trim, parts, neck, ears | lids, nostrils, lips, wings of the nose; the eyeballs; the neck as thick as it was painted; the ears as high, as large and as far out as in the portraits |
| measure, pictures, sheet | the numbers and the sheet. **Here a person decides** |
| skin, paintback, iris | the portraits' skin laid on the head with its light taken out; freckles and moles stay; what no picture shows is filled with the person's own skin |
| hairs, falls, shade, game | brows and lashes as single hairs; long hair only if asked for; shade in the folds; the light head with its relief |

`head NAME --from STEP --to STEP` runs a part of it again, for example after a setting was changed. Changing the shape needs a new yes.

## When the shape is not right

Look at `read.jpg`. A line that does not lie on the painted edge is the cause of nearly every fault. Each line stands under its name in `marks.json`, as points
in the picture (`left` and `right` are the person's own). Mend the points there, or take the line out: what is not named is not asked for. Then
`head NAME --from fine`. If the picture itself is at fault, a new picture is better than a mended line.

## Settings in `character.json`

| Setting | Meaning | Left out |
|---|---|---|
| `pupils` | the real distance between the pupils in mm: the size of the whole head | 62 |
| `ears` | `human`, or `none` when they are hidden | `human` |
| `side` | `{"turn": degrees, "hold": weight}`: how far the side picture is turned, and how firmly that is held. 90 is a true profile. With a hold of 2500 the picture is taken at its word; run `--from read` afterwards | 85, 300 |
| `eye_height` | how high the file has its eyes, in metres, so that it sits on a figure | 1.585 |
| `neck` | `{"round": mm}` or `{"wide": mm, "deep": mm}` when hair or a collar hides the neck | read from the front picture |
| `ear` | `{"up": mm, "back": mm, "out": mm, "size": 1.0}`, any of them, counted from the net's own ear; `false` leaves the ears alone. Then `--from neck` | read from the front and the side picture; where hair covers them the net's ears stay |
| `beard` | `{"chin": 7, "cheek": 3, "lip": 2.5}`: how thick a short beard is, in mm, from its edge to the skin. Found by itself; run `--from read` after a change | as shown |
| `orbit` | `{"brow": mm}`: the brow may stand out that much more (2 for a strong man's brow) | 0 |
| `trim` | `{"roll": mm, "nose": mm, "corner": rounds}`: how full the lower lip's edge, the wings of the nose, the corners of the mouth are | set by the step |
| `hoops` | `{"wide": 45, "thick": 3, "turn": 15}`: ear rings through the lobes | none |
| `hairs` | `{"upper": 126, "lower": 52, "long": [..], "low": [..], "lash": [r,g,b]}`: number, length in mm and colour of the lashes | as given |
| `game` | see below | |

`game` changes the look of the finished file only; run `head NAME --from game` after a change:

| Setting | Meaning |
|---|---|
| `gain` | `[red, green, blue]`, multiplies the skin's colour (linear). An engine's own light and tone curve wash skin out or darken it; this gives it back |
| `freckles` | 1 = as in the portrait; three numbers for red, green, blue. More of one number for all turns them orange |
| `blush` | how much the cheeks, nose and lips differ from the rest |
| `brows`, `eye`, `corner`, `gold` | colour of the brows, of the eyeball, of the eyes' inner corner, of the ear rings |
| `under_eye`, `strokes` | how much of the soft shadow under the eyes and of the fine strokes comes back (.9 and .5) |

## Skin in the engine

The GLB works in every engine as it is: colour, relief, shade and roughness. What makes skin look like skin (light that spreads under it, two shines, pores close up) is a
material, and that belongs to the engine. For Godot it is ready in `galatea/heads/godot`: copy `galatea_head.gd`, the three `.gdshader` files,
`pores.png` and `strands.png` into one folder of the project and call `dress()` on the head. It needs Forward+. For another engine, `skin.gdshader` is
short and commented and says what goes in.

`galatea.py look FILE.glb FOLDER` makes stills with that material. To match the skin to the portrait: compare forehead and cheek in `front.png` with the front portrait,
set `gain`, run `--from game`, look again. Twice is enough. Judge it in the light it will be used in.

## Colour from another portrait

1. Build and approve the head from the calm pictures as usual, and let it finish.
2. Make a second folder for the other set: `head OTHER front2 half2 side2 --to prep`, then `python heads/recam.py` finds only its cameras on the finished shape
   (`HEAD=<OTHER's folder> recam.py <NAME's folder>`), then `head OTHER --approved --to skin`.
3. In NAME's `character.json`: `"likeness": "<OTHER's folder>"`, then `head NAME --from skin`.

## Hair

The head's own step makes brows and lashes only. Hair on the scalp, a beard in single hairs and the skin for close-ups come from the next command, `portrait NAME`: [hair-and-skin.md](hair-and-skin.md).
An older way is still there for the light head in a game: `"falls": {}` in `character.json` gives long loose hair, parted in the middle (`--from falls`).

## What it cannot do

No teeth or tongue, no face shapes (blinking, smiling), no body. A beard is colour and fine relief on the skin and keeps to the short kind; `portrait` grows its hairs. A head from one single picture is not possible: the depth would be invented.
