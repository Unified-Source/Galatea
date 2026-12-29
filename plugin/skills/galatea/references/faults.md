# What went wrong, and what to do

## Heads

| What you see | Why | Do |
|---|---|---|
| "two open eyes were not found" | hair, glasses or shadow on an eye; the face is turned, tilted or very small | another picture; or crop closer when the face is only small |
| "no plain ground" | a room, a landscape, a gradient or a second person behind the head | another picture, or cut the head out onto one light colour |
| "too small" | the pupils are less than 120 pixels apart | the same picture at a higher resolution. Enlarging adds nothing |
| "turned too far", "too little", "not in the scale" | the half picture | make it again with the prompt; the sentence says which way |
| stops at `read` or `prep` | an outline was lost: hair over the jaw, ground like skin, a side picture in another light | see the sentence; look at `read.jpg` if it is there |
| the face is wide, the jaw heavy | the outline ran along the neck or the hair instead of the jaw | `read.jpg`, mend or remove the line, `--from fine` |
| the profile is right but the eyes sit wrong | the side picture is not a true profile | a new side picture; nothing else helps |
| the ears sit too high, too low or too flat | hair covers them, or the front and the side picture contradict each other | `ear` in `character.json`, see heads.md; `--from neck` |
| the mouth smiles or looks sour | the portraits do | calm portraits |
| the hair is one smooth cap without locks | there was no sculpt: `--no-sculpt`, no card, or its memory ran out | `portrait/log/sculpt.txt` says which; close other programs on the card, then `portrait NAME --from sculpt` |
| cheeks or hair sit askew, or are too small | the sculpt was seated badly: `outline` in `portrait/facts.json` is below 0.92 | portraits of one size and one hairstyle in all three views; another `--seed` |
| a drawn face looks like an ordinary person | the head keeps a person's build | `"sculpt": {"large": 0.85}` in `character.json`, then `portrait NAME --from build` |
| the skin looks flat or powdery in an engine | it draws only one of the skin's two shines | `skin-oil` as the weight of a clear coat, see hair-and-skin.md |
| skin looks washed out or orange in the engine | the engine's light and tone curve | `game.gain`, see heads.md |
| skin looks like plastic | the plain material of the engine, or too much shine | the skin material in `galatea/heads/godot` |
| two thin pale lines or a colour step on the cheek | two portraits differ in skin tone | pictures in one light; the command evens out only small differences |
| the jaw under a beard is too heavy or too thin | how thick the beard is, no picture shows | `beard` in `character.json`, `--from read` |

## Models from a picture

| What you see | Why | Do |
|---|---|---|
| "not plain", "cut off at the edge", "only ... pixels large" | the picture | another picture; do not paint over it |
| "has ... GB free" | other programs use the card | close them, run the same words again: it goes on where it stopped |
| "the card ran out of memory" twice, with nothing else on it | this reading of the shape grew too dense (seen once on 24 GB) | another `--seed`; `portrait` tries two more by itself |
| one material's colour on its neighbour, pale paint deep in grooves | the paint is guessed where the picture does not show it | `--seed 2` or `3` gives other paint and another shape; or say so |
| "not equally high", "not equally wide", "not the mirror image", "exactly four views" | the sheet is not four level views at one scale | have it drawn again with the prompt in make.md; never stretch a view |
| a lock, a hinge or an awning is there twice, or lies flat in the wall | it shows at the edge of the side views, or the other side has something at the same place | paint it out of the views where it does not belong; or `--seed 2` |
| faint lines of a window or a beam on a blank wall | the refinement saw them in PICTURE, which shows another side | `--seed 2`; paint hides most of it |
| the wrong side is the front | a box has four sides that could be it | `--turn 90`, `180` or `270` |
| it leans, or one wall is longer than the other | a picture with strong perspective: what is nearer was painted larger | a picture from further away with a long lens; `--seed 2` seldom helps |
| legs grown together, a handle filled in | they touch or hide each other in the picture | a picture that shows air between them |
| a dark or light patch in the colour that light cannot explain | a hard shadow or shine in the picture | a picture in softer light |
| the back is plain or odd | the picture does not show it | the sheet with four views; or say so; another seed, or `--turn` the good sides to where the player stands |

## Surfaces

| What you see | Why | Do |
|---|---|---|
| "The fine shape is not this model" | another model's `geometry.npz`, or the model was bent since | the right file; `--was` with the file as it was made; or without `--fine` |
| "another colour than the accepted model at the same place" | the bake met the other side of something thin | do not use the file; report the places and the numbers in `result.json` |
| lines of the ground shine through the model | the mesh is open along its seams | the command closes it when it can; look for cracks and report them |
| dark leather looks blue or pink outdoors | it is too smooth and mirrors the sky | its material; roughness about .8 |
| leather or cloth shines like metal | the model's own metal map | give the part its material in a recipe |
| steel looks like grey wood | the paint's grain is another material's | `"paint": "library"` for that part |
| it looks right in a hard sun, flat in the game | a hard sun flatters every bump | judge in the light it will be used in |
| relief looks inside out | the green of the relief map is turned over | `check` finds it (it says DIRECTX); do not turn it by hand |
| `FOR A PERSON` | it still looks flat at the limit of its material | report it. A smooth thing may be right as it is |

## Always

Read the log that the message names. If a step fails twice in the same way, stop and tell the user what you know: which step, its last line, what you tried.

## Skeleton and movements

| What you see | Why | Do |
|---|---|---|
| "the rig step takes a model of one piece" | several meshes in the file | the model as `surface` wrote it; or join the parts in Blender |
| "does not stand on the ground", "moved or turned" | the model is not placed as `make` places it | put it on y = 0, looking to +z, and apply the move to its points |
| "these places cannot be right" | a joint in `joints.json` is missing, too high, or left and right are changed over | the sentence names it; the model's own left is at +x |
| long points of cloth between arm and body | the arm lies against the cloth in the model | `limb` smaller, `cloak` and `bare`: [rig.md](rig.md) |
| feet slide in the game | the model goes ahead at another speed than its walk | `pace_m_a_second` in `result.json` |
