# Portrait: the full face, skin maps, eyes and hair

`portrait NAME` goes on from a head that `head NAME --approved` has finished. It gives the face its softer forms, skin made for close-ups, eyes, and hair, brows and beard hair by hair.

## What it does, and why in this way

| Step | What happens |
|---|---|
| `pictures` | cuts the person out of the three portraits |
| `sculpt` | TRELLIS.2 models the head from them. Needs `setup models` and an NVIDIA card (16.9 GB measured), about ten minutes. When the card is too small for the finest setting it is tried once more a step coarser. `--no-sculpt` leaves it out |
| `build` | seats the sculpt by the outline of head and hair in the portraits, gives its face its own size (a sculptor makes it 2 to 8 % too small), cuts the face out and takes over its middle forms only: cheeks, folds, bags. Ears, lids, lips and nostrils stay the head's own, because a sculpt melts them. Then the skin picture and the hair: how much there is comes from the portraits, its waves and locks from the sculpt. About four minutes. `portrait/facts.json` says how well the outlines agree (`outline`, good from 0.92) and what was left between the faces (`face_mm`, middle under 2) |
| `tone` | matches the skin's colour to the portrait under the same light |
| `maps` | writes every map; `maps/maps.json` says what each one holds |
| `scene` | the Blender scene, built from these maps only |
| `lights` | the same head in five kinds of light, `LIGHTS.jpg` |
| `sheet` | `SHEET.jpg`: each portrait above the model |

The skin comes from the portrait only where a picture can be trusted: tone, freckles, wrinkles, pores. Round the lips, nostrils, eyes and ears it is drawn from the head's own lines. A painted lip that lies two millimetres beside the modelled one is seen at once; a drawn one always fits.

## Steps for you

1. The head must be finished, and a person must have said yes to the grey head. Its settings go into `character.json`, in `heads/NAME`.
2. Choose the hair: `portrait NAME --hair STYLE`.

   | Style | For |
   |---|---|
   | `swept` | hair combed back or to the side, pinned up, braided |
   | `short` | a crop, tousled short hair |
   | `loose` | hair that falls: a bob, long hair. A parting is found when skin shows in it |
   | `curls` | small tight curls |

3. Look at `SHEET.jpg` first, then at `LIGHTS.jpg`. Hard light from the side shows what soft light hides: skin like wax or powder, dead eyes, an edge at the hairline.
4. Show both to the user and name what differs. It is finished when a person says so.

## Settings in `character.json`

| Key | What it does |
|---|---|
| `hair` | `{"style": "swept"}` and any single value of the style: `count`, `long` (mm, from, to), `lift`, `lock`, `curl`, `wild`, `stray`, `thick`, `relief`, `soft` (how many fine short hairs at the hairline), `color` (linear), `seed`, `part` (mm from the middle of the head to the parting, plus = to the person's left; needed when the portrait shows a parting but no skin in it). `"off": true` for a bald head |
| `brows`, `beard_hairs` | the same for brows and beard; `"off": true` leaves them away |
| `sculpt` | `{"large": 0.85}`: for a drawn or animated face, which is not built like a person's. The head then takes the sculptor's cheeks, jaw and brow as well, not only folds and lips. Leave it out for a realistic person |
| `portrait` | `{"pores": 1.0, "oil": 1.0}`: how deep the pores are, and how strong the tight second shine is. Dry or powdered skin: .5; sweat: 1.4 |
| `ground` | the backdrop, three linear values |

After a change: `portrait NAME --from build` for hair, `--from tone` for pores. The sculpt is not made again.

## Lights

`studio` (a softbox), `side`, `evening`, `overcast` and `behind` are on `LIGHTS.jpg`. A photographer's setups are there too: `beauty`, `rembrandt`, `window` and `rim`, each with its own backdrop. For single pictures:
`blender --background --python portrait/scene_bl.py -- HEAD OUT front 96 4 1 light=beauty,rembrandt only`. `GALATEA_RENDER_CARD=3090` (a part of the card's name) lets the graphics card draw them.

## In an engine

`maps/` holds colour, relief (normal and height), roughness, oil, specular, scatter, thickness and occlusion for the skin, one repeating pore map, colour, relief and roughness for the eyes, and density, length, direction and colour for the hair.
Real skin shines twice: broadly from its own surface (`skin-roughness`), tightly from the oil on it (`skin-oil`, with three quarters of the roughness). An engine with one shine only makes the face look flat, like powder: use the oil map as the weight of a clear coat, or of the second lobe of a skin shader. Light scatters 3.7 mm deep for red, 1.4 for green, .7 for blue, times `skin-scatter`.
`hair.abc` holds the hairs as curves (Unreal's Groom and Blender read it), `portrait.blend` the whole scene.

## What it cannot do

- The back of the hair is worked out from the sides; no portrait shows it.
- Hair is read from three pictures. Braids, buns and strong curls come out as their outline with hair on it, not as separate strands that lie over each other.
- Big waves come out smoother than painted, and grey stubble a little browner and thicker. `beard_hairs` with its own `color` and `count` helps.
- It is a still portrait: the strands do not move, and the mouth and lids are not made for speech.
- A single fine hair of the portrait is never the same hair on the model. What has to agree is outline, direction, thickness and colour.
