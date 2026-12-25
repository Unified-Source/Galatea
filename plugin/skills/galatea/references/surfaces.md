# Surfaces: kinds, recipes, verdicts

`galatea.py surface MODEL.glb --kind KIND (--material NAME | --recipe FILE.json) [--fine geometry.npz]` keeps the colour and the outline of a model and gives it
relief, shade, roughness and metal. The result is a new file in `galatea-out/surface/NAME`; the model itself is not touched.

With a fine shape (`--fine`, a dense mesh of the same model) the relief comes from real geometry. Without it, it comes only from the model's own mesh and its paint, and the result says so.

## Kind: how many triangles it may have

| Kind | Triangles | For |
|---|---|---|
| `keep` | as it is | anything with a skeleton, or whose mesh must not change: same mesh, same layout, same colour |
| `focus` | 4,000 | small things: rings, wands, charms |
| `one_hand` | 8,000 | tools and weapons for one hand |
| `two_hand`, `shield`, `prop` | 10,000 | larger ones, furniture, chests |
| `worn` | 12,000 | clothes and armour |
| `figure` | 30,000 | a creature that will get bones: even triangles, one closed skin |

`--triangles N` sets another number. A building: `--kind prop --triangles 30000`. The limits of `check` were read from things a hand can hold; a whole house has few
pixels for each centimetre, so it usually ends with FOR A PERSON for fine grain and blank plaster. Judge it by eye, from all sides.

## Material or recipe

Materials: iron, steel, bronze, silver, wood, bark, leather, cloth, fur, bone, horn, stone, flint, scale, wicker, rope, glass, skin, hair. Each has its own roughness and a
**limit** for how deep small marks may be. The limit is hard; do not raise it to pass a check.

A recipe names one main material and regions of others. The first region that fits a point wins:

```json
{"kind": "two_hand", "material": "wood",
 "regions": [
  {"material": "leather", "box": [[-0.05, 0.60, -0.1], [0.2, 0.68, 0.1]]},
  {"material": "iron", "box": [[-0.2, 0.68, -0.1], [0.2, 0.81, 0.1]], "paint": "library"}]}
```

Saved as `MODEL.recipe.json` beside `MODEL.glb`, it is found without `--recipe`.

| Key | A point fits when |
|---|---|
| `box` | it lies between two corners, in metres in the model's own frame (Y up, front +Z) |
| `light` | the paint's brightness is in this range (0 to 255) |
| `saturation` | the paint is that grey (0) or pure (1) |
| `red_minus_blue` | red minus blue is in this range: warm wood is over 90, grey steel near 0 |
| `green_over_red` | green divided by red: red leather about .4, bronze about .65, steel near 1 |
| `metal` | the model's own metal map has this value |

`"paint": "library"` replaces a part's grain with the material's own and keeps its broad colour. It changes paint the user accepted, so say that you used it.
`"colour_times": [r, g, b]` from .6 to 1.4 darkens or lightens one material, for leather or cloth that lost a false metal shine.

`result.json` prints which share of the surface each region took. Compare it with what you see: a region that took far more or less is wrong. Boxes are safer than colours: a worn iron band has brown spots that a
colour takes for wood, so name the band by its place.

## Verdicts

- **PASS (maps)**: the measured maps are sound. It is not "finished": `not_looked_at` lists what nobody has checked. Look at it, before and after, near and far.
- **FOR A PERSON**: something is over a limit; the reasons are listed. Show it and report it as it is.
- **REFUSED**: nothing was made, and the sentence says why.

`check FILE.glb` measures any file in the same way and changes nothing. A refusal there names the map and the measure.
