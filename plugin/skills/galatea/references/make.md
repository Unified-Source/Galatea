# Make: from pictures to a model

- `galatea.py make PICTURE --kind prop|building --views SHEET [--name NAME] [--height M | --width M | --length M]`
- `galatea.py make PICTURE --kind creature [--back P] [--left P] [--right P] [--name NAME] ...`

**Props and buildings:** Pixal3D reads four level views at once and makes the form; TRELLIS.2 goes over it again at its finest setting, with the picture of the whole thing before it,
for the edges. **Creatures:** TRELLIS.2 gives a first rough shape and Pixal3D the finished one; with pictures of several sides TRELLIS.2 makes all of it. The colour always comes from
TRELLIS.2; a prop is painted three times, the painting closest to PICTURE is kept, and when it is clearly darker than PICTURE its lightness is raised. Both models run on the user's own NVIDIA card, one at a time. Nothing is uploaded.

## Before the first time

`setup models` prints what would be fetched, from where, under which licence and how large it is, and stops with code 3. **Show that to the user and wait for
their yes**, then `setup models --yes`. One part, DINOv3, has Meta's own terms: only the user can accept them, on Meta's page. The command says which three files
to save and where; `setup models --dino FOLDER` takes them in. Never look for a copy of it elsewhere.

## The picture

It decides more than any setting. Look at it yourself first.

- One thing, whole, not cut off at the edge, with some air round it. No hand, no second thing, no text.
- One plain light colour behind it, or a PNG with a clear background. A soft shadow under it is all right; a floor, a room or a landscape is not.
- **Prop, building:** from the front and a little from one side and above, so that two sides and the top can be seen.
- **Creature:** from the front and a little from one side, standing, all legs apart and in sight, mouth closed.
- Even light. Hard shadows and mirror shine become part of the paint.
- 1024 pixels or more on the longer side.
- Not good at: glass, water, smoke, hair and fur in single strands, chains, nets, thin wire, lettering.

No picture yet, or only one side of it: point the user to Qwen-Image 2.1, see [views.md](views.md). A prompt for the first picture, for it and most other image tools:

> One single [thing] alone, whole, in the middle of the picture with air around it, seen from the front, turned a little so that one side is visible, the camera
> slightly above it. Plain light grey background, no floor line, no text. Even soft studio light, realistic product photo, matte real materials, fine surface detail.

### Props and buildings: a sheet with four level views

Always ask for it; it is what makes a prop or a building right on every side. Two pictures, then:

1. `PICTURE`, as above: turned a little, seen from slightly above. It gives the colours and the fine edges.
2. `--views SHEET`: the same thing four times in one row, in this order: **front, right side, back, left side**. It gives the form.

The four are elevations, like an architect's drawing: the camera dead level and square to the side, no perspective, **no top to be seen**, all at one scale. "Right side" is the side
that lies on the right in the front view, so its front edge points **left** in that view: what sticks out at the front (a lock, an awning) is at the far left there,
and at the far right in the left side.

Give Qwen-Image 2.1 (or another image tool) PICTURE and this prompt, with the last part filled in:

> Repaint the supplied object as an orthographic turnaround sheet for a 3D artist. Keep its exact character, proportions, materials, colours, wear and details. Ultra-wide panoramic sheet.
> Exactly four separate views next to each other in one horizontal row: FRONT, RIGHT SIDE, BACK, LEFT SIDE. Render each elevation dead level: strict parallel projection, absolutely no
> foreshortening, no three-quarter view, no view from above, the top surface is not visible. All four are at EXACTLY THE SAME SCALE AND HEIGHT, with perfectly aligned base line and highest
> point. Front and back are equally wide with mirrored outlines, right and left are equally wide with mirrored outlines. [For each view one sentence: what is seen there, and at which end
> the thing that stands on one side only is.] Pure solid white background, no border, no text, no labels, no shadow on the ground, nothing around the object. Plenty of white space
> between the four views, every view fully visible. Photorealistic, sharp, soft even light.

About 2700 x 830 pixels is a good size. Have two to four sheets made and look at them: does the chimney or the lock stand at the right end in all four? `make` measures the rest. It
refuses a sheet whose views differ by more than 3 % in height, or whose opposite sides differ by more than 5 % in width or are not each other's mirror image. Then have the sheet drawn again; never stretch a view to fit.

What stands out from one side only shows at the edge of its neighbours: a lock on the front sticks out a little in both side views. Sometimes the model then builds it twice, once at each
corner. Paint it out of the side views (white over it, up to the wall) and run again; the front view alone puts it in the right place.
The same with flat things that are on one side only: hinges on the back of a chest came out on its front too, and pushed the lock flat. When they do not matter, leave them out of the
sheet, or paint them over with the wall beside them.

Four single pictures work as well: `--front --right --back --left`, all four, level.

With PICTURE alone a prop or a building still comes out, but its back is a guess. Say so.

### Creatures: pictures of the other sides

One picture is enough, but then the back is a guess. `PICTURE` is then the front, **straight on and level**, and `--back`, `--left` and `--right` show the rest; fewer are all right.
`--left` is the side that lies on the left in the front picture: the creature looks to the **right** in it. All in the same pose, the same light, the same height of the camera.

The prompts for the four sides, and how to ask, are in [views.md](views.md). Image tools often mix up left and right. Take one thing that stands on one side only (a scar, a torn ear) and follow it through all pictures. If it is on the wrong side in both side
pictures, mirror both and swap them.

> Show exactly the same [creature] from behind: the camera has gone round to the opposite side. The same shape, proportions, colours and details, the same pose.
> Photographed level, at the height of its middle, with a long lens. The whole thing in the picture with space around it. Plain light grey background, soft even light, no shadow.

`make` cuts the thing out itself and says so when the background is not plain enough, the thing touches the edge, or it is too small. Pass that on; do not
paint over it.

## Size

Name one real size when it is known: `--height`, `--width` (left to right) or `--length` (front to back), in metres. Without one, the longest side is 1 m and
the result says that nobody named it.

## What comes out, in `galatea-out/make/NAME`

| File | What it is |
|---|---|
| `SHEET.jpg` | the picture beside the model from four sides, painted and grey: this is what a person looks at |
| `painted.glb` | the painted model, about 100,000 triangles |
| `geometry.npz` | the fine shape, for the next step |
| `result.json` | measures, and what nobody has looked at |
| `log/` | the words of each step |

## The way

1. `make`. It ends with **FOR A PERSON**, always: no number can say whether a model is the thing in the picture.
2. Look at `SHEET.jpg` yourself. Compare part by part: legs, handles, windows, the roof line. Look at every side. Look at the grey row: paint hides faults
   of the shape. Tell the user what differs, then show it.
3. Something is wrong: `--seed 2` (then 3) gives another reading of the same pictures. After three, the pictures are the reason: make better ones.
4. The wrong side is the front: the same words again with `--turn 90` (the side on the left of the front view comes to the front), `180` or `270`. Takes seconds.
5. After the user's yes, the light game model with relief and materials:
   `surface galatea-out/make/NAME/painted.glb --fine galatea-out/make/NAME --kind prop --material wood` (or a recipe; for a building add `--triangles 30000`; for a creature `--kind figure`, which needs `setup figures`). See
   [surfaces.md](surfaces.md).

Run again with the same words, and it goes on where it stopped. `--fresh` begins again.

## What it is not

One closed skin: a door does not open, a lid does not lift, a wheel is not a part of its own. Rooms inside a building are closed off. No bones and no animation. Two sides can differ
where the thing should be symmetrical.
