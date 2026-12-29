# Galatea

**Pictures to 3D game assets, on your own computer.** Galatea is a skill for Claude Code: you say what you want, Claude runs the steps, checks them and
shows you the result. Galatea's own code uploads nothing and has no account and no fee of its own; Claude Code has its own account, and the pictures
Claude looks at while it works go to Anthropic as in any Claude Code session.

- **Heads.** Three portraits of one person (front, half, side) become a realistic head: grey shape first, then real skin with its freckles and pores, brows and
  lashes as single hairs. No graphics card and no AI model needed. A second step adds hair, close-up skin and eyes; for its best shape
  it wants an NVIDIA card with about 17 GB of memory, and without one it keeps the grey head's shape.
- **Surfaces.** A model that looks flat or like plastic gets relief, shade, roughness and metal, and keeps its outline and its colours.
- **Check.** Measures whether the texture maps of a GLB file are sound: whole, turned the right way, and not blank.
- **Props, buildings, creatures.** One picture of a thing becomes a painted 3D model, then a light game model with relief and materials. This runs the open models
  Pixal3D and TRELLIS.2 on your own NVIDIA card. Everything else also works without a card.

- **Skeleton and walk.** A creature on two legs gets a skeleton and two movements, waiting and walking, and takes on movement files of your own.

## Install

You need [Claude Code](https://claude.com/claude-code), Python 3.11 or newer and [Blender](https://www.blender.org/download/) 4.2 or newer.

In Claude Code, type these two lines:

```
/plugin marketplace add Unified-Source/Galatea
/plugin install galatea@galatea
```

Then start a new session and say what you want, for example:

> Set up Galatea.

Claude looks at what is there, tells you what is missing, how large it is and under which licence, and asks before it fetches anything. After that:

> Make me a head from these three portraits: front.png, half.png, side.png

> This chest looks like plastic. Give it a real surface: chest.glb, it is oak with iron bands.

> Turn this picture into a model for my game, it is 90 cm wide: chest.png

More ways to install it, updating, taking it away again and what to do when something is missing: [docs/INSTALL.md](docs/INSTALL.md).

## How a head is made

1. You give three portraits, or Claude writes the prompts for an image tool; it points you to Qwen-Image 2.1, which runs on your own card. They must be calm, evenly lit and of the same person.
2. Galatea reads the lines of the face, finds the cameras and builds a **grey head**. You get a sheet with each portrait beside it.
3. **You decide.** Nothing goes on before you say yes to the shape.
4. The skin of the portraits is laid on, with its light taken out; then eyes, brows, lashes. The result is one GLB file for any engine, and a ready skin material for Godot.

About five minutes of computing on the desktop PC it was built on (16 threads): three for the grey head, two for the skin. Older ones take longer.

Two examples of the sheet from step 2, exactly as Galatea makes it: the portrait, the grey head, and where the light on the two still differs, from the front, half
turned and from the side. Under them stand the measures and the line of the neck. Hair is not part of this step.

| A cartographer | A textile artist |
|---|---|
| ![The sheet of a man with a short beard: three portraits, his grey head in the same three views, the comparison of the light, the measures](docs/showcase/cartographer-sheet.jpg) | ![The sheet of a woman: three portraits, her grey head in the same three views, the comparison of the light, the measures](docs/showcase/textile-artist-sheet.jpg) |

And the same two after step 4, seen in Godot with the skin material that comes with Galatea:

![The man's front portrait and his finished head with skin, short beard, brows and lashes, from the front, half turned and from the side](docs/showcase/cartographer-finished.jpg)

![The woman's front portrait and her finished head with skin, freckles, brows and lashes, from the front, half turned and from the side](docs/showcase/textile-artist-finished.jpg)

The portraits were made with an image generator; both people are invented.

### Hair, close-up skin and eyes

A finished head goes on with `portrait`. Each pair shows the portrait and, right beside it, the model from the same side, drawn in Blender from Galatea's own maps and hairs:

![A lighthouse keeper of 52 with grey hair and stubble: his portrait beside his model, from the front and half turned](docs/showcase/lightkeeper.jpg)

![A botanist of 33 with long black hair parted in the middle: her portrait beside her model, from the front and half turned](docs/showcase/botanist.jpg)

The same two in five kinds of light. Skin that only looks right in one light is painted, not made:

![Both heads in beauty light, Rembrandt light, window light, evening sun and between two rim lights](docs/showcase/lights.jpg)

Drawn people work too, with one setting for the shape:

![A navigator in the style of an animated film, with freckles and an auburn bob: her portrait beside her model, from the front and half turned](docs/showcase/navigator.jpg)

![A clockmaker in the same style, with ginger hair and a big nose: his portrait beside his model, from the front and half turned](docs/showcase/clockmaker.jpg)

All four are invented; their portraits were painted on our own computer.

## What got better in the heads

**The shape**

| Before | Now |
|---|---|
| The grey head was built from the lines of the face alone, so cheeks, folds and bags stayed soft | TRELLIS.2 models the face a second time. Galatea cuts that face out, lays it on the grey head and takes over cheeks, folds and bags. Lids, lips, nostrils and ears stay the head's own, because a sculpted copy melts them |
| Where a jaw lay in its own shade or under stubble, its line was read up to 7 mm too far inside, and the jaw came out too narrow | The line is followed out to the edge of the person against the plain ground |
| - | A sculptor's face is smaller under its hair than it is painted: 2 to 8 % on our four people. So head and hair are seated by the outline in the portraits, and the face gets its own size |
| Fair or red brows could be missed, and shade under a lock of hair could be taken for one | Brows are told from the skin round them by lightness and colour together |

**The skin**

| Before | Now |
|---|---|
| The portrait was laid over the whole face, so a painted lip or lid could lie beside the modelled one | Lips, nostrils, lids and ears are cut out of the picture and drawn from the head's own lines. Tone, freckles and wrinkles still come from the portrait, and the borders are blended |
| Skin shines twice: broadly from its own surface and tightly from the oil on it. Only the Godot material knew that; in other engines a face could look flat, like powder | Every head brings its own map of the second shine, strongest on forehead, nose and chin and broken up by the pores |
| How deep light goes under the skin was one setting for the whole face | A map for each head, with the depths measured in real skin: red goes deepest, then green, then blue. Shadows get a soft, warm edge |
| The fine wrinkles of the portrait were paint on the skin | They are relief too, so they turn with the light |

**Eyes and hair**

| Before | Now |
|---|---|
| Eyes sat at one depth for everybody | Each eye is set into its own lids. The iris is a shallow dish behind a clear cornea |
| Heads were bald | Hair, brows and beard grow hair by hair, in the direction, length and colour the portraits show, with fine short hairs at the hairline |
| - | The portraits say how much hair there is, the sculpt gives it its waves and locks. A groove only counts where it runs with the painted hair |
| - | Grey stubble is read hair by hair, dark and white ones, with skin between them |

You get nineteen maps for any engine, for skin, eyes and hair, and the hairs themselves as curves:

![Ten of the maps: colour, relief (strengthened here, or it could not be seen at this size), roughness, second shine, light under the skin, shade in the folds, iris, and the hair's density, direction and colour](docs/showcase/maps.jpg)

## How a prop, a building or a creature is made

1. You give a picture of the thing alone, whole, on a plain ground. For a prop or a building a second one goes with it: a sheet that shows it level from the front, the right, the back
   and the left. With one picture only, Claude points you to Qwen-Image 2.1 for the other sides, writes the prompts and checks what comes back. Its licence is for research and evaluation, not for
   commercial use; any other image tool works too.
2. Galatea cuts it out, makes the shape, closes it, stands it upright, gives it its real size and paints it. You get a sheet with the picture beside the model, painted and grey.
3. **You decide**, as with the heads. Another seed gives another reading.
4. The painted model becomes a light one with relief, roughness and metal.

Three examples, each from one picture and a sheet of its sides (the creature from its four sides), as they came out of step 4 and drawn in Blender:

![A wooden chest with iron bands: the picture, the finished model, its shape in grey](docs/showcase/chest.jpg)

![A small half-timbered house with a red tiled roof: the picture, the finished model, its shape in grey](docs/showcase/bakery.jpg)

What is not right on these two: on the chest's back some iron colour lies on the wood beside the bands, and the back roof of the house has two grooves with pale paint in them.

One creature made, standing still:

![A giant tortoise with moss and mushrooms on its shell: the picture, the finished model, its shape in grey](docs/showcase/tortoise.jpg)

It needs a second, larger download of about 40 GB, which Claude only suggests when you want this part. One of the models, Meta's DINOv3, has terms of its own; you
accept them on Meta's page yourself.

## What it cannot do yet

- No teeth, no tongue, no face movements and no bodies. Hair is a still groom: it does not move, its back is worked out from the sides, big waves come out smoother than painted, grey stubble a little browner and thicker, and braids are not laid strand over strand.
- Drawn faces work in the manner of an animated film, but the model keeps a person's build: very big eyes come out smaller than drawn. Flat cartoons without light and shade are not what it was made for. Not tried with children. A short beard is all right: the jaw under it is worked out from the beard's edge, so it is a good guess, not a measure. A long one hides too much.
- The skeleton is for creatures on two legs with two arms. Four legs, wings, tails and single fingers do not move. Cloth goes along with the body; it does not blow or fall by itself. The joints are guessed first and need a look.
- Props come as one closed skin: lids, doors and wheels are not parts of their own. With one picture only, the sides it does not show are a guess.
- `make` was measured on one kind of card, an RTX 3090 with 24 GB: about ten minutes a model. With the sheet of four views it took 16 to 23 GB of the card's memory, and one reading in seven did not fit at all (another seed did); from one picture it took up to 12.3 GB. A 16 GB card should do for one picture, but nobody has tried; smaller ones are refused.
  This part runs on Windows only.
- Measured on Windows 11. For heads and surfaces, Linux and macOS should be close, but nobody has tried them.
- The skin material exists for Godot only. In other engines the head comes with ordinary maps.
- It is only as good as the three portraits.

## Planned for future updates

- **Bodies:** whole characters to go with the heads. Being worked on, not in this version, no date yet.

## Without Claude

Everything is one command, and Claude only calls it:

```
python plugin/galatea/galatea.py doctor
python plugin/galatea/galatea.py head ada front.png half.png side.png
python plugin/galatea/galatea.py make chest.png --kind prop --width 0.9
python plugin/galatea/galatea.py rig ghoul.glb --name ghoul
```

`plugin/skills/galatea` is written for Claude, but it reads well for people too.

## Better together

If you tune Galatea and it gets better, Claude will ask you whether you would like to offer the change to everybody as a pull request. You see every line
before anything is sent. After a no it asks again when you use the skill three days later or more; tell it not to ask again, and it will not.
How it works by hand: [CONTRIBUTING.md](CONTRIBUTING.md).

## Pictures of people

Use portraits of yourself, of people who agreed, or of people who do not exist. What you make is your responsibility.

## Licence

The code is under the [MIT licence](LICENSE). What others made and Galatea uses has its own licences: [plugin/THIRD-PARTY.md](plugin/THIRD-PARTY.md).
Galatea claims no rights in what you make; the licences of the models you use still apply.
