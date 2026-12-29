# The three portraits

The head is read from three pictures of **one person**: front, half (turned 30 to 40 degrees) and a true side view. They may be photographs or
come from an image tool. Their quality decides the head's quality more than anything else, so spend the time here.

## What every picture must be

- The same person, the same day, the same size of the head, the same light and the same skin tone in all three.
- **Calm:** neutral face, mouth closed, eyes open and looking straight ahead. A smile in the pictures is built into the bones of the head.
- Hair off the forehead, the temples, the ears and the neck (tied back is best). What hair hides cannot be read.
- One even, light, plain ground, clearly another colour than the skin. Nothing else in the picture.
- Soft light from the front, without hard shadows and without a coloured lamp.
- Camera at eye height, from about two metres with a long lens, so the nose does not grow. The head level.
- No glasses, no strong make-up, bare neck down to the collar.
- A shaved face or a stubble is best: through a stubble the jaw is seen. A short, trimmed beard works: the jaw is looked for a few millimetres inside its edge. Say that this jaw is a guess. With a long beard, ask for pictures without it.
- Large: the pupils of the front picture at least 190 pixels apart (1024 x 1536 with the head filling the picture is good). Enlarging a small one does not help.
- Realistic, or drawn in the manner of an animated film with light and shade on the face (then set `sculpt` in [hair-and-skin.md](hair-and-skin.md)). A flat cartoon does not work, and very big eyes come out smaller than drawn.

| Picture | The head | How to see that it is wrong |
|---|---|---|
| front | looks straight into the camera | one ear shows more than the other, the nose is off the middle |
| half | turned 30 to 40 degrees **to the picture's left**; both eyes still to be seen | the far eye touches the edge of the face: turned too far |
| side | a true profile, 90 degrees, looking to the picture's left | any of the far eye, its lashes or the far brow can be seen: not a profile. This is the commonest fault of image tools |

A picture that looks to the right is mirrored by the command, and it says so: a mole then sits on the other cheek.

## Prompts for an image tool

Use Qwen-Image 2.1 on the user's own computer: what it is, its licence and how to ask are in [views.md](views.md). Any other tool that keeps a person the same from picture to picture
will do too. Make the front first, choose it with the user, then give it to the tool as the
reference for the other two. Fill in the person once and keep that sentence the same in all three.

**Front**

> Photorealistic studio portrait of [age, sex, build, skin tone, face, eyes, brows, marks such as moles and freckles]. Head and bare neck, facing straight into
> the camera, head level, neutral calm expression, mouth closed, eyes open looking into the lens. Hair [colour] pulled back tightly, off the forehead, temples,
> ears and neck. Plain light grey background, soft even frontal light, no hard shadows, 100 mm lens at eye height. Natural skin with visible pores, no
> make-up, no jewellery, no glasses. Sharp from the nose to the ears. Vertical, 1024 x 1536, the head fills two thirds of the height.

**Half** (with the front picture as the reference)

> The same person, same hair, same light, same background and exactly the same size of the head. The head and shoulders are turned 35 degrees to the left of the
> picture. Both eyes are visible and look the same way as the nose. Neutral calm expression, mouth closed.

**Side** (with the front picture as the reference)

> The same person, same hair, same light, same background and exactly the same size of the head. A strict side profile at 90 degrees, facing the left edge of the
> picture: only one eye, one brow and one nostril are visible, the ear is in full view, the nose is the outermost point. Neutral calm expression, mouth closed.

If the side comes back at 60 or 70 degrees, say so and ask again: "turn further, until the far eye and its lashes have disappeared". If the three have different
sizes, put them side by side and crop or scale them so that the distance from the eyes to the mouth is the same in all three.

## Before you start the command

Look at all three pictures and answer for yourself: one person? calm? level? plain ground? forehead, ear and jaw line free? is the side a true profile? same skin
tone? Then run `head`; it measures what can be measured and says in a sentence what is wrong. The rest is your eye.

## A second set, for the colour only

If the user loves the look of one portrait (its skin, its light) but it is not calm or its hair covers the face: build the shape from three calm ones, and
give the colour of the loved one afterwards. See "colour from another portrait" in [heads.md](heads.md).
