# The other sides: Qwen-Image 2.1

Galatea wants more than one picture of a thing or a person, and most users have one. **Point them to Qwen-Image 2.1** (by Alibaba's Qwen team) for the rest: it takes
the picture they have as a reference and shows the same thing from another side. It runs on the user's own card, so nothing is uploaded, and it made the side
views of the chest, the bakery and the tortoise on Galatea's front page. It also draws a first picture from words alone.

Say this about it before the user fetches anything: it does not come with Galatea and `setup` does not fetch it. The user gets it from the Qwen team's own page and runs it in a program that knows it, ComfyUI for
example. Its licence is the **Qwen Research License** of 20 September 2026: research and evaluation, not commercial use. Someone who earns money with the result should
read it first. Any other image tool that keeps a thing the same from picture to picture will do; the prompts below stay the same.

If an image tool with Qwen-Image 2.1 is already at hand in this session, or the user has ComfyUI running, offer to make the pictures with it. Otherwise give the prompts, filled in.

## Which pictures are missing

| For | Needed | Prompts |
|---|---|---|
| a head | front, half, side | [portraits.md](portraits.md) |
| a prop or a building | the picture, and front, right, back, left, level | one sheet with all four: [make.md](make.md); one by one: below |
| a creature | front, back, left, right, level | below |

## How to ask

- The best picture there is goes in as the **first** reference. The result keeps its size.
- **Make the sides first, then the back**, with the front and both sides as references: the back has the least to go on.
- One view for each run, and two to four seeds for each view. Choose with the user.
- Say in words what is on the hidden side and what is **not** there ("the back has no lock"). Otherwise the front's things turn up again.
- What we used: the turbo file with 8 steps and no guidance, or the full one with 25 steps, three times slower and with less smooth surfaces. The 8-bit files ran on a card with 24 GB.

**A level view** (fill in the thing, its front, and one of the four)

> Turn [the wooden chest] so that [the side with the iron lock] faces the camera exactly: a straight front view.
>
> Show the back of [the wooden chest]: the camera has gone round to the opposite side, exactly 180 degrees from [the side with the iron lock]; [the side with the iron lock] is not visible.
>
> Show [the wooden chest] exactly from the side, 90 degrees: [the side with the iron lock] points to the left edge of the picture.
>
> Show [the wooden chest] exactly from the other side, 90 degrees: [the side with the iron lock] points to the right edge of the picture.

and behind each of them:

> It is exactly the same object as in the picture: the same shape, proportions, materials, colours, wear and details. Photographed level, at the height of its middle, with a long lens, no
> perspective distortion. The whole object is inside the picture with space around it, centred. Plain light grey seamless background, soft even light, no cast shadow. Photorealistic, sharp.

The front points to the **left** edge in the view of the right side (`--right`), and to the **right** edge in the view of the left side (`--left`).

## Look before you go on

Put all views side by side. The same thing, the same height, level, nothing cut off? Follow one thing that stands on one side only through all of them: image tools mix up left and
right. A wrong view is made again with another seed; it is never stretched or mended by hand to fit.
