# Installing Galatea

## What you need

| | For | Where from |
|---|---|---|
| Claude Code | the skill | [claude.com/claude-code](https://claude.com/claude-code) |
| Python 3.11 or newer | everything | [python.org](https://www.python.org/downloads/) |
| Blender 4.2 or newer (tried with 4.5 and 5.3) | heads and surfaces | [blender.org](https://www.blender.org/download/) |
| An NVIDIA card with at least 21 GB free, better 23 (13 GB when it works from one picture) | only to make props, buildings and creatures from a picture; measured on an RTX 3090 with 24 GB. A 16 GB card should do from one picture, but nobody has tried; under 16 GB it is refused. Windows only | |
| Godot 4.4 or newer (tried with 4.7) | only to look at a head with its skin material | [godotengine.org](https://godotengine.org/download/) |

8 GB of free memory and about 1 GB of disk for each head. Heads and surfaces need no graphics card.

## The plugin

**Inside Claude Code**, type:

```
/plugin marketplace add Unified-Source/Galatea
/plugin install galatea@galatea
```

**Or in a terminal:**

```
claude plugin marketplace add Unified-Source/Galatea
claude plugin install galatea@galatea
```

Start a new session afterwards, so that Claude knows the skill.

**From a copy on your disk**, for example to change it:

```
git clone https://github.com/Unified-Source/Galatea
claude plugin marketplace add ./Galatea
claude plugin install galatea@galatea
```

## The first start

Say to Claude: *Set up Galatea.* It runs two commands, which you can also call yourself from a clone:

```
python plugin/galatea/galatea.py doctor
python plugin/galatea/galatea.py setup heads
```

`doctor` changes nothing. `setup heads` shows what it would fetch (numpy, scipy, OpenCV and Pillow, about 120 MB from pypi.org) and stops; with `--yes` it fetches them into
a folder of their own, `.galatea` in your home folder. Your other Python programs are not touched.

A creature that will get bones is happier with even triangles (`surface --kind figure`). That needs one more package, pymeshlab, which is under the GPL: `setup figures`, about 60 MB, asked for in the same way.

### Props, buildings and creatures

This part is separate, because it is large. Say *Set up Galatea's models*, or:

```
python plugin/galatea/galatea.py setup models
```

It lists everything first: about 40 GB from huggingface.co and github.com, PyTorch from pytorch.org and a few packages from pypi.org, each with its licence. With `--yes` it fetches
them, checks every file and goes on where it stopped if the line breaks. You need Python 3.11 or 3.12 for it, on Windows.

One model you fetch yourself, because its owner wants you to accept their terms: DINOv3 ViT-L/16 by Meta. `setup models` names the page and the three files. Then:

```
python plugin/galatea/galatea.py setup models --dino "C:\Users\you\Downloads\dinov3" --yes
```

### Blender

If Blender is not found, tell Galatea where it is, once, in the variable `GALATEA_BLENDER`:

```powershell
setx GALATEA_BLENDER "C:\Program Files\Blender Foundation\Blender 4.5\blender.exe"
```

```bash
export GALATEA_BLENDER=/opt/blender/blender      # in ~/.bashrc or ~/.zshrc
```

## Is it working?

```
python -I plugin/galatea/tests/run.py              # about a minute
python -I plugin/galatea/tests/run.py --blender    # with real bakes, about seven minutes
```

## Updating

```
claude plugin marketplace update galatea
claude plugin update galatea@galatea
```

An update replaces the plugin's folder. If you changed something there, copy it out first, or work in a clone as above. Your heads, results and settings lie elsewhere and stay.

## Taking it away

```
claude plugin uninstall galatea@galatea
claude plugin marketplace remove galatea
```

Then delete the folder `.galatea` in your home folder. Results are in the `galatea-out` folders where you worked.

## When it does not work

- **Claude does not use the skill:** start a new session; `/plugin` shows whether it is on. You can also call it by name: `/galatea:galatea`.
- **"Blender was not found":** see above. `galatea.py doctor` says what it finds.
- **The packages do not install:** `galatea.py setup heads --yes` prints pip's own message. Behind a company's network pip may need its settings.
- **`make` says the card has too little room:** close other programs that use it, a browser with many videos among them.
- **Anything else:** open an issue with the line that starts with STOPPED and the end of the log it names. Do not attach portraits of people.
