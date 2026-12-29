# Setting up

`galatea.py doctor` says what is there and what is missing. `doctor --json` gives the same for you to read.

| Part | For | How |
|---|---|---|
| Python 3.11 or newer (3.11 tested) | everything | the user's own |
| Blender 4.2 or newer (4.5 tested) | heads and surfaces | the user installs it from blender.org. It is found on the PATH and in the usual folders; otherwise set `GALATEA_BLENDER` to the program file |
| numpy, scipy, OpenCV, Pillow | heads and surfaces | `setup heads` makes an environment of its own for them in `~/.galatea/env/heads` |
| pymeshlab | only for `surface --kind figure` (even triangles for a creature that will get bones) | `setup figures` adds it; it is under the GPL |
| the models, PyTorch | only for `make` and the sculpt of `portrait` | `setup models`: about 40 GB to fetch, an NVIDIA card with at least 21 GB free for four level views, 13 GB for one picture (tried on 24 GB cards only; under 16 GB `setup models` refuses), Python 3.11 or 3.12 on Windows |
| Godot 4.4 or newer (4.7 tested) | only for `look` and the skin material | optional; `GALATEA_GODOT` |

Heads and surfaces need no graphics card and no AI model. About 8 GB of free memory and 1 GB of disk for each head are enough.
Measured on Windows 11. Linux and macOS are not tested yet: say so if the user is on one of them.

## Rules for `setup`

`setup heads`, `setup figures` and `setup models` without `--yes` print what they would fetch and stop with code 3. Show that to the user. `--yes` is for after their answer.
It installs nothing into the user's other Python programs. To take it away again, delete the folder it names.

## Where things are

| Variable | Meaning | Left out |
|---|---|---|
| `GALATEA_HOME` | settings and packages | `~/.galatea` |
| `GALATEA_OUT` | results | `galatea-out` in the present folder |
| `GALATEA_BLENDER`, `GALATEA_GODOT` | program files | looked for |
| `GALATEA_PYTHON_HEADS` | a Python that already has the packages | the one from `setup`, or the one running |
| `GALATEA_PYTHON_MODELS` | the same for `make` | the one from `setup models` |
| `GALATEA_GPU` | number of the graphics card for `look` | Godot's own choice |
