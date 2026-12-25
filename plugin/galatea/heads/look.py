"""stills of a finished head in Godot, with Galatea's skin, lash and hair materials, in a plain soft light. Needs Godot 4.4 or newer and a graphics card.
    galatea.py look FILE.glb OUT_FOLDER          front, half, side, eyes, back, far"""
import json
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import places

# name, turn of the head in degrees, height looked at from the eyes, distance and width of the picture in metres, how far to the right it looks
VIEWS = [["front", 0, -.03, 1.4, .30], ["half", -34, -.03, 1.4, .34, .02], ["side", -86, -.03, 1.4, .34, .06], ["eyes", 0, -.004, .9, .12], ["back", 160, -.06, 1.6, .55], ["far", -12, -.10, 3.2, .80]]


def eyes_at(glb):
    """the height the file has its eyes at: every part of a head stands there"""
    b = glb.read_bytes()
    j = json.loads(b[20:20 + struct.unpack("<I", b[12:16])[0]])
    return max([n["translation"][1] for n in j["nodes"] if "translation" in n] or [0.])


def main(argv):
    if len(argv) != 2:
        print("galatea.py look FILE.glb OUT_FOLDER", file=sys.stderr)
        return 2
    glb, out = Path(argv[0]).resolve(), Path(argv[1]).resolve()
    godot = places.godot()
    if not godot:
        raise places.Missing("Godot was not found. Install Godot 4.4 or newer, or set GALATEA_GODOT to its program file. The GLB can be looked at in any other viewer too.")
    if not glb.is_file():
        raise places.Missing(f"There is no such file: {glb}")
    out.mkdir(parents=True, exist_ok=True)
    room = places.home() / "look"  # Godot writes beside a project, so it never runs in the plugin's own folder
    shutil.copytree(HERE / "godot", room, dirs_exist_ok=True)
    job = room / "job.json"
    job.write_text(json.dumps(dict(glb=glb.as_posix(), out=out.as_posix(), high=eyes_at(glb), views=VIEWS)), encoding="utf8")
    card = ["--gpu-index", os.environ["GALATEA_GPU"]] if os.environ.get("GALATEA_GPU") else []  # which graphics card, when there are several
    r = subprocess.run([str(godot), "--path", str(room), *card, "--rendering-driver", "vulkan", "--resolution", "64x64", "--windowed", "--script", "look.gd", "--", str(job)],
                       env=places.quiet_env(), capture_output=True, text=True, encoding="utf8", errors="replace", timeout=300)
    made = [x[5:] for x in r.stdout.splitlines() if x.startswith("LOOK ")]
    print("\n".join(made))
    if r.returncode or len(made) < len(VIEWS) + 1:
        print("\n".join((r.stdout + r.stderr).splitlines()[-15:]), file=sys.stderr)
        return 1
    return 0
