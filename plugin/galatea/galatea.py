"""Galatea: pictures to 3D game assets, on your own computer.

    python galatea.py doctor                              what is here, what is missing; changes nothing
    python galatea.py setup heads [--yes]                 the Python packages for heads and surfaces
    python galatea.py head NAME front.png half.png side.png    three portraits -> a grey head to look at
    python galatea.py head NAME --approved                after a person's yes: skin, eyes, brows, lashes, one GLB
    python galatea.py portrait NAME [--hair STYLE]        a finished head -> a portrait sculpt with its hair, brows and beard in single strands
    python galatea.py setup models [--yes]                the models for `make` and `portrait`: about 37 GB and a 24 GB NVIDIA card
    python galatea.py make PICTURE --kind prop --height 0.6    one picture -> a painted model (prop, building or creature)
    python galatea.py look FILE.glb OUT_FOLDER            stills of a head in Godot, with Galatea's skin material
    python galatea.py surface MODEL.glb --kind prop --material iron     relief, roughness and metal for a flat model
    python galatea.py rig MODEL.glb --name NAME           a two-legged creature gets a skeleton: the joints to look at; then --joints-right: it waits and walks
    python galatea.py check MODEL.glb                     are the relief, shade and shine maps of this file sound
    python galatea.py status                              the results so far
    python galatea.py changes                             which files of Galatea you have changed

Nothing is ever uploaded. Only `setup` uses the network, and it says what it will fetch before it does.
"""
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import places

HERE = Path(__file__).resolve().parent


def inside(kind, path, args):
    """runs a part of Galatea with the Python that has its packages"""
    return subprocess.run(places.script(path, *args, kind=kind), env=places.quiet_env()).returncode


def check(args):
    code = 0
    for f in args:
        code = max(code, inside("heads", HERE / "surface/flat.py", [Path(f).resolve()]))
    return code


def status(args):
    root = places.out()
    rows = []
    for f in sorted(root.glob("heads/*/character.json")):
        W = json.loads(f.read_text(encoding="utf-8"))
        glb = f.parent / (f.parent.name + ".glb")
        rows.append((f.parent.name, "head", "finished" if glb.exists() else "shape approved, skin not made" if W.get("shape_approved") else
                     "waits for a person's yes to SHEET.jpg" if (f.parent / "SHEET.jpg").exists() else "not finished; see log/", f.parent))
        if (f.parent / "portrait").is_dir():
            rows.append((f.parent.name, "portrait", "waits for a person's yes to portrait/SHEET.jpg" if (f.parent / "portrait/SHEET.jpg").exists() else "not finished; see portrait/log/", f.parent / "portrait"))
    for f in sorted(root.glob("make/*/order.json")):
        rows.append((f.parent.name, "make", "waits for a person's yes to SHEET.jpg" if (f.parent / "result.json").exists() else "not finished; run the same words again", f.parent))
    for f in sorted(root.glob("surface/*/result.json")):
        rows.append((f.parent.name, "surface", json.loads(f.read_text(encoding="utf-8")).get("verdict", "?"), f.parent))
    for f in sorted(root.glob("rig/*/joints.json")):
        rows.append((f.parent.name, "rig", "waits for a person's look at POSES.jpg" if (f.parent / "result.json").exists() else "waits for a look at PLAN.jpg", f.parent))
    if not rows:
        print("no results yet in", root)
    for name, kind, state, where in rows:
        print(f"{name:20s} {kind:8s} {state:40s} {where}")
    return 0


def main(argv=None):
    a = list(sys.argv[1:] if argv is None else argv)
    if not a or a[0] in ("-h", "--help", "help"):
        print(__doc__)
        return 0
    word, rest = a[0], a[1:]
    try:
        if word in ("doctor", "setup", "changes"):
            import care
            return getattr(care, word)(rest)
        if word == "status":
            return status(rest)
        if word == "head":
            sys.path.insert(0, str(HERE / "heads"))
            import head
            return head.main(rest)
        if word == "portrait":
            return inside("heads", HERE / "portrait/portrait.py", rest)
        if word == "look":
            sys.path.insert(0, str(HERE / "heads"))
            import look
            return look.main(rest)
        if word == "make":
            return inside("heads", HERE / "make/make.py", rest)
        if word == "surface":
            return inside("heads", HERE / "surface/surface.py", rest)
        if word == "rig":
            return inside("heads", HERE / "rig/rig.py", rest)
        if word == "check":
            if not rest:
                print("name one or more GLB files")
                return 2
            return check(rest)
    except places.Missing as e:
        print("MISSING\n" + str(e), file=sys.stderr)
        return 1
    print(f"There is no command '{word}'.\n{__doc__}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    for out in (sys.stdout, sys.stderr):  # Windows writes into a pipe in its old letters; a folder called "José" must arrive whole
        if out and not out.isatty():
            out.reconfigure(encoding="utf-8")
    sys.exit(main())
