"""three calm portraits of one person -> the grey head with its measures; then, after a person's yes to the shape, the finished head as one GLB.

    galatea.py head NAME front.png half.png side.png     stops at the grey head: RESULT/SHEET.jpg is what a person looks at
    galatea.py head NAME --approved                      skin, eyes, brows, lashes -> RESULT/NAME.glb
    galatea.py head NAME --from STEP [--to STEP]         again from one step on, after a setting was changed

RESULT is <results>/heads/NAME. Its character.json holds the settings (references/heads.md names them), log/ what every step said.
Steps: portraits prep read fine cheeks orbit sculpt trim parts neck ears measure pictures sheet | skin paintback iris hairs falls shade game
"""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import places

SHAPE = "portraits prep read fine cheeks orbit sculpt trim parts neck ears measure pictures sheet".split()
FINISH = "skin paintback iris hairs falls shade game".split()
STEPS = SHAPE + FINISH
LONG = {"read": "3 to 5 minutes", "fine": "2 to 4 minutes", "skin": "2 to 4 minutes", "shade": "1 to 3 minutes"}
# what a stop of these steps means for the person who made the pictures
LOST = {
    "prep": "The face was found in the front picture but not followed into the other two. Look at the half and the side picture: one person, one size, one light, plain ground, nothing before the face.",
    "read": "The outline of the face was lost in one of the pictures. Usual causes: hair over the cheek or the jaw, a ground close to the skin's colour, or a side picture in another light than the front.",
}


class Stop(RuntimeError):
    """the run ends here; the text is for the person"""


def folder(name):
    p = Path(name)
    return p.resolve() if len(p.parts) > 1 else places.out("heads") / name


def environment(H):
    f = H / "character.json"
    side = (json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}).get("side", {})  # how far the side picture is turned, and how firmly that is held
    return places.quiet_env(HEAD=H, THREADS=min(4, os.cpu_count() or 2), SMOOTH=18, SHADE=30, SM=14, SH=26, RUN=7, SIZE=.6, YAW=side.get("turn", 85), YAWHOLD=side.get("hold", 300))


class Run:
    def __init__(self, H):
        self.H, self.env = H, environment(H)
        (H / "log").mkdir(parents=True, exist_ok=True)

    def __call__(self, name, *jobs, allow=(0, )):
        t = time.time()
        if name in LONG:
            print(f"{name:10s} takes {LONG[name]}", flush=True)
        ps = [
            subprocess.Popen(j, cwd=HERE, env=self.env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf8", errors="replace",
                             **places.GENTLE) for j in jobs
        ]
        said = "".join(p.communicate()[0] for p in ps)
        log = self.H / "log" / (name + ".txt")
        log.write_text(said, encoding="utf8")
        if any(p.returncode not in allow for p in ps) or any(x.startswith("Traceback") for x in said.splitlines()):
            last = [x for x in said.splitlines() if x.strip()][-1:]
            raise Stop(f"The step '{name}' did not finish. " + LOST.get(name, "") + f"\nLast line: {last[0][:300] if last else 'nothing was said'}\nWhole log: {log}")
        print(f"{name:10s} {time.time() - t:5.0f} s", flush=True)
        return said, max(p.returncode for p in ps)


def settings(H, **given):
    f = H / "character.json"
    W = json.loads(f.read_text(encoding="utf8")) if f.exists() else dict(name=H.name, ears="human", pupils=62.)
    W.update({k: v for k, v in given.items() if v is not None})
    f.write_text(json.dumps(W, indent=1, ensure_ascii=False) + "\n", encoding="utf8")
    return W


def last_line(said):
    return ([x for x in said.strip().splitlines() if x.strip()] or [""])[-1]


def shape(H, W, run, do, pictures):
    py = lambda f, *a: places.script(HERE / f, *a)
    if "portraits" in do:
        said, code = run("portraits", py("portraits.py", H, *pictures), allow=(0, 2))
        for x in said.splitlines():
            if x.startswith("NOTE "):
                print("note:", x[5:])
        if code:
            raise Stop("\n".join("- " + x[8:] for x in said.splitlines() if x.startswith("PICTURE ")))
    if "read" in do:
        (H / "eye.json").unlink(missing_ok=True)  # it belongs to the cameras that are solved now
    if "prep" in do:
        run("prep", py("prep.py", H, *(H / f"in/{v}.png" for v in ("front", "half", "side")), W.get("pupils", 62.)))
    for name, args in (("read", ["read.py"]), ("eyes", ["eyes.py", "place"]), ("fine", ["fine.py", "fit.npz", "cams.json", "fine.npz"]), ("cheeks", ["cheeks.py", "fine.npz", "cams.json", "soft.npz"]),
                       ("orbit", ["orbit.py", "soft.npz", "soft.npz"]), ("sculpt", ["sculpt.py", "soft.npz", "sc.npz"]), ("trim", ["trim.py", "sc.npz", "trim.npz"]),
                       ("parts", ["parts.py", "trim.npz", "head.npz"]), ("neck", ["neck.py"]), ("ears", ["ears.py"]), ("measure", ["measure.py", "head.npz", "cams.json"])):
        if name in do or name == "eyes" and "fine" in do:  # the balls are placed once the cameras are known, before the lids are laid on them
            said, _ = run(name, py(*args))
            if name == "measure":
                print(last_line(said))
            for x in said.splitlines():
                if x.startswith("NOTE "):
                    print("note:", x[5:])
            if name == "ears" and W.get("hoops"):
                run("hoops", py("hoops.py"))
    if "pictures" in do:
        (H / "clay").mkdir(exist_ok=True)
        clay = lambda v: places.in_blender(HERE / "clay.py", "head.npz", "cams.json", H / "clay", v, "10", "soft")
        run("pictures", clay("half"), clay("front,side"))
    if "sheet" in do:
        run("sheet", py("sheet.py"))


def finish(H, W, run, do, out):
    py = lambda f, *a: places.script(HERE / f, *a)
    if "skin" in do:
        run("skin", py("skin.py"))
        if W.get("likeness"):  # the colour of a second set of portraits, laid on their own cameras
            run("likeness", py("likeness.py", W["likeness"]))
    for name in ("paintback", "iris", "hairs"):
        if name in do:
            run(name, py(name + ".py"))
    if "falls" in do and "falls" in W:
        run("falls", py("falls.py", H / "falls.npz"))
    if "shade" in do:
        run("shade", places.in_blender(HERE / "shot.py", H, H / "ao", "ao", "32", threads=4))
    if "game" in do:
        if "falls" in W and (H / "falls.npz").exists():
            run.env["HAIR"] = str(H / "falls.npz")
        print(last_line(run("game", py("gamehead.py", out))[0]))


def head(name, pictures=(), approved=False, first=None, last=None, pupils=None, ears=None):
    H = folder(name)
    if not pictures and not (H / "character.json").exists():
        raise Stop(f"There is no head '{name}' yet. Give its three pictures: front, half and side.")
    if pictures and len(pictures) != 3:
        raise Stop("A head needs three pictures, in this order: front, half, side.")
    if pictures and approved:
        raise Stop(f"A yes belongs to the grey head somebody has looked at, and new pictures make a new one. Go on with that one: galatea.py head {name} --approved, without pictures.")
    for s in (first, last):
        if s and s not in STEPS:
            raise Stop(f"There is no step '{s}'. The steps are: {' '.join(STEPS)}")
    pictures = [Path(p).resolve() for p in pictures]
    H.mkdir(parents=True, exist_ok=True)
    W = settings(H, pupils=pupils, ears=ears, shape_approved=True if approved else None)
    start = first or (SHAPE[0] if pictures else FINISH[0])
    if start == SHAPE[0] and not pictures:
        raise Stop("The step 'portraits' needs the three pictures.")
    if pictures or first in SHAPE:
        W = settings(H, shape_approved=False)  # another shape is another question
    end = last or ("sheet" if start in SHAPE else "game")
    if end in FINISH and not W.get("shape_approved"):
        raise Stop(f"The shape has no yes yet. Show a person {H / 'SHEET.jpg'}; after their yes: galatea.py head {name} --approved")
    if start in FINISH and not (H / "head.npz").exists():
        raise Stop(f"The grey head of '{name}' is not finished yet, so there is nothing to say yes to. Build it first: galatea.py head {name} front half side")
    do = STEPS[STEPS.index(start):STEPS.index(end) + 1]
    run, t0 = Run(H), time.time()
    shape(H, W, run, do, pictures)
    out = H / (H.name + ".glb")
    finish(H, W, run, do, out)
    print(f"done in {(time.time() - t0) / 60:.1f} minutes:", H / "SHEET.jpg" if do[-1] in SHAPE else out)
    if do[-1] == "sheet":
        print(f"NEXT a person looks at SHEET.jpg. After their yes: galatea.py head {name} --approved")
    return H


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser(prog="galatea.py head", description=__doc__.split("\n")[0])
    p.add_argument("name")
    p.add_argument("pictures", nargs="*", help="front half side")
    p.add_argument("--approved", action="store_true", help="a person has said yes to the grey head")
    p.add_argument("--pupils", type=float, help="the real distance between the pupils in mm (62 when left out); sets the size of the head")
    p.add_argument("--ears", choices=["human", "none"], help="none: the ears are hidden in the pictures; the head is then made without them")
    p.add_argument("--from", dest="first", metavar="STEP")
    p.add_argument("--to", dest="last", metavar="STEP")
    a = p.parse_args(argv)
    try:
        head(a.name, a.pictures, a.approved, a.first, a.last, a.pupils, a.ears)
    except (Stop, places.Missing) as e:
        print("STOPPED\n" + str(e), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
