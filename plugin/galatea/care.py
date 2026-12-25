"""doctor, setup and changes: what is installed, installing it, and what the user has changed in Galatea itself. Standard library only."""
import argparse
import datetime
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import places

HERE = Path(__file__).resolve().parent
PLUGIN = HERE.parent
REPO = "Unified-Source/Galatea"

PARTS = {  # what each setup installs, with what a person should know before saying yes
    "heads": dict(file=HERE / "setup/heads.txt", size="about 120 MB to fetch, 400 MB on disk",
                  packages="numpy and scipy (BSD 3-Clause), opencv-python-headless (Apache 2.0, with FFmpeg under LGPL 2.1), Pillow (MIT-CMU)"),
    "figures": dict(file=HERE / "setup/figures.txt", size="about 60 MB more to fetch",
                    packages="pymeshlab (GPL 3), only used by `surface --kind figure`, together with the packages for heads"),
}


# ---------------------------------------------------------------- doctor

def look():
    """what each part needs and whether it is there; nothing is changed"""
    rows = []
    v = sys.version_info
    rows.append(("Python", v >= (3, 11), f"{v[0]}.{v[1]}.{v[2]}", "Galatea needs Python 3.11 or newer (3.11 is what it was tested with)."))
    try:
        b = places.blender()
        ver = places.blender_version(b)
        ok = bool(ver) and ver >= places.OLDEST_BLENDER
        rows.append(("Blender", ok, f"{'.'.join(map(str, ver)) if ver else 'does not start'}  {b}",
                     "Install Blender 4.5 from blender.org, or set GALATEA_BLENDER to its program file."))
    except places.Missing as e:
        rows.append(("Blender", False, "not found", str(e)))
    try:
        rows.append(("Packages for heads and surfaces", True, str(places.python("heads")), ""))
    except places.Missing:
        rows.append(("Packages for heads and surfaces", False, "not installed", f"python galatea.py setup heads   ({PARTS['heads']['size']})"))
    g = places.godot()
    rows.append(("Godot (only for `look`)", None if not g else True, str(g) if g else "not found; not needed for the models themselves",
                 "Install Godot 4.4 or newer, or set GALATEA_GODOT to its program file."))
    import models
    lost, fault, no = models.missing(), models.dino_fault(places.models() / models.DINO), models.fits()
    env = places.has_modules(places.env_python("models"), places.NEEDS["models"]) or "python_models" in places.config()
    good = not lost and not fault and not no and env
    rows.append(("TRELLIS.2 and Pixal3D (only for `make`)", good or None, "installed" if good else "; ".join(
        no + ([f"{len(lost)} files not here ({sum(r[1] for r in lost) / 1e9:.0f} GB)"] if lost else []) + (["DINOv3 not here"] if fault else []) + ([] if env else ["packages not here"])),
                 "python galatea.py setup models   (says first what it would fetch)"))
    free = shutil.disk_usage(places.out().anchor or ".").free / 1e9
    rows.append(("Disk for results", free > 5, f"{free:.0f} GB free", "A head's working folder takes about 1 GB."))
    return rows


def doctor(args):
    rows = look()
    if "--json" in args:
        print(json.dumps([dict(what=a, ok=b, found=c, todo="" if b else d) for a, b, c, d in rows], indent=1))
    else:
        for what, ok, found, todo in rows:
            print(f"{'OK     ' if ok else 'option ' if ok is None else 'MISSING'} {what}: {found}")
            if ok is False:
                print("        " + todo)
        print("settings and packages:", places.home())
        print("results:", places.out())
    return 0 if all(r[1] is not False for r in rows) else 1


# ---------------------------------------------------------------- setup

def setup(args):
    p = argparse.ArgumentParser(prog="galatea.py setup")
    p.add_argument("part", choices=[*PARTS, "models"])
    p.add_argument("--dino", metavar="FOLDER", help="models: the folder with the DINOv3 files the user has fetched from Meta's page")
    p.add_argument("--yes", action="store_true", help="the user has seen what will be fetched and agrees")
    a = p.parse_args(args)
    if a.part == "models":
        import models
        return models.setup(a.yes, a.dino)
    part, where = PARTS[a.part], places.home() / "env/heads"
    py = places.env_python("heads")
    print(f"This makes a Python environment of its own in {where}\nand installs into it: {part['packages']}\nfrom pypi.org, {part['size']}. "
          "Your other Python programs are not touched.")
    if places.has_modules(py, places.NEEDS[a.part]):
        print("It is already there; nothing to do.")
        return 0
    if not a.yes:
        print(f"Nothing was fetched. After the user's yes: python galatea.py setup {a.part} --yes")
        return 3
    if sys.version_info < (3, 11):
        raise places.Missing("Galatea needs Python 3.11 or newer.")
    where.parent.mkdir(parents=True, exist_ok=True)
    if not places.has_modules(py, ("pip", )):
        subprocess.run([sys.executable, "-m", "venv", "--clear", str(where)], check=True)
    r = subprocess.run([str(py), "-I", "-m", "pip", "install", "--disable-pip-version-check", "--no-input", "--only-binary", ":all:", "-r", str(part["file"])])
    if r.returncode or not places.has_modules(py, places.NEEDS[a.part]):
        raise places.Missing(f"The packages could not be installed (see the lines above). The folder {where} can be deleted; `setup {a.part} --yes` starts again.")
    print("ready:", py)
    return 0


# ---------------------------------------------------------------- changes

def files():
    """every file of the plugin that belongs to a release, by its path in the plugin"""
    skip = {"__pycache__", ".git", ".godot"}
    return {p.relative_to(PLUGIN).as_posix(): p for p in sorted(PLUGIN.rglob("*"))
            if p.is_file() and not skip & set(p.relative_to(PLUGIN).parts) and p.name not in ("release.json", ".DS_Store") and p.suffix != ".pyc"}


def fingerprint(p):
    data = p.read_bytes()
    if b"\0" not in data[:4096]:
        data = data.replace(b"\r\n", b"\n")  # git may have turned the line ends; that is not a change
    return hashlib.sha256(data).hexdigest()


def compare():
    book = PLUGIN / "release.json"
    if not book.is_file():
        return None
    was, now = json.loads(book.read_text(encoding="utf-8"))["files"], {k: fingerprint(p) for k, p in files().items()}
    return dict(changed=sorted(k for k in now if k in was and now[k] != was[k]), added=sorted(set(now) - set(was)), removed=sorted(set(was) - set(now)),
                mark=hashlib.sha256("".join(k + now[k] for k in sorted(now)).encode()).hexdigest()[:16])


def github():
    """is git here, and is a GitHub login linked to it? read from the settings on this PC, not asked of GitHub; the name it finds is not kept or shown"""
    git, gh = shutil.which("git"), shutil.which("gh")
    login = bool(gh) and subprocess.run([gh, "config", "get", "user", "-h", "github.com"], capture_output=True, timeout=30).stdout.strip() != b""
    return dict(git=bool(git), github_login=login)


REST = 3  # days: after a no the question rests this long, then it may come again


def today():
    return datetime.date.today()


def asking(mark):
    """may Claude ask whether the user would like to offer this state of Galatea?  A no rests for REST days, a yes ends it for this state, "never" ends it for good"""
    k = places.config()
    said, never = k.get("offer_said", ""), k.get("offer_never", "") == "yes"
    try:
        free = datetime.date.fromisoformat(k.get("offer_when", "")) + datetime.timedelta(days=REST)
    except ValueError:
        free = None
    if never:
        may, on = False, None
    elif said == "yes":
        may, on = k.get("offer_mark") != mark, None
    elif said == "no" and free and today() < free:
        may, on = False, free.isoformat()
    else:
        may, on = True, None
    return dict(may_ask=may, ask_again_on=on, never_ask=never, last_answer=said or None, what_got_better=k.get("offer_about") or None)


def answered(mark, args):
    """keeps what the user said to the question: yes, no, never (do not ask me again), again (you may ask again)"""
    i = args.index("--answered")
    word = args[i + 1] if len(args) > i + 1 else ""
    if word not in ("yes", "no", "never", "again"):
        print("--answered needs one of: yes, no, never, again")
        return 2
    about = args[args.index("--about") + 1] if "--about" in args[:-1] else None
    if word == "never":
        places.remember(offer_never="yes")
        print("noted: the user is not asked again")
    elif word == "again":
        places.remember(offer_never="no", offer_said="", offer_when="")
        print("noted: the user may be asked again")
    else:
        places.remember(offer_said=word, offer_mark=mark, offer_when=today().isoformat(), **({"offer_about": about} if about else {}))
        print("noted: yes" if word == "yes" else f"noted: no. The question rests until {(today() + datetime.timedelta(days=REST)).isoformat()}")
    return 0


def changes(args):
    c = compare()
    if c is None:
        print("This copy has no release.json, so there is nothing to compare with (a clone from git: use `git status` and `git diff`).")
        return 0
    if "--answered" in args:
        return answered(c["mark"], args)
    c.update(github(), **asking(c["mark"]), repository=REPO, plugin=str(PLUGIN))
    if "--json" in args:
        print(json.dumps(c, indent=1))
        return 0
    if not (c["changed"] or c["added"] or c["removed"]):
        print("Galatea is as it was released; nothing changed.")
        return 0
    for k in ("changed", "added", "removed"):
        for f in c[k]:
            print(f"{k:8s} {f}")
    if ".claude" in PLUGIN.parts:
        print("NOTE these files lie in Claude's plugin folder: the next update replaces them. Keep a copy, or work in a clone.")
    print("git:", "yes" if c["git"] else "no", "| GitHub login:", "yes" if c["github_login"] else "no", "| may be asked about sharing:",
          "yes" if c["may_ask"] else "no, the user does not want to be asked" if c["never_ask"] else f"not before {c['ask_again_on']}" if c["ask_again_on"] else "no, this state was offered")
    return 0
