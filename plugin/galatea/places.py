"""Where things are. Everything that is not code lives in one folder of the user's own, never inside the plugin.

    GALATEA_HOME      settings, Python environments, model weights      default: <user folder>/.galatea
    GALATEA_OUT       results                                           default: ./galatea-out where the command was called
    GALATEA_GODOT     the Godot program, only for `look`                default: found on the PATH
    GALATEA_BLENDER   the Blender program                               default: found on the PATH or in the usual folders
    GALATEA_RENDER_CARD  a part of the name of the graphics card that paints `portrait`'s pictures      default: none, the processor paints them

What `galatea.py setup` finds or makes is written to <GALATEA_HOME>/config.json. An environment variable wins over the file.
Standard library only: this file also runs before anything is installed, and inside Blender.
"""
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parent
TESTED_BLENDER = (4, 5)
OLDEST_BLENDER = (4, 2)
WINDOWS = os.name == "nt"


class Missing(RuntimeError):
    """Something the user has to install or set. The text says what, and which command helps."""


def home():
    return Path(os.environ.get("GALATEA_HOME") or Path.home() / ".galatea").expanduser().resolve()


def out(kind=""):
    root = Path(os.environ.get("GALATEA_OUT") or Path.cwd() / "galatea-out").expanduser().resolve()
    return root / kind if kind else root


def config():
    f = home() / "config.json"
    return json.loads(f.read_text(encoding="utf-8-sig")) if f.is_file() else {}


def remember(**values):
    f = home() / "config.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({**config(), **{k: str(v) for k, v in values.items()}}, indent=2) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- Blender

def _blenders():
    named = os.environ.get("GALATEA_BLENDER") or config().get("blender")
    if named:
        yield Path(named)
        return
    on_path = shutil.which("blender")
    if on_path:
        yield Path(on_path)
    if WINDOWS:
        roots = [os.environ.get(k) for k in ("ProgramFiles", "ProgramW6432", "ProgramFiles(x86)")]
        found = {p for r in roots if r for p in Path(r).glob("Blender Foundation/Blender */blender.exe")}
        yield from sorted(found, key=lambda p: [int(x) for x in re.findall(r"\d+", p.parent.name)], reverse=True)
    elif sys.platform == "darwin":
        yield Path("/Applications/Blender.app/Contents/MacOS/Blender")
    else:
        yield from (Path(p) for p in ("/usr/bin/blender", "/snap/bin/blender"))


def blender_version(program):
    try:
        said = subprocess.run([str(program), "--version"], capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    m = re.search(r"Blender (\d+)\.(\d+)", said)
    return (int(m[1]), int(m[2])) if m else None


def blender():
    for p in _blenders():
        if p.is_file():
            return p
        if os.environ.get("GALATEA_BLENDER"):
            raise Missing(f"GALATEA_BLENDER names a file that is not there: {p}")
    raise Missing("Blender was not found. Install Blender 4.5 from blender.org, or set GALATEA_BLENDER to its program file.")


def godot():
    """Godot is only needed to look at a head with its skin material; None when it is not there"""
    named = os.environ.get("GALATEA_GODOT") or config().get("godot")
    for p in ([named] if named else [shutil.which("godot"), shutil.which("godot4")]):
        if p and Path(p).is_file():
            return Path(p)
    return None


# ---------------------------------------------------------------- Python environments made by setup

NEEDS = {
    "heads": ("numpy", "scipy", "cv2", "PIL"),
    "figures": ("numpy", "scipy", "cv2", "PIL", "pymeshlab"),
    "models": ("torch", "torchvision", "transformers", "trimesh", "cumesh", "flex_gemm", "o_voxel", "cv2", "scipy"),
}


def env_python(kind):
    return home() / "env" / kind / ("Scripts/python.exe" if WINDOWS else "bin/python")


def has_modules(program, names):
    code = "import importlib.util as u,sys;sys.exit(any(u.find_spec(n) is None for n in sys.argv[1:]))"
    try:
        return subprocess.run([str(program), "-I", "-c", code, *names], capture_output=True, timeout=60).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def python(kind="heads"):
    """The Python that has what this part needs: the one named in the settings, the one setup made, or the one running now."""
    named = os.environ.get("GALATEA_PYTHON_" + kind.upper()) or config().get("python_" + kind)
    for p in (named, env_python("heads" if kind == "figures" else kind), sys.executable):
        if p and Path(p).is_file() and has_modules(p, NEEDS[kind]):
            return Path(p)
    raise Missing(f"The Python packages for '{kind}' are not installed ({', '.join(NEEDS[kind])}). "
                  f"Run: python galatea.py setup {kind}")


def models():
    return home() / "models"


def weights():
    """(sha256, bytes, place under models/, address) of everything `setup models` fetches; the address is '-' for what the user has to fetch from its owner's page"""
    rows = (r.split("\t") for r in (CODE / "setup/models.tsv").read_text(encoding="utf-8").splitlines() if r and r[0] != "#")
    return [(sha, int(size), name, url) for sha, size, name, url in rows]


def models_missing():
    return [r for r in weights() if not (models() / r[2]).is_file() or r[3] != "-" and (models() / r[2]).stat().st_size != r[1]]


def models_ready():
    lost = models_missing()
    if lost:
        gb = sum(r[1] for r in lost) / 1e9
        raise Missing(f"{len(lost)} files of the models are not here ({gb:.1f} GB). `make` needs them. Run: python galatea.py setup models")
    python("models")
    return models()


# ---------------------------------------------------------------- running a step

def quiet_env(**more):
    """The user's environment without what could make a step load other code or reach the network."""
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1", PYTHONUTF8="1", HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", DO_NOT_TRACK="1")
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    env.update({k: str(v) for k, v in more.items()})
    return env


def script(path, *args, kind="heads"):
    return [str(python(kind)), "-I", "-B", "-X", "utf8", str(path), *map(str, args)]


def in_blender(path, *args, threads=2):
    return [str(blender()), "--background", "--factory-startup", "--offline-mode", "--disable-autoexec", "--threads", str(threads),
            "--python-exit-code", "1", "--python", str(path), "--", *map(str, args)]


GENTLE = {"creationflags": subprocess.BELOW_NORMAL_PRIORITY_CLASS} if WINDOWS else {"preexec_fn": lambda: os.nice(5)}
