"""setup models: the graphics card part for `make`. Fetches a fixed list, checks every file, goes on after a break. Standard library only.

    <GALATEA_HOME>/env/models      a Python environment of its own: PyTorch and the packages in setup/models.txt
    <GALATEA_HOME>/models          the weights and the code of TRELLIS.2 and Pixal3D (setup/models.tsv)

One part is never fetched for the user: DINOv3, whose owner (Meta) wants everybody to accept its licence on its own page first.
"""
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import places

HERE = Path(__file__).resolve().parent
TORCH = ["torch==2.10.0+cu128", "torchvision==0.25.0+cu128"]
INDEX = "https://download.pytorch.org/whl/cu128"
DINO = "facebook/dinov3-vitl16-pretrain-lvd1689m"
DINO_PAGE = "https://huggingface.co/" + DINO
PYTHONS = ((3, 11), (3, 12))
MB = 1 << 20


def free_gb(at):
    while not at.exists():
        at = at.parent
    return shutil.disk_usage(at).free / 1e9


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        while part := f.read(16 * MB):
            h.update(part)
    return h.hexdigest()


def fetch(url, to, size, want, say=print):
    """into to.part, continued where it stopped, moved in place only when size and checksum are right"""
    part = to.with_name(to.name + ".part")
    part.parent.mkdir(parents=True, exist_ok=True)
    told = time.time()
    for attempt in range(8):
        have = part.stat().st_size if part.exists() else 0
        if have > size:
            part.unlink()
            have = 0
        if have < size:
            ask = urllib.request.Request(url, headers={"User-Agent": "galatea-setup", **({"Range": f"bytes={have}-"} if have else {})})
            try:
                with urllib.request.urlopen(ask, timeout=60) as r, part.open("ab" if have and r.status == 206 else "wb") as f:
                    while block := r.read(4 * MB):
                        f.write(block)
                        if time.time() - told > 30:
                            told = time.time()
                            say(f"    {f.tell() / 1e9:.2f} of {size / 1e9:.2f} GB  {to.name}")
            except (urllib.error.URLError, OSError, TimeoutError) as e:
                if isinstance(e, urllib.error.HTTPError) and e.code in (401, 403, 404, 410):
                    raise places.Missing(f"{url} answers {e.code}; the file cannot be fetched from there any more. Please open an issue.")
                say(f"    broken off ({e}); trying again")
                time.sleep(min(60, 3 * 2**attempt))
                continue
        if part.stat().st_size == size:
            if sha(part) == want:
                part.replace(to)
                return
            part.unlink()
            say(f"    {to.name}: the checksum is wrong; fetching it once more")
    raise places.Missing(f"{to.name} could not be fetched whole. Run the same command again; what is there is kept.")


def dino_fault(folder):
    """what is wrong with the DINOv3 files, or None. The checksum is not asked: Meta may publish the same weights anew."""
    f, c = folder / "model.safetensors", folder / "config.json"
    if not f.is_file() or not c.is_file():
        return "config.json and model.safetensors are not both there"
    try:
        kind = json.loads(c.read_text(encoding="utf-8")).get("model_type")
        with f.open("rb") as h:
            names = json.loads(h.read(struct.unpack("<Q", h.read(8))[0]))
        last = max(v["data_offsets"][1] for k, v in names.items() if k != "__metadata__")
    except (ValueError, KeyError, struct.error, UnicodeDecodeError):
        return "the files cannot be read; was a web page saved instead of the file?"
    if kind != "dinov3_vit" or f.stat().st_size < last or len(names) < 300:
        return "these are not the DINOv3 ViT-L/16 files, or they are not whole"
    return None


def take_dino(given):
    to = places.models() / DINO
    if given:
        given = Path(given).expanduser().resolve()
        fault = dino_fault(given)
        if fault:
            raise places.Missing(f"{given}: {fault}")
        to.mkdir(parents=True, exist_ok=True)
        for n in ("config.json", "model.safetensors", "LICENSE.md"):
            if (given / n).is_file() and (given / n) != to / n:
                shutil.copyfile(given / n, to / n)
    return dino_fault(to)


def missing():
    """rows of the list that are not in place; DINOv3 is judged by its content"""
    return [r for r in places.models_missing() if not r[2].startswith(DINO)]


def card():
    try:
        said = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    rows = [r.rsplit(",", 1) for r in said.splitlines() if "," in r]
    return max(((n.strip(), float(m) / 1024) for n, m in rows if re.fullmatch(r"\s*[\d.]+\s*", m)), key=lambda r: r[1], default=None)


def fits():
    """reasons why `make` cannot run on this computer"""
    no, c = [], card()
    if not places.WINDOWS:
        no.append("the compiled parts are listed for Windows only; on Linux nobody has tried this yet")
    if sys.version_info[:2] not in PYTHONS:
        no.append(f"it needs Python 3.11 or 3.12, and this is {sys.version_info[0]}.{sys.version_info[1]}; start galatea.py with one of those")
    if not c:
        no.append("no NVIDIA card was found")
    elif c[1] < 15:
        no.append(f"the largest card, {c[0]}, has {c[1]:.0f} GB; 13 GB must be free even when it works from one picture")
    return no


def tight():
    """what a person with a smaller card should know before fetching so much"""
    c = card()
    return [f"{c[0]} has {c[1]:.0f} GB: too little for the sheet of four level views, which needs at least 21 GB free. From one picture it should fit, with 13 GB free, but nobody has tried it on less than 24 GB"] if c and 15 <= c[1] < 23 else []


def setup(yes=False, dino=None):
    need, home = missing(), places.home()
    todo, seen = 0, set()
    for s, size, _, _ in need:
        todo += 0 if s in seen else size
        seen.add(s)
    env_there = places.has_modules(places.env_python("models"), places.NEEDS["models"])
    print("`make` needs these, all in your own folder", home)
    print(f"  weights and code of TRELLIS.2 (Microsoft) and Pixal3D (Tencent ARC), MIT licence (the O-Voxel package holds no licence text of its own), from huggingface.co and github.com: {todo / 1e9:.1f} GB to fetch" if need else
          "  weights and code: in place")
    print("  a Python environment with PyTorch (BSD 3-Clause; its CUDA files are NVIDIA's, under NVIDIA's terms): " +
          ("in place" if env_there else "about 3.5 GB to fetch, 8 GB on disk, from download.pytorch.org and pypi.org"))
    fault = take_dino(dino)
    if fault:
        print(f"""  DINOv3 ViT-L/16 (Meta), 1.2 GB, under Meta's own DINOv3 licence. You fetch this one yourself:
      1. open {DINO_PAGE} and log in
      2. read the licence and accept it, if you agree
      3. download config.json, model.safetensors and LICENSE.md into one folder
      4. python galatea.py setup models --dino THAT_FOLDER""")
    else:
        print("  DINOv3: in place")
    for x in fits() + tight():
        print("  NOTE", x)
    if not need and env_there:
        print("Everything that can be fetched is in place." if fault else "Everything is in place.")
        return 1 if fault else 0
    room = todo / 1e9 + (0 if env_there else 12) + 2
    if free_gb(home) < room:
        raise places.Missing(f"The disk of {home} has {free_gb(home):.0f} GB free; {room:.0f} GB are needed. Set GALATEA_HOME to a folder on another disk.")
    if not yes:
        print("Nothing was fetched. After the user's yes: python galatea.py setup models --yes")
        return 3
    if fits():
        raise places.Missing("`make` cannot run here: " + "; ".join(fits()))
    at, have = places.models(), {}
    for s, size, name, _ in places.weights():
        if (at / name).is_file() and (at / name).stat().st_size == size:
            have[s] = at / name
    for i, (s, size, name, url) in enumerate(need, 1):
        if size > 50 * MB or i % 25 == 0 or i == len(need):
            print(f"  {i} of {len(need)}  {name}  {size / 1e9:.2f} GB", flush=True)
        (at / name).parent.mkdir(parents=True, exist_ok=True)
        if s in have:  # two of the models share a part
            try:
                os.link(have[s], at / name)
            except OSError:
                shutil.copyfile(have[s], at / name)
        else:
            fetch(url, at / name, size, s)
        have[s] = at / name
    if not env_there:
        environment()
    print("ready." if not fault else "ready, except for DINOv3 (see above).")
    return 1 if fault else 0


def environment():
    where, py = places.home() / "env/models", places.env_python("models")
    if not places.has_modules(py, ("pip", )):
        subprocess.run([sys.executable, "-m", "venv", "--clear", str(where)], check=True)
    pip = [str(py), "-I", "-m", "pip", "install", "--disable-pip-version-check", "--no-input", "--only-binary", ":all:"]
    tag = f"cp{sys.version_info[0]}{sys.version_info[1]}-"
    parts = [str(p) for p in sorted((places.models() / "wheels").glob("*.whl")) if tag in p.name]
    for words in ([*TORCH, "--index-url", INDEX], ["-r", str(HERE / "setup/models.txt")], ["--no-deps", "--no-index", *parts]):
        if subprocess.run(pip + words).returncode:
            raise places.Missing(f"The packages could not be installed (see the lines above). Run the same command again; if it fails twice, delete {where} first.")
    if not places.has_modules(py, places.NEEDS["models"]):
        raise places.Missing(f"Something is still missing in {where}; delete that folder and run the same command again.")
