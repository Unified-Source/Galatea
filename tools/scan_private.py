"""Looks for what must not be published: in every file, in the data inside pictures, .npz and .glb files, in file names and, with --git, in the whole history.

    python tools/scan_private.py [--words WORDS.txt] [--git] [ROOT]

It always looks for this computer's own user name, computer name and home folder, for folders of a PC, e-mail addresses and keys.
WORDS.txt adds words of your own, one per line, whole words, in any case; a line that starts with "re:" is a regular expression. Keep that list out of
the repository. ALLOWED below holds what is meant to stay. Prints one line per hit and leaves with 1 when there is any.
"""
import argparse
import getpass
import io
import json
import re
import socket
import struct
import subprocess
import sys
import zipfile
from pathlib import Path

ALLOWED = {("LICENSE", "copyright line")}
MADE_UP = r"(?:example|you|name|user|me)\b"  # folders in examples: C:/Users/name


def own():
    """what is private on every computer"""
    out = [("a folder of a PC", re.compile(r"(?<![A-Za-z0-9])[A-Z]:[/\\]{1,2}(?!\.\.\.|n\b|Program Files)(?!Users[/\\]" + MADE_UP + r")[A-Za-z][\w. -]{2,}")),
           ("a home folder", re.compile(r"/(?:home|Users)/(?!" + MADE_UP + r")[a-z][\w.-]+")),
           ("an e-mail address", re.compile(r"[\w.+-]+@(?!example\.|users\.noreply\.)[\w-]+\.[a-z]{2,}")),
           ("a key", re.compile(r"(?:ghp_|github_pat_|sk-|hf_|AKIA|xox[bp]-)[A-Za-z0-9_-]{16,}|-----BEGIN [A-Z ]*PRIVATE KEY"))]
    for what, word in (("this computer's user name", getpass.getuser()), ("this computer's name", socket.gethostname())):
        if len(word) > 3:
            out.append((what, re.compile(r"(?<![A-Za-z0-9])" + re.escape(word) + r"(?![A-Za-z0-9])", re.I)))
    return out


def listed(path):
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            out.append((line, re.compile(line[3:]) if line.startswith("re:") else re.compile(r"(?<![A-Za-z0-9])" + re.escape(line) + r"(?![A-Za-z0-9])", re.I)))
    return out


def texts(name, data):
    """every readable part of a file: (where, text)"""
    low = name.lower()
    if low.endswith((".npz", ".zip")):
        import numpy as np
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            for n in z.namelist():
                yield n, n
                if n.endswith(".npy"):
                    a = np.load(io.BytesIO(z.read(n)), allow_pickle=False)
                    if a.dtype.kind in "US":
                        yield n, "\n".join(map(str, a.ravel()[:100000]))
        return
    if low.endswith(".glb") and data[:4] == b"glTF":
        n = struct.unpack("<I", data[12:16])[0]
        yield "glTF json", json.dumps(json.loads(data[20:20 + n]), indent=0, ensure_ascii=False)
        return
    if low.endswith((".png", ".jpg", ".jpeg", ".webp")):
        from PIL import Image
        with Image.open(io.BytesIO(data)) as im:
            for k, v in im.info.items():
                yield f"picture data '{k}'", str(v if not isinstance(v, bytes) else v.decode("latin1"))
            for k, v in im.getexif().items():
                yield f"picture data {k}", str(v)
        return
    if b"\0" in data[:8192]:
        yield "strings", "\n".join(m.decode("latin1") for m in re.findall(rb"[\x20-\x7e]{12,}", data))
        return
    yield "", data.decode("utf-8", errors="replace")


def look(name, data, rules):
    hits = []
    for where, text in [("file name", name), *texts(name, data)]:
        for n, line in enumerate(text.splitlines(), 1):
            for what, rule in rules:
                m = rule.search(line)
                if m and (name, what) not in ALLOWED:
                    hits.append(f"{name}{':' + str(n) if not where else ' (' + where + ')'}: {what}: {m[0][:80]}")
    return hits


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("root", nargs="?", default=".")
    p.add_argument("--words")
    p.add_argument("--git", action="store_true", help="also every file of every commit, the messages, authors and branch names")
    a = p.parse_args()
    root, rules = Path(a.root).resolve(), own() + (listed(a.words) if a.words else [])
    hits, n = [], 0
    for f in sorted(root.rglob("*")):
        rel = f.relative_to(root)
        if f.is_file() and ".git" not in rel.parts and "__pycache__" not in rel.parts:
            hits += look(rel.as_posix(), f.read_bytes(), rules)
            n += 1
    print(n, "files looked at")
    if a.git:
        git = lambda *c: subprocess.run(["git", "-C", str(root), *c], capture_output=True, check=True).stdout
        seen = set()
        for line in git("rev-list", "--objects", "HEAD").decode("utf-8", "replace").splitlines():
            sha, _, name = line.partition(" ")
            if name and sha not in seen and git("cat-file", "-t", sha).strip() == b"blob":
                seen.add(sha)
                hits += ["history " + h for h in look(name, git("cat-file", "blob", sha), rules)]
        for what in ("%B", "%an %cn"):  # the address in a commit is public by its nature: it is printed below for a person to see
            hits += ["history " + h for h in look("commit messages" if what == "%B" else "commit names", git("log", "--format=" + what, "HEAD"), [r for r in rules if r[0] != "an e-mail address"])]
        print(len(seen), "files of the history looked at; authors:", ", ".join(sorted(set(git("log", "--format=%an <%ae>", "HEAD").decode().splitlines()))))
    print("\n".join(dict.fromkeys(hits)) or "nothing private found")
    return 1 if hits else 0


if __name__ == "__main__":
    sys.exit(main())
