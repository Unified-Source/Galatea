"""all tests of Galatea.   python -I tests/run.py [--blender]      without Blender about a minute; with it the real bakes too, about ten minutes"""
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import places

if __name__ == "__main__":
    more = [a for a in sys.argv[1:] if a == "--blender"]
    bad, t0 = [], time.time()
    jobs = [(t, subprocess.Popen(places.script(t, *(more if "--blender" in t.read_text(encoding="utf-8") else [])), env=places.quiet_env(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf8", errors="replace"))
            for t in sorted(HERE.glob("test_*.py"))]
    for t, p in jobs:
        said = [x for x in p.communicate()[0].splitlines() if x.strip()]
        print(f"{'FAIL' if p.returncode else 'ok  '} {t.name:20s} {next((x for x in said if x.startswith('Ran ')), '')}")
        if p.returncode:
            bad.append(t.name)
            print("\n".join(said[-40:]))
    print(f"{len(jobs) - len(bad)} of {len(jobs)} files pass, {time.time() - t0:.0f} s")
    sys.exit(1 if bad else 0)
