"""writes plugin/release.json: the fingerprint of every file of the plugin, so that `galatea.py changes` can say what a user changed. Run it last, before a release.

    python tools/make_manifest.py [--check]      --check only says whether it is up to date
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "plugin/galatea"))
import care

want = json.dumps(dict(version=json.loads((ROOT / "plugin/.claude-plugin/plugin.json").read_text(encoding="utf-8"))["version"],
                       files={n: care.fingerprint(f) for n, f in sorted(care.files().items())}), indent=1) + "\n"
at = ROOT / "plugin/release.json"
if "--check" in sys.argv:
    same = at.exists() and at.read_text(encoding="utf-8") == want
    print("up to date" if same else "plugin/release.json is not up to date: python tools/make_manifest.py")
    sys.exit(not same)
at.write_text(want, encoding="utf-8", newline="\n")
print(len(care.files()), "files")
