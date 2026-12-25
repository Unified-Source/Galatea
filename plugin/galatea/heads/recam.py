"""other pictures of the same person on a head that is already built: only their cameras are solved, the shape stays. For a head whose shape comes from three calm pictures and whose skin comes from the pictures that were accepted.
    HEAD=folder (views, start.json, marks.json of the other pictures) recam.py SHAPE_FOLDER      -> fit.npz, head.npz, cams.json in the folder; then head.py FOLDER --from skin"""
import os, sys, json, shutil, numpy as np
from pathlib import Path

K = Path(__file__).resolve().parent
sys.path.insert(0, str(K))
import fit as T

H, A = Path(os.environ["HEAD"]), Path(sys.argv[1])
V = np.load(A / "fit.npz")["V"]
J = json.loads((H / "marks.json").read_text())
if (H / "cams.json").exists():
    [T.cam.__setitem__(v, np.array(c, "d")) for v, c in json.loads((H / "cams.json").read_text()).items()]
T.marks(J)
vn = T.normals(V)
for cap in (90, 60, 40, 30, 30, 30):
    for v in T.cam:
        T.cam[v] = T.solve(v, V, vn, cap)
T.told("the other pictures on this head", V)
if A.resolve() != H.resolve(): [shutil.copy2(A / n, H / n) for n in ("fit.npz", "head.npz")]
(H / "cams.json").write_text(json.dumps({k: list(map(float, c)) for k, c in T.cam.items()}))
