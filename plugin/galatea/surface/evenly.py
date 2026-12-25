"""A lighter mesh for something that will BEND: fewer triangles, but none long and thin (Blender's own reducer leaves those, and they fold
badly at a joint). Run with a Python that has pymeshlab (its folder is given by the caller):  evenly.py IN.npz OUT.npz TRIANGLES"""
import sys
import numpy as np
import pymeshlab as ml
from scipy.spatial import cKDTree

src, dst, want = sys.argv[1], sys.argv[2], int(sys.argv[3])
d = np.load(src)
v, f = d["v"], d["f"]
if "drop" in d:  # parts cut off the accepted model since; the holes they leave are closed
    f = f[~d["drop"]]
    use, back = np.unique(f, return_inverse=True)
    v, f = v[use], back.reshape(-1, 3)
ms = ml.MeshSet()
ms.add_mesh(ml.Mesh(v.astype("d"), f.astype("i")))
ms.meshing_remove_duplicate_faces()
ms.meshing_repair_non_manifold_edges()
if "drop" in d and d["drop"].any():
    ms.meshing_repair_non_manifold_vertices()
    ms.meshing_close_holes(maxholesize=3000, selfintersection=False, newfaceselected=False)
ms.meshing_decimation_quadric_edge_collapse(targetfacenum=want,
                                            qualitythr=.5,
                                            preservenormal=True,
                                            preservetopology=True,
                                            optimalplacement=True,
                                            planarquadric=True,
                                            planarweight=.0005,
                                            autoclean=True,
                                            selected=False)
m = ms.current_mesh()
if m.face_number() > want * 1.02:
    raise SystemExit("EVENLY stopped at %d triangles, wanted %d" % (m.face_number(), want))
# reducing lets points float off the surface; they go back onto it, straight along its own direction
p, c = m.vertex_matrix(), v[f].mean(1)
n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)
near, row, step = cKDTree(c), np.arange(len(p)), np.median(np.linalg.norm(v[f[:, 0]] - v[f[:, 1]], axis=1))
for _ in range(3):
    q, i = near.query(p, k=8)
    w = ((p[:, None] - c[i]) * n[i]).sum(2)
    w = np.where(np.sqrt(np.maximum(q**2 - w**2, 0)) < step, w, np.inf)
    b = np.abs(w).argmin(1)
    g = w[row, b]
    p = p - n[i[row, b]] * np.where(np.abs(g) < 2 * step, g, 0)[:, None]
np.savez(dst, v=p, f=m.face_matrix())
print("EVENLY", len(d["f"]), "->", m.face_number(), flush=True)
