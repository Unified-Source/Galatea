"""the base head all of this starts from: MakeHuman's CC0 net (13,380 body points, 13,378 quads) as a young woman, in metres, head only.  import base -> B0 (points), Q (quads of the head), mir (mirror point), T (181 symmetric shapes, metres), names
net.npz holds the net and the shapes as they come out of MakeHuman's own files (CC0, github.com/makehumancommunity): nothing has to be installed for them"""
import numpy as np
from pathlib import Path
from scipy.spatial import cKDTree

Z = np.load(Path(__file__).resolve().parent / "net.npz")
b, Q = Z["b"].astype("d"), Z["Q"].astype(int)
mir = cKDTree(b).query(b * [-1, 1, 1])[1]
B0, names, T = Z["s"], list(Z["n"]), Z["T"].astype("d")
if __name__ == "__main__":
    print(len(names), "shapes; crown", B0[:, 1].max().round(4), "head points",
          int((B0[:, 1] > B0[:, 1].max() - .30).sum()))
