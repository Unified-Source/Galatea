"""closed rings of the base net round eye and mouth, found by walking straight on over every crossing of four edges.  ring(a, b) -> points in order"""
import numpy as np, sys

sys.path.insert(0, __file__.replace("\\", "/").rsplit("/", 1)[0])
import base
from collections import defaultdict

ef = defaultdict(list)
for f, q in enumerate(base.Q):
    for i in range(4):
        ef[tuple(sorted((int(q[i]), int(q[(i + 1) % 4]))))].append(f)
nb = defaultdict(set)
[(nb[a].add(b), nb[b].add(a)) for a, b in ef]
vf = defaultdict(set)
[vf[int(i)].add(f) for f, q in enumerate(base.Q) for i in q]


def on(a, b):
    """from a over b straight on: the edge at b that shares no face with a-b"""
    if len(nb[b]) != 4: return None
    s = set(ef[tuple(sorted((a, b)))])
    c = [n for n in nb[b] if n != a and not s & set(ef[tuple(sorted((b, n)))])]
    return c[0] if len(c) == 1 else None


def ring(a, b, most=200):
    r = [a, b]
    while len(r) < most:
        n = on(r[-2], r[-1])
        if n is None or n == r[0]: return r, n is not None
        r.append(n)
    return r, False


if __name__ == "__main__":
    V = base.B0 * 1e3
    t = V[:, 1].max()
    see = lambda r: " ".join(f"{i}({V[i,0]:.1f},{t-V[i,1]:.1f},{V[i,2]:.1f})" for i in r)
    for n, a, b in (("lash", 6785, 6784), ("above lash", 11465, 11466), ("water", 7774, 7773),
                    ("fold in", 6789, 6788), ("fold", 11515, 11514), ("above fold", 6874, 6873),
                    ("line up 474", 474, 7229), ("line low 494", 494, 7243), ("top border 455", 455, 7214),
                    ("top 362", 362, 7118), ("low border 492", 492, 7241), ("5337", 5337, 11940)):
        r, c = ring(a, b)
        print(n, len(r), "closed" if c else "open", see(r)[:1500], "\n")
