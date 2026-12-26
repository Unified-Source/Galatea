"""Movements: two of our own (wait, walk), and any clip of a person laid on the creature's joints.
A movement is `heads` (where the source's joints stand at rest, by our names) and `turns` (picture, joint, 3 x 3: the turn from rest, in the room) and
`hips` (the way of its hips from rest, in metres). The creature keeps its own stoop: only its limbs are first laid along the source's."""
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation as Ro

from bones import ARM, END, INDEX, LEG, NAMES, PARENTS, POINTS

FPS = 30


def person():
    """a standing person 1.75 m tall, arms down: the rest of our own movements"""
    J = dict(zip(NAMES[:8] + ["head_end"], ([0, y, 0] for y in (.95, 1.05, 1.15, 1.25, 1.37, 1.47, 1.52, 1.57, 1.75))))
    for s, sg in (("L", 1), ("R", -1)):
        J.update({f"shoulder.{s}": [sg * .04, 1.40, 0], f"upper_arm.{s}": [sg * .17, 1.40, 0], f"forearm.{s}": [sg * .22, 1.12, 0], f"hand.{s}": [sg * .25, .87, .02],
                  f"hand_end.{s}": [sg * .26, .69, .04], f"thigh.{s}": [sg * .09, .91, 0], f"shin.{s}": [sg * .095, .50, .01], f"foot.{s}": [sg * .10, .09, -.01],
                  f"toe.{s}": [sg * .11, .03, .12], f"toe_end.{s}": [sg * .115, .015, .19]})
    return {k: np.array(J[k], float) for k in POINTS}


def _build(local, T):
    """turns against the parent (degrees about x, y, z) -> turns in the room"""
    R = np.zeros((T, len(NAMES), 3, 3))
    for i, k in enumerate(NAMES):
        r = Ro.from_euler("yxz", np.stack([np.broadcast_to(local.get(k, (0, 0, 0))[j], T) for j in (1, 0, 2)], 1), degrees=True).as_matrix()
        R[:, i] = r if PARENTS[i] < 0 else R[:, PARENTS[i]] @ r
    return dict(heads=person(), turns=R, hips=np.zeros((T, 3)))


def walk(T=36):
    """one double step; the angles of hip, knee and ankle over a step are the well-known curves of a person's calm walk"""
    p = np.arange(T) / T

    def curve(at, deg):
        a, d = np.array(at) / 100, np.array(deg, float)
        f = PchipInterpolator(np.r_[a - 1, a, a + 1], np.r_[d, d, d])
        return lambda q: f(q % 1)
    hip = curve([0, 12, 30, 50, 60, 75, 88], [26, 22, 6, -10, -5, 18, 28])
    knee = curve([0, 12, 38, 50, 62, 73, 88], [5, 17, 5, 9, 36, 56, 26])
    ankle = curve([0, 8, 30, 46, 61, 76, 90], [0, -5, 6, 11, -14, -2, 2])
    toe = curve([0, 40, 57, 66, 80], [0, 0, 24, 8, 0])
    a = 2 * np.pi * p
    L = {"spine": (2, 5 * np.cos(a), 2.5 * np.sin(a)), "spine.002": (2, -4 * np.cos(a), -1.5 * np.sin(a)), "spine.003": (1, -5 * np.cos(a), -1 * np.sin(a)),
         "spine.005": (-3, 4 * np.cos(a), 0)}
    for s, off, sg in (("L", 0, 1), ("R", .5, -1)):
        q = p + off
        L.update({f"thigh.{s}": (-hip(q), 0, 0), f"shin.{s}": (knee(q), 0, 0), f"foot.{s}": (-ankle(q), 0, 0), f"toe.{s}": (-toe(q), 0, 0)})
        swing = np.cos(2 * np.pi * q)  # the arm goes against the leg of its side
        L.update({f"upper_arm.{s}": (17 * swing + 2, 0, sg * 5), f"forearm.{s}": (-20 + 9 * swing, 0, 0), f"hand.{s}": (-4, 0, 0)})
    return _build(L, T)


def wait(T=120):
    """standing and breathing"""
    a = 2 * np.pi * np.arange(T) / T
    L = {"spine": (0, 0, .8 * np.sin(a)), "spine.002": (1.2 * np.sin(2 * a), 0, -.6 * np.sin(a)), "spine.003.001": (1.4 * np.sin(2 * a + .4), 0, 0),
         "spine.005": (-2 * np.sin(2 * a + .4), 3 * np.sin(a + 1), 0)}
    for s, sg in (("L", 1), ("R", -1)):
        L.update({f"upper_arm.{s}": (1.5 * np.sin(2 * a - .5), 0, sg * (6 + .8 * np.sin(2 * a))), f"forearm.{s}": (-10 - 1.5 * np.sin(2 * a - .8), 0, 0),
                  f"thigh.{s}": (0, 0, sg * 2 - .8 * np.sin(a)), f"shin.{s}": (2, 0, 0), f"foot.{s}": (-2, 0, -sg * 2)})
    return _build(L, T)


OWN = dict(wait=wait, walk=walk)


def between(a, b):
    """the shortest turn from one direction to another"""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    c = float(a @ b)
    if c < -.9999:
        k = np.cross(a, [1., 0, 0] if abs(a[0]) < .9 else [0, 1., 0])
        return Ro.from_rotvec(np.pi * k / np.linalg.norm(k)).as_matrix()
    v = np.cross(a, b)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


def lay(move, J):
    """a movement on the creature's joints -> turns and places of every joint in every picture"""
    S, M = move["heads"], move["turns"]
    R = np.zeros_like(M)
    for i, k in enumerate(NAMES):
        b, _, s = k.partition(".")
        D = np.eye(3)
        if b in ARM + LEG[:2]:
            D = between(J[END[k]] - J[k], S[END[k]] - S[k])
        elif b in LEG[2:]:  # feet only turn to the front; how flat they stand is the creature's own
            u, v = J[f"toe_end.{s}"] - J[f"foot.{s}"], S[f"toe_end.{s}"] - S[f"foot.{s}"]
            D = between(u * [1, 0, 1], v * [1, 0, 1])
        R[:, i] = M[:, i] @ D
    legs = (J["thigh.L"][1] + J["thigh.R"][1]) / (S["thigh.L"][1] + S["thigh.R"][1])
    root = J["spine"] + move["hips"] * legs
    return R, places(R, root, J)


def places(R, root, J):
    X = np.zeros(R.shape[:2] + (3,))
    X[:, 0] = root
    for i in range(1, len(NAMES)):
        p = PARENTS[i]
        X[:, i] = X[:, p] + R[:, p] @ (J[NAMES[i]] - J[NAMES[p]])
    return X


def skin(P, w, R, X, J):
    """the points of the skin in one picture"""
    at = np.array([J[k] for k in NAMES])
    o = np.zeros_like(P)
    for k in range(4):
        j = w[0][:, k]
        o += w[1][:, k, None] * (np.einsum("nab,nb->na", R[j], P - at[j]) + X[j])
    return o


def stand(P, w, R, X, J):
    """in every picture the lowest point of the skin stands on the ground"""
    X = X.copy()
    some = np.arange(0, len(P), max(1, len(P) // 8000))
    few = (w[0][some], w[1][some])
    for t in range(len(R)):
        X[t, :, 1] -= skin(P[some], few, R[t], X[t], J)[:, 1].min()
    return X


def pace(X, loop=True):
    """metres a second at which the figure has to go ahead so that the foot that stands does not slide: how fast the lower foot goes back under it"""
    toe = X[:, [INDEX["toe.L"], INDEX["toe.R"]]]
    toe = np.concatenate([toe, toe[:1]]) if loop else toe
    if len(toe) < 2:
        return 0.
    low = np.argmin(toe[1:, :, 1] + toe[:-1, :, 1], axis=1)
    return float(-np.mean((toe[1:] - toe[:-1])[np.arange(len(low)), low, 2]) * FPS)


POSES = {  # three hard poses, turns against the parent in degrees
    "one arm up, a step": {"upper_arm.R": (-75, 0, 0), "forearm.R": (-50, 0, 0), "thigh.L": (-35, 0, 0), "shin.L": (45, 0, 0), "spine.002": (8, 0, 0)},
    "arms out, crouched": {"upper_arm.L": (0, 0, 60), "upper_arm.R": (0, 0, -60), "forearm.L": (0, -50, 0), "thigh.L": (-60, 0, 0), "thigh.R": (-60, 0, 0),
                           "shin.L": (85, 0, 0), "shin.R": (85, 0, 0), "foot.L": (-25, 0, 0), "foot.R": (-25, 0, 0)},
    "a deep bow": {"spine": (15, 0, 0), "spine.002": (20, 0, 0), "spine.003": (15, 0, 0), "spine.005": (-35, 25, 0), "upper_arm.L": (-60, 0, 0), "upper_arm.R": (-60, 0, 0)}}


def pose(name, J):
    m = _build(POSES[name], 1)
    return m["turns"][0], places(m["turns"], J["spine"][None], J)[0]


def torn(P, F, w, R, X, J):
    """triangle edges that a pose draws out to more than three times their length, and at least 1 per cent of the height longer"""
    Q, H = skin(P, w, R, X, J), P[:, 1].max()
    E = np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1), axis=0)
    a, b = (np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1) for V in (P, Q))
    return E[(b > 3 * a) & (b - a > .01 * H)], len(E)
