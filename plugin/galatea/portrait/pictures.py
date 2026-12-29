"""The three portraits as the sculptor wants them: the head alone on nothing, all of one scale, cut off under the neck at one height.

They are taken from the pictures as they were given (the head's in/ folder), so that hair the head's own frame cuts off is whole here, and they are laid on a wider canvas in the
frame the head was fitted in: `camera` gives the fitted cameras for it. The half picture does not go to the sculptor. It is kept back, for the hair and for the comparison.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "heads")]
import eyes
import pics

WIDE, HIGH, LEFT, TOP = 1900, 1880, 360, 480  # the canvas, and where the fitted frame lies on it
MM = .2245  # one point of the frame
VIEWS = ("front", "half", "side")


def camera(c):
    """a fitted camera, for the canvas"""
    return [*c[:4], c[4] + LEFT, c[5] + TOP, c[6]]


def apart(rgb, there):
    """0..1, how much each point is the person. The ground is plain, but may grow darker to one side: a smooth surface through the strips left and right of the head"""
    h, w = rgb.shape[:2]
    lab = eyes.lab(rgb)
    y, x = np.mgrid[-1:1:h * 1j, -1:1:w * 1j].astype("f")
    form = np.stack([np.ones_like(x), x, y, x * y, x * x, y * y], -1)
    rows, cols = np.flatnonzero(there.any(1)), np.flatnonzero(there.any(0))
    high, wide = np.ptp(rows), np.ptp(cols)
    rim = there & ((np.arange(w) < cols[0] + .06 * wide) | (np.arange(w) > cols[-1] - .06 * wide)) & (np.arange(h)[:, None] < rows[0] + .5 * high)
    use = np.linalg.norm(lab[rim] - np.median(lab[rim], 0), axis=1) < 9
    if use.mean() < .45:
        raise ValueError("the ground beside the head is not plain")
    for _ in range(3):
        k = np.linalg.lstsq(form[rim][use], lab[rim][use], rcond=None)[0]
        use = np.linalg.norm(form[rim] @ k - lab[rim], axis=1) < 5
    far = np.linalg.norm((lab - form @ k) * [.6, 1.6, 1.6], axis=2).astype("f")
    noise = float(np.percentile(far[rim][use], 99.5))
    sure = cv2.GaussianBlur(far, (0, 0), 1.5) > noise + 7
    n, part, size, _ = cv2.connectedComponentsWithStats(sure.astype("u1") & there.astype("u1"))
    body = part == 1 + int(size[1:, 4].argmax())
    n, part = cv2.connectedComponents((~body).astype("u1"), connectivity=4)  # what lies inside the outline is the person, also where it is as grey as the ground
    outside = np.isin(part, np.unique(np.r_[part[0], part[:, 0], part[:, -1]]))
    near = cv2.dilate((~outside).astype("u1"), np.ones((13, 13), "u1")) > 0  # single hairs stand off the outline a little
    fine = np.clip((far - noise) / 12, 0, 1) * near
    return np.where(~outside, np.maximum(fine, cv2.GaussianBlur((~outside).astype("f"), (0, 0), 1)), fine) * there


def load(head):
    """view -> (picture, how much is the person), on the canvas"""
    start = json.loads((head / "start.json").read_text(encoding="utf-8"))
    out = {}
    for v in VIEWS:
        im = cv2.cvtColor(pics.imread(head / f"in/{v}.png"), cv2.COLOR_BGR2RGB)
        M = np.float32(start[v]["M"]) + np.float32([[0, 0, LEFT], [0, 0, TOP]])
        lay = lambda a, how, edge: cv2.warpAffine(a, M, (WIDE, HIGH), flags=how, borderMode=edge)
        there = lay(np.ones(im.shape[:2], "u1"), cv2.INTER_NEAREST, cv2.BORDER_CONSTANT) > 0
        out[v] = lay(im, cv2.INTER_CUBIC, cv2.BORDER_REPLICATE), there
    return {v: (im, apart(im, there)) for v, (im, there) in out.items()}, start


def prepare(head, at, below=165):
    """below: how many mm under the pupils the pictures end"""
    from PIL import Image
    seen, _ = load(head)
    at.mkdir(parents=True, exist_ok=True)
    low = int(595 + TOP + below / MM)
    for v, (im, a) in seen.items():
        pics.imwrite(at / f"seen-{v}.png", np.dstack([im[..., ::-1], (a * 255).astype("u1")]))
    cut = {}
    for v in ("front", "side"):
        im, a = seen[v]
        cut[v] = Image.fromarray(np.dstack([im, (a * 255).astype("u1")])[:low])
        cut[v] = cut[v].crop(cut[v].getchannel("A").point(lambda x: 255 * (x > 60)).getbbox())
    cut["front"].save(at / "cut-front.png")
    cut["side"].save(at / "cut-right.png")  # the profile shows the side that lies on the right in the front picture
    cut["side"].transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(at / "cut-left.png")  # the other side is not shown by any picture


if __name__ == "__main__":
    prepare(Path(sys.argv[1]), Path(sys.argv[1]) / "portrait")
