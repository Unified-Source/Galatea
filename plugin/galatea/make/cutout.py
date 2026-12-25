"""The picture as the models want it: the thing alone, whole, in the middle of a square, everything else clear."""
import numpy as np
from PIL import Image, ImageOps


class Refused(ValueError):
    """the picture cannot be used; the text says why and what would help"""


def apart(rgb):
    """The thing against a plain background, which may grow darker towards one side and may carry a soft shadow: the background is a smooth surface through
    the rim; what is clearly off it is the thing, what is close to it and joined to the rim is not, and the strip between is decided by colour and edges."""
    import cv2
    h, w = rgb.shape[:2]
    lab = cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    y, x = np.mgrid[-1:1:h * 1j, -1:1:w * 1j].astype(np.float32)
    form = np.stack([np.ones_like(x), x, y, x * y, x * x, y * y], -1)
    rim = np.zeros((h, w), bool)
    r = max(4, min(h, w) // 40)
    rim[:r], rim[-r:], rim[:, :r], rim[:, -r:] = True, True, True, True
    use = np.abs(lab[rim] - np.median(lab[rim], 0)).max(1) < 14
    if use.mean() < .75:
        raise Refused("The background is not plain. Use a picture of the thing alone on one plain colour, or a PNG where the background is clear.")
    for _ in range(3):
        k = np.linalg.lstsq(form[rim][use], lab[rim][use], rcond=None)[0]
        use = np.abs(form[rim] @ k - lab[rim]).max(1) < 4
    off = lab - form @ k
    lighter, off = off[..., 0], np.abs(off)
    light, tint = off[..., 0], np.hypot(off[..., 1], off[..., 2])
    noise = float(np.percentile(np.maximum(light, tint)[rim][use], 99))
    # a shadow is darker, but it has no colour of its own and no edges
    grey = cv2.GaussianBlur(lab[..., 0], (0, 0), 1.2)
    edge = cv2.GaussianBlur(np.hypot(cv2.Sobel(grey, cv2.CV_32F, 1, 0), cv2.Sobel(grey, cv2.CV_32F, 0, 1)) / 8, (0, 0), 1.5)
    clear = (light > 42) | (tint > 9 + noise) | (edge > 2.2) & (light > 5 + noise)
    clear = cv2.morphologyEx(clear.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    calm = ((light < 36) & (tint < 5 + noise) & (edge < .9)).astype(np.uint8)
    n, part = cv2.connectedComponents(calm, connectivity=4)
    outer = np.isin(part, np.setdiff1d(np.unique(np.concatenate([part[0], part[-1], part[:, 0], part[:, -1]])), [0]))
    m = np.full((h, w), cv2.GC_PR_FGD, np.uint8)
    m[outer], m[clear & ~outer] = cv2.GC_BGD, cv2.GC_FGD
    if not (m == cv2.GC_FGD).any():
        raise Refused("There is nothing in the picture that stands out from its background.")
    cv2.setRNGSeed(1)
    cv2.grabCut(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), m, None, np.zeros((1, 65)), np.zeros((1, 65)), 3, cv2.GC_INIT_WITH_MASK)
    m = ((m == cv2.GC_FGD) | (m == cv2.GC_PR_FGD)).astype(np.uint8)
    # the shadow under the thing: grey, soft, in the lower part, joined to the background
    low = np.nonzero(m.any(1))[0]
    under = np.arange(h)[:, None] > low[0] + .6 * np.ptp(low)
    soft = (tint < 5 + noise) & (edge < 2.6) & (light < 48) & under
    deep = ((tint < 7 + noise) & (edge < .9) & (light >= 30) & under).astype(np.uint8)  # the darkest of it, between two legs: without any grain
    n, part, size = cv2.connectedComponentsWithStats(cv2.morphologyEx(deep, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8)), connectivity=4)[:3]
    deep = np.isin(part, [i for i in range(1, n) if size[i, 4] < .12 * m.sum()]).astype(np.uint8)  # a larger one is a dark smooth thing, and stays
    room = ((tint < 7 + noise) & (edge < 1.5) & under).astype(np.uint8)
    for _ in range(max(h, w) // 100):
        deep = cv2.dilate(deep, np.ones((3, 3), np.uint8)) & room
    soft |= deep > 0
    n, part = cv2.connectedComponents((soft | outer).astype(np.uint8), connectivity=4)
    shadow = soft & np.isin(part, np.setdiff1d(np.unique(part[outer]), [0]))
    shadow = cv2.morphologyEx(shadow.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    r = 2 * (max(h, w) // 130) + 1
    rim = cv2.morphologyEx((shadow | outer).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((r, r), np.uint8)) > 0
    m[shadow | rim & (tint < 7 + noise) & (light < 60) & under] = 0  # with the shadow's own edge
    n, part = cv2.connectedComponents(1 - m, connectivity=4)  # light patches inside the thing belong to it; an opening shows the calm background
    for i in range(1, n):
        hole = part == i
        if not outer[hole].any() and (calm[hole].mean() < .8 or np.median(lighter[hole]) > 4 + noise):
            m[hole] = 1
    return (np.clip(cv2.GaussianBlur(m.astype(np.float32), (0, 0), .8) * 2 - .75, 0, 1) * 255).astype(np.uint8)


def cut(path, size=2048):
    import cv2
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGBA")
    rgba = np.array(im)
    alpha = rgba[..., 3]
    if min(im.size) < 400:
        raise Refused(f"The picture is only {im.width} x {im.height}; at least 1024 on its longer side is needed for a good model.")
    if (alpha < 128).mean() < .01:  # nothing is clear; some image tools write 253 where they mean 255
        alpha = apart(rgba[..., :3])
    n, lab, stats, _ = cv2.connectedComponentsWithStats((alpha >= 96).astype(np.uint8), 8)
    if n < 2:
        raise Refused("There is nothing in the picture that stands out from its background.")
    big = [i for i in range(1, n) if stats[i, 4] >= max(10, stats[1:, 4].max() * 4e-4)]
    alpha = np.where(np.isin(lab, big), alpha, 0).astype(np.uint8)
    y, x = np.nonzero(alpha >= 96)
    x0, x1, y0, y1 = x.min(), x.max() + 1, y.min(), y.max() + 1
    if min(x0, y0, im.width - x1, im.height - y1) < 1:
        raise Refused("The thing is cut off at the edge of the picture. The whole thing must be in it, with a little air around.")
    if max(x1 - x0, y1 - y0) < 500:
        raise Refused(f"The thing is only {max(x1 - x0, y1 - y0)} pixels large in the picture; crop closer, or use a larger picture.")
    rgba[..., 3] = alpha
    part = Image.fromarray(rgba[y0:y1, x0:x1], "RGBA")
    side = int(np.ceil(max(part.size) / .95))
    square = Image.new("RGBA", (side, side), (255, 255, 255, 0))
    square.paste(part, ((side - part.width) // 2, (side - part.height) // 2))
    return square.resize((size, size), Image.Resampling.LANCZOS)
