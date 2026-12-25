"""Makes plugin/galatea/surface/swatches: three grey pictures, 4 pixels a millimetre, that fill surfaces whose paint is blank.

    python tools/make_swatches.py LEATHER_Displacement.jpg CLOTH_Displacement.jpg

Leather and cloth are cut from two CC0 scans of ambientCG (Leather030 and Fabric031, 2K JPG); metal is computed here.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as nd

OUT = Path(__file__).resolve().parents[1] / "plugin/galatea/surface/swatches"
N = 612


def write(name, a):
    a = a - nd.gaussian_filter(a, 40, mode="wrap")
    a = np.clip(a / a.std() * 34 + 128, 0, 255)
    Image.fromarray(a.round().astype("uint8")).save(OUT / (name + ".png"))


def scan(path):
    im = Image.open(path).convert("L")
    return np.asarray(im.resize((N, N), Image.LANCZOS), "f")


def metal():
    """hammered and scratched: soft dents of 4 to 9 mm, a fine grain, a few hundred short scratches"""
    rng = np.random.default_rng(5)
    noise = lambda s: (lambda g: g / g.std())(nd.gaussian_filter(rng.standard_normal((N, N)), s, mode="wrap"))
    a = .9 * noise(9) + .7 * noise(4) + .45 * noise(1)
    for _ in range(260):
        n, t = int(rng.uniform(12, 70)), rng.uniform(0, np.pi)
        x0, y0 = rng.uniform(0, N, 2)
        k = np.arange(n)
        x = (x0 + k * np.cos(t)).astype(int) % N
        y = (y0 + k * np.sin(t)).astype(int) % N
        a[y, x] -= rng.uniform(.4, 1.6) * np.sin(np.pi * (k + .5) / n)
    return nd.gaussian_filter(a, .5, mode="wrap")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    write("leather", scan(sys.argv[1]))
    write("wool", scan(sys.argv[2]))
    write("metal", metal())
