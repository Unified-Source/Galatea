"""The small network Pixal3D uses to sharpen its picture features: NAF, "Neighborhood Attention Filtering".

The network is by valeoai/NAF, its authors, under the Apache License 2.0 (its text: licenses/Apache-2.0.txt), https://github.com/valeoai/NAF.
Its weights (naf_release.pth, 2.6 MB) do not come with Galatea, and this release does not fetch or use them: nothing is loaded whose checksum is not in
setup/models.tsv, and theirs is not there yet. Until then `Plain` stands in.
CHANGED by Galatea: this file rebuilds the network in plain PyTorch, because the original needs natten, a compiled package that is hard to install on Windows. The attention below was written anew for Galatea;
the layers follow the original so that its weights fit.
"""
import hashlib
import io
import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class Block(nn.Module):
    def __init__(self, c, k):
        super().__init__()
        self.norm1, self.norm2 = nn.GroupNorm(8, c), nn.GroupNorm(8, c)
        self.conv1, self.conv2 = (nn.Conv2d(c, c, k, padding=k // 2, padding_mode="reflect") for _ in range(2))

    def forward(self, x):
        return self.conv2(F.silu(self.norm2(self.conv1(F.silu(self.norm1(x))))))


def stack(c, k):
    return nn.Sequential(nn.Conv2d(3, c, k, padding=k // 2, padding_mode="reflect"), Block(c, k), Block(c, k))


class Rope(nn.Module):
    """turns each quarter of the channels by an angle that depends on where in the picture a point lies"""
    def __init__(self):
        super().__init__()
        self.register_buffer("periods", torch.empty(16))

    def forward(self, x):
        b, c, h, w = x.shape
        at = [torch.arange(.5, n, device=x.device, dtype=torch.float32) / n * 2 - 1 for n in (h, w)]
        turn = [2 * math.pi * a[:, None] / self.periods for a in at]  # rows x 16, columns x 16
        angle = torch.cat((turn[0][:, None].expand(h, w, 16), turn[1][None].expand(h, w, 16)), 2).permute(2, 0, 1)
        first, second = x.view(b, 4, 2, 32, h, w).unbind(2)
        cos, sin = angle.cos(), angle.sin()
        return torch.stack((first * cos - second * sin, second * cos + first * sin), 2).view(b, c, h, w)


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder, self.sem_encoder, self.rope = stack(128, 1), stack(128, 3), Rope()

    def forward(self, x, size):
        most = [min(n, 4 * s) for n, s in zip(x.shape[-2:], size)]
        if most != list(x.shape[-2:]):
            x = F.interpolate(x, size=most, mode="bilinear", align_corners=False)
        return self.rope(F.adaptive_avg_pool2d(torch.cat((self.encoder(x), self.sem_encoder(x)), 1), size))


def attend(q, k, v, reach=4, heads=4):
    """every fine point looks at the 9 x 9 coarse points around it. One neighbour at a time for the whole picture: first how well each fits,
    then the mix, so that the memory stays at the size of the answer."""
    b, c, H, W = q.shape
    h, w = k.shape[-2:]
    up = (H // h, W // w)
    q = q.view(b, heads, -1, H, W)
    side = [(y, x) for y in range(2 * reach + 1) for x in range(2 * reach + 1)]
    k, v = (F.pad(a, [reach] * 4) for a in (k, v))

    def shifted(a, y, x):
        a = a[..., y:y + h, x:x + w]
        return a.repeat_interleave(up[0], 2).repeat_interleave(up[1], 3).view(b, heads, -1, H, W)

    fit = torch.stack([(q * shifted(k, y, x)).sum(2) for y, x in side]) * (c // heads)**-.5
    fit = fit.softmax(0).to(v.dtype)
    out = torch.zeros((b, heads, v.shape[1] // heads, H, W), device=v.device, dtype=v.dtype)
    for part, (y, x) in zip(fit, side):
        out += part[:, :, None] * shifted(v, y, x)
    return out.view(b, -1, H, W)


class NAF(nn.Module):
    def __init__(self):
        super().__init__()
        self.image_encoder = Encoder()

    @torch.no_grad()
    def forward(self, picture, features, size, output=None):
        size = tuple(size) if isinstance(size, (tuple, list)) else (size, size)
        q = self.image_encoder(picture.float(), size)
        got = attend(q, F.adaptive_avg_pool2d(q, features.shape[-2:]), features)
        return got if output is None else output.copy_(got)


WEIGHTS = "valeoai/NAF/naf_release.pth"


def known():
    import places
    return next((r[0] for r in places.weights() if r[2] == WEIGHTS), None)


def weights(models):
    """the authors' file, read only when it is the known one, and only as numbers: a .pth file could carry a program"""
    want = known()
    raw = (Path(models) / WEIGHTS).read_bytes()
    if hashlib.sha256(raw).hexdigest() != want:
        raise ValueError(f"{WEIGHTS} is not the file Galatea was tested with; delete it and run: galatea.py setup models")
    got = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    for k in ("state_dict", "model"):
        got = got.get(k, got)
    return {k.removeprefix("module."): v for k, v in got.items()}


class Plain(nn.Module):
    """without the weights: the features are only drawn larger, evenly; the model comes out a little softer"""
    @torch.no_grad()
    def forward(self, picture, features, size, output=None):
        size = tuple(size) if isinstance(size, (tuple, list)) else (size, size)
        got = F.interpolate(features.float(), size=size, mode="bilinear", align_corners=False).to(features.dtype)
        return got if output is None else output.copy_(got)


def load(device, models):
    if not known() or not (Path(models) / WEIGHTS).is_file():
        print(f"without {WEIGHTS}: fine edges come out a little softer", flush=True)
        return Plain().to(device)
    net = NAF()
    net.load_state_dict(weights(models), strict=True)
    return net.to(device).eval().requires_grad_(False)
