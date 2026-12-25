"""Small modules that stand in for what the TRELLIS.2 code imports and Galatea does not want to install.

nvdiffrast      NVIDIA's rasteriser. Its licence allows "research or evaluation purposes only", so nothing here may run it. The painting step needs
                one thing of it: which triangle covers which pixel of a texture. That is written anew below.
folder_paths    ComfyUI's list of folders: only where the weights lie.
comfy.utils     ComfyUI's progress bar: does nothing here.
easydict        a dict whose entries can be read as attributes: the class Open below.
skimage         one function of it, `remove_small_holes`. Without it the code goes on silently with cells in the wrong order, and every creature becomes a flat card.
meshlib, plyfile, zstandard
                named at the top of files that Galatea needs, but only used by functions it never calls (thinning a mesh, reading and writing two file
                formats). They are not installed; whoever calls such a function gets a plain error.

Same conventions as nvdiffrast, because the caller expects them: row 0 is the bottom, a pixel's centre lies at (i + .5) / size, the answer holds
(weight of corner 0, weight of corner 1, depth, triangle number + 1) and 0 where nothing is.
"""
import sys
import types

BLOCK = 24_000_000  # pixels tried at once


class Context:
    def __init__(self, *a, **k):
        pass


def rasterize(ctx, pos, tri, resolution, **unused):
    import torch
    if pos.ndim != 3 or len(pos) != 1 or pos.shape[2] != 4:
        raise NotImplementedError("one flat layout at a time")
    if bool((pos[0, :, 2] != 0).any()) or bool((pos[0, :, 3] != 1).any()):
        raise NotImplementedError("only a flat texture layout, no camera views")
    h, w = (int(v) for v in resolution)
    dev, size = pos.device, torch.tensor([w, h], device=pos.device, dtype=torch.float64)
    p = ((pos[0, :, :2].double() + 1) * .5 * size - .5)[tri.long()]  # corners in pixels; a centre is a whole number
    out = torch.zeros((h * w, 4), device=dev, dtype=torch.float32)
    lo = torch.ceil(p.amin(1) - 1e-9).long().clamp_min(0)
    hi = torch.minimum(torch.floor(p.amax(1) + 1e-9).long() + 1, size.long())
    span = (hi - lo).clamp_min(0)
    many = span.prod(1)
    d1, d2 = p[:, 0] - p[:, 2], p[:, 1] - p[:, 2]
    det = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
    live = torch.nonzero((many > 0) & (det.abs() > 1e-12)).ravel()
    ends = many[live].cumsum(0)
    at = 0
    while at < len(live):
        base = ends[at - 1] if at else 0
        stop = max(at + 1, int(torch.searchsorted(ends, base + BLOCK, right=True)))
        k = live[at:stop]
        n = many[k]
        who = torch.repeat_interleave(k, n)
        step = torch.arange(len(who), device=dev) - torch.repeat_interleave(n.cumsum(0) - n, n)
        x = lo[who, 0] + step % span[who, 0]
        y = lo[who, 1] + torch.div(step, span[who, 0], rounding_mode="floor")
        qx, qy = x - p[who, 2, 0], y - p[who, 2, 1]
        a = (qx * d2[who, 1] - qy * d2[who, 0]) / det[who]
        b = (qy * d1[who, 0] - qx * d1[who, 1]) / det[who]
        hit = (a >= -1e-9) & (b >= -1e-9) & (a + b <= 1 + 1e-9)
        out[(y * w + x)[hit]] = torch.stack((a[hit], b[hit], torch.zeros_like(a[hit]), (who[hit] + 1).double()), 1).float()
        at = stop
    return out.reshape(1, h, w, 4), None


def interpolate(attr, rast, tri, **unused):
    import torch
    if len(attr) != 1 or len(rast) != 1:
        raise NotImplementedError("one layout at a time")
    who = rast[0, ..., 3].long()
    c = attr[0][tri.long()[(who - 1).clamp_min(0)]]
    a, b = rast[0, ..., 0:1], rast[0, ..., 1:2]
    v = c[..., 0, :] * a + c[..., 1, :] * b + c[..., 2, :] * (1 - a - b)
    return torch.where((who > 0)[..., None], v, torch.zeros_like(v))[None], None


def remove_small_holes(ar, area_threshold=64, connectivity=1):
    """empty places of at most area_threshold cells, closed in by full ones or by the rim, are filled"""
    import numpy as np
    from scipy import ndimage as nd
    part, n = nd.label(~ar, nd.generate_binary_structure(ar.ndim, connectivity))
    size = np.bincount(part.ravel(), minlength=n + 1)
    size[0] = area_threshold + 1
    return ar | (size[part] <= area_threshold)


class Quiet:
    def __init__(self, *a, **k):
        pass

    def update(self, *a, **k):
        pass

    update_absolute = update


def module(name, **what):
    m = types.ModuleType(name)
    m.galatea = True
    m.__dict__.update(what)
    if "." in name:
        parent = name.rpartition(".")[0]
        setattr(sys.modules[parent], name.rpartition(".")[2], m)
    else:
        m.__path__ = []
    sys.modules[name] = m


class Open(dict):
    """a dict whose entries are attributes too"""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None

    __setattr__ = dict.__setitem__


def absent(name, *parts):
    """a module that can be imported; whoever uses something of it is told that it is not there"""
    def used(*a, **k):
        raise ImportError(f"{name} is not part of Galatea; this function of the TRELLIS.2 code cannot be used here", name=name)

    def look(part):
        if part.startswith("__"):
            raise AttributeError(part)
        return used()

    module(name, __getattr__=look, **{x: type(x, (), {"__new__": used, "read": staticmethod(used), "describe": staticmethod(used)}) for x in parts})


def install(models):
    """call before anything of TRELLIS.2 is imported; `models` is the folder with the weights"""
    here = sys.modules.get("nvdiffrast.torch")
    if here is not None and not getattr(here, "galatea", False):
        raise RuntimeError("NVIDIA's nvdiffrast is already loaded")
    module("nvdiffrast")
    module("nvdiffrast.torch", RasterizeCudaContext=Context, RasterizeGLContext=Context, rasterize=rasterize, interpolate=interpolate)
    module("folder_paths", models_dir=str(models))
    module("comfy")
    module("comfy.utils", ProgressBar=Quiet)
    module("easydict", EasyDict=Open)
    module("skimage")
    module("skimage.morphology", remove_small_holes=remove_small_holes)
    for name in ("meshlib", "meshlib.mrmeshnumpy", "meshlib.mrmeshpy", "zstandard"):
        absent(name)
    absent("plyfile", "PlyData", "PlyElement")
    for name in ("nvdiffrec_render", "mmgp", "xformers", "flash_attn"):  # not free to use, or not needed: an import of them now fails at once
        sys.modules[name] = None
