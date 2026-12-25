"""From what the shape model gives (millions of triangles, holes, loose bits, walls inside) to one closed skin with an outside and an inside.

    close     lays a grid over the shape, floods it from the outside, and draws a new skin where the flood stops; small holes are bridged
    soften    takes the steps of the grid away without shrinking the shape (Taubin)

Everything here is geometry in PyTorch. `nearest(points) -> (distance, closest point)` comes from the caller: the card's own search in a real run,
a plain one in the tests.
"""
import numpy as np
import torch

PAD = 5


def samples(v, f, step):
    """points on the skin, never further apart than about one step"""
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    longest = torch.stack([(p - q).norm(dim=1) for p, q in ((a, b), (b, c), (c, a))]).amax(0)
    n = torch.ceil(longest / step).long().clamp(1, 4000)
    yield v[torch.unique(f)]
    for k in torch.unique(n).tolist():
        if k == 1:
            continue
        i, j = torch.meshgrid(torch.arange(k + 1, device=v.device), torch.arange(k + 1, device=v.device), indexing="ij")
        use = i + j <= k
        s, t = (i[use] / k)[None, :, None], (j[use] / k)[None, :, None]
        who = torch.nonzero(n == k).ravel()
        for part in who.split(max(1, 8_000_000 // s.shape[1])):
            yield (a[part, None] * (1 - s - t) + b[part, None] * s + c[part, None] * t).reshape(-1, 3)


def grow(mask, r):
    m = mask[None, None].float()
    for _ in range(r):
        m = torch.nn.functional.max_pool3d(m, 3, 1, 1)
    return m[0, 0] > 0


def ball(mask, r):
    """grown by r cells the same way in every direction. Grown as cubes, what is bridged in a slanting fold ends in steps, and the steps are seen as teeth"""
    out = mask.clone()
    for i in range(-r, r + 1):
        for j in range(-r, r + 1):
            for k in range(-r, r + 1):
                if 0 < i * i + j * j + k * k <= r * r + 1:
                    to = [slice(max(0, d), n + min(0, d)) for d, n in zip((i, j, k), mask.shape)]
                    of = [slice(max(0, -d), n + min(0, -d)) for d, n in zip((i, j, k), mask.shape)]
                    out[tuple(to)] |= mask[tuple(of)]
    return out


def flood(free):
    """the part of the free cells that is joined to the corner of the grid"""
    from scipy import ndimage as nd
    lab, _ = nd.label(free.cpu().numpy())
    return torch.from_numpy(lab == lab[0, 0, 0]).to(free.device)


def floor(wall):
    """The underside of a house or a chest is often left open. Where the lowest edge runs round a hollow that is roofed over, a plate goes across, so that the hollow
    counts as inside and thin walls get their thickness. A ring on the ground, a pot or the space between four legs stays as it is."""
    from scipy import ndimage as nd
    low = int(torch.nonzero(wall.any(0).any(0))[0])
    high = low + max(3, round(.03 * wall.shape[2]))
    foot = nd.binary_closing(np.pad(wall[:, :, low:high].any(2).cpu().numpy(), 6), iterations=4)[6:-6, 6:-6]
    hole, n = nd.label(nd.binary_fill_holes(foot) & ~foot)
    under = wall[:, :, high:].any(2).cpu().numpy()
    plate = np.zeros_like(foot)
    for k in range(1, n + 1):
        if under[hole == k].mean() > .9:
            plate |= hole == k
    if plate.any():
        first = wall.to(torch.uint8).argmax(2).cpu().numpy()
        low = int(np.median(first[foot & (first < high) & wall.any(2).cpu().numpy()]))  # where most of the edge stands, not its lowest crumb
        plate = torch.from_numpy(nd.binary_dilation(plate, iterations=6) & nd.binary_fill_holes(foot)).to(wall.device)
        wall[:, :, low:low + 2] |= plate[:, :, None]
    return wall, low


def hollow(wall, reach):
    """Rooms that can only be entered through narrow places (a window without a pane, a slit under the eaves): filled, up to their walls. `reach` is half the widest place that
    is closed, in cells. What is open wide, a pot or a cart, has no such room."""
    thick = grow(wall, reach)
    room = ~flood(~thick) & ~thick
    if room.any():
        for _ in range(reach + 1):
            room = grow(room, 1) & ~wall
    return room


def close(v, f, nearest, cells=640, gap=2, standing=False):
    lo, hi = v.amin(0), v.amax(0)
    step = float((hi - lo).max()) / (cells - 2 * PAD)
    dims = torch.ceil((hi - lo) / step).long() + 2 * PAD + 1
    lo = (lo + hi) / 2 - (dims - 1) * step / 2
    X, Y, Z = dims.tolist()
    near = torch.zeros((X, Y, Z), dtype=torch.bool, device=v.device)
    for p in samples(v, f, step):
        i = torch.round((p - lo) / step).long()
        near[i[:, 0], i[:, 1], i[:, 2]] = True
    near = grow(near, 3)
    at = torch.nonzero(near)
    far = torch.full((X, Y, Z), 9., device=v.device)  # distance from the shape, in cells
    for part in at.split(4_000_000):
        far[part[:, 0], part[:, 1], part[:, 2]] = nearest(lo + part * step)[0].float() / step
    wall = far <= .9
    del near, at
    if standing:
        wall, low = floor(wall)
        room = hollow(wall, max(1, round(cells / 80)))
        room[:, :, :low] = False
    out = flood(~ball(wall, gap) if gap else ~wall)
    if gap:  # back to the skin, but not through what was bridged
        out = ball(out, gap) & ~wall
    if standing:
        out &= ~room
    field = torch.where(out, (far - 1).clamp(.05, 1), torch.where(wall, (far - 1).clamp(-1, -.05), -1.))  # a floor laid in is far from every wall: -.05, a flat plate
    del out, wall, far
    v, f = skin(field)
    v = lo + v * step
    # onto the shape itself, but never through it: a fifth of a cell of thickness stays on each side
    real = torch.zeros(len(v), dtype=torch.bool, device=v.device)
    for a in range(0, len(v), 4_000_000):
        d, q = nearest(v[a:a + 4_000_000])
        away = v[a:a + 4_000_000] - q
        pull = d < 1.7 * step
        real[a:a + 4_000_000] = pull
        v[a:a + 4_000_000] = torch.where(pull[:, None], q + away * (.2 * step / d.clamp_min(1e-9))[:, None].clamp_max(1), v[a:a + 4_000_000])
    return stretched(v, f, ~real), f, step


def stretched(v, f, bridge, rounds=60):
    """what was bridged lies on nothing; it is drawn tight between the real parts around it, like cloth"""
    use = bridge[f].any(1)
    i, j = f[use][:, [0, 1, 2]].T.reshape(-1), f[use][:, [1, 2, 0]].T.reshape(-1)
    many = torch.zeros(len(v), device=v.device).index_add_(0, i, torch.ones(len(i), device=v.device)).clamp_min(1)[:, None]
    for _ in range(rounds):
        v = torch.where(bridge[:, None], torch.zeros_like(v).index_add_(0, i, v[j]) / many, v)
    return v


def skin(field):
    """the surface where the field changes its sign: one corner in every cell that is cut, one square for every edge that is cut"""
    X, Y, Z = field.shape
    dev, inside = field.device, field < 0
    n = torch.zeros((X - 1, Y - 1, Z - 1), dtype=torch.uint8, device=dev)
    for i in (0, 1):
        for j in (0, 1):
            for k in (0, 1):
                n += inside[i:X - 1 + i, j:Y - 1 + j, k:Z - 1 + k]
    cell = torch.nonzero((n > 0) & (n < 8))
    del n
    number = cell[:, 0] * Y * Z + cell[:, 1] * Z + cell[:, 2]  # rising, so a cell is found again by searching
    flat, way = field.ravel(), torch.tensor([Y * Z, Z, 1], device=dev)
    total, many = torch.zeros((len(cell), 3), device=dev), torch.zeros(len(cell), device=dev)
    for ax in range(3):
        u, w = [k for k in range(3) if k != ax]
        for i in (0, 1):
            for j in (0, 1):
                start = number + i * way[u] + j * way[w]
                a, b = flat[start], flat[start + way[ax]]
                cut = (a < 0) != (b < 0)
                p = torch.zeros((len(cell), 3), device=dev)
                p[:, u], p[:, w], p[:, ax] = i, j, a / torch.where(cut, a - b, 1.)
                total += p * cut[:, None]
                many += cut
    v = cell + total / many[:, None]
    faces = []
    for ax in range(3):
        u, w = (ax + 1) % 3, (ax + 2) % 3
        size = [X, Y, Z]
        size[ax] -= 1
        a = inside[:size[0], :size[1], :size[2]]
        move = [slice(None)] * 3
        move[ax] = slice(1, None)
        edge = torch.nonzero(a != inside[tuple(move)])
        leaving = inside[edge[:, 0], edge[:, 1], edge[:, 2]]
        at = (edge * way).sum(1)
        quad = torch.stack([torch.searchsorted(number, at - i * way[u] - j * way[w]) for i, j in ((0, 0), (1, 0), (1, 1), (0, 1))], 1)
        quad = torch.where(leaving[:, None], quad, quad.flip(1))
        short = (v[quad[:, 0]] - v[quad[:, 2]]).norm(dim=1) <= (v[quad[:, 1]] - v[quad[:, 3]]).norm(dim=1)
        faces.append(torch.where(short[:, None], quad[:, [0, 1, 2, 0, 2, 3]], quad[:, [1, 2, 3, 1, 3, 0]]).reshape(-1, 3))
    return v, torch.cat(faces)


def soften(v, f, rounds=6):
    i = torch.cat((f[:, 0], f[:, 1], f[:, 2]))
    j = torch.cat((f[:, 1], f[:, 2], f[:, 0]))  # on a closed skin every edge is met once from each side
    many = torch.zeros(len(v), device=v.device).index_add_(0, i, torch.ones(len(i), device=v.device)).clamp_min(1)[:, None]
    for k in range(2 * rounds):
        v = v + (.5 if k % 2 == 0 else -.53) * (torch.zeros_like(v).index_add_(0, i, v[j]) / many - v)
    return v
