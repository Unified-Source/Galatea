"""No place in a model's picture for two triangles.

An unwrap keeps a sheet together as long as its triangles look the same way. Torn cloth that folds back over itself does so in
two layers, joined somewhere at the side: both land on the same pixels, and the outer layer shows the dark paint of the layer
under it (seen on 4 per cent of a figure's skin). Numbers only, no Blender: uv = (triangles, 3, 2), 0..1."""
from collections import defaultdict, deque

import numpy as np


def pixels(uv, n):
    """every pixel centre inside a triangle: (pixel, triangle), n pixels a side"""
    t = np.asarray(uv, np.float64) * n
    lo, hi = np.floor(t.min(1)).astype(int), np.ceil(t.max(1)).astype(int)
    d1, d2 = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
    area = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
    at, who = [], []
    for k in np.flatnonzero(np.abs(area) > 1e-9):
        x, y = np.meshgrid(np.arange(max(lo[k, 0], 0),
                                     min(hi[k, 0], n - 1) + 1),
                           np.arange(max(lo[k, 1], 0),
                                     min(hi[k, 1], n - 1) + 1))
        X, Y = x + .5 - t[k, 0, 0], y + .5 - t[k, 0, 1]
        b = (X * d2[k, 1] - Y * d2[k, 0]) / area[k]
        c = (Y * d1[k, 0] - X * d1[k, 1]) / area[k]
        m = (b > 1e-4) & (c > 1e-4) & (b + c < 1 - 1e-4)
        at.append(y[m].astype(np.int64) * n + x[m])
        who.append(np.full(int(m.sum()), k))
    if not at:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    at, who = np.concatenate(at), np.concatenate(who)
    o = np.lexsort((who, at))
    return at[o], who[o]


def shared(uv, n=4096):
    """pairs of triangles that lie on the same pixels, and for every triangle the share of it that is not its own"""
    at, who = pixels(uv, n)
    pairs, step = [], 1
    while step < len(at):
        same = at[step:] == at[:-step]
        if not same.any():
            break
        pairs.append(np.unique(np.stack([who[:-step][same], who[step:][same]], 1), axis=0))
        step += 1
    many = np.zeros(len(at), bool)
    if len(at) > 1:
        eq = at[1:] == at[:-1]
        many[1:] |= eq
        many[:-1] |= eq
    all_ = np.maximum(np.bincount(who, minlength=len(uv)), 1)
    return (np.unique(np.concatenate(pairs), axis=0) if pairs else np.zeros(
        (0, 2), np.int64)), np.bincount(who[many], minlength=len(uv)) / all_


def split(uv, n=4096):
    """a number for every triangle: triangles of one sheet with different numbers have to be laid out apart. 0 = stays where it is"""
    pairs, _ = shared(uv, n)
    out = np.zeros(len(uv), np.int64)
    if not len(pairs):
        return out
    foe = defaultdict(set)
    for a, b in pairs.tolist():
        foe[a].add(b)
        foe[b].add(a)
    # sheets: triangles that share an edge in the picture
    q = np.round(np.asarray(uv, np.float64) * 1e6).astype(np.int64)
    corner = np.unique(q.reshape(-1, 2), axis=0, return_inverse=True)[1].reshape(-1, 3)
    edge = np.sort(np.concatenate([corner[:, [0, 1]], corner[:, [1, 2]], corner[:, [2, 0]]]), 1)
    tri = np.tile(np.arange(len(uv)), 3)
    o = np.lexsort((edge[:, 1], edge[:, 0]))
    edge, tri = edge[o], tri[o]
    near = defaultdict(list)
    for i in np.flatnonzero((edge[1:] == edge[:-1]).all(1)):
        near[int(tri[i])].append(int(tri[i + 1]))
        near[int(tri[i + 1])].append(int(tri[i]))
    e1, e2 = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
    area = np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
    seen = np.zeros(len(uv), bool)
    for start in sorted(foe):
        if seen[start]:
            continue
        sheet, todo = [start], deque([start])
        seen[start] = True
        while todo:
            for m in near[todo.popleft()]:
                if not seen[m]:
                    seen[m] = True
                    sheet.append(m)
                    todo.append(m)
        left, number = set(sheet), 0
        while left:
            # begin away from the trouble, so that the big piece stays whole; then the largest triangle
            seed = max(left, key=lambda k: (k not in foe, area[k]))
            piece, todo = {seed}, deque([seed])
            while todo:
                for m in near[todo.popleft()]:
                    if m in left and m not in piece and not (foe.get(m, ()) and foe[m] & piece):
                        piece.add(m)
                        todo.append(m)
            out[list(piece)] = number
            left -= piece
            number += 1
    return out
