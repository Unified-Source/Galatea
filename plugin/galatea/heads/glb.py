"""a small GLB writer: parts with their pictures, normals, tangents and shapes"""
import json, struct, numpy as np
from pathlib import Path


class Glb:
    def __init__(s):
        s.b = bytearray()
        s.j = dict(asset=dict(version="2.0", generator="galatea"),
                   scene=0,
                   scenes=[dict(nodes=[])],
                   nodes=[],
                   meshes=[],
                   materials=[],
                   textures=[],
                   images=[],
                   samplers=[{}],
                   accessors=[],
                   bufferViews=[])

    def view(s, d, target=None):
        while len(s.b) % 4:
            s.b.append(0)
        v = dict(buffer=0, byteOffset=len(s.b), byteLength=len(d))
        s.b += d
        if target: v["target"] = target
        s.j["bufferViews"].append(v)
        return len(s.j["bufferViews"]) - 1

    def acc(s, a, kind, comp, target=None, mm=False):
        x = dict(bufferView=s.view(a.tobytes(), target),
                 componentType=comp,
                 count=len(a) if kind != "SCALAR" else a.size,
                 type=kind)
        if mm: x.update(min=a.min(0).tolist(), max=a.max(0).tolist())
        s.j["accessors"].append(x)
        return len(s.j["accessors"]) - 1

    def image(s, data):
        s.j["images"].append(
            dict(bufferView=s.view(data), mimeType="image/jpeg" if data[:2] == b"\xff\xd8" else "image/png"))
        s.j["textures"].append(dict(source=len(s.j["images"]) - 1, sampler=0))
        return dict(index=len(s.j["textures"]) - 1)

    def part(s, name, v, n, uv, f, mat, morphs=None):
        s.j["materials"].append(dict(mat, name=name))
        at = dict(POSITION=s.acc(v.astype("<f4"), "VEC3", 5126, 34962, True),
                  NORMAL=s.acc(n.astype("<f4"), "VEC3", 5126, 34962),
                  TEXCOORD_0=s.acc(uv.astype("<f4"), "VEC2", 5126, 34962))
        p = dict(attributes=at,
                 indices=s.acc(f.astype("<u4").ravel(), "SCALAR", 5125, 34963),
                 material=len(s.j["materials"]) - 1)
        m = dict(name=name, primitives=[p])
        if morphs:
            p["targets"] = [
                dict(POSITION=s.acc(d.astype("<f4"), "VEC3", 5126, 34962, True)) for d in morphs.values()
            ]
            m["extras"] = dict(targetNames=list(morphs))
            m["weights"] = [0.] * len(morphs)
        s.j["meshes"].append(m)
        s.j["nodes"].append(dict(mesh=len(s.j["meshes"]) - 1, name=name))
        s.j["scenes"][0]["nodes"].append(len(s.j["nodes"]) - 1)

    def write(s, path):
        while len(s.b) % 4:
            s.b.append(0)
        s.j["buffers"] = [dict(byteLength=len(s.b))]
        h = json.dumps(s.j, separators=(",", ":")).encode()
        h += b" " * (-len(h) % 4)
        Path(path).write_bytes(
            struct.pack("<4sII", b"glTF", 2, 28 + len(h) + len(s.b)) + struct.pack("<I4s", len(h), b"JSON") +
            h + struct.pack("<I4s", len(s.b), b"BIN\0") + bytes(s.b))
