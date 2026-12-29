"""The one step of a portrait that needs the graphics card: three pictures of one head -> its sculpt. It runs in a process of its own, with the Python that `setup models` made.

    card.py FOLDER MODELS       cut-front.png, cut-left.png, cut-right.png -> raw.npz (y up, the face to +z, about 1 high) and card.json

TRELLIS.2 sees each picture for the part of the head it shows (make/sides.py), at its finest setting, or one step coarser where the card has not enough memory. Nothing here can reach the network.
"""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "make"))
import engine

CELLS, TRIANGLES = 800, 1_150_000  # a head with its neck is about 40 cm high: half a millimetre a cell


def closed(torch, v, f):
    import solid
    import upright
    v, f = v.float().cuda(), f.long().cuda()
    v, f, _ = solid.close(v, f, engine.near_of(torch, v, f), cells=CELLS)
    v = solid.soften(v, f, rounds=3)
    v, f, _ = upright.drop(v.cpu().numpy(), f.cpu().numpy(), 2e-3)  # a head is one thing; a curl that floats is not kept
    v, f = engine.fewer(torch, v, f, TRIANGLES)
    v, f, _ = upright.drop(v, f, 2e-3)
    return v[:, [0, 2, 1]] * [1, 1, -1], f  # z up with the face to -y becomes y up with the face to +z


def main(folder, models):
    import numpy as np
    from PIL import Image
    t, at = time.time(), Path(folder)
    order = json.loads((at / "order.json").read_text(encoding="utf-8"))
    seed, fine = order["seed"], order.get("fine", 1536)
    torch = engine.ready(Path(models))
    import sides
    from trellis2.pipelines.samplers.flow_euler import FlowEulerSampler
    with torch.inference_mode():
        p = engine.pipeline(Path(models), False)
        sides.look(torch, p, FlowEulerSampler, {k: Image.open(at / f"cut-{k}.png") for k in ("left", "right")}, 3.)
        p.sample_sparse_structure = engine.no_card(p.sample_sparse_structure)
        m, = p.run(Image.open(at / "cut-front.png"), seed=seed, pipeline_type=f"{fine}_cascade", preprocess_image=True, generate_texture_slat=False,
                   pbar=sys.modules["comfy.utils"].ProgressBar(6))
        raw = len(m.faces)
        v, f = closed(torch, m.vertices, m.faces)
    np.savez(at / "raw.npz", v=v.astype("f4"), f=f.astype("i4"))
    facts = dict(seed=seed, fine=fine, raw_triangles=raw, triangles=len(f), seconds=round(time.time() - t), card=torch.cuda.get_device_name(),
                 card_memory_gb=round(torch.cuda.max_memory_reserved() / 1e9, 1))
    (at / "card.json").write_text(json.dumps(facts, indent=1), encoding="utf-8")
    print("DONE", facts, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:3])
