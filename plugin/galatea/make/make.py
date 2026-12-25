"""Pictures of a prop, a building or a creature -> a painted 3D model, on this computer's own card.

    galatea.py make PICTURE --kind prop|building --views SHEET [--name NAME] [--height METRES | --width METRES | --length METRES] [--seed 1]
    galatea.py make PICTURE --kind creature [--back PICTURE] [--left PICTURE] [--right PICTURE] ...

PICTURE shows the whole thing. SHEET shows it four times in a row, level and at one scale: front, right side, back, left side. In place of a sheet:
--front, --right, --back and --left, one picture each. A prop or a building with PICTURE alone works too, but its back is then a guess.

What comes out, in galatea-out/make/NAME:
    SHEET.jpg       the picture beside the model from four sides, painted and grey: this is what a person looks at
    painted.glb     the model with colour, metal and roughness (about 100,000 triangles; not yet the game model)
    geometry.npz    the fine shape, for `surface`
    result.json     what was measured, and what nobody has looked at

After a person's yes: galatea.py surface NAME/painted.glb --fine NAME --kind prop --material ...   makes the light game model with relief.
--left is what lies on the left in the front picture. For a creature with other sides, PICTURE shows the front straight on.
Another --seed gives another reading of the same picture; --turn makes another side the front, without a new reading. Run again with the same words, and it goes on where it stopped.
"""
import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import places

HERE = Path(__file__).resolve().parent
SIDES = dict(back="the thing from behind", left="from the side that lies on the left in the front picture (its front then points to the right)",
             right="from the side that lies on the right in the front picture (its front then points to the left)")
KINDS = ("prop", "building", "creature")
WAITS = dict(shape="making the shape (4 to 8 minutes on an RTX 3090)", paint="painting it (2 to 4 minutes)")
NEEDS_GB, NEEDS_GB_FOUR = 13, 21  # free on the card; the most a run took: 12.3 from one picture; with four level views 16 to 23, and one reading did not fit in 24


def save(p, x):
    p.write_text(json.dumps(x, indent=1), encoding="utf-8")


def card():
    """(index, name, free GB) of the NVIDIA card with the most free memory"""
    try:
        said = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.TimeoutExpired):
        raise places.Missing("No NVIDIA card was found (nvidia-smi does not answer). `make` needs one; `head` and `surface` work without.")
    rows = [[x.strip() for x in r.split(",")] for r in said.splitlines() if r.count(",") >= 2]
    rows = [(int(i), n, float(m) / 1024) for i, n, m in rows if re.fullmatch(r"[\d.]+", m)]
    named = places.config().get("card")
    if named is not None:
        rows = [r for r in rows if str(r[0]) == named]
    if not rows:
        raise places.Missing("nvidia-smi names no usable card" + (f" with the number {named} (see config.json)" if named is not None else ""))
    return max(rows, key=lambda r: r[2])


def engine_env(index):
    """what the models' packages read from the environment; every cache lies in the user's Galatea folder"""
    home = places.home()
    site = places.python("models").parents[1] / ("Lib/site-packages" if places.WINDOWS else "")
    more = dict(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=index, ATTN_BACKEND="sdpa", SPARSE_CONV_BACKEND="flex_gemm")
    tcc = site / "triton/runtime/tcc/tcc.exe"
    if places.WINDOWS and tcc.is_file():
        more["CC"] = tcc
    for var, name in (("HF_HOME", "hf"), ("TORCH_HOME", "torch"), ("XDG_CACHE_HOME", "xdg"), ("TRITON_CACHE_DIR", "triton"), ("CUDA_CACHE_PATH", "cuda")):
        (home / "cache" / name).mkdir(parents=True, exist_ok=True)
        more[var] = home / "cache" / name
    return places.quiet_env(**more)


def needs(word, at):
    """how many GB must be free on the card for this step"""
    order = at / "order.json"
    four = word == "shape" and order.is_file() and json.loads(order.read_text(encoding="utf-8")).get("level")
    return NEEDS_GB_FOUR if four else NEEDS_GB


def step(word, at, models):
    """one step on the card, in a process of its own; its words go to log/"""
    log = at / "log" / (word + ".txt")
    print(WAITS[word], "...", flush=True)
    index, name, free = card()
    need = needs(word, at)
    if free < need:
        raise places.Missing(f"The card with the most room, {name}, has {free:.0f} GB free; this step needs about {need}. Close the programs that use the card and run the same words again.")
    with log.open("w", encoding="utf-8") as out:
        r = subprocess.run(places.script(HERE / "engine.py", word, at, models, kind="models"), env=engine_env(index), stdout=out, stderr=subprocess.STDOUT, cwd=at)
    if r.returncode or not (at / (word + ".json")).is_file():
        said = [x.strip() for x in log.read_text(encoding="utf-8", errors="replace").splitlines() if x.strip()]
        why = next((x for x in reversed(said) if re.match(r"[\w.]*(Error|Exception|REFUSED|Missing)\b", x)), said[-1] if said else "no word")
        if "out of memory" in why.lower():
            why = "the card ran out of memory. Close other programs that use it, then run the same words again. If it runs out again although nothing else uses the card, this reading grew too dense: take another --seed."
        raise SystemExit(f"REFUSED at '{word}': {why}\n(all of it: {log})")


def turn(at, degrees):
    """another side becomes the front.  Only the finished files are turned: no card, no new reading.  `degrees` counts from how the model was made"""
    import numpy as np
    import upright
    facts = json.loads((at / "shape.json").read_text(encoding="utf-8"))
    more = (degrees - facts.get("front_turned", 0)) % 360
    if not more:
        return
    way = np.round(upright.spin(more))
    for f in ("geometry.npz", "paint.npz"):
        with np.load(at / f) as z:
            d = {k: z[k] for k in z.files}
        d["v"] = (d["v"] @ way.T).astype("f4")
        np.savez(at / f, **d)
    upright.turn_glb(at / "painted.glb", way)
    facts["front_turned"] = degrees
    if more % 180:
        facts["size_m"] = [facts["size_m"][i] for i in (1, 0, 2)]
    save(at / "shape.json", facts)


def sheet(at, name):
    from PIL import Image, ImageDraw, ImageFont
    subprocess.run(places.in_blender(HERE / "sheet_bl.py", at / "painted.glb", at / "log", threads=4), env=places.quiet_env(), check=True, capture_output=True)
    n, views = 480, ("front", "three_quarter", "side", "back")
    page = Image.new("RGB", (n * 5, n * 2), (118, 122, 128))
    pic = Image.open(at / "picture.png").resize((n - 24, n - 24), Image.Resampling.LANCZOS)
    page.paste(pic, (12, 12), pic)
    for row, how in enumerate(("painted", "grey")):
        for i, v in enumerate(views):
            page.paste(Image.open(at / "log" / f"{how}-{v}.png").convert("RGB").resize((n, n), Image.Resampling.LANCZOS), ((i + 1) * n, row * n))
    d, facts = ImageDraw.Draw(page), json.loads((at / "shape.json").read_text(encoding="utf-8"))
    job = json.loads((at / "order.json").read_text(encoding="utf-8"))
    lines = [name, job["kind"], "", "size %.2f x %.2f x %.2f m" % tuple(facts["size_m"]) + ("" if job["sized"] else "  (nobody named one)"),
             f"fine shape {facts['triangles']:,} triangles", f"pieces {facts['pieces']}, open edges {facts['open_edges']}", f"seed {job['seed']}"]
    for i, x in enumerate(lines):
        d.text((24, n + 30 + i * 40), x, font=ImageFont.load_default(size=26 if i else 34), fill="white")
    small = [at / f"level-{k}.png" for k in ("front", "right", "back", "left")] if job.get("level") else [at / f"picture-{k}.png" for k in job.get("sides", {})]
    for i, x in enumerate(small):
        one = Image.open(x)
        one.thumbnail((108, 140), Image.Resampling.LANCZOS)
        page.paste(one, (16 + i * 114, 2 * n - 10 - one.height), one)
    page.save(at / "SHEET.jpg", quality=90)


def level_ones(at, level):
    """the sheet, or the four pictures -> level-front.png and so on, at one scale"""
    import cutout
    import four
    got = four.apart(cutout.cut(level["views"], 4096)) if "views" in level else {k: cutout.cut(x) for k, x in level.items()}
    got, fair = four.fair(got, "views" in level)
    for k in four.ORDER:  # the left side last: it says that all are there
        got[k].save(at / f"level-{k}.png")
    return fair


def unseen(sides, level=False):
    if level:
        return "the underside, and what no side shows (a hollow, the inside): the model guessed it"
    lost = [w for k, w in (("back", "the back"), ("left", "the left side"), ("right", "the right side")) if k not in sides] if sides else ["the back"]
    return " and ".join([*lost, "the underside"]) + ": no picture shows it, the model guessed it"


def main(argv=None):
    p = argparse.ArgumentParser(prog="galatea.py make", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("picture")
    p.add_argument("--kind", choices=KINDS, required=True)
    p.add_argument("--name")
    for k in ("height", "width", "length"):
        p.add_argument("--" + k, type=float, help="real size in metres")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--turn", type=int, choices=(0, 90, 180, 270), help="after a run, when the wrong side is the front: 90 brings the side on the left of the front view to the front, 270 the one on the right. Takes seconds")
    p.add_argument("--pictures", type=int, default=2048, choices=(1024, 2048, 4096), help="size of the colour picture")
    for k, what in SIDES.items():
        p.add_argument("--" + k, metavar="PICTURE", help=what)
    p.add_argument("--front", metavar="PICTURE", help="props and buildings, in place of --views: the front, level")
    p.add_argument("--views", metavar="SHEET", help="props and buildings: one picture with four level views in a row: front, right side, back, left side")
    p.add_argument("--fresh", action="store_true", help="begin again")
    a = p.parse_args(argv)
    src = Path(a.picture).expanduser().resolve()
    if not src.is_file():
        raise SystemExit(f"REFUSED: there is no picture {src}")
    sides = {k: Path(getattr(a, k)).expanduser().resolve() for k in SIDES if getattr(a, k)}
    views = Path(a.views).expanduser().resolve() if a.views else None
    front = Path(a.front).expanduser().resolve() if a.front else None
    for x in (*sides.values(), *filter(None, (views, front))):
        if not x.is_file():
            raise SystemExit(f"REFUSED: there is no picture {x}")
    level = {}
    if a.kind == "creature":
        if views or front:
            raise SystemExit("REFUSED: --views and --front are for props and buildings. A creature takes PICTURE as its front, and --back, --left, --right")
    elif views:
        if sides or front:
            raise SystemExit("REFUSED: give the sheet with --views, or the four pictures one by one, not both")
        level = dict(views=views)
    elif sides or front:
        level = dict(front=front, **sides)
        lost = [k for k in ("front", "right", "back", "left") if not level.get(k)]
        if lost:
            raise SystemExit(f"REFUSED: a prop or a building needs all four sides, level and at one scale; missing: {', '.join('--' + k for k in lost)}")
    if level:
        sides = {}
    name = re.sub(r"[^\w-]+", "-", a.name or src.stem).strip("-").lower() or "model"
    sizes = [(ax, m) for ax, m in (("z", a.height), ("x", a.width), ("y", a.length)) if m]
    if len(sizes) > 1 or any(m <= 0 for _, m in sizes):
        raise SystemExit("REFUSED: name one size, the one you are sure of, in metres")
    models = places.models_ready()
    at = places.out("make") / name
    (at / "log").mkdir(parents=True, exist_ok=True)
    job = dict(name=name, kind=a.kind, picture=src.name, picture_sha256=hashlib.sha256(src.read_bytes()).hexdigest(), size=sizes[0] if sizes else ("all", 1.), sized=bool(sizes),
               seed=a.seed, pictures=a.pictures)
    if sides:
        job["sides"] = {k: hashlib.sha256(x.read_bytes()).hexdigest() for k, x in sides.items()}
    if level:
        job["level"] = {k: hashlib.sha256(x.read_bytes()).hexdigest() for k, x in level.items()}
    job = json.loads(json.dumps(job))
    was = json.loads((at / "order.json").read_text(encoding="utf-8")) if (at / "order.json").is_file() else None
    if a.fresh or was != job:
        for f in ("picture.png", *(f"picture-{k}.png" for k in SIDES), *(f"level-{k}.png" for k in ("front", *SIDES)), "shape.json", "paint.json", "geometry.npz", "paint.npz", "painted.glb", "first.npz", "SHEET.jpg", "result.json"):
            (at / f).unlink(missing_ok=True)
    import cutout
    for x, to in ((src, at / "picture.png"), *((x, at / f"picture-{k}.png") for k, x in sides.items())):
        if not to.is_file():
            try:
                cutout.cut(x).save(to)
            except cutout.Refused as e:
                raise SystemExit(f"REFUSED: {x.name}: {e}")
    if level and not (at / "level-left.png").is_file():
        try:
            fair = level_ones(at, level)
        except cutout.Refused as e:
            raise SystemExit(f"REFUSED: {e}")
        print("the four sides agree:", ", ".join(f"{k.replace('_', ' ')} {v:.1%}" for k, v in fair.items()), flush=True)
    save(at / "order.json", job)
    for word in ("shape", "paint"):
        if not (at / (word + ".json")).is_file():
            step(word, at, models)
    if a.turn is not None:
        turn(at, a.turn)
    sheet(at, name)
    shape, paint = (json.loads((at / (w + ".json")).read_text(encoding="utf-8")) for w in ("shape", "paint"))
    notes = ["whether it is the thing in the picture: that is a person's yes, no number says it", unseen(sides, level)]
    if not job["sized"]:
        notes.append("its size: nobody named one, the longest side is 1 m")
    if min(shape.get("agree", dict(none=1)).values()) < .8:
        notes.append("its outline differs from the level pictures (" + ", ".join(f"{k} {v:.0%}" for k, v in shape["agree"].items()) + "): look closely, or take another --seed")
    if shape["pieces"] > 1:
        notes.append(f"{shape['pieces']} separate pieces: right for loose parts, wrong if something floats")
    if min(shape["size_m"]) < .08 * max(shape["size_m"]):
        notes.append(f"it is only {min(shape['size_m']) * 100:.0f} cm thick: right for a door or a shield, wrong for a body (then --seed {job['seed'] + 1})")
    save(at / "result.json", dict(tool="galatea make", made=time.strftime("%Y-%m-%d %H:%M"), id=name, verdict="FOR A PERSON", file=str(at / "painted.glb"), shape=shape, paint=paint,
                                  not_looked_at=notes))
    print("FOR A PERSON:", at / "SHEET.jpg")
    print("NOT LOOKED AT:", "; ".join(notes))
    kind = {"creature": "figure", "building": "prop --triangles 30000"}.get(a.kind, "prop")
    print(f"after the yes: galatea.py surface \"{at / 'painted.glb'}\" --fine \"{at}\" --kind {kind} --material <one of the list, or a recipe>")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except places.Missing as e:
        print("MISSING\n" + str(e), file=sys.stderr)
        sys.exit(1)
