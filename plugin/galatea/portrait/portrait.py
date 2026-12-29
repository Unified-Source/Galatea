"""a finished head and its three portraits -> a portrait with hair. The head keeps its own form and edges; the face of a TRELLIS.2 sculpt gives it cheeks, folds and bags, the portrait gives it skin; brows, beard and hair grow as single strands.

    galatea.py portrait NAME [--hair STYLE]          about 10 minutes; an NVIDIA card for the sculpt, the rest without
    galatea.py portrait NAME --no-sculpt             no card needed: the face stays as the head's step made it, only the soft forms of the sculpt are missing
    galatea.py portrait NAME --from STEP [--to STEP] again from one step on, after a setting was changed

NAME is a head that `head NAME --approved` has finished. RESULT is <results>/heads/NAME/portrait. Settings: "hair", "brows", "beard_hairs" and "portrait" in the head's character.json.
Steps: pictures sculpt build tone maps scene lights sheet. "lights" shows the head in five kinds of light (LIGHTS.jpg): what is right only in soft light is not right. The maps for skin, eyes and hair lie in RESULT/maps; maps.json says what each one holds.
"""
import json
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "make"), str(HERE.parent / "heads")]
import places

STEPS = "pictures sculpt build tone maps scene lights sheet".split()
NEEDS_GB = 18  # 16.9 measured
VIEWS = "front,half,side,back"
LIGHTS = {"": "soft studio light", "side": "hard light from the side", "evening": "evening sun", "overcast": "overcast sky", "behind": "light from behind"}  # scene_bl.py has their lamps


class Stop(RuntimeError):
    """the run ends here; the text is for the person"""


def run(at, name, job, env, waits=""):
    t, log = time.time(), at / "log" / (name + ".txt")
    log.parent.mkdir(parents=True, exist_ok=True)
    if waits:
        print(f"{name:9s} takes {waits}", flush=True)
    with log.open("w", encoding="utf-8") as out:
        code = subprocess.run(job, env=env, stdout=out, stderr=subprocess.STDOUT, cwd=at, **places.GENTLE).returncode
    said = [x.strip() for x in log.read_text(encoding="utf-8", errors="replace").splitlines() if x.strip()]
    if code:
        why = next((x for x in reversed(said) if re.match(r"[\w.]*(Error|Exception|Refused)\b", x)), said[-1] if said else "no word")
        if "out of memory" in why.lower():
            why = "the card ran out of memory. Close other programs that use it and run the same words again"
        raise Stop(f"The step '{name}' did not finish: {why[:400]}\nWhole log: {log}")
    for x in said:
        if x.startswith("NOTE "):
            print("note:", x[5:])
    print(f"{name:9s} {time.time() - t:5.0f} s", flush=True)
    return said


def sculpt(at, seed):
    import make
    models = places.models_ready()
    index, name, free = make.card()
    if free < NEEDS_GB:
        raise places.Missing(f"The card with the most room, {name}, has {free:.0f} GB free; the sculpt needs about {NEEDS_GB}. Close the programs that use the card, or go without: --no-sculpt")
    for i, fine in enumerate((1536, 1024)):  # how much memory a sculpt takes hangs on how much hair it makes. The head takes only folds and cheeks from it, forms of 5 mm and more, and those the coarser setting has too
        (at / "order.json").write_text(json.dumps(dict(seed=seed, asked=seed, fine=fine)), encoding="utf-8")
        try:
            return run(at, "sculpt", places.script(HERE / "card.py", at, models, kind="models"), make.engine_env(index), "4 to 10 minutes on an RTX 3090")
        except Stop as e:
            if "ran out of memory" not in str(e) or fine == 1024:
                raise
            print("sculpt    too large for the card at its finest setting; once more a step coarser", flush=True)


def sheet(H, at):
    """every portrait beside its render, and the back that no portrait shows"""
    from PIL import Image, ImageDraw, ImageFont
    n, m, facts = 720, 822, json.loads((at / "facts.json").read_text(encoding="utf-8"))
    page = Image.new("RGB", (n * 4, m * 2 + 60), (28, 30, 34))
    cell = lambda p: Image.open(p).convert("RGB")
    for i, v in enumerate(VIEWS.split(",")):
        if v != "back":
            a = Image.open(at / f"seen-{v}.png").convert("RGB").crop((300, 330, 1500, 1700))
            page.paste(a.resize((n, m), Image.Resampling.LANCZOS), (i * n, 0))
        b = cell(at / f"{v}.png")
        page.paste(b.resize((n, m), Image.Resampling.LANCZOS), (i * n, m))
    d = ImageDraw.Draw(page)
    f = lambda s: ImageFont.load_default(size=s)
    for i, x in enumerate(["no picture shows the back:", "it is worked out from the sides", "", f"hair {facts.get('hair', 0):,}", f"brows {facts['brows']:,}", *([f"beard {facts['beard']:,}"] if "beard" in facts else []), f"style {facts['style']}", f"sculpt {facts['triangles']:,} triangles"]):
        d.text((3 * n + 40, 60 + 58 * i), x, font=f(38), fill="white")
    d.text((20, 2 * m + 10), f"{H.name}: above the portraits, below the model from the same places", font=f(34), fill="white")
    page.save(at / "SHEET.jpg", quality=92)


def lights(H, at):
    """the portrait, and the head in all lights"""
    from PIL import Image, ImageDraw, ImageFont
    w, h, bar = 600, 800, 48
    page = Image.new("RGB", (w * 3, (h + bar) * 2), (28, 30, 34))
    d = ImageDraw.Draw(page)
    for i, (kind, said) in enumerate([(None, "the portrait"), *LIGHTS.items()]):
        im = Image.open(at / ("seen-front.png" if kind is None else f"front{'-' + kind if kind else ''}.png")).convert("RGB")
        if kind is None:
            im = im.crop((300, 330, 1500, 1700))
        s = im.width / 1200
        x, y = i % 3 * w, i // 3 * (h + bar)
        page.paste(im.crop([round(s * k) for k in (110, 60, 1090, 1367)]).resize((w, h), Image.Resampling.LANCZOS), (x, y + bar))
        d.text((x + 14, y + 8), said, font=ImageFont.load_default(size=26), fill="white")
    page.save(at / "LIGHTS.jpg", quality=92)


def portrait(name, style=None, no_sculpt=False, first=None, last=None, seed=1):
    import head
    H = head.folder(name)
    if not (H / "skin.png").exists() or not (H / "hairs.npz").exists():
        raise Stop(f"There is no finished head '{name}' yet. A portrait is built on one: galatea.py head {name} front half side, and after a person's yes galatea.py head {name} --approved")
    for s in (first, last):
        if s and s not in STEPS:
            raise Stop(f"There is no step '{s}'. The steps are: {' '.join(STEPS)}")
    at = H / "portrait"
    at.mkdir(exist_ok=True)
    who = json.loads((H / "character.json").read_text(encoding="utf-8"))
    if style:
        who["hair"] = dict(who.get("hair", {}), style=style)
        (H / "character.json").write_text(json.dumps(who, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    sys.path.insert(0, str(HERE.parent / "groom"))
    do = STEPS[STEPS.index(first or STEPS[0]):STEPS.index(last or STEPS[-1]) + 1]
    env, t0 = places.quiet_env(HEAD=H), time.time()
    if no_sculpt:
        (at / "raw.npz").unlink(missing_ok=True)
        do = [s for s in do if s != "sculpt"]
    if "pictures" in do:
        run(at, "pictures", places.script(HERE / "pictures.py", H), env)
    if "sculpt" in do:
        if (at / "raw.npz").exists() and not first and json.loads((at / "order.json").read_text()).get("asked", 1) == seed:
            print("sculpt    is there already; --from sculpt makes it anew")
        else:
            sculpt(at, seed)
    if "build" in do:
        if not no_sculpt and not (at / "raw.npz").exists():
            print("note: there is no sculpt of this face, so its cheeks and folds stay as the head's lines alone give them. --from sculpt makes one", flush=True)
        run(at, "build", places.script(HERE / "build.py"), env, "about 1 minute")
    if "tone" in do:  # a small first picture against the portrait, for the skin's colour in this light
        run(at, "plain", places.script(HERE / "maps.py"), env)
        run(at, "look", places.in_blender(HERE / "scene_bl.py", H, at, "front", 6, 4, .2, "shade", threads=4), places.quiet_env())
        run(at, "tone", places.script(HERE / "match.py"), env)
    if "maps" in do:
        run(at, "maps", places.script(HERE / "maps.py"), env)
    if "scene" in do:
        run(at, "scene", places.in_blender(HERE / "scene_bl.py", H, at, VIEWS, 48, 4, 1, "blend", "abc", threads=4), places.quiet_env(), "2 to 5 minutes")
    if "lights" in do:
        run(at, "lights", places.in_blender(HERE / "scene_bl.py", H, at, "front", 48, 4, .6, "light=" + ",".join(k for k in LIGHTS if k), "only", threads=4), places.quiet_env(), "2 to 5 minutes")
    if "sheet" in do:
        sheet(H, at)
        said = "FOR A PERSON Compare each portrait with the model under it: the hairline, the brows, the eyes, the form of the hair. Then look at the back"
        if all((at / f"front-{k}.png").exists() for k in LIGHTS if k):
            lights(H, at)
            said += ", and at LIGHTS.jpg: skin like wax, dead eyes or a hard edge show in hard light first"
        print(f"done in {(time.time() - t0) / 60:.1f} minutes: {at / 'SHEET.jpg'}\n{said}.")
    return at


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser(prog="galatea.py portrait", description=__doc__.split("\n")[0])
    p.add_argument("name")
    p.add_argument("--hair", metavar="STYLE", help="swept, short, loose, curls")
    p.add_argument("--no-sculpt", action="store_true", help="without a card: the head as it is")
    p.add_argument("--seed", type=int, default=1, help="another reading of the pictures by the sculptor")
    p.add_argument("--from", dest="first", metavar="STEP")
    p.add_argument("--to", dest="last", metavar="STEP")
    a = p.parse_args(argv)
    try:
        portrait(a.name, a.hair, a.no_sculpt, a.first, a.last, a.seed)
    except (Stop, places.Missing) as e:
        print("STOPPED\n" + str(e), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
