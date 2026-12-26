"""A creature on two legs gets a skeleton, and moves.

    galatea.py rig MODEL.glb [--name NAME]            guesses the 24 joints and draws them on PLAN.jpg; stops there
    galatea.py rig NAME --joints-right                after a look at the plan (and mended joints.json): binds the skin, draws POSES.jpg, writes NAME.glb
    galatea.py rig NAME --move FILE.fbx [--as WORD] [--loop] [--action NAME] [--travel]     lays a movement of your own on it (fbx, bvh, glb)

MODEL is one piece, stands on the ground and looks to the front, as `make` and `surface` write it; best is the light model that `surface` made.
What comes out, in galatea-out/rig/NAME:
    joints.json     the places of the joints in metres; this file is there to be corrected. "ways" in it says how the cloth goes along
    PLAN.jpg        the joints on the model from four sides
    POSES.jpg       which joint holds what, three hard poses, and the steps of every movement: this is what a person looks at
    walk.gif ...    every movement as a small film that repeats
    NAME.glb        the model with its skeleton and the movements `wait` and `walk`, both made to repeat; mesh and pictures stay as they were
Your movement files are read, never copied anywhere but into the finished model. Whether you may give them on is a matter of their licence.
"""
import argparse
import json
import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import places


def save(p, x):
    p.write_text(json.dumps(x, indent=1), encoding="utf-8")


def plan(o):
    import bones
    import draw
    f = Path(o.what).resolve()
    if not f.is_file():
        raise bones.Unfit(f"there is no file {f}")
    name = o.name or re.sub(r"[^\w-]+", "-", f.stem if f.stem not in ("painted", "model") else f.parent.name)
    m = bones.model(f)
    W = places.out("rig") / name
    if (W / "joints.json").exists() and not o.again:
        raise bones.Unfit(f"{W} is there already. Another --name, or --again to begin anew (the corrected joints are then lost)")
    W.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(f, W / "model.glb")
    J = bones.guess(m["P"])
    save(W / "joints.json", dict(joints=J, ways=dict(limb=.062, skirt=.5, bare=None)))
    draw.plan(m["P"], m["F"], m["C"], {k: v for k, v in J.items()}).save(W / "PLAN.jpg", quality=90)
    print(f"height {m['P'][:, 1].max():.2f} m, {len(m['F'])} triangles\nPLAN     {W / 'PLAN.jpg'}\nJOINTS   {W / 'joints.json'}")
    print("The places are a guess from the outline. Look at the plan, correct joints.json, then: galatea.py rig", name, "--joints-right")
    return 0


def bound(W):
    import bind
    import bones
    m = bones.model(W / "model.glb")
    j = json.loads((W / "joints.json").read_text(encoding="utf-8-sig"))
    J = bones.sound(j["joints"], m["P"][:, 1].max())
    return m, J, bind.weights(m["P"], m["F"], m["C"], J, j.get("ways"))


def finish(W, m, J, w, moves):
    """moves: {name: (movement, loop, travel)} -> POSES.jpg, NAME.glb, result.json"""
    import draw
    import moves as mv
    import numpy as np
    import write
    P, F, C = m["P"], m["F"], m["C"]
    H = P[:, 1].max()
    colour = np.random.default_rng(4).integers(60, 255, (24, 3)).astype(float)
    held = (colour[w[0]] * w[1][..., None]).sum(1)
    v = lambda Q, yaw, title, tint=None: draw.view(Q, F, C, 560, yaw, title, 470, span=1.22 * H, tint=tint)
    L = [v(P, 0, "which joint holds what", held), v(P, 90, "from its left", held)]
    facts = dict(height=round(float(H), 3), triangles=len(F), joints=24, poses={}, movements={})
    for k in mv.POSES:
        R, X = mv.pose(k, J)
        t, n = mv.torn(P, F, w, R, X, J)
        facts["poses"][k] = dict(edges_torn=len(t), of=n)
        Q = mv.skin(P, w, R, X, J)
        Q = Q - [0, Q[:, 1].min(), 0]
        L += [v(Q, 35, f"{k}: {len(t)} of {n} edges torn"), v(Q, 100, k)]
    clips = {}
    for name, (move, loop, travel) in moves.items():
        R, X = mv.lay(move, J)
        X = mv.stand(P, w, R, X, J)
        go = X[:, :1] * [1, 0, 1] - X[:1, :1] * [1, 0, 1]
        if not travel:  # it moves on the spot; the way itself stands in result.json for the game
            X = X - go
        clips[name] = (R, X, loop)
        facts["movements"][name] = dict(pictures=len(R), a_second=mv.FPS, repeats=loop, ahead_m=round(float(go[-1, 0, 2]), 3), pace_m_a_second=round(mv.pace(X, loop), 3), way=None if travel else [[round(float(a), 3) for a in q[0, [0, 2]]] for q in go])
        film = []  # the movement as a small film that repeats: a person sees a walk only when it moves
        for t in range(0, len(R), 2):
            Q = mv.skin(P, w, R[t], X[t], J)
            film.append(draw.view(Q - [X[t, 0, 0], 0, X[t, 0, 2]], F, C, 640, 35, name, 520, span=1.22 * H, N=520000))
        film[0].save(W / f"{name}.gif", save_all=True, append_images=film[1:], duration=round(2000 / mv.FPS), loop=0)
        for t in np.linspace(0, len(R) - 1, 8).round().astype(int):
            Q = mv.skin(P, w, R[t], X[t], J)
            L.append(v(Q - [X[t, 0, 0], 0, X[t, 0, 2]], 55, f"{name}, picture {t}"))
    write.glb(m, w, J, clips, W / f"{W.name}.glb", mv.FPS)
    draw.row(L, 8).save(W / "POSES.jpg", quality=88)
    save(W / "result.json", facts)
    for k, q in facts["poses"].items():
        print(f"pose     {k}: {q['edges_torn']} of {q['of']} edges drawn out to more than three times")
    for k, q in facts["movements"].items():
        if not moves[k][2] and abs(q["pace_m_a_second"]) > .1:
            print(f"pace     {k}: move the model ahead {q['pace_m_a_second']:.2f} m a second in the game, or its feet slide")
    print("FILMS    " + ", ".join(str(W / f"{k}.gif") for k in clips))
    print(f"POSES    {W / 'POSES.jpg'}\nMODEL    {W / (W.name + '.glb')}   movements: {', '.join(clips)}")
    print("The numbers find torn skin, not a wrong look: a person looks at POSES.jpg before the model is used.")


def main(argv):
    q = argparse.ArgumentParser(prog="galatea.py rig", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    q.add_argument("what")
    q.add_argument("--name")
    q.add_argument("--again", action="store_true")
    q.add_argument("--joints-right", action="store_true")
    q.add_argument("--move")
    q.add_argument("--as", dest="word")
    q.add_argument("--action")
    q.add_argument("--loop", action="store_true")
    q.add_argument("--travel", action="store_true")
    o = q.parse_args(argv)
    import bones
    try:
        if o.name and not re.fullmatch(r"[\w-]{1,60}", o.name):
            raise bones.Unfit("a name has letters, numbers, - and _ only")
        if not (o.joints_right or o.move):
            return plan(o)
        import clips
        import moves as mv
        import numpy as np
        W = places.out("rig") / o.what
        if not (W / "joints.json").is_file():
            raise bones.Unfit(f"there is no rig called {o.what} in {W.parent}")
        kept = W / "moves"
        if o.move:
            if not (W / f"{W.name}.glb").exists():
                raise bones.Unfit("first the skeleton: look at PLAN.jpg, then --joints-right")
            word = o.word or re.sub(r"[^\w-]+", "-", Path(o.move).stem)
            if not re.fullmatch(r"[\w-]{1,60}", word):
                raise bones.Unfit("--as takes letters, numbers, - and _ only")
            if not Path(o.move).is_file():
                raise bones.Unfit(f"there is no file {o.move}")
            got = clips.read(Path(o.move).resolve(), W, o.action)
            kept.mkdir(exist_ok=True)
            np.savez(kept / f"{word}.npz", turns=got["turns"], hips=got["hips"], loop=o.loop, travel=o.travel, points=np.array([got["heads"][k] for k in bones.POINTS]))
        m, J, w = bound(W)
        todo = {k: (f(), True, False) for k, f in mv.OWN.items()}
        for f in sorted(kept.glob("*.npz")):
            z = np.load(f)
            todo[f.stem] = (dict(heads=dict(zip(bones.POINTS, z["points"])), turns=z["turns"], hips=z["hips"]), bool(z["loop"]), bool(z["travel"]))
        finish(W, m, J, w, todo)
        return 0
    except bones.Unfit as e:
        print("STOP: " + str(e), file=sys.stderr)
        return 1


if __name__ == "__main__":
    for s_ in (sys.stdout, sys.stderr):
        if s_ and not s_.isatty():
            s_.reconfigure(encoding="utf-8")
    sys.exit(main(sys.argv[1:]))
