"""Pictures of the back and the two sides, when the user has them: TRELLIS.2 then looks at each picture for the part of the thing that it shows.

The model itself takes one picture.  At every step it is asked once for each picture, and the answers are mixed by place: near the front the front picture
counts most, near the back the back's.  Its space has z up, and the front picture looks at it from -y; `left` is what lies on the left in the front picture.
"""
WAY = dict(front=(0, -1), back=(0, 1), left=(-1, 0), right=(1, 0))  # x, y


def shares(torch, at, names, sharp):
    """how much each picture counts at the places `at` (n x 2, each side of the thing at -1 or 1) -> n x pictures, every row adds up to one"""
    way = torch.tensor([WAY[n] for n in names], dtype=torch.float32, device=at.device)
    return torch.softmax(at.float() @ way.T * sharp, 1)


def places_of(torch, x):
    if hasattr(x, "coords"):  # the cells the thing fills: measured from its own middle
        c = x.coords[:, 1:3].float()
        low, high = c.amin(0), c.amax(0)
        return (2 * c - low - high) / (high - low).clamp(min=1)
    a, b = (torch.linspace(-1, 1, n, device=x.device) for n in x.shape[2:4])  # the whole box, while nothing is known yet
    return torch.stack(torch.meshgrid(a, b, indexing="ij"), -1).view(-1, 2)


def look(torch, p, sampler, pictures, sharp):
    """p: a pipeline; sampler: the class whose `_inference_model` asks the network; pictures: {"back": image, ...} without the front"""
    names = ["front", *pictures]
    seen, read, ask = {}, p.get_cond, sampler._inference_model
    ready = [p.preprocess_image(im) for im in pictures.values()]

    def get_cond(image, resolution, *a, **k):
        got = read(image, resolution, *a, **k)
        seen[got["cond"].shape[1]] = [read([im], resolution)["cond"].cpu() for im in ready]
        return got

    def asked(self, model, x, t, cond=None, **k):
        others = seen.get(cond.shape[1]) if cond is not None else None
        if others is None or not cond.any():  # "without a picture" is the same question for all
            return ask(self, model, x, t, cond, **k)
        part = shares(torch, places_of(torch, x), names, sharp)
        total, last = 0, None
        for i, c in enumerate([cond, *others]):
            last = ask(self, model, x, t, c.to(cond), **k)
            if hasattr(last, "feats"):
                total = total + last.feats * part[:, i:i + 1].to(last.feats)
            else:
                total = total + last * part[:, i].view(1, 1, *last.shape[2:4], 1).to(last)
        return last.replace(feats=total) if hasattr(last, "feats") else total

    p.get_cond, sampler._inference_model = get_cond, asked
