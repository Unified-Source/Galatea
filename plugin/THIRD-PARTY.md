# What others made

Galatea's own code, texts, materials and pore and strand pictures are under the [MIT licence](LICENSE). Everything below was made by others and keeps its own
licence. The licence column says what the file in the last column says, read from the copy this release was built and tested with. This is a record, not legal advice.

## In this repository

| What | Used for | From | Licence | Read in |
|---|---|---|---|---|
| MakeHuman base mesh and shape targets, as `plugin/galatea/heads/net.npz` (points, faces and 181 shapes, stored anew) and `uv0.npz` (its own unwrap) and `orbit.npz` (how deep the skin round its eyes lies, calculated by `orbit.py --learn`) | the net every head starts from | MPFB 2.0.17 for Blender, [makehumancommunity](https://github.com/makehumancommunity) | CC0 1.0 | the head of `data/3dobjs/base.obj`; MPFB's `LICENSE.md` for the targets |
| `surface/swatches/leather.png`, `wool.png` | a fine grain for blank leather and cloth | displacement maps of [Leather030](https://ambientcg.com/a/Leather030) and [Fabric031](https://ambientcg.com/a/Fabric031), ambientCG; cut and made grey by `tools/make_swatches.py` | CC0 1.0 | ambientCG's licence page |
| `make/naf.py`: the layout of the network NAF, "Neighborhood Attention Filtering" | sharpens Pixal3D's picture features | valeoai/NAF, its authors, [github.com/valeoai/NAF](https://github.com/valeoai/NAF). **Changed by us:** rebuilt in plain PyTorch, the attention written anew, the training parts left out | Apache 2.0, whole text in [licenses/Apache-2.0.txt](licenses/Apache-2.0.txt) | the repository's `LICENSE`; it names no owner and has no `NOTICE` |
| `docs/showcase`: the pictures of the cartographer and the textile artist | the two sample people; both are invented | made for this project with OpenAI's image generator (Codex) | OpenAI's terms give the output to the person who made it; released here under MIT with the rest | OpenAI's Terms of Use of 1 January 2026 |
| `docs/showcase`: the pictures of the chest, the bakery and the tortoise; those of the lighthouse keeper, the botanist, the navigator and the clockmaker, and `lights.jpg` and `maps.jpg`, which show them again | the samples for `make` and for `portrait`; the four people are invented | made for this project on our own computer: the first picture of each with FLUX.2 klein 4B by Black Forest Labs, the other sides with Qwen-Image 2.1 by Alibaba's Qwen team | klein: Apache 2.0. Qwen-Image 2.1: Qwen Research License Agreement of 20 September 2026, which allows the model for research and evaluation, not for commercial use, and says nothing about pictures made with it. Neither model comes with Galatea or is needed for it; bring your pictures from any tool | the models' own pages |

`surface/swatches/metal.png` is computed by the same tool.

## Fetched on your computer, for heads and surfaces

You install the first two yourself. `setup` fetches the others from pypi.org, after your yes, in the versions named in `plugin/galatea/setup`.

| What | Used for | Tested version | Licence | Read in |
|---|---|---|---|---|
| Blender | sculpting pictures, baking, export; run as a separate program | 4.5.17 | GNU GPL 3 or later for the program; its libraries under their own | `license/license.md` in its folder |
| Godot (optional) | `look` and the skin material; run as a separate program | 4.7.2 | MIT | the engine's licence text |
| numpy | all calculation | 2.4.3 | BSD 3-Clause, with parts under 0BSD, MIT, Zlib and CC0 | the package's `METADATA` and `licenses/` |
| scipy | all calculation | 1.17.1 | BSD 3-Clause; its bundled libraries are listed in the same file | `LICENSE.txt` in the package |
| opencv-python-headless | reading the portraits; its own bundled face finder finds the eyes | 4.13.0.92 | Apache 2.0; bundled FFmpeg under LGPL 2.1 | `LICENSE.txt`, `LICENSE-3RD-PARTY.txt` in the package |
| Pillow | pictures | 12.1.1 | MIT-CMU | `licenses/LICENSE` in the package |
| pymeshlab (optional) | even triangles, only for `surface --kind figure`; run as a separate program | 2025.7.post1 | GNU GPL 3 | `METADATA` and `LICENSE` in the package |

**No AI model and no weights are used for heads and surfaces.** Only `portrait` can take one: the sculpt that gives a face its soft forms comes from the models of `make`, and `--no-sculpt` goes without. The portraits you bring come under the terms of the camera, person or tool they are from.

## Fetched on your computer, only for `make` and the sculpt of `portrait`

`setup models` lists all of it with sizes, asks, and checks every file against the checksum in `plugin/galatea/setup/models.tsv`. Galatea ships none of it
and points to one fixed version of each.

### Models

| What | Used for | From, revision | Licence | Read in |
|---|---|---|---|---|
| Pixal3D | the shape, seen through the picture | [TencentARC/Pixal3D](https://huggingface.co/TencentARC/Pixal3D) at `b0cb2e1b794cab9aa0ac38a95d794a4d9337437f` | MIT, Copyright (c) 2026 Tencent. Its `NOTICE` names parts of others: DINOv2 (Apache 2.0), TRELLIS.2, Direct3D-S2 and MoGe's code (MIT) | `LICENSE` and `NOTICE` in the model folder |
| Pixal3D for several pictures, `pixal3d_multiview_int8_convrot.safetensors` | the form of props and buildings, from four views | [Comfy-Org/Pixal3D](https://huggingface.co/Comfy-Org/Pixal3D) at `18e1dedea2294d98e81a74897e6e760fb268ac07`: Tencent ARC's own networks, packed smaller by Comfy-Org | MIT | the header of that page's model card; Tencent's `LICENSE` and `NOTICE` as above |
| TRELLIS.2-4B | a creature's first shape; the fine edges of props and buildings; the colours; the soft forms of a face in `portrait` | [microsoft/TRELLIS.2-4B](https://huggingface.co/microsoft/TRELLIS.2-4B) at `af44b45f2e35a493886929c6d786e563ec68364d` | MIT | the model card ("released under the MIT License"); there is no licence file in the folder |
| TRELLIS-image-large | one decoder that both use | [microsoft/TRELLIS-image-large](https://huggingface.co/microsoft/TRELLIS-image-large) at `25e0d31ffbebe4b5a97464dd851910efc3002d96` | MIT | the header of the model card; there is no licence file in the folder |
| NAF, the weights `naf_release.pth` | sharpens Pixal3D's picture features; optional. **This release neither fetches nor loads them**; without them fine edges come out a little softer | [the authors' own release page](https://github.com/valeoai/NAF/releases) | **the licence of the weights is not stated by the authors**; their code is under Apache 2.0 | the repository's README and release page |
| DINOv3 ViT-L/16 | reads the picture for both | [facebook/dinov3-vitl16-pretrain-lvd1689m](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m) | **DINOv3 License, Meta's own terms** of 19 August 2025. Not an open-source licence: it allows commercial use and forbids some uses, military ones among them | `LICENSE.md` in the model folder |

**You fetch DINOv3 yourself**, from Meta's page, after accepting Meta's terms there. `setup models` tells you how and does not point to any copy.

### Code

| What | Used for | From, version | Licence | Read in |
|---|---|---|---|---|
| The TRELLIS.2 code with Pixal3D's part | runs the models | [visualbruno/ComfyUI-Trellis2](https://github.com/visualbruno/ComfyUI-Trellis2) at `4c117c323351b9cfbd6fcaa7e9027da10a9b8011`, the folder `trellis2` only | MIT, Copyright (c) Microsoft Corporation | `LICENSE` there |
| CuMesh | mesh work on the card; holds [xatlas](https://github.com/jpcy/xatlas) (MIT) and [cubvh](https://github.com/ashawkey/cubvh) (MIT) | the wheel in the same repository, 0.0.1 | MIT, Copyright (c) 2025 Jianfeng Xiang | `LICENSE` in the wheel; the two inner ones by their names, their texts are not in the wheel |
| FlexGEMM | sparse calculation on the card | the wheel in the same repository, 1.0.0 | MIT, Copyright (c) 2025 Jianfeng Xiang | `LICENSE` in the wheel |
| O-Voxel | the models' grid format | the wheel in the same repository, 0.0.1 | part of [microsoft/TRELLIS.2](https://github.com/microsoft/TRELLIS.2), MIT; **the wheel itself holds no licence text** | the TRELLIS.2 licence |
| PyTorch, torchvision | all calculation on the card | 2.10.0+cu128, 0.25.0+cu128 from download.pytorch.org | BSD 3-Clause; the package brings NVIDIA's CUDA, cuDNN and related libraries, which stay under NVIDIA's own terms | `LICENSE` and `NOTICE` in the package |
| transformers, tokenizers, safetensors, huggingface_hub, hf-xet | load the picture reader | 5.23.0, 0.23.3, 0.8.0, 2.4.0, 1.8.0 | Apache 2.0 | `licenses/LICENSE` in the packages; tokenizers names it in its `METADATA` only |
| trimesh | writes the GLB | 5.2.5 | MIT | `licenses/LICENSE.md` |
| triton-windows | builds small programs for the card; brings the Tiny C Compiler as a program of its own | 3.9.0.post30 | MIT; the Tiny C Compiler GNU LGPL 2.1, by its own project page, no text in the package | `licenses/LICENSE` |
| numpy, scipy, opencv-python-headless, Pillow | as above | 2.4.6, 1.17.1, 5.1.0.95, 13.0.0 | as above | as above |
| tqdm | progress lines | 4.70.1 | MPL 2.0 and MIT | `licenses/LICENCE` |

pip brings these along for the packages above, each under the licence its own `METADATA` or licence file names: annotated-doc, annotated-types, anyio, filelock,
h11, markdown-it-py, mdurl, pydantic, pydantic-core, PyYAML, rich, truststore, typer, typing-inspection (MIT); click, colorama, fsspec, httpcore2, httpx2, idna,
Jinja2, MarkupSafe, mpmath, networkx, Pygments, sympy (BSD); shellingham (ISC); packaging (Apache 2.0 or BSD); regex (Apache 2.0 and CNRI-Python);
typing-extensions (PSF 2.0).

### Not used, on purpose

The code above names some packages that are not free to use, or that Galatea does not want to ask for. None of them is installed, and
`plugin/galatea/make/stand_ins.py` makes sure that none can be loaded by accident:

| What | Why not | Instead |
|---|---|---|
| nvdiffrast, nvdiffrec | NVIDIA's licence allows research and evaluation only | a small rasteriser of our own |
| RMBG-2.0 | its weights are for non-commercial use | your picture has a plain background; plain arithmetic cuts the thing out |
| MoGe-2 | its weights are CC BY-NC-SA 4.0, non-commercial | the camera is fitted by the outline |
| MeshLib | its licence is non-commercial | our own mesh steps |
| plyfile (GPL 3), easydict (LGPL 3), zstandard | only named, never needed | stand-ins without function, or five lines of our own |
| ComfyUI (GPL 3) | the models run without it | `make/engine.py` |
