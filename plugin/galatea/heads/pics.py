"""pictures from and to disk.  OpenCV's own imread and imwrite fail on Windows, without a word, when a folder's name has a letter like é; Python's files do not"""
from pathlib import Path
import cv2, numpy as np


def imread(path, how=cv2.IMREAD_COLOR):
    im = cv2.imdecode(np.fromfile(str(path), "u1"), how)
    if im is None: raise SystemExit(f"{path} is not a picture that can be read")
    return im


def imwrite(path, im, how=()):
    ok, data = cv2.imencode(Path(path).suffix, im, list(how))
    if not ok: raise SystemExit(f"{path} could not be written")
    Path(path).write_bytes(data.tobytes())
