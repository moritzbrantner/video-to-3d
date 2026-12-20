"""Check nested SAM mask repeatability on the bundled Middlebury motorcycle pair.

Only the two RGB images enter inference. Disparity tests whether the left and
right masks correspond. It supplies neither part identities nor shape accuracy.
"""
import json
from pathlib import Path
import tempfile

import numpy as np

from . import __main__ as detector
from .parts import Segmenter, decode, subdivide


def agreement(left, right, disparity):
    h, w = disparity.shape
    y, x = np.where(np.isfinite(disparity))
    other = np.rint(x - disparity[y, x]).astype(int)
    valid = (other >= 0) & (other < w)
    y, x, other = y[valid], x[valid], other[valid]

    def pixels(node, col):
        return decode(dict(node, height=h, width=w))[y, col]

    a = [pixels(n, x) for n in left]
    b = [pixels(n, other) for n in right]
    pairs = []
    if a and b:
        scores = np.array([[(l & r).sum() / max(1, (l | r).sum()) for r in b] for l in a])
        for i, j in enumerate(scores.argmax(axis=1)):
            if scores[i, j] >= .5 and scores[:, j].argmax() == i:
                pairs.append(dict(left=i, right=int(j), iou=float(scores[i, j]),
                                  both_nested=left[i]["parent"] is not None and right[j]["parent"] is not None))
    return dict(valid_pixels=len(y), counts=[len(left), len(right)], matches=pairs)


def segment(images, root):
    import torch

    frames = []
    for i, rgb in enumerate(images):
        path = root / f"{i}.rgba"
        path.write_bytes(np.pad(rgb, ((0, 0), (0, 0), (0, 1)), constant_values=255).tobytes())
        frames.append(dict(frame_index=i, width=rgb.shape[1], height=rgb.shape[0], rgba_path=str(path)))
    request = dict(protocol=detector.PROTOCOL, vocabulary=["motorcycle"], frames=frames)
    (root / "request.json").write_text(json.dumps(request))
    detector.main(str(root / "request.json"), str(root / "response.json"))
    response = json.loads((root / "response.json").read_text())
    if response["status"] != "available":
        raise RuntimeError(response["reason"])
    segmenter = Segmenter()
    records = []
    with torch.inference_mode():
        for i, rgb in enumerate(images):
            proposals = [o for o in response["observations"] if o["frame_index"] == i and o["mask"]]
            if not proposals:
                raise RuntimeError(f"No motorcycle mask in view {i}")
            parent = max(proposals, key=lambda o: o["detection_confidence"])
            records.append(subdivide(rgb, decode(parent["mask"]), segmenter, depth=2))
    return records


def compare(masks, disparity):
    initial = [[node for node in group if node["parent"] is None] for group in masks]
    return dict(initial=agreement(*initial, disparity), score=agreement(*masks, disparity), masks=masks)


if __name__ == "__main__":
    from skimage.data import stereo_motorcycle

    left, right, disparity = stereo_motorcycle()
    with tempfile.TemporaryDirectory() as directory:
        masks = segment([left, right], Path(directory))
    print(json.dumps(compare(masks, disparity), allow_nan=False))
