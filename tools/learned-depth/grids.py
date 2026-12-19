"""Convert provider camera-to-world poses and z-depth to frame-bound Rust inputs."""
from __future__ import annotations

import json
from pathlib import Path


def select_frames(frames, limit):
    if len(frames) < 3 or not 3 <= limit <= 36:
        raise ValueError("learned reconstruction requires at least three frames and a 3–36 view limit")
    count = min(limit, len(frames))
    return [frames[round(i * (len(frames) - 1) / (count - 1))] for i in range(count)]


def model_size(width, height):
    # Both providers use 14-pixel patches. Keep the token count inside the
    # measured 36x27 grid, including for square and portrait video.
    import math
    scale = min(36 / max(width, height), math.sqrt(36 * 27 / (width * height)))
    return tuple(14 * max(1, math.floor(side * scale + 1e-9)) for side in (width, height))


def write_grids(output: Path, records, model, revision, predictions, stride):
    import numpy as np
    views = []
    for record, (pose, intrinsic, depth, mask) in zip(records, predictions, strict=True):
        w, h = record["width"], record["height"]
        rows, cols = depth.shape
        # Grid pixel centers address the original decoded image, including a
        # partial last cell. Never interpolate invalid depths across silhouettes.
        y = ((np.arange(0, h, stride) + .5) * rows / h).astype(int)
        x = ((np.arange(0, w, stride) + .5) * cols / w).astype(int)
        samples = np.where(mask & np.isfinite(depth) & (depth > 0), depth, 0)[np.ix_(y, x)]
        views.append(dict(frame=record["frame_index"], content_hash=record["content_hash"],
                          width=w, height=h, focal_pixels=float(intrinsic[0, 0]) * w / cols,
                          orientation=pose[:3, :3].reshape(-1).tolist(), center=pose[:3, 3].tolist(),
                          depth=samples.reshape(-1).tolist()))
    output.write_text(json.dumps(dict(version=1, model=model, revision=revision, stride=stride, views=views),
                                 separators=(",", ":"), allow_nan=False))
