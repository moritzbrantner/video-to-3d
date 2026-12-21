"""Convert provider camera-to-world poses and z-depth to frame-bound Rust inputs."""
from __future__ import annotations

import json
from pathlib import Path


def select_frames(frames, limit):
    if len(frames) < 3 or not 3 <= limit <= 36:
        raise ValueError("learned reconstruction requires at least three frames and a 3–36 view limit")
    count = min(limit, len(frames))
    return [frames[round(i * (len(frames) - 1) / (count - 1))] for i in range(count)]


def prediction_windows(frames, limit, windowed):
    """Cover the sequence with evenly spaced windows, sharing at least 1/5 of each."""
    single = select_frames(frames, limit)
    if not windowed or len(frames) <= limit:
        return [single]
    if len(frames) > 120 or limit < 12:
        raise ValueError("windowed inference requires at most 120 frames and a 12–36 view limit")
    step = limit * 4 // 5
    span = len(frames) - limit
    gaps = (span + step - 1) // step
    starts = [round(i * span / gaps) for i in range(gaps + 1)]
    return [frames[start:start + limit] for start in starts]


def model_size(width, height):
    # Both providers use 14-pixel patches. Keep the token count inside the
    # measured 36x27 grid, including for square and portrait video.
    import math
    scale = min(36 / max(width, height), math.sqrt(36 * 27 / (width * height)))
    return tuple(14 * max(1, math.floor(side * scale + 1e-9)) for side in (width, height))


def normalized_confidence(confidence):
    """Map the 1 + exp(x) confidence heads of MapAnything and DA3 onto [0, 1)."""
    import numpy as np
    with np.errstate(divide="ignore", invalid="ignore"):
        unit = 1 - 1 / np.asarray(confidence, dtype=float)
    return np.clip(np.nan_to_num(unit, nan=0., posinf=0., neginf=0.), 0., 1.)


def sampled_grids(records, predictions, stride):
    import numpy as np
    views = []
    for record, (pose, intrinsic, depth, mask, confidence) in zip(records, predictions, strict=True):
        w, h = record["width"], record["height"]
        rows, cols = depth.shape
        # Grid pixel centers address the original decoded image, including a
        # partial last cell. Never interpolate invalid depths across silhouettes.
        y = ((np.arange(0, h, stride) + .5) * rows / h).astype(int)
        x = ((np.arange(0, w, stride) + .5) * cols / w).astype(int)
        valid = mask & np.isfinite(depth) & (depth > 0)
        samples = np.where(valid, depth, 0)[np.ix_(y, x)]
        view = dict(frame=record["frame_index"], content_hash=record["content_hash"],
                    width=w, height=h, focal_pixels=float(intrinsic[0, 0]) * w / cols,
                    orientation=pose[:3, :3].reshape(-1).tolist(), center=pose[:3, 3].tolist(),
                    depth=samples.reshape(-1).tolist())
        if confidence is not None:
            # The model's per-sample confidence travels with the depth it scores.
            unit = np.where(valid, normalized_confidence(confidence), 0)[np.ix_(y, x)]
            view["confidence"] = unit.reshape(-1).tolist()
        views.append(view)
    return views


def write_predictions(output: Path, model, revision, stride, windows):
    data = dict(version=1, model=model, revision=revision, stride=stride, views=windows[0])
    if len(windows) > 1:
        data.update(version=2, window_sizes=[len(w) for w in windows],
                    views=[view for window in windows for view in window])
    output.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False))
