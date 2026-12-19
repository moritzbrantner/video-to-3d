# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["Pillow==12.1.0", "numpy==2.4.2"]
# ///
"""Compare Brush renders with the RGB frames omitted from splat optimization."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def measure(images, renders, every):
    if every < 2:
        raise ValueError("expected an evaluation interval of at least two")
    expected = sorted(images.glob("*.png"))[::every]
    if not expected or [p.name for p in expected] != sorted(p.name for p in renders.glob("*.png")):
        raise ValueError("evaluation frame names do not match the requested split")
    errors = []
    for path in expected:
        with Image.open(path) as original, Image.open(renders / path.name) as render:
            if original.size != render.size:
                raise ValueError(f"{path.name} dimensions differ")
            delta = np.asarray(original.convert("RGB"), dtype=float) - np.asarray(render.convert("RGB"), dtype=float)
            errors.append(float(np.mean(delta ** 2)))
    mse = float(np.mean(errors))
    return dict(frames=len(errors), rgb_mse=mse, psnr_db=float(10 * np.log10(255 ** 2 / mse)) if mse else None,
                frame_mse={p.name: err for p, err in zip(expected, errors, strict=True)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path)
    parser.add_argument("renders", type=Path)
    parser.add_argument("--every", type=int, default=8)
    print(json.dumps(measure(**vars(parser.parse_args())), indent=2, allow_nan=False))
