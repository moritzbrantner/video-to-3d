# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["pycolmap==4.2.1"]
# ///
"""Expose the exact camera coordinates used to train Brush."""
import json
from pathlib import Path
import sys

import pycolmap

model = pycolmap.Reconstruction(Path(sys.argv[1]) / 'sparse/0')
print(json.dumps([
    dict(frame=int(Path(image.name).stem), eye=image.projection_center().tolist(),
         rotation=image.cam_from_world().rotation.matrix().tolist())
    for image in sorted(model.images.values(), key=lambda i: i.name)
]))
