# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["pycolmap==4.2.1"]
# ///
"""Isolate one selected COLMAP reconstruction for a local appearance experiment."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import pycolmap


def prepare(work, destination, frame):
    model_path = (work / (work / "selected-model.txt").read_text().strip()).resolve()
    if not model_path.is_relative_to(work.resolve()):
        raise ValueError("selected model must be in the local workspace")
    model = pycolmap.Reconstruction(model_path)
    images = sorted(model.images.values(), key=lambda image: image.name)
    if len(images) < 3 or not model.num_points3D():
        raise ValueError("expected a registered COLMAP scene")
    for image in images:
        if (not image.name.endswith(".png") or not Path(image.name).stem.isdecimal()
                or Path(image.name).name != image.name
                or not (work / "images" / image.name).resolve().is_relative_to((work / "images").resolve())):
            raise ValueError("expected local numbered PNG frames")
    origin = min(images, key=lambda image: abs(int(Path(image.name).stem) - frame))
    pose = origin.cam_from_world()
    # Keep training and the initial viewing pose in the same camera-local basis.
    model.transform(pycolmap.Sim3d(1., pose.rotation, pose.translation))
    if np.linalg.norm(origin.projection_center()) > 1e-5:
        raise ValueError("could not center the requested view")
    # The scene is now camera-local, with +Z forward. Keep navigation centered
    # at a typical observed landmark depth instead of the center of the whole cloud.
    depths = [model.points3D[p.point3D_id].xyz[2] for p in origin.points2D if p.has_point3D()]
    if not depths or np.median(depths) <= 0:
        raise ValueError("the reference view has no supported focus distance")
    fov = 2 * np.arctan(origin.camera.height / (2 * origin.camera.focal_length_y))
    initial = dict(position=[0, 0, 0], target=[0, 0, float(np.median(depths))], fov=float(np.degrees(fov)))
    destination.mkdir()
    (destination / "images").mkdir()
    sparse = destination / "sparse" / "0"
    sparse.mkdir(parents=True)
    model.write(sparse)
    for image in images:
        shutil.copyfile(work / "images" / image.name, destination / "images" / image.name)
    return dict(model=str(model_path.relative_to(work.resolve())), reference=origin.name,
                images=len(images), points=model.num_points3D(), purpose="appearance_only", initial=initial)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--frame", type=int, required=True, help="nearest registered frame to use as origin")
    print(json.dumps(prepare(**vars(parser.parse_args()))))
