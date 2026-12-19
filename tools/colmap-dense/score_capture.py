# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "pycolmap==4.2.1", "Pillow==12.1.0", "scipy==1.18.1", "trimesh==5.2.1", "embreex==4.4.0.post1",
# ]
# ///
"""Evaluate the synthetic capture study against the same unseen views in every arm."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from trimesh.ray.ray_pyembree import RayMeshIntersector

from score_surface import load_surface


def align(mesh, cameras, poses):
    # A straight trajectory leaves roll unconstrained if only centers are used.
    # Fit the rotation from camera orientations, then scale and translation from centers.
    rotations = []
    estimated = []
    expected = []
    for camera in cameras:
        pose = poses[camera["frame_index"]]
        rotation = np.reshape(camera["rotation"], (3, 3))
        rotations.append(np.reshape(pose["rotation"], (3, 3)).T @ rotation)
        estimated.append(-rotation.T @ camera["translation"])
        expected.append(pose["center"])
    transform = Rotation.from_matrix(rotations).mean().as_matrix()
    x = np.asarray(estimated) @ transform.T
    y = np.asarray(expected)
    dx = x - x.mean(axis=0)
    scale = np.sum(dx * (y - y.mean(axis=0))) / np.sum(dx * dx)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("degenerate camera path")
    shift = y.mean(axis=0) - scale * x.mean(axis=0)
    mesh.vertices = scale * ((mesh.vertices * [1, -1, -1]) @ transform.T) + shift
    return float(np.sqrt(np.mean(np.sum((scale * x + shift - y) ** 2, axis=1))))


def score(root, name, study):
    mesh, cameras = load_surface(root / name / "scene.glb", learned=True)
    rmse = align(mesh, cameras, study["paths"][name])
    cast = RayMeshIntersector(mesh)
    w, h = study["width"], study["height"]
    y, x = np.mgrid[1:h:4, 1:w:4]
    rays = np.column_stack(((x.ravel() + .5 - w / 2) / study["focal"],
                            (y.ravel() + .5 - h / 2) / study["focal"], np.ones(x.size)))
    errors, objects = [], []
    for i, pose in enumerate(study["evaluation"]):
        with (root / "truth" / f"{i}.pfm").open("rb") as stream:
            if [stream.readline().strip() for _ in range(3)] != [b"Pf", f"{w} {h}".encode(), b"-1.0"]:
                raise ValueError("expected little-endian fixture depth")
            truth = np.fromfile(stream, dtype="<f4").reshape(h, w)[::-1][y, x].ravel()
        with Image.open(root / "truth" / f"{i}.pgm") as image:
            objects.append(np.isin(np.asarray(image)[y, x].ravel(), study["objects"]))
        rotation = np.reshape(pose["rotation"], (3, 3))
        origin = np.broadcast_to(pose["center"], rays.shape)
        hits, ids, _ = cast.intersects_location(origin, rays @ rotation, multiple_hits=False)
        error = np.full(x.size, np.inf)
        error[ids] = abs((hits - origin[ids]) @ rotation[2] - truth[ids])
        errors.append(error)
    errors = np.concatenate(errors)
    on_object = np.concatenate(objects)
    return dict(cameras=len(cameras), camera_rmse_m=rmse, rays=len(errors),
                object_rays=int(on_object.sum()), coverage=float(np.mean(np.isfinite(errors))),
                within_10cm=float(np.mean(errors <= .1)),
                objects_within_10cm=float(np.mean(errors[on_object] <= .1)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    study = json.loads((root / "truth" / "study.json").read_text())
    print(json.dumps({arm: score(root, arm, study) for arm in study["paths"]}, indent=2, allow_nan=False))
