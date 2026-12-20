# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "pycolmap==4.2.1", "Pillow==12.1.0", "scipy==1.18.1", "trimesh==5.2.1", "embreex==4.4.0.post1",
# ]
# ///
"""Raycast a furnished room against a learned surface at shared camera poses.

Both inputs must refer to the same recording and frame numbering. This checks
agreement with an independent estimator, not accuracy against a depth sensor.
"""
import argparse
from collections import defaultdict
import json
import struct
from pathlib import Path

import numpy as np
import trimesh
from trimesh.ray.ray_pyembree import RayMeshIntersector

from score_capture import align
from score_surface import load_surface


def room_geometry(path, names, to_reference=None):
    scene = trimesh.load_scene(path, process=False, merge_primitives=True, skip_materials=True)
    meshes = []
    owners = []
    for node in scene.graph.nodes_geometry:
        key = node
        while key not in names:
            key = scene.graph.transforms.parents.get(key)
            if key is None:
                raise ValueError(f"unidentified geometry under {node}")
        matrix, index = scene.graph[node]
        mesh = scene.geometry[index].copy()
        mesh.apply_transform(matrix)
        meshes.append(mesh)
        owners.extend([key] * len(mesh.faces))
    room = trimesh.util.concatenate(meshes)
    # glTF Y-up to the room solver's Z-up coordinates.
    room.vertices = room.vertices[:, [0, 2, 1]] * [1, -1, 1]
    if to_reference is not None:
        room.apply_transform(to_reference)
    return RayMeshIntersector(room), np.array(owners)


def compare(library, cameras, estimate, stride=8):
    recipe = json.loads((library / "layout.json").read_text())
    world = recipe["transform"]
    rotation = np.array(world["rotation"])
    poses = {
        row["frame"]: dict(center=rotation @ (np.array(row["eye"]) - world["origin"]) * world["scale"],
                           rotation=np.array(row["rotation"]) @ rotation.T)
        for row in json.loads(cameras.read_text())
    }
    names = {o["id"]: o["label"] for o in recipe["objects"]}
    furnished, owners = room_geometry(library / "furnished.glb", names)
    mesh, evidence = load_surface(estimate, learned=True)
    if len(evidence) < 3 or any(c["frame_index"] not in poses for c in evidence):
        raise ValueError("need matching room cameras for the learned surface")
    residual = align(mesh, evidence, poses)
    centers = np.array([poses[c["frame_index"]]["center"] for c in evidence])
    spread = np.sqrt(np.mean(np.sum((centers - centers.mean(axis=0))**2, axis=1)))
    if not np.isfinite(residual) or spread <= 0 or residual > .01 * spread:
        raise ValueError("camera paths disagree, use the same registration for both exports")
    reference = RayMeshIntersector(mesh)
    with estimate.open("rb") as stream:
        _, _, _, length, _ = struct.unpack("<4s4I", stream.read(20))
        asset = json.loads(stream.read(length))["asset"]["extras"]["video_to_3d"]
    lens = asset["calibration"]
    if not asset.get("camera_provider"):
        raise ValueError("use a learned surface anchored to the room registration")
    w, h = lens["source_image_size"]
    y, x = np.mgrid[stride//2:h:stride, stride//2:w:stride]
    rays = np.column_stack((x.ravel() + .5 - w / 2, y.ravel() + .5 - h / 2, np.full(x.size, lens["focal_pixels"])))
    rays /= lens["focal_pixels"]
    samples = defaultdict(list)
    visible = defaultdict(int)
    for camera in evidence:
        pose = poses[camera["frame_index"]]
        directions = rays @ pose["rotation"]
        origins = np.broadcast_to(pose["center"], directions.shape)
        forward = pose["rotation"][2]
        points, ids, _ = reference.intersects_location(origins, directions, multiple_hits=False)
        depth = np.full(x.size, np.nan)
        depth[ids] = (points - origins[ids]) @ forward
        points, ids, faces = furnished.intersects_location(origins, directions, multiple_hits=False)
        relative = ((points - origins[ids]) @ forward) / depth[ids] - 1
        labels = owners[faces]
        for key in np.unique(labels):
            mask = labels == key
            visible[key] += int(mask.sum())
            shared = relative[mask & np.isfinite(relative)]
            if shared.size:
                samples[key].append(shared)
    rows = []
    for key, label in names.items():
        values = np.concatenate(samples[key]) if samples[key] else np.array([])
        rows.append(dict(id=key, label=label, visible=visible[key], shared=len(values),
                         views=len(samples[key]),
                         median_relative_offset=float(np.median(values)) if values.size else None,
                         median_absolute_relative_difference=float(np.median(abs(values))) if values.size else None))
    return dict(provider=asset["provider"], camera_rmse_room_units=residual, views=len(evidence),
                sample_stride=stride, assemblies=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("library", "cameras", "estimate"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.library, args.cameras, args.estimate), allow_nan=False, indent=2))
