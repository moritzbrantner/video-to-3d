# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "pycolmap==4.2.1", "Pillow==12.1.0", "scipy==1.18.1", "trimesh==5.2.1", "embreex==4.4.0.post1",
# ]
# ///
"""Raycast a reconstructed GLB in official TUM camera poses against held-out Kinect depth."""
import argparse
import json
import struct
from pathlib import Path

import numpy as np
from PIL import Image
import pycolmap
from scipy.spatial.transform import Rotation
import trimesh
from trimesh.ray.ray_pyembree import RayMeshIntersector

from score_tum import timestamped_files


def load_surface(path, learned=False, catalog=False, outlines=False):
    with path.open("rb") as stream:
        magic, version, _, length, kind = struct.unpack("<4s4I", stream.read(20))
        if (magic, version, kind) != (b"glTF", 2, 0x4E4F534A):
            raise ValueError("expected a GLB with a JSON chunk")
        gltf = json.loads(stream.read(length))
    asset = gltf["asset"]["extras"]["video_to_3d"]
    is_outline = (asset.get("schema") == "video-to-3d/mask-outlines"
                  and asset["provider"]["id"] == "mask-depth-outline"
                  and asset["provider"]["class"] == "generative_completion")
    if outlines != is_outline:
        raise ValueError("use --outlines only for an inferred outline scene")
    source = asset["source_provider"] if outlines else asset["provider"]
    if (source["class"] == "learned_multi_view") != learned:
        raise ValueError("use --learned only for a learned multi-view surface")
    if ("catalog" in asset) != catalog:
        raise ValueError("use --catalog only for a mixed catalog review export")
    environment = "learned-surface" if learned else "accepted-surface"
    role = "learned_object_surface" if learned else "observed_object_surface"
    roles = {role, "catalog_object_surface"} if catalog else {role}
    if outlines:
        roles = {"segmented_surface"}
    surfaces = {
        node["name"] for node in gltf["nodes"] if (not outlines and node.get("name") == environment)
        or node.get("extras", {}).get("video_to_3d", {}).get("role") in roles
    }
    scene = trimesh.load_scene(path, process=False, merge_primitives=True, skip_materials=True)
    geometry = []
    for node in scene.graph.nodes_geometry:
        if node in surfaces:
            transform, key = scene.graph[node]
            mesh = scene.geometry[key].copy()
            mesh.apply_transform(transform)
            geometry.append(mesh)
    if not geometry:
        raise ValueError("no matching surface mesh in GLB")
    mesh = trimesh.util.concatenate(geometry)
    if (catalog or outlines) and len(mesh.faces) != asset["triangles"]:
        raise ValueError("review score must include all surface triangles")
    return mesh, asset["accepted_camera_evidence"]


class Freiburg3:
    """Shared alignment and source pixels for registered surfaces and room exports."""

    def __init__(self, dataset, frames, evaluation_frames=None):
        self.dataset = dataset
        self.rgb = np.array([float(t) for t, _ in timestamped_files(dataset / "rgb.txt")])
        self.depth = timestamped_files(dataset / "depth.txt")
        self.depth_times = np.array([float(t) for t, _ in self.depth])
        self.trajectory = np.loadtxt(dataset / "groundtruth.txt")
        self.samples = self.ordinals(frames)
        self.evaluation = self.ordinals(evaluation_frames) if evaluation_frames else self.samples

    def ordinals(self, path):
        records = json.loads(path.read_text())["frames"]
        indices = np.array([round(30 * f.get("presented_time", f.get("timestamp_seconds"))) for f in records])
        if not len(indices) or np.any((indices < 0) | (indices >= len(self.rgb))):
            raise ValueError("need timestamps within the TUM RGB movie")
        return indices

    def pose(self, time):
        return self.trajectory[np.argmin(abs(self.trajectory[:, 0] - time))]

    def align(self, frames, centers):
        if len(frames) < 3 or any(i < 0 or i >= len(self.samples) for i in frames):
            raise ValueError("need at least three registered cameras in the source movie")
        gt = np.array([self.pose(self.rgb[self.samples[i]])[1:4] for i in frames])
        alignment = pycolmap.estimate_sim3d(centers, gt)
        if alignment is None or not np.isfinite(alignment.scale) or alignment.scale <= 0:
            raise ValueError("could not determine a positive metric alignment from registered cameras")
        rmse = float(np.sqrt(np.mean(np.sum((alignment * centers - gt) ** 2, axis=1))))
        return alignment, rmse

    def between(self):
        middle = (self.evaluation[:-1] + self.evaluation[1:]) // 2
        return np.setdiff1d(middle, np.union1d(self.evaluation, self.samples))

    def views(self, ordinals, pixels=None):
        # Native TUM Freiburg 3 rectified color/depth intrinsics; use integer source pixel centers.
        y, x = np.mgrid[3:480:8, 3:640:8] if pixels is None else pixels
        rays = np.column_stack(((x.ravel() - 320.1) / 535.4, (y.ravel() - 247.6) / 539.2, np.ones(x.size)))
        for ordinal in ordinals:
            time = self.rgb[ordinal]
            index = np.argmin(abs(self.depth_times - time))
            pose = self.pose(time)
            if abs(self.depth_times[index] - time) > 0.03 or abs(pose[0] - time) > 0.03:
                continue
            with Image.open(self.dataset / self.depth[index][1]) as image:
                distances = np.asarray(image)[y, x].ravel() / 5000.0
            orientation = Rotation.from_quat(pose[4:]).as_matrix()
            directions = rays @ orientation.T
            origins = np.broadcast_to(pose[1:4], directions.shape)
            yield origins, directions, orientation[:, 2], distances


def score(glb, dataset, frames, evaluation_frames=None, learned=False, catalog=False, outlines=False):
    mesh, cameras = load_surface(glb, learned, catalog, outlines)
    reference = Freiburg3(dataset, frames, evaluation_frames)
    centers = np.asarray([-np.reshape(c["rotation"], (3, 3)).T @ c["translation"] for c in cameras])
    alignment, rmse = reference.align([c["frame_index"] for c in cameras], centers)
    # The GLB exporter maps the solver's CV basis to glTF with a half-turn about X.
    mesh.vertices = alignment * (mesh.vertices * np.array([1.0, -1.0, -1.0]))
    intersector = RayMeshIntersector(mesh)
    report = {}
    for group, ordinals in (("sampled", np.unique(reference.evaluation)), ("between_sampled", reference.between())):
        errors = []
        valid = 0
        considered = 0
        for origins, directions, forward, distances in reference.views(ordinals):
            valid += int((distances > 0).sum())
            considered += 1
            hits, ids, _ = intersector.intersects_location(origins, directions, multiple_hits=False)
            depths = (hits - origins[ids]) @ forward
            keep = distances[ids] > 0
            errors.append(abs(depths[keep] - distances[ids[keep]]))
        error = np.concatenate(errors) if errors else np.empty(0)
        report[group] = {
            "views": considered, "valid_depth_rays": valid, "surface_hits_with_valid_depth": len(error),
            "coverage": len(error) / valid if valid else None,
            "median_absolute_error_m": float(np.median(error)) if len(error) else None,
            "p90_absolute_error_m": float(np.percentile(error, 90)) if len(error) else None,
            "fraction_of_valid_depth_within_10cm": float((error <= 0.1).sum() / valid) if valid else None,
        }
    if outlines:
        report["inferred_outlines_only"] = True
    if catalog:
        report["includes_generated_catalog_shapes"] = True
    return {"surface_triangles": len(mesh.faces), "registered_cameras": len(cameras), "camera_center_rmse_m": rmse, **report}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("glb", "dataset", "frames"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--learned", action="store_true", help="score learned environment and object meshes")
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument("--outlines", action="store_true", help="score only inferred open surfaces, excluding their line meshes")
    variant.add_argument("--catalog", action="store_true", help="include generated shapes in a mixed review export")
    parser.add_argument("--evaluation-frames", type=Path, help="score the same camera times across different sampling profiles")
    print(json.dumps(score(**vars(parser.parse_args())), indent=2, allow_nan=False))
