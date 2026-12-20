# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "pycolmap==4.2.1", "Pillow==12.1.0", "scipy==1.18.1", "trimesh==5.2.1", "embreex==4.4.0.post1",
# ]
# ///
"""Compare two furnished exports on fixed, previously unseen TUM Freiburg 3 depth rays."""
import argparse
import json
from pathlib import Path

import numpy as np


def shared_frame(before, after):
    """Undo only a declared change of room coordinates. Never fit a second trajectory."""
    a, b = before["cameras"], after["cameras"]
    if a == b:
        return None
    if [c["id"] for c in a] != [c["id"] for c in b]:
        raise ValueError("use identical registered room cameras for both exports")
    first, second = before["transform"], after["transform"]
    for frame in (first, second):
        axes = np.asarray(frame["rotation"])
        if (not np.isfinite(frame["scale"]) or frame["scale"] <= 0 or axes.shape != (3, 3)
                or not np.allclose(axes @ axes.T, np.eye(3), atol=1e-8, rtol=0)
                or np.linalg.det(axes) <= 0):
            raise ValueError("expected a proper rotation and positive scale")
    rotation = np.asarray(first["rotation"]) @ np.asarray(second["rotation"]).T
    transform = np.eye(4)
    transform[:3, :3] = rotation * (first["scale"] / second["scale"])
    delta = np.subtract(second["origin"], first["origin"])
    transform[:3, 3] = np.asarray(first["rotation"]) @ delta * first["scale"]
    for old, new in zip(a, b):
        position = transform[:3, :3] @ new["position"] + transform[:3, 3]
        if (not np.allclose(old["position"], position, atol=1e-8, rtol=0)
                or not np.allclose(old["forward"], rotation @ new["forward"], atol=1e-8, rtol=0)):
            raise ValueError("use identical registered room cameras for both exports")
    return transform


def summarize(errors):
    hits = np.abs(errors[np.isfinite(errors)])
    return {
        "hits": len(hits),
        "misses": len(errors) - len(hits),
        "median_absolute_error_m": float(np.median(hits)) if len(hits) else None,
        "mean_absolute_error_m": float(np.mean(hits)) if len(hits) else None,
        "p90_absolute_error_m": float(np.percentile(hits, 90)) if len(hits) else None,
        "within_10cm": int((hits <= .1).sum()),
    }


def score(before, after, dataset, frames):
    from compare_room import room_geometry
    from score_surface import Freiburg3

    reference = Freiburg3(dataset, frames)
    recipes = [json.loads((root / "layout.json").read_text()) for root in (before, after)]
    cameras = recipes[0]["cameras"]
    to_reference = shared_frame(*recipes)
    centers = np.array([c["position"] for c in cameras])
    alignment, rmse = reference.align([c["id"] for c in cameras], centers)
    rotation = alignment.rotation.matrix()
    scenes = [room_geometry(root / "furnished.glb", {o["id"] for o in recipe["objects"]}, transform)
              for root, recipe, transform in zip((before, after), recipes, (None, to_reference))]
    walls = [o["id"] for o in recipes[0]["objects"] if o["kind"] == "wall"]
    owners = []
    errors = []
    for eyes, directions, forward, distances in reference.views(reference.between()):
        # Transform the shared rays to the room basis. Compare axial depths in metres.
        valid = distances > 0
        rays = directions[valid] @ rotation
        origins = np.broadcast_to((eyes[0] - alignment.translation) @ rotation / alignment.scale, rays.shape)
        labels = []
        pair = []
        for caster, names in scenes:
            hits, ids, faces = caster.intersects_location(origins, rays, multiple_hits=False)
            depths = np.full(len(rays), np.nan)
            depths[ids] = (hits - origins[ids]) @ (forward @ rotation) * alignment.scale
            pair.append(depths - distances[valid])
            row = np.full(len(rays), "", dtype=names.dtype)
            row[ids] = names[faces]
            labels.append(row)
        owners.append(labels)
        errors.append(pair)
    if not errors or not any(len(pair[0]) for pair in owners):
        raise ValueError("no valid depth samples between registered frames")
    labels, current = np.concatenate(owners, axis=1)
    baseline, candidate = np.concatenate(errors, axis=1)

    def compare(mask):
        common = mask & np.isfinite(baseline) & np.isfinite(candidate)
        return {
            "valid_rays": int(mask.sum()),
            "before": summarize(baseline[mask]), "after": summarize(candidate[mask]),
            "common_before": summarize(baseline[common]), "common_after": summarize(candidate[common]),
        }

    return {
        "views": len(errors), "camera_center_rmse_m": rmse,
        "all": compare(np.ones(len(labels), dtype=bool)),
        "previously_hit_walls": compare(np.isin(labels, walls)),
        "by_previous_assembly": {key: compare(labels == key) for key in np.unique(labels) if key},
        "by_same_assembly": {key: compare((labels == key) & (current == key))
                             for key in np.unique(labels) if key},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("before", "after", "dataset", "frames"):
        parser.add_argument(name, type=Path)
    print(json.dumps(score(**vars(parser.parse_args())), indent=2, allow_nan=False))
