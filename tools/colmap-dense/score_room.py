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

from compare_room import room_geometry
from score_surface import Freiburg3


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
    reference = Freiburg3(dataset, frames)
    recipes = [json.loads((root / "layout.json").read_text()) for root in (before, after)]
    cameras = recipes[0]["cameras"]
    if cameras != recipes[1]["cameras"]:
        raise ValueError("use identical registered room cameras for both exports")
    centers = np.array([c["position"] for c in cameras])
    alignment, rmse = reference.align([c["id"] for c in cameras], centers)
    rotation = alignment.rotation.matrix()
    scenes = [room_geometry(root / "furnished.glb", {o["id"] for o in recipe["objects"]})
              for root, recipe in zip((before, after), recipes)]
    walls = [o["id"] for o in recipes[0]["objects"] if o["kind"] == "wall"]
    owners = []
    errors = []
    for eyes, directions, forward, distances in reference.views(reference.between()):
        # Transform the shared rays to the room basis. Compare axial depths in metres.
        valid = distances > 0
        rays = directions[valid] @ rotation
        origins = np.broadcast_to((eyes[0] - alignment.translation) @ rotation / alignment.scale, rays.shape)
        labels = np.full(len(rays), "", dtype=scenes[0][1].dtype)
        pair = []
        for i, (caster, names) in enumerate(scenes):
            hits, ids, faces = caster.intersects_location(origins, rays, multiple_hits=False)
            depths = np.full(len(rays), np.nan)
            depths[ids] = (hits - origins[ids]) @ (forward @ rotation) * alignment.scale
            pair.append(depths - distances[valid])
            if i == 0:
                labels[ids] = names[faces]
        owners.append(labels)
        errors.append(pair)
    if not errors or not any(map(len, owners)):
        raise ValueError("no valid depth samples between registered frames")
    labels = np.concatenate(owners)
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
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("before", "after", "dataset", "frames"):
        parser.add_argument(name, type=Path)
    print(json.dumps(score(**vars(parser.parse_args())), indent=2, allow_nan=False))
