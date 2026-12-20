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


def part_masks(recipe):
    """Match by observation identity. Candidate numbers can change after reconstruction."""
    parts = {}
    for row in recipe["diagnostics"]:
        group = row.get("parts") or {}
        nodes = {(frame["frame"], node["id"]): (frame, node)
                 for frame in group.get("frames", []) for node in frame["nodes"]}
        for number, mesh in enumerate(group.get("meshes", []), 1):
            frame = mesh["held_frame"]
            obs = mesh["observations"][mesh["views"].index(frame)]
            key = row["track"], frame, obs
            if key in parts:
                raise ValueError(f"duplicate check mask {key}")
            image, node = nodes[frame, obs]
            parts[key] = (f"part-{row['track']}-{number}", mesh,
                          (image["height"], image["width"], node["runs"]))
    return parts


def mask_pixels(height, width, runs):
    if min(height, width) <= 0 or sum(runs) != height * width:
        raise ValueError("invalid check mask")
    mask = np.repeat(np.arange(len(runs)) % 2, runs).reshape(height, width)
    y = ((np.arange(480) + 0.5) * height / 480).astype(int)
    x = ((np.arange(640) + 0.5) * width / 640).astype(int)
    return np.nonzero(mask[np.ix_(y, x)])


def compare_errors(baseline, candidate, mask):
    common = mask & np.isfinite(baseline) & np.isfinite(candidate)
    return {
        "valid_rays": int(mask.sum()),
        "before": summarize(baseline[mask]), "after": summarize(candidate[mask]),
        "common_before": summarize(baseline[common]), "common_after": summarize(candidate[common]),
    }


def score_parts(reference, recipes, alignment, to_reference):
    """Score each isolated part in its reserved mask. Sensor depth includes any occluders."""
    import trimesh
    from trimesh.ray.ray_pyembree import RayMeshIntersector

    before, after = map(part_masks, recipes)
    if not before or not after:
        raise ValueError("expected part meshes in both reconstructions")
    result = {"added": [after[k][0] for k in sorted(after.keys() - before.keys())],
              "removed": [before[k][0] for k in sorted(before.keys() - after.keys())],
              "matched": {}}
    for key in sorted(before.keys() & after.keys()):
        old_id, old, mask = before[key]
        new_id, new, other = after[key]
        if mask != other:
            raise ValueError(f"changed check mask for {key}")
        frame = key[1]
        entry = {"previous": old_id, "check_frame": frame}
        result["matched"][new_id] = entry
        pixels = mask_pixels(*mask)
        view = next(reference.views([reference.samples[frame]], pixels), None)
        if view is None:
            entry["unavailable"] = "no synchronized sensor pose or depth"
            continue
        origins, rays, forward, distances = view
        valid = distances > 0
        if not valid.any():
            entry["unavailable"] = "no valid depth inside check mask"
            continue
        pair = []
        for part, transform in ((old, None), (new, to_reference)):
            mesh = trimesh.Trimesh(part["vertices"], part["faces"], process=False)
            if transform is not None:
                mesh.apply_transform(transform)
            mesh.vertices = alignment * mesh.vertices
            hits, ids, _ = RayMeshIntersector(mesh).intersects_location(
                origins[valid], rays[valid], multiple_hits=False)
            error = np.full(valid.sum(), np.nan)
            if len(ids):
                error[ids] = (hits - origins[valid][ids]) @ forward - distances[valid][ids]
            pair.append(error)
        entry.update(compare_errors(*pair, np.ones(valid.sum(), dtype=bool)))
    return result


def visible_errors(errors, room):
    """Compare identical rays, counting the room's first hit as an occluder."""
    return np.where(np.isnan(room) | (errors <= room), errors, np.nan)


def trace(caster, origins, rays, forward, scale, sensor):
    hits, ids, _ = caster.intersects_location(origins, rays, multiple_hits=False)
    error = np.full(len(sensor), np.nan)
    if len(ids):
        error[ids] = (hits - origins[ids]) @ forward * scale - sensor[ids]
    return error


def intermediate_part(name, reference, recipes, scenes, alignment, transform):
    """No part labels exist between samples. Report both raw and visible intersections."""
    import trimesh
    from trimesh.ray.ray_pyembree import RayMeshIntersector

    before, after = map(part_masks, recipes)
    key = next((k for k, item in after.items() if item[0] == name), None)
    if key not in before or before[key][2] != after[key][2]:
        raise ValueError(f"no matching part and check mask for {name}")
    actors = []
    for (_, part, _), change in zip((before[key], after[key]), (None, transform)):
        if part.get("attachment"):
            raise ValueError("use the room score for parts already attached to the furnished model")
        mesh = trimesh.Trimesh(part["vertices"], part["faces"], process=False)
        if change is not None:
            mesh.apply_transform(change)
        actors.append(RayMeshIntersector(mesh))

    rotation = alignment.rotation.matrix()
    results = []
    for eyes, directions, normal, distances in reference.views(reference.between(), np.mgrid[:480, :640]):
        valid = distances > 0
        if not valid.any():
            continue
        rays = directions[valid] @ rotation
        origins = np.broadcast_to((eyes[0] - alignment.translation) @ rotation / alignment.scale, rays.shape)
        forward = normal @ rotation
        sensor = distances[valid]
        pair = np.array([trace(actor, origins, rays, forward, alignment.scale, sensor) for actor in actors])
        # Trace the room only on the union of part hits. Do not select rays by sensor error.
        hits = np.isfinite(pair).any(axis=0)
        raw = pair[:, hits]
        visible = raw.copy()
        if hits.any():
            for i, (caster, _) in enumerate(scenes):
                room = trace(caster, origins[hits], rays[hits], forward, alignment.scale, sensor[hits])
                visible[i] = visible_errors(raw[i], room)
        results.append((raw, visible))
    if not results:
        raise ValueError("no valid depth samples between registered frames")
    raw, visible = np.concatenate(results, axis=2)
    return {
        "previous": before[key][0], "views": len(results),
        "isolated": compare_errors(*raw, np.isfinite(raw).any(axis=0)),
        "visible": compare_errors(*visible, np.isfinite(visible).any(axis=0)),
        "new_visible": summarize(visible[1, np.isnan(visible[0]) & np.isfinite(visible[1])]),
        "lost_visible": summarize(visible[0, np.isnan(visible[1]) & np.isfinite(visible[0])]),
    }


def score(before, after, dataset, frames, parts=False, visible_part=None):
    from compare_room import room_geometry
    from score_surface import Freiburg3

    reference = Freiburg3(dataset, frames)
    recipes = [json.loads((root / "layout.json").read_text()) for root in (before, after)]
    cameras = recipes[0]["cameras"]
    to_reference = shared_frame(*recipes)
    centers = np.array([c["position"] for c in cameras])
    alignment, rmse = reference.align([c["id"] for c in cameras], centers)
    if parts:
        return {"camera_center_rmse_m": rmse,
                "parts": score_parts(reference, recipes, alignment, to_reference)}
    rotation = alignment.rotation.matrix()
    scenes = [room_geometry(root / "furnished.glb", {o["id"] for o in recipe["objects"]}, transform)
              for root, recipe, transform in zip((before, after), recipes, (None, to_reference))]
    if visible_part:
        return {"camera_center_rmse_m": rmse,
                "intermediate_parts": {name: intermediate_part(name, reference, recipes, scenes, alignment, to_reference)
                                       for name in dict.fromkeys(visible_part)}}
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
        return compare_errors(baseline, candidate, mask)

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
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--visible-part", action="append", metavar="ID",
                      help="compare a detached part on intermediate sensor views, e.g. part-track-0-1. Repeat for more.")
    mode.add_argument("--parts", action="store_true",
                      help="score isolated layout meshes on sensor rays inside each held mask")
    for name in ("before", "after", "dataset", "frames"):
        parser.add_argument(name, type=Path)
    print(json.dumps(score(**vars(parser.parse_args())), indent=2, allow_nan=False))
