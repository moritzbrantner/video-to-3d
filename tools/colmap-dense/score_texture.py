# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "Pillow==12.1.0", "scipy==1.18.1", "trimesh==5.2.1", "embreex==4.4.0.post1",
# ]
# ///
"""Compare photo textures with the same mesh's vertex colors on unused RGB views."""

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates
import trimesh
from trimesh.ray.ray_pyembree import RayMeshIntersector


def image_samples(root, frame, mask):
    width, height = frame["width"], frame["height"]
    path = (root / frame["pixels"]).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("frame outside sampling directory")
    data = path.read_bytes()
    if "sha256:" + hashlib.sha256(data).hexdigest() != frame["content_hash"]:
        raise ValueError("frame pixels differ from the sampling receipt")
    image = np.frombuffer(data, dtype=np.uint8).reshape(height, width, 4)
    y, x = np.mgrid[0:height:2, 0:width:2].reshape(2, -1)
    if mask:
        counts = mask["counts"]
        if sum(counts) != width * height or min(counts) < 0:
            raise ValueError("invalid mask size")
        selected = np.repeat(np.arange(len(counts)) % 2, counts).reshape(height, width)[y, x] > 0
        y, x = y[selected], x[selected]
    return x, y, image[y, x, :3]


def score(run, track, library):
    recipe = json.loads((library / "layout.json").read_bytes())
    obj = next(o for o in recipe["objects"] if o["id"] == track)
    params = obj["params"]
    atlas = params.get("atlas", {})
    if not atlas.get("projected") or obj["angle"] != 0:
        raise ValueError("expected an aligned hull with a projected photo texture")
    diagnostic = next(d for d in recipe["diagnostics"] if d["track"] == track and d.get("projected"))
    excluded = set(diagnostic["fit_frames"])
    if not set(map(int, atlas["projected"]["frames"])).issubset(excluded):
        raise ValueError("texture source outside the fitting set")
    vertices = np.asarray(params["vertices"]) + obj["position"]
    faces = np.asarray(params["faces"])
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    rays = RayMeshIntersector(mesh)
    colors = np.asarray(params["colors"])
    uv = np.asarray(atlas["uv"]).reshape(-1, 3, 2)
    with Image.open(BytesIO(bytes(atlas["png"]))) as image:
        texture = np.asarray(image.convert("RGB"), dtype=float)
    registration = json.loads((run / "registered.json").read_bytes())
    frames = json.loads((run / "frames/keyframes.json").read_bytes())["frames"]
    inventory = json.loads((run / "inventory.json").read_bytes())
    ids = set(next(t for t in inventory["tracks"] if t["id"] == track)["observations"])
    masks = {o["frame_index"]: o.get("mask") for o in inventory["observations"] if o["id"] in ids}
    transform = recipe["transform"]
    rotation = np.asarray(transform["rotation"])
    checked = {c["id"]: c for c in recipe["cameras"]}
    results = []
    for pose in json.loads((run / "cameras.json").read_bytes()):
        index = pose["frame"]
        if index in excluded:
            continue
        eye = transform["scale"] * (rotation @ (np.asarray(pose["eye"]) - transform["origin"]))
        basis = np.asarray(pose["rotation"]) @ rotation.T
        if not (np.allclose(eye, checked[index]["position"], atol=1e-4)
                and np.allclose(basis[2], checked[index]["forward"], atol=1e-4)):
            raise ValueError("camera and room poses disagree")
        frame = frames[index]
        x, y, reference = image_samples(run / "frames", frame, masks.get(index))
        if not len(x):
            continue
        directions = np.stack([x + .5 - frame["width"]/2, y + .5 - frame["height"]/2,
                               np.full(len(x), registration["focal_pixels"])], axis=-1) @ basis
        hits, ray, face = rays.intersects_location(np.broadcast_to(eye, directions.shape), directions,
                                                  multiple_hits=False)
        if not len(ray):
            continue
        weights = trimesh.triangles.points_to_barycentric(vertices[faces[face]], hits)[:, :, None]
        before = (colors[faces[face]] * weights).sum(1)
        u, v = (uv[face] * weights).sum(1).T
        coords = [(1-v)*texture.shape[0] - .5, u*texture.shape[1] - .5]
        after = np.stack([map_coordinates(channel, coords, order=1)
                          for channel in texture.transpose(2, 0, 1)], axis=-1)
        results.append(dict(frame=index, hits=len(ray), masked=bool(masks.get(index)),
                            vertex_mae=float(np.abs(before - reference[ray]).mean()),
                            photo_mae=float(np.abs(after - reference[ray]).mean())))
    if not results:
        raise ValueError("no independent image samples intersected this surface")
    total = sum(v["hits"] for v in results)
    scores = {key: sum(v[key] * v["hits"] for v in results) / total for key in ("vertex_mae", "photo_mae")}
    return dict(track=track, samples=total, views=results, **scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("track")
    parser.add_argument("--library", type=Path)
    args = parser.parse_args()
    print(json.dumps(score(args.run, args.track, args.library or args.run / "library"), indent=2, allow_nan=False))
