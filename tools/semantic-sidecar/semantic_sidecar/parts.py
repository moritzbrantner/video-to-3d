"""Re-encode original pixels inside SAM masks and propose smaller masks locally."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image

from .__main__ import SEGMENTER, SEGMENTER_REVISION, rle


def decode(mask):
    runs = mask["counts"]
    if min(runs, default=-1) < 0 or sum(runs) != mask["width"] * mask["height"]:
        raise ValueError("invalid parent mask size")
    return np.repeat(np.arange(len(runs)) % 2, runs).reshape(mask["height"], mask["width"]).astype(bool)


def bounds(mask):
    y, x = np.nonzero(mask)
    return np.s_[y.min():y.max()+1, x.min():x.max()+1]


def prompts(rgb, mask):
    """Cover the interior and add sparse points on high contrast features."""
    h, w = mask.shape
    ny, nx = np.maximum(6, np.rint(np.array([h, w]) * 20 / max(w, h)).astype(int))
    y, x = np.mgrid[:ny, :nx]
    grid = np.column_stack((((y.ravel()+.5)*h/ny).astype(int), ((x.ravel()+.5)*w/nx).astype(int)))
    gray = rgb.mean(axis=2)
    dy, dx = np.gradient(gray)
    contrast = np.where(mask, np.hypot(dx, dy), 0)
    extra = []
    step = max(4, max(w, h)//12)
    for y in range(0, h, step):
        for x in range(0, w, step):
            cell = contrast[y:y+step, x:x+step]
            if cell.max() >= 10:
                j, i = np.unravel_index(cell.argmax(), cell.shape)
                extra.append([y+j, x+i])
    points = np.unique(np.concatenate([grid, np.array(extra, dtype=int).reshape(-1, 2)]), axis=0)
    return points[mask[points[:, 0], points[:, 1]], ::-1] + .5


class Segmenter:
    def __init__(self):
        import transformers
        self.processor = transformers.Sam2Processor.from_pretrained(SEGMENTER, revision=SEGMENTER_REVISION)
        self.model = transformers.Sam2Model.from_pretrained(SEGMENTER, revision=SEGMENTER_REVISION).to("cuda").eval()

    def __call__(self, rgb, parent):
        import torch
        points = prompts(rgb, parent)
        if not len(points):
            return
        inputs = self.processor(images=Image.fromarray(rgb), input_points=points[None, :, None, :].tolist(),
                                return_tensors="pt").to("cuda")
        features = self.model.get_image_embeddings(inputs["pixel_values"])
        for batch in inputs["input_points"].split(32, dim=1):
            result = self.model(image_embeddings=features, input_points=batch, multimask_output=True)
            quality = result.iou_scores.flatten()
            keep = quality >= .68
            raw = result.pred_masks.flatten(0, 2)[keep]
            if not raw.numel():
                continue
            field = torch.nn.functional.interpolate(raw[None], parent.shape, mode="bilinear", align_corners=False)[0]
            stability = (field > 1).sum((1, 2)) / (field > -1).sum((1, 2)).clamp_min(1)
            stable = stability >= .68
            for score, mask in zip((quality[keep]*stability)[stable].tolist(), (field[stable] > 0).cpu().numpy()):
                yield min(1., score), mask


def contrast_crop(rgb, mask):
    """Expand a narrow luminance range, preserving the original pixels for reconstruction."""
    low, high = np.percentile(rgb[mask].mean(axis=1), [2, 98])
    # Allow headroom at both ends and avoid magnifying sensor noise in uniform regions.
    gain = 255 / max(high - low + 20, 50)
    if high == low or gain < np.sqrt(2):
        return None
    return np.clip((rgb.astype(float) - low + 10) * gain, 0, 255).astype(np.uint8)


def proposals(crop, mask, region, segment, accepted):
    """Deduplicate against every prior level in the original frame."""
    local = mask[region]
    size = local.sum()
    options = []
    for score, proposal in segment(crop, local):
        area = proposal.sum()
        if area < 24 or area > .82 * size:
            continue
        child = proposal & local
        if child.sum() >= .85 * area:
            options.append((score, child))
    for score, child in sorted(options, key=lambda pair: -pair[0]):
        area = int(child.sum())
        if any(.70 * count < area < count / .70 and
               (child & other[region]).sum() > .70 / 1.70 * (area + count)
               for count, other in accepted):
            continue
        full = np.zeros_like(mask)
        full[region] = child
        yield score, area, full


def supplement(rgb, root, segment, accepted, nodes):
    """One alternate exposure after native crops. Never renumber or replace a mask."""
    if not nodes or len(nodes) >= 48:
        return
    region = bounds(root)
    crop = contrast_crop(rgb[region], root[region])
    if crop is None:
        return
    for score, area, full in proposals(crop, root, region, segment, accepted):
        if len(nodes) >= 48:
            break
        accepted.append((area, full))
        nodes.append(dict(parent=None, confidence=score, counts=rle(full), contrast=True))


def subdivide(rgb, root, segment, depth, budget=6):
    """Breadth first. Child coordinates always refer to the unscaled source frame."""
    if depth < 1 or not root.any():
        return []
    queue = [(None, root, 0)]
    accepted = []
    nodes = []
    for step in range(budget):
        if not queue:
            break
        parent, mask, level = queue.pop(0)
        region = bounds(mask)
        local = mask[region]
        if min(local.shape) < 24 or local.sum() < 600:
            continue
        children = []
        # Leave room to re-encode smaller regions even on very busy crops.
        remaining_levels = min(depth - level - 1, budget - step - 1)
        limit = 48 + 16 * level
        for score, area, full in proposals(rgb[region], mask, region, segment, accepted):
            if len(nodes) >= limit:
                break
            accepted.append((area, full))
            index = len(nodes)
            nodes.append(dict(parent=parent, confidence=score, counts=rle(full)))
            if level + 1 < depth and area >= 600 and min(full[bounds(full)].shape) >= 24:
                children.append((index, full, level + 1))
        queue.extend(children)
        # Before entering the next level reserve one encoding per deeper level.
        if queue and queue[0][2] > level:
            queue = queue[:budget - step - remaining_levels]
    supplement(rgb, root, segment, accepted, nodes)
    return nodes


def read_frame(directory, frame):
    path = (directory / frame["pixels"]).resolve()
    if not path.is_relative_to(directory.resolve()):
        raise ValueError("frame outside the manifest directory")
    raw = path.read_bytes()
    if "sha256:" + hashlib.sha256(raw).hexdigest() != frame["content_hash"]:
        raise ValueError("frame does not match pixel receipt")
    return np.frombuffer(raw, np.uint8).reshape(frame["height"], frame["width"], 4)[:, :, :3]


def main():
    import torch
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("frames", "inventory", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--depth", type=int, choices=range(1, 5), default=2)
    args = parser.parse_args()
    frames = {f["frame_index"]: f for f in json.loads(args.frames.read_bytes())["frames"]}
    inventory = json.loads(args.inventory.read_bytes())
    receipts = {f["frame_index"]: f for f in inventory["frames"]}
    observations = {o["id"]: o for o in inventory["observations"] if o.get("mask")}
    segment = Segmenter()
    records = []
    start = time.monotonic()
    with torch.inference_mode():
        for track in inventory["tracks"]:
            sources = [observations[k] for k in track["observations"] if k in observations]
            sources = sorted((o for o in sources if sum(o["mask"]["counts"][1::2]) >= 600),
                             key=lambda o: o["frame_index"])
            if len(sources) < 3:
                continue
            for i in np.linspace(0, len(sources)-1, min(len(sources), 9)).round().astype(int):
                obs = sources[i]
                index = obs["frame_index"]
                frame = frames[index]
                if receipts[index]["content_hash"] != frame["content_hash"]:
                    raise ValueError("object mask does not match frame receipt")
                if (frame["width"], frame["height"]) != (obs["mask"]["width"], obs["mask"]["height"]):
                    raise ValueError("mask dimensions differ from frame")
                pixels = read_frame(args.frames.parent, frame)
                nodes = subdivide(pixels, decode(obs["mask"]), segment, args.depth)
                records.append(dict(observation=obs["id"], content_hash=frame["content_hash"], nodes=nodes))
            print(track["id"], len(records), "crops", round(time.monotonic()-start, 1), "s", file=sys.stderr, flush=True)
    artifact = dict(version=1, model=SEGMENTER, revision=SEGMENTER_REVISION, records=records,
                    peak_bytes=torch.cuda.max_memory_allocated())
    with args.output.open("x") as stream:
        json.dump(artifact, stream, separators=(",", ":"), allow_nan=False)


if __name__ == "__main__":
    main()
