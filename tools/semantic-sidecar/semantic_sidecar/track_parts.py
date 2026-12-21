"""Propagate two SAM masks independently along a short local video span."""
import argparse
import json
from pathlib import Path

from PIL import Image

from .__main__ import SEGMENTER, SEGMENTER_REVISION, cache_frames, rle
from .parts import decode, read_frame


def predict(processor, model, session, start, end, mask):
    """Reuse image features only. Each seed starts with empty tracking memory."""
    session.reset_tracking_data()
    processor.add_inputs_to_inference_session(
        inference_session=session, frame_idx=start, obj_ids=1, input_masks=mask)
    model(inference_session=session, frame_idx=start)
    for result in model.propagate_in_video_iterator(
            session, start_frame_idx=start, reverse=end < start, max_frame_num_to_track=abs(end-start)):
        if result.frame_idx == end:
            output = processor.post_process_masks(
                [result.pred_masks], original_sizes=[list(mask.shape)], binarize=True)[0]
            return rle(output[0, 0].cpu().numpy().astype(bool))
    raise ValueError("video propagation ended before the requested frame")


def jobs(layout):
    for row in layout["diagnostics"]:
        parts = row.get("parts") or {}
        nodes = {(frame["frame"], node["id"]): dict(
            height=frame["height"], width=frame["width"], counts=node["runs"])
            for frame in parts.get("frames", []) for node in frame["nodes"]}
        for mesh in parts.get("meshes", []):
            task = mesh.get("temporal") or {}
            if task.get("reason") != "requested":
                continue
            target, left, right = task["frames"]
            first, last = min(task["frames"]), max(task["frames"])
            if (len({left, right, target}) != 3 or first <= mesh["held_frame"] <= last
                    or max(abs(target-left), abs(target-right)) > 16):
                raise ValueError("invalid part tracking span")
            ids = [task["target"], *task["seeds"]]
            for i, key in zip(task["frames"], ids, strict=True):
                if mesh["observations"][mesh["views"].index(i)] != key:
                    raise ValueError("seed outside part track")
            yield task, [decode(nodes[i, key]) for i, key in zip((left, right), task["seeds"], strict=True)]


def main():
    import torch
    import transformers

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("frames", "layout", "masks", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    frames = {f["frame_index"]: f for f in json.loads(args.frames.read_bytes())["frames"]}
    evidence = json.loads(args.masks.read_bytes())
    if (evidence["model"], evidence["revision"]) != (SEGMENTER, SEGMENTER_REVISION):
        raise ValueError("unexpected part segmenter")
    processor = transformers.Sam2VideoProcessor.from_pretrained(SEGMENTER, revision=SEGMENTER_REVISION)
    model = transformers.Sam2VideoModel.from_pretrained(SEGMENTER, revision=SEGMENTER_REVISION).to("cuda").eval()
    tracked = {}
    with torch.inference_mode():
        for task, seeds in jobs(json.loads(args.layout.read_bytes())):
            target, left, right = task["frames"]
            first, last = min(task["frames"]), max(task["frames"])
            span = [frames[i] for i in range(first, last+1)]
            images = [Image.fromarray(read_frame(args.frames.parent, f)) for f in span]
            if any(image.size != images[0].size for image in images) or any(
                    mask.shape[::-1] != images[0].size for mask in seeds):
                raise ValueError("inconsistent image sizes in part track")
            session = processor.init_video_session(
                video=images, inference_device="cuda", inference_state_device="cpu",
                processing_device="cpu", video_storage_device="cpu",
                max_vision_features_cache_size=cache_frames(len(images)), dtype=torch.float32)
            tracked[task["target"]] = dict(
                seeds=task["seeds"], hashes=[f["content_hash"] for f in span],
                counts=[predict(processor, model, session, i-first, target-first, mask)
                        for i, mask in zip((left, right), seeds, strict=True)])
            del session
    evidence["propagated"] = tracked
    evidence["peak_bytes"] = max(evidence.get("peak_bytes", 0), torch.cuda.max_memory_allocated())
    with args.output.open("x") as stream:
        json.dump(evidence, stream, separators=(",", ":"), allow_nan=False)


if __name__ == "__main__":
    main()
