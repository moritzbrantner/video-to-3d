"""Bounded local multi-view inference on browser keyframes. Rust owns geometry."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

from grids import model_size, prediction_windows, sampled_grids, write_predictions

MAP = "facebook/map-anything-apache"
DA3 = "depth-anything/DA3-BASE"
DVLT = "nvidia/dvlt"
REVISIONS = {DVLT: "c4e33d824c3f997d39bb9cbbde4e2cc4f1dd8846",
             MAP: "00f9c245bbcb60522d1ed7f9e9d88462c6e3f38a",
             DA3: "f4a6c9b3c95e41c82048423d3493a81ec3fa810e"}


def compress_linear_weights(module, precision):
    """Quantize only linear weights. Keep normalization, calibration and output heads in fp32."""
    import torch

    class PackedLinear(torch.nn.Module):
        def __init__(self, layer):
            super().__init__()
            weight = layer.weight.detach()
            scale = weight.abs().amax(dim=1, keepdim=True).clamp(min=1e-10) / 127
            self.register_buffer("packed", (weight / scale).round().to(torch.int8))
            self.register_buffer("scale", scale.bfloat16())
            self.bias = layer.bias

        def forward(self, features):
            # One ephemeral weight matrix, using ordinary BF16 matmul on Ampere.
            return torch.nn.functional.linear(features, self.packed * self.scale, self.bias)

    def visit(parent):
        for name, child in list(parent.named_children()):
            if type(child) is torch.nn.Linear:
                if precision == "int8":
                    setattr(parent, name, PackedLinear(child))
                else:
                    child.bfloat16()
            else:
                visit(child)
    visit(module)


def map_anything(snapshot, precision):
    from mapanything.models import MapAnything
    network = MapAnything.from_pretrained(str(snapshot)).eval()
    for part in (network.encoder, network.info_sharing):
        compress_linear_weights(part, precision)
    network.cuda()

    def predict(images):
        views = [dict(img=image[None], data_norm_type=["dinov2"]) for image in images]
        results = network.infer(views, memory_efficient_inference=True, minibatch_size=1,
                                use_amp=True, amp_dtype="bf16", apply_mask=True, mask_edges=True)
        for result in results:
            yield tuple(result[key][0].squeeze().cpu().numpy()
                        for key in ("camera_poses", "intrinsics", "depth_z", "mask", "conf"))
    return predict


def depth_anything(snapshot):
    import numpy as np
    import torch
    from depth_anything_3.cfg import create_object
    from omegaconf import OmegaConf
    from safetensors.torch import load_model

    wrapper = torch.nn.Module()
    wrapper.model = create_object(OmegaConf.load(snapshot / "config.json").config)
    load_model(wrapper, snapshot / "model.safetensors")
    wrapper.eval().cuda()

    def predict(images):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            output = wrapper.model(images[None].cuda())
        keys = ("extrinsics", "intrinsics", "depth", "depth_conf")
        for pose, intrinsic, depth, confidence in zip(*(output[key][0].float().cpu().numpy() for key in keys),
                                                      strict=True):
            transform = np.eye(4)
            transform[:3] = pose[:3]
            yield np.linalg.inv(transform), intrinsic, depth, np.ones_like(depth, dtype=bool), confidence
    return predict


def deja_view(snapshot):
    import numpy as np
    from accelerate import Accelerator
    from dvlt.model.dvlt.model import DVLT

    accelerator = Accelerator(mixed_precision="bf16")
    # Keep joint attention over every view. Only the high-resolution
    # per-frame decoders are chunked to bound temporary activations.
    network = DVLT(img_size=504, load_patch_embed_weights=False, decode_chunk_size=3)
    network.load_pretrained(str(snapshot), strict=True)
    network.setup_test(accelerator)

    def predict(images):
        with accelerator.autocast():
            output = network.predict({"images": images[None].cuda()}, accelerator)
        cameras = output["cameras"][0]
        poses = cameras.camera_to_worlds.float().cpu().numpy()
        intrinsics = cameras.get_intrinsics_matrices().float().cpu().numpy()
        depths = output["depths"][0].float().cpu().numpy()
        for pose, intrinsic, depth in zip(poses, intrinsics, depths, strict=True):
            # DVLT reports no per-pixel confidence. Rust then scores samples by agreement alone.
            yield pose, intrinsic, depth, np.isfinite(depth) & (depth > 0), None
    return predict


def load_images(manifest, records, size, *, normalize=True):
    import numpy as np
    import torch
    from PIL import Image
    images = []
    root = manifest.parent.resolve()
    for record in records:
        path = (root / record["pixels"]).resolve()
        if not path.is_relative_to(root):
            raise ValueError("keyframe path outside capture")
        rgba = path.read_bytes()
        if "sha256:" + hashlib.sha256(rgba).hexdigest() != record["content_hash"]:
            raise ValueError("keyframe pixels changed")
        image = Image.frombytes("RGBA", (record["width"], record["height"]), rgba).convert("RGB")
        images.append(np.asarray(image.resize(size, Image.Resampling.BICUBIC)))
    rgb = torch.tensor(np.stack(images)).float() / 255
    if normalize:
        rgb = (rgb - torch.tensor([.485, .456, .406])) / torch.tensor([.229, .224, .225])
    return rgb.permute(0, 3, 1, 2).contiguous()


def driver_version():
    import subprocess
    try:
        query = ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader", "--id=0"]
        return subprocess.run(query, capture_output=True, text=True, check=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--profile", choices=["int8", "bf16", "da3-base", "dvlt"], default="int8")
    parser.add_argument("--views", type=int, default=36)
    parser.add_argument("--windowed", action="store_true", help="cover all sampled frames using a shared sparse registration")
    args = parser.parse_args()
    frames = json.loads(args.manifest.read_text())["frames"]
    windows = prediction_windows(frames, args.views, args.windowed)
    records = windows[0]
    width, height = records[0]["width"], records[0]["height"]
    size = model_size(width, height)
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    import torch
    from huggingface_hub import snapshot_download
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("learned preview requires a CUDA device with BF16 support")
    torch.manual_seed(0)
    torch.set_num_threads(min(os.cpu_count() or 1, 5))
    free, total = torch.cuda.mem_get_info()
    budget = min(free - 512 * 2**20, int(.78 * total))
    if budget <= 0:
        raise RuntimeError("insufficient free GPU memory for learned reconstruction")
    torch.cuda.set_per_process_memory_fraction(budget / total)
    model = {"da3-base": DA3, "dvlt": DVLT}.get(args.profile, MAP)
    revision = REVISIONS[model]
    try:
        snapshot = snapshot_download(model, revision=revision, local_files_only=True)
        for name in ("config.json", "model.safetensors"):
            if not (Path(snapshot) / name).is_file():
                raise FileNotFoundError(name)
    except FileNotFoundError:
        snapshot = snapshot_download(model, revision=revision, allow_patterns=["config.json", "model.safetensors"])
    started = time.monotonic()
    if model == DVLT:
        predict = deja_view(snapshot)
    elif model == DA3:
        predict = depth_anything(Path(snapshot))
    else:
        predict = map_anything(snapshot, args.profile)
    torch.cuda.synchronize()
    loaded = time.monotonic()
    stride = max(2, round(max(width, height) / 120))
    grids = []
    elapsed = 0.
    with torch.inference_mode():
        for window in windows:
            images = load_images(args.manifest, window, size, normalize=model != DVLT)
            start = time.monotonic()
            predictions = list(predict(images))
            elapsed += time.monotonic() - start
            grids.append(sampled_grids(window, predictions, stride))
            del predictions, images
    write_predictions(args.output, model, revision + "-" + args.profile, stride, grids)
    print(json.dumps(dict(model=model, revision=revision, profile=args.profile,
                          views=len(frames) if len(windows) > 1 else len(records),
                          windows=len(windows), predictions=sum(map(len, grids)),
                          input_size=size, device=torch.cuda.get_device_name(), driver=driver_version(),
                          cuda=torch.version.cuda, torch=torch.__version__,
                          free_bytes_before_load=free, total_bytes=total, allocator_budget_bytes=budget,
                          load_seconds=round(loaded-started, 3), inference_seconds=round(elapsed, 3),
                          peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                          peak_reserved_bytes=torch.cuda.max_memory_reserved())), file=sys.stderr)


if __name__ == "__main__":
    main()
