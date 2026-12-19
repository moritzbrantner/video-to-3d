# Camera coverage and local Gaussian splatting

We tested three different questions on an RTX 3060 Ti with 8 GB. Measured depth accuracy and rendered appearance are separate goals. The splat is a visual experiment outside Studio. It supplies no geometry to the observed or editable mesh.

## Can we reconstruct the drone tour?

For the [Hover North flight](https://www.youtube.com/shorts/M5ASrBPXnm0), the default local sampling plan covered most of the 84-second clip at 360 × 640. The selected COLMAP reconstruction registered 35 of 120 frames with 788 unambiguous tracks. That leaves too much of the house disconnected for a continuous walkthrough.

We tried one 10.5-second kitchen shot at 10 fps, removed the blurred padding and increased analysis resolution to 720 × 1024. COLMAP registered 106 of 106 frames with 3,996 unambiguous tracks and 0.63 px mean reprojection error. This changes time span, frame density, resolution and crop together. We cannot assign the improvement to one variable.

[Brush 0.3.0](https://github.com/ArthurBrussee/brush/releases/tag/v0.3.0) optimized 68,294 Gaussians from 4,680 initial sparse points. We reserved every eighth sorted RGB image starting at index zero during optimization. All images contributed to the camera solve and sparse initialization. The score uses mean squared error over RGB channels on the 0–255 scale, averaged over 14 equal-size images before conversion to PSNR. It measures interpolation along this route, with no independent ground truth for arbitrary viewpoints.

| Training steps | RGB PSNR |
| ---: | ---: |
| 1,200 | 25.11 dB |
| 2,400 | 27.67 dB |
| 3,600 | 28.99 dB |
| 4,800 | 30.90 dB |

The oven, backsplash and cabinetry remain recognizable around the reference camera. We shifted the viewer sideways while preserving direction at an 83° field of view. At 28% of median reference landmark depth, the foreground island stretches in one direction and a translucent obstruction fills much of the opposite view. No metric scale is known. A second view of those occluded surfaces would be the most informative next capture.

For comparison, the 87-frame TUM office reached 23.12 dB on 11 reserved RGB images at 9,000 steps. That run used the original sparse coordinate system, 360 × 270 images, 400,000 maximum splats and growth through step 6,750. This is a different scene and training budget. Scores use Brush renders before viewer compression. The office viewer drops view-dependent color for faster packing.

### Reproduce a local shot

Use an existing local video, Bun dependencies, Playwright Chromium, uv and the Brush CLI. Use a new directory for each run. The arguments after the input and output are start time in seconds, fps, frame count, width and height. Choose an aspect ratio matching the usable image. The sampler center-crops before rescaling and rejects repeated decoder timestamps. For this 1080 × 1920 source it removes 192 rows from each end. Use an unpadded landscape video's native aspect ratio to keep the whole frame.

```bash
run="$PWD/target/splat-trial"
mkdir "$run"
heavy --gpu bun tools/gaussian-splat/sample.ts "$video" "$run/frames" 7.3 10 106 720 1024
UV_PYTHON=3.12 tools/colmap-sparse/run.sh "$run/frames/keyframes.json" "$run/registered.json" "$run/work"
uv run --script tools/gaussian-splat/prepare.py "$run/work" "$run/scene" --frame 48 > "$run/preparation.json"
mkdir "$run/exports"
heavy --gpu brush_app "$run/scene" --total-steps 4800 --max-splats 240000 \
  --max-resolution 1024 --refine-every 100 --growth-stop-iter 3600 --sh-degree 2 \
  --eval-split-every 8 --eval-every 1200 --eval-save-to-disk --export-every 1200 \
  --export-path "$run/exports"
uv run --script tools/gaussian-splat/score.py "$run/scene/images" "$run/exports/eval_4800"
npm install --ignore-scripts --prefix "$run/viewer" @playcanvas/splat-transform@3.13.1
tools/gaussian-splat/viewer.sh "$run/viewer" "$run/preparation.json" "$run/exports/export_4800.ply" "$run/view.html"
```

Preparation copies just the selected sparse model and its numbered images, using the nearest registered frame to the requested index as the origin. Pick a well-supported central view. This rotates and translates the appearance experiment into its own coordinates. Keep the original model and reference identity for any future alignment. The viewer opens locally with WebGL. Use R to reset. If CPU compression takes too long on larger exports, add `--filter-harmonics 0` after the input PLY in the splat-transform invocation to trade view-dependent color for packing speed. Keep the original PLY.

## Does changing height help?

The synthetic room has a cabinet, crate, stool and ball. All arms start with the same 18 RGB frames. Both return passes use the same staggered horizontal positions, looking toward the scene. The lower pass descends 65 cm over the first three return frames. DA3 Base estimated its own cameras. We fit one similarity transform to camera poses alone, then compared first mesh intersections with analytic depth at 27 unseen cameras spanning three heights. Missing intersections count as wrong.

| Capture | Frames | Within 10 cm, all 123,930 rays | Within 10 cm, 46,171 object rays |
| --- | ---: | ---: | ---: |
| Outbound only | 18 | 32.85% | 86.72% |
| Same-height return | 36 | 31.01% | 82.25% |
| Lower return | 36 | 63.69% | 95.87% |

One synthetic scene supports testing a second height on a real capture. The 65 cm offset is a test condition, with no claim that it is optimal. Keep the same furniture and lighting, move slowly around the foreground objects and keep common textured features visible during turns.

```bash
cargo build --locked --release -p video-to-3d-cli
cargo build --locked --release -p video-to-3d-core --example synthetic_room_fixture
room=target/capture-study
target/release/examples/synthetic_room_fixture "$room" capture-study
for arm in single level lower; do
  d="$room/$arm"
  VIDEO_TO_3D_LEARNED_DEPTH=da3-base heavy --gpu tools/learned-depth/run.sh "$d/keyframes.json" "$d/scene.glb" > "$d/report.json"
done
uv run --script tools/colmap-dense/score_capture.py "$room"
```

## Can more registered frames fit in 8 GB?

We used the [same TUM office sequence and registration](observed-surface-results-2026-12-19.md#reproduction) for each pair. The baseline uses 36 evenly spaced frames. The alternative uses three overlapping batches of 36 starting at 0, 26 and 51. Rust selects one prediction per frame, favoring the largest distance to the batch boundary. It requires landmark scale from the shared registration for every frame. Up to 36 evenly spaced references supply triangles and the other views are available for validation. Each result was scored at the same 83 intermediate Kinect views with 330,693 valid rays. The percentage counts misses as failures. Median and 90th percentile errors cover hits only.

| Provider | Unique frames | Within 10 cm | Median | 90th percentile | Inference | Peak allocated by PyTorch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DA3 Base | 36 | 66.97% | 4.11 cm | 28.26 cm | 2.16 s | 3.49 GiB |
| DA3 Base | 87 | 68.65% | 4.50 cm | 40.26 cm | 5.54 s | 3.49 GiB |
| MapAnything int8 | 36 | 65.45% | 4.56 cm | 29.16 cm | 12.13 s | 4.37 GiB |
| MapAnything int8 | 87 | 69.86% | 5.08 cm | 32.89 cm | 36.05 s | 4.37 GiB |

Additional coverage came with larger errors on some surfaces. This option stays off by default. Inference excludes model loading and mesh export. Peak allocation excludes driver and other process memory. To repeat after [setting up the local providers](../README.md#optional-reconstruction-on-an-8-gb-gpu), set `frames`, `run` and `tum_dataset` as in the TUM reproduction instructions.

```bash
for profile in da3-base int8; do
  for windows in 0 1; do
    out="$run/$profile-$windows"
    VIDEO_TO_3D_LEARNED_DEPTH="$profile" VIDEO_TO_3D_LEARNED_WINDOWS="$windows" \
      heavy --gpu tools/learned-depth/run.sh "$frames" "$out.glb" --registration "$run/registered.json" > "$out.json"
    uv run --script tools/colmap-dense/score_surface.py --learned "$out.glb" "$tum_dataset" "$frames"
  done
done
```

Resolved convention sourceRevision was `d3f519264c4de4f086d19a1c704de47fba37c5a4-dirty`.
