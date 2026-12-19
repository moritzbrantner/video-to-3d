# Local room reconstruction, 19 December 2026

## What changed

Studio uses the same local CUDA PatchMatch run. When its geometric depth map has a hole, the grid exporter can also supply the first photometric pass from the same camera and pixel. Rust always prefers positive geometric depth. A replacement reference depth needs two distinct other cameras that agree on parallax, visibility, depth and color. The source maps may also supply photometric depth where geometric depth is missing. This is measured stereo evidence with a risk of correlated errors. A positive geometric reference still needs at least one other view. No generated surface enters the observed GLB.

After validating the evidence, Rust aligns mutually supported vertices, removes overlapping faces and stitches supported seams with the existing merger. The grid path preserves original site indices for texture and mask lookup. It validates the resulting triangle sources before baking. The reported connectivity is measured before the GLB encoder splits vertices by material or object. Studio compares candidate triangle counts before overlap removal and reports the actual exported count separately. This count is a fallback heuristic, not a measure of accuracy.

For another clip, use the normal Studio converter described in the README. No model or case selection is required for geometry. To test another vocabulary set `VIDEO_TO_3D_OBJECT_LABELS` to a comma-separated list and choose a fresh output directory. Tracking shares image features across prompts within a host memory budget and skips directions with no unassigned same-label target. It still processes intervening frames up to the last eligible target in each direction.

Camera registration now discards cameras with fewer than eight unambiguous landmarks before ranking components. It repeats the check when removing a camera breaks tracks, then tries the largest surviving component with a valid seed. The same pruned model feeds stereo. Rust independently rechecks track support, reprojection and parallax. This extends the existing global-mapper check to incremental results.

The Rust camera retries now copy only the solver options. Dense reconstruction reorders references to the original frames instead of cloning RGBA buffers for each camera. The estimator charges the camera poses and index arrays while keeping the 256 MiB budget and the existing over-budget rejection.

## Recent work reviewed

- [SceneAnything](https://research.nvidia.com/labs/rtr/project/sceneanything/) is the closest fit for editing. It divides a scene into objects and checks rendered views. The published examples use large multimodal agents. A fully local deployment on this 8 GiB card remains unverified.
- [GenMap](https://arxiv.org/abs/2612.22925) reports gains in two- and four-view point maps. Its headline 14B model would need about 28 GB for uncompressed 16-bit weights alone. Its benchmark does not establish object editability on a room tour.
- [On-the-Fly S3D](https://arxiv.org/abs/2612.24560) aligns learned depth with camera geometry and checks visibility when fusing semantic evidence on aerial footage. [AnyGS2Mesh](https://arxiv.org/abs/2609.03304) refines depths from Gaussian splats before volumetric fusion. Both motivated testing volumetric fusion here. The local experiment used verified stereo and did not reproduce either paper or their models.

These papers were reviewed, with no new weights integrated. The chosen change targets two measured losses after camera registration and keeps all video local.

## Browser fallback on Trevi

With both native providers unavailable, the original converter exported only a point cloud. Replaying the same 87 browser-decoded 360 × 640 frames with the old and new WASM builds retained 38 camera poses in both. The old planner required 317,670,222 bytes even for one reference and skipped depth. The new planner fit three references into an estimated 244,368,510 bytes. These are conservative budget estimates, not measured process memory. The resulting mesh has 3,106 triangles, of which 3,024 have baked textures. The rest use vertex colors. The unmodified end-to-end Trevi test also verified the downloaded GLB from the rebuilt application with the two sidecars unavailable.

## Paired office evaluation

The pinned 87-frame TUM capture at 360 × 270 yielded 87 registered cameras, 0.56 px mean model reprojection error, 32 stereo views and 1.50 cm camera-center RMSE after a single similarity fit. Both exports used the same images, calibration and PatchMatch workspace. The evaluation uses independent Kinect depths from the official sequence only for scoring. Scale in the exported scene remains arbitrary.

| Measurement | Previous exporter | With depth recovery and seam merge |
| --- | ---: | ---: |
| Exported triangles | 140,894 | 50,236 |
| Largest connected component by triangle count | 4.4% | 60.4% |
| Connected components | 653 | 2,431 |
| Open boundary edges | 33,222 | 38,698 |
| Held-out rays hitting a surface | 70.68% | 73.58% |
| All valid held-out rays within 10 cm | 54.48% | 56.40% |
| Median absolute error on hits | 2.73 cm | 2.90 cm |
| 90th percentile error on hits | 31.16 cm | 31.30 cm |

The denominator is 330,693 valid rays across 83 between-sample views. The result has a larger main surface and many more small fragments. There are still holes, overlaps and depth errors. A discarded volumetric experiment reduced correct coverage to 40.4%. A less restrictive one-source recovery trial before merging reached 57.8% but increased median error to 3.19 cm. The two-source rule recovered 10,067 reference samples and rejected 14,391 single-source proposals before meshing.

A second test reduced the reference stride from four pixels to two on the same images. Correct coverage dropped to 55.07% and the 90th percentile error reached 36.22 cm. The shipped grid spacing stays unchanged.

The office capture was repeated in Chromium 159. All 87 frame hashes and decoded times matched the earlier capture. Only the browser version changed in the receipt. The locked handheld plans also decoded 18 frames each. Keep those plans separate from a Studio default run.

## Object and Blender checks

Local Grounding DINO and SAM 2.1 were run on the 87 office frames. With the terms `dice,globe,teddy bear` the detector recorded 103 observations and seven tracks in 139 seconds of inference. Only three independent surfaces survived the geometric and mask checks. Blender 5.3 imported 48,135 environment faces, 1,760 globe faces, 278 yellow die faces and 63 duck faces. Translating each object independently preserved the other meshes’ world-space vertices. Blender renders showed holes and broken textures, including around the desk.

The last object was automatically labeled as dice. Its projected center lands on the yellow rubber duck in frames 24 and 26. The reviewed Blender copy uses human-readable labels and centered pivots, with the original automatic names preserved as properties. The raw GLB retains the classifier output. Adding `rubber duck` to the vocabulary produced six groups including conflicting labels on the same physical object. Neither run recovered a separate bear mesh. A detector label alone cannot establish identity or completeness.

## Handheld checks

- The hotel retained the same 5 of 18 cameras and exported 7,075 triangles. In Blender the 17-face lamp fragment could move independently. The partial bed and lamp are inadequate for the required editable room.
- The airport had only three landmarks in the fixed 18-frame solve and produced no accepted camera pair. In a separate exploratory run with 120 Studio samples, the temporal mapper found a 23-view component. The full exhaustive comparison was interrupted. Rust rejected the unpruned temporal component. Removing seven weak cameras yielded 16 accepted camera poses, nine stereo views and 364 textured triangles. This is a fragment, with no object separation tested on this run.
- Replaying the saved camera components through the new selection code retained the original office and hotel poses exactly and reproduced the 16 supported airport poses. The fixed airport plan still fails closed.

The updated WASM fallback was also run directly on each set of browser pixels. On the fixed 18-frame hotel clip it accepted three cameras and 680 triangles. The fixed airport clip had zero accepted cameras. On the denser 120-frame airport input it accepted 56 poses and 470 triangles, retaining a single reference texture. Neither airport run recovers the required editable scene.

The three-clip [product acceptance contract](specs/hybrid-room-to-blender-acceptance.md) remains open. Blender import and independent motion of isolated fragments do not establish complete objects or correct scene relationships.

## Reproduction

Use the approved preparation and capture instructions in [real-room native acceptance](specs/real-room-native-acceptance.md). Set `frames` to the keyframes JSON path, `run` to an empty output directory and `tum_dataset` to the extracted TUM RGB-D sequence. The input manifest needs frame indices, dimensions, relative RGBA paths, SHA-256 content hashes and decoded times in seconds. From the repository root, use a fresh working directory for each camera solve. The optional final inventory argument to `colmap-surface` must match the frames.

```bash
cargo build --locked --release -p video-to-3d-cli
tools/colmap-sparse/run.sh "$frames" "$run/registered.json" "$run/work"
model="$run/work/$(cat "$run/work/selected-model.txt")"
heavy --gpu uv run --script tools/colmap-dense/reconstruct.py "$run/work/images" "$model" "$run/stereo" --max-image-size 360
uv run --script tools/colmap-dense/export_grids.py "$run/registered.json" "$model" "$run/stereo" "$run/grids.json"
target/release/video-to-3d colmap-surface "$frames" "$run/registered.json" "$run/grids.json" "$run/observed.glb" > "$run/report.json"
uv run --script tools/colmap-dense/score_surface.py "$run/observed.glb" "$tum_dataset" "$frames"
```

The last command applies only to the matching TUM sequence. For comparison with the previous exporter at `8d98687`, omit the optional `photometric` array from each map and run that revision's CLI on the same poses. The resolved convention sourceRevision was `d3f519264c4de4f086d19a1c704de47fba37c5a4-dirty`.
