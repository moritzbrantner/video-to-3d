# Local learned surfaces on the RTX 3060 Ti, 19 December 2026

Both tested models fit the 8 GiB card. Depth Anything 3 Base gave the best accuracy on the office sequence and took about two seconds for inference alone. Studio defaults to the approved MapAnything family with compressed weights. The faster alternative is an explicit choice. These are experimental profiles. The [three-clip acceptance requirements](specs/hybrid-room-to-blender-acceptance.md) remain open.

## What runs

The browser samples the video locally. Studio tries classical reconstruction first. For at least three sampled frames, it requests a separate estimate if fewer than one third of the frames have registered cameras, fewer than two reference images contribute faces, or fewer than two thirds of the native grid sites contribute verified points. This last ratio measures sampled sites, not visible scene area. Missing native coverage statistics alone do not trigger inference. A failed estimate leaves any classical result available. No missing runtime causes a provider switch or remote inference.

The provider processes up to 36 uniformly spaced images together. Inputs use at most 972 patches of 14 × 14 pixels per view. This is the largest joint view count tested here. The runtime caps the PyTorch allocator at the smaller of 78% of device memory and current free memory less 512 MiB. This cap excludes other allocations, including the CUDA context. More concurrent GPU work can still cause failure.

Rust binds each depth map to the original RGBA bytes, validates the poses, and uses the median predicted focal length for a fixed centered camera. If matching COLMAP registration is available, each selected view needs at least 12 accepted sparse landmark depth ratios with a strict majority within 10% of the median. Only a complete set replaces the predicted poses and scales. A valid but insufficient registration leaves the entire estimate in the model's frame. Invalid receipts fail validation.

The grid verifier compares each reference against up to four nearby views. A proposal needs resolvable parallax, agreement within 8% in depth, reprojection within one grid cell and a summed RGB difference no greater than 105. Adjacent predictions share a model and can share errors. The evidence view, face checks, seam merger, texture baker and object partitioner preserve learned provenance. The exported estimate carries a distinct root, camera authority and material metadata. It cannot certify metric scale, fill unseen backs of objects or upgrade the observed geometry. Consult the status line for the model, camera source, accepted textured triangles, object groups, connectivity and dominant rejection.

## Models and recent research

- [MapAnything Apache](https://huggingface.co/facebook/map-anything-apache), Apache 2.0, checkpoint `00f9c245bbcb60522d1ed7f9e9d88462c6e3f38a`, [code](https://github.com/facebookresearch/map-anything/tree/3d10cf7a3016fc0f9bb13a071ee66c47b10be0d9). The int8 profile stores linear weights in the encoder and information-sharing network as signed bytes with one scale per output channel. It reconstructs a BF16 weight matrix for the current layer. Output heads and normalization stay uncompressed. Activations use mixed precision. This saves weight memory without requiring an INT8 matrix multiplication kernel.
- [Depth Anything 3 Base](https://huggingface.co/depth-anything/DA3-BASE), Apache 2.0, checkpoint `f4a6c9b3c95e41c82048423d3493a81ec3fa810e`, [code](https://github.com/ByteDance-Seed/Depth-Anything-3/tree/3d835ec1a5802d64a8b8b15f817a1ab54809bfe4). The smaller network fits using mixed precision. It predicts multiple views jointly, including the camera poses.
- Both tested model families predate this six-month search window. Recent work includes [LoG-VGGT](https://arxiv.org/abs/2609.21437) on temporal context and [VG3R](https://huggingface.co/Jingong/VG3R) on adapting video models to estimate depth and cameras. [FGQ](https://github.com/ypzhng/FGQ) documents task-specific sensitivity to low precision. None of these alternatives or 4-bit checkpoints was benchmarked here. The measured 8-bit fit removed the need to reduce precision further.

## Measurements

GeForce RTX 3060 Ti 8 GiB, Python 3.12.13, PyTorch 2.15.0+cu132, CUDA BF16, 36 RGB images at 504 × 378 per forward pass, no out-of-memory errors. MapAnything used memory-efficient inference with minibatch size one. Device figures are total GPU memory used sampled by `nvidia-smi` every 200 ms during each isolated inference run. They include desktop usage and can miss short peaks. Times are single runs with cached weights. Loading includes image preparation. Timings exclude video sampling, detection, the classical solve, Rust meshing, packaging and Blender.

| Clip | Profile | Load (s) | Inference (s) | Peak device (MiB) | Textured faces | Object groups | Faces assigned to objects |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Office, anchored | int8 | 21.26 | 12.03 | 5,637 | 153,756 | 2 | 1,401 |
| Office, anchored | da3-base | 1.36 | 2.02 | 5,019 | 157,996 | 3 | 1,905 |
| H1 hotel | int8 | 21.69 | 11.77 | 5,631 | 140,863 | 4 | 1,977 |
| H1 hotel | da3-base | 1.39 | 2.04 | 5,004 | 166,375 | 8 | 5,368 |
| H3 airport | int8 | 29.22 | 12.43 | 5,685 | 148,047 | 3 | 234 |
| H3 airport | da3-base | 1.35 | 2.05 | 5,019 | 194,658 | 8 | 653 |

An 18-view office comparison measured PyTorch peak allocated memory of 4,384,278,528 bytes for BF16 linear weights and 3,254,355,968 bytes for int8. The 36-view int8 peak was 4,696,944,640 bytes and DA3 reached 3,749,522,944 bytes. Device usage and PyTorch allocation measure different things.

The office used the [same 87 decoded images and registration as the stereo comparison](observed-surface-results-2026-12-19.md), 360 × 270. The office inventory used focused object prompts. The handheld experiments selected 36 of the 120 Studio samples at 640 × 480 and detected objects on those 36, with focused labels. H1 used pillow, lamp, chair, television, bed and desk. H3 used trash can, fire extinguisher, stroller, suitcase and sign. Separate runs of the full converter can produce different inventories. A group can be a tiny fragment or a duplicate identity. In particular, less than 1% of the airport mesh belongs to any object group. No independent metric depth was available for H1 or H3.

## View-count sweep and model confidence, 21 December 2026

Same card, NVIDIA driver 595.112.07, CUDA 13.2, PyTorch 2.15.0+cu132. Before each load, PyTorch reported 6.24 to 6.29 GB free of 8.22 GB, and the allocator budget was 5.71 to 5.75 GB. The desktop used about 1,710 MiB before every run, and the device peaks include it. Input: 36 uniformly spaced frames of the tracked `trevi.webm` canary, decoded at 360 × 640 and resized to 280 × 504 for the model. Each row is one isolated inference with cached weights, followed by `learned-surface` with no registration or inventory. The view limit selects evenly spaced frames from the 36. The provider needs at least three views, so two views were not run. Every row succeeded. None ran out of memory.

| Profile | Views | Load (s) | Inference (s) | Peak device (MiB) | PyTorch peak allocated (bytes) | Accepted checks | Model below 0.5 | Textured faces | Pieces |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MapAnything int8 | 3 | 31.64 | 1.41 | 3,609 | 1,947,113,984 | 1,401 | 100% | 1,377 | 70 |
| MapAnything int8 | 4 | 23.18 | 1.12 | 3,845 | 2,004,268,032 | 5,757 | 100% | 5,254 | 187 |
| MapAnything int8 | 8 | 21.51 | 1.93 | 3,992 | 2,232,884,224 | 48,882 | 77% | 24,570 | 619 |
| MapAnything int8 | 16 | 21.52 | 3.63 | 4,600 | 2,690,116,608 | 162,803 | 79% | 47,763 | 1,595 |
| MapAnything int8 | 36 | 21.57 | 8.30 | 5,882 | 3,873,587,200 | 487,790 | 78% | 70,460 | 4,286 |
| DA3 Base | 3 | 1.49 | 0.76 | 2,977 | 1,019,831,808 | 3,852 | 40% | 4,038 | 124 |
| DA3 Base | 4 | 1.05 | 0.75 | 3,188 | 1,179,075,584 | 11,972 | 34% | 10,893 | 337 |
| DA3 Base | 8 | 1.05 | 0.82 | 3,928 | 1,816,051,712 | 84,621 | 33% | 45,074 | 898 |
| DA3 Base | 16 | 1.06 | 1.00 | 4,277 | 2,133,936,128 | 274,503 | 33% | 80,735 | 2,658 |
| DA3 Base | 36 | 1.05 | 1.58 | 5,097 | 2,918,233,088 | 722,581 | 31% | 127,151 | 7,194 |

On this clip, 36 views remains the largest tested setting, with at least 2.3 GiB of device headroom. Accepted checks count each reference sample once per source view that verified it. The surfaces are disconnected and are not checked against independent geometry. Trevi has no depth truth, so these rows show fit and the share of Rust-accepted geometry, not accuracy.

Both providers emit a per-pixel `1 + exp(x)` confidence. The adapter maps it to `1 - 1/c` in [0, 1) and sends one value with each depth sample. DVLT reports none. Rust rejects values outside [0, 1], a length mismatch, or a batch where only some views carry confidence. Confidence never admits a sample or changes acceptance. For an accepted sample, Rust multiplies the existing agreement score by the lower confidence of the two depth predictions. Learned points therefore remain at or below 0.5, and doubted samples drop further, including below the coarse-collision floor of 0.15. `diagnostics.model_confidence` and `verification.accepted_low_model_confidence` report this, and Studio's status line states the share. The 0.5 reporting cut-off is not a calibrated probability. MapAnything scores most accepted samples below it, so the share compares runs of one model and cannot rank the two models.

## Held-out office geometry

A camera-based similarity alignment maps each export to the TUM trajectory solely for evaluation. The independent Kinect depths never enter inference, alignment to sparse landmarks or meshing. Raycasting used 330,693 valid depth samples from 83 frames between the original sampled frames. Misses count against the 10 cm score. Hit errors only include rays that intersect the mesh.

| Surface | Hit rate | All valid rays within 10 cm | Median hit error | 90th percentile hit error |
| --- | ---: | ---: | ---: | ---: |
| Stereo | 73.58% | 56.40% | 2.90 cm | 31.30 cm |
| MapAnything int8, self-calibrated | 82.71% | 49.25% | 7.75 cm | 69.13 cm |
| MapAnything int8, anchored | 89.06% | 65.45% | 4.56 cm | 29.16 cm |
| DA3 Base, self-calibrated | 89.78% | 65.67% | 5.28 cm | 34.16 cm |
| DA3 Base, anchored | 90.89% | 66.97% | 4.11 cm | 28.26 cm |

Stereo still has the lowest median error on hits. The anchored DA3 office mesh contains 3,360 disconnected pieces and 62,314 boundary edges. It captures more of this scene, with visible gaps and inaccurate edges. The local converter also produced both an observed GLB and a separate DA3 GLB from the 120-sample airport video with the native camera and detection services deliberately unavailable. That run had 470 observed triangles and 194,658 textured learned triangles with no separately detected objects.

## Blender checks

The offline airport conversion with the same two services disabled also produced the observed GLB, a MapAnything int8 GLB and a packed Blender file. The latter had 148,128 faces and no object groups. Blender 5.3 reopened that file and the six separate test exports in the table. The checks compared face totals, verified packed images, tested all 36 camera positions and viewing directions per file, and rendered a source view. For each of the 28 object groups across the six exports, moving the group and editing a vertex left the other meshes unchanged. This tests edit isolation only. One airport suitcase group had just two faces. Glare, moving people and thin structures remain visibly problematic.

The GPU trials used a development checkout that also included earlier TripoSR work. After separating the changes from that work, replaying the saved proposals for the anchored DA3 office, int8 hotel and DA3 airport gave byte-identical GLBs and diagnostics. The other three combinations were not replayed on the isolated branch.

Source credits for these local, transformed test outputs are the TUM RGB-D benchmark, Freiburg 3 long office household ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), Andrew Mason's Porto Santo Maria hotel-room tour and Obakeneko's Waiting room of Noi Bai International Airport on Wikimedia Commons (both [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)). See [the fixture identities and source records](DECISION-ATLAS.md) and [the approved clips](https://github.com/moritzbrantner/video-to-3d/issues/74).

## Reproduce or extend

From the repository root, follow the [converter setup](../README.md#optional-reconstruction-on-an-8-gb-gpu). The selected checkpoint downloads on first use. After caching, use `HF_HUB_OFFLINE=1` for offline Hugging Face access. Set `VIDEO_TO_3D_LEARNED_DEPTH` to `int8`, `bf16`, `da3-base` or `0` for disabled Studio inference. The BF16 control was measured at 18 views only. With a saved keyframe manifest and matching registration and inventory, use a fresh destination.

```bash
VIDEO_TO_3D_LEARNED_DEPTH=da3-base heavy --gpu tools/learned-depth/run.sh \
  "$frames" "$run/estimate.glb" --registration "$run/registered.json" "$inventory" > "$run/report.json"
heavy --gpu "$blender" -b --factory-startup --python-exit-code 1 \
  --python tools/blender/open_surface.py -- "$run/estimate.glb" "$run/estimate.blend"
uv run --script tools/colmap-dense/score_surface.py --learned "$run/estimate.glb" "$tum_dataset" "$frames"
```

Omit the registration pair for model-only inference and the final inventory argument for an unpartitioned mesh. The score command applies only to the matching TUM fixture. The Blender utility also accepts native stereo grids exported with calibration. It preserves the sampled frame indices on the timeline, offset by one for Blender, and interpolates between poses. The timeline is for camera inspection and does not reproduce video playback timing.

To evaluate a new provider, adapt its local predictions to the camera-to-world poses, intrinsics, positive Z-depth, validity masks and optional confidence in `tools/learned-depth/infer.py`. Use the shared `write_grids` adapter and `learned-surface` command, keeping the model and revision explicit. Test invalid frames and reprojection in Rust and repeat the same held-out measurements. Run the Python grid tests with the inference environment to include the torch and NumPy checks. The resolved convention sourceRevision was `d3f519264c4de4f086d19a1c704de47fba37c5a4-dirty`.
