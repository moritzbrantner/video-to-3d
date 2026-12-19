# Local object catalog review, 19 December 2026

The catalog produced one useful replacement in the office clip. It turned the yellow die's fragment into an independently editable closed mesh. It produced no suggestions on either handheld clip. [Three-video product acceptance](specs/hybrid-room-to-blender-acceptance.md) remains open.

## Use it

Local Studio checks the stationary object groups found in a native stereo surface or a learned estimate. It needs matching detection masks. The default room vocabulary includes box, cabinet, monitor and keyboard. For other subjects, set the prompts before starting Studio or the converter. A custom list replaces the defaults. This example uses the office prompts with the optional [DA3 setup](../README.md).

```sh
VIDEO_TO_3D_OBJECT_LABELS='dice,globe,teddy bear' \
VIDEO_TO_3D_LEARNED_DEPTH=da3-base \
VIDEO_TO_3D_BLENDER=/path/to/blender \
heavy --gpu bun run reconstruct office.mp4 ./office-exports
```

Open the catalog summary for the mask scores and rejection reasons. Compare **Inspect shape** with **Original fragment** from the reserved camera, and check the source crop. The labels come from a detector and can be wrong. The review GLB contains every proposed replacement for that surface. Exporting the original remains available.

The converter writes `office.observed.catalog.glb` and/or `office.learned.catalog.glb` only when proposals pass. The Blender option also packs the corresponding `.catalog.blend` files. The underlying `colmap-surface` and `learned-surface` CLI commands take an inventory as their last argument and write a sibling `.catalog.glb` next to the requested GLB. The JSON report includes `catalog` when groups were checked and `catalog_error` if an optional export fails. Existing files are protected.

## How a suggestion qualifies

1. Reuse the mask consistency, ambiguity, stationarity and exclusive triangle assignment checks. Require at least three reliable camera observations. A label selects one or more possible families.
2. Build a welded convex mesh in Rust and validate it as generative completion. Fit position, rotation and uniform scale against at most eight fitting views. For thin displays and signs, estimate proportions from the primary fitting view. Prefer triangulation and use foreground depth for unstable intersections only with a measurable camera baseline.
3. Refine the projected triangle silhouette on the fitting views while penalizing mask and depth contradictions. Rank candidate families on fitting evidence. The reserved mask stays out of pose optimization and family ranking. The detector, grouping, camera solution and input surface can use the entire sequence, so this is a fit check on existing observations.
4. Require at least two fitting masks with 512 foreground pixels each. Apply the shared placement checks to front-facing samples in every available view. Require at least 55% intersection over union on the reserved mask and a gain of at least five percentage points over the original fragment.
5. For each vertex, sample the most front-facing fitting observation within its mask. At least 12 vertices must have comparable colors on the reserved view. The median of their mean absolute RGB channel errors must be at most 45 out of 255. Fill unseen vertices with the per-channel median. This invents no fine detail on the back. Color sampling can still pick up occluders.
6. Keep the original file. In the review copy replace only the matched mesh, preserve the object ID and semantic inventory hash, and mark the node `catalog_object_surface` with `geometry_origin=generative_completion` and `needs_review=true`. Inspect the fit record for observation IDs, frame indices, scores and camera. Blender names suggestions with a Review prefix. The scene has mixed provenance. Supporting surfaces, collisions, hidden sides and true dimensions remain unverified.

The current profiles cover spheres (balls and globes), rounded cubes (dice and boxes), standing and flat cushions, upright cases (luggage and cabinets), cylindrical bins and thin panels (displays, signs and keyboards). Several terms can match more than one profile. A cabinet suggestion only approximates the outer shell.

The catalog adds CPU work after depth reconstruction and requires no additional weights. To extend it, add a profile in [object_catalog.rs](../crates/video-to-3d-core/src/object_catalog.rs) with detector terms, relative depth, width and height, and two exponents controlling curvature. Reuse the same checks, topology test and review export. Concave or articulated objects such as chairs need another shape representation. A box with a chair label would be misleading.

## Measured results

The [input clips, inventory prompts, model revisions and GPU settings](learned-depth-results-2026-12-19.md) are unchanged. The office uses the 87-frame TUM registration, focused prompts and 36 learned views on an RTX 3060 Ti with 8 GiB. Each row compares the same yellow die on zero-based frame 7. The depth columns count **all** valid rays within 10 cm of independent Kinect depth in the 83 intervening frames, out of 330,693. The catalog was developed on these clips, so the results are exploratory.

| Office source | Fragment mask IoU | Review mask IoU | Median RGB error | Original depth count | Review depth count |
| --- | ---: | ---: | ---: | ---: | ---: |
| COLMAP stereo | 81.1% | 91.3% | 27 | 186,507 | 186,549 |
| MapAnything int8 | 76.7% | 90.9% | 25 | 216,453 | 216,477 |
| DA3 Base | 80.2% | 92.0% | 25 | 221,451 | 221,491 |

The DA3 mesh changes from 158,011 to 160,049 faces. A 314-face fragment becomes a 2,352-face rounded cube. The overall 10 cm score moves from 66.97% to 66.98%. Three fewer rays intersect the surface. Better silhouette coverage for this object has little effect on room completeness.

Blender 5.3 reopened all three office review files. The checks verified face totals, packed textures, each source camera's position and viewing direction, centered pivots and isolation when moving an object and editing a vertex. The original DA3 file returned by Local Studio matched the earlier export byte for byte. The Blender edit checks establish mechanical editability only.

An early trial also suggested a die on a small red object with a central hole. Its outline and color passed despite the incorrect detector label. The two fitting images lacked enough foreground pixels and the new detail check rejected it. The original mislabeled fragment remains in the source data. The globe fit lost silhouette coverage. In the hotel, one pillow already covered 91.5% of its mask and another failed placement checks. At the airport, the sign rose from 5.6% to 60.6% overlap but too many projected vertices missed the fitting masks. Neither clip had a passing proposal. Keep these negatives when evaluating new profiles.

To repeat the geometry comparison, use the same TUM dataset, keyframes and inventories as the linked measurements. Run the existing scorer on both exports. Omit `--learned` for stereo. The explicit catalog flag includes the generated geometry and checks the visual face count.

```sh
uv run --script tools/colmap-dense/score_surface.py --learned office.glb DATASET keyframes.json
uv run --script tools/colmap-dense/score_surface.py --learned --catalog office.catalog.glb DATASET keyframes.json
```

Shared convention sourceRevision was `d3f519264c4de4f086d19a1c704de47fba37c5a4-dirty`.
