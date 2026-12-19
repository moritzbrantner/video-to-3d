# Editable outlines from local segmentation

A camera can see a chair leg even when the reconstructed triangles span both the leg and the background. The outline export uses nearby foreground depth to put the visible leg in 3D. You can move the chair, edit its vertices or keep just its contour. It has no inferred back or thickness.

## Use it

Build [Local Studio](../README.md) with local detection and either dense stereo or learned depth. Select the objects of interest with the existing vocabulary setting. For example, on this workstation with the optional DA3 Base runtime installed, run

```sh
VIDEO_TO_3D_OBJECT_LABELS='pillow,lamp,chair,television,bed,desk' \
VIDEO_TO_3D_LEARNED_| Office source | Valid depth hits | Share of valid rays | Median error on hits | 90th percentile |
| --- | ---: | ---: | ---: | ---: |
| DA3 Base | 5,565 | 1.68% | 2.04 cm | 27.15 cm |
| MapAnything int8 | 5,069 | 1.53% | 2.29 cm | 37.97 cm |
| COLMAP stereo | 7,073 | 2.14% | 1.40 cm | 32.00 cm |

There were 330,693 valid reference depth rays across 83 intermediate views.=da3-base \
VIDEO_TO_3D_BLENDER=/path/to/blender \
heavy --gpu bun run reconstruct hotel.mp4 ./hotel-exports
```

The converter saves `hotel.observed.outlines.glb` and/or `hotel.learned.outlines.glb` when candidates pass. Omitting the Blender executable skips the additional `.blend` files. Studio requests learned depth only when the existing surface has weak coverage. The native `colmap-surface` and `learned-surface` commands accept a matching inventory as their last argument and write a sibling `.outlines.glb`. A pre-existing file is never overwritten.

In Studio expand **3D outlines** for the rejection reasons and frame scores. Compare the source crop with **Inspect 3D outline**, orbit to check depth, then use **Export outlines GLB** for the whole group. In Blender, select a Review mesh to move an object. Its Outline child is an editable line mesh. Hide the parent surface in the viewport to inspect the edges. Loose edges do not appear in a standard final render. The two meshes share motion but editing vertices on one does not deform the other.

## What qualifies

- Reuse the local Grounding DINO and SAM 2.1 inventory, its frame hashes, the registered camera path and the accepted foreground points. No extra inference or class template is required. Change the prompt list for another subject. New segmenters must supply the same validated masks and track identities.
- Keep unambiguous stationary groups with confident, consistent masks in at least two localized views. Choose the largest mask before scoring, breaking ties by earlier frame. Keep the nearest foreground samples per pixel within the existing 10% front depth band. Require at least six distinct anchor pixels.
- Propagate depth only along connected foreground pixels for up to 15% of the larger box dimension, bounded to 4–32 steps. Leave holes, unsupported islands and distant areas empty. Mesh only fully supported cells, coarsening large masks at 32,768 pixels. Require at least half the mask area to survive. Sample colors inside the foreground, cancel shared edges and slightly smooth boundary steps before scoring.
- Pass each inferred surface through the shared evidence contract as generative completion. Reproject triangles into the other usable camera positions. More than half the checked frames must have at least 40% silhouette intersection over union. Each frame votes at most once. These masks already contributed to object association, so this check measures consistency only.
- Keep the original and catalog exports unchanged. The separate file carries the detector and depth provider, inventory hash, original camera evidence, object and observation IDs, scores, and review flags. It is excluded from observed geometry. The outline file has a one-million-triangle budget. An export error leaves the primary surface available.

## Replay and limits

The [input clips and depth settings](learned-depth-results-2026-12-19.md) and [object prompts](object-catalog-results-2026-12-19.md) were reused. The two handheld clips use provider camera paths. The office uses registration from COLMAP. Counts refer to proposed groups, which can include a split track or a mistaken label.

| Clip | DA3 Base | MapAnything int8 | COLMAP stereo |
| --- | --- | --- | --- |
| Hotel | 4 of 8 | 1 of 4 | Not evaluated |
| Airport | 5 of 8 | 3 of 4 | Not evaluated |
| Office | 2 of 3 | 1 of 2 | 3 of 3 |

The denominator counts eligible stationary groups before the depth and projection checks. The hotel DA3 export includes a chair, a pillow, a lamp and a television. The airport export includes a stroller, a bin and three groups labeled suitcase. The office export includes a globe and a small red object. Blender 5.3 reopened all three DA3 scenes with 36 camera poses each. Moving each of the 11 meshes preserved the alignment of its edges and left other objects in place. The three office scene files and their catalog variants matched their pre-outline versions byte for byte.

The hotel chair retains much of its shape but parts of the legs are missing. The office detector labeled a small red object “dice”. A matching outline can still have the wrong name. A narrow viewpoint change can hide depth errors, and a foreground surface seen from behind can look like a cutout.

## Independent office depth check

Run the existing TUM evaluator with the outline flag. Omit `--learned` for the stereo file.

```sh
uv run --script tools/colmap-dense/score_surface.py --outlines --learned \
  office.outlines.glb DATASET keyframes.json
```

| Office source | Valid depth hits | Share of valid rays | Median error on hits | 90th percentile |
| --- | ---: | ---: | ---: | ---: |
| DA3 Base | 5,565 | 1.68% | 2.04 cm | 27.15 cm |
| MapAnything int8 | 5,069 | 1.53% | 2.29 cm | 37.97 cm |
| COLMAP stereo | 7,073 | 2.14% | 1.40 cm | 32.00 cm |

There were 330,693 valid reference depth rays across 83 intermediate views.

The scorer checks only the open faces, excluding line primitives. It compares with Kinect measurements at camera times between the input frames. Occluded objects and missing room geometry affect these errors. The three exports contain different subsets of objects. Their hit errors do not measure shape completeness or whole-room accuracy.

Shared convention sourceRevision was `d3f519264c4de4f086d19a1c704de47fba37c5a4-dirty`.
