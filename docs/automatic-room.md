# Automatic room reconstruction

Run a continuous, overlapping shot through the native tools from the repository root. This is separate from the Studio workflow. The command needs no hand-drawn masks, marked landmarks, room dimensions, camera origin, object list or placement file.

```bash
bun run room out/my-run --video /path/to/room.mp4
```

Open `out/my-run/library/index.html` in a browser. Each card includes an isolated render, a GLB and a crop of the check frame. Open **Explore in 3D** to switch between the trained appearance and the inferred furnished and empty scenes. Select a layer name to isolate it. The evidence section lists discarded tracks and reasons. Blender scenes and GLBs use independent assembly roots. Moving a root moves its whole assembly.

## Requirements and inputs

Use the repository's Rust and Bun setup, Playwright Chromium, Python 3.11 or newer, uv with access to Python 3.12, npm, a CUDA-capable GPU and Blender with Cycles. We used Blender 5.3.1. Set `BLENDER` to an executable path if needed. Install Brush 0.3.0 or set `BRUSH`. With neither configured on Linux x86-64, the runner downloads the pinned release archive, checks the archive and executable hashes, and caches the executable and license. The pinned semantic sidecar acquires weights on first use. All video processing stays local. On workstations with `heavy`, the runner locks each GPU operation individually. Start the runner outside that lock.

The runner takes up to 80 frames at 8 fps by default, preserving aspect ratio with a maximum long edge of 1024 pixels. A crop requires both width and height. In that case the requested span must fit the video. Use at most 120 frames and include lateral camera movement. Each object needs at least four registered masks. The runner reports missing GPU, unsuitable registration, missing tracks or failed fitting. It never falls back to the manually authored layout.

By default, detection combines the vocabularies in [the room catalog](../profiles/room-catalog.json). Narrow the search with `--profile kitchen`, `--profile furniture` or `--profile tabletop`. Repeated `--prompt` arguments replace the vocabulary. Labels control what the detector looks for. They need no corresponding model. To bypass all object templates, including known ones, use the following command.

```bash
bun run room out/study --video /path/to/study.mp4 --silhouettes --prompt armchair --prompt vase
```

For the [Hover North flight](https://www.youtube.com/shorts/M5ASrBPXnm0), we selected the same 10.5 seconds and center crop used in the earlier [capture experiment](capture-and-splats-2026-12-19.md).

```bash
bun run room out/flight --video /path/to/M5ASrBPXnm0.mp4 \
  --profile kitchen --start 7.3 --fps 10 --frames 106 --width 720 --height 1024 --samples 20
```

Use a new directory for each run. After training, reuse the five evidence files and directories from one solve to regenerate a library without repeating detection or splat training.

```bash
run=out/flight
bun run room out/replay --evidence "$run/frames/keyframes.json" \
  "$run/registered.json" "$run/inventory.json" "$run/scene" "$run/exports/export_4800.ply"
```

The replay uses the existing detections, so changing the search vocabulary requires a new detection run. Add `--silhouettes` to the replay command to compare both methods with identical masks and cameras. The runner validates frame hashes, camera alignment and the layout identity. A PLY file alone cannot prove which cameras trained it. Supply the matching export. A gallery includes source crops and an offline viewer includes the splats. Treat them as derived footage.

## Where the furniture comes from

COLMAP estimates camera poses from sampled pixels. Rust checks the registration and triangulated tracks through the evidence boundary, estimates orthogonal room directions, and aligns all poses with the Brush scene. Grounding DINO and SAM 2.1 detect and track masks on up to 18 evenly spaced samples. Brush supplies the Gaussian appearance layer. The [Blender export and review tools](reviewed-room-layers.md) give each object an independent root, an isolated GLB and a corresponding layer in the furnished scene.

**Shape from masks.** For a label without a model, Rust reserves the middle mask for checking. It can discard strongly foreshortened strips at either end of the fitting sequence when their aspect ratio differs from the median by more than a factor of 1.9. At least three fitting views must remain and they must span the original check frame. The review lists excluded frame numbers. Genuine changes in appearance or viewpoint can also trigger this heuristic.

**Carved volume.** Rust intersects the visible mask volumes in the registered camera frame. Landmarks, triangulated rays and image patch matches constrain depth. The [carver](../crates/video-to-3d-core/src/multi_view_objects.rs) extracts a triangle surface and relaxes the grid edges before validating the placement. Two overlapping volumes can stay separate if their actual masks are substantially disjoint in at least two fitting views. The [surface exporter](../crates/video-to-3d-core/src/multi_view_objects/export.rs) tests visibility against projected triangles and samples colors from fitting frames. Missing colors propagate along mesh edges. Unsampled disconnected components stay neutral. This procedure can lose concavities, exaggerate depth and produce rough edges. A silhouette cannot reveal hidden parts or door construction.

**Straight sides.** The [plane fitter](../crates/video-to-3d-core/src/room_layout/hull/planar.rs) also tests a closed rectangular solid in each room direction. At least six registered landmarks must support the front across both dimensions. They need actual feature observations in fitting frames and projection inside at least two thirds of the fitting masks. Oblique views constrain the remaining edges. A broad parallel patch behind the object can suggest its back if the resulting solid still passes the fitting checks. The review marks the depth as uncertain when no such patch supports it.

**Outline fit.** When a face lacks enough support or loses to the carved volume, the [outline fitter](../crates/video-to-3d-core/src/room_layout/hull/contour.rs) samples 32 directions around each fitting mask. It ignores contacts on image borders. Each remaining tangent defines a plane through the camera. A robust linear solve estimates a center and three extents touching these planes. Reduced-resolution reprojection and the distance of landmarks from the nearest surface refine all six sides. At least six fitting landmarks must lie near the surface. The solver needs no label or nominal dimensions. Rectangular objects aligned to the room axes are its intended use. A curved object can still use the original volume.

**Partial occlusion.** A second segmented object can interrupt a face in a close view. For an otherwise contradictory outline fit, the [visibility check](../crates/video-to-3d-core/src/room_layout/hull/occlusion.rs) looks for a separate track in at least two fitting frames. Each mask needs at least 80% confidence, at most 5% overlap with the target mask and at least 90% coverage by the projected solid. At least three directly observed features and two thirds of the depth samples must be on or ahead of that surface within a 3% tolerance. The placement check excludes covered pixels outside the target mask in those frames. The original masks still determine all overlap scores. The reserved view receives no exclusions. The viewer identifies the affected frames.

All alternatives use visible surface pixels for placement checks, so extra triangles behind a face cannot change its weight. The solid needs at least 70% mean fitting overlap and 55% check overlap. Against a carved volume, the planar candidate compares fitting overlap less the median visible depth discrepancy in units of apparent object size, capped at 0.25. For the outline candidate the penalty is the mean of individual discrepancies capped at 0.5. This keeps some sensitivity to foreground points even when many landmarks are visible through glass. A foreground bulge can lose even with a better outline. The [texture projection](../crates/video-to-3d-core/src/room_layout/hull/atlas.rs) ranks fitting frames by face coverage, angle and magnification. Blender embeds the resulting six tiles. Unseen pixels use the mean visible color. Door handles, glass and other front details are photographic, so editing the box does not edit those details independently.

In a template-free scene, a low horizontal patch of registered points near three or more fitted bases can constrain the floor. The pipeline carves shapes that extend substantially below that plane again and repeats validation. A base within 18% of the object's height of that floor can extend or retract to meet it. A thin horizontal object fully within its footprint can also locate the upper surface across a gap below 10% of the object's height. The adjusted mesh must pass the original checks and lose at most ten percentage points of fitting overlap. The viewer reports accepted contacts. Two supported backs at a common outer edge or a broad band of registered points near an outer face can locate a side wall. Ceiling height and other room limits remain estimates.

**Optional catalog.** For recognized labels, Rust fits the configured dimensions, support relationships and orientation to projected mask bounds. It ignores clipped edges in the fit and clips crossing edges at the near plane during scoring. The [placement rules](../crates/video-to-3d-core/src/room_layout/relations.rs) support rows, stacking, neighboring spans and insets. For example, a tall cupboard may fit the gap between a base run and an upper cupboard. When a reflective pane is labeled as a window, one surrounding cabinet track must enclose it in at least two fitting views. The gap alone cannot create a cabinet. The [Blender components](../tools/blender/room/millwork.py) supply inferred details such as door counts, finishes, hardware and unseen sides.

## How to interpret a result

- **Silhouette** measures pixel overlap between the projected mesh and a reserved mask. **Box** measures overlap between projected bounds and mask bounds. **Inset** measures the bounds of only the visible insert, such as a glass pane. All three are intersection over union. They check alignment from one viewpoint. They do not measure depth accuracy or how many objects the detector missed.
- One interior observation is excluded from fitting each individual object. Registration, room axes, tracking and candidate selection can still use the check frame. Track diagnostics list supporting observations and rejections. The layout and Blender roots distinguish revalidated completions from generative completions.
- A reliable catalog anchor gives an approximate scale. Otherwise the longest dimension of the largest qualifying silhouette becomes one relative unit. The floor, walls, display supports and hidden surfaces are inferred. The empty scene retains the inferred architecture. Thin objects can have few assigned splats.

## Extend the catalog

Pass `--catalog /path/to/catalog.json` to override the bundled data. The runner writes its effective configuration to `catalog.json` beside the library. A minimal file for a new vocabulary can contain `{"version":1,"prompts":{"study":["sculpture","vase"]},"models":[]}`. This uses the shared silhouette and validation path for both labels.

For optional models, `size` describes the visible width, depth and height in metres. A ranked model may set the scale. A `front` can establish a wall plane. Each `wall_run` row lists permitted triples of bottom elevation, height and depth. Its builder consumes width, height and depth, for example `panel`. Stack and infill rules link builders by name. A `sampled` entry names a bundled [primitive](../profiles/object-shapes.json) such as `sphere`. Reuse registered builders with compatible parameters. A new detailed procedural family requires a Blender builder. Neither a builder nor a Rust label branch is required to recover a new shape from masks.

## Local validation

On the RTX 3060 Ti 8 GB, the fresh kitchen solve registered 106 of 106 frames. Grounding DINO and SAM 2.1 returned 44 tracks in 155 seconds. PyTorch reported 1.86 GiB peak allocation during that stage, excluding driver memory. Brush produced 68,206 splats. Replaying these same inputs after the cabinet changes yielded 17 removable assemblies, including both tall glass-front cabinets and the base run by the refrigerator. The earlier fit had 14. The median check-frame overlap of the projected bounds was 83%. The left cabinet had 83% overlap on frame 49. The right pane had 85% overlap on frame 37. The latter checks only the glazing. One room window survived. The small side window and pantry opening are missing and the inferred walls leave extra space beside the cabinets. The scale reference was a nominal 750 mm microwave.

With all templates disabled, the previous carver produced 13 removable objects. The first plane fit produced 17, including the range. Ten use a fitted plane. After replacing the labels with anonymous IDs in the inventory, the default fitter produced identical selected tracks, vertices, faces, appearance and poses. This checks label independence after detection. We have not tested the combined vocabulary on a fresh capture.

On the glass-front cabinet to the left of the microwave, the reserved outline overlap fell from 96% to 85% while median relative depth disagreement fell from 10.95% to 0.60% on 47 common rays. Across 170 common kitchen rays the median fell from 14.72% to 11.94%. To repeat the comparison, use the same registration and inventory. For each shared track and check frame, take registered landmarks with a feature observation inside that mask. Cast a ray from the registered camera center through each landmark and intersect its object's triangles. Divide the absolute difference between first-hit distance and landmark distance by landmark distance. Of 189 candidate rays, the earlier meshes missed 17 and the new meshes missed 15. Only rays hitting both contribute to the paired medians. These landmarks also inform registration and fitting. The comparison measures consistency with sparse evidence, not physical accuracy. Some tracks got worse in that run.

The outline and contact pass retained all 17 and added three more. The main island volume came from the longer track labeled kitchen counter. The two short tracks labeled kitchen island still lack usable views. The island scored 87.4% on frame 25 after contact with the floor and the separate sink surface. Its unadjusted box scored 90.2%. The glass-front cabinet scored 85% on frame 49. Six objects passed the contact check. Replacing every detection and track label again left all 20 objects and five shell parts identical in geometry, appearance and pose.

Against the 17-object run, there were 244 shared registered rays. The earlier meshes missed 18 and the revised ones missed 12. On the 226 rays hitting both, median relative disagreement fell from 3.13% to 1.85%. Restricting this to landmarks without an actual feature observation in any of that object's fitting frames gave 53 paired hits and medians of 19.21% and 5.78%. The lower side run improved from 41.64% to 6.03% on 15 paired hits. The large window still has 26% disagreement. The refrigerator is thin, one lower cabinet floats, the pendant lights are incomplete, and the sink is a textured slab. Reflections stretch across the simplified island. No metric measurements were available.

On the [TUM RGB-D office sequence](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download#freiburg3_long_office_household) (Sturm et al., IROS 2012, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), the tabletop profile produced a globe, two dice and a mask-derived teddy bear. Disabling templates retained the two dice and the track labeled teddy bear. One die used the same fitted-plane path as the kitchen. The bear is a poor likeness, with only 60% overlap on the reserved view. This is a test of a different arrangement and object family. It does not reconstruct the full office. The two scenes informed the heuristics. Neither result establishes the three-video product acceptance gate.

Resolved convention sourceRevision was `d3f519264c4de4f086d19a1c704de47fba37c5a4-dirty`.
