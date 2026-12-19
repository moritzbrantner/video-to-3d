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

**Shape from masks.** For any label without a model, Rust intersects the visible mask volumes in the registered camera frame. Landmarks, triangulated rays and image patch matches constrain depth. The [carver](../crates/video-to-3d-core/src/multi_view_objects.rs) extracts a triangle surface and relaxes the grid edges before validating the placement. Two overlapping volumes can stay separate if their actual masks are substantially disjoint in at least two fitting views. The [surface exporter](../crates/video-to-3d-core/src/multi_view_objects/export.rs) tests visibility against projected triangles and samples colors from fitting frames. Missing colors propagate along mesh edges. Unsampled disconnected components stay neutral. This procedure can lose concavities, exaggerate depth and produce rough edges. A silhouette cannot reveal hidden parts or door construction.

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

With every template disabled the same kitchen evidence yielded 13 removable mask-derived shapes. The left cabinet's silhouette overlap on frame 49 was 96%. Its depth and side surfaces remain rough. This run missed the range and the island, and treated a window as a movable object. Both runs reused the same cameras, detections and splats. Replacing the detection labels with anonymous IDs in a copy of the inventory and replaying the default fitter produced identical vertices, faces, colors, poses and selected tracks to the template-free run. This checks label independence after detection. We have not tested the combined vocabulary on a fresh capture.

On the TUM office evidence the tabletop profile produced a globe, two dice and a mask-derived teddy bear. Disabling templates retained the two dice and the track labeled teddy bear. That mesh is a poor likeness, with only 60% overlap on the reserved view. This is a test of a different arrangement and object family. It does not reconstruct the full office. The two scenes informed the heuristics. Neither result establishes the three-video product acceptance gate.

Resolved convention sourceRevision was `d3f519264c4de4f086d19a1c704de47fba37c5a4-dirty`.
