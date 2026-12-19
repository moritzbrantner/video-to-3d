# Automatic catalog reconstruction

Run a continuous, overlapping shot through the native tools from the repository root. This is separate from the Studio workflow. Choose the shot and profile. The command needs no hand-drawn masks, marked landmarks, room dimensions, camera origin, object list or placement file.

```bash
bun run room out/my-run --video /path/to/room.mp4
```

Open `out/my-run/library/index.html` in a browser. Each card includes an isolated render, a GLB and a crop of the check frame. Open **Explore in 3D** to switch between the trained appearance and the inferred furnished and empty scenes. Select a layer name to isolate it. The evidence section lists discarded tracks and reasons. Blender scenes and GLBs use independent assembly roots. Moving a root moves its whole assembly.

## Requirements and inputs

Use the repository's Rust and Bun setup, Playwright Chromium, Python 3.11 or newer, uv with access to Python 3.12, npm, a CUDA-capable GPU and Blender with Cycles. We used Blender 5.3.1. Set `BLENDER` to an executable path if needed. Install Brush 0.3.0 or set `BRUSH`. With neither configured on Linux x86-64, the runner downloads the pinned release archive, checks the archive and executable hashes, and caches the executable and license. The pinned semantic sidecar acquires weights on first use. All video processing stays local. On workstations with `heavy`, the runner locks each GPU operation individually. Start the runner outside that lock.

The default kitchen profile takes up to 80 frames at 8 fps, preserving aspect ratio with a maximum long edge of 1024 pixels. A crop requires both width and height. In that case the requested span must fit the video. Use at most 120 frames and include lateral camera movement. Select `--profile tabletop` for globes and dice. The evidence must support at least four views of an object and provide a plausible scale reference. The runner reports missing GPU, unsuitable registration, missing tracks or failed fitting. It never falls back to the manually authored layout.

For the [Hover North flight](https://www.youtube.com/shorts/M5ASrBPXnm0), we selected the same 10.5 seconds and center crop used in the earlier [capture experiment](capture-and-splats-2026-12-19.md).

```bash
bun run room out/flight --video /path/to/M5ASrBPXnm0.mp4 \
  --start 7.3 --fps 10 --frames 106 --width 720 --height 1024 --samples 20
```

Use a new directory for each run. After training, reuse the five evidence files and directories from one solve to regenerate a library without repeating detection or splat training.

```bash
run=out/flight
bun run room out/replay --evidence "$run/frames/keyframes.json" \
  "$run/registered.json" "$run/inventory.json" "$run/scene" "$run/exports/export_4800.ply"
```

The runner validates frame hashes, camera alignment and the layout identity. A PLY file alone cannot prove which cameras trained it. Supply the matching export. A gallery includes source crops and an offline viewer includes the splats. Treat them as derived footage.

## How to interpret a result

1. COLMAP registers browser pixels. Rust checks the registration and triangulated tracks through the existing evidence boundary. The original camera gauge is reconciled with Brush using the full set of poses. The splats supply appearance only.
2. Grounding DINO and SAM 2.1 detect and track masks on up to 18 evenly spaced samples. Rust estimates orthogonal room directions using contrast edges and the camera poses. It fits the visible envelopes of reusable catalog objects to mask bounds. It uses pairs of views to propose depth and scale, ignores clipped edges in those equations, then scores the projected envelopes across the track.
3. One interior observation per track is reserved from the individual fitting objective and used for selection. The reported overlap is intersection over union of two image rectangles, the projected visible envelope and tight mask bounds. Registration, room axes and tracking can still use that image. This is a diagnostic on proposed objects. It cannot measure metric accuracy, recall, detailed silhouettes or unseen faces.
4. Supported appliances constrain cabinetry. The island needs separate sink evidence. Stronger overlapping candidates take precedence. Adjacent cupboards can meet if the adjusted placements still pass reprojection checks. The room shell extrapolates from those contents and candidate openings. Tabletop objects reuse the closed shape catalog with colors projected from fitting masks. Neutral display surfaces and risers are inferred.
5. The inferred layout drives the [shared Blender export, splat partition and review tools](reviewed-room-layers.md). Some splats extend across boundaries. Thin layers can capture very few records. A mesh can look convincing with the wrong hardware, materials or hidden shape. The empty room retains the inferred architecture and has never been observed empty.

To extend the catalog, add vocabulary in `tools/gaussian-splat/automatic/run.py`, visible dimensions and placement rules in the Rust `room_layout` module, and register a reusable Blender component only if the existing builders cannot express the shape. Exercise both contradictory and agreeing camera views. The fitted proposal stays separate from observed geometry.

## Local validation

On the RTX 3060 Ti 8 GB, the fresh kitchen solve registered 106 of 106 frames. Grounding DINO and SAM 2.1 returned 44 tracks in 155 seconds. PyTorch reported 1.86 GiB peak allocation during that stage, excluding driver memory. Brush produced 68,206 splats. The generated library had 14 removable assemblies and two candidate openings. The median check-frame box overlap for the assemblies was 77%. The cabinet units are grouped differently than in the manual study. The pantry opening and some lower cabinetry are missing, and a narrow glazed cabinet can be mistaken for a window. The scale reference was a nominal 750 mm microwave.

We also replayed cached semantic, camera and splat evidence from the TUM office. The tabletop profile produced a globe and two dice. This is a test of a different arrangement and object family. It does not reconstruct the full office. The two scenes informed the heuristics. Neither result establishes the three-video product acceptance gate.

Resolved convention sourceRevision was `d3f519264c4de4f086d19a1c704de47fba37c5a4-dirty`.
