# Video to 3D

A privacy-first Rust/Tauri + WebAssembly experiment for reconstructing a 3D scene from ordinary video.

## Convert a local video

With the development prerequisites below installed, run the following from the repository root:

```bash
bun install
bun run build
bunx playwright-core install chromium
bun run reconstruct trevi.webm
```

The last command runs the built app in local headless Chromium and writes `target/video-to-scene/trevi.glb`. Substitute your own video and optionally an output directory, for example `bun run reconstruct room.mp4 ./exports`. The converter keeps existing scene files. If an export is interrupted after detection finishes, repeat the command in the same directory to reuse matching frame evidence. It uses the same browser decoder, Rust/WASM reconstruction, and export controls as the interactive app. The native object detector runs on the same sampled pixels with Grounding DINO and SAM 2.1 on a local CUDA GPU. Install `uv` for the Python runtime. The first run downloads model weights and dependencies, and later runs can use the local cache. The converter saves labels, masks, and cross-frame tracks alongside the geometry in `trevi.objects.json`. CPU-only runs retain geometry export and report detection as unavailable. Run `bun run test:video-to-scene` to verify a real video produces a readable GLB with surface triangles.

Local Studio samples at up to 640 pixels on the long edge and keeps up to 120 overlapping frames. It tries local COLMAP camera registration and CUDA PatchMatch with Rust validation. The browser build retains the 360-pixel plan and Rust solver. If the CUDA pass is unavailable or insufficient, Studio can still export the Rust surface using accepted cameras. Set `VIDEO_TO_3D_COLMAP_DENSE=0` to compare the Rust surface on the same native samples. Set `VIDEO_TO_3D_NATIVE_PROVIDER=rust` to run the same recording through the Rust camera solver, or `colmap` to force COLMAP. The default `auto` prefers COLMAP until `benchmarks/native-provider-parity.json` shows that Rust matches COLMAP on all three first-release real videos (`video-to-3d native-provider <parity.json> benchmarks/real-video-corpus.json`). Studio reports the chosen provider and the reason in its status line. Set `VIDEO_TO_3D_OBJECT_LABELS='yellow die,chair'` to pass a focused vocabulary to the local detector.

Studio checks stereo depths across cameras, recovers holes with agreement from two other views, and joins overlapping surfaces. Its status line reports recovered samples, removed overlap and the largest connected piece. Open boundaries, missing surfaces and mistaken object labels remain possible. See the [real-video results and model review](docs/observed-surface-results-2026-12-19.md) for measured coverage and known failures.

The local converter also reconstructs individual object models. It uses masks from registered views to carve object shapes and reserves a view for silhouette verification when enough views exist. A local TripoSR model can supply an inferred shape from a reference crop. The completed scene includes separately named meshes whose placement passes the available camera and image checks. The sibling `*.object-library.glb` contains individually editable candidates arranged for inspection, including objects with uncertain placement. The `*.models/` directory records the source views, candidate provenance, and placement decisions. Repeated detections may still correspond to one physical object, and a good silhouette match can coexist with a depth error.

For interactive object detection, run `bun run studio` after building, open the printed loopback address, and choose **Select video files**. Inspect detected masks on sampled video frames. The standalone static app can import saved detection evidence for the matching video. A **Surface ready** result can be opened in Blender through **File → Import → glTF 2.0**. When only calibrated points are recovered, the converter writes a colored PLY point cloud. If camera calibration fails, the observed scene remains unavailable. Local Studio can still offer an explicitly labeled AI estimate when its own cross-view checks pass. Monocular scale is arbitrary. The observed scene contains surfaces supported by the footage. The completed scene can also include inferred object surfaces.

### Optional reconstruction on an 8 GB GPU

Local Studio and the converter can recover a separate textured mesh when the normal reconstruction has weak coverage. Build the native CLI and install the optional Python environment once. The default learned profile uses 8-bit MapAnything. For the faster Depth Anything 3 Base profile tested on this machine, also run the second setup script and select it explicitly.

```bash
cargo build --locked --release -p video-to-3d-cli
scripts/setup_mapanything.sh
tools/learned-depth/setup-da3.sh
VIDEO_TO_3D_LEARNED_DEPTH=da3-base heavy --gpu bun run reconstruct room.mp4 ./exports
```

The example uses this workstation's `heavy --gpu` lock. On another machine without that utility, omit the wrapper. The first use downloads the selected weights. All pixels and inference stay local. The runtime needs CUDA and BF16 support. Disable learned inference with `VIDEO_TO_3D_LEARNED_DEPTH=0`. The browser-only site keeps the existing WASM path.

For an independent surface estimate, run `tools/learned-depth/setup-dvlt.sh` after the shared setup and set `VIDEO_TO_3D_LEARNED_DEPTH=dvlt`. [Déjà View measurements and comparison commands](docs/automatic-room.md#checking-a-room-against-learned-depth) cover the office benchmark, the kitchen and the limits of fine detail.

All environment variables, their defaults and their values are listed in [configuration](docs/configuration.md).

Set `VIDEO_TO_3D_LEARNED_WINDOWS=1` to try overlapping batches for learned estimates with more than 36 samples and an available camera registration. Studio reports the batch and frame counts. Every frame needs reliable landmark scale or the estimate fails. Without registration, Studio uses one batch. See [capture tests and local Gaussian splatting](docs/capture-and-splats-2026-12-19.md) for the depth accuracy tradeoff and a separate offline viewer workflow.

Run `bun run room out/my-run --video /path/to/room.mp4` to generate isolated models and furnished and empty room proposals. The runner fits shapes from tracked masks and registered video features by default. Repeat `--prompt` to target objects such as `--prompt chair --prompt vase`. Pass `--catalog profiles/room-catalog.json` to opt into the bundled furniture templates. Open `out/my-run/library/index.html` to compare each preview with its source crop. See [automatic room reconstruction](docs/automatic-room.md) for GPU and Blender requirements, catalog configuration and measured limits.

For an offline comparison of a trained capture and editable catalog objects, see [reviewed room layers](docs/reviewed-room-layers.md). The example includes a manually fitted kitchen, isolated model previews, furnished and empty Blender exports, and per-object mesh and splat controls.

In Studio choose **Inspect AI estimate** or **Export AI estimate GLB**. The converter writes `room.learned.glb` beside any observed or completed result. Set `VIDEO_TO_3D_BLENDER` to a Blender executable to also write `room.learned.blend` with packed textures, object pivots and a keyframed source camera. Use a fresh output directory. Surfaces may be incomplete, mislabeled or misplaced. See [measurements, limitations and setup](docs/learned-depth-results-2026-12-19.md) for the three test videos.

### Extract editable 3D outlines

Local Studio uses segmented video frames and nearby verified depth to extract visible object surfaces, including shapes outside the catalog. Choose **Inspect 3D outline** to orbit an object and **Export outlines GLB** to save the objects with editable contours. These are open, inferred surfaces. The converter keeps them separate from the reconstruction. See [setup, Blender controls and measured limits](docs/segmented-outlines-2026-12-19.md).

### Review catalog shapes

When three or more reliable masks support an object, Local Studio can fit a closed shape to its fragment. Expand the catalog summary to see which fits improved the reserved camera view. Use **Inspect shape** and **Original fragment** to compare them. **Export catalog GLB** saves a separate copy with generated objects marked for review. The converter also saves these copies automatically when a fit passes. See [supported objects, prompt selection and measured limits](docs/object-catalog-results-2026-12-19.md).

**Documentation authority:** The [Decision Atlas](docs/DECISION-ATLAS.md) owns product intent (stable IDs); [acceptance specifications](docs/specs/hybrid-room-to-blender-acceptance.md) own observable release requirements; [whole-scene](docs/video-to-world-roadmap.md) and [engine](ROADMAP.md) roadmaps own implementation sequencing. The implementation status below is not evidence that the Atlas's product gate (IDs `3.1`, `3.6`) has passed.

The current implementation has an integrated **Slice 3 sparse-SfM pipeline** and an advancing **Slice 4 dense-reconstruction foundation**. One or more videos can be selected and are decoded locally in the browser, then processed independently and sequentially. For each clip, Rust/WASM detects and matches features, chains adjacent matches into deterministic multi-frame tracks, screens keyframe candidates from overlap and residual parallax, links the actually triangulated landmarks from the strongest calibrated seed pair into other selected keyframes, and can register additional cameras with bounded deterministic robust PnP when their 3D↔2D evidence passes inlier and reprojection gates. A bounded set of selected non-adjacent keyframe pairs is also screened with mutual descriptor matches. Strong direct evidence back to the calibrated seed can recover an otherwise unregistered selected keyframe or propose a bounded correction for an already registered camera whose pose has drifted. Revisit corrections are retained only when the existing rollback-safe bundle-adjustment acceptance also holds. Once an additional view is accepted, non-seed tracks observed by registered cameras can be triangulated into new sparse landmarks when they pass positive-depth, multi-view support, reprojection, and triangulation-angle gates. After the final accepted sparse geometry is established, Rust can run a conservative coarse plane-sweep depth pass over textured reference-frame samples. A primary depth hypothesis is retained only after the existing photometric and ambiguity gates and a reciprocal source-view depth check derived from that source camera's own visible sparse-landmark envelope. Reciprocal source depths are converted back to world-space observations, spatial outliers are rejected, and the surviving multi-view observations are fused into one dense scene point. Accepted fused points can then be connected into a bounded reference-grid triangle surface only when neighboring samples pass explicit depth-continuity, 3D edge-length, and non-degenerate-area gates. Dense points and mesh topology remain separate from the sparse map. If evidence is weak, neither dense points nor surface triangles are invented. If no pair passes the calibrated geometry gates, the app explicitly falls back to the conservative slice-1 preview instead of fabricating a calibrated result.

## Current slice

1. Pick one or more local video files.
2. The browser processes selected videos sequentially. By default it samples 12 frames per second, up to 120 frames: a 3-second clip yields 36 frames, and longer clips spread 120 frames evenly. Keyframe selection then drops redundant frames.
3. Rust/WASM detects Harris-style corners and normalized local patch descriptors.
4. Rust matches adjacent frames with a local search, ratio test, and unique-match selection.
5. Adjacent one-to-one matches are chained into deterministic feature tracks spanning multiple sampled frames.
6. Rust selects keyframe candidates using adjacent overlap and accumulated residual parallax, while keeping weak or stationary sequences from inventing useful baselines.
7. Candidate calibrated pairs are normalized using a caller-supplied focal length or an image-size focal estimate.
8. Deterministic eight-point RANSAC estimates an essential matrix and rejects epipolar outliers; a consensus refit is used only when it survives the same downstream geometry-quality gates as the robust winning hypothesis.
9. A rotation-only fit rejects pure camera rotation before it can masquerade as translation.
10. Four relative-pose hypotheses are tested by cheirality; valid inliers are triangulated with linear DLT.
11. Triangulated seed landmarks are associated with their deterministic feature tracks and counted as real 2D↔3D correspondences in other selected keyframes.
12. Another selected keyframe becomes PnP-eligible only when at least eight seed landmarks survive into it.
13. A bounded deterministic robust pose solve uses spatial DLT for well-conditioned 3D landmark sets and a plane-homography decomposition for planar or nearly planar landmark sets. Both paths reject degenerate samples, points behind the camera, and large reprojection residuals, refit on inliers when that improves the accepted model, and require minimum inlier-count, inlier-ratio, and median-reprojection-error gates.
14. Accepted PnP camera centers are added in the same arbitrary monocular coordinate frame as the seed pair.
15. Before any expensive non-adjacent descriptor work, Rust deterministically preselects at most 12 non-adjacent selected-keyframe pairs, prioritizing pairs involving the calibrated seed source and larger temporal separation. Revisit matching uses at most the strongest 192 detected features per frame, performs mutual descriptor matching, and caches the accepted pair evidence so recovery and closure do not repeat the search.
16. Strong screened pairs are exposed as revisit evidence but do not change geometry by themselves. Adjacent pairs are never eligible for this path.
17. For an unregistered selected keyframe, only cached strong non-adjacent evidence back to the calibrated seed frame can map accepted seed features directly to seed 3D landmarks. At least eight such 3D↔2D correspondences are required before the existing robust PnP solver is retried; a failed retry leaves the frame unregistered.
18. Recovered cameras enter exactly the same registered-camera set as ordinary PnP results and therefore participate in subsequent triangulation and bundle adjustment without a second geometry authority.
19. For an already registered selected keyframe with strong direct seed revisit evidence, the same robust seed-landmark PnP produces an independent absolute-pose check. A correction is eligible only when its camera-center disagreement is at most 0.35 seed baselines, its rotation disagreement is at most 8°, and the disagreement is large enough to be meaningful rather than numerical churn.
20. An eligible closure pose is used only as a bounded endpoint correction before another pass through the existing bundle-adjustment authority. The correction is committed only if bundle adjustment passes its ordinary no-regression gate and the final endpoint does not move away from the closure evidence; otherwise cameras, landmarks, bundle-adjustment diagnostics, and the closure acceptance flag all roll back together.
21. Non-seed feature tracks observed by at least one accepted additional camera are triangulated across registered views. New landmarks require positive depth, sufficient observation support, bounded reprojection error, and a minimum triangulation angle before they are added to the sparse cloud.
22. Bundle adjustment gathers only registered observations that already satisfy the positive-depth and 4 px support boundary, then alternates bounded Huber-weighted Gauss–Newton landmark and camera-pose updates. The two calibrated seed cameras remain fixed to preserve the monocular gauge.
23. Adjusted geometry replaces the pre-adjustment reconstruction only when robust cost improves, reprojection RMSE does not regress, and median reprojection error stays within the explicit no-regression boundary. Otherwise the original accepted PnP/triangulated geometry is retained.
24. The first dense pass chooses a reference from the final accepted registered-camera geometry, derives an inverse-depth search envelope from visible accepted sparse landmarks, and evaluates a bounded set of hypotheses on a coarse grid of textured pixels using registered source views.
25. A primary dense hypothesis must have bounded photometric error and enough separation from competing hypotheses before it can proceed. Each eligible source view also derives its own bounded search envelope from the sparse landmarks visible from that camera.
26. Before a primary sample is emitted, Rust projects it into directly supporting source views and independently runs the reverse depth search from the source back toward the reference. At least one source estimate must agree with the projected depth within an 8% relative-depth envelope. The browser exposes how many primary candidates reached this reciprocal veto and how many it rejected.
27. Each reciprocal source depth is unprojected into the shared sparse-SfM coordinate frame. Reverse observations farther than 8% of the primary reference depth from the primary hypothesis are rejected as spatially inconsistent.
28. A primary hypothesis plus at least one spatially consistent reciprocal observation is averaged into one dense scene point. Confidence includes the fraction of eligible source views that survived reciprocal fusion; the browser reports fusion input/rejection evidence.
29. Fused dense points are returned and rendered separately from sparse landmarks.
30. Rust reprojects accepted fused points into the selected dense reference grid and considers only neighboring grid cells with at least three accepted vertices.
31. Candidate surface triangles are retained only when their reference-depth spread, 3D edge footprint, and area pass explicit continuity and non-degeneracy gates; gaps remain gaps instead of being bridged.
32. The browser renders Rust-owned triangle indices as a lightweight surface preview behind the point clouds. This mesh is reference-grid-local and non-watertight; texture projection and general multi-reference surface fusion are not claimed yet.
33. **Export textured GLB** asks Rust to bake accepted reference-view appearance into a self-contained binary glTF: one embedded PNG texture and material per accepted reference view, plus a vertex-color fallback for unobserved, unmapped, or unadmitted mixed-reference triangles. A mixed-reference seam triangle is textured only by a fail-closed single-camera rule: one accepted camera with a reference image must reproduce its own grid sites through the accepted pose and focal length, see all three vertices in front of it and inside its image at a non-grazing angle, and pass a depth test against every accepted triangle; occluded, out-of-frame, behind-camera, and ambiguous seams keep the fallback and are counted per reason in the export diagnostic. Seam materials name their camera, the admitting rule, the focal length, and the references owning the seam vertices. Every material's `extras.video_to_3d` names its reference camera, camera authority and pose, supporting source frames, provenance classes, and an appearance key that changes only when that reference's camera, pixels, framing, or triangle footprints change. The bake never creates, moves, or repairs geometry.
34. Rust scores every accepted provenance region from five explicit factors — supporting camera count, worst camera reprojection error, the provider's point confidence (reciprocal depth agreement), the median reference/source triangulation angle, and reference exclusivity (share of triangles that do not straddle another reference) — weighted by provenance, so revalidated, learned, and generative evidence never outrank equally supported geometric evidence and generative completion is always `unsupported`. Completion policies query confidence by region, point, or triangle; space without accepted points has no confidence. The technical evidence table shows region and triangle bands.
35. A conservative coarse collider is derived from observed (geometric or revalidated) triangles above a minimum confidence: grid cells (twice the median edge) that a triangle intersects are merged into axis-aligned boxes that contain every eligible triangle; unsupported holes wider than about two cells stay open. The textured GLB carries it as a separate `collision` scene with a `coarse-collider` node (`extras.video_to_3d.role = "collision"`); the default scene is unchanged.

Scale remains arbitrary because monocular video has no metric baseline. Additional registered cameras, sparse landmarks, and coarse dense samples share the seed pair's coordinate frame. The implemented loop closure is deliberately seed-anchored rather than a general pose graph: it can close bounded drift for a registered selected keyframe that directly revisits the calibrated seed, but it does not add arbitrary non-seed-to-non-seed constraints. The dense path is likewise deliberately incomplete: reciprocal source-view observations are fused into bounded scene points and can form a conservative reference-grid-local triangle surface, but watertight completion, texture projection, general multi-reference surface aggregation, and metric-scale recovery are not implemented yet. Each selected video also remains independent; cross-video reconstruction belongs to slice 6.

## Good footage

Use 5–20 second clips with a slowly translating camera, a static scene, visible texture, stable exposure, and no cuts. Walking sideways or around a small object is better than standing still and rotating in place. Pure camera rotation has no triangulation baseline and is rejected by the calibrated geometry gate. Dense depth additionally benefits from textured surfaces that remain visible from several registered viewpoints.

## Architecture

- `apps/web`: Next.js static export used both by GitHub Pages and Tauri. It owns local decode/sampling and visualization, including rendering Rust-owned dense samples, mesh topology, and reconstruction diagnostics without recomputing geometry.
- `apps/desktop`: thin Tauri 2 shell around the exported web app.
- `crates/video-to-3d-core`: platform-neutral Rust reconstruction kernel, including deterministic feature tracking, keyframe screening, calibrated two-view geometry, seed-landmark track association, spatial and planar robust PnP camera registration, bounded non-adjacent revisit screening, failed-registration recovery, seed-anchored bounded loop closure, multi-view new-landmark triangulation, bounded block-coordinate bundle adjustment, geometry acceptance, conservative coarse registered-view depth estimation, reciprocal source-view depth consistency, bounded dense point fusion, and conservative reference-grid mesh topology. The classic pipeline runs as one call (`reconstruct`) or as three public stages (cameras → dense evidence → consolidated mesh) with versioned, hash-linked stage artifacts.
- `crates/video-to-3d-wasm`: `wasm-bindgen` adapter for the browser.
- `ROADMAP.md`: progression from sparse SfM through dense reconstruction to 3D Gaussian splatting.

Uploaded video stays browser-local. The browser owns decoding, sampling, presentation, and transient per-video batch state; Rust owns reconstruction and dense-depth semantics and output. The static site has no upload API.

## Development

Requirements: Bun 1.4+, stable Rust with `wasm32-unknown-unknown`, and `wasm-bindgen-cli` 0.2.129.

```bash
bun install
cargo install wasm-bindgen-cli --version 0.2.129 --locked
bun run dev
```

To run the desktop development window with local camera registration and object providers:

```bash
bun run tauri:dev
```

This builds the shared web app and opens it in Tauri on a private loopback port. Closing the window shuts down its Studio server and provider processes. The packaged desktop build currently embeds the browser/WASM app. Native provider execution requires the development launcher or local Studio.

Validation:

```bash
bun run check
```

The COLMAP golden lane additionally requires the Python packages from
`tools/requirements-colmap.txt`. Install them in a virtual environment and activate it
before running `tools/run_colmap_golden.sh`. One pinned PyCOLMAP runs every stage
(extraction, exact CPU matching, incremental mapping and text export, in
`tools/colmap_golden.py`), so the result does not depend on the runner's distribution
`colmap` package. Mixing the two aborted the mapper on Ubuntu 26.04. Exact matching is used
because approximate matching varies even with a fixed seed and one thread. CI compares
match and verified-geometry tables between independent quality and runtime runs, alongside
the existing camera, point, reprojection, and pose gates. Local Studio also runs pinned PyCOLMAP on the sampled video frames. Rust checks the frame hashes, camera poses and feature reprojections before using the recovered geometry. If registration is unavailable or its evidence fails validation, processing continues with the built-in Rust camera solver.
See [reconstruction provider adoption](docs/reconstruction-providers.md#adoption-and-integration-evidence)
for the separate status of the built-in Rust path, COLMAP reference execution, sparse
COLMAP import consumers, and the native registration provider.

## GitHub Pages demo

The web app is a Next.js static export. With `GITHUB_PAGES=true`, it builds with the `/video-to-3d` base path, compiles the Rust adapter to browser WebAssembly, and emits the complete site into `apps/web/out`.

The Pages workflow builds the same export on pull requests and deploys `main` through GitHub Pages Actions. The resulting repository Pages URL is expected to be:

`https://moritzbrantner.github.io/video-to-3d/`

GitHub requires the repository's Pages source to be set to **GitHub Actions** once. After that one-time repository setting, pushes to `main` are deployed by the workflow without a separate server or upload backend.
