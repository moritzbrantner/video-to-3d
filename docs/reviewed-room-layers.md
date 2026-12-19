# Editable room and capture review

This workflow pairs a trained Brush scene with a locally authored Blender layout. It is an offline review tool. The kitchen recipe is specific to the [Hover North flight](https://www.youtube.com/shorts/M5ASrBPXnm0). A person or agent has to review the placements, dimensions, region bounds and finishes for another room. Studio does not automatically infer these assemblies.

## What the outputs mean

- **Capture** renders the original Gaussian appearance. Regions partition the original records, including opacity, scale, rotation and all spherical harmonic coefficients. They do not certify occupancy or supply observed mesh geometry.
- **Furnished** shows independent catalog assemblies. They are inferred reconstructions guided by the footage. The models include invented detail such as the control markings, joinery, backs and surface patterns. A nominal 762 mm range width sets approximate scale.
- **Empty** retains the floor, walls, openings, windows, ceiling and recessed lighting. Previously hidden surfaces are continuous modeled completions. No image in the clip shows the room in this state.
- The room ends at the kitchen and adjacent window area. It is an open architectural section. Areas beyond the captured room and the exterior view through the windows are unavailable.

The offline review preserves its camera during display changes. Select an assembly name to isolate it, select again or press Escape to return. A layer can use its mesh, its splats or neither. Hiding an object over a splat background can expose a hole. Select the mesh shell to see the inferred surface behind it. The isolated GLBs use local origins. PLY layers deliberately retain their original common Brush coordinates. Each GLB root records the recipe hash, source and completion label.

## Reproduction

Use the [local shot workflow](capture-and-splats-2026-12-19.md#reproduce-a-local-shot) through the Brush export. The kitchen recipe assumes that exact shot, crop, camera-local origin at frame 48 and reconstruction coordinate system. A different camera solve may need realignment even for the same frames. Compare the capture and mesh modes before reusing a placement. Work in a new delivery directory. The following commands use Blender 5.3.1, Bun, Node and the workstation GPU lock.

```bash
recipe=tools/blender/room/kitchen.json
out="$PWD/out/room-study"
mkdir -p "$out"
cargo build --locked --release -p video-to-3d-core --example splat_layers
target/release/examples/splat_layers "$recipe" "$run/exports/export_4800.ply" "$out/layers"
npm install --ignore-scripts --prefix target/room-runtime three@0.187.0 @sparkjsdev/spark@2.4.0
build_room() {
  heavy --gpu blender --background --factory-startup --python-exit-code 1 \
    --python tools/blender/room/build.py -- "$recipe" "$out" "$@"
}
build_room export
build_room isolate 32
build_room room 32
heavy --gpu blender --background --factory-startup --python-exit-code 1 \
  --python tools/blender/room/verify.py -- "$recipe" "$out"
bun tools/gaussian-splat/review/pack.ts target/room-runtime "$recipe" "$out/layers" "$out/furnished.glb" "$out/review.html"
bun tools/gaussian-splat/review/gallery.ts "$recipe" "$out"
```

Open `index.html` in a browser. The gallery needs its neighboring assets. The interactive `review.html` includes the geometry, viewer and appearance data and can be copied separately. It requires WebGL 2. A missing splat stays unavailable. The header and layer diagnostics report the number of records and ambiguous center assignments.

The two render commands take a sample count and optional identifiers. For example, `build_room isolate 16 range island` selects two assembly previews. `build_room room 16 entry` produces the first matched pair and Blender files. The Blender verification reopens both GLBs and both Blender files, checks root identities, materials and removal, and translates each furnished assembly independently. Run the Rust partition tests with `cargo test --locked -p video-to-3d-core --example splat_layers`.

## Author another layout

Start from [the recipe](../tools/blender/room/kitchen.json). Keep case-specific data there. Use stable, distinct ASCII identifiers and local positions in meters. The room uses right-handed Blender axes with Z up. Catalog components face negative Y before applying the Z rotation in degrees. Place the origin at the front center of an appliance, the attachment point of a pendant, or the base centerline of a wall. Supply dimensions through the selected component's parameters. Register additional builders in the Blender catalog when the existing geometry is insufficient.

1. Choose an origin and orthogonal axes using features visible in several registered views. The transform maps each raw Gaussian center to room coordinates as `scale * rotation * (point - origin)`. Use a positive scale and a proper rotation. The viewer applies the same transform to the entire Gaussian distribution and converts Blender coordinates to glTF axes.
2. Mark shell entries with empty bounds. For each removable object supply one or more room-space boxes as `[xmin, ymin, zmin, xmax, ymax, zmax]`. Bounds include their lower faces and exclude their upper faces. Put specific regions before larger enclosing regions. The first matching object owns each center, and unmatched records go to the environment. This is a conservative file partition, with no attempt to split individual ellipsoids. Large splats, reflections and shadows can cross boundaries.
3. Set the camera positions and unit forward vectors in room coordinates. Define presentation views and lights independently. Object lighting disappears from empty renders. Use the same recipe bytes for mesh and splat packaging so both identity checks agree.
4. Inspect the views along and away from the captured path. Check silhouettes and back faces separately. Rechecking positions used to tune a model is a calibration check, with no claim of independent accuracy.

## Kitchen run

We used the 4,800-step export with 68,294 Gaussians. The 11 object groups contain 32,063 records. The remaining 36,231 belong to the environment. Of the total, 467 centers were in multiple regions. The groups include two separately placed pendant instances. The 5,400-step checkpoint of a larger training run improved the 14-frame interpolation score from 30.90 to 30.97 dB but more than doubled the PLY size. The longer job reached its time limit before its final checkpoint. We retained the smaller model.

We compared 26 manually marked image locations across frames 34, 48 and 64 to projected model landmarks. Correcting a preparation-counter corner reduced the median discrepancy from 4.3 to 3.5 pixels at 720 × 1024. The largest remaining difference was about 18 pixels. These landmarks are a small review sample and were used in tuning. We separately replayed the same partitioner on the TUM office with globe and die regions. A record-by-record multiset comparison preserved all input rows in both scenes. That check measures data preservation only.

Resolved convention sourceRevision was `d3f519264c4de4f086d19a1c704de47fba37c5a4-dirty`.
