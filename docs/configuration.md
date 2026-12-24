# Configuration

Everything has a default. An empty variable counts as not set. A value that cannot be used stops the
program with an error that names the variable. The one exception is a missing **provider program**: providers
are optional, so the command or the studio names the variable and continues without that provider.

A program is a path to a file, or a bare name that is looked up on the `PATH`.

## Native command line and local studio

The command line reads its variables in `crates/video-to-3d-cli/src/settings.rs`, the studio (`bun run studio`,
`bun run tauri:dev`) and the converter (`bun run reconstruct`) theirs in `scripts/settings.ts`, once at the start.
The studio passes its provider programs on to the command line.

| Variable | Read by | Default | Meaning |
| --- | --- | --- | --- |
| `VIDEO_TO_3D_NATIVE_PROVIDER` | studio | `auto` | Camera provider: `colmap`, `rust`, or `auto`, which follows the recorded parity benchmark. |
| `VIDEO_TO_3D_CAMERA_SIDECAR` | command line, studio | `tools/colmap-sparse/run.sh` of the checkout; for a command line outside a checkout, `video-to-3d-camera-sidecar` | Provider program that registers the cameras. Without it the built-in solver runs. |
| `VIDEO_TO_3D_SEMANTIC_SIDECAR` | command line, studio | studio: `tools/semantic-sidecar/video-to-3d-semantic-sidecar`; command line: that name on the `PATH` | Provider program that detects, segments and tracks objects. |
| `VIDEO_TO_3D_OBJECT_GENERATION_SIDECAR` | command line, studio | studio: `tools/semantic-sidecar/video-to-3d-object-generation-sidecar`; command line: that name on the `PATH` | Provider program that generates object meshes. |
| `VIDEO_TO_3D_CLEAN_PLATE_SIDECAR` | command line | `video-to-3d-clean-plate-sidecar` on the `PATH` | Provider program that paints objects out of the reference frames. |
| `VIDEO_TO_3D_OBJECT_CANDIDATE_CACHE` | command line, `generate-objects` | the output directory | Directory of an earlier run whose matching candidates are reused. It must exist. |
| `VIDEO_TO_3D_COLMAP_DENSE` | studio | `1` | `0` skips the dense COLMAP surface. |
| `VIDEO_TO_3D_LEARNED_DEPTH` | studio, `tools/learned-depth/run.sh` | `int8` | Learned depth profile: `int8`, `bf16`, `da3-base` or `dvlt`. In the studio `0` switches the learned surface off. |
| `VIDEO_TO_3D_LEARNED_WINDOWS` | studio, `tools/learned-depth/run.sh` | `0` | `1` uses overlapping batches when a camera registration is available. |
| `VIDEO_TO_3D_OBJECT_LABELS` | studio | the default room vocabulary | Comma-separated object names to detect. |
| `VIDEO_TO_3D_BLENDER` | converter | not set | Blender program that also packs the exported scenes as `.blend`. |
| `VIDEO_TO_3D_CLI` | `scripts/provider-benchmark.ts`, `tools/learned-depth/run.sh` | `target/release/video-to-3d` | The built command line. |

## Python tools

| Variable | Read by | Default | Meaning |
| --- | --- | --- | --- |
| `MAPANYTHING_VENV` | `scripts/setup_mapanything.sh`, `scripts/run_mapanything_video.sh`, `tools/learned-depth/*.sh` | `$XDG_CACHE_HOME/video-to-3d/mapanything-venv` | Virtual environment of the learned depth models. |
| `MAPANYTHING_SOURCE` | `scripts/setup_mapanything.sh` | `$XDG_CACHE_HOME/video-to-3d/map-anything-src` | Checkout of the MapAnything source. |
| `MAPANYTHING_PYTHON` | `scripts/run_mapanything_video.sh`, `tools/learned-depth/*.sh` | `bin/python` of that environment | Python interpreter to use instead. |
| `XDG_CACHE_HOME` | the scripts above, `scripts/smoke_mapanything.py` | `~/.cache` | Parent of the downloaded environments and models. |
| `BRUSH`, `BLENDER` | `bun run room` | a downloaded Brush, `blender` | Defaults of `--brush` and `--blender`. |

## Build

| Variable | Read by | Default | Meaning |
| --- | --- | --- | --- |
| `GITHUB_PAGES` | `apps/web/next.config.ts` | not set | `true` builds for the project page's base path. |
| `WASM_FEATURES` | `scripts/build-wasm.sh` | not set | Cargo features of the main WASM module. |

## Tests

These name inputs that are too large for the repository, or places to write a report. The tests that need
an input are ignored or skipped without it: `VIDEO_TO_3D_REAL_ROOM_INPUT`, `_PREPARED`, `_SOURCE`,
`_WITNESS_HASH` and `_REPORT`, `VIDEO_TO_3D_ROOM_FIXTURE`, `VIDEO_TO_3D_SEMANTIC_REPORT`,
`VIDEO_TO_3D_OBJECT_REPORT`, `VIDEO_TO_3D_EXPORT_FIXTURE`, `VIDEO_TO_3D_EXPORT_PORTABLE`,
`VIDEO_HANDHELD_ASSET_ROOT`, `VIDEO_HANDHELD_PREPARED_ROOT`, `VIDEO_CONTROLLED_ASSET_ROOT` and
`VIDEO_BROWSER_AUTOMATION_MODULE`. `UPDATE_NAVIGATION_PREVIEWS` and `UPDATE_WEB_BUNDLE_FIXTURE` rewrite a
committed fixture instead of comparing with it.
