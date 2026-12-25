# Agent guide

## Rules

- `docs/DECISION-ATLAS.md` holds the product intent as Decisions and Questions. Read the entries that cover a consequential product choice and follow the Decisions. Ask the owner one open Question at a time, only when it changes the task. Never rewrite an answered entry: add a new Decision that links to it.
- Rust owns the reconstruction semantics: feature detection, matching, camera paths, points, evidence validation, fusion and the scene data contracts live in `crates/video-to-3d-core`.
- A reconstruction backend supplies evidence; it does not decide geometry. Classical, learned and generative providers all cross the versioned `ReconstructionEvidenceView` before validation or fusion reads their output.
- Keep provenance. Multi-view geometry, image-revalidated completion, learned evidence and generated completion stay distinguishable, and generated completion is never relabeled as observed geometry.
- Do not copy large geometry buffers to normalize provider output. Borrow ranges with explicit provenance; own a snapshot only for an export or an interchange that needs one.
- Uploaded video never leaves the device. The browser owns decoding, frame sampling, display and transient UI state.
- Adapters hold no reconstruction logic: `crates/video-to-3d-wasm`, the CLI, and the Tauri shell around the exported Next.js app. A native-only provider goes behind the shared evidence contract and uses the same validation and fusion.
- An algorithmic change needs deterministic Rust tests and a diagnostic that shows a failure in the UI.
- The limits in `benchmarks/reference-fixtures.json` and the committed evidence documents are contracts. A refactor leaves them, the scene formats and the report texts byte-identical.

## Where things go

- `crates/video-to-3d-core`: one file per concept, `concept.rs`, with its private parts in `concept/`. A part is named after what it owns.
  - Tests go into `concept/tests.rs`, or `concept/<behaviour>_tests.rs` when one behaviour needs its own fixtures.
  - `multi_view` owns the registered camera and its projection, `dense` the depth estimate, `mesh` the single-view mesh, `surface_fusion` the depth prepass, `surface_merge` joining the views, `surface_materials` baking and UVs, `reconstruction_stages` the cancelable stage sequence.
  - `scene_project` owns the manifest and its identities, `scene_store` what is on disk, `scene_runner` the order of a build, `scene_artifacts` the document formats and, in `executor/`, one part per group of build operations.
  - The core reads no environment variables: programs and paths arrive as values.
  - The core is also compiled for `wasm32`, so process, file and thread access needs a `cfg` guard.
- `crates/video-to-3d-cli`: argument parsing in `main.rs`, one module per command, exit codes in `outcome.rs`, environment variables in `settings.rs`.
- `apps/web`: the studio. `apps/desktop`: the Tauri shell.
  - `app/page.tsx` only arranges the page: each section is its own component, `useVideoRuns.ts` owns the runs and their actions, `useRunSettings.ts` the sampling settings and the mode in the address.
  - `src/reconstruction/` has the types of the WASM result, its normalization, its contract checks and the texts that describe it.
- `scripts`: Bun entry points and their tests. `local-studio.ts` routes to `studio/`, one file per provider; `settings.ts` reads the environment variables. `tools`: Python sidecars and offline measurement, with tests in `tools/tests`.
- `docs/configuration.md` lists every environment variable. A new one is read in the settings module of its process, has a default, fails with an error that names it, and gets a line there.

## Checks

- `bun run check` is the full local sequence; CI runs it in parts, and `merge-ready` is the required check.
- A push to `main` whose tree its pull request already validated runs nothing again (`.github/scripts/validated-pull-request.sh`).
- Focused: `cargo test -p video-to-3d-core --lib <module>`, `bun run wasm:check`, `bun run typecheck`, `python3 -m unittest discover -s tools/tests -p 'test_*.py'`.

## Shared conventions

`conventions.json` selects this repository's modules from
[`coding-agent-conventions`](https://github.com/moritzbrantner/coding-agent-conventions).
No copy is kept here: read the current rules that cover your change at the source,
or list them with `coding-tooling conventions resolve`. This file wins where they
conflict.
