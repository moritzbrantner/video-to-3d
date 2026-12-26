# Product acceptance: first local hybrid scenes-to-Blender release (v2)

Status: **owner-defined target; not yet implemented or passed**. The [Decision Atlas](../DECISION-ATLAS.md) owns product intent (notably `1.1`–`1.6`, `2.1`–`2.3`, `3.1`–`3.6`, `4.1`–`4.5`); the [2026-10-10 session index](whole-scene-product-decisions.md) retains the historical option selections only. This specification owns detailed acceptance requirements, including independently authored fixture expectations and tolerances.

## User-visible goal
Given **three fixed, licensed videos**—one controlled short room video with camera translation and at least three recognizable objects, plus **two ordinary handheld recordings** with imperfect motion—the same documented `video-to-3d build <project>` workflow must produce recognizable environments and independently editable Blender objects for **all three**. No human or agent selects intermediate operations. A successful controlled clip is a milestone, not the release gate.

## Fixture ownership and independent oracle
- Pin **three distinct, legally usable real clips** with individual SHA-256 hashes, reproducible frame sampling, independent object/architectural inventories, and expected editable hierarchy/relationships. Specify difficulty characteristics for the two ordinary handheld clips in advance; never claim unseen geometry as measured ground truth.
- Author acceptance fixtures/expected results separately from the implementation PR/agent. Version fixture, model/provider, and quality policy.
- Include a deterministic synthetic control scene with known cameras, object identifiers, silhouettes, transforms and coordinate conventions **in addition** to the three real-video canaries. Distinguish measured ground truth from qualitative inspection; independently set per-fixture object counts and tolerances.
- **Initial release is local-only:** no cloud inference, external provider call or data upload (including derived frames). Cloud workflows in the long-term roadmap are deferred. Record/version local model providers and bound memory, runtime and fallbacks. Browser video decoding/frame sampling remains authoritative even in the desktop shell.

## Required artifacts
1. One resumable scene-project manifest with content-addressed operation receipts and provider/model versions.
2. One shared coordinate frame containing accepted cameras and static environment; visually usable preview and an explicit report of unobserved/invented regions.
3. A hierarchy separating **major architectural elements** (individual walls, windows, doors) and meaningful furniture/props as individually editable nodes. For the controlled room clip require at least three **distinct scene object nodes**, independently selectable and transformable in Blender, with at least one independently editable mesh asset. The two handheld clips must satisfy their own independently written meaningful-object inventories; do not assume identical numeric counts. Proxy nodes may aid identification but do not count as finished reconstructed/generated meshes. Three disconnected chunks of one mesh do not pass. A future user-selectable granularity setting must not delay this default.
4. Each object has stable identity across selected keyframes, semantic label (including uncertain), source-frame/mask references, transform, origin/pivot, material, and provenance (observed / learned / revalidated / generative).
5. A Blender-compatible handoff (prefer standard GLB with meshes, materials, transforms and names, plus sidecar for provenance not expressible in GLB). A **headless Blender import test** asserts node count, distinct mesh datablocks or declared reusable instances, non-degenerate bounds, transform validity, material references and scene graph hierarchy. Test independently moving an object while the environment remains unchanged.
6. At least a coarse environment collision representation and a scene quality report with explicit failures, unsupported capabilities and incomplete sections.
7. Both **observation-only** and **AI-completed** scene modes, maintaining evidence classes, confidence and ability to inspect/correct uncertain regions. Editable **mesh is the default Blender representation**; where splat and mesh data coexist, allow switching/inspection without claiming splats are editable meshes.
8. A **shared browser/desktop UI**: GitHub Pages or exported web preview shows inspectable scenes and object hierarchy; desktop/native processing supplies heavyweight local AI and Blender export. Full AI inference need not run in GitHub Pages.

## Acceptance tests (non-negotiable)
- **E2E**: On **each of the three pinned real clips**, one command produces required artifacts; import each in a pinned Blender version, inspect named environment/object hierarchy and render a canonical view. The aggregate release result is green **only if all three pass**. Fail closed on missing stages/artifacts or unsupported required capabilities; do not pass because only the guided control case succeeds.
- **Geometry**: On synthetic ground-truth fixture, assert cameras/transforms and object silhouette/depth-order alignment against separately authored tolerances. Report occlusions and missing evidence instead of inventing exact geometry.
- **Scene identity**: Controlled fixture has at least three identifiable, separately editable objects; each ordinary handheld fixture has independently authored expected movable objects and architectural elements. Track identity remains stable across chosen keyframes; every mesh/object uses the same coordinate convention as cameras.
- **Provenance and completion**: Observation-only view excludes invented geometry; AI-completed view visibly distinguishes generated/revalidated material; uncertain object predictions are measured against available video evidence and can be corrected. Confidence and source references are retained; changing only one object invalidates only dependent artifact receipts.
- **Export**: Blender headless import and transform-edit smoke test; exported GLB and sidecar pass schema/path/hash checks; round-trip retains independent objects.
- **Robustness**: Deterministic resume after interruption; cache reuse; rejected provider evidence never bypasses Rust validation; missing providers yield explicit non-passing status, not a green acceptance result.
- **Visibility**: For **each clip**, CI attaches input reference frames, rendered scene screenshot, Blender hierarchy/object inventory and a machine-readable quality report. The corresponding scene is inspectable through the browser/web scene preview. No success declaration based solely on unit tests, one curated clip or mesh-quality submetrics.
- **Automation/checkpoints**: Fully automatic by default; optional checkpoints allow a user to review detected objects and decisions before expensive local processing. Normal runs do not require human/agent intervention.
- **Adaptive hardware**: Detect CPU/GPU availability, choose a supported local variant, provide a CPU-only smoke path and report supported quality/resource limits. A CPU-only fallback is not claimed to reach GPU-quality benchmarks without evidence. No hidden cloud fallback.

### CPU-only smoke (Atlas `4.6`)

Verification recorded with the owner-approved outcome of 2026-10-12 in [#76](https://github.com/moritzbrantner/video-to-3d/issues/76). It does not replace the three-real-video acceptance above, tracked in [#77](https://github.com/moritzbrantner/video-to-3d/issues/77), and does not ask for GPU-quality output on CPU-only hardware.

- On declared CPU-only local hardware, run a representative real video through observed-geometry reconstruction. Show the accepted geometry in the shared viewer and produce the existing editable scene export/Blender handoff when geometry is available. If reconstruction cannot support an editable object or mesh, report the missing evidence or unavailable export instead of fabricating one.
- Verify explicit unsupported/degraded diagnostics for GPU-dependent learned or generative completion and for unavailable representations. Observation-only inspection stays usable when its accepted geometry exists. No video or derived-frame uploads.
- Keep the smoke evidence: inputs, hardware and configuration, output artifacts, scene/viewer inspection, and the export verification or the exact fail-closed reason.
- Reuse the current browser/desktop preview, capability reporting and scene/Blender exporter; do not create a second renderer, reconstruction engine or exporter.

## Implementation sequencing

Execution priorities and work-loop issue selection belong to the [whole-scene roadmap](../video-to-world-roadmap.md) (Atlas `6.1`, `6.2`, `6.3`). They do not modify any of the required artifacts or acceptance tests above. The independent fixture and three-real-video release contract remains authoritative even when a roadmap milestone or unit/synthetic smoke test passes.
