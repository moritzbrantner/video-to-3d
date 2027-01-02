# Fitted object generators

A generator is a small program that builds one kind of object from named, bounded sizes. A model or a person writes it once. Ordinary code then fits its sizes and position to the tracked masks of a room run, without a model or a network. The idea comes from [SceneAnything](https://research.nvidia.com/labs/rtr/project/sceneanything/) ([paper](https://arxiv.org/abs/2611.25340)), where agents write Blender generators and tools fit them.

This is a prototype. `bun run room` does not use it yet.

## Use it

```bash
uv run --script tools/generators/fit.py out/my-run out/my-run/library/layout.json fit.json \
  --track track-1 --generator bulldozer --hold 21 49 62 --point-share 1
cargo run --release -p video-to-3d-core --example check_generated -- \
  out/my-run/registered.json out/my-run/inventory.json fit.json
blender -b --factory-startup --python-exit-code 1 --python tools/generators/export.py -- fit.json bulldozer
```

- `--hold` names mask frames that the fit must not use. Compare the result there.
- `--point-share` also pulls the surface towards that share of the registered 3D points. The default uses outlines and flat part colours only.
- `check_generated` applies the silhouette, landmark and depth checks that carved shapes have to pass.
- The export has one movable object per part. Everything is marked `generative_completion`.

To add an object, put a module in `tools/generators/library` with `PARAMETERS = {name: (default, low, high)}` and `build(p)`. Use the closed shapes in `tools/generators/shapes.py`. The tests then check every part at its defaults and at both bounds.

## Results on the Mip-NeRF 360 kitchen

Each fit excluded the listed frames. The carved bulldozer used all of its listed frames except 62, and the carved bottle did not use 69. Overlap is the mean mask IoU from the Rust check.

| Object | Shape | Overlap on held-out frames | Verdict |
|---|---|---|---|
| Toy bulldozer (21, 49, 62, 83, 111) | Carved | 0.81 | accepted |
| | Generator | 0.92 | accepted |
| | Generator with half of the points | 0.92 | accepted |
| | SceneAnything's published mesh | 0.91 | accepted |
| Bottle (69) | Carved | 0.88 | accepted |
| | Generator | 0.95 | accepted |

Distance from 5,547 dataset points on the bulldozer to each surface. The point-guided fit never saw these points. Millimetres use the scale that SceneAnything estimated.

| Shape | Median | 90th percentile | Within 2 mm |
|---|---|---|---|
| Carved | 3.40 | 18.75 | 33% |
| Generator | 1.79 | 5.91 | 54% |
| Generator with half of the points | 0.93 | 3.35 | 79% |
| SceneAnything | 0.96 | 2.72 | 81% |

The bulldozer took 7 minutes, or 11 with points, on eight threads. The bottle took seconds.

**Read these numbers with care**
- One scene and two objects, each with a generator written for it. A generator for another kind of object has to be written first.
- The author (Claude) saw the fitting photos and made one revision per object, after seeing scores for the first draft. The held-out scores were therefore visible between drafts.
- The unseen points have a median distance of 2 mm to a used one, and all points come from the same photos. They are not an independent scan.
- The cameras are those of the dataset, not a COLMAP run of this repository.
- SceneAnything still has far more detail, such as brick studs, chain links and gears.
- Some parts touch or cross, such as the bucket linkage. Nothing checks for that.

## What else is worth taking from the paper

| Idea | Fit for this project |
|---|---|
| Write a program once, fit its numbers with tools | Yes. Normal runs stay local and need no agent (Atlas 1.6.1). |
| Choose detail from mask size and count: part by part, whole object, or simple recipe | Yes, as plain rules. It would replace most of today's rejections with a simpler shape. |
| Never drop a detected object, but mark it as inferred | Yes. The kitchen run dropped the table. Atlas 1.2.1 and 1.5.1 already allow marked completion. |
| Place objects by where their base meets a measured plane | Yes, for objects with too few masks to triangulate. |
| Keep a revision only if it beats the last one | Yes, with held-out masks as the judge. Their model judges are not needed for shape. |
| Agents that plan and revise every scene | No. It needs cloud models and conflicts with local, unattended runs. |
