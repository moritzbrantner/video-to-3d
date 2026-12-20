/** Build a self-contained offline review from the same recipe, GLB and splat layers. */
import { createHash } from "node:crypto";
import { readFile, writeFile } from "node:fs/promises";
import { dirname, join, resolve } from "node:path";

const [prefix, recipePath, layerDir, meshPath, output] = process.argv.slice(2);
if (process.argv.length !== 7) {
  throw new Error("Usage: pack.ts NODE_PREFIX RECIPE LAYERS FURNISHED_GLB OUTPUT_HTML");
}
const runtime = resolve(prefix, "node_modules");
const layout = await readFile(recipePath);
const recipe = JSON.parse(layout.toString());
const layers = await Bun.file(join(layerDir, "layers.json")).json();
const blobs: Record<string, string> = {};
if (layers.version !== 1 || layers.purpose !== "appearance_only" || recipe.version !== 1) {
  throw new Error("Incompatible appearance layer data");
}
const identity = "sha256:" + createHash("sha256").update(layout).digest("hex");
if (layers.recipe_hash !== identity) {
  throw new Error("Splat regions use another recipe");
}
for (const [id, count] of Object.entries(layers.counts)) {
  if (!/^[a-z0-9-]+$/i.test(id) || !Number.isSafeInteger(count) || Number(count) < 0) {
    throw new Error("Invalid layer metadata");
  }
  if (count) {
    blobs[id] = (await readFile(join(layerDir, id + ".ply"))).toString("base64");
  }
}
// The GLB already carries every mesh and material. Avoid embedding sampled
// surfaces a second time in the offline viewer's JSON.
const objects = recipe.objects.map(({ id, label, layer, metric, held_iou, held_frame, illustrative, clearance, inferred_from_panel }: {
  illustrative?: boolean; clearance?: { cleared: number; checked: number }; inferred_from_panel?: string;
  id: string; label: string; layer: string; metric?: string; held_iou?: number; held_frame?: number;
}) => ({ id, label, layer, metric, held_iou, held_frame, illustrative, clearance, inferred_from_panel }));
const directory = dirname(output);
const groups = [];
for (const row of recipe.diagnostics ?? []) {
  if (!row.parts) continue;
  const { frames, meshes, ...summary } = row.parts;
  const refined = meshes.filter((m: { parallax?: { geometry?: { accepted: boolean } } }) =>
    m.parallax?.geometry?.accepted).length;
  row.parts = { ...summary, candidates: meshes.length, refined };
  if (!frames.length) continue;
  if (!/^[a-z0-9-]+$/i.test(row.track)) throw new Error("Unsafe track name");
  const parts = [];
  for (const [index, mesh] of meshes.entries()) {
    const file = "parts/part-" + row.track + "-" + (index + 1) + ".glb";
    const bytes = await readFile(join(directory, file));
    const eye = recipe.cameras?.find((c: { id: number }) => c.id === mesh.held_frame)?.position;
    // The exported object's pivot is local. Compute the viewing direction
    // while both camera and source vertices are still in room coordinates.
    const direction = eye?.map((e: number, axis: number) => e -
      mesh.vertices.reduce((sum: number, v: number[]) => sum + v[axis], 0) / mesh.vertices.length);
    parts.push({ file, direction, temporal: mesh.temporal, alignment: mesh.alignment,
      outline: mesh.check_outline, local: mesh.local_window, contrastFrames: mesh.contrast_frames,
      blob: bytes.toString("base64"), observations: mesh.observations,
      frame: mesh.held_frame, overlap: mesh.held_iou, flat: mesh.flat, topology: mesh.topology, parallax: mesh.parallax, attachment: mesh.attachment });
  }
  const parent = recipe.objects.find((o: { id: string }) => o.id === row.track);
  const assembly = parts.length && parent?.layer === "object" ?
    (await readFile(join(directory, row.track + ".glb"))).toString("base64") : undefined;
  // Hull-only exports use a local pivot, with axes parallel to room axes.
  // Show recovered neighbors in context without merging the downloads.
  const neighbors = [];
  if (parts.some(p => p.attachment)) {
    if (!assembly) throw new Error("Missing assembly for attached geometry");
    for (const extra of recipe.diagnostics) {
      if (extra.remainder?.inner !== row.track) continue;
      const item = recipe.objects.find((o: { id: string }) => o.id === extra.track);
      if (!item || !parent || item.angle || parent.angle || !/^[a-z0-9-]+$/i.test(item.id)) {
        throw new Error("Missing or incompatible geometry for mask difference");
      }
      neighbors.push({ id: item.id,
        offset: item.position.map((v: number, i: number) => v - parent.position[i]),
        blob: (await readFile(join(directory, item.id + ".glb"))).toString("base64") });
    }
  }
  const pose = assembly ? { position: parent.position, angle: parent.angle } : undefined;
  groups.push({ id: row.track, label: row.label, frames, parts, refined, assembly, pose, neighbors, ...summary });
}
if (groups.length) {
  groups.sort((a, b) => b.refined - a.refined || b.parts.length - a.parts.length || b.nested - a.nested);
  const images: Record<number, string> = {};
  for (const group of groups) {
    for (const { frame } of group.frames) {
      if (!Number.isSafeInteger(frame)) throw new Error("Invalid source frame");
      images[frame] ??= (await readFile(join(directory, "source", "parts-" + frame + ".png"))).toString("base64");
    }
  }
  await pack("parts", join(directory, "parts.html"), { groups, images });
}
await pack("review", output, { recipe: { ...recipe, objects }, layers, blobs, glb: (await readFile(meshPath)).toString("base64") });

async function pack(name: string, file: string, data: unknown) {
  const bundle = await Bun.build({
    entrypoints: [join(import.meta.dir, name + ".ts")],
    target: "browser",
    format: "iife",
    minify: true,
    plugins: [{
      name: "local-viewer-runtime",
      setup(builder) {
        builder.onResolve({ filter: /^(three|@sparkjsdev\/spark)(\/|$)/ }, ({ path }) => {
          if (path === "three") {
            return { path: join(runtime, "three/build/three.module.js") };
          }
          if (path === "@sparkjsdev/spark") {
            return { path: join(runtime, path, "dist/spark.module.js") };
          }
          return { path: join(runtime, path.replace("three/addons/", "three/examples/jsm/")) };
        });
      },
    }],
  });
  if (!bundle.success) {
    throw new AggregateError(bundle.logs);
  }
  const template = await readFile(join(import.meta.dir, name + ".html"), "utf8");
  const licenses = await Promise.all(["three", "@sparkjsdev/spark"].map(
    name => readFile(join(runtime, name, "LICENSE"), "utf8"),
  ));
  const script = (await bundle.outputs[0].text()).replaceAll(/<\/script/gi, "<\\/script");
  const payload = JSON.stringify(data).replaceAll("<", "\\u003c");
  const page = template + '\n<script type="application/json" id="payload">' + payload +
    '</script>\n<script>' + script + '</script>\n<!--\n' + licenses.join("\n") + '\n-->';
  await writeFile(file, page, { flag: "wx" });
}
