/** Object detection and the generated models of one reconstruction. */
import { createHash } from "node:crypto";
import { link, mkdir, rename, writeFile } from "node:fs/promises";
import { join, resolve, sep } from "node:path";
import type { ModelCandidate, ObjectModels } from "../../apps/web/src/localObjects";
import { receiveFrames } from "./frames";

export async function detect(request: Request, scratch: string, savedInventory?: string): Promise<Response> {
  const labels = (process.env.VIDEO_TO_3D_OBJECT_LABELS ?? "").split(",").map(label => label.trim()).filter(Boolean);
  const { manifest, frames } = await receiveFrames(await request.formData(), scratch);
  if (savedInventory && await Bun.file(savedInventory).exists()) {
    const bytes = await Bun.file(savedInventory).arrayBuffer();
    const saved = JSON.parse(new TextDecoder().decode(bytes));
    const matches = saved.frames?.length === frames.length && frames.every((frame, index) => {
      const stored = saved.frames[index];
      return stored?.frame_index === index && stored.content_hash === frame.content_hash &&
        stored.width === frame.width && stored.height === frame.height;
    });
    if (!matches || (labels.length > 0 && JSON.stringify(saved.vocabulary?.terms) !== JSON.stringify(labels)) ||
        (labels.length === 0 && saved.vocabulary?.source === "project")) {
      throw new Error("Existing detection file belongs to different frames or object labels. Choose a fresh output directory.");
    }
    // The browser also validates this document through the same Rust contract as manual imports.
    return new Response(bytes, { headers: { "Content-Type": "application/json" } });
  }
  const inventory = join(scratch, "objects.json");
  const child = Bun.spawn(["cargo", "run", "--quiet", "--release", "-p", "video-to-3d-cli", "--", "detect", manifest, ...labels], {
    env: { ...process.env, VIDEO_TO_3D_SEMANTIC_SIDECAR: process.env.VIDEO_TO_3D_SEMANTIC_SIDECAR
      ?? resolve("tools/semantic-sidecar/video-to-3d-semantic-sidecar") },
    stdout: Bun.file(inventory), stderr: "inherit",
  });
  if (await child.exited !== 0) {
    const result = await Bun.file(inventory).text();
    throw new Error(result ? JSON.parse(result).error : "Unable to start native object detection");
  }
  // Publish a complete Rust-validated artifact before the browser receives it. A
  // disconnected browser can resume with the exact same frame evidence.
  if (savedInventory) { await link(inventory, savedInventory); }
  return new Response(await Bun.file(inventory).arrayBuffer(), { headers: { "Content-Type": "application/json" } });
}

export type ModelRun = {
  directory: string;
  models: ObjectModels;
  assets: Map<string, string>;
};

export async function nativeObjects(args: string[], scratch: string) {
  const report = join(scratch, "native-result.json");
  const child = Bun.spawn(["cargo", "run", "--quiet", "--release", "-p", "video-to-3d-cli", "--", ...args], {
    env: { ...process.env, VIDEO_TO_3D_OBJECT_GENERATION_SIDECAR: process.env.VIDEO_TO_3D_OBJECT_GENERATION_SIDECAR
      ?? resolve("tools/semantic-sidecar/video-to-3d-object-generation-sidecar") },
    stdout: Bun.file(report), stderr: "inherit",
  });
  if (await child.exited !== 0) {
    const message = await Bun.file(report).text();
    throw new Error(message ? JSON.parse(message).error : "The native object reconstruction command failed");
  }
}

async function loadModels(directory: string, publishedDirectory = directory): Promise<ModelRun> {
  const [generation, placement, references, multiview] = await Promise.all(["generation", "placement", "references", "multiview"]
    .map(name => Bun.file(join(directory, name + ".json")).json()));
  const token = crypto.randomUUID();
  const assets = new Map<string, string>();
  const candidates: ModelCandidate[] = [];
  async function meshUrl(output?: { path: string }) {
    if (!output) { return null; }
    const file = resolve(directory, output.path);
    if (!file.startsWith(directory + sep) || !file.endsWith(".glb") || !await Bun.file(file).exists()) {
      throw new Error("Reconstructed object mesh is missing or outside the run directory");
    }
    const index = String(assets.size);
    assets.set(index, resolve(publishedDirectory, output.path));
    return `/local/models/${token}/${index}.glb`;
  }
  const primary = new Map<string, { frame_index: number; crop: [number, number, number, number] }>(
    references.packages.map((pkg: {object: string; primary: {frame_index: number; crop: [number, number, number, number]}}) => [pkg.object, pkg.primary]));
  for (const item of multiview.objects) {
    const view = primary.get(item.object);
    candidates.push({ method: "multiview", object: item.object, label: item.label,
      frame: view?.frame_index ?? item.views[0] ?? null, crop: view?.crop ?? null, triangles: item.output?.triangles ?? 0, meshUrl: await meshUrl(item.output),
      placement: item.validation?.verdict ?? "unplaced", reason: item.reason || item.validation?.reason || "" });
  }
  for (const item of generation.objects) {
    const { object, label, frame_index } = item.request;
    const decision = placement.placements.find((entry: { object: string }) => entry.object === object)?.validation;
    const unplaced = placement.unplaced.find((entry: { object: string }) => entry.object === object);
    candidates.push({ method: "triposr", object, label, frame: frame_index, crop: item.request.crop, triangles: item.output?.triangles ?? 0,
      meshUrl: await meshUrl(item.output), placement: decision?.verdict ?? "unplaced", reason: item.failure ?? decision?.reason ?? unplaced?.reason ?? "" });
  }
  return { directory: publishedDirectory, assets, models: { token, candidates, unpackaged: references.unpackaged.length,
    unavailableReason: generation.unavailable_reason ?? references.unavailable_reason } };
}

export async function generate(request: Request, scratch: string, modelRoot: string, persistent: boolean) {
  const form = await request.formData();
  const { manifest, frames } = await receiveFrames(form, scratch);
  const inventory = form.get("inventory");
  const geometry = form.get("geometry");
  if (!(inventory instanceof Blob) || !(geometry instanceof Blob)) {
    throw new Error("Object reconstruction requires a detection inventory and calibrated geometry");
  }
  const [inventoryText, geometryText] = await Promise.all([inventory.text(), geometry.text()]);
  const identity = createHash("sha256").update("studio-object-models/4\0").update(inventoryText)
    .update("\0").update(geometryText).update("\0").update(frames.map(f => f.content_hash).join("\n")).digest("hex");
  const directory = persistent ? modelRoot : join(modelRoot, identity);
  const identityFile = Bun.file(join(directory, "inputs.sha256"));
  if (await identityFile.exists()) {
    if ((await identityFile.text()).trim() !== identity) {
      throw new Error("Existing object models belong to another reconstruction. Choose a fresh output directory.");
    }
    return loadModels(directory);
  }
  const staging = join(scratch, "models");
  await mkdir(staging);
  const inventoryFile = join(scratch, "objects.json");
  const geometryFile = join(staging, "geometry.json");
  await Promise.all([writeFile(inventoryFile, inventoryText), writeFile(geometryFile, geometryText)]);
  await nativeObjects(["generate-objects", manifest, inventoryFile, geometryFile, staging], scratch);
  const run = await loadModels(staging, directory);
  await writeFile(join(staging, "inputs.sha256"), identity + "\n");
  try {
    await rename(staging, directory);
  } catch (error) {
    // A second converter can finish the same clip while this one is generating.
    if (await identityFile.exists() && (await identityFile.text()).trim() === identity) {
      return loadModels(directory);
    }
    throw error;
  }
  return run;
}
