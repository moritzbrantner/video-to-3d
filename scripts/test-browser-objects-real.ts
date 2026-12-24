/**
 * Explicit real-model acceptance of in-browser object detection (#214).
 *
 * Runs the production `detectInBrowser` (Transformers.js, WebGPU) in actual
 * Chromium over the pinned 18-frame TUM browser capture (#179), validates the
 * artifact with the Rust core (WASM), reports the yellow-die detections, then
 * runs again in the same browser profile to show the weights come from the
 * cache. A second, WebGPU-less browser must report detection unavailable.
 * Needs a GPU and network access on the first run; CI does not run it.
 *
 * ```sh
 * bun run wasm:build
 * VIDEO_TO_3D_REAL_ROOM_INPUT=/path/to/video179-browser-input \
 *   heavy --gpu bun scripts/test-browser-objects-real.ts [--report report.json]
 * ```
 */
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { chromium } from "playwright-core";
import init, { validate_semantic_inventory } from "../apps/web/public/wasm/video_to_3d_wasm.js";

/** Same prompts as the native real-model test (semantic_inventory_real.rs). */
const VOCABULARY = ["yellow die", "teddy bear", "globe", "chair", "desk", "monitor", "keyboard", "wall", "floor"];
const WITNESS = "sha256:f45e0cf9ade9a203dc52da6be87c6154ef5c501b454eedbc3d6ec63f46bea92d";

const root = process.env.VIDEO_TO_3D_REAL_ROOM_INPUT;
assert(root, "set VIDEO_TO_3D_REAL_ROOM_INPUT to the #179 browser capture");
const manifestBytes = readFileSync(join(root, "browser-frames.json"));
assert.equal(`sha256:${createHash("sha256").update(manifestBytes).digest("hex")}`, WITNESS, "pinned capture identity");
const manifest = JSON.parse(manifestBytes.toString()) as {
  frames: { frame_index: number; path: string; width: number; height: number; content_hash: string }[];
};
const frames = manifest.frames.map((frame) => ({ ...frame, bytes: readFileSync(join(root, frame.path)) }));
const reportIndex = process.argv.indexOf("--report");
const report = reportIndex >= 0 ? resolve(process.argv[reportIndex + 1]!) : null;

const bundle = await Bun.build({
  entrypoints: [resolve("apps/web/src/browserObjects.ts")],
  target: "browser",
  define: { "process.env.NEXT_PUBLIC_BASE_PATH": "\"\"" },
});
assert(bundle.success, bundle.logs.join("\n"));
const module = await bundle.outputs[0]!.text();
const publicWasm = resolve("apps/web/public/wasm");
const server = Bun.serve({ hostname: "127.0.0.1", port: 0, fetch(request) {
  const path = new URL(request.url).pathname;
  if (path === "/") { return new Response("<!doctype html><title>Browser objects</title>", { headers: { "content-type": "text/html" } }); }
  if (path === "/objects.js") { return new Response(module, { headers: { "content-type": "text/javascript" } }); }
  if (path.startsWith("/wasm/")) {
    const file = Bun.file(join(publicWasm, path.slice("/wasm/".length)));
    return new Response(file);
  }
  const frame = /^\/frames\/(\d+)$/.exec(path);
  if (frame) { return new Response(frames[Number(frame[1])]!.bytes); }
  return new Response("not found", { status: 404 });
} });

type Run = { json: string; elapsed: number; status: string[] };
async function detect(page: import("playwright-core").Page, terms: string[] | null): Promise<Run> {
  return page.evaluate(async ({ count, sizes, terms }) => {
    const { detectInBrowser } = await import("/objects.js");
    const sampled = await Promise.all(Array.from({ length: count }, async (_, index) => {
      const rgba = new Uint8Array(await (await fetch(`/frames/${index}`)).arrayBuffer());
      return { ...sizes[index], rgba, time: index, thumbnail: "" };
    }));
    const hashes = await Promise.all(sampled.map(async ({ rgba }) => "sha256:" +
      Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256", rgba)), (b) => b.toString(16).padStart(2, "0")).join("")));
    const status: string[] = [];
    const started = performance.now();
    const json = await detectInBrowser(sampled, hashes, (message: string) => status.push(message), terms ?? undefined);
    return { json, elapsed: (performance.now() - started) / 1000, status };
  }, { count: frames.length, sizes: frames.map(({ width, height }) => ({ width, height })), terms });
}

await init({ module_or_path: await Bun.file(join(publicWasm, "video_to_3d_wasm_bg.wasm")).arrayBuffer() });
const profile = mkdtempSync(join(process.env.TMPDIR ?? tmpdir(), "browser-objects-"));
const results: Record<string, unknown> = {};
try {
  const gpu = await chromium.launchPersistentContext(profile, {
    headless: true, // The headless shell exposes the hardware adapter; full headless Chromium falls back.
    args: ["--enable-unsafe-webgpu", "--disable-gpu-watchdog", "--enable-features=Vulkan", "--use-angle=vulkan"],
  });
  try {
    const page = await gpu.newPage();
    page.on("console", (message) => { if (message.type() === "error") console.error(`[browser] ${message.text()}`); });
    await page.goto(`http://127.0.0.1:${server.port}/`);
    const hub: string[] = [];
    page.on("request", (request) => { if (request.url().includes("huggingface.co")) hub.push(request.url()); });

    const first = await detect(page, VOCABULARY);
    const inventory = JSON.parse(first.json);
    validate_semantic_inventory(inventory);
    assert.equal(inventory.status, "available", inventory.unavailable_reason);
    assert.deepEqual(inventory.frames.map((f: { content_hash: string }) => f.content_hash), frames.map((f) => f.content_hash));
    assert.equal(inventory.provider.runtime.device, "webgpu");
    const die = inventory.observations.filter((o: { label: string }) => o.label === "yellow die");
    const dieFrames = [...new Set(die.map((o: { frame_index: number }) => o.frame_index))].sort((a, b) => Number(a) - Number(b));
    console.log(`first run ${first.elapsed.toFixed(1)} s on ${inventory.provider.runtime.device_name}: ` +
      `${inventory.observations.length} observations, ${inventory.tracks.length} tracks, ` +
      `yellow die in frames ${JSON.stringify(dieFrames)} (independent inventory: 0, 1, 2, 15, 16, 17)`);
    assert(die.some((o: { mask: unknown }) => o.mask), "a masked yellow-die candidate");

    const firstDownloads = hub.length;
    hub.length = 0;
    const second = await detect(page, VOCABULARY);
    validate_semantic_inventory(JSON.parse(second.json));
    const weightFetches = hub.filter((url) => url.includes("/resolve/"));
    console.log(`second run ${second.elapsed.toFixed(1)} s, ${weightFetches.length} weight downloads (first run: ${firstDownloads} hub requests)`);
    assert.equal(weightFetches.length, 0, "weights are reused from the browser cache");
    results.available = { elapsed_seconds: first.elapsed, cached_elapsed_seconds: second.elapsed, die_frames: dieFrames,
      observations: inventory.observations.length, tracks: inventory.tracks, runtime: inventory.provider.runtime,
      measurements: inventory.measurements, models: inventory.provider.models };
  } finally {
    await gpu.close();
  }

  const plain = await chromium.launch({ headless: true, args: ["--disable-gpu"] });
  try {
    const page = await plain.newPage();
    await page.goto(`http://127.0.0.1:${server.port}/`);
    const hasGpu = await page.evaluate(async () => Boolean("gpu" in navigator && await (navigator as unknown as { gpu: { requestAdapter(): Promise<unknown> } }).gpu.requestAdapter()));
    const { json } = await detect(page, null);
    const inventory = JSON.parse(json);
    validate_semantic_inventory(inventory);
    console.log(`without WebGPU (adapter ${hasGpu ? "present" : "absent"}): ${inventory.status} — ${inventory.unavailable_reason}`);
    if (!hasGpu) {
      assert.equal(inventory.status, "unavailable");
      assert.equal(inventory.observations.length, 0);
    }
    results.without_webgpu = { adapter: hasGpu, status: inventory.status, reason: inventory.unavailable_reason };
  } finally {
    await plain.close();
  }
} finally {
  server.stop(true);
  rmSync(profile, { recursive: true, force: true });
}
if (report) { writeFileSync(report, JSON.stringify(results, null, 2)); }
console.log("in-browser object detection acceptance passed");
