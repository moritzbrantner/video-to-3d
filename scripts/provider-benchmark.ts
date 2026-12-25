/**
 * Run built-in, learned and hybrid reconstruction on the same keyframes and compare them (#81).
 *
 *   heavy --gpu bun scripts/provider-benchmark.ts <fixture> <keyframes.json> <registered.json> \
 *     <sparse-work> <output-dir> [--tum <extracted-tum-rgbd>]
 *
 * Each mode is timed as a whole. The learned profile comes from VIDEO_TO_3D_LEARNED_DEPTH, as in
 * Studio. Rust verifies every mode with the same thresholds and writes the comparison.
 */
import { mkdir } from "node:fs/promises";
import { join, resolve } from "node:path";
import { nativeCli, repository } from "./settings";

type Mode = "built-in" | "learned" | "hybrid";

/** The last JSON record `tools/learned-depth/infer.py` writes to stderr. */
export function inferenceRecord(stderr: string) {
  const line = stderr.split("\n").reverse().find(text => text.startsWith("{") && text.includes("inference_seconds"));
  if (!line) throw new Error("learned run wrote no inference record");
  const record = JSON.parse(line) as { model: string; profile: string; inference_seconds: number; peak_reserved_bytes: number };
  return {
    provider: `${record.model} (${record.profile})`,
    cost: { inference_seconds: record.inference_seconds, peak_device_mib: record.peak_reserved_bytes / 2 ** 20 },
  };
}

const DENSE_SCRIPT = resolve(repository, "tools/colmap-dense/reconstruct.py");

/** The COLMAP the built-in mode runs, as its script pins it. */
export function denseProvider(script: string) {
  const version = /"pycolmap-cuda12==([\w.]+)"/.exec(script)?.[1];
  if (!version) throw new Error(`${DENSE_SCRIPT} pins no pycolmap-cuda12 version`);
  return `colmap-patch-match (${version})`;
}

async function run(args: string[]) {
  const started = performance.now();
  const child = Bun.spawn(args, { stdout: "pipe", stderr: "pipe" });
  const [code, stdout, stderr] = await Promise.all([
    child.exited, new Response(child.stdout).text(), new Response(child.stderr).text(),
  ]);
  if (code !== 0) throw new Error(`${args.join(" ")} failed (${code}): ${stderr.trim().split("\n").at(-1)}`);
  return { stdout, stderr, seconds: (performance.now() - started) / 1000 };
}

async function main(argv: string[]) {
  const tumAt = argv.indexOf("--tum");
  const tum = tumAt >= 0 ? argv.splice(tumAt, 2)[1] : undefined;
  const [fixture, keyframes, registered, sparse, output] = argv;
  if (!output) {
    console.error("usage: provider-benchmark.ts <fixture> <keyframes.json> <registered.json> <sparse-work> <output-dir> [--tum <dataset>]");
    process.exit(64);
  }
  const cli = nativeCli(process.env);
  const builtIn = denseProvider(await Bun.file(DENSE_SCRIPT).text());
  await mkdir(output);
  const manifest = await Bun.file(keyframes).bytes();
  const hash = "sha256:" + new Bun.CryptoHasher("sha256").update(manifest).digest("hex");
  const frames = JSON.parse(new TextDecoder().decode(manifest)).frames.length;
  const learned = resolve(repository, "tools/learned-depth/run.sh");
  const modes: [Mode, (glb: string) => string[]][] = [
    ["built-in", glb => [resolve(repository, "tools/colmap-dense/run.sh"), keyframes, registered, sparse, glb]],
    ["learned", glb => [learned, keyframes, glb]],
    ["hybrid", glb => [learned, keyframes, glb, "--registration", registered]],
  ];
  const runs = [];
  for (const [mode, command] of modes) {
    const glb = join(output, `${mode}.glb`);
    const result = await run(command(glb));
    const heldOut = tum
      ? JSON.parse((await run(["uv", "run", "--script", resolve(repository, "tools/colmap-dense/score_surface.py"),
        ...(mode === "built-in" ? [] : ["--learned"]), glb, tum, keyframes])).stdout)
      : undefined;
    const record = mode === "built-in"
      ? { provider: builtIn, cost: {} }
      : inferenceRecord(result.stderr);
    runs.push({
      fixture, keyframes: hash, frames, mode, provider: record.provider,
      surface: JSON.parse(result.stdout),
      ...(heldOut ? { held_out: heldOut } : {}),
      cost: { wall_seconds: result.seconds, ...record.cost },
    });
    console.error(`${fixture} ${mode}: ${result.seconds.toFixed(1)} s`);
  }
  const path = join(output, "runs.json");
  await Bun.write(path, JSON.stringify({ version: 1, runs }, null, 2));
  const child = Bun.spawn([cli, "provider-benchmark", path], { stdout: "pipe", stderr: "inherit" });
  const report = await new Response(child.stdout).text();
  await Bun.write(join(output, "comparison.json"), report);
  process.exit(await child.exited);
}

if (import.meta.main) await main(Bun.argv.slice(2));
