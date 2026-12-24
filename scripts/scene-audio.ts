/**
 * Dispatch a scene audio request (#92) through asset-tooling's provider-neutral
 * `audio.model.generate@1` operation.
 *
 *   bun scripts/scene-audio.ts <request.json> <project-root> <audio-dir> <results.json> [--adapter <module>]
 *
 * `request.json` comes from `video-to-3d audio-request`; `results.json` feeds
 * `video-to-3d attach-audio`. Each item runs independently: a failing item is
 * recorded as `failed` and never stops the others, and the visual scene is not
 * read or touched here at all. Clips are canonical PCM WAV, copied out of the
 * content-addressed store to `<project-root>/<audio-dir>/<item>.wav`.
 *
 * The adapter module default-exports `{ adapter, model }` (see
 * `scene-audio-procedural.ts`, the offline default).
 */
import { createHash } from "node:crypto";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { isAbsolute, join, normalize, resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { AUDIO_MODEL_GENERATE_OPERATION, createAudioModelGenerateOperationExecutor } from "asset-tooling/operations/audio/model";
import { resolveAssetObject, storeAssetObject } from "asset-tooling/operations/store";
import procedural, { type SceneAudioAdapterModule } from "./scene-audio-procedural";

export type AudioRequestItem = {
  id: string;
  kind: "ambient" | "object_sfx";
  target?: string;
  labels: string[];
  parameters: { prompt: string; seed: string; sampleRate: number; channels: number; frameCount: number };
};

export type SceneAudioRequest = { schema_version: 1; operation: string; scene: string; items: AudioRequestItem[] };

export type AudioResult =
  | {
      status: "generated";
      id: string;
      path: string;
      content_hash: string;
      generation: {
        operation: string;
        provider: string;
        model: string;
        reproducibility: "exact" | "approximate";
        prompt: string;
        source_inputs: string[];
      };
    }
  | { status: "failed"; id: string; reason: string };

export type SceneAudioResults = { schema_version: 1; items: AudioResult[] };

const OPERATION = `${AUDIO_MODEL_GENERATE_OPERATION.id}@${AUDIO_MODEL_GENERATE_OPERATION.version}`;

function contentHash(bytes: Uint8Array): string {
  return `sha256:${createHash("sha256").update(bytes).digest("hex")}`;
}

/** A project-relative directory that stays inside the project. */
function audioDirectory(value: string): string {
  const portable = normalize(value).replaceAll("\\", "/").replace(/\/+$/, "");
  if (!portable || isAbsolute(portable) || portable === "." || portable.split("/").includes("..")) {
    throw new Error(`audio directory \`${value}\` must be a relative path inside the project`);
  }
  return portable;
}

export async function dispatchSceneAudio(
  request: SceneAudioRequest,
  options: { projectRoot: string; audioDir: string; module?: SceneAudioAdapterModule },
): Promise<SceneAudioResults> {
  if (request.schema_version !== 1) throw new Error(`unsupported audio request schema version ${request.schema_version}`);
  if (request.operation !== OPERATION) {
    throw new Error(`audio request targets ${request.operation}; this dispatcher runs ${OPERATION}`);
  }
  const { adapter, model } = options.module ?? procedural;
  const root = resolve(options.projectRoot);
  const directory = audioDirectory(options.audioDir);
  await mkdir(join(root, directory), { recursive: true });
  const execute = createAudioModelGenerateOperationExecutor(adapter);
  const { asset: modelAsset } = await storeAssetObject(root, {
    bytes: Buffer.from(model.bytes),
    kind: "model",
    mediaType: "application/octet-stream",
    metadata: { model: model.id, revision: model.revision },
  });

  const items: AudioResult[] = [];
  for (const item of request.items) {
    try {
      const result = await execute(root, {
        parameters: { modelId: model.id, modelRevision: model.revision, ...item.parameters },
        inputs: { model: modelAsset },
      });
      const bytes = await resolveAssetObject(root, result.outputs.output);
      const path = `${directory}/${item.id}.wav`;
      await writeFile(join(root, path), bytes);
      items.push({
        status: "generated",
        id: item.id,
        path,
        content_hash: contentHash(bytes),
        generation: {
          operation: OPERATION,
          provider: `${adapter.id}@${adapter.version}`,
          model: `${model.id}@${model.revision}`,
          reproducibility: adapter.reproducibility,
          prompt: item.parameters.prompt,
          source_inputs: [`sha256:${modelAsset.sha256}`],
        },
      });
    } catch (error) {
      items.push({ status: "failed", id: item.id, reason: error instanceof Error ? error.message : String(error) });
    }
  }
  return { schema_version: 1, items };
}

if (import.meta.main) {
  const args = process.argv.slice(2);
  const adapterFlag = args.indexOf("--adapter");
  const adapterPath = adapterFlag >= 0 ? args.splice(adapterFlag, 2)[1] : undefined;
  if (args.length !== 4 || (adapterFlag >= 0 && !adapterPath)) {
    console.error("usage: bun scripts/scene-audio.ts <request.json> <project-root> <audio-dir> <results.json> [--adapter <module>]");
    process.exit(64);
  }
  const [requestPath, projectRoot, audioDir, resultsPath] = args;
  const module = adapterPath
    ? ((await import(pathToFileURL(resolve(adapterPath)).href)).default as SceneAudioAdapterModule)
    : undefined;
  const request = JSON.parse(await readFile(requestPath, "utf8")) as SceneAudioRequest;
  const results = await dispatchSceneAudio(request, { projectRoot, audioDir, module });
  // Never overwrite an earlier results document.
  await writeFile(resultsPath, `${JSON.stringify(results, null, 2)}\n`, { flag: "wx" });
  const failed = results.items.filter((item) => item.status === "failed");
  for (const item of failed) if (item.status === "failed") console.error(`audio item ${item.id} failed: ${item.reason}`);
  console.log(JSON.stringify({ command: "scene-audio", results: resultsPath, generated: results.items.length - failed.length, failed: failed.length }));
}
