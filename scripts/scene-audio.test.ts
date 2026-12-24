import { expect, test } from "bun:test";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createHash } from "node:crypto";
import procedural from "./scene-audio-procedural";
import { dispatchSceneAudio, type SceneAudioRequest } from "./scene-audio";

const request: SceneAudioRequest = {
  schema_version: 1,
  operation: "audio.model.generate@1",
  scene: `sha256:${"a".repeat(64)}`,
  items: [
    {
      id: "ambient",
      kind: "ambient",
      labels: ["kitchen"],
      parameters: { prompt: "Ambient background sound of a scene with kitchen.", seed: "11", sampleRate: 8000, channels: 2, frameCount: 4000 },
    },
    {
      id: "sfx.mug",
      kind: "object_sfx",
      target: "mug",
      labels: ["mug"],
      parameters: { prompt: "Short interaction sound of a mug being handled.", seed: "12", sampleRate: 8000, channels: 1, frameCount: 1200 },
    },
  ],
};

async function workspace(run: (root: string) => Promise<void>) {
  const root = await mkdtemp(join(tmpdir(), "scene-audio-"));
  try {
    await run(root);
  } finally {
    await rm(root, { recursive: true, force: true });
  }
}

test("generates canonical clips through asset-tooling with provider provenance", () =>
  workspace(async (root) => {
    const results = await dispatchSceneAudio(request, { projectRoot: root, audioDir: "audio" });
    expect(results.items.map((item) => item.status)).toEqual(["generated", "generated"]);
    const [ambient, mug] = results.items;
    if (ambient.status !== "generated" || mug.status !== "generated") throw new Error("unreachable");
    expect(ambient.path).toBe("audio/ambient.wav");
    const bytes = await readFile(join(root, ambient.path));
    expect(bytes.subarray(0, 4).toString("ascii")).toBe("RIFF");
    expect(bytes.length).toBe(44 + 4000 * 2 * 2);
    expect(ambient.content_hash).toBe(`sha256:${createHash("sha256").update(bytes).digest("hex")}`);
    expect(ambient.generation).toMatchObject({
      operation: "audio.model.generate@1",
      provider: "video-to-3d.procedural-noise-adapter@1",
      model: "video-to-3d.procedural-noise@1",
      reproducibility: "exact",
      prompt: request.items[0].parameters.prompt,
    });
    expect(ambient.generation.source_inputs).toHaveLength(1);
    expect((await readFile(join(root, mug.path))).length).toBe(44 + 1200 * 2);

    // Exact reproducibility: a second run gives identical bytes.
    await workspace(async (again) => {
      const replay = await dispatchSceneAudio(request, { projectRoot: again, audioDir: "audio" });
      expect(replay.items.map((item) => item.status === "generated" && item.content_hash)).toEqual(
        results.items.map((item) => item.status === "generated" && item.content_hash),
      );
    });
  }));

test("a failing item is recorded and never stops the others", () =>
  workspace(async (root) => {
    const flaky = {
      ...procedural,
      adapter: {
        ...procedural.adapter,
        async generate(input: Parameters<typeof procedural.adapter.generate>[0]) {
          if (input.channels === 1) throw new Error("model out of memory");
          return procedural.adapter.generate(input);
        },
      },
    };
    const results = await dispatchSceneAudio(request, { projectRoot: root, audioDir: "audio", module: flaky });
    expect(results.items[0].status).toBe("generated");
    expect(results.items[1]).toEqual({ status: "failed", id: "sfx.mug", reason: "model out of memory" });
  }));

test("rejects other operations and audio directories outside the project", () =>
  workspace(async (root) => {
    await expect(dispatchSceneAudio({ ...request, operation: "audio.model.generate@2" }, { projectRoot: root, audioDir: "audio" })).rejects.toThrow(
      "this dispatcher runs audio.model.generate@1",
    );
    await expect(dispatchSceneAudio(request, { projectRoot: root, audioDir: "../escape" })).rejects.toThrow("inside the project");
  }));
