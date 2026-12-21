import { expect, test } from "bun:test";
import { cp, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { loadSceneBundle, type BundleFetch } from "../apps/web/src/sceneBundle";

// Produced by the Rust exporter; `committed_hybrid_bundle_fixture_matches_the_exporter` keeps it current.
const fixture = join(import.meta.dir, "../crates/video-to-3d-core/tests/fixtures/web-bundle-hybrid");

// Serves files from a directory only: no provider and no network.
function directoryFetch(root: string): { fetch: BundleFetch; requested: string[] } {
  const requested: string[] = [];
  return {
    requested,
    fetch: async (url) => {
      requested.push(url);
      try {
        const bytes = await readFile(join(root, url.replace(/^bundle\//, "")));
        return { ok: true, status: 200, arrayBuffer: async () => bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer };
      } catch {
        return { ok: false, status: 404, arrayBuffer: async () => new ArrayBuffer(0) };
      }
    },
  };
}

test("loads the exporter's hybrid bundle from a clean copy and verifies every payload", async () => {
  const clean = await mkdtemp(join(tmpdir(), "scene-bundle-"));
  try {
    await cp(fixture, clean, { recursive: true });
    const { fetch, requested } = directoryFetch(clean);
    const bundle = await loadSceneBundle("bundle", fetch);
    expect(bundle.manifest.representation).toBe("hybrid");
    expect(bundle.viewer.assets.room).toEqual({ role: "environment", available: ["mesh", "splat"], display: "splat" });
    expect(bundle.viewer.assets.chair.display).toBe("mesh");
    expect(bundle.viewer.frame.unit).toBe("meters");
    expect([...bundle.resources.keys()].sort()).toEqual(["audio", "chair-mesh", "env-mesh", "env-splat"]);
    expect(new TextDecoder().decode(bundle.resources.get("env-splat"))).toBe("ply splat payload");
    expect(requested.every((url) => url.startsWith("bundle/"))).toBe(true);
  } finally {
    await rm(clean, { recursive: true, force: true });
  }
});

test("rejects a tampered payload", async () => {
  const clean = await mkdtemp(join(tmpdir(), "scene-bundle-"));
  try {
    await cp(fixture, clean, { recursive: true });
    const manifest = JSON.parse(await readFile(join(clean, "bundle.json"), "utf8"));
    await writeFile(join(clean, manifest.resources["env-splat"].path), "tampered");
    await expect(loadSceneBundle("bundle", directoryFetch(clean).fetch)).rejects.toThrow("hash mismatch");
  } finally {
    await rm(clean, { recursive: true, force: true });
  }
});
