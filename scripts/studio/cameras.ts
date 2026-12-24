/** Which program registers the cameras, and the local COLMAP registration itself. */
import { rm } from "node:fs/promises";
import { join, resolve } from "node:path";
import { receiveFrames } from "./frames";

export type NativeProviderChoice = { provider: "colmap" | "rust"; reason: string };

/** COLMAP is the native default until a Rust parity record on the pinned videos says otherwise (#204). */
export async function chooseNativeProvider(
  selected = process.env.VIDEO_TO_3D_NATIVE_PROVIDER,
  record = resolve("benchmarks/native-provider-parity.json"),
): Promise<NativeProviderChoice> {
  if (selected === "colmap" || selected === "rust") {
    return { provider: selected, reason: `Selected by VIDEO_TO_3D_NATIVE_PROVIDER=${selected}.` };
  }
  if (selected && selected !== "auto") {
    throw new Error(`VIDEO_TO_3D_NATIVE_PROVIDER must be colmap, rust or auto, not ${selected}`);
  }
  if (!await Bun.file(record).exists()) {
    return { provider: "colmap", reason: "No Rust parity record exists yet." };
  }
  const child = Bun.spawn(["cargo", "run", "--quiet", "--release", "-p", "video-to-3d-cli", "--",
    "native-provider", record, resolve("benchmarks/real-video-corpus.json")], { stdout: "pipe", stderr: "inherit" });
  const [code, document] = await Promise.all([child.exited, new Response(child.stdout).text()]);
  const output = JSON.parse(document || "{}");
  if (code !== 0 || !output.preference) {
    return { provider: "colmap", reason: `Could not read the Rust parity record: ${output.error ?? "exit " + code}.` };
  }
  return { provider: output.preference.provider, reason: output.preference.reason };
}

export async function registerCameras(request: Request, scratch: string, registrations: Map<string, string>) {
  const { manifest } = await receiveFrames(await request.formData(), scratch);
  const output = join(scratch, "registered-geometry.json");
  const sidecar = process.env.VIDEO_TO_3D_CAMERA_SIDECAR ?? resolve("tools/colmap-sparse/run.sh");
  const log = Bun.file(join(scratch, "camera-registration.log"));
  const dense = process.env.VIDEO_TO_3D_COLMAP_DENSE !== "0";
  const args = dense ? [manifest, output, join(scratch, "colmap")] : [manifest, output];
  const child = Bun.spawn([sidecar, ...args], { stdout: "ignore", stderr: log });
  if (await child.exited !== 0) {
    const diagnostic = await log.slice(-4096).text();
    throw new Error(diagnostic.trim().split("\n").slice(-2).join(" ") || "Camera registration failed");
  }
  const headers = new Headers({ "Content-Type": "application/json" });
  if (dense && await Bun.file(join(scratch, "colmap/selected-model.txt")).exists()) {
    const token = crypto.randomUUID();
    registrations.set(token, scratch);
    setTimeout(() => {
      if (registrations.delete(token)) {
        void rm(scratch, { recursive: true, force: true }).catch(console.error);
      }
    }, 20 * 60_000).unref();
    headers.set("X-Video-To-3D-Registration", token);
  }
  return new Response(await Bun.file(output).arrayBuffer(), { headers });
}
