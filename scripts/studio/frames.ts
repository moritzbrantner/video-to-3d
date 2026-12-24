/** Sampled frames as the native programs read them: raw pixels beside one manifest. */
import { createHash } from "node:crypto";
import { writeFile } from "node:fs/promises";
import { join } from "node:path";

export async function receiveFrames(form: FormData, scratch: string) {
  const metadata = form.get("frames");
  const pixels = form.getAll("pixels");
  if (typeof metadata !== "string") { throw new Error("Missing sampled frame metadata"); }
  const plan = JSON.parse(metadata);
  if (!Array.isArray(plan) || !plan.length || pixels.length !== plan.length) {
    throw new Error("Pixel files must match the sampled frames");
  }
  const frames = [];
  for (const [index, entry] of pixels.entries()) {
    const { width, height, time } = plan[index];
    if (!(entry instanceof Blob) || !Number.isSafeInteger(width) || width < 1 ||
        !Number.isSafeInteger(height) || height < 1 || !Number.isFinite(time) || time < 0 ||
        entry.size !== width * height * 4) {
      throw new Error("Invalid sampled frame");
    }
    const bytes = Buffer.from(await entry.arrayBuffer());
    const file = index + ".rgba";
    await writeFile(join(scratch, file), bytes);
    frames.push({ frame_index: index, pixels: file, width, height, timestamp_seconds: time,
      content_hash: "sha256:" + createHash("sha256").update(bytes).digest("hex") });
  }
  const manifest = join(scratch, "keyframes.json");
  await writeFile(manifest, JSON.stringify({ schema_version: 1, frames }));
  return { manifest, frames };
}
