/** Extract one continuous shot locally, removing baked-in padding by a centered crop. */
import { createHash } from "node:crypto";
import { mkdir, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { chromium } from "playwright-core";

const [file, output, ...parameters] = process.argv.slice(2);
const [start, fps, count, cropWidth, cropHeight] = parameters.map(Number);
const autoSize = parameters.length === 3;
if (!file || !output || (!autoSize && parameters.length !== 5) || !parameters.every(p => p && Number.isFinite(Number(p))) ||
    start < 0 || fps <= 0 || !Number.isInteger(count) || count < 3 || count > 120 ||
    (!autoSize && ![cropWidth, cropHeight].every(n => Number.isInteger(n) && n > 0 && n <= 2048))) {
  throw new Error("Usage: sample.ts VIDEO NEW_DIRECTORY START_SECONDS FPS COUNT(3–120) [WIDTH HEIGHT]");
}

const browser = await chromium.launch();
try {
  const page = await browser.newPage();
  await page.setContent('<input type="file"><video muted playsinline></video>');
  await page.locator("input").setInputFiles(file);
  const native = await page.evaluate(async () => {
    const video = document.querySelector("video")!;
    const ready = new Promise<void>((resolve, reject) => {
      video.onloadeddata = () => resolve();
      video.onerror = () => reject(new Error("Cannot decode this video"));
    });
    video.src = URL.createObjectURL(document.querySelector("input")!.files![0]);
    await ready;
    return { width: video.videoWidth, height: video.videoHeight, duration: video.duration };
  });
  const factor = Math.min(1, 1024 / Math.max(native.width, native.height));
  const width = autoSize ? Math.round(native.width * factor) : cropWidth;
  const height = autoSize ? Math.round(native.height * factor) : cropHeight;
  const available = Math.floor((native.duration - start) * fps);
  const samples = autoSize ? Math.min(count, available) : count;
  if (samples < 3 || !width || !height) {
    throw new Error("Too few frames or invalid video dimensions");
  }
  await mkdir(output);
  const frames: { frame_index: number; timestamp_seconds: number; pixels: string;
    content_hash: string; width: number; height: number }[] = [];
  await page.exposeFunction("saveFrame", async (timestamp: number, encoded: string) => {
    const index = frames.length;
    const pixels = index + ".rgba";
    const data = Buffer.from(encoded, "base64");
    if (data.length !== width * height * 4 || (index && timestamp <= frames[index - 1].timestamp_seconds)) {
      throw new Error("Invalid or repeated decoded frame. Check dimensions and reduce the sample rate.");
    }
    await writeFile(join(output, pixels), data);
    frames.push({ frame_index: index, width, height, timestamp_seconds: timestamp, pixels,
      content_hash: "sha256:" + createHash("sha256").update(data).digest("hex") });
  });
  await page.evaluate(async ({ start, fps, count, width, height }) => {
    const video = document.querySelector("video")!;
    const wait = (event: string) => new Promise<void>((resolve, reject) => {
      video.addEventListener(event, () => resolve(), { once: true });
      video.onerror = () => reject(new Error("Cannot decode this video"));
    });
    if (start + (count - 1) / fps >= video.duration) throw new Error("Shot extends past the video");
    const scale = Math.min(video.videoWidth / width, video.videoHeight / height);
    const w = width * scale, h = height * scale;
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const context = canvas.getContext("2d", { willReadFrequently: true })!;
    context.imageSmoothingQuality = "high";
    const { saveFrame } = window as Window & typeof globalThis & {
      saveFrame(time: number, encoded: string): Promise<void>;
    };
    // "seeked" can fire before the compositor holds the decoded frame. Until
    // then the constructor throws InvalidStateError. Wait up to two seconds.
    const decoded = async (source: HTMLVideoElement) => {
      for (let attempt = 0; ; ++attempt) {
        try {
          return new VideoFrame(source);
        } catch (error) {
          if (attempt === 100 || !(error instanceof DOMException) || error.name !== "InvalidStateError") throw error;
          await new Promise(resolve => setTimeout(resolve, 20));
        }
      }
    };
    for (let i = 0; i < count; ++i) {
      const seeked = wait("seeked");
      video.currentTime = start + i / fps;
      await seeked;
      // Capture the pixels and presentation timestamp from the same decoded
      // frame. The video element can still paint an empty canvas on first seek.
      const frame = await decoded(video);
      const time = frame.timestamp / 1e6;
      try {
        context.drawImage(frame, (video.videoWidth - w) / 2, (video.videoHeight - h) / 2, w, h, 0, 0, width, height);
      } finally {
        frame.close();
      }
      const image = context.getImageData(0, 0, width, height);
      await saveFrame(time, new Uint8Array(image.data.buffer).toBase64());
    }
  }, { start, fps, count: samples, width, height });
  await writeFile(join(output, "keyframes.json"), JSON.stringify({ schema_version: 1, frames }));
} finally {
  await browser.close();
}
