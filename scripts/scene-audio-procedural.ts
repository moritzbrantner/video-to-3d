/**
 * Default offline adapter for `scripts/scene-audio.ts` (#92).
 *
 * asset-tooling's `audio.model.generate@1` takes an injected adapter and a
 * content-addressed model bundle. No free, local text-to-ambience model is
 * pinned yet, so this adapter is an honest placeholder provider: seeded,
 * integer-PRNG noise shaped by the request (a soft loopable bed for stereo
 * ambience, a decaying burst for mono interaction one-shots). It ignores the
 * prompt text, says so in its observations, and its receipt names it, so the
 * generated clips are never mistaken for model output. A real model adapter
 * replaces it through `--adapter <module>` without changing the scene contract.
 */
export type AudioModelRequest = {
  prompt: string;
  seed?: string;
  sampleRate: number;
  channels: number;
  frameCount?: number;
};

export type SceneAudioAdapterModule = {
  adapter: {
    id: string;
    version: string;
    reproducibility: "exact" | "approximate";
    generate(request: AudioModelRequest): Promise<{
      audio: { sampleRate: number; channels: number; samples: Int16Array };
      observations?: Record<string, unknown>;
    }>;
  };
  model: { id: string; revision: string; bytes: Uint8Array };
};

const MODEL_ID = "video-to-3d.procedural-noise";
const MODEL_REVISION = "1";

/** SplitMix32-style integer PRNG; exact across platforms. */
function prng(seed: number) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x9e3779b9) >>> 0;
    let z = state;
    z = Math.imul(z ^ (z >>> 16), 0x85ebca6b) >>> 0;
    z = Math.imul(z ^ (z >>> 13), 0xc2b2ae35) >>> 0;
    return ((z ^ (z >>> 16)) >>> 0) / 0x1_0000_0000 - 0.5;
  };
}

function generate(request: AudioModelRequest) {
  const frames = request.frameCount ?? request.sampleRate;
  const { channels } = request;
  const samples = new Int16Array(frames * channels);
  const ambient = channels === 2;
  const fade = Math.min(Math.floor(frames / 8), Math.floor(request.sampleRate / 4));
  for (let channel = 0; channel < channels; channel += 1) {
    const random = prng(Number(request.seed ?? "0") + channel * 7919);
    let low = 0;
    let envelope = 1;
    // One-pole low-pass: a warm bed for ambience, brighter for one-shots.
    const smoothing = ambient ? 0.02 : 0.25;
    const decay = 1 - 6 / frames;
    for (let frame = 0; frame < frames; frame += 1) {
      low += smoothing * (random() - low);
      let gain = ambient ? 0.25 : 0.6 * envelope;
      envelope *= decay;
      if (frame < fade) gain *= frame / fade;
      if (frames - 1 - frame < fade) gain *= (frames - 1 - frame) / fade;
      samples[frame * channels + channel] = Math.round(Math.max(-1, Math.min(1, low * 4 * gain)) * 32767);
    }
  }
  return {
    audio: { sampleRate: request.sampleRate, channels, samples },
    observations: { procedural: ambient ? "ambient-bed" : "decaying-burst", promptUsed: false },
  };
}

const module: SceneAudioAdapterModule = {
  adapter: {
    id: "video-to-3d.procedural-noise-adapter",
    version: "1",
    reproducibility: "exact",
    async generate(request) {
      return generate(request);
    },
  },
  model: {
    id: MODEL_ID,
    revision: MODEL_REVISION,
    bytes: new TextEncoder().encode(JSON.stringify({ model: MODEL_ID, revision: MODEL_REVISION, kind: "procedural" })),
  },
};

export default module;
