/**
 * The VIDEO_TO_3D_* variables of the Bun entry points. Only this module reads them, and each entry
 * point reads them once when it starts. docs/configuration.md lists them. An empty value counts as
 * not set. A value that cannot be used is an error that names its variable.
 */
import { statSync } from "node:fs";
import { resolve } from "node:path";

export type Environment = Record<string, string | undefined>;

export const repository = resolve(import.meta.dir, "..");

const NATIVE_PROVIDERS = ["colmap", "rust", "auto"] as const;
export type NativeProviderSelection = typeof NATIVE_PROVIDERS[number];

/** "0" switches the learned surface off; the others are profiles of tools/learned-depth/infer.py. */
const LEARNED_DEPTH = ["0", "int8", "bf16", "da3-base", "dvlt"] as const;
export type LearnedProfile = Exclude<typeof LEARNED_DEPTH[number], "0">;

/** An optional provider program. When it is `missing`, the studio goes on without the provider. */
export type ProviderProgram = { path: string; missing: string | null };

export type StudioSettings = {
  nativeProvider: NativeProviderSelection;
  cameraSidecar: ProviderProgram;
  colmapDense: boolean;
  learnedProfile: LearnedProfile | null;
  learnedWindows: boolean;
  objectLabels: string[];
  semanticSidecar: ProviderProgram;
  objectGenerationSidecar: ProviderProgram;
};

export function studioSettings(environment: Environment): StudioSettings {
  const learned = choice(environment, "VIDEO_TO_3D_LEARNED_DEPTH", LEARNED_DEPTH, "int8");
  return {
    nativeProvider: choice(environment, "VIDEO_TO_3D_NATIVE_PROVIDER", NATIVE_PROVIDERS, "auto"),
    cameraSidecar: provider(environment, "VIDEO_TO_3D_CAMERA_SIDECAR", "tools/colmap-sparse/run.sh"),
    colmapDense: flag(environment, "VIDEO_TO_3D_COLMAP_DENSE", true),
    learnedProfile: learned === "0" ? null : learned,
    learnedWindows: flag(environment, "VIDEO_TO_3D_LEARNED_WINDOWS", false),
    objectLabels: (environment.VIDEO_TO_3D_OBJECT_LABELS ?? "").split(",").map(label => label.trim()).filter(Boolean),
    semanticSidecar: provider(environment, "VIDEO_TO_3D_SEMANTIC_SIDECAR",
      "tools/semantic-sidecar/video-to-3d-semantic-sidecar"),
    objectGenerationSidecar: provider(environment, "VIDEO_TO_3D_OBJECT_GENERATION_SIDECAR",
      "tools/semantic-sidecar/video-to-3d-object-generation-sidecar"),
  };
}

/** The Blender that packs converted scenes, or null when none is wanted. */
export function blenderProgram(environment: Environment): string | null {
  return program(environment, "VIDEO_TO_3D_BLENDER");
}

/** The built native command line. */
export function nativeCli(environment: Environment): string {
  const selected = program(environment, "VIDEO_TO_3D_CLI");
  if (selected) { return selected; }
  const built = resolve(repository, "target/release/video-to-3d");
  if (!programExists(built)) {
    throw new Error(`${built} does not exist. Build it with cargo build --release -p video-to-3d-cli, or set VIDEO_TO_3D_CLI.`);
  }
  return built;
}

function choice<const T extends string>(environment: Environment, name: string, choices: readonly T[], fallback: T): T {
  const value = environment[name];
  if (!value) { return fallback; }
  const known = choices.find(candidate => candidate === value);
  if (known === undefined) {
    throw new Error(`${name} must be ${choices.slice(0, -1).join(", ")} or ${choices.at(-1)}, not ${value}`);
  }
  return known;
}

function flag(environment: Environment, name: string, fallback: boolean): boolean {
  return choice(environment, name, ["0", "1"], fallback ? "1" : "0") === "1";
}

function program(environment: Environment, name: string): string | null {
  const path = environment[name];
  if (!path) { return null; }
  if (!programExists(path)) { throw new Error(missingProgram(name, path)); }
  return path;
}

function provider(environment: Environment, name: string, shipped: string): ProviderProgram {
  const path = environment[name];
  if (!path) { return { path: resolve(repository, shipped), missing: null }; }
  return { path, missing: programExists(path) ? null : missingProgram(name, path) };
}

const missingProgram = (name: string, path: string) => `${name} names ${path}, which does not exist`;

/** A path must be a file; a bare name must be on the PATH. */
function programExists(path: string): boolean {
  return path.includes("/") || path.includes("\\")
    ? statSync(path, { throwIfNoEntry: false })?.isFile() ?? false
    : Bun.which(path) !== null;
}
