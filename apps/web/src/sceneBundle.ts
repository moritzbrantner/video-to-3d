// Browser loader for the self-contained web scene bundle written by
// `video-to-3d export --target web` (#73). It reads only files inside the
// bundle, verifies each one against bundle.json with SHA-256 and never
// contacts a provider. Rendering the loaded scene belongs to the viewer (#71).

export type BundleRepresentation = "mesh" | "splat" | "hybrid";
export type BundleDisplayMode = "mesh" | "splat";

export interface BundleFile {
  path: string;
  content_hash: string;
  byte_length: number;
}

export interface BundleResource extends BundleFile {
  source_path: string;
}

export interface BundleArtifact extends BundleFile {
  record: {
    id: string;
    kind: string;
    produced_by: string;
    operation_identity: string;
    path: string;
    content_hash: string;
    provider?: string;
  };
}

export interface WebBundleManifest {
  schema_version: 1;
  project_id: string;
  representation: BundleRepresentation;
  scene: BundleArtifact;
  viewer: BundleFile;
  resources: Record<string, BundleResource>;
  artifacts?: Record<string, BundleArtifact>;
}

export interface ViewerConfig {
  schema_version: 1;
  frame: { unit: "arbitrary_monocular" | "meters"; handedness: "right_handed"; up_axis: "positive_y" };
  representation: BundleRepresentation;
  initial_camera?: string;
  assets: Record<string, { role: "environment" | "editable_object"; available: BundleDisplayMode[]; display: BundleDisplayMode }>;
}

/** Canonical assembled scene; only the fields the loader checks are typed. */
export interface BundledScene {
  schema_version: 1;
  frame: ViewerConfig["frame"];
  resources: { id: string; kind: string; path: string; content_hash: string; provenance: string[] }[];
  [field: string]: unknown;
}

export interface LoadedSceneBundle {
  manifest: WebBundleManifest;
  scene: BundledScene;
  viewer: ViewerConfig;
  /** Verified payload bytes by scene resource id. */
  resources: Map<string, ArrayBuffer>;
}

export type BundleFetch = (url: string) => Promise<Pick<Response, "ok" | "status" | "arrayBuffer">>;

async function sha256(bytes: ArrayBuffer): Promise<string> {
  const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
  return `sha256:${Array.from(digest, (byte) => byte.toString(16).padStart(2, "0")).join("")}`;
}

function bundleUrl(base: string, path: string): string {
  if (path.startsWith("/") || path.includes("\\") || path.split("/").some((part) => part === "" || part === "." || part === "..")) {
    throw new Error(`bundle path ${path} is not portable`);
  }
  return `${base.replace(/\/+$/, "")}/${path}`;
}

/** Load and verify a web scene bundle served under `base`. */
export async function loadSceneBundle(base: string, fetchFile: BundleFetch = fetch): Promise<LoadedSceneBundle> {
  const read = async (file: BundleFile): Promise<ArrayBuffer> => {
    const response = await fetchFile(bundleUrl(base, file.path));
    if (!response.ok) throw new Error(`bundle file ${file.path} is missing (${response.status})`);
    const bytes = await response.arrayBuffer();
    if (bytes.byteLength !== file.byte_length || (await sha256(bytes)) !== file.content_hash) {
      throw new Error(`bundle file hash mismatch: ${file.path}`);
    }
    return bytes;
  };
  const response = await fetchFile(bundleUrl(base, "bundle.json"));
  if (!response.ok) throw new Error(`bundle manifest is missing (${response.status})`);
  const manifest = JSON.parse(new TextDecoder().decode(await response.arrayBuffer())) as WebBundleManifest;
  if (manifest.schema_version !== 1) throw new Error(`unsupported web bundle schema version ${manifest.schema_version}`);
  const decode = (bytes: ArrayBuffer) => JSON.parse(new TextDecoder().decode(bytes));
  const scene = decode(await read(manifest.scene)) as BundledScene;
  const viewer = decode(await read(manifest.viewer)) as ViewerConfig;
  if (viewer.representation !== manifest.representation) throw new Error("viewer configuration disagrees with the bundle");
  if (scene.resources.length !== Object.keys(manifest.resources).length) throw new Error("bundle resource table disagrees with the scene");
  const resources = new Map<string, ArrayBuffer>();
  for (const resource of scene.resources) {
    const entry = manifest.resources[resource.id];
    if (!entry || entry.path !== resource.path || entry.content_hash !== resource.content_hash) {
      throw new Error(`scene resource ${resource.id} does not resolve to its bundled payload`);
    }
    resources.set(resource.id, await read(entry));
  }
  return { manifest, scene, viewer, resources };
}
