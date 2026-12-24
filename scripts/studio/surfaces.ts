/** Observed and learned surfaces from the native programs, with their diagnostics. */
import { writeFile } from "node:fs/promises";
import { join, resolve } from "node:path";
import { denseDiagnosticSummary, modelConfidenceSummary, verifiedTriangleCount } from "../dense-report";
import { repository, type StudioSettings } from "../settings";
import { receiveFrames } from "./frames";

// A caller that requests a review bundle receives the original plus any
// separate suggestions. Read both before the request scratch directory closes.
export async function surfaceResponse(request: Request, output: string, headers: Headers,
  report: { catalog?: { proposed: boolean }[]; catalog_error?: string;
    outlines?: { triangles: number }[]; outline_error?: string }) {
  const base = await Bun.file(output).arrayBuffer();
  if (!request.headers.get("Accept")?.includes("multipart/form-data") || (!report.catalog?.length && !report.outlines?.length)) {
    return new Response(base, { headers });
  }
  const form = new FormData();
  const type = "model/gltf-binary";
  form.set("surface", new Blob([base], { type }), "surface.glb");
  async function attach(suffix: string, field: string, errorField: string, available: boolean, error?: string) {
    if (error) {
      form.set(errorField, error);
    } else if (available) {
      try {
        const bytes = await Bun.file(output.replace(/\.glb$/, "." + suffix + ".glb")).arrayBuffer();
        form.set(field, new Blob([bytes], { type }), suffix + ".glb");
      } catch {
        form.set(errorField, "Could not read the " + suffix + " export.");
      }
    }
  }
  if (report.catalog?.length) {
    form.set("matches", JSON.stringify(report.catalog));
    await attach("catalog", "catalog", "error", report.catalog.some(m => m.proposed), report.catalog_error);
  }
  if (report.outlines?.length) {
    form.set("outlines", JSON.stringify(report.outlines));
    await attach("outlines", "outlineScene", "outlineError", report.outlines.some(m => m.triangles > 0), report.outline_error);
  }
  headers.delete("Content-Type");
  return new Response(form, { headers });
}

export async function denseSurface(request: Request, scratch: string) {
  const output = join(scratch, "observed.glb");
  const log = Bun.file(join(scratch, "dense.log"));
  const command = resolve(repository, "tools/colmap-dense/run.sh");
  const args = [join(scratch, "keyframes.json"), join(scratch, "registered-geometry.json"),
    join(scratch, "colmap"), output];
  const inventory = await request.text();
  if (inventory) {
    const inventoryPath = join(scratch, "objects.json");
    await writeFile(inventoryPath, inventory);
    args.push(inventoryPath);
  }
  const child = Bun.spawn([command, ...args], { stdout: "pipe", stderr: log });
  const [code, document] = await Promise.all([child.exited, new Response(child.stdout).text()]);
  if (code !== 0) {
    const diagnostic = (await log.slice(-4096).text()).trim().split("\n").at(-1);
    throw new Error(diagnostic || "COLMAP dense reconstruction failed");
  }
  const report = JSON.parse(document);
  const headers = new Headers({ "Content-Type": "model/gltf-binary" });
  const verified = verifiedTriangleCount(report);
  if (verified !== null) {
    headers.set("X-Video-To-3D-Dense-Verified-Triangles", String(verified));
    headers.set("X-Video-To-3D-Dense-Triangles", String(report.triangles));
    headers.set("X-Video-To-3D-Dense-References", String(report.reference_views));
    const sites = report.diagnostics?.meshing?.reference_sites;
    if (Number.isSafeInteger(sites) && sites > 0) {
      headers.set("X-Video-To-3D-Dense-Coverage", String(report.verified_points / sites));
    }
  }
  if (Number.isSafeInteger(report.textured_triangles) && Number.isSafeInteger(report.object_surfaces)) {
    const diagnostics = denseDiagnosticSummary(report);
    headers.set("X-Video-To-3D-Dense-Report",
      `${report.textured_triangles} textured triangles and ${report.object_surfaces} observed object surfaces.`
      + (diagnostics ? " " + diagnostics : ""));
  }
  return surfaceResponse(request, output, headers, report);
}

export async function learnedSurface(request: Request, scratch: string,
  { learnedProfile: profile, learnedWindows }: StudioSettings) {
  if (!profile) { throw new Error("Local learned reconstruction is disabled."); }
  const form = await request.formData();
  const { manifest } = await receiveFrames(form, scratch);
  const output = join(scratch, "learned.glb");
  const args = [resolve(repository, "tools/learned-depth/run.sh"), manifest, output];
  const registration = form.get("registration");
  if (registration instanceof Blob) {
    const path = join(scratch, "registration.json");
    await Bun.write(path, registration);
    args.push("--registration", path);
  }
  const inventory = form.get("inventory");
  if (inventory instanceof Blob) {
    const path = join(scratch, "objects.json");
    await Bun.write(path, inventory);
    args.push(path);
  }
  const log = Bun.file(join(scratch, "learned.log"));
  const child = Bun.spawn(args, { stdout: "pipe", stderr: log });
  const [code, document] = await Promise.all([child.exited, new Response(child.stdout).text()]);
  if (code !== 0) {
    const detail = (await log.slice(-4096).text()).trim().split("\n").at(-1);
    throw new Error(document ? JSON.parse(document).error : detail || "Learned depth inference failed");
  }
  const report = JSON.parse(document);
  if (!verifiedTriangleCount(report) || !report.preview || !report.textured_triangles) {
    throw new Error("No textured learned surface passed the cross-view checks.");
  }
  const label = profile === "dvlt" ? "NVIDIA DVLT"
    : profile === "da3-base" ? "Depth Anything 3 Base" : "MapAnything " + profile.toUpperCase();
  const calibration = report.preview.anchored ? " used COLMAP cameras and landmark scale." :
    " estimated its own cameras and scale.";
  const windows = report.diagnostics.learned_windows;
  const context = windows
    ? ` ${windows.batches} overlapping batches supplied ${windows.predictions} predictions for ${windows.unique_frames} distinct frames.`
    : learnedWindows ? " Used a single batch." : "";
  const summary = label + calibration + context + " " +
    report.reference_views + " views contributed " + report.textured_triangles + " textured triangles and " +
    report.object_surfaces + " editable groups. The largest connected piece contains " +
    Math.round(100 * report.diagnostics.topology.largest_island_triangles / report.triangles) +
    "% of the faces. Most frequent rejection: " + (report.diagnostics.dominant_rejection ?? "none").replaceAll("_", " ") + "." +
    modelConfidenceSummary(report.diagnostics);
  return surfaceResponse(request, output, new Headers({
    "Content-Type": "model/gltf-binary",
    "X-Video-To-3D-Learned-Report": summary,
    "X-Video-To-3D-Preview": JSON.stringify(report.preview),
  }), report);
}
