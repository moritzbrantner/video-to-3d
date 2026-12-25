/** Create a file-based contact sheet and links beside a verified offline export. */
import { access, readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { roomPlan } from "./plan";

const [file, delivery] = process.argv.slice(2);
if (process.argv.length !== 4) {
  throw new Error("Usage: gallery.ts RECIPE DELIVERY");
}
const recipe = JSON.parse(await readFile(file, "utf8"));
type Assembly = { metric?: "silhouette" | "inset" | "box"; id: string; label: string; layer: string; held_frame?: number; held_iou?: number };
const entities: Assembly[] = recipe.objects;
const objects = entities.filter(o => o.layer === "object");
const views: { id: string }[] = recipe.views;
const names = [...objects, ...views].map(spec => spec.id);
if (names.some(name => !/^[a-z0-9-]+$/i.test(name))) {
  throw new Error("Unsafe asset name");
}
const hasParts = await Bun.file(join(delivery, "parts.html")).exists();
const sources = await Bun.file(join(delivery, "source", objects[0]?.id + ".png")).exists();
const files = [
  ...(sources ? objects.map(o => "source/" + o.id + ".png") : []),
  "review.html",
  ...["empty", "furnished"].flatMap(state => [
    state + ".glb", state + ".blend", ...views.map(v => v.id + "-" + state + ".png"),
  ]),
  ...objects.flatMap(o => [o.id + ".png", o.id + ".glb"]),
];
await Promise.all(files.map(name => access(join(delivery, name))));
function escape(value: string) {
  return value.replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;");
}
function check(o: Assembly) {
  if (o.held_frame === undefined || o.held_iou === undefined) {
    return "";
  }
  const link = sources
    ? `<a href="source/${o.id}.png"><img src="source/${o.id}.png" alt="Check frame ${o.held_frame}"></a>`
    : "";
  const extent = escape(o.metric ?? "box");
  const info = recipe.diagnostics?.find((d: { track: string }) => d.track === o.id);
  const remainder = info?.remainder
    ? "<br>Separate region after subtracting " + escape(info.remainder.inner) + " in " +
      info.remainder.observations.length + " views · Overlap measures this region only" : "";
  const plane = info?.plane;
  const backing = info?.backing;
  const fit = info?.depth_fit;
  const percent = (n: number) => (100 * n).toFixed(1) + "%";
  const method = fit ? (fit.slab ? "<br>Inferred rectangular top and thickness · " + percent(fit.adjusted_check) +
    " excluding possible obstructions" : "<br>Carved from masks") + "<br>Depth fit from " + fit.landmarks +
    " landmarks · Median fitting error " + percent(fit.before) + " → " + percent(fit.after) + " of face span"
    : info?.supported ? "<br>Inferred block with " + info.supported.posts + " vertical supports · " +
      info.supported.landmarks + " landmarks · Finish inferred · Previously " + percent(info.supported.previous_check) + " overlap"
    : info?.outline?.sides ? "<br>Inferred " + info.outline.sides + "-sided outline" + (plane?.back_landmarks ? " · Inferred depth" : " · Uncertain depth")
    : plane?.surface_detail ? "<br>Thin surface detail · Contact and thickness inferred"
    : plane
    ? (plane.contour ? "<br>Box fitted from outlines · " : "<br>Box fitted to a flat face · ") + (backing?.neighbors ? "inferred backing" : plane.back_landmarks ? "inferred depth" : "uncertain depth")
    : info?.axial ? "<br>Fitted rotational profile"
    : info?.swept ? "<br>Fitted curved tube" + (info.attached ? " · Seated on support" : " · Contact uncertain")
    : extent === "silhouette" ? "<br>Carved from masks" : "";
  const outline = info?.outline ? "<br>Before outline refinement " + percent(info.outline.box_check) + " on the same frame" : "";
  const recess = info?.recess?.host ? "<br>Inferred recess · Bottom uncertain"
    : info?.recess?.insert ? "<br>Inferred pocket" : "";
  const panel = plane?.panel;
  const joined = panel ? "<br>Inferred from opposite ends · " + panel.interior + " landmarks between ends" +
    "<br>Frame " + panel.other_frame + " · " + Math.round(100 * panel.other_raw) +
    "% silhouette overlap<br>Excluding possible obstructions · " + Math.round(100 * panel.check) +
    "% and " + Math.round(100 * panel.other_check) + "%" : "";
  const span = plane?.span ? "<br>Inferred surface · " + Math.round(100 * plane.span.check) +
    "% top overlap with possible obstructions excluded · Thickness uncertain" +
    (info.uprights?.length ? "<br>" + info.uprights.length + " inferred uprights" : "<br>No supports confirmed") : "";
  const finish = info?.inferred_finish ? "<br>Inferred surface color" : "";
  const trimmed = info?.removed_vertices ? "<br>Discarded " + info.removed_vertices + " disconnected vertices" : "";
  const glare = info?.reduced_glare?.length ? "<br>Reduced glare across views" : "";
  const front = backing?.front_iou === undefined ? "" : "<br>Front alone " + Math.round(100 * backing.front_iou) + "%";
  const sides = fit?.side_depth !== undefined ? "<br>Side depth estimated from multiple views" : "";
  const contact = info?.seated ? "<br>Inferred surface contact · Previously " + percent(info.seated.previous_check) + " overlap"
    : plane?.floor_contact || info?.backing?.floor_contact ? "<br>Inferred floor contact" : "";
  return `<div class="check">${link}<span>${o.id} · Frame ${o.held_frame}<br>${Math.round(100 * o.held_iou)}% ${extent} overlap${remainder}${front}${method}${outline}${sides}${contact}${glare}${recess}${joined}${span}${finish}${trimmed}</span></div>`;
}
const appearance = await appearanceSummary();
async function appearanceSummary() {
  const source = Bun.file(join(delivery, "splat-field.json"));
  if (!(await source.exists())) return "";
  const report = await source.json();
  const c = report.comparison;
  const mb = (bytes: number) => (bytes / 1e6).toFixed(1) + " MB";
  const mesh = c ? `Exported furnished mesh: ${c.mesh_triangles.primitives.toLocaleString()} triangles, ${mb(c.mesh_triangles.bytes)}. ` +
    `Accepted sparse points: ${c.sparse_points.primitives.toLocaleString()}.` : "";
  if (report.status !== "optimized") {
    return `<h2>Trained appearance</h2><p>Unavailable: ${escape(String(report.unavailable_reason))}. Meshes and Blender scenes do not depend on it.<br>${mesh}</p>`;
  }
  const field = report.field;
  const quality = report.quality?.psnr_db != null
    ? `Held-out RGB PSNR ${report.quality.psnr_db.toFixed(2)} dB over ${report.quality.held_out_frames} reserved frames.`
    : `No held-out score${report.quality_unavailable_reason ? ": " + escape(report.quality_unavailable_reason) : ""}.`;
  const run = report.optimization;
  const device = run.devices?.length ? " on " + run.devices.map((d: { name: string; memory_mib: number }) =>
    escape(d.name) + " (" + (d.memory_mib / 1024).toFixed(0) + " GiB)").join(", ") : "";
  const cost = run.status === "completed"
    ? `${escape(run.optimizer.name)} ${escape(run.optimizer.version ?? "unpinned build")} took ${Math.round(run.seconds)} s${device}.`
    : "Supplied export; optimizer and runtime not recorded.";
  return `<h2>Trained appearance</h2><p>${field.splats.toLocaleString()} Gaussians, spherical-harmonic degree ${field.sh_degree}, ` +
    `${mb(field.bytes)} from ${report.training.cameras.length} accepted cameras. ${quality} ${cost}<br>${mesh}<br>` +
    `<a href="appearance.ply" download>Gaussian PLY ↓</a> · <a href="splat-field.json">Report</a></p>`;
}
const plan = roomPlan(recipe.objects);
if (plan) await writeFile(join(delivery, "plan.svg"), plan);
const legend = [
  recipe.objects.some((o: {clearance?: unknown}) => o.clearance) ? "Blue dashes mark walls moved outward to preserve camera sightlines. Their distances remain uncertain." : "",
  "Shading shows approximate object bounds, including overlap between layers.",
  recipe.objects.some((o: {return_landmarks?: number}) => o.return_landmarks) ? "Orange marks inferred wall returns." : "",
  recipe.objects.some((o: {illustrative?: boolean}) => o.illustrative) ? "Dashed walls are illustrative." : "",
].join(" ");
const html = `<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>${escape(recipe.scene)} · Model library</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f7f6f2;color:#292e2d;font:16px/1.5 system-ui,sans-serif}
main{width:min(1240px,94%);margin:36px auto 80px}h1,h2{line-height:1.12;letter-spacing:-.04em;font-weight:550;margin:0}
h1{font-size:clamp(34px,5vw,62px)}h2{font-size:30px;margin:42px 0 18px}
header,figcaption,nav{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
a{color:#2e524f;text-underline-offset:4px}a:hover{color:#a24523}
.button{background:#243e3e;color:white;border-radius:30px;text-decoration:none;padding:12px 22px}
.button:hover{color:#fff;background:#38665f}
p{max-width:84ch;color:#5a625f;font-size:15px}img{display:block;width:100%;height:auto;border-radius:8px}
.check{display:flex;align-items:center;gap:12px;font-size:13px}.check img{height:74px;width:78px;object-fit:contain;background:#7771}
figure{margin:0}figcaption{padding:10px 0;font-size:15px;font-weight:550}
.grid,.pair{display:grid;grid-template-columns:repeat(4,1fr);gap:18px}
.pair{grid-template-columns:repeat(2,1fr);margin:0 0 18px}
article{margin-top:16px}article h3{text-transform:capitalize;font-size:14px;letter-spacing:.04em}
@media(max-width:850px){.grid{grid-template-columns:repeat(2,1fr)}.pair{grid-template-columns:1fr}}
@media(prefers-color-scheme:dark){body{background:#161c1c;color:#eee}p{color:#b4bfbb}a{color:#a3d8c4}.button{background:#bbe4d4;color:#172222}}
</style>
<main><header><h1>${escape(recipe.scene)} / model library</h1><a class="button" href="review.html">Explore in 3D ↗</a></header>
${hasParts ? '<p><a class="button" href="parts.html">Inspect nested masks and part models ↗</a></p>' : ''}
<p>${escape(recipe.source)}<br>${escape(recipe.assumption)}</p>
${plan ? `<details open><summary>Inferred floor plan</summary><p>${legend}</p>
<a href="plan.svg"><img src="plan.svg" style="max-height:410px;object-fit:contain;background:#fff" alt="Floor plan with inferred walls and approximate object bounds"></a></details>` : ""}
${appearance}
<h2>Isolated models</h2>
${sources ? "<p>The small image is a crop from a reserved source frame. Box and inset scores compare projected bounds. Silhouette scores compare the projected mesh with the mask pixel by pixel. It measures alignment in that view only.</p>" : ""}
<section class="grid">${objects.map(o =>
  `<figure><a href="${o.id}.png"><img alt="${escape(o.label)}" src="${o.id}.png" width="1040" height="1040"></a><figcaption>${escape(o.label)} <a href="${o.id}.glb" download>GLB ↓</a></figcaption>${check(o)}</figure>`).join("")}</section>
<h2>Room studies</h2><p>Matching camera and daylight in each pair. Empty retains the inferred room shell. The source never showed this state.</p>
${views.map(v => `<article><h3>${v.id}</h3><section class="pair">${["furnished","empty"].map(state =>
  `<figure><a href="${v.id}-${state}.png"><img alt="${state} view" src="${v.id}-${state}.png"></a><figcaption>${state === "empty" ? "Empty" : "Furnished"} <nav><a href="${state}.glb" download>GLB ↓</a><a href="${state}.blend" download>Blender ↓</a></nav></figcaption></figure>`).join("")}</section></article>`).join("")}
</main></html>`;
await writeFile(join(delivery, "index.html"), html, { flag: "wx" });
