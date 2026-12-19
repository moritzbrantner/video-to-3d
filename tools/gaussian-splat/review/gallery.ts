/** Create a file-based contact sheet and links beside a verified offline export. */
import { access, readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";

const [file, delivery] = process.argv.slice(2);
if (process.argv.length !== 4) {
  throw new Error("Usage: gallery.ts RECIPE DELIVERY");
}
const recipe = JSON.parse(await readFile(file, "utf8"));
const entities: { id: string; label: string; layer: string }[] = recipe.objects;
const objects = entities.filter(o => o.layer === "object");
const views: { id: string }[] = recipe.views;
const names = [...objects, ...views].map(spec => spec.id);
if (names.some(name => !/^[a-z0-9-]+$/i.test(name))) {
  throw new Error("Unsafe asset name");
}
const files = [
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
figure{margin:0}figcaption{padding:10px 0;font-size:15px;font-weight:550}
.grid,.pair{display:grid;grid-template-columns:repeat(4,1fr);gap:18px}
.pair{grid-template-columns:repeat(2,1fr);margin:0 0 18px}
article{margin-top:16px}article h3{text-transform:capitalize;font-size:14px;letter-spacing:.04em}
@media(max-width:850px){.grid{grid-template-columns:repeat(2,1fr)}.pair{grid-template-columns:1fr}}
@media(prefers-color-scheme:dark){body{background:#161c1c;color:#eee}p{color:#b4bfbb}a{color:#a3d8c4}.button{background:#bbe4d4;color:#172222}}
</style>
<main><header><h1>${escape(recipe.scene)} / model library</h1><a class="button" href="review.html">Explore in 3D ↗</a></header>
<p>${escape(recipe.source)}<br>${escape(recipe.assumption)}</p>
<h2>Isolated models</h2><section class="grid">${objects.map(o =>
  `<figure><a href="${o.id}.png"><img alt="${escape(o.label)}" src="${o.id}.png" width="1040" height="1040"></a><figcaption>${escape(o.label)} <a href="${o.id}.glb" download>GLB ↓</a></figcaption></figure>`).join("")}</section>
<h2>Room studies</h2><p>Matching camera and daylight in each pair. The empty room retains its architecture and recessed lights. Surfaces behind the removed fixtures are inferred.</p>
${views.map(v => `<article><h3>${v.id}</h3><section class="pair">${["furnished","empty"].map(state =>
  `<figure><a href="${v.id}-${state}.png"><img alt="${state} view" src="${v.id}-${state}.png"></a><figcaption>${state === "empty" ? "Empty" : "Furnished"} <nav><a href="${state}.glb" download>GLB ↓</a><a href="${state}.blend" download>Blender ↓</a></nav></figcaption></figure>`).join("")}</section></article>`).join("")}
</main></html>`;
await writeFile(join(delivery, "index.html"), html, { flag: "wx" });
