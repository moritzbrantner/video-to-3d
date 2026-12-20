import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";

type Region = { id: string; parent: number | null; level: number; runs: number[]; bounds: number[] };
type Frame = { frame: number; width: number; height: number; nodes: Region[] };
type Part = { frame: number; file: string; observations: string[]; overlap: number; blob: string;
  flat?: { fit_iou: number; held_iou: number; ambiguous: boolean } };
type Group = { id: string; label: string; frames: Frame[]; parts: Part[]; tracks: number; masks: number;
  nested: number; rejected: Record<string, number> };
const el = (id: string) => document.getElementById(id)!;
const { groups, images }: { groups: Group[]; images: Record<number, string> } = JSON.parse(el("payload").textContent!);
const groupSelect = el("group") as HTMLSelectElement;
const frameSelect = el("frame") as HTMLSelectElement;
const photo = el("photo") as HTMLCanvasElement;
const ctx = photo.getContext("2d")!;
const renderer = new THREE.WebGLRenderer({ canvas: el("mesh"), antialias: true });
renderer.setSize(800, 600, false);
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x252b30);
const camera = new THREE.PerspectiveCamera(36, 4 / 3, .001, 10);
const orbit = new OrbitControls(camera, renderer.domElement);
const draw = () => renderer.render(scene, camera);
orbit.addEventListener("change", draw);
const key = new THREE.DirectionalLight(0xfff8ec, 2.4);
key.position.set(1, 2, 2);
scene.add(key, new THREE.HemisphereLight(0xfafcff, 0xaba7a1, 1.65));
let group: Group;
let frame: Frame;
let model: THREE.Group | undefined;
let selected: Part | undefined;
let version = 0;

function button(container: string, text: string, active: boolean, action: () => void) {
  const b = document.createElement("button");
  b.textContent = text;
  b.setAttribute("aria-pressed", String(active));
  b.onclick = action;
  el(container).append(b);
}

async function showMask(index: number) {
  const token = ++version;
  const node = frame.nodes[index];
  const parent = node?.parent;
  const lineage = parent == null ? "Object crop" : "Crop of mask " + (parent + 1);
  el("description").textContent = node ? lineage + " · Level " + node.level + " · Mask " + (index + 1) :
    "All proposals in this view. Select a mask to inspect its parent.";
  el("nodes").replaceChildren();
  button("nodes", "All", !node, () => showMask(-1));
  frame.nodes.forEach((n, i) => button("nodes", (n.parent == null ? "" : (n.parent + 1) + " → ") + (i + 1),
    i === index, () => showMask(i)));
  const image = new Image();
  image.src = "data:image/png;base64," + images[frame.frame];
  await image.decode();
  if (token !== version) return;
  const { width, height, nodes } = frame;
  const layer = document.createElement("canvas");
  layer.width = width;
  layer.height = height;
  const context = layer.getContext("2d")!;
  context.drawImage(image, 0, 0);
  const rgba = context.getImageData(0, 0, width, height);
  const tint = (mask: Region, color: number[], alpha: number) => {
    let at = 0;
    for (const [j, count] of mask.runs.entries()) {
      if (j % 2) for (let k = at; k < at + count; k++) {
        for (let c = 0; c < 3; c++) rgba.data[4*k+c] = rgba.data[4*k+c]*(1-alpha) + color[c]*alpha;
      }
      at += count;
    }
  };
  if (node) {
    if (parent != null) tint(nodes[parent], [243, 163, 64], .3);
    tint(node, [58, 252, 205], .68);
  } else {
    nodes.forEach((n, i) => tint(n, [[87, 206, 250], [245, 163, 67], [174, 145, 246], [69, 236, 177]][i % 4], .45));
  }
  context.putImageData(rgba, 0, 0);
  const regions = node ? [nodes[parent ?? index]] : nodes;
  const edge = (i: number) => regions.map(n => n.bounds[i]);
  const x = Math.min(...edge(0)), y = Math.min(...edge(1));
  const w = Math.max(...edge(2)) - x, h = Math.max(...edge(3)) - y;
  const scale = Math.min(800 / (w + 20), 600 / (h + 20));
  photo.width = 800;
  photo.height = 600;
  ctx.drawImage(layer, 400 - (x+w/2)*scale, 300 - (y+h/2)*scale, width*scale, height*scale);
  // Keep the part locatable when only a few source pixels fill the crop.
  if (node && scale > 2 * Math.min(800/width, 600/height)) {
    const mini = Math.min(230/width, 155/height);
    ctx.fillStyle = "#14181b";
    ctx.fillRect(10, 10, width*mini + 8, height*mini + 8);
    ctx.drawImage(image, 14, 14, width*mini, height*mini);
    const [left, top, right, bottom] = node.bounds;
    ctx.strokeStyle = "#3afccd";
    ctx.lineWidth = 3;
    ctx.strokeRect(10 + left*mini, 10 + top*mini, (right-left)*mini + 8, (bottom-top)*mini + 8);
  }
  if (selected && !selected.observations.includes(node?.id)) {
    el("description").textContent += " · Outside the selected mesh’s observations";
  }
}

function showFrame() {
  frame = group.frames[frameSelect.selectedIndex];
  const mask = frame.nodes.findIndex(n => selected?.observations.includes(n.id));
  void showMask(mask);
}

async function showPart(part?: Part) {
  selected = part;
  if (model) {
    scene.remove(model);
    model.traverse(o => {
      if (!(o instanceof THREE.Mesh)) return;
      o.geometry.dispose();
      for (const m of [o.material].flat()) m.dispose();
    });
    model = undefined;
  }
  draw();
  el("parts").replaceChildren();
  group.parts.forEach((p, i) => button("parts", "Part " + (i+1) + (p.flat?.ambiguous ? " · Flat fit" : ""),
    part === p, () => showPart(p)));
  el("depth").textContent = "";
  if (!part) {
    el("result").textContent = "No part passed the multi-view checks for this object.";
    showFrame();
    return;
  }
  frameSelect.value = String(part.frame);
  showFrame();
  const flat = part.flat;
  el("depth").textContent = flat?.ambiguous ?
    "A flat patch also fits. This may be a surface marking. Check overlap for the flat patch was " +
    Math.round(100 * flat.held_iou) + "%." :
    "Depth unverified. The flat patch test was inconclusive.";
  el("result").textContent = Math.round(100 * part.overlap) + "% mask overlap on frame " + part.frame +
    " · " + (part.observations.length - 1) + " fitting views · ";
  const link = document.createElement("a");
  link.href = part.file;
  link.download = "";
  link.textContent = "Download GLB";
  el("result").append(link);
  const gltf = await new GLTFLoader().parseAsync(Uint8Array.from(atob(part.blob), c => c.charCodeAt(0)).buffer, "");
  if (part !== selected) return;
  model = gltf.scene;
  const box = new THREE.Box3().setFromObject(model);
  const scale = 1 / box.getSize(new THREE.Vector3()).length();
  model.scale.multiplyScalar(scale);
  model.position.sub(box.getCenter(new THREE.Vector3()).multiplyScalar(scale));
  scene.add(model);
  orbit.target.set(0, 0, 0);
  camera.position.set(.9, .55, 1.55);
  orbit.update();
  draw();
}

function showGroup() {
  group = groups[groupSelect.selectedIndex];
  el("summary").textContent = group.masks + " masks across views · " + group.nested + " from nested crops · " +
    group.parts.length + " of " + group.tracks + " multi-view matches passed";
  el("rejected").textContent = Object.entries(group.rejected).map(([reason, count]) => count + " × " + reason).join(" · ") ||
    "No rejected matches. Unmatched masks stay in the source views.";
  frameSelect.replaceChildren(...group.frames.map(f => new Option("Frame " + f.frame + " · " + f.nodes.length + " masks", String(f.frame))));
  void showPart(group.parts[0]);
}
groupSelect.replaceChildren(...groups.map(g => new Option(g.label + " · " + g.id, g.id)));
groupSelect.onchange = showGroup;
frameSelect.onchange = showFrame;
showGroup();
