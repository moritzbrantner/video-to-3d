import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";

type Region = { contrast?: boolean; id: string; parent: number | null; level: number; runs: number[]; bounds: number[] };
type Frame = { frame: number; width: number; height: number; nodes: Region[] };
type Parallax = {
  status: string;
  normal?: [number, number, number];
  shift?: [number, number];
  pairs?: [number, number];
  geometry?: { accepted: boolean; compact?: boolean; closed?: boolean; check_iou?: [number, number]; previous_extent: number; proposed_extent: number };
};
type Adjustment = { accepted: boolean; reason?: string; previous_outline?: number[];
  before?: [number, number]; after?: [number, number] };
type Part = { frame: number; file: string; observations: string[]; overlap: number; blob: string;
  direction?: [number, number, number];
  outline?: number[];
  temporal?: Adjustment & { target: string; frames: [number, number, number]; runs?: number[]; added?: number };
  alignment?: Adjustment & { scale?: number };
  local?: boolean;
  contrastFrames?: number[];
  topology?: { status: "closed" | "repaired" | "unresolved"; boundary?: Adjustment };
  attachment?: { tiles?: number[]; matched_texels: number; inferred_texels: number };
  parallax?: Parallax; flat?: { fit_iou: number; held_iou: number; ambiguous: boolean } };
type Neighbor = { id: string; offset: [number, number, number]; blob: string };
type Group = { pose?: { position: [number, number, number]; angle: number }; neighbors: Neighbor[]; assembly?: string; id: string; label: string; frames: Frame[]; parts: Part[]; tracks: number; masks: number;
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
type Overlay = { parent: THREE.Group; candidate: THREE.Group; xray: boolean };
let overlay: Overlay | undefined;
const visible = new THREE.MeshStandardMaterial({ color: 0x50edbb, roughness: .8 });
const hidden = new THREE.MeshStandardMaterial({ color: 0xff9b49, roughness: .8, depthWrite: false,
  depthFunc: THREE.GreaterDepth });

function draw() {
  if (!overlay) return renderer.render(scene, camera);
  const { parent, candidate, xray } = overlay;
  const { background, overrideMaterial } = scene;
  // Retain the object's depth buffer. The candidate uses the same camera
  // and scene coordinates, including when the user orbits around the back.
  candidate.visible = false;
  renderer.render(scene, camera);
  candidate.visible = true;
  parent.visible = false;
  renderer.autoClear = false;
  scene.background = null;
  if (xray) {
    scene.overrideMaterial = hidden;
    renderer.render(scene, camera);
  }
  scene.overrideMaterial = visible;
  renderer.render(scene, camera);
  scene.overrideMaterial = overrideMaterial;
  scene.background = background;
  renderer.autoClear = true;
  parent.visible = true;
}
orbit.addEventListener("change", draw);
const clay = new THREE.MeshStandardMaterial({ color: 0xc2cacc, roughness: .8 });
el("shape").onclick = () => {
  scene.overrideMaterial = scene.overrideMaterial ? null : clay;
  el("shape").setAttribute("aria-pressed", String(!!scene.overrideMaterial));
  draw();
};
const key = new THREE.DirectionalLight(0xfff8ec, 2.4);
key.position.set(1, 2, 2);
scene.add(key, new THREE.HemisphereLight(0xfafcff, 0xaba7a1, 1.65));
let group: Group;
let frame: Frame;
let model: THREE.Group | undefined;
let selected: Part | undefined;
let version = 0;
let modelVersion = 0;

function button(container: string, text: string, active: boolean, action: () => void) {
  const b = document.createElement("button");
  b.textContent = text;
  b.setAttribute("aria-pressed", String(active));
  b.onclick = action;
  el(container).append(b);
}

// Both runs are in source coordinates. Keep the same crop in every mode.
function comparePixels(image: ImageData, mask: Region, projected: number[]) {
  const labels = new Uint8Array(image.width * image.height);
  for (const [bit, runs] of [mask.runs, projected].entries()) {
    let at = 0;
    for (const [i, count] of runs.entries()) {
      if (i % 2) for (let j = at; j < at + count; j++) labels[j] |= 1 << bit;
      at += count;
    }
  }
  const colors = [[], [255, 164, 64], [197, 138, 255], [65, 238, 193]];
  for (let i = 0; i < labels.length; i++) {
    if (!labels[i]) continue;
    const color = colors[labels[i]];
    for (let c = 0; c < 3; c++) image.data[4*i+c] = image.data[4*i+c] * .18 + color[c] * .82;
  }
}

async function showMask(index: number, mode = "SAM mask") {
  const token = ++version;
  const node = frame.nodes[index];
  const parent = node?.parent;
  const lineage = parent == null ? "Object crop" : "Crop of mask " + (parent + 1);
  el("description").textContent = node ? lineage + " · Level " + node.level + " · Mask " + (index + 1) +
    (node.contrast ? " · Contrast-adjusted segmentation" : "") :
    "All proposals in this view. Select a mask to inspect its parent.";
  el("comparison").replaceChildren();
  const part = node && selected?.frame === frame.frame && selected.observations.includes(node.id) ? selected : undefined;
  const track = selected?.temporal?.accepted ? selected.temporal : undefined;
  const adjustment = part?.temporal?.accepted ? part.temporal : part?.topology?.boundary;
  const aligned = part?.alignment?.accepted ? part.alignment : undefined;
  const history = new Map<string, Adjustment>();
  if (adjustment?.previous_outline) history.set("Earlier mesh", adjustment);
  if (aligned?.previous_outline) history.set("Before alignment", aligned);
  const tracked = track && node?.id === track.target ? track : undefined;
  const outline = mode === "Current mesh" ? part?.outline : history.get(mode)?.previous_outline;
  if (part?.outline) {
    for (const label of ["Source", "SAM mask", ...history.keys(), "Current mesh"]) {
      button("comparison", label, label === mode, () => showMask(index, label));
    }
    if (track) button("comparison", "Tracked frame " + track.frames[0], false, () => {
      frameSelect.value = String(track.frames[0]);
      showFrame();
    });
    if (outline) {
      const overlap = history.get(mode)?.before?.[1] ?? part.overlap;
      el("description").textContent = mode + " · " + ((overlap ?? 0) * 100).toFixed(1) +
        "% overlap. Green is shared, orange is missing from the mesh and purple extends beyond the mask.";
    } else if (mode === "Source") {
      el("description").textContent = "Check frame " + frame.frame + " without overlays.";
    }
  } else if (tracked) {
    for (const label of ["Source", "SAM mask", "Video mask"]) {
      button("comparison", label, label === mode, () => showMask(index, label));
    }
    button("comparison", "Check frame " + selected!.frame, false, () => {
      frameSelect.value = String(selected!.frame);
      showFrame();
    });
    if (mode === "Video mask") {
      const original = node.runs.reduce((sum, n, i) => sum + (i % 2 ? n : 0), 0);
      el("description").textContent = "Green marks " + original + " original pixels. Purple marks " + tracked.added +
        " additional pixels supported by tracking from frames " + tracked.frames.slice(1).join(" and ") + ".";
    } else if (mode === "Source") {
      el("description").textContent = "Fitting frame " + frame.frame + " without overlays.";
    }
  }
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
  if (node && tracked?.runs && mode === "Video mask") {
    comparePixels(rgba, node, tracked.runs);
  } else if (node && outline) {
    comparePixels(rgba, node, outline);
  } else if (node && mode !== "Source") {
    if (parent != null) tint(nodes[parent], [243, 163, 64], .3);
    tint(node, [58, 252, 205], .68);
  } else if (!node) {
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
  const tracked = selected?.temporal;
  void showMask(mask, tracked?.accepted && tracked.frames[0] === frame.frame ? "Video mask" : "SAM mask");
}

function depthLabel(part: Part) {
  if (part.attachment) return " · Editable";
  if (part.parallax?.geometry?.accepted) return " · Refined";
  if (part.parallax?.status === "shared depth") return " · Surface";
  return part.flat?.ambiguous ? " · Flat fit" : "";
}

function showDepth(part?: Part) {
  const d = part?.parallax;
  const depth = el("depth");
  el("evidence").hidden = !part;
  depth.dataset.refined = String(!!d?.geometry?.accepted);
  depth.textContent = "";
  if (!part) return;
  const messages: Record<string, string> = {
    "no local plane": "No broad surface behind the mask provides a reliable reference.",
    "limited baseline": "Too few views provide a clear side angle.",
    "weak texture match": "The detail or its surroundings could not be matched reliably.",
    "search boundary": "The best match fell at the edge of the depth search.",
    "weak separation": "The relative motion is too small or inconsistent to establish depth.",
    "check disagrees": "The check image disagrees with the estimated separation.",
    "behind surrounding pixels": "The detail appears farther away than its surroundings.",
    "shared depth": "This region moves with the surrounding surface. The volume shown here may be a flat marking.",
    raised: "The detail appears raised, but the revised mesh failed validation.",
  };
  if (d?.geometry?.accepted) {
    const reduction = Math.round(100 * (1 - d.geometry.proposed_extent / d.geometry.previous_extent));
    depth.textContent = "Relative motion supports a raised detail. The revised mesh is " + reduction + "% thinner.";
  } else {
    depth.textContent = "Depth unverified. " + (messages[d?.status ?? ""] ?? "Only the silhouettes constrain this shape.");
  }
  if (part.topology?.status === "unresolved") {
    depth.textContent += " Mesh warning. The candidate may contain disconnected pieces or invalid seams.";
  }
  const lines = [];
  const track = part.temporal;
  if (track?.accepted) {
    depth.textContent += " Tracking may have filled an opening. Compare the video mask with the source on frame " +
      track.frames[0] + ".";
    lines.push("Two SAM video tracks expanded the mask on frame " + track.frames[0] +
      ". The check frame was excluded from both tracks. This only refines the inferred outline.");
  } else if (track) {
    lines.push(track.reason === "requested" ? "This mask may be partial. No video retry was supplied." :
      "Video adjustment skipped on frame " + track.frames[0] + " (" + track.reason + ").");
  }
  const alignment = part.alignment;
  const percent = (value: number) => (value * 100).toFixed(1) + "%";
  if (alignment?.accepted && alignment.before && alignment.after && alignment.scale) {
    lines.push("Fitting the position and uniform scale (" + percent(alignment.scale) +
      " of the earlier size) changed check overlap from " + percent(alignment.before[1]) +
      " to " + percent(alignment.after[1]) + ". This cannot establish depth or reveal an opening.");
  } else if (alignment && alignment.reason !== "limited angles") {
    lines.push("Kept the previous position and size (" + alignment.reason + ").");
  }
  const edge = part.topology?.boundary;
  if (edge?.accepted && edge.before && edge.after) {
    lines.push("Allowing for uncertainty at mask edges changed overlap on the check image from " +
      percent(edge.before[1]) + " to " + percent(edge.after[1]) + ". The volume is inferred.");
  } else if (edge?.reason === "limited angles") {
    lines.push("The camera angles were too similar to refine the mask edges safely.");
  } else if (edge) {
    lines.push("The proposed edge adjustment failed the geometry or image checks.");
  }
  if (part.topology?.status === "repaired") {
    lines.push("The reconstructed outline was rechecked after repairing its mesh connections." +
      " It now forms a single closed surface. This does not establish depth.");
  }
  if (part.contrastFrames?.length) {
    const where = part.contrastFrames.length === 1 ? "frame " : "frames ";
    lines.push("Contrast-adjusted masks in " + where + part.contrastFrames.join(", ") +
      ". Depth and color use the original images.");
  }
  if (part.local) {
    lines.push("Only a shorter stretch of the recording matched this detail. Its own middle view was reserved for checking.");
  }
  if (d?.geometry?.accepted && d.geometry.check_iou) {
    const [before, after] = d.geometry.check_iou.map(value => (value * 100).toFixed(1) + "%");
    lines.push("Check silhouette overlap changed from " + before + " to " + after +
      ". The rear surface and any gap behind the part are inferred.");
  }
  if (d?.shift && d.pairs && d.status !== "weak texture match") {
    lines.push("The two fitted depths predict a median image shift of " + d.shift[0].toFixed(2) +
      " px across " + d.pairs[0] + " fitting projections and " + d.shift[1].toFixed(2) +
      " px across " + d.pairs[1] + " projections into check frame " + part.frame + ".");
  }
  if (d?.geometry?.closed === false) {
    lines.push("The revised mesh did not form one closed surface. The original candidate is shown.");
  }
  if (d?.geometry?.accepted && d.geometry.compact) {
    lines.push("The cameras saw this surface at a shallow angle. The unseen width is inferred from local mask clearance.");
  }
  if (part.attachment) {
    const { matched_texels, inferred_texels, tiles } = part.attachment;
    const faces = tiles && tiles.length > 1 ? tiles.length + " texture faces" : "one texture face";
    lines.push("The part moves with its parent and can be edited separately. Repair covered " + faces +
      ". Other images supplied " + matched_texels + " pixels. Interpolation supplied the remaining " + inferred_texels + ".");
  }
  if (part.flat?.ambiguous) {
    lines.push("A flat patch alone also matches " + Math.round(100 * part.flat.held_iou) +
      "% of the check silhouette. This test ignores the surrounding surface.");
  } else {
    lines.push("The flat patch test was inconclusive.");
  }
  el("motion").textContent = lines.join(" ");
}

function dispose(root: THREE.Group) {
  root.traverse(o => {
    if (!(o instanceof THREE.Mesh)) return;
    o.geometry.dispose();
    for (const m of [o.material].flat()) {
      m.map?.dispose();
      m.dispose();
    }
  });
}

function placement(root: THREE.Object3D, detail: THREE.Object3D, state: string) {
  for (const child of root.children) child.visible = state !== "Isolated" || child === detail;
  detail.visible = state !== "Removed";
  el("placement").replaceChildren();
  for (const label of ["Attached", "Isolated", "Removed"]) {
    button("placement", label, label === state, () => placement(root, detail, label));
  }
  draw();
}

function compareCandidate(parent: THREE.Group, candidate: THREE.Group, state: string) {
  parent.visible = state !== "Isolated";
  const xray = state === "X-ray";
  overlay = parent.visible ? { parent, candidate, xray } : undefined;
  const legend = el("legend");
  legend.hidden = !overlay;
  legend.textContent = "Preview only. Green shows the visible candidate." +
    (xray ? " Orange shows areas hidden by the object." : "");
  el("placement").replaceChildren();
  for (const label of ["Isolated", "In place", "X-ray"]) {
    button("placement", label, label === state, () => compareCandidate(parent, candidate, label));
  }
  draw();
}

async function showPart(part?: Part) {
  const token = ++modelVersion;
  selected = part;
  overlay = undefined;
  el("legend").hidden = true;
  el("placement").replaceChildren();
  if (model) {
    scene.remove(model);
    dispose(model);
    model = undefined;
  }
  draw();
  el("parts").replaceChildren();
  group.parts.forEach((p, i) => button("parts", "Part " + (i+1) + depthLabel(p),
    part === p, () => showPart(p)));
  showDepth(part);
  if (!part) {
    el("result").textContent = "No part passed the multi-view checks for this object.";
    showFrame();
    return;
  }
  frameSelect.value = String(part.frame);
  showFrame();
  el("result").textContent = Math.round(100 * part.overlap) + "% mask overlap on frame " + part.frame +
    " · " + (part.observations.length - 1) + " fitting views · ";
  const link = document.createElement("a");
  link.href = part.file;
  link.download = "";
  link.textContent = "Download GLB";
  el("result").append(link);
  const assembly = part.attachment && group.assembly;
  const parse = (data: string) => new GLTFLoader().parseAsync(Uint8Array.from(atob(data), c => c.charCodeAt(0)).buffer, "");
  const neighbors = assembly ? group.neighbors : [];
  const preview = !part.attachment && group.assembly && group.pose;
  const [gltf, ...context] = await Promise.all([parse(assembly || part.blob),
    ...(preview ? [parse(group.assembly!)] : neighbors.map(n => parse(n.blob)))]);
  if (token !== modelVersion) {
    dispose(gltf.scene);
    for (const item of context) dispose(item.scene);
    return;
  }
  model = gltf.scene;
  const root = model.getObjectByName(group.id);
  const number = group.parts.indexOf(part) + 1;
  const detail = root?.children.find(o => o.userData.component === "segmented_part" && o.userData.part_number === number);
  if (assembly && !detail) throw new Error("Missing attached geometry");
  neighbors.forEach(({ offset }, i) => {
    const { scene } = context[i];
    const [x, y, z] = offset;
    scene.position.set(x, z, -y);
    root?.add(scene);
  });
  model.updateMatrixWorld(true);
  const box = new THREE.Box3().setFromObject(detail ?? model);
  const scale = 1 / box.getSize(new THREE.Vector3()).length();
  model.scale.multiplyScalar(scale);
  model.position.sub(box.getCenter(new THREE.Vector3()).multiplyScalar(scale));
  if (preview) {
    const center = model.getObjectByName("part-" + group.id + "-" + number)?.userData.room_position;
    if (!Array.isArray(center) || center.length !== 3 || !center.every(Number.isFinite)) {
      throw new Error("Missing candidate position");
    }
    const parent = context[0].scene;
    // The part GLB is centered on its room pivot. The object GLB has its
    // translation and yaw removed, and keeps its original local scale.
    const [x, y, z] = preview.position.map((v, i) => v - center[i]);
    parent.position.set(x, z, -y);
    parent.rotation.y = THREE.MathUtils.degToRad(preview.angle);
    const candidate = gltf.scene;
    model = new THREE.Group();
    model.position.copy(candidate.position);
    model.scale.copy(candidate.scale);
    candidate.position.set(0, 0, 0);
    candidate.scale.setScalar(1);
    model.add(candidate, parent);
    compareCandidate(parent, candidate, "Isolated");
  }
  scene.add(model);
  orbit.target.set(0, 0, 0);
  if (root && detail) placement(root, detail, "Attached");
  const [x, y, z] = part.parallax?.normal ?? [0, -1, 0];
  const normal = new THREE.Vector3(x, z, -y);
  const tangent = Math.abs(z) > .9 ? new THREE.Vector3(1, 0, 0) : new THREE.Vector3(-y, 0, -x);
  // Open the detail from the same direction as its check image.
  if (part.direction) {
    const [ex, ey, ez] = part.direction;
    camera.position.set(ex, ez, -ey).setLength(1.8);
  } else {
    camera.position.copy(normal).multiplyScalar(1.55).addScaledVector(tangent, .9);
    camera.position.y += .35 * (z < 0 ? -1 : 1);
  }
  key.position.copy(camera.position).add(new THREE.Vector3(1, 1, 0));
  orbit.update();
  draw();
}

function showGroup() {
  group = groups[groupSelect.selectedIndex];
  el("summary").textContent = group.masks + " masks across views · " + group.nested + " from nested crops · " +
    group.parts.length + " of " + group.tracks + " multi-view matches passed" +
    (group.neighbors.length ? " · Separate region shown with the object · " + group.neighbors.map(n => n.id).join(", ") : "");
  el("rejected").textContent = Object.entries(group.rejected).map(([reason, count]) => count + " × " + reason).join(" · ") ||
    "No rejected matches. Unmatched masks stay in the source views.";
  frameSelect.replaceChildren(...group.frames.map(f => new Option("Frame " + f.frame + " · " + f.nodes.length + " masks", String(f.frame))));
  void showPart(group.parts.find(p => p.attachment) ?? group.parts.find(p => p.parallax?.geometry?.accepted) ?? group.parts[0]);
}
groupSelect.replaceChildren(...groups.map(g => new Option(g.label + " · " + g.id + (g.parts.some(p => p.attachment) ? " · Editable detail" : ""), g.id)));
groupSelect.onchange = showGroup;
frameSelect.onchange = showFrame;
showGroup();
