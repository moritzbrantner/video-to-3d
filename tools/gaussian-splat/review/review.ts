import { SparkRenderer, SplatFileType, SplatMesh } from "@sparkjsdev/spark";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";

type Mode = "mesh" | "splat" | "off";
type Point = [number, number, number];
type Region = { illustrative?: boolean; clearance?: { cleared: number; checked: number }; inferred_from_panel?: string; metric?: "silhouette" | "inset" | "box"; id: string; label: string; layer: "shell" | "object"; held_iou?: number; held_frame?: number };
type Panel = {
  other_track: string;
  other_frame: number;
  other_raw: number;
  other_check: number;
  check: number;
  interior: number;
};
type Diagnostic = {
  label: string; track: string; reason: string; held_iou?: number;
  removed_vertices?: number;
  supported?: { posts: number; landmarks: number; previous_check: number };
  seated?: { previous_check: number };
  depth_fit?: { slab: boolean; side_depth?: number; landmarks: number; before: number; after: number; adjusted_check: number };
  inferred_finish?: boolean;
  uprights?: { check_frame: number }[];
  outline?: { sides: number | null; box_fit: number; box_check: number };
  relief?: { parallax_fit?: { held_gain: number } | null; fit_frames: number[]; held_support: number; held_frame: number }[];
  axial?: boolean;
  swept?: boolean;
  attached?: boolean;
  recess?: { insert?: string; host?: string; exposed_iou?: number; landmarks?: number };
  reduced_glare?: { face: number; before: number; after: number }[];
  plane?: { surface_detail?: boolean; panel?: Panel; span?: { check: number; coverage: number }; landmarks: number; back_landmarks: number; contour?: boolean; floor_contact?: boolean; occluded_frames?: number[] };
  backing?: { front_iou?: number; reason?: string; neighbors?: number; matching?: number; checked?: number; floor_contact?: boolean };
  partial_frames?: number[];
};
type Camera = { id: number; position: Point; forward: Point };
type Layer = {
  id: string;
  mesh: THREE.Object3D;
  splat?: SplatMesh;
  select: HTMLSelectElement;
  focus: HTMLButtonElement;
};

const el = (id: string) => document.getElementById(id)!;
const vector = ([x, y, z]: Point) => new THREE.Vector3(x, z, -y);
const decode = (encoded: string) => Uint8Array.from(atob(encoded), c => c.charCodeAt(0));
const hint = el("hint");
const view = el("view") as HTMLSelectElement;
const presets = Array.from(document.querySelectorAll<HTMLButtonElement>("[data-mode]"));
const options = { mesh: "Mesh", splat: "Splat", off: "Hide" } as const;

async function start() {
  const { recipe, layers, blobs, glb } = JSON.parse(el("payload").textContent!);
  el("payload").remove();
  el("title").textContent = recipe.scene + " / review";
  el("notes").textContent = recipe.assumption;
  el("source").textContent = recipe.source;
  const diagnostics: Diagnostic[] = recipe.diagnostics ?? [];
  if (diagnostics.length) {
    const details = document.createElement("details");
    const summary = document.createElement("summary");
    const omitted = diagnostics.filter(d => d.reason !== "proposed" && d.reason !== "opening");
    summary.textContent = omitted.length + " tracks without a separate model";
    details.append(summary);
    for (const d of omitted) {
      const row = document.createElement("p");
      row.textContent = d.track + " · " + d.label + " · " + d.reason +
        (d.held_iou === undefined ? "" : " · check overlap " + Math.round(100 * d.held_iou) + "%");
      details.append(row);
    }
    el("notes").after(details);
  }
  const stage = el("stage");
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x30363c);
  const camera = new THREE.PerspectiveCamera(67, 1, .018, 90);
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  stage.append(renderer.domElement);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.minDistance = .03;
  controls.maxDistance = 35;
  controls.enableDamping = true;
  const pmrem = new THREE.PMREMGenerator(renderer);
  const room = new RoomEnvironment();
  scene.environment = pmrem.fromScene(room, .04).texture;
  scene.environmentIntensity = .72;
  room.dispose();
  pmrem.dispose();
  const key = new THREE.DirectionalLight(0xffefd6, 1.8);
  key.position.set(2, 4, 3);
  scene.add(key, new THREE.HemisphereLight(0xfffffa, 0x9e8d7a, .85));
  const gltf = await new GLTFLoader().parseAsync(decode(glb).buffer, "");
  scene.add(gltf.scene);
  const shell = new THREE.Group();
  scene.add(shell);
  const objects = new Map<string, THREE.Object3D>();
  const regions: Region[] = recipe.objects;
  for (const spec of regions) {
    const mesh = gltf.scene.getObjectByName(spec.id);
    if (!mesh) {
      throw new Error("Missing mesh " + spec.id);
    }
    if (mesh.userData.recipe_hash !== layers.recipe_hash) {
      throw new Error("Different placement recipe for " + spec.id);
    }
    if (spec.layer === "shell") {
      shell.attach(mesh);
    } else {
      objects.set(spec.id, mesh);
    }
  }
  const details: THREE.Object3D[] = [];
  for (const mesh of objects.values()) {
    mesh.traverse(child => {
      if (child.userData.component === "relief") details.push(child);
    });
  }
  if (details.length) {
    const label = document.createElement("label");
    const toggle = document.createElement("input");
    toggle.type = "checkbox";
    toggle.checked = true;
    toggle.onchange = () => {
      for (const detail of details) detail.visible = toggle.checked;
    };
    label.append(toggle, " Show inferred raised details (" + details.length + ")");
    el("presets").after(label);
  }
  objects.set("environment", shell);
  const spark = new SparkRenderer({ renderer });
  scene.add(spark);
  const transform = recipe.transform;
  const [x, y, z] = transform.rotation;
  // Blender is Z-up. The GLB and Three.js are Y-up.
  const matrix = new THREE.Matrix4().set(
    x[0], x[1], x[2], 0,
    z[0], z[1], z[2], 0,
    -y[0], -y[1], -y[2], 0,
    0, 0, 0, 1,
  );
  matrix.multiply(new THREE.Matrix4().makeScale(transform.scale, transform.scale, transform.scale));
  const [ox, oy, oz] = transform.origin;
  matrix.multiply(new THREE.Matrix4().makeTranslation(-ox, -oy, -oz));
  const groups: Layer[] = [];
  let solo: Layer | undefined;
  let previous: { position: THREE.Vector3; target: THREE.Vector3; fov: number } | undefined;
  const cameras: Camera[] = recipe.cameras;
  for (const cam of cameras) {
    view.add(new Option("Capture " + cam.id, String(cam.id), false, cam.id === recipe.reference));
  }
  for (const item of recipe.views) {
    view.add(new Option(item.id, item.id));
  }
  function frame(position: THREE.Vector3, target: THREE.Vector3, fov: number) {
    camera.position.copy(position);
    camera.fov = fov;
    camera.updateProjectionMatrix();
    controls.target.copy(target);
    controls.update();
  }
  function reset() {
    if (solo) {
      const bounds = new THREE.Box3().setFromObject(solo.mesh);
      const sphere = bounds.getBoundingSphere(new THREE.Sphere());
      const direction = new THREE.Vector3(.5, .37, 1).applyQuaternion(solo.mesh.getWorldQuaternion(new THREE.Quaternion()));
      frame(sphere.center.clone().addScaledVector(direction.normalize(), sphere.radius * 2.85), sphere.center, 47);
      return;
    }
    const pose = cameras.find(c => String(c.id) === view.value);
    if (pose) {
      const eye = vector(pose.position);
      frame(eye, eye.clone().addScaledVector(vector(pose.forward), 2.1), 65);
    } else {
      const { camera: c } = recipe.views.find((v: { id: string }) => v.id === view.value);
      frame(vector(c.position), vector(c.target), 360 / Math.PI * Math.atan(18 * c.height / (c.width * c.lens)));
    }
  }
  function update() {
    let count = 0;
    let meshes = 0;
    for (const layer of groups) {
      const show = !solo || solo === layer;
      layer.mesh.visible = show && layer.select.value === "mesh";
      layer.focus.setAttribute("aria-pressed", String(solo === layer));
      if (layer.mesh.visible) {
        meshes++;
      }
      if (layer.splat) {
        layer.splat.visible = show && layer.select.value === "splat";
        if (layer.splat.visible) {
          count += layers.counts[layer.id];
        }
      }
    }
    for (const p of presets) {
      const active = !solo && groups.every(g => g.select.value === modeFor(g, p.dataset.mode as Mode));
      p.setAttribute("aria-pressed", String(active));
    }
    const stats = [count ? count.toLocaleString() + " splats" : "", meshes ? meshes + " mesh layer" + (meshes === 1 ? "" : "s") : ""];
    hint.textContent = stats.filter(Boolean).join("  ·  ") || "All layers hidden";
    if (solo) {
      hint.textContent = solo.focus.firstChild!.textContent + "  /  " + hint.textContent;
    }
  }
  function focus(layer?: Layer) {
    if (!solo && layer) {
      previous = { position: camera.position.clone(), target: controls.target.clone(), fov: camera.fov };
    }
    solo = layer;
    if (layer) {
      if (layer.select.value === "off") {
        layer.select.value = "mesh";
      }
      reset();
    } else if (previous) {
      frame(previous.position, previous.target, previous.fov);
      previous = undefined;
    }
    update();
  }
  function modeFor(layer: Layer, mode: Mode) {
    if (mode === "off" && layer.id === "environment") {
      return "mesh";
    }
    return mode === "splat" && !layer.splat ? "mesh" : mode;
  }
  function preset(mode: Mode) {
    focus();
    for (const layer of groups) {
      layer.select.value = modeFor(layer, mode);
    }
    update();
  }
  const warnings: string[] = [];
  for (const [id, mesh] of objects) {
    const region = regions.find(r => r.id === id);
    const label = region?.label ?? "Room shell";
    const line = document.createElement("div");
    const focusButton = document.createElement("button");
    focusButton.textContent = label;
    const desc = document.createElement("small");
    focusButton.append(desc);
    const select = document.createElement("select");
    select.setAttribute("aria-label", label + " display");
    const layer: Layer = { id, mesh, select, focus: focusButton };
    if (blobs[id]) {
      try {
        const splat = new SplatMesh({ fileBytes: decode(blobs[id]), fileType: SplatFileType.PLY, lod: false });
        splat.applyMatrix4(matrix);
        await splat.initialized;
        scene.add(splat);
        layer.splat = splat;
      } catch (error) {
        console.error(error);
        warnings.push(label);
      }
    }
    desc.textContent = layer.splat ? layers.counts[id].toLocaleString() + " splats" : "Mesh only";
    if (id === "environment") {
      for (const wall of regions) {
        if (wall.illustrative) desc.textContent += " · " + wall.id + " is illustrative";
        if (wall.clearance) {
          const { cleared, checked } = wall.clearance;
          desc.textContent += " · Moved outward to clear " + cleared + " of " + checked + " reserved landmarks";
        }
        if (wall.inferred_from_panel) desc.textContent += " · " + wall.id + " inferred from " + wall.inferred_from_panel;
      }
    }
    if (region?.held_iou !== undefined) {
      const extent = region.metric ?? "box";
      desc.textContent += " · " + id + " · " + Math.round(100 * region.held_iou) +
        "% " + extent + " overlap on frame " + region.held_frame;
      if (extent === "inset") {
        desc.textContent += " · Only the inset was measured";
      } else if (extent === "silhouette") {
        const info = diagnostics.find(d => d.track === id);
        const plane = info?.plane;
        desc.textContent += plane
          ? (info?.outline?.sides ? " · Inferred " + info.outline.sides + "-sided outline · " :
            plane.contour ? " · Box fitted from outlines · " : " · Box fitted to a flat face · ") + plane.landmarks + " landmarks" +
            (plane.back_landmarks ? " · Depth inferred from a nearby plane" : info?.backing?.neighbors ? "" : " · Depth uncertain")
          : info?.depth_fit?.slab ? " · Inferred rectangular top and thickness"
          : info?.supported ? "" : info?.axial ? " · Rotation inferred from upright outlines"
          : info?.swept ? " · Round section inferred along a curved outline" : " · Carved from masks";
        if (info?.relief?.length) {
          const parts = info.relief;
          const min = Math.min(...parts.map(p => p.fit_frames.length));
          const support = Math.min(...parts.map(p => p.held_support));
          const fitted = parts.filter(p => p.parallax_fit).length;
          desc.textContent += " · " + parts.length + " raised details · " + fitted +
            " profiles fit from parallax · " + (parts.length - fitted) + " depths inferred from proportions · At least " + min +
            " fitting views each · " + Math.round(100 * support) + "% minimum line support on frame " + parts[0].held_frame;
        }
        if (info?.outline) {
          desc.textContent += " · Before outline refinement " + (100 * info.outline.box_check).toFixed(1) +
            "% overlap on the same frame";
        }
        if (info?.depth_fit) {
          const fit = info.depth_fit;
          const percent = (n: number) => (n * 100).toFixed(1) + "%";
          desc.textContent += " · Depth fit from " + fit.landmarks + " landmarks · Median fitting error " +
            percent(fit.before) + " → " + percent(fit.after) + " of face span";
          if (fit.side_depth !== undefined) desc.textContent += " · Side depth estimated from multiple views";
          if (fit.slab) desc.textContent += " · Excluding possible obstructions " + percent(fit.adjusted_check);
        }
        if (info?.supported) {
          const support = info.supported;
          desc.textContent += " · Inferred block with " + support.posts + " vertical supports from " + support.landmarks +
            " landmarks and silhouettes · Finish inferred · Overlap before adjustment " +
            (100 * support.previous_check).toFixed(1) + "%";
        }
        if (info?.seated) {
          desc.textContent += " · Inferred contact with surface · Overlap before adjustment " +
            (100 * info.seated.previous_check).toFixed(1) + "%";
        }
        if (plane?.surface_detail) desc.textContent += " · Thin surface detail · Contact and thickness inferred";
        if (plane?.panel) {
          const p = plane.panel;
          desc.textContent += " · Inferred panel joining " + id + " and " + p.other_track +
            " · " + p.interior + " landmarks between ends · " + Math.round(100 * p.other_raw) +
            "% silhouette overlap on frame " + p.other_frame + " · With possible obstructions excluded " +
            Math.round(100 * p.check) + "% and " + Math.round(100 * p.other_check) + "%";
        }
        if (plane?.span) {
          desc.textContent += " · Inferred horizontal surface · " + Math.round(100 * plane.span.coverage) +
            "% of mask covered · " + Math.round(100 * plane.span.check) +
            "% overlap for the top after accounting for possible obstructions · Thickness uncertain";
          desc.textContent += info?.uprights?.length
            ? " · " + info.uprights.length + " inferred uprights checked on frames " +
              info.uprights.map(p => p.check_frame).join(", ")
            : " · No supports confirmed";
        }
        if (info?.inferred_finish) desc.textContent += " · Inferred finish from the dominant surface color";
        if (info?.removed_vertices) desc.textContent += " · Discarded disconnected fragments (" + info.removed_vertices + " vertices)";
        if (info?.swept) desc.textContent += info.attached ? " · Fitted to support" : " · Contact uncertain";
        for (const change of info?.reduced_glare ?? []) {
          desc.textContent += " · Reduced glare on face " + (change.face + 1) + " · Color error " +
            change.before.toFixed(1) + " → " + change.after.toFixed(1) + " / 255";
        }
        if (info?.recess?.exposed_iou !== undefined) {
          desc.textContent += " · Exposed contour " + Math.round(100 * info.recess.exposed_iou) +
            "% · Shallow recess inferred from " + info.recess.landmarks + " tracked points · Bottom uncertain";
        } else if (info?.recess?.insert) {
          desc.textContent += " · Inferred pocket for " + info.recess.insert;
        }
        const backing = info?.backing;
        if (backing?.reason) {
          desc.textContent += " · " + backing.reason;
        } else if (backing?.front_iou !== undefined) {
          desc.textContent += " · Front alone " + Math.round(100 * backing.front_iou) + "% · Backing inferred from " + backing.neighbors +
            " aligned objects · " + backing.matching + "/" + backing.checked + " color samples matched";
        }
        if (plane?.floor_contact || backing?.floor_contact) desc.textContent += " · Inferred floor contact";
        if (plane?.occluded_frames?.length) {
          desc.textContent += " · Partial occlusion in frames " + plane.occluded_frames.join(", ");
        }
        if (info?.partial_frames?.length) {
          desc.textContent += " · Partial views omitted " + info.partial_frames.join(", ");
        }
      }
    }
    for (const [value, name] of Object.entries(options)) {
      const option = new Option(name, value);
      option.disabled = value === "splat" && !layer.splat;
      select.add(option);
    }
    groups.push(layer);
    focusButton.onclick = () => focus(solo === layer ? undefined : layer);
    select.onchange = update;
    line.append(focusButton, select);
    el("items").append(line);
  }
  el("status").textContent = "Capture uses trained appearance. Meshes are inferred. " +
    layers.overlaps + " splats fell in multiple regions and were assigned by priority. Boundaries may leak." +
    (warnings.length ? " Splat load failed for " + warnings.join(", ") : "");
  for (const p of presets) {
    p.onclick = () => preset(p.dataset.mode as Mode);
  }
  view.onchange = () => {
    focus();
    reset();
  };
  el("reset").onclick = reset;
  window.addEventListener("keydown", event => {
    if (event.key === "Escape") {
      focus();
    }
  });
  const resize = () => {
    camera.aspect = stage.clientWidth / stage.clientHeight;
    camera.updateProjectionMatrix();
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.5));
    renderer.setSize(stage.clientWidth, stage.clientHeight, false);
  };
  new ResizeObserver(resize).observe(stage);
  resize();
  reset();
  preset("splat");
  renderer.setAnimationLoop(() => {
    controls.update();
    renderer.render(scene, camera);
  });
}
start().catch(error => {
  hint.textContent = "Could not open scene. " + error.message;
  console.error(error);
});
