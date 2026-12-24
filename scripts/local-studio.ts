/** The local Studio server: the exported site plus the native programs behind it. */
import { rmSync } from "node:fs";
import { link, mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { basename, dirname, join, resolve, sep } from "node:path";
import { repository, studioSettings } from "./settings";
import { chooseNativeProvider, registerCameras, type NativeProviderChoice } from "./studio/cameras";
import { detect, generate, nativeObjects, type ModelRun } from "./studio/objects";
import { denseSurface, learnedSurface } from "./studio/surfaces";

export async function startLocalStudio(savedInventory?: string) {
  const settings = studioSettings(process.env);
  const site = resolve(repository, "apps/web/out");
  const index = Bun.file(join(site, "index.html"));
  if (!await index.exists()) { throw new Error("Build the browser app with bun run build first"); }
  const studioPage = (html: string) => new Response(
    html.replace("</head>", '<meta name="video-to-3d-local-studio" content="1"></head>'),
    { headers: { "Content-Type": "text/html" } },
  );
  const html = await index.text();
  const temporary = await mkdtemp(join(savedInventory ? dirname(savedInventory) : tmpdir(), ".video-to-3d-studio-"));
  const modelRoot = savedInventory ? join(dirname(savedInventory), basename(savedInventory, ".objects.json") + ".models") : temporary;
  const modelRuns = new Map<string, ModelRun>();
  const registrations = new Map<string, string>();
  const cleanup = () => rmSync(temporary, { recursive: true, force: true });
  process.once("exit", cleanup);
  let pending: Promise<void> = Promise.resolve();
  let nativeProvider: Promise<NativeProviderChoice> | undefined;
  const server = Bun.serve({
    hostname: "127.0.0.1", port: 0, maxRequestBodySize: 160 * 1024 * 1024,
    async fetch(request, server) {
      const url = new URL(request.url);
      if (url.host !== server.url.host) { return new Response(null, { status: 403 }); }
      const library = /^\/local\/models\/([\w-]+)\/library\.glb$/.exec(url.pathname);
      if (library && (request.method === "GET" || request.method === "HEAD")) {
        const run = modelRuns.get(library[1]);
        if (!run || run.assets.size === 0) { return new Response(null, { status: 404 }); }
        server.timeout(request, 0);
        const destination = savedInventory
          ? join(dirname(savedInventory), basename(savedInventory, ".objects.json") + ".object-library.glb")
          : join(run.directory, "object-library.glb");
        try {
          const build = pending.then(async () => {
            if (await Bun.file(destination).exists()) { return; }
            const scratch = await mkdtemp(join(temporary, "library-"));
            try {
              const libraryFile = join(scratch, "library.glb");
              await nativeObjects(["object-library", run.directory, libraryFile], scratch, settings);
              await link(libraryFile, destination);
            } finally {
              await rm(scratch, { recursive: true, force: true });
            }
          });
          pending = build.then(() => {}, () => {});
          await build;
          return new Response(request.method === "HEAD" ? null : Bun.file(destination), {
            headers: { "Content-Type": "model/gltf-binary", "Content-Disposition": 'attachment; filename="object-library.glb"' },
          });
        } catch (error) {
          return new Response(error instanceof Error ? error.message : String(error), { status: 422 });
        }
      }
      if (url.pathname === "/local/native-provider" && request.method === "GET") {
        nativeProvider ??= chooseNativeProvider(settings.nativeProvider);
        try { return Response.json(await nativeProvider); }
        catch (error) { return new Response(error instanceof Error ? error.message : String(error), { status: 422 }); }
      }
      const mesh = /^\/local\/models\/([\w-]+)\/(\d+)\.glb$/.exec(url.pathname);
      if (mesh && request.method === "GET") {
        const path = modelRuns.get(mesh[1])?.assets.get(mesh[2]);
        return path ? new Response(Bun.file(path), { headers: { "Content-Type": "model/gltf-binary" } })
          : new Response(null, { status: 404 });
      }
      const dense = /^\/local\/dense\/([a-f0-9-]+)$/.exec(url.pathname);
      if (dense && request.method === "POST" && request.headers.get("origin") === server.url.origin) {
        const scratch = registrations.get(dense[1]);
        if (!scratch) { return new Response("Registration expired", { status: 404 }); }
        registrations.delete(dense[1]);
        server.timeout(request, 0);
        const run = pending.then(async () => {
          return denseSurface(request, scratch);
        });
        pending = run.then(() => {}, () => {});
        try { return await run; }
        catch (error) { return new Response(String(error), { status: 422 }); }
        finally { await rm(scratch, { recursive: true, force: true }); }
      }
      const completion = /^\/local\/complete\/([\w-]+)$/.exec(url.pathname);
      if (url.pathname === "/local/learned-surface" || url.pathname === "/local/register-cameras" || url.pathname === "/local/objects" || url.pathname === "/local/models" || completion) {
        if (request.method !== "POST" || request.headers.get("origin") !== server.url.origin) {
          return new Response(null, { status: 403 });
        }
        server.timeout(request, 0);
        const scratch = await mkdtemp(join(temporary, "frames-"));
        try {
          // A single studio shares one GPU between uploads and browser tabs.
          const result = pending.then(async () => {
            if (url.pathname === "/local/learned-surface") { return learnedSurface(request, scratch, settings); }
            if (url.pathname === "/local/register-cameras") { return registerCameras(request, scratch, registrations, settings); }
            if (completion) {
              const run = modelRuns.get(completion[1]);
              if (!run) { throw new Error("The object reconstruction session has expired"); }
              const base = join(scratch, "observed.glb");
              const output = join(scratch, "completed.glb");
              await Bun.write(base, await request.arrayBuffer());
              await nativeObjects(["complete-scene", base, run.directory, output], scratch, settings);
              return new Response(await Bun.file(output).arrayBuffer(), { headers: { "Content-Type": "model/gltf-binary" } });
            }
            if (url.pathname === "/local/models") {
              const run = await generate(request, scratch, modelRoot, savedInventory !== undefined, settings);
              modelRuns.set(run.models.token, run);
              return Response.json(run.models);
            }
            return detect(request, scratch, settings, savedInventory);
          });
          pending = result.then(() => {}, () => {});
          return await result;
        } catch (error) {
          return new Response(error instanceof Error ? error.message : String(error), { status: 422 });
        } finally {
          if (![...registrations.values()].includes(scratch)) {
            await rm(scratch, { recursive: true, force: true });
          }
        }
      }
      if (url.pathname === "/" || url.pathname === "/index.html") {
        return studioPage(html);
      }
      const pathname = decodeURIComponent(url.pathname);
      const asset = resolve(site, "." + pathname, pathname.endsWith("/") ? "index.html" : "");
      const file = Bun.file(asset);
      if (asset.startsWith(site + sep) && await file.exists()) {
        if (asset.endsWith(".html")) {
          return studioPage(await file.text());
        }
        return new Response(file);
      }
      return new Response(null, { status: 404 });
    },
  });
  return { url: server.url, async stop() {
    await server.stop();
    await pending;
    process.removeListener("exit", cleanup);
    cleanup();
  } };
}

if (import.meta.main) {
  const server = await startLocalStudio();
  console.log(`Local video-to-3D Studio: ${server.url.href}`);
}
