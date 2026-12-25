"""Generate local, editable object and room proposals from a shot or its cached evidence."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import brush_runtime

ROOT = Path(__file__).resolve().parents[3]
GS = ROOT / 'tools/gaussian-splat'
ROOM = ROOT / 'tools/blender/room'
BIN = ROOT / 'target/release'
EXAMPLES = BIN / 'examples'
DEFAULT_CATALOG = ROOT / 'profiles/room-catalog.json'
# Brush settings for the appearance field. eval_split_every is HELD_OUT_EVERY of
# splat_field.rs, which accepts a score only for exactly the frames held out there.
SPLAT_SETTINGS = dict(total_steps=4800, max_splats=240000, max_resolution=1024, refine_every=100,
                      growth_stop_iter=3600, sh_degree=2, eval_split_every=8, eval_every=1200,
                      export_every=1200)


def run(*args, output=None, gpu=False):
    command = [str(x) for x in args]
    print('Running', *command, file=sys.stderr, flush=True)
    if gpu and shutil.which('heavy'):
        command = ['heavy', '--gpu', *command]
    if output is None:
        subprocess.run(command, cwd=ROOT, check=True)
    else:
        with output.open('xb') as stream:
            subprocess.run(command, cwd=ROOT, check=True, stdout=stream)


def detect(frames, root, prompts, details=(), primary=None, window=None, registered=None):
    data = json.loads(frames.read_text())
    source = data['frames']
    if primary is not None:
        # A supplied inventory may have sampled different indices, or run on every frame.
        cached = json.loads(primary.read_text())
        if set(cached['vocabulary']['terms']).intersection(details):
            raise ValueError('Detail labels already present in cached inventory')
        by_index = {f['frame_index']: f for f in source}
        selected = []
        for record in cached['frames']:
            frame = by_index.get(record['frame_index'])
            if frame is None or any(frame[key] != record[key] for key in ('width', 'height', 'content_hash')):
                raise ValueError('Cached detection frames differ from the source')
            selected.append(frame)
    else:
        # Spend the detector budget on views the fitter can actually use.
        # Keep the original frame numbers, order, timestamps and hashes.
        if registered is not None:
            source = [f for f in source if f['frame_index'] in registered]
        count = min(18, len(source))
        selected = [source[round(i*(len(source)-1)/max(1, count-1))] for i in range(count)]
    if len(selected) < 4:
        raise ValueError('At least four registered frames are required to fit and check a placement')
    subset = root / 'sample'
    subset.mkdir()
    for frame in selected:
        path = (frames.parent / frame['pixels']).resolve()
        if not path.is_relative_to(frames.parent.resolve()):
            raise ValueError('Keyframe outside source directory')
        frame['pixels'] = f"{frame['frame_index']}.rgba"
        shutil.copyfile(path, subset / frame['pixels'])
    index = subset / 'keyframes.json'
    index.write_text(json.dumps(dict(schema_version=data['schema_version'], frames=selected)))
    inventory = root / 'inventory.json'
    if not details:
        run(BIN / 'video-to-3d', 'detect', index, *prompts, gpu=True, output=inventory)
    else:
        # Keep additional terms from changing the original detection masks.
        if primary is None:
            primary = root / 'primary.json'
            run(BIN / 'video-to-3d', 'detect', index, *prompts, gpu=True, output=primary)
        # Bound propagation across long shots. Keep windows balanced so the
        # last one has enough views for fitting and an independent check.
        count = (len(selected)+window-1)//window if window else 1
        if len(selected)//count < 4:
            raise ValueError('Each detail window needs at least four frames')
        passes = []
        for i in range(count):
            manifest = index
            name = 'detail'
            if count > 1:
                name += f'-{i+1}'
                manifest = subset / (name + '.json')
                chunk = selected[len(selected)*i//count:len(selected)*(i+1)//count]
                manifest.write_text(json.dumps(dict(schema_version=data['schema_version'], frames=chunk)))
            passes.append(root / (name + '.json'))
            run(BIN / 'video-to-3d', 'detect', manifest, *details, gpu=True, output=passes[-1])
        run(EXAMPLES / 'room_layout', '--combine-inventories', primary, *passes, output=inventory)
    evidence = json.loads(inventory.read_text())
    if not evidence.get('tracks'):
        raise ValueError(evidence.get('unavailable_reason') or 'No tracked masks in the shot')
    return inventory


def capture(args, root):
    video = args.video.resolve(strict=True)
    frames = root / 'frames/keyframes.json'
    run('bun', GS / 'sample.ts', video, frames.parent, args.start, args.fps, args.frames,
        *([args.width, args.height] if args.width else []), gpu=True)
    registration = root / 'registered.json'
    work = root / 'colmap'
    run(ROOT / 'tools/colmap-sparse/run.sh', frames, registration, work)
    scene = root / 'scene'
    count = len(json.loads(frames.read_text())['frames'])
    run('uv', 'run', '--script', GS / 'prepare.py', work, scene, '--frame', count//2,
        output=root / 'preparation.json')
    registered = {c['frame_index'] for c in json.loads(registration.read_text())['cameras']}
    inventory = detect(frames, root, args.prompts, args.details, window=args.detail_window,
                       registered=registered)
    ply = optimize(args.brush, scene, root / 'exports', root / 'optimization.json')
    return frames, registration, inventory, scene, ply


def devices():
    """List visible NVIDIA GPUs for the report. Other adapters are not queried."""
    if not shutil.which('nvidia-smi'):
        return []
    try:
        listing = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader,nounits'],
                                 capture_output=True, text=True, check=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    found = []
    for line in listing.splitlines():
        name, _, memory = line.rpartition(',')
        if name.strip() and memory.strip().isdecimal():
            found.append(dict(name=name.strip(), memory_mib=int(memory)))
    return found


def failure(error):
    """Why Brush failed, for the published report: without the command line and its local paths."""
    if isinstance(error, subprocess.CalledProcessError):
        return f'Brush exited with status {error.returncode}'
    return f'Brush could not run: {error.strerror or type(error).__name__}'


def optimize(brush, scene, exports, record):
    """Train the appearance field from the prepared accepted cameras and points.
    A failure is recorded, never raised: the mesh path does not depend on it."""
    steps = SPLAT_SETTINGS['total_steps']
    flags = [str(x) for key, value in SPLAT_SETTINGS.items() for x in ('--' + key.replace('_', '-'), value)]
    result = dict(status='completed', optimizer=dict(
        name='brush', version=brush_runtime.version(brush),
        executable_hash='sha256:' + brush_runtime.digest(Path(brush)), settings=SPLAT_SETTINGS),
        devices=devices())
    exports.mkdir()
    start = time.monotonic()
    try:
        run(brush, scene, *flags, '--eval-save-to-disk', '--export-path', exports, gpu=True)
    except (OSError, subprocess.CalledProcessError) as error:
        print('Appearance optimization failed; continuing with meshes only:', error, file=sys.stderr)
        result.update(status='failed', reason=failure(error))
    # Wall time, including any wait for the shared GPU lock.
    result['seconds'] = round(time.monotonic() - start, 3)
    if result['status'] == 'completed':
        score = exports.parent / 'splat-score.json'
        try:
            run('uv', 'run', '--script', GS / 'score.py', scene / 'images', exports / f'eval_{steps}',
                '--every', SPLAT_SETTINGS['eval_split_every'], output=score)
            result['score'] = json.loads(score.read_text())
        except (OSError, ValueError, subprocess.CalledProcessError) as error:
            print('Held-out splat scoring failed:', error, file=sys.stderr)
            result['score'] = None
    record.write_text(json.dumps(result, indent=2))
    return exports / f'export_{steps}.ply'


def appearance_available(report):
    return json.loads(report.read_text())['status'] == 'optimized'


def tracking_requested(recipe):
    layout = json.loads(recipe.read_bytes())
    return any((mesh.get('temporal') or {}).get('reason') == 'requested'
               for row in layout['diagnostics']
               for mesh in (row.get('parts') or {}).get('meshes', []))


def deliver(args, root, inputs):
    frames, registration, inventory, scene, ply = inputs
    cameras = root / 'cameras.json'
    run('uv', 'run', '--script', GS / 'automatic/cameras.py', scene, output=cameras)
    optimization = root / 'optimization.json'
    if not optimization.exists():
        optimization.write_text(json.dumps(dict(status='supplied')))
    assessment = root / 'splat-assessment.json'
    run(EXAMPLES / 'splat_field', 'assess', registration, cameras, optimization, ply, output=assessment)
    usable = appearance_available(assessment)
    out = root / 'library'
    out.mkdir()
    recipe = out / 'layout.json'
    extra = []
    if args.part_masks:
        extra.append(args.part_masks.resolve(strict=True))
    elif args.part_depth:
        sidecar = ROOT / 'tools/semantic-sidecar'
        # Resolve the package before taking the machine-wide GPU lock.
        run('uv', 'sync', '--frozen', '--project', sidecar)
        masks = root / 'part-masks.json'
        run('uv', 'run', '--no-sync', '--directory', sidecar, 'python', '-m', 'semantic_sidecar.parts',
            frames, inventory, masks, '--depth', args.part_depth, gpu=True)
        extra.append(masks)
    solve = (EXAMPLES / 'room_layout', frames, registration, inventory, cameras,
             out / 'source', root / 'catalog.json', *extra)
    run(*solve, output=recipe)
    if not args.part_masks and args.part_depth and tracking_requested(recipe):
        # Keep the first evidence and recipe for reproducibility. A cached
        # --part-masks run always replays its exact inputs without inference.
        initial = root / 'seed-layout.json'
        native = root / 'seed-masks.json'
        recipe.rename(initial)
        (out / 'source').rename(root / 'seed-source')
        masks.rename(native)
        run('uv', 'run', '--no-sync', '--directory', sidecar, 'python', '-m',
            'semantic_sidecar.track_parts', frames, initial, native, masks, gpu=True)
        run(*solve, output=recipe)
    run(EXAMPLES / 'splat_layers', recipe, ply if usable else '--unavailable', out / 'layers')
    blender = [args.blender, '--background', '--factory-startup', '--python-exit-code', 1, '--python']
    build = [*blender, ROOM / 'build.py', '--', recipe, out]
    run(*build, 'export', gpu=True)
    run(EXAMPLES / 'splat_field', 'compare', assessment, out / 'furnished.glb', output=out / 'splat-field.json')
    if usable:
        # The complete field in the common 3DGS PLY layout, for other viewers.
        shutil.copyfile(ply, out / 'appearance.ply')
    run(*build, 'room', args.samples, gpu=True)
    run(*build, 'isolate', args.samples, gpu=True)
    run(*blender, ROOM / 'verify.py', '--', recipe, out, gpu=True)
    run('bun', GS / 'review/pack.ts', args.runtime.resolve(), recipe, out / 'layers',
        out / 'furnished.glb', out / 'review.html')
    run('bun', GS / 'review/gallery.ts', recipe, out)
    print(out / 'index.html')


def configure(args):
    catalog = json.loads((args.catalog or DEFAULT_CATALOG).read_text())
    if not isinstance(catalog, dict) or not isinstance(catalog.get('prompts'), dict):
        raise ValueError('Expected named detection vocabularies in the catalog')
    profiles = catalog['prompts']
    groups = catalog.get('detail_prompts', {})
    if not isinstance(groups, dict) or not groups.keys() <= profiles.keys():
        raise ValueError('Expected detail prompts for a known profile')
    for terms in [*profiles.values(), *groups.values()]:
        if not isinstance(terms, list) or not all(isinstance(s, str) and s.strip() for s in terms):
            raise ValueError('Expected detection labels in each profile')
    if args.prompt:
        prompts = args.prompt
    elif args.profile:
        prompts = profiles.get(args.profile)
    else:
        prompts = list(dict.fromkeys(term for terms in profiles.values() for term in terms))
    if args.video and (not prompts or any(not s.strip() for s in prompts) or len(prompts) != len(set(prompts))):
        raise ValueError('Choose an available profile or supply distinct nonempty --prompt labels')
    details = getattr(args, 'detail_prompt', None)
    if not details and args.video and not args.prompt:
        selected = [args.profile] if args.profile else list(profiles)
        details = list(dict.fromkeys(t for name in selected for t in groups.get(name, [])))
    args.details = details or []
    if (len(set(args.details)) != len(args.details) or any(not t.strip() for t in args.details)
            or (args.video and set(args.details).intersection(prompts))):
        raise ValueError('Detail labels must be nonempty and distinct from the main vocabulary')
    if args.catalog is None or args.silhouettes:
        catalog.update(models=[], infill=[])
    return catalog, prompts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path, help='New, local work directory')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--video', type=Path)
    mode.add_argument('--evidence', nargs=5, type=Path, metavar=('FRAMES', 'REGISTRATION', 'INVENTORY', 'SCENE', 'PLY'))
    parser.add_argument('--start', type=float, default=0.)
    parser.add_argument('--frames', type=int, default=80)
    parser.add_argument('--fps', type=float, default=8.)
    parser.add_argument('--width', type=int)
    parser.add_argument('--height', type=int)
    parser.add_argument('--profile', help='Use one detection vocabulary. Defaults to all profiles together.')
    parser.add_argument('--catalog', type=Path,
                        help='Use the supplied prompts and opt into its model templates. Defaults to masks only.')
    parser.add_argument('--prompt', action='append', help='Override the detection vocabulary. Repeat for more labels.')
    parser.add_argument('--detail-prompt', action='append',
                        help='Detect extra labels separately. Repeat for more. Also works on cached evidence.')
    parts = parser.add_mutually_exclusive_group()
    parts.add_argument('--part-masks', type=Path, help='Reuse saved nested mask evidence for this inventory.')
    parts.add_argument('--part-depth', type=int, choices=range(5),
                        help='Recursive SAM passes inside tracked masks. Default 2 on video, 0 on cached evidence.')
    parser.add_argument('--detail-window', type=int,
                        help='Limit frames per extra tracking pass. Independent windows can split an object.')
    parser.add_argument('--silhouettes', action='store_true', help='Ignore model templates even with --catalog')
    parser.add_argument('--brush', default=os.getenv('BRUSH'))
    parser.add_argument('--blender', default=os.getenv('BLENDER', 'blender'))
    parser.add_argument('--runtime', type=Path, default=ROOT / 'target/room-runtime')
    parser.add_argument('--samples', type=int, default=16)
    args = parser.parse_args()
    if args.part_depth is None:
        args.part_depth = 2 if args.video else 0
    if (args.width is None) != (args.height is None) or (args.width is not None and min(args.width, args.height) <= 0):
        parser.error('Provide both positive crop dimensions or neither')
    if args.samples < 1:
        parser.error('Expected at least one render sample')
    root = args.destination.resolve()
    if root.exists():
        parser.error('Use a new directory to preserve previous results')
    for exe in ['bun', 'uv', args.blender]:
        if not shutil.which(exe):
            parser.error(f'Missing executable {exe}')
    try:
        catalog, args.prompts = configure(args)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if args.detail_window is not None and (not args.details or args.detail_window < 4):
        parser.error('Choose detail prompts and a window of at least four frames')
    if args.video or args.details:
        os.environ.setdefault('VIDEO_TO_3D_SEMANTIC_SIDECAR', str(ROOT / 'tools/semantic-sidecar/video-to-3d-semantic-sidecar'))
        os.environ.setdefault('UV_PYTHON', '3.12')
    if args.video:
        args.video = args.video.resolve(strict=True)
        args.brush = brush_runtime.resolve(args.brush, args.runtime.resolve())
    args.blender = Path(shutil.which(args.blender)).absolute()
    run('cargo', 'build', '--locked', '--release', '-p', 'video-to-3d-core',
        '--example', 'room_layout', '--example', 'splat_layers', '--example', 'splat_field')
    if args.video or args.details:
        run('cargo', 'build', '--locked', '--release', '-p', 'video-to-3d-cli')
    dependencies = {'three': '0.187.0', '@sparkjsdev/spark': '2.4.0'}

    def installed(name, version):
        manifest = args.runtime / 'node_modules' / name / 'package.json'
        return manifest.is_file() and json.loads(manifest.read_text())['version'] == version

    if not all(installed(name, version) for name, version in dependencies.items()):
        run('npm', 'install', '--ignore-scripts', '--prefix', args.runtime.resolve(),
            *(f'{name}@{version}' for name, version in dependencies.items()))
    root.mkdir(parents=True)
    (root / 'catalog.json').write_text(json.dumps(catalog, indent=2))
    run(EXAMPLES / 'room_layout', '--check-catalog', root / 'catalog.json')
    inputs = capture(args, root) if args.video else [p.resolve(strict=True) for p in args.evidence]
    if not args.video and args.details:
        inputs[2] = detect(inputs[0], root, [], args.details, primary=inputs[2], window=args.detail_window)
    deliver(args, root, inputs)


if __name__ == '__main__':
    main()
