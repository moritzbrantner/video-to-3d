"""Contract checks for the local shot runner, without CUDA or downloads."""
from contextlib import contextmanager
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parents[1] / 'gaussian-splat/automatic'


@contextmanager
def runner():
    spec = importlib.util.spec_from_file_location('automatic_room', HERE / 'run.py')
    module = importlib.util.module_from_spec(spec)
    with patch.object(sys, 'path', [str(HERE), *sys.path]):
        spec.loader.exec_module(module)
    yield module


class AutomaticRoom(unittest.TestCase):
    def test_recursive_masks_follow_the_same_room_solver_for_fresh_and_cached_evidence(self):
        with runner() as app, tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            cached = folder / 'part-masks.json'
            cached.write_text('{}')
            inputs = tuple(folder / item for item in ('frames', 'registration', 'inventory', 'scene', 'ply'))
            for depth, cache in [(0, None), (2, None), (0, cached)]:
                root = folder / f'{depth}-{cache is None}'
                root.mkdir()
                args = app.argparse.Namespace(part_depth=depth, part_masks=cache, blender="blender",
                                              samples=1, runtime=folder)
                with patch.object(app, "run") as call, patch("builtins.print"), patch.object(app, "tracking_requested", return_value=False), \
                        patch.object(app, "appearance_available", return_value=False):
                    app.deliver(args, root, inputs)
                passes = [c for c in call.call_args_list if 'semantic_sidecar.parts' in c.args]
                self.assertEqual(len(passes), int(depth > 0))
                if passes:
                    self.assertTrue(passes[0].kwargs['gpu'])
                    self.assertEqual(passes[0].args[-2:], ('--depth', depth))
                solve, = [c for c in call.call_args_list if c.args[0] == app.EXAMPLES / 'room_layout']
                self.assertEqual(solve.args[1:4], inputs[:3])
                self.assertEqual(solve.args[7:], (cache or root / 'part-masks.json',) if cache or depth else ())

    def test_video_retry_uses_the_same_solver_and_preserves_seed_evidence(self):
        with tempfile.TemporaryDirectory() as tmp, runner() as app:
            root = Path(tmp)
            inputs = tuple(root / item for item in ('frames', 'registration', 'inventory', 'scene', 'ply'))
            args = app.argparse.Namespace(part_depth=2, part_masks=None, blender="blender", samples=1, runtime=root)
            calls = []

            def run(*cmd, output=None, gpu=False):
                if 'semantic_sidecar.parts' in cmd:
                    cmd[-3].write_text("initial masks")
                if 'semantic_sidecar.track_parts' in cmd:
                    self.assertTrue(gpu)
                    self.assertEqual(cmd[-2].read_text(), "initial masks")
                    self.assertTrue(app.tracking_requested(cmd[-3]))
                    cmd[-1].write_text("tracked masks")
                if cmd[0] == app.EXAMPLES / 'room_layout':
                    calls.append(cmd)
                    cmd[-3].mkdir()
                    (cmd[-3] / 'crop.png').write_text(str(len(calls)))
                    self.assertEqual(cmd[-1].read_text(), "initial masks" if len(calls) == 1 else "tracked masks")
                    task = {"temporal": {"reason": "requested"}}
                    output.write_text(json.dumps({"diagnostics": [{"parts": {"meshes": [task]}}]}))

            with patch.object(app, 'run', run), patch('builtins.print'), \
                    patch.object(app, 'appearance_available', return_value=False):
                app.deliver(args, root, inputs)
            self.assertEqual(len(calls), 2)
            self.assertEqual(calls[0], calls[1])
            self.assertEqual((root / 'seed-masks.json').read_text(), "initial masks")
            self.assertEqual((root / 'seed-source/crop.png').read_text(), "1")
            self.assertEqual((root / 'library/source/crop.png').read_text(), "2")

    def test_failed_optimization_is_recorded_and_meshes_are_still_delivered(self):
        with tempfile.TemporaryDirectory() as tmp, runner() as app:
            root = Path(tmp)
            brush = root / 'brush_app'
            brush.write_bytes(b'other build')

            def fail(*cmd, output=None, gpu=False):
                self.assertTrue(gpu)
                self.assertIn('--eval-save-to-disk', cmd)
                raise app.subprocess.CalledProcessError(101, cmd)

            with patch.object(app, 'run', side_effect=fail), patch.object(app, 'devices', return_value=[]), \
                    patch('builtins.print'):
                ply = app.optimize(brush, root / 'scene', root / 'exports', root / 'optimization.json')
            record = json.loads((root / 'optimization.json').read_text())
            self.assertEqual(record['status'], 'failed')
            self.assertEqual(record['reason'], 'Brush exited with status 101')
            self.assertIsNone(record['optimizer']['version'])
            self.assertEqual(record['optimizer']['executable_hash'], 'sha256:' + hashlib.sha256(b'other build').hexdigest())
            self.assertNotIn('score', record)
            inputs = (root / 'frames', root / 'registration', root / 'inventory', root / 'scene', ply)
            args = app.argparse.Namespace(part_depth=0, part_masks=None, blender='blender', samples=1, runtime=root)
            with patch.object(app, 'run') as call, patch('builtins.print'), \
                    patch.object(app, 'appearance_available', return_value=False):
                app.deliver(args, root, inputs)
            commands = [c.args for c in call.call_args_list]
            assess, = [c for c in commands if c[:2] == (app.EXAMPLES / 'splat_field', 'assess')]
            self.assertEqual(assess[-2:], (root / 'optimization.json', ply))
            layers, = [c for c in commands if c[0] == app.EXAMPLES / 'splat_layers']
            self.assertEqual(layers[2], '--unavailable')
            self.assertTrue(any(app.ROOM / 'build.py' in c and 'export' in c for c in commands))
            self.assertTrue(any(c[:2] == (app.EXAMPLES / 'splat_field', 'compare') for c in commands))
            self.assertFalse((root / 'library/appearance.ply').exists())

    def test_a_brush_that_cannot_start_is_reported_without_its_path(self):
        with tempfile.TemporaryDirectory() as tmp, runner() as app:
            root = Path(tmp)
            brush = root / 'brush_app'
            brush.write_bytes(b'not executable')
            with patch.object(app, 'devices', return_value=[]), patch('builtins.print'), \
                    patch.object(app.shutil, 'which', return_value=None):
                app.optimize(brush, root / 'scene', root / 'exports', root / 'optimization.json')
            record = json.loads((root / 'optimization.json').read_text())
            self.assertEqual(record['reason'], 'Brush could not run: Permission denied')
            self.assertNotIn(tmp, json.dumps(record))

    def test_the_optimizer_holds_out_the_frames_that_rust_expects(self):
        with runner() as app:
            source = (app.ROOT / 'crates/video-to-3d-core/src/splat_field.rs').read_text()
            interval, = re.findall(r'^pub const HELD_OUT_EVERY: usize = (\d+);$', source, re.MULTILINE)
            self.assertEqual(app.SPLAT_SETTINGS['eval_split_every'], int(interval))

    def test_completed_optimization_scores_the_held_out_split(self):
        with tempfile.TemporaryDirectory() as tmp, runner() as app:
            root = Path(tmp)
            brush = root / 'brush_app'
            brush.write_bytes(b'pinned')
            score = dict(frames=2, rgb_mse=1.0, psnr_db=48.1, frame_mse={})

            def execute(*cmd, output=None, gpu=False):
                if cmd[0] == brush:
                    self.assertTrue(gpu)
                    self.assertEqual(cmd[cmd.index('--eval-split-every') + 1], '8')
                else:
                    self.assertEqual(cmd[-4:], (root / 'scene/images', root / 'exports/eval_4800', '--every', 8))
                    output.write_text(json.dumps(score))

            with patch.object(app, 'run', side_effect=execute), patch.object(app, 'devices', return_value=[]), \
                    patch.object(app.brush_runtime, 'BINARY_HASH', hashlib.sha256(b'pinned').hexdigest()):
                ply = app.optimize(brush, root / 'scene', root / 'exports', root / 'optimization.json')
            self.assertEqual(ply, root / 'exports/export_4800.ply')
            record = json.loads((root / 'optimization.json').read_text())
            self.assertEqual((record['status'], record['score']), ('completed', score))
            self.assertEqual(record['optimizer']['version'], '0.3.0')
            self.assertGreaterEqual(record['seconds'], 0)

    def test_subset_preserves_indices_and_pixel_receipts(self):
        with tempfile.TemporaryDirectory() as tmp, runner() as app:
            root = Path(tmp)
            frames = []
            for index in range(35):
                data = bytes([index, 0, 0, 255])
                name = f'{index}.rgba'
                (root / name).write_bytes(data)
                frames.append(dict(frame_index=index, width=1, height=1, pixels=name,
                                   content_hash='sha256:' + hashlib.sha256(data).hexdigest()))
            source = root / 'keyframes.json'
            source.write_text(json.dumps(dict(schema_version=1, frames=frames)))

            def detect(*args, output, gpu):
                self.assertTrue(gpu)
                self.assertEqual(list(args[3:]), ['globe', 'dice', 'teddy bear'])
                output.write_text(json.dumps(dict(tracks=[{}])))

            with patch.object(app, 'run', side_effect=detect):
                app.detect(source, root, ['globe', 'dice', 'teddy bear'])
            subset = root / 'sample'
            self.assertEqual(json.loads((subset / 'keyframes.json').read_text())['frames'], frames[::2])
            for frame in frames[::2]:
                self.assertEqual((subset / frame['pixels']).read_bytes(), (root / frame['pixels']).read_bytes())

    def test_detection_samples_registered_views_before_applying_the_budget(self):
        with tempfile.TemporaryDirectory() as tmp, runner() as app:
            root = Path(tmp)
            frames = root / 'keyframes.json'
            (root / 'pixel').write_bytes(bytes(4))
            sequence = [dict(frame_index=i, pixels='pixel', timestamp_seconds=i / 10)
                        for i in range(70)]
            frames.write_text(json.dumps(dict(schema_version=1, frames=sequence)))

            def execute(*args, output, gpu):
                output.write_text(json.dumps(dict(tracks=[{}])))

            with patch.object(app, 'run', side_effect=execute):
                with self.assertRaisesRegex(ValueError, 'four registered'):
                    app.detect(frames, root, ['item'], registered={1, 3, 5})
                app.detect(frames, root, ['item'], registered=set(range(1, 70, 2)))
            sample = json.loads((root / 'sample/keyframes.json').read_text())['frames']
            self.assertEqual([(f['frame_index'], f['timestamp_seconds']) for f in sample],
                             [(i, i / 10) for i in range(1, 70, 4)])

    def test_runtime_reuse_and_bad_archive(self):
        with tempfile.TemporaryDirectory() as tmp, runner() as app:
            brush = app.brush_runtime
            root = Path(tmp)
            with patch.object(brush.shutil, 'which', return_value=None), \
                    patch.object(brush.platform, 'system', return_value='Linux'), \
                    patch.object(brush.platform, 'machine', return_value='x86_64'), \
                    patch.object(brush, 'urlopen') as fetch:
                import io
                fetch.return_value = io.BytesIO(b'incomplete')
                with self.assertRaisesRegex(ValueError, 'archive'):
                    brush.resolve(None, root)
                binary = root / 'brush-0.3.0/brush_app'
                self.assertFalse(binary.exists())
                binary.write_bytes(b'local')
                with patch.object(brush, 'BINARY_HASH', brush.digest(binary)):
                    self.assertEqual(brush.resolve(None, root), binary)
                fetch.assert_called_once()

    def test_preserves_previous_delivery_before_launching_tools(self):
        with tempfile.TemporaryDirectory() as tmp, runner() as app:
            with patch.object(sys, 'argv', ['room', tmp, '--video', 'local.mp4']), \
                    patch.object(app, 'run') as command, self.assertRaises(SystemExit):
                app.main()
            command.assert_not_called()

    def test_every_local_environment_selects_its_own_python(self):
        # The sidecar and the script environments need different interpreters,
        # so one UV_PYTHON for the whole run breaks at least one of them.
        with tempfile.TemporaryDirectory() as tmp, runner() as app:
            video = Path(tmp) / 'local.mp4'
            video.touch()
            seen = []
            with patch.object(sys, 'argv', ['room', f'{tmp}/out', '--video', str(video)]), \
                    patch.dict(app.os.environ), patch.object(app, 'run'), \
                    patch.object(app.shutil, 'which', return_value='/usr/bin/tool'), \
                    patch.object(app.brush_runtime, 'resolve', return_value=Path('brush')), \
                    patch.object(app, 'capture', side_effect=lambda *_: seen.append(app.os.environ.get('UV_PYTHON'))), \
                    patch.object(app, 'deliver'):
                app.os.environ.pop('UV_PYTHON', None)
                app.main()
            self.assertEqual(seen, [None])

    def test_prompts_and_shape_templates_are_independent(self):
        with tempfile.TemporaryDirectory() as tmp, runner() as app:
            path = Path(tmp) / 'custom.json'
            source = dict(version=1, prompts={'studio': ['desk', 'chair'], 'hall': ['chair', 'vase']},
                          models=[{'labels': ['desk']}], infill=[{'label': 'desk'}])
            path.write_text(json.dumps(source))
            args = app.argparse.Namespace(catalog=path, video=True, prompt=None, profile=None, silhouettes=False)
            self.assertEqual(app.configure(args), (source, ['desk', 'chair', 'vase']))
            args.profile = 'studio'
            args.silhouettes = True
            catalog, terms = app.configure(args)
            self.assertEqual(terms, ['desk', 'chair'])
            self.assertEqual((catalog['models'], catalog['infill']), ([], []))
            self.assertEqual(json.loads(path.read_text()), source)
            args.profile = 'missing'
            with self.assertRaises(ValueError):
                app.configure(args)
            args.prompt = ['unseen statue']
            self.assertEqual(app.configure(args)[1], args.prompt)
            args.prompt = ['chair', 'chair']
            with self.assertRaises(ValueError):
                app.configure(args)

    def test_bundled_templates_require_an_explicit_catalog_for_video_and_replay(self):
        with runner() as app:
            for video in (False, True):
                args = app.argparse.Namespace(catalog=None, video=video, prompt=None, profile='kitchen',
                                              silhouettes=False)
                generic, prompts = app.configure(args)
                self.assertEqual((generic['models'], generic['infill']), ([], []))
                self.assertIn('cabinet', prompts)
                self.assertEqual(args.details, ['faucet'] if video else [])
                args.catalog = app.DEFAULT_CATALOG
                enabled, same = app.configure(args)
                self.assertEqual(prompts, same)
                self.assertTrue(enabled['models'])
                args.silhouettes = True
                self.assertEqual(app.configure(args)[0], generic)

    def test_selects_additional_pass_without_changing_primary_prompts(self):
        with runner() as app:
            args = app.argparse.Namespace(catalog=app.DEFAULT_CATALOG, video=True,
                                          prompt=None, profile='kitchen', silhouettes=True)
            catalog, primary = app.configure(args)
            self.assertEqual(primary, catalog['prompts']['kitchen'])
            self.assertEqual(args.details, ['faucet'])
            self.assertNotIn('faucet', primary)
            args.profile = 'tabletop'
            app.configure(args)
            self.assertEqual(args.details, [])
            args.detail_prompt = ['hook']
            app.configure(args)
            self.assertEqual(args.details, ['hook'])
            args.detail_prompt = ['dice']
            with self.assertRaises(ValueError):
                app.configure(args)

    def test_replays_only_the_supplemental_pass_when_primary_is_cached(self):
        with tempfile.TemporaryDirectory() as tmp, runner() as app:
            root = Path(tmp)
            frames = root / 'keyframes.json'
            (root / 'pixel').write_bytes(bytes(4))
            all_frames = [dict(frame_index=i, pixels='pixel', width=1, height=1,
                               content_hash='sha256:' + hashlib.sha256(bytes(4)).hexdigest()) for i in range(9)]
            frames.write_text(json.dumps(dict(schema_version=1, frames=all_frames)))
            primary = root / 'cached.json'
            primary.write_text(json.dumps(dict(vocabulary=dict(terms=['door']), frames=all_frames[1::2])))
            calls = []

            def execute(*args, output, gpu=False):
                calls.append((args, gpu))
                output.write_text(json.dumps(dict(tracks=[{}])))

            with patch.object(app, 'run', side_effect=execute):
                app.detect(frames, root, [], ['handle'], primary=primary)
            self.assertEqual(len(calls), 2)
            subset = json.loads((root / 'sample/keyframes.json').read_text())
            self.assertEqual([f['frame_index'] for f in subset['frames']], [1, 3, 5, 7])
            self.assertEqual(calls[0], ((app.BIN / 'video-to-3d', 'detect',
                                         root / 'sample/keyframes.json', 'handle'), True))
            self.assertEqual(calls[1], ((app.EXAMPLES / 'room_layout', '--combine-inventories',
                                         primary, root / 'detail.json'), False))

    def test_splits_extra_tracking_into_balanced_windows_with_complete_frame_receipts(self):
        with tempfile.TemporaryDirectory() as tmp, runner() as app:
            root = Path(tmp)
            frames = root / 'keyframes.json'
            (root / 'pixel').write_bytes(bytes(4))
            sequence = [dict(frame_index=i, pixels='pixel', width=1, height=1,
                             content_hash='sha256:' + hashlib.sha256(bytes(4)).hexdigest()) for i in range(13)]
            frames.write_text(json.dumps(dict(schema_version=1, frames=sequence)))
            calls = []

            def execute(*args, output, gpu=False):
                calls.append((args, output))
                output.write_text(json.dumps(dict(tracks=[{}])))

            with patch.object(app, 'run', side_effect=execute):
                app.detect(frames, root, ['keyboard'], ['desk'], window=6)
            chunks = [[f['frame_index'] for f in json.loads(command[2].read_text())['frames']]
                      for command, _ in calls[1:-1]]
            self.assertEqual(chunks, [list(range(4)), list(range(4, 8)), list(range(8, 13))])
            self.assertEqual(calls[-1][0][2:], tuple(output for _, output in calls[:-1]))
