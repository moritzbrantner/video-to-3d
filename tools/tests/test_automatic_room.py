"""Contract checks for the local shot runner, without CUDA or downloads."""
from contextlib import contextmanager
import hashlib
import importlib.util
import json
from pathlib import Path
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
