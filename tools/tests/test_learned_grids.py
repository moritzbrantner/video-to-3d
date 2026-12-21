"""Contract checks that require neither model weights nor CUDA."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location("grids", Path(__file__).parents[1] / "learned-depth/grids.py")
grids = importlib.util.module_from_spec(spec)
spec.loader.exec_module(grids)


class LearnedGridTests(unittest.TestCase):
    def test_limit_preserves_order_and_endpoints(self):
        for count in (3, 18, 36, 87, 120):
            result = grids.select_frames(list(range(count)), 36)
            self.assertEqual(len(result), min(count, 36))
            self.assertEqual((result[0], result[-1]), (0, count - 1))
            self.assertEqual(result, sorted(set(result)))

    def test_rejects_too_few_views_or_excessive_budget(self):
        for frames, limit in (([0, 1], 36), ([0, 1, 2], 37), ([0, 1, 2], 2)):
            with self.assertRaises(ValueError):
                grids.select_frames(frames, limit)

    def test_windows_cover_every_sample_with_overlap_and_bound_each_pass(self):
        for limit in (12, 24, 36):
            for count in range(3, 121):
                frames = list(range(count))
                windows = grids.prediction_windows(frames, limit, True)
                self.assertEqual(set().union(*windows), set(frames))
                self.assertTrue(all(len(w) <= limit for w in windows))
                for left, right in zip(windows, windows[1:]):
                    self.assertGreaterEqual(len(set(left) & set(right)), limit / 5)
                    self.assertLess(left[0], right[0])
                self.assertEqual(grids.prediction_windows(frames, limit, False), [grids.select_frames(frames, limit)])
        self.assertEqual([w[0] for w in grids.prediction_windows(list(range(87)), 36, True)], [0, 26, 51])
        with self.assertRaises(ValueError):
            grids.prediction_windows(list(range(121)), 36, True)

    def test_window_manifest_preserves_boundaries_and_repeated_context(self):
        windows = grids.prediction_windows(list(range(87)), 36, True)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "grids.json"
            grids.write_predictions(path, "model", "revision", 3, windows)
            result = json.loads(path.read_text())
            self.assertEqual(result["version"], 2)
            self.assertEqual(result["window_sizes"], [36, 36, 36])
            self.assertEqual(result["views"], windows[0] + windows[1] + windows[2])

    def test_patch_budget_in_landscape_portrait_and_square(self):
        self.assertEqual(grids.model_size(360, 270), (504, 378))
        self.assertEqual(grids.model_size(480, 640), (378, 504))
        for width in range(32, 641):
            x, y = grids.model_size(width, 480)
            self.assertEqual((x % 14, y % 14), (0, 0))
            self.assertLessEqual(x * y, 504 * 378)

    def test_depth_samples_are_bound_to_source_pixels(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy is available in the local inference environment")
        record = {"width": 5, "height": 3, "content_hash": "source", "frame_index": 23}
        pose = np.eye(4)
        pose[:3, 3] = [1., 2., 3.]
        depth = np.arange(60, dtype=float).reshape((6, 10))
        depth[1, 1] = np.nan
        mask = np.ones_like(depth, dtype=bool)
        mask[5, 5] = False
        prediction = (pose, np.eye(3) * 10, depth, mask, None)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "grids.json"
            window = grids.sampled_grids([record], [prediction], 2)
            self.assertNotIn("confidence", window[0])
            grids.write_predictions(path, "model", "revision", 2, [window])
            self.assertEqual(json.loads(path.read_text())["version"], 1)
            result = json.loads(path.read_text())["views"][0]
            self.assertEqual(result["frame"], 23)
            self.assertEqual(result["content_hash"], "source")
            self.assertEqual(result["center"], [1., 2., 3.])
            self.assertEqual(result["focal_pixels"], 5.)
            self.assertEqual(result["depth"], [0, 15, 19, 51, 0, 59])
            with self.assertRaises(ValueError):
                grids.sampled_grids([record], [], 2)

    def test_model_confidence_is_unit_scaled_and_bound_to_valid_depth(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy is available in the local inference environment")
        np.testing.assert_allclose(grids.normalized_confidence([1., 2., 4., np.inf, np.nan, .5]),
                                   [0., .5, .75, 1., 0., 0.])
        record = {"width": 2, "height": 2, "content_hash": "source", "frame_index": 0}
        depth = np.array([[1., 0.], [2., 3.]])
        mask = np.array([[True, True], [False, True]])
        confidence = np.array([[2., 5.], [4., 10.]])
        view = grids.sampled_grids([record], [(np.eye(4), np.eye(3), depth, mask, confidence)], 1)[0]
        self.assertEqual(view["depth"], [1., 0., 0., 3.])
        np.testing.assert_allclose(view["confidence"], [.5, 0., 0., .9])

    def test_dvlt_uses_unit_rgb_and_the_same_source_checks(self):
        import hashlib
        from unittest.mock import patch
        try:
            import torch
            from PIL import Image
        except ImportError:
            self.skipTest("torch and Pillow are available in the local inference environment")
        spec = importlib.util.spec_from_file_location("infer", Path(grids.__file__).with_name("infer.py"))
        infer = importlib.util.module_from_spec(spec)
        with patch.dict("sys.modules", grids=grids):
            spec.loader.exec_module(infer)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "0.rgba"
            pixels = Image.new("RGBA", (2, 2), (255, 0, 51, 255)).tobytes()
            path.write_bytes(pixels)
            frame = dict(width=2, height=2, pixels=path.name,
                         content_hash="sha256:" + hashlib.sha256(pixels).hexdigest())
            image = infer.load_images(path.parent / "frames.json", [frame], (2, 2), normalize=False)
            self.assertTrue(torch.allclose(image[0, :, 0, 0], torch.tensor([1., 0., .2])))
            path.write_bytes(b"edited")
            with self.assertRaisesRegex(ValueError, "pixels changed"):
                infer.load_images(path.parent / "frames.json", [frame], (2, 2), normalize=False)

    def test_int8_preserves_zero_rows_and_per_output_scale(self):
        from unittest.mock import patch
        try:
            import torch
        except ImportError:
            self.skipTest("torch is available in the local inference environment")
        spec = importlib.util.spec_from_file_location("infer", Path(grids.__file__).with_name("infer.py"))
        infer = importlib.util.module_from_spec(spec)
        with patch.dict("sys.modules", grids=grids):
            spec.loader.exec_module(infer)
        layer = torch.nn.Linear(2, 3, bias=False)
        layer.weight.data.copy_(torch.tensor([[0., 0.], [1., -1.], [0.001, 0.]]))
        norm = torch.nn.LayerNorm(3)
        network = torch.nn.Sequential(torch.nn.Sequential(layer), norm)
        infer.compress_linear_weights(network, "int8")
        packed = network[0][0]
        self.assertEqual(packed.packed.dtype, torch.int8)
        self.assertEqual(packed.packed.tolist(), [[0, 0], [127, -127], [127, 0]])
        self.assertEqual(norm.weight.dtype, torch.float32)
        values = torch.tensor([[2., 1.]])
        torch.testing.assert_close(packed(values.bfloat16()).float(), layer(values), rtol=.01, atol=1e-6)
