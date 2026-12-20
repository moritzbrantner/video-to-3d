"""Equivalent room coordinate systems must preserve the registered cameras."""
import copy
import importlib.util
from pathlib import Path
import unittest

try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipIf(np is None, "requires the scorer's NumPy dependency")
class SharedFrameTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = Path(__file__).resolve().parents[1] / "colmap-dense" / "score_room.py"
        spec = importlib.util.spec_from_file_location("score_room", source)
        cls.scorer = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.scorer)

    def setUp(self):
        self.before = {
            "transform": dict(rotation=np.eye(3), origin=[0, 0, 0], scale=1),
            "cameras": [dict(id=3, position=[2, 1, 0], forward=[0, 1, 0])],
        }
        self.after = {
            "transform": dict(rotation=[[0, -1, 0], [1, 0, 0], [0, 0, 1]], origin=[1, 0, 0], scale=2),
            "cameras": [dict(id=3, position=[-2, 2, 0], forward=[-1, 0, 0])],
        }

    def test_map_geometry_to_original_frame_without_fitting_new_poses(self):
        self.assertIsNone(self.scorer.shared_frame(self.before, self.before))
        transform = self.scorer.shared_frame(self.before, self.after)
        np.testing.assert_allclose(transform @ [4, 6, 8, 1], [4, -2, 4, 1])
        reverse = self.scorer.shared_frame(self.after, self.before)
        np.testing.assert_allclose(reverse @ transform, np.eye(4))

    def test_reject_changed_camera_and_invalid_coordinate_frames(self):
        for field, value in (("id", 1), ("position", [-2, 2.001, 0]), ("forward", [1, 0, 0])):
            changed = copy.deepcopy(self.after)
            changed["cameras"][0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.scorer.shared_frame(self.before, changed)
        for field, value in (("scale", 0), ("rotation", np.diag([1, 1, -1])),
                             ("rotation", np.diag([2, 1, 1]))):
            changed = copy.deepcopy(self.after)
            changed["transform"][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.scorer.shared_frame(self.before, changed)
