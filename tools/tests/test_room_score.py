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

    def test_part_identity_survives_reordering_and_repeated_masks_fail(self):
        track = dict(track="track-1", parts=dict(
            frames=[dict(frame=5, width=2, height=2, nodes=[
                dict(id="a", runs=[0, 1, 3]), dict(id="b", runs=[3, 1])])],
            meshes=[dict(held_frame=5, views=[2, 5, 6], observations=["x", label, "z"])
                    for label in ["a", "b"]]))
        recipe = {"diagnostics": [track]}
        old = self.scorer.part_masks(recipe)
        track["parts"]["meshes"].reverse()
        new = self.scorer.part_masks(recipe)
        key = ("track-1", 5, "a")
        self.assertEqual(old[key][0], "part-track-1-1")
        self.assertEqual(new[key][0], "part-track-1-2")
        self.assertEqual(old[key][2], new[key][2])
        track["parts"]["meshes"].append(track["parts"]["meshes"][0])
        with self.assertRaises(ValueError):
            self.scorer.part_masks(recipe)

    def test_only_shared_sensor_hits_enter_paired_depth_errors(self):
        actual = self.scorer.compare_errors(np.array([.3, np.nan, -.2, .5]), np.array([.1, .2, np.nan, .8]),
                                            np.array([True, True, True, False]))
        self.assertEqual(actual["valid_rays"], 3)
        self.assertEqual(actual["before"]["misses"], 1)
        self.assertEqual(actual["after"]["misses"], 1)
        self.assertEqual(actual["common_before"]["hits"], 1)
        self.assertEqual(actual["common_after"]["median_absolute_error_m"], .1)

    def test_part_rays_use_native_sensor_pixels_inside_resized_mask(self):
        y, x = self.scorer.mask_pixels(2, 2, [1, 1, 2])
        self.assertEqual(len(y), 240 * 320)
        self.assertEqual((y.min(), y.max(), x.min(), x.max()), (0, 239, 320, 639))
        with self.assertRaises(ValueError):
            self.scorer.mask_pixels(2, 2, [1, 1])

    def test_room_occludes_only_closer_hits_on_the_same_ray(self):
        # Both signed errors are measured from the same sensor depth.
        part = np.array([-.1, .2, .4, np.nan, -.3, .7])
        room = np.array([-.2, .3, np.nan, .1, -.1, .7])
        actual = self.scorer.visible_errors(part, room)
        np.testing.assert_allclose(actual, [np.nan, .2, .4, np.nan, -.3, .7])
