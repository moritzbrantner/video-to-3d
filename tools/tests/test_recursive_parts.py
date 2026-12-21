"""Exercise the crop provider without a model download or GPU."""
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

try:
    import numpy as np
    import PIL
except ImportError:
    np = None


@unittest.skipIf(np is None, "needs the semantic sidecar's image dependencies")
class RecursiveParts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        base = Path(__file__).resolve().parents[1] / "semantic-sidecar"
        with patch.object(sys, "path", [str(base), *sys.path]):
            from semantic_sidecar import parts
            from semantic_sidecar import score_parts, track_parts
            cls.tracking = track_parts
        cls.score_parts = score_parts
        cls.parts = parts

    def test_video_seeds_belong_to_the_track_and_do_not_cross_the_check(self):
        task = dict(reason="requested", target="c", seeds=["b", "a"], frames=[8, 6, 4])
        mesh = dict(temporal=task, views=[2, 4, 6, 8], observations=["h", "a", "b", "c"], held_frame=2)
        frames = [dict(frame=i, width=3, height=2, nodes=[dict(id=key, runs=[1, 2, 3])])
                  for i, key in zip(mesh["views"], mesh["observations"], strict=True)]
        layout = dict(diagnostics=[dict(parts=dict(frames=frames, meshes=[mesh]))])
        [(job, seeds)] = self.tracking.jobs(layout)
        self.assertEqual(job, task)
        self.assertEqual([int(mask.sum()) for mask in seeds], [2, 2])
        for held in [4, 5, 6, 8]:
            mesh["held_frame"] = held
            with self.assertRaises(ValueError):
                list(self.tracking.jobs(layout))
        mesh["held_frame"] = 2
        task["seeds"].reverse()
        with self.assertRaises(ValueError):
            list(self.tracking.jobs(layout))

    def test_recursion_recrops_original_pixels_and_lifts_masks_to_frame(self):
        for transpose in (False, True):
            rgb = np.arange(120*140*3, dtype=np.uint8).reshape((120, 140, 3))
            root = np.zeros(rgb.shape[:2], dtype=bool)
            root[12:102, 20:130] = True
            root[12:30, 20:32] = False
            if transpose:
                root, rgb = root.T, rgb.transpose(1, 0, 2)
            seen = []

            def segment(crop, mask):
                seen.append(crop.copy())
                child = np.zeros_like(mask)
                child[8:-8, 10:-10] = True
                # High overlap siblings collapse to one mask per region.
                yield .8, child
                yield .9, child
                yield .99, mask

            nodes = self.parts.subdivide(rgb, root, segment, 3)
            self.assertEqual([n["parent"] for n in nodes], [None, 0, 1])
            current = root
            for crop, node in zip(seen, nodes, strict=True):
                region = self.parts.bounds(current)
                np.testing.assert_array_equal(crop, rgb[region])
                next_mask = np.zeros_like(current)
                next_mask[region][8:-8, 10:-10] = current[region][8:-8, 10:-10]
                actual = self.parts.decode(dict(node, height=root.shape[0], width=root.shape[1]))
                np.testing.assert_array_equal(actual, next_mask)
                self.assertEqual(node["confidence"], .9)
                current = next_mask

    def test_contrast_pass_recovers_only_additional_masks_and_preserves_input(self):
        for shape in ((80, 120), (120, 80)):
            rgb = np.zeros((*shape, 3), dtype=np.uint8)
            root = np.ones(shape, dtype=bool)
            rgb[:40] = 45
            rgb[40:] = 58
            original = rgb.copy()
            first = np.zeros(shape, dtype=bool)
            first[10:30, 8:32] = True
            second = np.zeros_like(first)
            second[46:70, 25:64] = True

            def segment(crop, mask):
                if np.ptp(crop) > 20:
                    yield .99, first
                    yield .90, second
                else:
                    yield .8, first

            nodes = self.parts.subdivide(rgb, root, segment, 1)
            np.testing.assert_array_equal(rgb, original)
            self.assertEqual(len(nodes), 2)
            self.assertNotIn("contrast", nodes[0])
            self.assertEqual(nodes[0]["confidence"], .8)
            self.assertTrue(nodes[1]["contrast"])
            self.assertIsNone(nodes[1]["parent"])
            np.testing.assert_array_equal(
                self.parts.decode(dict(nodes[1], height=shape[0], width=shape[1])), second)
            self.assertIsNone(self.parts.contrast_crop(np.zeros_like(rgb), root))
            rgb[:40] = 255
            self.assertIsNone(self.parts.contrast_crop(rgb, root))

    def test_busy_first_crop_leaves_capacity_for_smaller_regions(self):
        root = np.ones((240, 240), dtype=bool)
        rgb = np.zeros((*root.shape, 3), dtype=np.uint8)
        sizes = []

        def segment(crop, mask):
            sizes.append(crop.shape[0])
            if mask.shape == root.shape:
                for x in range(0, 240, 30):
                    for y in range(0, 240, 30):
                        tile = np.zeros_like(mask)
                        tile[y:y+30, x:x+30] = True
                        yield .95, tile
            else:
                tile = np.zeros_like(mask)
                tile[2:-3, 2:-3] = True
                yield .95, tile

        nodes = self.parts.subdivide(rgb, root, segment, 3)
        self.assertEqual(sum(n["parent"] is None for n in nodes), 48)
        self.assertLessEqual(len(nodes), 80)
        self.assertEqual(len(sizes), 6)
        self.assertIn(25, sizes)
        self.assertTrue(any(n["parent"] is not None and nodes[n["parent"]]["parent"] is not None
                            for n in nodes))

    def test_empty_masks_leaks_and_budget(self):
        rgb = np.zeros((80, 80, 3), dtype=np.uint8)
        mask = np.ones((80, 80), dtype=bool)
        mask[:, 15:45] = False
        leak = np.zeros_like(mask)
        leak[:, 15:50] = True
        self.assertEqual(self.parts.subdivide(rgb, mask, lambda *_: [(.9, leak)], 2), [])
        self.assertEqual(self.parts.subdivide(rgb, mask, lambda *_: [], 2), [])
        self.assertEqual(self.parts.subdivide(rgb, mask, lambda *_: [(.9, mask)], 2, budget=0), [])
        with self.assertRaises(ValueError):
            self.parts.decode(dict(width=2, height=2, counts=[0, 200]))
        points = self.parts.prompts(rgb, mask).astype(int)
        self.assertTrue(mask[points[:, 1], points[:, 0]].all())

    def test_stereo_correspondence_excludes_occluded_and_unmeasured_pixels(self):
        left = [dict(counts=[2, 2, 4], parent=0)]
        right = [dict(counts=[1, 2, 5], parent=0), dict(counts=[5, 1, 2], parent=None)]
        disp = np.ones((2, 4))
        disp[1, 3] = np.nan
        check = self.score_parts.agreement(left, right, disp)
        self.assertEqual(check["valid_pixels"], 5)
        self.assertEqual(check["matches"], [dict(left=0, right=0, iou=1., both_nested=True)])
        self.assertEqual(self.score_parts.agreement([], right, disp)["matches"], [])
        report = self.score_parts.compare([left, right], disp)
        self.assertEqual(report["initial"]["matches"], [])
        self.assertEqual(report["score"], check)

    def test_pixel_receipts_are_checked_before_recropping(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            raw = bytes(range(24))
            (folder/'image').write_bytes(raw)
            frame = dict(pixels='image', width=3, height=2, content_hash='sha256:' + hashlib.sha256(raw).hexdigest())
            self.assertEqual(self.parts.read_frame(folder, frame).shape, (2, 3, 3))
            (folder/'image').write_bytes(raw[::-1])
            with self.assertRaises(ValueError):
                self.parts.read_frame(folder, frame)
            with self.assertRaises(ValueError):
                self.parts.read_frame(folder, dict(frame, pixels='../image'))
