import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch


source = Path(__file__).resolve().parents[1] / "semantic-sidecar" / "semantic_sidecar" / "__main__.py"
spec = importlib.util.spec_from_file_location("semantic_tracking", source)
tracking = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tracking)


class SemanticTrackingTests(unittest.TestCase):
    def test_only_eligible_targets_in_score_order_bound_propagation(self):
        detections = [(frame, label, None, None) for frame, label in [
            (3, "chair"), (3, "chair"), (0, "table"), (1, "chair"), (5, "chair"), (8, "chair"),
        ]]
        order = [0, 5, 4, 3, 2, 1]
        assigned = [None] * 5 + [0]
        self.assertEqual(tracking.tracking_targets(0, detections, order, assigned), [4, 3])
        self.assertEqual(tracking.tracking_targets(2, detections, order, assigned), [])

    def test_cache_scales_with_available_host_memory_and_clip_length(self):
        with patch.object(Path, "read_text", return_value="MemAvailable: 16777216 kB"):
            self.assertEqual(tracking.cache_frames(87), 64)
            self.assertEqual(tracking.cache_frames(9), 9)
        with patch.object(Path, "read_text", side_effect=FileNotFoundError):
            self.assertEqual(tracking.cache_frames(120), 18)
