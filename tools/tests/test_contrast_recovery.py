import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock


source = Path(__file__).resolve().parents[1] / "colmap-sparse" / "contrast_recovery.py"
spec = importlib.util.spec_from_file_location("contrast_recovery", source)
recovery = importlib.util.module_from_spec(spec)
spec.loader.exec_module(recovery)


def component(names, tracks=10, error=0.85):
    model = Mock()
    model.compute_mean_reprojection_error.return_value = error
    images = [SimpleNamespace(name=name, image_id=index) for index, name in enumerate(names)]
    return 0, model, 0, images, (images[0], images[1], range(tracks))


class ContrastRecoveryTests(unittest.TestCase):
    def select(self, first, retry, *, features=200, frames=10):
        with TemporaryDirectory() as directory:
            work = Path(directory)
            attempt = Mock(side_effect=[(first, {"mapper": "global"}, 2),
                                        retry if isinstance(retry, Exception) else (retry, {"mapper": "incremental"}, 1)])
            path, (_, diagnostics, _) = recovery.select_registration(
                work, frames, attempt, lambda db: [features] * frames,
            )
            self.assertTrue(path.is_dir())
            return path.relative_to(work).as_posix(), diagnostics, attempt.call_count

    def test_skip_complete_adequate_or_feature_rich_inputs(self):
        for frames, features in [(3, 10), (6, 200), (10, 800)]:
            self.assertEqual(self.select(component("abc"), None, frames=frames, features=features),
                             (".", {"mapper": "global"}, 1))

    def test_reordered_image_ids_and_new_views_select_the_retry_and_its_receipt(self):
        for first, count in [(None, 0), (component("abc"), 3)]:
            self.assertEqual(self.select(first, component("dcab")),
                             ("contrast", {"mapper": "incremental", "contrast_retry": "accepted",
                                           "initial_registered_frames": count}, 2))

    def test_lost_views_or_tracks_or_unreliable_reprojection_retain_original(self):
        for retry in [None, component("abc"), component("abde"), component("abcd", tracks=9),
                      component("abcd", error=2), component("abcd", error=float("nan")), RuntimeError("fail")]:
            status = "failed" if isinstance(retry, Exception) else "declined"
            self.assertEqual(self.select(component("abc"), retry),
                             (".", {"mapper": "global", "contrast_retry": status,
                                    "initial_registered_frames": 3}, 2))

    def test_no_supported_registration_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "overlapping views"):
            self.select(None, None)
