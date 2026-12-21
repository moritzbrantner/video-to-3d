from __future__ import annotations

import copy
import importlib.util
import unittest
from pathlib import Path

MODULE_PATH = Path(__file__).parents[1] / "check_real_video_manifest.py"
spec = importlib.util.spec_from_file_location("check_real_video_manifest", MODULE_PATH)
assert spec and spec.loader
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class RealVideoManifestTests(unittest.TestCase):
    def setUp(self) -> None:
        manifest_path = Path(__file__).parents[2] / "benchmarks" / "real-video-corpus.json"
        self.manifest = module.load_manifest(manifest_path)

    def test_repository_manifest_is_valid(self) -> None:
        self.assertEqual(module.validate_manifest(self.manifest), [])

    def test_scheduled_cases_are_derived_from_manifest(self) -> None:
        self.assertEqual(
            module.scheduled_case_ids(self.manifest),
            ["tanks-temples-ignatius", "tanks-temples-church"],
        )
        manifest = copy.deepcopy(self.manifest)
        manifest["cases"][1]["automation"]["scheduled"] = False
        self.assertEqual(module.scheduled_case_ids(manifest), ["tanks-temples-ignatius"])

    def test_duplicate_case_ids_are_rejected(self) -> None:
        manifest = copy.deepcopy(self.manifest)
        manifest["cases"][1]["id"] = manifest["cases"][0]["id"]
        self.assertTrue(
            any("duplicate case id" in error for error in module.validate_manifest(manifest))
        )

    def test_manual_assets_cannot_be_scheduled(self) -> None:
        manifest = copy.deepcopy(self.manifest)
        manifest["cases"][2]["automation"]["scheduled"] = True
        self.assertTrue(
            any("manual assets cannot be scheduled" in error for error in module.validate_manifest(manifest))
        )

    def test_asset_paths_cannot_escape_data_root(self) -> None:
        manifest = copy.deepcopy(self.manifest)
        manifest["cases"][0]["asset"]["expected_file"] = "../Ignatius.mp4"
        self.assertTrue(
            any("safe relative path" in error for error in module.validate_manifest(manifest))
        )

    def test_sources_must_use_https(self) -> None:
        manifest = copy.deepcopy(self.manifest)
        manifest["cases"][0]["asset"]["source_url"] = "http://example.invalid/video.mp4"
        self.assertTrue(any("source_url must be https" in error for error in module.validate_manifest(manifest)))

    def test_quantitative_cases_require_ground_truth_bundle_contract(self) -> None:
        manifest = copy.deepcopy(self.manifest)
        manifest["cases"][0]["evaluation"]["expected_files"] = ["Ignatius.ply"]
        self.assertTrue(
            any("expected_files" in error for error in module.validate_manifest(manifest))
        )

    def test_quantitative_cases_require_positive_distance_threshold(self) -> None:
        manifest = copy.deepcopy(self.manifest)
        manifest["cases"][0]["evaluation"]["distance_tau"] = 0
        self.assertTrue(
            any("distance_tau must be positive" in error for error in module.validate_manifest(manifest))
        )

    def test_cases_require_known_coverage_and_difficulty(self) -> None:
        manifest = copy.deepcopy(self.manifest)
        manifest["cases"][2]["coverage"] = ["underwater"]
        del manifest["cases"][3]["difficulty"]
        errors = module.validate_manifest(manifest)
        self.assertTrue(any("unknown category 'underwater'" in error for error in errors))
        self.assertTrue(any("difficulty must list" in error for error in errors))

    def test_coverage_report_lists_gaps(self) -> None:
        report = module.coverage_report(self.manifest)
        self.assertEqual(list(report), list(module.COVERAGE_CATEGORIES))
        self.assertIn("wikimedia-trevi-fountain", report["difficult-canary"])
        self.assertEqual(report["vegetation-heavy"], [])

    def test_first_release_subset_is_the_approved_three_videos(self) -> None:
        self.assertEqual(
            module.subset_case_ids(self.manifest, "first-release"),
            ["approved-controlled-room-tum", "approved-handheld-h1", "approved-handheld-h3"],
        )
        with self.assertRaises(KeyError):
            module.subset_case_ids(self.manifest, "missing")

    def test_subsets_cannot_name_unknown_cases(self) -> None:
        manifest = copy.deepcopy(self.manifest)
        manifest["subsets"]["first-release"].append("not-a-case")
        self.assertTrue(
            any("names unknown case 'not-a-case'" in error for error in module.validate_manifest(manifest))
        )

    def test_canaries_cannot_claim_ground_truth(self) -> None:
        manifest = copy.deepcopy(self.manifest)
        manifest["cases"][2]["evaluation"]["ground_truth"] = "laser-scan"
        self.assertTrue(
            any("ground_truth is only allowed on quantitative" in error for error in module.validate_manifest(manifest))
        )


if __name__ == "__main__":
    unittest.main()
