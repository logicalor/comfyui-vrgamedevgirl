"""Pure metric and go/no-go tests for the Audio Affect evaluation harness.

No model, audio, network or project data. Metrics are checked against hand-computed values, and every
insufficient-data path must say so instead of returning a fabricated pass.
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from builder import audio_affect_eval as ev  # noqa: E402


class SpearmanTests(unittest.TestCase):
    def test_perfect_and_inverse(self):
        self.assertEqual(ev.spearman_rho([1, 2, 3, 4], [10, 20, 30, 40])["value"], 1.0)
        self.assertEqual(ev.spearman_rho([1, 2, 3, 4], [40, 30, 20, 10])["value"], -1.0)

    def test_tied_ranks(self):
        result = ev.spearman_rho([1, 2, 2, 3], [1, 2, 2, 3])
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["value"], 1.0)

    def test_insufficient_data(self):
        two = ev.spearman_rho([1, 2], [1, 2])
        self.assertEqual(two["status"], "insufficient_data")
        constant = ev.spearman_rho([1, 1, 1, 1], [1, 2, 3, 4])
        self.assertEqual(constant["status"], "insufficient_data")
        mismatch = ev.spearman_rho([1, 2, 3], [1, 2])
        self.assertEqual(mismatch["status"], "insufficient_data")

    def test_nan_is_ignored_but_not_scored(self):
        result = ev.spearman_rho([1, float("nan"), 3, 4], [1, 2, 3, 4])
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["n"], 3)


class NativeMaeTests(unittest.TestCase):
    def test_known_value(self):
        self.assertEqual(ev.native_mae([1, 2, 3], [2, 2, 4])["value"], round(2 / 3, 6))

    def test_out_of_scale_and_empty(self):
        self.assertEqual(ev.native_mae([0.5], [5])["status"], "insufficient_data")
        self.assertEqual(ev.native_mae([], [])["status"], "insufficient_data")


class MacroF1Tests(unittest.TestCase):
    def test_known_value_and_insufficient_rate(self):
        result = ev.macro_f1(
            ["rising", "falling", "stable", "insufficient_context"],
            ["rising", "stable", "stable", "rising"],
        )
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["insufficient_count"], 1)
        self.assertEqual(result["insufficient_rate"], 0.25)
        # present classes: rising 1.0, falling 0.0, stable 0.666667
        self.assertAlmostEqual(result["value"], (1.0 + 0.0 + 2 / 3) / 3, places=6)

    def test_all_insufficient_is_not_a_score(self):
        result = ev.macro_f1(["insufficient_context"], ["rising"])
        self.assertEqual(result["status"], "insufficient_data")
        self.assertEqual(result["insufficient_rate"], 1.0)

    def test_unknown_truth_label_is_rejected(self):
        self.assertEqual(ev.macro_f1(["angry"], ["rising"])["status"], "insufficient_data")

    def test_abstaining_prediction_counts_as_miss(self):
        result = ev.macro_f1(["rising"], ["insufficient_context"])
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["value"], 0.0)


class BootstrapTests(unittest.TestCase):
    def clusters(self):
        return {
            "track-a": [1, 2, 3, 4],
            "track-b": [2, 3, 4, 5],
            "track-c": [1, 3, 5, 7],
        }

    def test_deterministic_and_bracketed(self):
        statistic = lambda items: sum(items) / len(items)  # noqa: E731
        first = ev.track_cluster_bootstrap(self.clusters(), statistic, n_boot=300, seed=7)
        second = ev.track_cluster_bootstrap(self.clusters(), statistic, n_boot=300, seed=7)
        self.assertEqual(first, second)
        self.assertEqual(first["status"], "ok")
        self.assertAlmostEqual(first["value"], 40 / 12, places=6)
        self.assertLessEqual(first["ci_low"], first["value"])
        self.assertGreaterEqual(first["ci_high"], first["value"])
        self.assertEqual(first["n_tracks"], 3)

    def test_single_track_is_insufficient(self):
        result = ev.track_cluster_bootstrap({"one": [1, 2, 3]}, lambda items: 1.0, n_boot=200)
        self.assertEqual(result["status"], "insufficient_data")
        self.assertIn("two tracks", result["reason"].lower())

    def test_undefined_statistic_is_insufficient(self):
        result = ev.track_cluster_bootstrap(self.clusters(), lambda items: None, n_boot=200)
        self.assertEqual(result["status"], "insufficient_data")

    def test_too_few_resamples(self):
        result = ev.track_cluster_bootstrap(self.clusters(), lambda items: 1.0, n_boot=50)
        self.assertEqual(result["status"], "insufficient_data")


class KrippendorffTests(unittest.TestCase):
    def test_perfect_interval_agreement(self):
        self.assertEqual(ev.krippendorff_alpha([[1, 1], [2, 2], [3, 3]])["value"], 1.0)

    def test_interval_disagreement_is_below_one(self):
        result = ev.krippendorff_alpha([[1, 1], [2, 3], [3, 3], [4, 4]])
        self.assertEqual(result["status"], "ok")
        self.assertLess(result["value"], 1.0)

    def test_nominal_agreement(self):
        self.assertEqual(ev.krippendorff_alpha([["a", "a"], ["b", "b"]], level="nominal")["value"], 1.0)

    def test_insufficient_and_undefined(self):
        one_item = ev.krippendorff_alpha([[1, 1]])
        self.assertEqual(one_item["status"], "insufficient_data")
        identical = ev.krippendorff_alpha([[2, 2], [2, 2], [2, 2]])
        self.assertEqual(identical["status"], "insufficient_data")
        self.assertIn("undefined", identical["reason"].lower())

    def test_interval_requires_numbers(self):
        self.assertEqual(ev.krippendorff_alpha([["a", "b"], ["b", "a"]])["status"], "insufficient_data")


class EntropyTests(unittest.TestCase):
    def test_uniform_is_one_and_skewed_is_lower(self):
        uniform = ev.normalized_entropy(["a", "a", "b", "b"])
        skewed = ev.normalized_entropy(["a", "a", "a", "b"])
        self.assertEqual(uniform["value"], 1.0)
        self.assertLess(skewed["value"], 1.0)

    def test_single_category_is_zero(self):
        result = ev.normalized_entropy(["calm", "calm", "calm"])
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["value"], 0.0)

    def test_empty_is_insufficient(self):
        self.assertEqual(ev.normalized_entropy([])["status"], "insufficient_data")
        self.assertEqual(ev.normalized_entropy(["", " "])["status"], "insufficient_data")

    def test_pooled_categories_are_used(self):
        result = ev.normalized_entropy(["a", "b"], categories=["a", "b", "c", "d"])
        # H = ln 2 over a four-category pool: normalized = ln 2 / ln 4 = 0.5
        self.assertAlmostEqual(result["value"], 0.5, places=6)
        self.assertEqual(result["categories"], 4)

    def test_reduction_detects_more_than_five_percent(self):
        reduction = ev.mood_entropy_reduction(
            ["a", "a", "b", "b", "c", "c", "d", "d"],
            ["a", "a", "a", "a", "b", "b", "b", "b"],
            categories=["a", "b", "c", "d"],
        )
        self.assertEqual(reduction["status"], "ok")
        self.assertAlmostEqual(reduction["value"], 0.5, places=6)

    def test_equal_arms_have_zero_reduction(self):
        reduction = ev.mood_entropy_reduction(["a", "b"], ["a", "b"])
        self.assertEqual(reduction["value"], 0.0)

    def test_different_label_pools_can_increase_diversity(self):
        result = ev.mood_entropy_reduction(["a", "a"], ["a", "b"], categories=["a", "b"])
        self.assertLess(result["value"], 0.0)

    def test_empty_arm_is_insufficient(self):
        self.assertEqual(ev.mood_entropy_reduction([], ["a"])["status"], "insufficient_data")


class ContradictionAndUsabilityTests(unittest.TestCase):
    def test_contradiction_rate(self):
        result = ev.contradiction_rate([
            {"unit_id": "u1", "contradiction": False},
            {"unit_id": "u2", "contradiction": True, "reason": "lyrics state calm", "adjudicated": True},
            {"unit_id": "u3", "contradiction": False, "adjudicated": False},
        ])
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["value"], 0.5)
        self.assertEqual(result["adjudicated"], 2)

    def test_missing_reason_is_insufficient(self):
        result = ev.contradiction_rate([{"unit_id": "u1", "contradiction": True}])
        self.assertEqual(result["status"], "insufficient_data")
        self.assertEqual(result["missing_reasons"], ["u1"])

    def test_zero_adjudicated_is_insufficient(self):
        result = ev.contradiction_rate([{"unit_id": "u1", "contradiction": False, "adjudicated": False}])
        self.assertEqual(result["status"], "insufficient_data")

    def test_unattributed_contradiction_does_not_count(self):
        result = ev.contradiction_rate([
            {"unit_id": "u1", "contradiction": True, "attributed_to_affect": False,
             "reason": "story text contradicts itself"},
        ])
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["value"], 0.0)

    def test_usable_rate(self):
        self.assertEqual(ev.usable_suggestion_rate([True, False, True, True])["value"], 0.75)
        self.assertEqual(ev.usable_suggestion_rate([])["status"], "insufficient_data")
        self.assertEqual(ev.usable_suggestion_rate(["yes"])["status"], "insufficient_data")


class SceneRowsTests(unittest.TestCase):
    def rows(self):
        return [
            {"track_id": "t1", "valence": {"model": 1, "truth": 1},
             "arousal": {"model": 2, "truth": 2, "rms_baseline": 2},
             "trend": {"model": "rising", "truth": "rising", "rms_baseline": "rising"}},
            {"track_id": "t2", "valence": {"model": 2, "truth": 3},
             "arousal": {"model": 4, "truth": 3, "rms_baseline": 3},
             "trend": {"model": "falling", "truth": "stable", "rms_baseline": "stable"}},
            {"track_id": "t3", "valence": {"model": 3, "truth": 2},
             "arousal": {"model": 6, "truth": 5, "rms_baseline": 4},
             "trend": {"model": "stable", "truth": "rising", "rms_baseline": "stable"}},
        ]

    def test_scene_metrics_and_bootstrap(self):
        result = ev.evaluate_scene_rows(self.rows(), n_boot=200, seed=3)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["n_tracks"], 3)
        self.assertEqual(result["valence"]["spearman"]["status"], "ok")
        self.assertEqual(result["arousal"]["spearman"]["status"], "ok")
        self.assertEqual(result["arousal"]["bootstrap"]["n_tracks"], 3)
        self.assertEqual(result["trend"]["macro_f1"]["status"], "ok")
        self.assertEqual(result["trend"]["rms_baseline_macro_f1"]["status"], "ok")

    def test_missing_track_id_is_insufficient(self):
        result = ev.evaluate_scene_rows([{"valence": {"model": 1, "truth": 1}}])
        self.assertEqual(result["status"], "insufficient_data")
        self.assertIn("track_id", result["reason"])

    def test_empty_rows_is_insufficient(self):
        self.assertEqual(ev.evaluate_scene_rows([])["status"], "insufficient_data")

    def test_missing_trend_baseline_is_not_scored_as_zero(self):
        rows = [
            {"track_id": "t1", "trend": {"model": "rising", "truth": "rising"}},
            {"track_id": "t2", "trend": {"model": "stable", "truth": "stable"}},
            {"track_id": "t3", "trend": {"model": "falling", "truth": "falling"}},
        ]
        result = ev.evaluate_scene_rows(rows)
        self.assertEqual(result["trend"]["macro_f1"]["status"], "ok")
        self.assertEqual(result["trend"]["rms_baseline_macro_f1"]["status"], "insufficient_data")

    def test_missing_model_predictions_are_not_scored_as_zero(self):
        rows = [
            {"track_id": "t1", "trend": {"truth": "rising"}},
            {"track_id": "t2", "trend": {"truth": "stable"}},
        ]
        result = ev.evaluate_scene_rows(rows)
        self.assertEqual(result["trend"]["macro_f1"]["status"], "insufficient_data")


class EvaluationRecordTests(unittest.TestCase):
    def metrics(self):
        return {
            "arousal_spearman": 0.60,
            "arousal_rms_baseline_spearman": 0.50,
            "trend_macro_f1": 0.70,
            "trend_rms_baseline_macro_f1": 0.60,
            "valence_spearman": 0.40,
            "mood_entropy_reduction": 0.0,
            "usable_suggestion_rate": 0.80,
            "contradiction_rate": 0.05,
            "manual_overrides_pass": True,
            "functional_acceptance_pass": True,
        }

    def test_all_gates_pass(self):
        result = ev.evaluate_go_no_go(self.metrics())
        self.assertEqual(result["verdict"], "go")
        self.assertEqual(result["recommended_scope"], "full")
        self.assertEqual(result["suppressed_outputs"], [])

    def test_valence_failure_ships_intensity_only(self):
        metrics = self.metrics()
        metrics["valence_spearman"] = 0.20
        result = ev.evaluate_go_no_go(metrics)
        self.assertEqual(result["verdict"], "no_go")
        self.assertEqual(result["recommended_scope"], "intensity_only")
        self.assertIn("valence", result["suppressed_outputs"])
        self.assertIn("categorical_mood", result["suppressed_outputs"])

    def test_arousal_improvement_below_ten_percent_fails(self):
        metrics = self.metrics()
        metrics["arousal_spearman"] = 0.54  # 8% over 0.50
        gate = {item["name"]: item for item in ev.evaluate_go_no_go(metrics)["gates"]}[
            "arousal_spearman_improvement"]
        self.assertEqual(gate["status"], "fail")
        self.assertAlmostEqual(gate["value"], 0.08, places=6)

    def test_trend_improvement_below_ten_percent_fails(self):
        metrics = self.metrics()
        metrics["trend_macro_f1"] = 0.65
        gate = {item["name"]: item for item in ev.evaluate_go_no_go(metrics)["gates"]}[
            "trend_macro_f1_improvement"]
        self.assertEqual(gate["status"], "fail")

    def test_mood_entropy_reduction_over_five_percent_fails(self):
        metrics = self.metrics()
        metrics["mood_entropy_reduction"] = 0.051
        gate = {item["name"]: item for item in ev.evaluate_go_no_go(metrics)["gates"]}[
            "mood_entropy_reduction"]
        self.assertEqual(gate["status"], "fail")

    def test_usable_and_contradiction_gates(self):
        metrics = self.metrics()
        metrics["usable_suggestion_rate"] = 0.69
        metrics["contradiction_rate"] = 0.10
        result = ev.evaluate_go_no_go(metrics)
        gates = {item["name"]: item for item in result["gates"]}
        self.assertEqual(gates["usable_suggestion_rate"]["status"], "fail")
        self.assertEqual(gates["contradiction_rate"]["status"], "fail")
        self.assertEqual(result["recommended_scope"], "none")

    def test_manual_override_failure_blocks_go(self):
        metrics = self.metrics()
        metrics["manual_overrides_pass"] = False
        result = ev.evaluate_go_no_go(metrics)
        self.assertEqual(result["verdict"], "no_go")
        self.assertEqual({item["name"]: item for item in result["gates"]}["manual_overrides_pass"]["status"],
                         "fail")

    def test_missing_metrics_are_not_fabricated_passes(self):
        result = ev.evaluate_go_no_go({})
        self.assertEqual(result["verdict"], "not_evaluated")
        self.assertEqual(result["recommended_scope"], "undetermined")
        for gate in result["gates"]:
            self.assertIn(gate["status"], {"insufficient_data", "not_evaluated"})

    def test_non_positive_baseline_is_insufficient(self):
        metrics = self.metrics()
        metrics["arousal_rms_baseline_spearman"] = 0.0
        gate = {item["name"]: item for item in ev.evaluate_go_no_go(metrics)["gates"]}[
            "arousal_spearman_improvement"]
        self.assertEqual(gate["status"], "insufficient_data")

    def test_record_is_versioned_and_dataset_hashed(self):
        dataset = {"version": "eval-set-1", "tracks": ["a", "b"], "labels_sha256": "f" * 64}
        first = ev.assemble_evaluation_record(
            dataset=dataset,
            providers=[{"id": "music2emo", "version": "1.0"}],
            metrics=self.metrics(),
            created_at="2026-12-10T00:00:00Z",
        )
        second = ev.assemble_evaluation_record(
            dataset=dict(dataset),
            providers=[{"id": "music2emo", "version": "1.0"}],
            metrics=self.metrics(),
            created_at="2026-12-10T00:00:00Z",
        )
        self.assertEqual(first["schema_version"], 1)
        self.assertEqual(first["evaluation_version"], "audio-affect-eval-1")
        self.assertEqual(first["dataset_sha256"], second["dataset_sha256"])
        self.assertRegex(first["dataset_sha256"], r"^[0-9a-f]{64}$")
        self.assertEqual(first["gates"]["verdict"], "go")
        self.assertIn("thresholds", first["gates"])

    def test_record_rejects_empty_dataset_or_providers(self):
        with self.assertRaises(ValueError):
            ev.assemble_evaluation_record(dataset={}, providers=[{"id": "x"}], metrics={})
        with self.assertRaises(ValueError):
            ev.assemble_evaluation_record(dataset={"version": "v"}, providers=[], metrics={})

    def test_gates_are_json_serializable(self):
        import json

        record = ev.assemble_evaluation_record(
            dataset={"version": "v"},
            providers=[{"id": "essentia"}],
            metrics=self.metrics(),
            created_at="2026-12-10T00:00:00Z",
        )
        text = json.dumps(record, allow_nan=False)
        self.assertIn("audio-affect-eval-1", text)


if __name__ == "__main__":
    unittest.main()
