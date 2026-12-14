"""Hard/soft freshness: source revalidation, catalog rebuild and apply gating."""

import copy
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
TESTS = ROOT / "tests"
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))

import scene_plan_fixtures as fx  # noqa: E402
from builder import scene_plan_compiler as compiler  # noqa: E402
from builder import scene_plan_snapshot as contracts  # noqa: E402
from builder import scene_plan_store as store  # noqa: E402
from builder import timing_stems  # noqa: E402


class FreshnessTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        info = fx.make_approved_project(self._tmp.name, fx.basic_song(), duration_seconds=20.0)
        self.project = info["project"]
        self.main_audio = info["main_audio"]
        self.stem = info["stem"]
        fx.update_session(
            self.project,
            timing_stem_settings={"sceneLengthSettings": fx.settings()},
            timeline_markers=[],
            segments=[],
            builder_save_revision=1,
        )
        self.session = fx.read_session(self.project)
        self.snapshot = store.load_planned_source(self.project)
        self.plan = self.compile_plan()

    def compile_plan(self, *, use_beats=False, beats=None, compiler_version=compiler.COMPILER_VERSION):
        settings = fx.settings()
        catalog = compiler.build_legal_catalog(self.snapshot, settings, beats, use_beats=use_beats)
        selection = fx.selection(fx.cut_ids_at_seconds(catalog, [3.2, 5.9, 8.7, 12.2]))
        return compiler.compile_plan(
            self.snapshot,
            settings,
            beats,
            selection,
            compiler_version=compiler_version,
            catalog=catalog,
            plan_id="plan_1760000000000_abcd1234",
            context=store.build_session_context("", self.session),
        )

    def store_beat_cache(self, beats_us, snapshot=None):
        snapshot = snapshot or self.snapshot
        audio = snapshot["audio"]
        return store.save_beat_cache(self.project, {
            "schema_version": 1,
            "audio_sha256": audio["content_sha256"],
            "duration_us": audio["duration_us"],
            "beats_us": list(beats_us),
            "tempo_bpm": 120.0,
            "source": "test",
            "created_at_ms": 1760000000000,
        })

    def field_names(self, evaluation):
        return {change["field"] for change in evaluation["hard_changes"]}


class FreshPlanTests(FreshnessTestCase):
    def test_a_fresh_plan_has_no_hard_or_soft_changes(self):
        evaluation = store.evaluate_freshness(self.project, self.plan)
        self.assertEqual(evaluation["status"], "fresh")
        self.assertEqual(evaluation["hard_changes"], [])
        self.assertEqual(evaluation["soft_changes"], [])
        self.assertRegex(evaluation["source_snapshot_hash"], r"^[0-9a-f]{64}$")
        self.assertRegex(evaluation["catalog_hash"], r"^[0-9a-f]{64}$")

    def test_freshness_evaluation_does_not_mutate_project_sources(self):
        paths = [
            os.path.join(self.project, "project_audio", "timing_stems", "approved_timing.srt"),
            self.main_audio,
            self.stem["file_path"],
        ]
        before = {path: open(path, "rb").read() for path in paths if os.path.isfile(path)}
        store.evaluate_freshness(self.project, self.plan)
        for path, data in before.items():
            self.assertEqual(open(path, "rb").read(), data, path)

    def test_soft_guidance_and_timeline_notes_drift_keep_apply_allowed(self):
        guided = store.evaluate_freshness(self.project, self.plan, guidance="keep the chorus in one shot")
        self.assertEqual(guided["status"], "fresh")
        self.assertEqual([item["field"] for item in guided["soft_changes"]], ["guidance"])
        store.assert_plan_applyable(self.project, self.plan, guidance="keep the chorus in one shot")

        fx.update_session(self.project, timeline_markers=[{"label": "chorus", "start": 4.0, "note": "hold"}])
        noted = store.evaluate_freshness(self.project, self.plan)
        self.assertEqual(noted["status"], "fresh")
        self.assertIn("timeline_notes", [item["field"] for item in noted["soft_changes"]])
        store.assert_plan_applyable(self.project, self.plan)


class HardSourceChangesTests(FreshnessTestCase):
    def test_a_stale_approval_is_a_hard_source_change(self):
        manifest = timing_stems.load_manifest(self.project)
        manifest["approval"]["stale"] = True
        manifest["approval"]["stale_reason"] = "stem changed"
        timing_stems._save_manifest(self.project, manifest)
        evaluation = store.evaluate_freshness(self.project, self.plan)
        self.assertEqual(evaluation["status"], "stale")
        self.assertIn("source", self.field_names(evaluation))

    def test_a_changed_words_file_is_a_hard_source_change(self):
        manifest = timing_stems.load_manifest(self.project)
        words_path = manifest["stems"][0]["timing"]["words_path"]
        with open(words_path, "ab") as handle:
            handle.write(b"\n")
        evaluation = store.evaluate_freshness(self.project, self.plan)
        self.assertEqual(evaluation["status"], "stale")
        self.assertIn("source", self.field_names(evaluation))

    def test_changed_audio_identity_or_duration_is_hard_stale(self):
        fx.write_wav(self.main_audio, 21.0, value=b"\x0b\x00\x0c\x00")
        store.clear_audio_hash_cache()
        evaluation = store.evaluate_freshness(self.project, self.plan)
        self.assertEqual(evaluation["status"], "stale")
        fields = self.field_names(evaluation)
        self.assertIn("audio.content_sha256", fields)
        self.assertIn("audio.duration_us", fields)

    def test_changed_duration_settings_are_hard_stale(self):
        fx.update_session(
            self.project,
            timing_stem_settings={"sceneLengthSettings": {"minSeconds": 2, "targetSeconds": 8, "varianceSeconds": 2}},
        )
        evaluation = store.evaluate_freshness(self.project, self.plan)
        self.assertEqual(evaluation["status"], "stale")
        self.assertIn("settings", self.field_names(evaluation))

    def test_changed_beat_toggle_is_hard_stale(self):
        evaluation = store.evaluate_freshness(self.project, self.plan, use_beats=True)
        self.assertEqual(evaluation["status"], "stale")
        self.assertIn("use_beats", self.field_names(evaluation))

    def test_changed_beat_cache_is_hard_stale(self):
        beats = [3_000_000]
        self.store_beat_cache(beats)
        plan = self.compile_plan(use_beats=True, beats=beats)
        fresh = store.evaluate_freshness(self.project, plan)
        self.assertEqual(fresh["status"], "fresh")
        self.store_beat_cache([3_100_000])
        stale = store.evaluate_freshness(self.project, plan)
        self.assertEqual(stale["status"], "stale")
        fields = self.field_names(stale)
        self.assertIn("beats_sha256", fields)
        self.assertIn("catalog_hash", fields)

    def test_an_srt_only_plan_from_unavailable_analysis_stays_fresh_until_beats_appear(self):
        plan = self.compile_plan(use_beats=True, beats=[])
        self.assertEqual(store.evaluate_freshness(self.project, plan)["status"], "fresh")
        self.store_beat_cache([3_000_000])
        evaluation = store.evaluate_freshness(self.project, plan)
        self.assertEqual(evaluation["status"], "stale")
        self.assertIn("beats_sha256", self.field_names(evaluation))

    def test_a_changed_compiler_version_marks_the_old_plan_stale_when_output_differs(self):
        old = self.compile_plan(compiler_version="scene-plan-compiler/0")
        evaluation = store.evaluate_freshness(self.project, old)
        self.assertEqual(evaluation["status"], "stale")
        fields = self.field_names(evaluation)
        self.assertTrue(fields & {"planning_input_hash", "compiled_output_hash", "plan_hash"} or "compiler_output" in fields)

    def test_a_legacy_intent_bearing_plan_is_rejected_and_cannot_apply(self):
        # Emulate a plan written by scene-plan-compiler/3, which stored intent/rationale.
        legacy = copy.deepcopy(self.plan)
        legacy["compiler_version"] = "scene-plan-compiler/3"
        legacy["planning_input"]["compiler_version"] = "scene-plan-compiler/3"
        legacy["selection"]["scenes"] = [
            {"intent": f"Scene {index + 1}", "rationale": "Legacy narrative."}
            for index in range(len(legacy["selection"]["cut_ids"]) + 1)
        ]
        for scene in legacy["compiled"]["scenes"]:
            scene["intent"] = scene["label"]
            scene["rationale"] = "Legacy narrative."
            scene.pop("label", None)
        with self.assertRaises(contracts.ScenePlanError) as caught:
            compiler.validate_compiled_plan(legacy)
        self.assertIn("narrative", str(caught.exception))
        # Freshness and apply both fail closed rather than reinterpreting the legacy plan.
        with self.assertRaises(contracts.ScenePlanError) as stale:
            store.evaluate_freshness(self.project, legacy)
        self.assertEqual(stale.exception.code, "PLAN_HASH_MISMATCH")
        with self.assertRaises(contracts.ScenePlanError):
            store.assert_plan_applyable(self.project, legacy)

    def test_tampered_approved_srt_is_a_hard_source_change(self):
        manifest = timing_stems.load_manifest(self.project)
        with open(manifest["approval"]["srt_path"], "a", encoding="utf-8") as handle:
            handle.write("\n")
        evaluation = store.evaluate_freshness(self.project, self.plan)
        self.assertEqual(evaluation["status"], "stale")
        self.assertIn("source", self.field_names(evaluation))

    def test_a_stored_plan_marked_stale_cannot_pass_apply(self):
        store.store_plan(self.project, self.plan)
        store.mark_plan_status(self.project, self.plan["plan_id"], "stale")
        stored = store.load_plan(self.project, self.plan["plan_id"])
        with self.assertRaises(contracts.ScenePlanError) as caught:
            store.assert_plan_applyable(self.project, stored)
        self.assertEqual(caught.exception.code, "PLAN_STALE")
        self.assertIn("status", self.field_names(store.evaluate_freshness(self.project, stored)))

    def test_refresh_plan_status_persists_staleness(self):
        store.store_plan(self.project, self.plan)
        fx.update_session(
            self.project,
            timing_stem_settings={"sceneLengthSettings": {"minSeconds": 2, "targetSeconds": 8, "varianceSeconds": 2}},
        )
        evaluation = store.refresh_plan_status(self.project, self.plan["plan_id"])
        self.assertEqual(evaluation["status"], "stale")
        self.assertEqual(store.load_plan(self.project, self.plan["plan_id"])["status"], "stale")


class CatalogRebuildHookTests(FreshnessTestCase):
    def test_a_fresh_plan_rebuilds_the_same_catalog(self):
        rebuilt = store.load_and_rebuild_catalog(self.project, self.plan)
        self.assertEqual(rebuilt["catalog"]["catalog_hash"], self.plan["planning_input"]["catalog_hash"])
        self.assertEqual(rebuilt["source_snapshot"]["audio"]["duration_us"], 20_000_000)

    def test_a_changed_catalog_is_rejected_by_the_apply_hook(self):
        beats = [3_000_000]
        self.store_beat_cache(beats)
        plan = self.compile_plan(use_beats=True, beats=beats)
        self.assertEqual(store.load_and_rebuild_catalog(self.project, plan)["beats_us"], beats)
        self.store_beat_cache([3_100_000])
        with self.assertRaises(contracts.ScenePlanError) as caught:
            store.load_and_rebuild_catalog(self.project, plan)
        self.assertEqual(caught.exception.code, "PLAN_STALE")
        self.assertEqual(caught.exception.details["field"], "catalog_hash")

    def test_missing_beat_inputs_raise_a_stale_catalog_error(self):
        beats = [3_000_000]
        self.store_beat_cache(beats)
        plan = self.compile_plan(use_beats=True, beats=beats)
        store.clear_beat_cache(self.project)
        with self.assertRaises(contracts.ScenePlanError) as caught:
            store.load_and_rebuild_catalog(self.project, plan, analyze_beats=False)
        self.assertEqual(caught.exception.code, "PLAN_STALE")
        self.assertEqual(caught.exception.details["field"], "beats")


if __name__ == "__main__":
    unittest.main()
