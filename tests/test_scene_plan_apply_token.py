"""Apply-token store: expiry, one-time use, fingerprints, revisions and rollback."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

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

NOW = 1760000000000
NONCE = "a" * 32


class ApplyTokenTestCase(unittest.TestCase):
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
        catalog = compiler.build_legal_catalog(self.snapshot, fx.settings(), None, use_beats=False)
        selection = fx.selection(fx.cut_ids_at_seconds(catalog, [3.2, 5.9, 8.7, 12.2]))
        self.plan = compiler.compile_plan(
            self.snapshot,
            fx.settings(),
            None,
            selection,
            catalog=catalog,
            plan_id="plan_1760000000000_abcd1234",
            context=store.build_session_context("", self.session),
        )
        store.store_plan(self.project, self.plan)

    def create_token(self, nonce=NONCE, **overrides):
        values = {
            "base_save_revision": 1,
            "expected_save_revision": 1,
            "confirm": True,
            "now_ms": NOW,
            "nonce": nonce,
        }
        values.update(overrides)
        return store.create_apply_token(self.project, self.plan, **values)

    def apply(self, revision=2):
        return fx.apply_plan_to_session(self.project, self.plan, revision=revision)


class TokenCreationTests(ApplyTokenTestCase):
    def test_token_has_the_expected_fields_and_expiry(self):
        token = self.create_token()
        self.assertEqual(token["apply_token"], NONCE)
        self.assertEqual(token["expires_at_ms"], NOW + store.APPLY_TOKEN_TTL_SECONDS * 1000)
        path = os.path.join(store._tokens_folder(self.project), f"{NONCE}.json")
        self.assertTrue(os.path.isfile(path))
        with open(path, "r", encoding="utf-8") as handle:
            entry = json.load(handle)
        self.assertEqual(entry["plan_id"], self.plan["plan_id"])
        self.assertEqual(entry["plan_hash"], self.plan["hashes"]["plan_hash"])
        self.assertEqual(entry["base_save_revision"], 1)
        self.assertEqual(entry["expires_at_ms"], NOW + 300_000)
        self.assertRegex(entry["scene_fingerprint"], r"^[0-9a-f]{64}$")

    def test_no_token_without_confirmation_or_replacement_acknowledgement(self):
        with self.assertRaises(contracts.ScenePlanError) as caught:
            self.create_token(confirm=False)
        self.assertEqual(caught.exception.code, "APPLY_CONFIRMATION_REQUIRED")
        self.assertFalse(os.path.isfile(os.path.join(store._tokens_folder(self.project), f"{NONCE}.json")))

        fx.update_session(self.project, segments=[{"id": "seg_old", "start": 0, "end": 1}])
        with self.assertRaises(contracts.ScenePlanError) as caught:
            self.create_token(nonce="b" * 32, confirm=True, acknowledge_replace=False)
        self.assertEqual(caught.exception.code, "APPLY_CONFIRMATION_REQUIRED")
        created = self.create_token(nonce="c" * 32, confirm=True, acknowledge_replace=True)
        self.assertEqual(created["plan_id"], self.plan["plan_id"])

    def test_no_token_for_a_stale_plan(self):
        store.mark_plan_status(self.project, self.plan["plan_id"], "stale")
        stored = store.load_plan(self.project, self.plan["plan_id"])
        with self.assertRaises(contracts.ScenePlanError) as caught:
            store.create_apply_token(
                self.project,
                stored,
                base_save_revision=1,
                expected_save_revision=1,
                confirm=True,
                now_ms=NOW,
                nonce=NONCE,
            )
        self.assertEqual(caught.exception.code, "PLAN_STALE")

    def test_no_token_when_expected_hashes_do_not_match(self):
        for key in ("source_snapshot_hash", "planning_input_hash"):
            with self.assertRaises(contracts.ScenePlanError) as caught:
                self.create_token(**{f"expected_{key}": "0" * 64})
            self.assertEqual(caught.exception.code, "PLAN_STALE")
        self.assertFalse(os.path.isfile(os.path.join(store._tokens_folder(self.project), f"{NONCE}.json")))

    def test_no_token_when_the_saved_revision_does_not_match(self):
        with self.assertRaises(contracts.ScenePlanError) as caught:
            self.create_token(expected_save_revision=2)
        self.assertEqual(caught.exception.code, "SESSION_NOT_SAVED")
        with self.assertRaises(contracts.ScenePlanError) as caught:
            self.create_token(base_save_revision=2)
        self.assertEqual(caught.exception.code, "SESSION_NOT_SAVED")

    def test_no_token_when_the_token_write_fails(self):
        original = store._write_json

        def failing(path, value):
            if os.path.basename(path) == f"{NONCE}.json":
                raise OSError("simulated token write failure")
            return original(path, value)

        with patch.object(store, "_write_json", side_effect=failing):
            with self.assertRaises(OSError):
                self.create_token()
        self.assertFalse(os.path.isfile(os.path.join(store._tokens_folder(self.project), f"{NONCE}.json")))

    def test_malformed_nonce_is_rejected(self):
        with self.assertRaises(contracts.ScenePlanError) as caught:
            store.create_apply_token(
                self.project,
                self.plan,
                base_save_revision=1,
                expected_save_revision=1,
                confirm=True,
                now_ms=NOW,
                nonce="../escape",
            )
        self.assertEqual(caught.exception.code, "APPLY_TOKEN_INVALID")


class TokenValidationTests(ApplyTokenTestCase):
    def test_token_cannot_be_used_before_the_session_advances(self):
        token = self.create_token()
        with self.assertRaises(contracts.ScenePlanError) as caught:
            store.validate_apply_token(self.project, token["apply_token"], now_ms=NOW + 1)
        self.assertEqual(caught.exception.code, "APPLY_TOKEN_INVALID")

    def test_expired_token_is_rejected(self):
        token = self.create_token()
        with self.assertRaises(contracts.ScenePlanError) as caught:
            store.validate_apply_token(
                self.project,
                token["apply_token"],
                now_ms=NOW + store.APPLY_TOKEN_TTL_SECONDS * 1000,
            )
        self.assertEqual(caught.exception.code, "APPLY_TOKEN_INVALID")

    def test_missing_token_is_rejected(self):
        with self.assertRaises(contracts.ScenePlanError) as caught:
            store.validate_apply_token(self.project, "d" * 32, now_ms=NOW)
        self.assertEqual(caught.exception.code, "APPLY_TOKEN_INVALID")

    def test_plan_hash_mismatch_is_rejected(self):
        token = self.create_token()
        self.apply()
        with self.assertRaises(contracts.ScenePlanError) as caught:
            store.validate_apply_token(
                self.project,
                token["apply_token"],
                plan_hash="0" * 64,
                now_ms=NOW + 1,
            )
        self.assertEqual(caught.exception.code, "APPLY_TOKEN_INVALID")

    def test_changed_plan_file_after_token_is_rejected(self):
        token = self.create_token()
        self.apply()
        path = store._plan_file_path(self.project, self.plan["plan_id"])
        with open(path, "r", encoding="utf-8") as handle:
            plan = json.load(handle)
        plan["hashes"]["plan_hash"] = "0" * 64
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(plan, handle)
        with self.assertRaises(contracts.ScenePlanError):
            store.validate_apply_token(self.project, token["apply_token"], now_ms=NOW + 1)

    def test_token_scene_fingerprint_must_match_the_stored_plan(self):
        token = self.create_token()
        self.apply()
        path = os.path.join(store._tokens_folder(self.project), f"{NONCE}.json")
        with open(path, "r", encoding="utf-8") as handle:
            entry = json.load(handle)
        entry["scene_fingerprint"] = "0" * 64
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(entry, handle)
        with self.assertRaises(contracts.ScenePlanError) as caught:
            store.validate_apply_token(self.project, token["apply_token"], now_ms=NOW + 1)
        self.assertEqual(caught.exception.code, "APPLY_TOKEN_INVALID")
        self.assertEqual(caught.exception.details["field"], "scene_fingerprint")

    def test_expected_save_revision_and_scene_count_mismatches_are_rejected(self):
        token = self.create_token()
        self.apply(revision=2)
        with self.assertRaises(contracts.ScenePlanError) as caught:
            store.validate_apply_token(
                self.project,
                token["apply_token"],
                expected_save_revision=3,
                now_ms=NOW + 1,
            )
        self.assertEqual(caught.exception.code, "SESSION_NOT_SAVED")
        with self.assertRaises(contracts.ScenePlanError) as caught:
            store.validate_apply_token(
                self.project,
                token["apply_token"],
                expected_scene_count=99,
                now_ms=NOW + 1,
            )
        self.assertEqual(caught.exception.code, "APPLY_TOKEN_INVALID")
        self.assertEqual(caught.exception.details["field"], "expected_scene_count")

    def test_scene_fingerprint_mismatch_is_rejected_and_leaves_the_token_for_rollback(self):
        token = self.create_token()
        self.apply(revision=2)
        session = fx.read_session(self.project)
        session["segments"][0]["start"] = round(float(session["segments"][0]["start"]) + 0.001, 6)
        fx.update_session(self.project, segments=session["segments"])
        with self.assertRaises(contracts.ScenePlanError) as caught:
            store.validate_apply_token(self.project, token["apply_token"], now_ms=NOW + 1)
        self.assertEqual(caught.exception.code, "APPLY_TOKEN_INVALID")
        self.assertEqual(caught.exception.details["field"], "scene_fingerprint")
        self.assertTrue(os.path.isfile(os.path.join(store._tokens_folder(self.project), f"{NONCE}.json")))

        # Restoring the saved scene makes the same token valid again (the failed commit did not consume it).
        self.apply(revision=3)
        result = store.validate_apply_token(
            self.project,
            token["apply_token"],
            expected_scene_count=len(self.plan["compiled"]["scenes"]),
            expected_save_revision=3,
            now_ms=NOW + 2,
        )
        self.assertEqual(result["scene_count"], len(self.plan["compiled"]["scenes"]))
        self.assertFalse(result.get("consumed"))

    def test_a_token_is_single_use(self):
        token = self.create_token()
        self.apply(revision=2)
        result = store.consume_apply_token(
            self.project,
            token["apply_token"],
            expected_scene_count=len(self.plan["compiled"]["scenes"]),
            expected_save_revision=2,
            now_ms=NOW + 1,
        )
        self.assertTrue(result["consumed"])
        with self.assertRaises(contracts.ScenePlanError) as caught:
            store.validate_apply_token(self.project, token["apply_token"], now_ms=NOW + 2)
        self.assertEqual(caught.exception.code, "APPLY_TOKEN_INVALID")

    def test_expired_tokens_can_be_cleaned_up(self):
        self.create_token(nonce="e" * 32)
        self.create_token(nonce="f" * 32, now_ms=NOW + 1000)
        removed = store.cleanup_apply_tokens(
            self.project,
            now_ms=NOW + store.APPLY_TOKEN_TTL_SECONDS * 1000 + 1000,
        )
        self.assertEqual(removed, 2)
        self.assertEqual(os.listdir(store._tokens_folder(self.project)), [])

    def test_scene_fingerprint_matches_the_applied_session(self):
        self.apply(revision=2)
        session = fx.read_session(self.project)
        self.assertEqual(
            store.scene_fingerprint_from_session(session),
            store.scene_fingerprint_from_plan(self.plan),
        )


class TokenSourceImmutabilityTests(ApplyTokenTestCase):
    def test_token_creation_and_validation_do_not_mutate_sources(self):
        paths = [
            self.main_audio,
            self.stem["file_path"],
            os.path.join(self.project, "project_audio", "timing_stems", "approved_timing.srt"),
        ]
        before = {path: open(path, "rb").read() for path in paths if os.path.isfile(path)}
        token = self.create_token()
        self.apply(revision=2)
        store.validate_apply_token(self.project, token["apply_token"], now_ms=NOW + 1)
        for path, data in before.items():
            self.assertEqual(open(path, "rb").read(), data, path)


if __name__ == "__main__":
    unittest.main()
