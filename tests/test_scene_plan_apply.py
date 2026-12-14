"""Authoritative apply-commit: token/fingerprint/catalog guards, SRT presentation and rollback.

Synthetic only: no ComfyUI, LLM, browser, render or real project mutation beyond a temporary fixture
project. The compiled scene SRT is the one authoritative write; every protected source stays byte-identical.
"""

import os
import sys
import tempfile
import threading
import types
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
from builder import scene_plan_routes as routes  # noqa: E402
from builder import scene_plan_snapshot as contracts  # noqa: E402
from builder import scene_plan_store as store  # noqa: E402
from builder import timing_stems  # noqa: E402

_STUBBED_FOLDER_PATHS = False


def setUpModule():
    """builder.audio imports ComfyUI's folder_paths; the commit path needs only the SRT writer."""
    global _STUBBED_FOLDER_PATHS
    if "folder_paths" not in sys.modules:
        sys.modules["folder_paths"] = types.SimpleNamespace(
            get_output_directory=lambda: tempfile.gettempdir(),
            get_input_directory=lambda: tempfile.gettempdir(),
            get_temp_directory=lambda: tempfile.gettempdir(),
        )
        _STUBBED_FOLDER_PATHS = True


def tearDownModule():
    if _STUBBED_FOLDER_PATHS:
        sys.modules.pop("folder_paths", None)


class ApplyCommitTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        info = fx.make_approved_project(self._tmp.name, fx.basic_song(), duration_seconds=20.0)
        self.project = info["project"]
        self.main_audio = info["main_audio"]
        self.stem = info["stem"]
        self.approval = info["approval"]
        fx.update_session(
            self.project,
            timing_stem_settings={"sceneLengthSettings": fx.settings()},
            timeline_markers=[],
            segments=[],
            builder_save_revision=1,
        )
        snapshot = store.load_planned_source(self.project)
        catalog = compiler.build_legal_catalog(snapshot, fx.settings(), None, use_beats=False)
        selection = fx.selection(fx.cut_ids_at_seconds(catalog, [3.2, 5.9, 8.7, 12.2]))
        self.plan = compiler.compile_plan(
            snapshot,
            fx.settings(),
            None,
            selection,
            catalog=catalog,
            plan_id="plan_1760000000000_applycmt",
            context=store.build_session_context("", fx.read_session(self.project)),
        )
        store.store_plan(self.project, self.plan)
        self.srt_path = os.path.join(self.project, "builder_segments.srt")

    def create_token(self, **overrides):
        values = {
            "base_save_revision": 1,
            "expected_save_revision": 1,
            "confirm": True,
            "nonce": "c" * 32,
        }
        values.update(overrides)
        return store.create_apply_token(self.project, self.plan, **values)

    def save_compiled_scenes(self, revision=2):
        return fx.apply_plan_to_session(self.project, self.plan, revision=revision)

    def commit_payload(self, token, **overrides):
        values = {
            "project_folder": self.project,
            "plan_id": self.plan["plan_id"],
            "plan_hash": self.plan["hashes"]["plan_hash"],
            "apply_token": token,
            "expected_save_revision": store.session_save_revision(store.read_builder_session(self.project)),
            "scene_count": len(self.plan["compiled"]["scenes"]),
        }
        values.update(overrides)
        return values

    def protected_bytes(self):
        paths = [
            self.approval["srt_path"],
            self.approval["word_snapshot_path"],
            self.stem["file_path"],
            self.main_audio,
        ]
        return {path: open(path, "rb").read() for path in paths if os.path.isfile(path)}

    def token_path(self, nonce):
        return os.path.join(store._tokens_folder(self.project), f"{nonce}.json")

    def prepare_previous_srt(self, text="1\n00:00:00,000 --> 00:00:01,000\nprevious\n"):
        with open(self.srt_path, "w", encoding="utf-8") as handle:
            handle.write(text)
        return text


class SuccessfulCommitTests(ApplyCommitTestCase):
    def test_commit_writes_one_block_per_scene_and_consumes_the_token(self):
        token = self.create_token()["apply_token"]
        self.save_compiled_scenes()
        before = self.protected_bytes()
        scenes = self.plan["compiled"]["scenes"]

        result = routes.apply_commit_operation(self.commit_payload(token))

        self.assertTrue(result["applied"])
        self.assertEqual(result["scene_count"], len(scenes))
        self.assertTrue(result["token_consumed"])
        self.assertEqual(result["srt_path"], self.srt_path)
        self.assertFalse(os.path.isfile(self.token_path(token)))

        with open(self.srt_path, "r", encoding="utf-8") as handle:
            srt_text = handle.read()
        blocks = [block for block in srt_text.strip().split("\n\n") if block.strip()]
        self.assertEqual(len(blocks), len(scenes))  # one block per compiled scene, not per cue
        for block, scene in zip(blocks, scenes):
            lines = [line for line in block.splitlines() if line.strip()]
            self.assertIn(
                f"{contracts.us_to_srt_time(scene['start_us'])} --> {contracts.us_to_srt_time(scene['end_us'])}",
                lines,
            )
            expected_text = str(scene.get("lyric_text") or "").strip() or "[instrumental]"
            self.assertIn(expected_text, block)

        stored = store.load_plan(self.project, self.plan["plan_id"])
        self.assertEqual(stored["status"], "applied")
        self.assertEqual(stored["applied_session_revision"], 2)
        self.assertEqual(store.load_plan_index(self.project)["plans"][0]["status"], "applied")
        for path, data in before.items():
            self.assertEqual(open(path, "rb").read(), data, path)

    def test_scene_srt_uses_the_instrumental_placeholder_and_ms_presentation(self):
        text = routes._scene_srt_text([
            {"start_us": 1_234_567, "end_us": 3_456_789, "lyric_text": "   "},
            {"start_us": 3_456_789, "end_us": 4_000_000, "lyric_text": "two\n\nlines"},
        ])
        self.assertIn("00:00:01,235 --> 00:00:03,457", text)
        self.assertIn("[instrumental]", text)
        self.assertIn("two\nlines", text)
        self.assertEqual(text.count("-->"), 2)


class CommitGuardTests(ApplyCommitTestCase):
    def test_missing_or_wrong_plan_hash_is_rejected_before_any_write(self):
        token = self.create_token()["apply_token"]
        self.save_compiled_scenes()
        with self.assertRaises(contracts.ScenePlanError) as caught:
            routes.apply_commit_operation(self.commit_payload(token, plan_hash="0" * 64))
        self.assertEqual(caught.exception.code, "APPLY_TOKEN_INVALID")
        with self.assertRaises(contracts.ScenePlanError) as caught:
            routes.apply_commit_operation(self.commit_payload(token, plan_id="plan_other"))
        self.assertEqual(caught.exception.code, "APPLY_TOKEN_INVALID")
        self.assertFalse(os.path.exists(self.srt_path))
        self.assertTrue(os.path.isfile(self.token_path(token)))

    def test_expired_and_reused_tokens_are_rejected(self):
        expired = self.create_token(nonce="e" * 32, now_ms=0, ttl_seconds=1)["apply_token"]
        token = self.create_token(nonce="f" * 32)["apply_token"]
        self.save_compiled_scenes()
        with self.assertRaises(contracts.ScenePlanError) as caught:
            routes.apply_commit_operation(self.commit_payload(expired))
        self.assertEqual(caught.exception.code, "APPLY_TOKEN_INVALID")

        routes.apply_commit_operation(self.commit_payload(token))
        with self.assertRaises(contracts.ScenePlanError) as caught:
            routes.apply_commit_operation(self.commit_payload(token))
        self.assertEqual(caught.exception.code, "APPLY_TOKEN_INVALID")

    def test_session_fingerprint_mismatch_is_rejected(self):
        token = self.create_token()["apply_token"]
        # Same save revision but different scenes: the saved session no longer matches the plan.
        fx.update_session(self.project, segments=[{"id": "seg_other", "start": 0, "end": 1}])
        with self.assertRaises(contracts.ScenePlanError) as caught:
            routes.apply_commit_operation(self.commit_payload(token))
        self.assertEqual(caught.exception.code, "APPLY_TOKEN_INVALID")
        self.assertFalse(os.path.exists(self.srt_path))

    def test_changed_settings_audio_and_approval_are_revalidated(self):
        token = self.create_token()["apply_token"]
        self.save_compiled_scenes()
        fx.update_session(
            self.project,
            timing_stem_settings={"sceneLengthSettings": {"minSeconds": 2, "targetSeconds": 8, "varianceSeconds": 2}},
        )
        with self.assertRaises(contracts.ScenePlanError) as caught:
            routes.apply_commit_operation(self.commit_payload(token))
        self.assertEqual(caught.exception.code, "PLAN_STALE")
        self.assertFalse(os.path.exists(self.srt_path))

        # Restore the plan and session, then change the main audio content.
        fx.update_session(
            self.project,
            timing_stem_settings={"sceneLengthSettings": fx.settings()},
        )
        fx.write_wav(os.path.join(self.project, "project_audio", "project_audio.wav"), 20.0, value=b"\x03\x00\x04\x00")
        store.clear_audio_hash_cache()
        with self.assertRaises(contracts.ScenePlanError) as caught:
            routes.apply_commit_operation(self.commit_payload(token))
        self.assertEqual(caught.exception.code, "PLAN_STALE")

    def test_stale_plan_status_is_rejected(self):
        token = self.create_token()["apply_token"]
        self.save_compiled_scenes()
        store.mark_plan_status(self.project, self.plan["plan_id"], "stale")
        with self.assertRaises(contracts.ScenePlanError) as caught:
            routes.apply_commit_operation(self.commit_payload(token))
        self.assertEqual(caught.exception.code, "PLAN_STALE")


class CommitRollbackTests(ApplyCommitTestCase):
    def prepare_previous_srt(self, text="1\n00:00:00,000 --> 00:00:01,000\nprevious\n"):
        with open(self.srt_path, "w", encoding="utf-8") as handle:
            handle.write(text)
        return text

    def test_srt_write_failure_leaves_the_previous_scene_srt_and_token(self):
        token = self.create_token()["apply_token"]
        self.save_compiled_scenes()
        previous = self.prepare_previous_srt()
        with patch.object(routes, "_write_scene_srt", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                routes.apply_commit_operation(self.commit_payload(token))
        with open(self.srt_path, "r", encoding="utf-8") as handle:
            self.assertEqual(handle.read(), previous)
        self.assertTrue(os.path.isfile(self.token_path(token)))

    def test_failure_after_write_restores_the_previous_scene_srt(self):
        token = self.create_token()["apply_token"]
        self.save_compiled_scenes()
        previous = self.prepare_previous_srt()
        with patch.object(
            store,
            "consume_apply_token",
            side_effect=contracts.ScenePlanError("APPLY_TOKEN_INVALID", "simulated consume failure"),
        ):
            with self.assertRaises(contracts.ScenePlanError):
                routes.apply_commit_operation(self.commit_payload(token))
        with open(self.srt_path, "r", encoding="utf-8") as handle:
            self.assertEqual(handle.read(), previous)
        self.assertTrue(os.path.isfile(self.token_path(token)))
        self.assertEqual(store.load_plan(self.project, self.plan["plan_id"])["status"], "fresh")

    def test_mark_applied_failure_restores_the_previous_scene_srt(self):
        token = self.create_token()["apply_token"]
        self.save_compiled_scenes()
        previous = self.prepare_previous_srt()
        with patch.object(store, "mark_plan_status", side_effect=RuntimeError("index write failed")):
            with self.assertRaises(RuntimeError):
                routes.apply_commit_operation(self.commit_payload(token))
        with open(self.srt_path, "r", encoding="utf-8") as handle:
            self.assertEqual(handle.read(), previous)
        self.assertEqual(store.load_plan(self.project, self.plan["plan_id"])["status"], "fresh")


class OverlayReplacementTests(ApplyCommitTestCase):
    def test_overlays_require_acknowledgement_and_are_cleared_on_success(self):
        fx.update_session(
            self.project,
            overlay_segments=[{"id": "overlay-1", "label": "logo"}, {"id": "overlay-2", "label": "flare"}],
            builder_save_revision=1,
        )
        with self.assertRaises(contracts.ScenePlanError) as caught:
            self.create_token(acknowledge_overlays=False)
        self.assertEqual(caught.exception.code, "APPLY_CONFIRMATION_REQUIRED")
        self.assertIn("acknowledge_overlays", caught.exception.details["required"])

        token = self.create_token(acknowledge_overlays=True)["apply_token"]
        self.save_compiled_scenes()
        result = routes.apply_commit_operation(self.commit_payload(token))
        self.assertEqual(result["overlays_cleared"], 2)
        self.assertTrue(any("overlay clip" in str(item) for item in result["warnings"]))
        session = fx.read_session(self.project)
        self.assertEqual(session["overlay_segments"], [])
        self.assertEqual(session["overlay_track"], {"enabled": False})
        self.assertEqual(session["overlay_layer_track"], {"enabled": False})
        self.assertEqual(session["overlay_layers"], [])

    def test_a_new_overlay_set_after_preview_is_rejected(self):
        fx.update_session(
            self.project,
            overlay_segments=[{"id": "overlay-a", "label": "reviewed"}],
            builder_save_revision=1,
        )
        token = self.create_token(acknowledge_overlays=True)["apply_token"]
        self.save_compiled_scenes()
        fx.update_session(self.project, overlay_segments=[{"id": "overlay-b", "label": "new"}])
        with self.assertRaises(contracts.ScenePlanError) as caught:
            routes.apply_commit_operation(self.commit_payload(token))
        self.assertEqual(caught.exception.code, "APPLY_TOKEN_INVALID")
        self.assertEqual(caught.exception.details["field"], "overlay_fingerprint")
        self.assertFalse(os.path.exists(self.srt_path))
        self.assertTrue(os.path.isfile(self.token_path(token)))
        self.assertEqual(fx.read_session(self.project)["overlay_segments"], [{"id": "overlay-b", "label": "new"}])

    def test_empty_clips_with_a_new_enabled_layer_after_preview_is_rejected(self):
        fx.update_session(
            self.project,
            overlay_segments=[],
            overlay_track={"enabled": False},
            overlay_layer_track={"enabled": False},
            overlay_layers=[],
            builder_save_revision=1,
        )
        token = self.create_token()["apply_token"]
        self.save_compiled_scenes()
        fx.update_session(
            self.project,
            overlay_layer_track={"enabled": True},
            overlay_layers=[{"id": "new-layer"}],
        )
        with self.assertRaises(contracts.ScenePlanError) as caught:
            routes.apply_commit_operation(self.commit_payload(token))
        self.assertEqual(caught.exception.code, "APPLY_TOKEN_INVALID")
        self.assertEqual(caught.exception.details["field"], "overlay_fingerprint")
        self.assertFalse(os.path.exists(self.srt_path))
        self.assertTrue(os.path.isfile(self.token_path(token)))
        session = fx.read_session(self.project)
        self.assertEqual(session["overlay_layers"], [{"id": "new-layer"}])

    def test_changed_layers_with_the_same_clips_after_preview_are_rejected(self):
        clips = [{"id": "overlay-a", "label": "reviewed"}]
        fx.update_session(
            self.project,
            overlay_segments=clips,
            overlay_layers=[{"id": "layer-a"}],
            builder_save_revision=1,
        )
        token = self.create_token(acknowledge_overlays=True)["apply_token"]
        self.save_compiled_scenes()
        fx.update_session(self.project, overlay_layers=[{"id": "layer-b"}])
        with self.assertRaises(contracts.ScenePlanError) as caught:
            routes.apply_commit_operation(self.commit_payload(token))
        self.assertEqual(caught.exception.code, "APPLY_TOKEN_INVALID")
        self.assertEqual(caught.exception.details["field"], "overlay_fingerprint")
        self.assertEqual(fx.read_session(self.project)["overlay_segments"], clips)

    def test_the_same_reviewed_overlay_set_in_another_order_still_matches(self):
        first = [{"id": "overlay-a", "label": "one"}, {"id": "overlay-b", "label": "two"}]
        fx.update_session(self.project, overlay_segments=first, builder_save_revision=1)
        token = self.create_token(acknowledge_overlays=True)["apply_token"]
        self.save_compiled_scenes()
        fx.update_session(self.project, overlay_segments=list(reversed(first)))
        result = routes.apply_commit_operation(self.commit_payload(token))
        self.assertEqual(result["overlays_cleared"], 2)
        self.assertEqual(fx.read_session(self.project)["overlay_segments"], [])

    def test_client_cleared_reviewed_overlays_are_the_expected_empty_state(self):
        fx.update_session(
            self.project,
            overlay_segments=[{"id": "overlay-a", "label": "reviewed"}],
            builder_save_revision=1,
        )
        token = self.create_token(acknowledge_overlays=True)["apply_token"]
        self.save_compiled_scenes()
        # The client clears the reviewed overlays in its own state before the session save.
        fx.update_session(
            self.project,
            overlay_segments=[],
            overlay_track={"enabled": False},
            overlay_layer_track={"enabled": False},
            overlay_layers=[],
        )
        result = routes.apply_commit_operation(self.commit_payload(token))
        self.assertEqual(result["overlays_cleared"], 0)
        self.assertEqual(fx.read_session(self.project)["overlay_segments"], [])

    def test_overlays_are_restored_when_commit_fails_after_the_write(self):
        fx.update_session(
            self.project,
            overlay_segments=[{"id": "overlay-1", "label": "logo"}],
            builder_save_revision=1,
        )
        token = self.create_token(acknowledge_overlays=True)["apply_token"]
        self.save_compiled_scenes()
        previous_srt = self.prepare_previous_srt()
        with patch.object(
            store,
            "consume_apply_token",
            side_effect=contracts.ScenePlanError("APPLY_TOKEN_INVALID", "simulated consume failure"),
        ):
            with self.assertRaises(contracts.ScenePlanError):
                routes.apply_commit_operation(self.commit_payload(token))
        session = fx.read_session(self.project)
        self.assertEqual(session["overlay_segments"], [{"id": "overlay-1", "label": "logo"}])
        with open(self.srt_path, "r", encoding="utf-8") as handle:
            self.assertEqual(handle.read(), previous_srt)
        self.assertEqual(store.load_plan(self.project, self.plan["plan_id"])["status"], "fresh")


class TransactionRecoveryTests(ApplyCommitTestCase):
    def test_plan_status_rollback_restores_plan_and_index_when_index_write_fails(self):
        original = store._write_json

        def failing(path, value):
            if os.path.basename(path) == "index.json":
                raise OSError("simulated index write failure")
            return original(path, value)

        with patch.object(store, "_write_json", side_effect=failing):
            with self.assertRaises(OSError):
                store.mark_plan_status(self.project, self.plan["plan_id"], "applied", applied_at_ms=1, applied_session_revision=2)
        self.assertEqual(store.load_plan(self.project, self.plan["plan_id"])["status"], "fresh")
        entry = next(item for item in store.load_plan_index(self.project)["plans"] if item["plan_id"] == self.plan["plan_id"])
        self.assertEqual(entry["status"], "fresh")

    def test_second_commit_is_serialized_and_cannot_roll_back_the_first(self):
        first = self.create_token(nonce="1" * 32)["apply_token"]
        second = self.create_token(nonce="2" * 32)["apply_token"]
        self.save_compiled_scenes()
        barrier = threading.Barrier(2)
        results = []

        def run(token):
            barrier.wait()
            try:
                routes.apply_commit_operation(self.commit_payload(token))
                results.append(("ok", token))
            except contracts.ScenePlanError as exc:
                results.append(("error", exc.code))

        threads = [threading.Thread(target=run, args=(token,)) for token in (first, second)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10)
        self.assertEqual([item[0] for item in results].count("ok"), 1)
        self.assertEqual([item[0] for item in results].count("error"), 1)
        self.assertEqual([item[1] for item in results if item[0] == "error"], ["APPLY_TOKEN_INVALID"])
        self.assertEqual(store.load_plan(self.project, self.plan["plan_id"])["status"], "applied")
        self.assertTrue(os.path.isfile(self.srt_path))


    def test_consumed_token_failure_restores_state_and_allows_a_retry(self):
        first = self.create_token(nonce="3" * 32)["apply_token"]
        retry = self.create_token(nonce="4" * 32)["apply_token"]
        self.save_compiled_scenes()
        previous_srt = self.prepare_previous_srt()

        def delete_then_fail(project, nonce, **kwargs):
            store.delete_apply_token(project, nonce)
            raise contracts.ScenePlanError("APPLY_TOKEN_INVALID", "simulated consume failure after delete")

        with patch.object(store, "consume_apply_token", side_effect=delete_then_fail):
            with self.assertRaises(contracts.ScenePlanError):
                routes.apply_commit_operation(self.commit_payload(first))

        self.assertEqual(store.load_plan(self.project, self.plan["plan_id"])["status"], "fresh")
        with open(self.srt_path, "r", encoding="utf-8") as handle:
            self.assertEqual(handle.read(), previous_srt)
        self.assertFalse(os.path.isfile(self.token_path(first)))
        self.assertTrue(os.path.isfile(self.token_path(retry)))

        # The retry token created before the failed commit still applies from the restored state.
        result = routes.apply_commit_operation(self.commit_payload(retry))
        self.assertTrue(result["applied"])
        self.assertEqual(store.load_plan(self.project, self.plan["plan_id"])["status"], "applied")


class ForcedAudioHashTests(ApplyCommitTestCase):
    def test_same_size_preserved_mtime_rewrite_fails_the_commit_gate(self):
        original_hash = store.audio_content_sha256(self.main_audio)
        token = self.create_token()["apply_token"]
        self.save_compiled_scenes()
        stat = os.stat(self.main_audio)
        with open(self.main_audio, "rb") as handle:
            data = bytearray(handle.read())
        data[len(data) // 2] ^= 0xFF
        with open(self.main_audio, "wb") as handle:
            handle.write(data)
        os.utime(self.main_audio, ns=(stat.st_atime_ns, stat.st_mtime_ns))

        # The metadata cache still returns the old hash, but the forced correctness gate does not.
        self.assertEqual(store.audio_content_sha256(self.main_audio), original_hash)
        self.assertNotEqual(store.audio_content_sha256(self.main_audio, force=True), original_hash)
        with self.assertRaises(contracts.ScenePlanError) as caught:
            routes.apply_commit_operation(self.commit_payload(token))
        self.assertEqual(caught.exception.code, "PLAN_STALE")
        self.assertFalse(os.path.exists(self.srt_path))
        self.assertTrue(os.path.isfile(self.token_path(token)))


    def test_apply_gate_also_forces_the_audio_hash(self):
        original_hash = store.audio_content_sha256(self.main_audio)
        stat = os.stat(self.main_audio)
        with open(self.main_audio, "rb") as handle:
            data = bytearray(handle.read())
        data[len(data) // 2] ^= 0xFF
        with open(self.main_audio, "wb") as handle:
            handle.write(data)
        os.utime(self.main_audio, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        self.assertEqual(store.audio_content_sha256(self.main_audio), original_hash)
        with self.assertRaises(contracts.ScenePlanError) as caught:
            routes.apply_operation({
                "project_folder": self.project,
                "plan_id": self.plan["plan_id"],
                "plan_hash": self.plan["hashes"]["plan_hash"],
                "source_snapshot_hash": self.plan["hashes"]["source_snapshot_hash"],
                "planning_input_hash": self.plan["hashes"]["planning_input_hash"],
                "expected_save_revision": 1,
                "confirm": True,
            })
        self.assertEqual(caught.exception.code, "PLAN_STALE")


class IntentionalInstrumentalSceneTests(ApplyCommitTestCase):
    def test_intentional_instrumental_interior_scene_applies_end_to_end(self):
        snapshot = store.load_planned_source(self.project)
        catalog = compiler.build_legal_catalog(snapshot, fx.settings(), None, use_beats=False)
        cut_ids = fx.cut_ids_at_seconds(catalog, [3.0, 3.2, 5.9, 8.7, 12.2])
        plan = compiler.compile_plan(
            snapshot,
            fx.settings(),
            None,
            fx.selection(cut_ids),
            catalog=catalog,
            plan_id="plan_1760000000000_instr",
            context=store.build_session_context("", fx.read_session(self.project)),
        )
        compiler.validate_compiled_plan(plan)
        empty_compiled = [
            scene for index, scene in enumerate(plan["compiled"]["scenes"])
            if 0 < index < len(plan["compiled"]["scenes"]) - 1 and not scene["source_fragments"]
        ]
        self.assertEqual(len(empty_compiled), 1)
        empty = empty_compiled[0]
        self.assertEqual(empty["lyric_text"], "[instrumental]")
        self.assertEqual(empty["lyric_cue_map"], [])
        self.assertEqual(empty["scene_kind"], "instrumental")
        self.assertEqual(empty["label"], f"Scene {empty['ordinal']}")
        self.assertNotIn("intent", empty)
        self.assertNotIn("rationale", empty)

        scene_objects = routes._compiled_scene_objects(plan)
        applied_empty = next(scene for scene in scene_objects if scene["id"] == empty["scene_id"])
        self.assertEqual(applied_empty["lyric_text"], "[instrumental]")
        self.assertEqual(applied_empty["lyric_cue_map"], [])
        self.assertTrue(applied_empty["lyric_no_lip_sync"])
        self.assertTrue(applied_empty["lyric_instrumental"])
        self.assertEqual(applied_empty["performance_mode"], "no_lip_sync")
        self.assertEqual(applied_empty["lyric_singers"], [])
        self.assertEqual(applied_empty["scene_plan"]["scene_kind"], "instrumental")
        self.assertEqual(applied_empty["label"], f"Scene {empty['ordinal']}")
        self.assertNotIn("intent", applied_empty["scene_plan"])
        self.assertNotIn("rationale", applied_empty["scene_plan"])

        store.store_plan(self.project, plan)
        token = store.create_apply_token(
            self.project,
            plan,
            base_save_revision=1,
            expected_save_revision=1,
            confirm=True,
            nonce="9" * 32,
        )["apply_token"]
        fx.apply_plan_to_session(self.project, plan, revision=2)
        approved_before = open(self.approval["srt_path"], "rb").read()
        routes.apply_commit_operation({
            "project_folder": self.project,
            "plan_id": plan["plan_id"],
            "plan_hash": plan["hashes"]["plan_hash"],
            "apply_token": token,
            "expected_save_revision": 2,
            "scene_count": len(scene_objects),
        })
        self.assertEqual(open(self.approval["srt_path"], "rb").read(), approved_before)
        with open(self.srt_path, "r", encoding="utf-8") as handle:
            srt_text = handle.read()
        blocks = [block for block in srt_text.strip().split("\n\n") if block.strip()]
        self.assertEqual(len(blocks), len(scene_objects))
        empty_block = blocks[int(empty["ordinal"]) - 1]
        self.assertIn("[instrumental]", empty_block)
        self.assertNotIn(empty["label"], empty_block)
        self.assertEqual(plan["compiled"]["scenes"][0]["start_us"], 0)
        self.assertEqual(plan["compiled"]["scenes"][-1]["end_us"], plan["compiled"]["duration_us"])
        self.assertEqual(plan["compiled"]["scenes"][-1]["lyric_text"], "[instrumental]")
        self.assertTrue(all(
            scene["duration_us"] <= plan["planning_input"]["settings"]["hard_max_us"]
            for scene in plan["compiled"]["scenes"]
        ))


class RouteRegistrationTests(unittest.TestCase):
    def test_apply_commit_route_is_registered(self):
        class FakeRoutes:
            def __init__(self):
                self.handlers = {}

            def post(self, path):
                def decorator(function):
                    self.handlers[path] = function
                    return function

                return decorator

        class FakeServer:
            def __init__(self):
                self.routes = FakeRoutes()

        server = FakeServer()
        routes.register_scene_plan_routes(server)
        self.assertIn(routes.ROUTE_PREFIX + "/apply_commit", server.routes.handlers)
        self.assertEqual(len(server.routes.handlers), len(routes.ROUTES))


if __name__ == "__main__":
    unittest.main()
