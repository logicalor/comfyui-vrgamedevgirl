"""Planner source loading: approval freshness, word snapshot binding, audio identity and validation.

Synthetic projects only: a generated silent WAV, one timing stem, no LLM, browser or render.
"""

import hashlib
import json
import os
import sys
import tempfile
import threading
import unittest
import wave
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
from builder import scene_plan_store, timing_stems  # noqa: E402


def write_wav(path, seconds=1.0, rate=44100, value=b"\x01\x00\x02\x00"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    frames = int(round(seconds * rate))
    with wave.open(path, "wb") as handle:
        handle.setnchannels(2)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(value * frames)
    return path


def payload(*lines):
    segments = []
    for start, end, text, words in lines:
        segments.append({
            "type": "vocal",
            "start": start,
            "end": end,
            "text": text,
            "words": [{"text": word, "start": word_start, "end": word_end} for word, word_start, word_end in words],
        })
    return {"segments": segments, "duration": max((line[1] for line in lines), default=0)}


TWO_LINES = payload(
    (0.5, 2.0, "first line", [("first", 0.5, 1.0), ("line", 1.2, 2.0)]),
    (2.2, 3.8, "second line", [("second", 2.2, 3.0), ("line", 3.1, 3.8)]),
)


class PlannerSourceTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.project = os.path.join(self._tmp.name, "project")
        os.makedirs(os.path.join(self.project, "project_audio"), exist_ok=True)
        self.main_audio = write_wav(os.path.join(self.project, "project_audio", "project_audio.wav"), 4.0)
        self.session_path = os.path.join(self.project, "vrgdg_builder_session.json")
        self._write_session(self.main_audio)
        self.stem_audio = write_wav(os.path.join(self._tmp.name, "vocals.wav"), 1.0)
        self.stem = timing_stems.import_timing_stem({
            "project_folder": self.project,
            "label": "Lead vocal",
            "role": "lead_vocal",
            "source_path": self.stem_audio,
        })["stem"]
        timing_stems.save_timing_result({
            "project_folder": self.project,
            "stem_id": self.stem["id"],
            "payload": TWO_LINES,
            "duration_seconds": 4.0,
            "settings": {"segment_mode": "exact_reference_lines", "language": "english"},
        })
        self.approval = timing_stems.approve_timing({
            "project_folder": self.project,
            "stem_id": self.stem["id"],
        })["approval"]
        scene_plan_store.clear_audio_hash_cache()

    def _write_session(self, audio_path):
        with open(self.session_path, "w", encoding="utf-8") as handle:
            json.dump({"audio_path": audio_path}, handle)

    def assert_code(self, code, call):
        with self.assertRaises(contracts.ScenePlanError) as caught:
            call()
        self.assertEqual(caught.exception.code, code)
        return caught.exception

    def manifest(self):
        return timing_stems.load_manifest(self.project)

    def save_manifest(self, manifest):
        timing_stems._save_manifest(self.project, manifest)

    def snapshot_path(self):
        return self.approval["word_snapshot_path"]

    def words_path(self):
        return self.manifest()["stems"][0]["timing"]["words_path"]


class ValidSnapshotTests(PlannerSourceTestCase):
    def test_valid_project_builds_the_source_snapshot(self):
        snapshot = scene_plan_store.load_planned_source(self.project)
        self.assertEqual(snapshot["schema_version"], 1)
        self.assertEqual(snapshot["audio"]["duration_us"], 4_000_000)
        with open(self.main_audio, "rb") as handle:
            self.assertEqual(snapshot["audio"]["content_sha256"], hashlib.sha256(handle.read()).hexdigest())
        self.assertEqual(snapshot["approval"]["revision"], self.approval["approval_revision"])
        self.assertEqual(snapshot["approval"]["word_snapshot_sha256"], self.approval["word_snapshot_sha256"])
        self.assertEqual([cue["source_cue_id"] for cue in snapshot["cues"]], ["c0001", "c0002"])
        self.assertEqual([cue["words_status"] for cue in snapshot["cues"]], ["complete", "complete"])
        self.assertEqual(snapshot["cues"][0]["stem_label"], "Lead vocal")
        self.assertTrue(all(snapshot["validation"].values()))
        self.assertRegex(contracts.source_snapshot_hash(snapshot), r"^[0-9a-f]{64}$")

    def test_source_hash_is_stable_between_loads(self):
        first = contracts.source_snapshot_hash(scene_plan_store.load_planned_source(self.project))
        second = contracts.source_snapshot_hash(scene_plan_store.load_planned_source(self.project))
        self.assertEqual(first, second)

    def test_timing_stems_read_helpers_expose_the_same_snapshot(self):
        via_stems = timing_stems.load_planned_source(self.project)
        via_store = scene_plan_store.load_planned_source(self.project)
        self.assertEqual(
            contracts.source_snapshot_hash(via_stems),
            contracts.source_snapshot_hash(via_store),
        )
        stored = timing_stems.load_approved_word_snapshot(self.project)
        self.assertEqual(stored["approval_srt_hash"], self.approval["srt_hash"])

    def test_no_project_file_is_mutated_by_loading(self):
        paths = [
            self.approval["srt_path"],
            self.snapshot_path(),
            self.words_path(),
            self.stem["file_path"],
            self.main_audio,
            timing_stems._manifest_path(self.project),
        ]
        before = {}
        for path in paths:
            with open(path, "rb") as handle:
                before[path] = handle.read()
        scene_plan_store.load_planned_source(self.project)
        for path in paths:
            with open(path, "rb") as handle:
                self.assertEqual(handle.read(), before[path], path)


class MissingSourceTests(PlannerSourceTestCase):
    def test_no_approval(self):
        empty = os.path.join(self._tmp.name, "empty")
        os.makedirs(os.path.join(empty, "project_audio"))
        self.assert_code("NO_APPROVAL", lambda: scene_plan_store.load_planned_source(empty))

    def test_stale_approval(self):
        manifest = self.manifest()
        manifest["approval"]["stale"] = True
        manifest["approval"]["stale_reason"] = "the stem was generated again after approval."
        self.save_manifest(manifest)
        error = self.assert_code("APPROVAL_STALE", lambda: scene_plan_store.load_planned_source(self.project))
        self.assertIn("stale", str(error).lower())

    def test_legacy_approval_without_a_word_snapshot_requires_reapproval_and_keeps_legacy_apply(self):
        manifest = self.manifest()
        manifest["approval"].pop("word_snapshot_path", None)
        manifest["approval"].pop("word_snapshot_sha256", None)
        self.save_manifest(manifest)
        self.assert_code("APPROVAL_SNAPSHOT_MISSING", lambda: scene_plan_store.load_planned_source(self.project))
        # The legacy apply path must keep working for an existing approval.
        preview = timing_stems.preview_apply({"project_folder": self.project, "mode": "create"})
        self.assertEqual(preview["cue_count"], 2)

    def test_missing_main_audio(self):
        self._write_session("")
        self.assert_code("AUDIO_MISSING", lambda: scene_plan_store.load_planned_source(self.project))

    def test_unknown_audio_duration(self):
        with patch.object(timing_stems, "_probe_audio", return_value={"sample_rate": None, "duration_seconds": None}):
            self.assert_code("AUDIO_DURATION_UNKNOWN", lambda: scene_plan_store.load_planned_source(self.project))


class ChangedSourceTests(PlannerSourceTestCase):
    def test_words_file_changed_after_approval(self):
        with open(self.words_path(), "ab") as handle:
            handle.write(b"\n")
        self.assert_code("WORDS_CHANGED", lambda: scene_plan_store.load_planned_source(self.project))

    def test_word_snapshot_changed_after_approval(self):
        with open(self.snapshot_path(), "r", encoding="utf-8") as handle:
            snapshot = json.load(handle)
        snapshot["cues"][0]["text"] = "edited word snapshot"
        with open(self.snapshot_path(), "w", encoding="utf-8") as handle:
            json.dump(snapshot, handle)
        error = self.assert_code("SOURCE_CHANGED", lambda: scene_plan_store.load_planned_source(self.project))
        self.assertEqual(error.details["field"], "word_snapshot_sha256")

    def test_approved_srt_changed_after_approval(self):
        with open(self.approval["srt_path"], "a", encoding="utf-8") as handle:
            handle.write("\n")
        error = self.assert_code("SOURCE_CHANGED", lambda: scene_plan_store.load_planned_source(self.project))
        self.assertEqual(error.details["field"], "srt_hash")

    def test_approval_revision_does_not_recompute(self):
        manifest = self.manifest()
        manifest["approval"]["approval_revision"] = "0" * 64
        self.save_manifest(manifest)
        error = self.assert_code("SOURCE_CHANGED", lambda: scene_plan_store.load_planned_source(self.project))
        self.assertEqual(error.details["field"], "approval_revision")

    def test_audio_duration_shorter_than_an_approved_cue(self):
        write_wav(self.main_audio, 1.0, value=b"\x07\x00\x08\x00")
        self.assert_code("CUE_BEYOND_AUDIO", lambda: scene_plan_store.load_planned_source(self.project))

    def test_deleted_stem_is_an_approval_staleness_error(self):
        manifest = self.manifest()
        manifest["stems"] = []
        self.save_manifest(manifest)
        self.assert_code("APPROVAL_STALE", lambda: scene_plan_store.load_planned_source(self.project))


class OverlapTests(PlannerSourceTestCase):
    def _rewrite_approval_for_cues(self, srt_text):
        """Write a consistent SRT + snapshot + approval, bypassing only the approval builder."""
        cues = contracts.parse_srt_cues_canonical(srt_text)
        manifest = self.manifest()
        approval = manifest["approval"]
        stem_id = approval["default_stem_id"]
        stem_words = timing_stems._stem_words_bundle(manifest["stems"][0])
        snapshot_cues = []
        for position, cue in enumerate(cues):
            snapshot_cues.append({
                "source_cue_id": contracts.source_cue_id(position),
                "index": position + 1,
                "start_us": cue["start_us"],
                "end_us": cue["end_us"],
                "text": cue["text"],
                "stem_id": stem_id,
                "words_status": "none",
                "words_sha256": None,
                "text_agreement": False,
                "boundary_conflict": False,
                "words": [],
            })
        snapshot = {
            "schema_version": 1,
            "approval_srt_hash": contracts.sha256_text(srt_text),
            "created_at_ms": approval["approved_at_ms"],
            "cues": snapshot_cues,
            "stem_word_files": [{
                "stem_id": stem_id,
                "words_path_basename": stem_words["words_path_basename"],
                "words_file_sha256": stem_words["words_file_sha256"],
                "word_count": stem_words["word_count"],
            }],
            "unassigned_word_count": stem_words["word_count"],
        }
        with open(self.approval["srt_path"], "w", encoding="utf-8") as handle:
            handle.write(srt_text)
        with open(self.snapshot_path(), "w", encoding="utf-8") as handle:
            json.dump(snapshot, handle)
        approval["srt_hash"] = snapshot["approval_srt_hash"]
        approval["cue_count"] = len(cues)
        approval["word_snapshot_sha256"] = contracts.approved_word_snapshot_sha256(snapshot)
        approval["approval_revision"] = contracts.compute_approval_revision(
            srt_hash=approval["srt_hash"],
            cue_count=approval["cue_count"],
            default_stem_id=approval["default_stem_id"],
            line_sources=approval["line_sources"],
            approved_at_ms=approval["approved_at_ms"],
            stem_sources=approval["stem_sources"],
            word_snapshot_sha256=approval["word_snapshot_sha256"],
        )
        self.save_manifest(manifest)
        self.approval = approval

    def test_one_millisecond_overlap_is_rejected(self):
        self._rewrite_approval_for_cues(
            "1\n00:00:00,500 --> 00:00:02,000\none\n\n"
            "2\n00:00:01,999 --> 00:00:03,000\ntwo\n"
        )
        error = self.assert_code("CUE_OVERLAP", lambda: scene_plan_store.load_planned_source(self.project))
        self.assertEqual(error.details["overlap_us"], 1000)

    def test_sub_millisecond_overlap_is_rejected_by_the_shared_validator(self):
        # SRT text cannot express sub-millisecond cues; the planner's microsecond validator can.
        cues = [
            {"start_us": 0, "end_us": 2_000_000},
            {"start_us": 1_999_999, "end_us": 3_000_000},
        ]
        with self.assertRaises(contracts.ScenePlanError) as caught:
            contracts.validate_cue_sequence(cues)
        self.assertEqual(caught.exception.code, "CUE_OVERLAP")
        self.assertEqual(caught.exception.details["overlap_us"], 1)


class WordStatusIntegrationTests(PlannerSourceTestCase):
    def _project_with_payload(self, name, data):
        project = os.path.join(self._tmp.name, name)
        os.makedirs(os.path.join(project, "project_audio"), exist_ok=True)
        main_audio = write_wav(os.path.join(project, "project_audio", "project_audio.wav"), 4.0)
        with open(os.path.join(project, "vrgdg_builder_session.json"), "w", encoding="utf-8") as handle:
            json.dump({"audio_path": main_audio}, handle)
        stem = timing_stems.import_timing_stem({
            "project_folder": project,
            "label": "Lead vocal",
            "role": "lead_vocal",
            "source_path": self.stem_audio,
        })["stem"]
        timing_stems.save_timing_result({
            "project_folder": project,
            "stem_id": stem["id"],
            "payload": data,
            "duration_seconds": 4.0,
        })
        timing_stems.approve_timing({"project_folder": project, "stem_id": stem["id"]})
        return project

    def test_missing_words_load_as_none_cues(self):
        project = self._project_with_payload(
            "missing_words",
            payload(
                (0.5, 2.0, "first line", []),
                (2.2, 3.8, "second line", []),
            ),
        )
        snapshot = scene_plan_store.load_planned_source(project)
        self.assertEqual([cue["words_status"] for cue in snapshot["cues"]], ["none", "none"])
        self.assertEqual(snapshot["cues"][0]["words"], [])

    def test_a_word_crossing_a_cue_edge_loads_as_ambiguous(self):
        project = self._project_with_payload(
            "ambiguous_words",
            payload(
                (0.5, 1.0, "one", [("one", 0.5, 0.95)]),
                (1.0, 2.0, "two", [("two", 0.8, 1.2)]),
            ),
        )
        snapshot = scene_plan_store.load_planned_source(project)
        self.assertEqual([cue["words_status"] for cue in snapshot["cues"]], ["complete", "ambiguous"])
        self.assertTrue(snapshot["cues"][1]["boundary_conflict"])

    def test_cues_at_zero_and_at_the_exact_audio_end_load(self):
        project = self._project_with_payload(
            "full_coverage",
            payload(
                (0.0, 1.0, "zero", [("zero", 0.0, 0.9)]),
                (1.0, 4.0, "four", [("four", 1.1, 3.9)]),
            ),
        )
        snapshot = scene_plan_store.load_planned_source(project)
        self.assertEqual(snapshot["cues"][0]["start_us"], 0)
        self.assertEqual(snapshot["cues"][-1]["end_us"], snapshot["audio"]["duration_us"])
        self.assertEqual([cue["words_status"] for cue in snapshot["cues"]], ["complete", "complete"])


class AudioCacheTests(PlannerSourceTestCase):
    def test_metadata_cache_rehashes_only_when_metadata_changes(self):
        calls = {"count": 0}
        original = scene_plan_store._hash_file_bytes

        def counted(path):
            calls["count"] += 1
            return original(path)

        with patch.object(scene_plan_store, "_hash_file_bytes", side_effect=counted):
            scene_plan_store.clear_audio_hash_cache()
            first = scene_plan_store.audio_content_sha256(self.main_audio)
            second = scene_plan_store.audio_content_sha256(self.main_audio)
            self.assertEqual(first, second)
            self.assertEqual(calls["count"], 1)
            stat = os.stat(self.main_audio)
            os.utime(self.main_audio, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
            scene_plan_store.audio_content_sha256(self.main_audio)
            self.assertEqual(calls["count"], 2)




# ----------------------------------------------------------------------------------------------------------------------
# Story 3.1: server-side plan store, atomic index, revisions, corruption and retention
# ----------------------------------------------------------------------------------------------------------------------

class PlanStoreTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.project = os.path.join(self._tmp.name, "project")
        os.makedirs(self.project, exist_ok=True)
        self.snapshot = fx.make_source_snapshot(fx.basic_song(), duration_seconds=20.0)
        self.settings = fx.settings()
        self.catalog = compiler.build_legal_catalog(self.snapshot, self.settings, None, use_beats=False)
        self.selection = fx.selection(fx.cut_ids_at_seconds(self.catalog, [3.2, 5.9, 8.7, 12.2]))

    def make_plan(self, plan_id, selection=None, compiler_version=compiler.COMPILER_VERSION):
        return compiler.compile_plan(
            self.snapshot,
            self.settings,
            None,
            selection or self.selection,
            compiler_version=compiler_version,
            catalog=self.catalog,
            plan_id=plan_id,
            context=compiler.build_plan_context("", ""),
        )


class PlanStoreAtomicTests(PlanStoreTestCase):
    def test_plan_file_then_index_commit_and_monotonic_revisions(self):
        first = self.make_plan("plan_1760000000001_aaaaaaaa")
        second = self.make_plan("plan_1760000000002_bbbbbbbb")
        self.assertEqual(scene_plan_store.store_plan(self.project, first, now_ms=1760000000001)["revision"], 1)
        self.assertEqual(scene_plan_store.store_plan(self.project, second, now_ms=1760000000002)["revision"], 2)
        index = scene_plan_store.load_plan_index(self.project)
        self.assertEqual(index["revision"], 2)
        self.assertEqual(index["current_plan_id"], second["plan_id"])
        self.assertEqual([entry["revision"] for entry in index["plans"]], [1, 2])
        self.assertTrue(os.path.isfile(scene_plan_store._plan_file_path(self.project, first["plan_id"])))
        loaded = scene_plan_store.load_plan(self.project, second["plan_id"])
        self.assertEqual(loaded["revision"], 2)
        self.assertEqual(scene_plan_store.current_plan(self.project)["plan_id"], second["plan_id"])

    def test_the_plan_hash_is_independent_of_the_wall_clock_plan_id(self):
        first = self.make_plan("plan_1111111111111_aaaaaaaa")
        second = self.make_plan("plan_2222222222222_bbbbbbbb")
        self.assertNotEqual(first["compiled"]["scenes"][0]["scene_id"], second["compiled"]["scenes"][0]["scene_id"])
        self.assertEqual(first["hashes"], second["hashes"])
        scene_plan_store.store_plan(self.project, first)
        scene_plan_store.store_plan(self.project, second)
        self.assertEqual(
            scene_plan_store.load_plan(self.project, first["plan_id"])["hashes"],
            scene_plan_store.load_plan(self.project, second["plan_id"])["hashes"],
        )

    def test_a_failed_index_write_leaves_an_orphan_plan_that_readers_ignore(self):
        first = self.make_plan("plan_1760000000011_aaaaaaaa")
        second = self.make_plan("plan_1760000000012_bbbbbbbb")
        scene_plan_store.store_plan(self.project, first)
        original = scene_plan_store._write_json

        def failing(path, value):
            if os.path.basename(path) == scene_plan_store.PLAN_INDEX_NAME:
                raise OSError("simulated index failure")
            return original(path, value)

        with patch.object(scene_plan_store, "_write_json", side_effect=failing):
            with self.assertRaises(OSError):
                scene_plan_store.store_plan(self.project, second)
        index = scene_plan_store.load_plan_index(self.project)
        self.assertEqual(index["revision"], 1)
        self.assertEqual([entry["plan_id"] for entry in index["plans"]], [first["plan_id"]])
        self.assertTrue(os.path.isfile(scene_plan_store._plan_file_path(self.project, second["plan_id"])))
        with self.assertRaises(contracts.ScenePlanError) as caught:
            scene_plan_store.load_plan(self.project, second["plan_id"])
        self.assertEqual(caught.exception.code, "PLAN_NOT_FOUND")

    def test_a_failed_plan_write_never_commits_an_index_entry(self):
        plan = self.make_plan("plan_1760000000013_aaaaaaaa")
        original = scene_plan_store._write_json

        def failing(path, value):
            if os.path.basename(path) == f"{plan['plan_id']}.json":
                raise OSError("simulated plan failure")
            return original(path, value)

        with patch.object(scene_plan_store, "_write_json", side_effect=failing):
            with self.assertRaises(OSError):
                scene_plan_store.store_plan(self.project, plan)
        index = scene_plan_store.load_plan_index(self.project)
        self.assertEqual(index["plans"], [])
        with self.assertRaises(contracts.ScenePlanError):
            scene_plan_store.load_plan(self.project, plan["plan_id"])

    def test_concurrent_stores_receive_distinct_monotonic_revisions(self):
        plans = [
            self.make_plan("plan_1760000000021_aaaaaaaa"),
            self.make_plan("plan_1760000000022_bbbbbbbb"),
        ]
        results = []
        errors = []

        def store(plan):
            try:
                results.append(scene_plan_store.store_plan(self.project, plan))
            except Exception as exc:  # pragma: no cover - reported below
                errors.append(exc)

        threads = [threading.Thread(target=store, args=(plan,)) for plan in plans]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(5)
        self.assertFalse(errors)
        self.assertEqual(sorted(item["revision"] for item in results), [1, 2])
        index = scene_plan_store.load_plan_index(self.project)
        self.assertEqual(index["revision"], 2)
        self.assertEqual(len(index["plans"]), 2)
        for plan in plans:
            self.assertEqual(scene_plan_store.load_plan(self.project, plan["plan_id"])["plan_id"], plan["plan_id"])

    def test_next_plan_identity_is_advisory_and_revision_monotonic(self):
        first = scene_plan_store.next_plan_identity(self.project, now_ms=1760000004000, token="abcd1234")
        self.assertEqual(first["plan_id"], "plan_1760000004000_abcd1234")
        self.assertEqual(first["revision"], 1)
        scene_plan_store.store_plan(self.project, self.make_plan(first["plan_id"]), now_ms=1760000004000)
        second = scene_plan_store.next_plan_identity(self.project, now_ms=1760000005000, token="abcd5678")
        self.assertEqual(second["revision"], 2)

    def test_marking_a_plan_stale_updates_the_file_and_index(self):
        plan = self.make_plan("plan_1760000000031_aaaaaaaa")
        scene_plan_store.store_plan(self.project, plan)
        scene_plan_store.mark_plan_status(self.project, plan["plan_id"], "stale")
        loaded = scene_plan_store.load_plan(self.project, plan["plan_id"])
        self.assertEqual(loaded["status"], "stale")
        entry = scene_plan_store.list_plan_summaries(self.project)[0]
        self.assertEqual(entry["status"], "stale")


class PlanStoreCorruptionTests(PlanStoreTestCase):
    def test_a_missing_plan_file_for_an_index_entry_is_rejected(self):
        plan = self.make_plan("plan_1760000000042_aaaaaaaa")
        scene_plan_store.store_plan(self.project, plan)
        os.unlink(scene_plan_store._plan_file_path(self.project, plan["plan_id"]))
        with self.assertRaises(contracts.ScenePlanError) as caught:
            scene_plan_store.load_plan(self.project, plan["plan_id"])
        self.assertEqual(caught.exception.code, "PLAN_NOT_FOUND")

    def test_a_corrupt_plan_file_is_rejected(self):
        plan = self.make_plan("plan_1760000000041_aaaaaaaa")
        scene_plan_store.store_plan(self.project, plan)
        path = scene_plan_store._plan_file_path(self.project, plan["plan_id"])
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("{not json")
        with self.assertRaises(contracts.ScenePlanError) as caught:
            scene_plan_store.load_plan(self.project, plan["plan_id"])
        self.assertEqual(caught.exception.code, "PLAN_NOT_FOUND")

    def test_a_tampered_plan_is_rejected_by_hash_and_validation(self):
        plan = self.make_plan("plan_1760000000051_aaaaaaaa")
        scene_plan_store.store_plan(self.project, plan)
        path = scene_plan_store._plan_file_path(self.project, plan["plan_id"])
        with open(path, "r", encoding="utf-8") as handle:
            stored = json.load(handle)
        stored["compiled"]["scenes"][0]["start_us"] += 1
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(stored, handle)
        with self.assertRaises(contracts.ScenePlanError) as caught:
            scene_plan_store.load_plan(self.project, plan["plan_id"])
        self.assertEqual(caught.exception.code, "PLAN_HASH_MISMATCH")

    def test_a_corrupt_index_is_rejected_and_never_overwritten(self):
        index_path = scene_plan_store.plan_index_path(self.project)
        os.makedirs(os.path.dirname(index_path), exist_ok=True)
        with open(index_path, "w", encoding="utf-8") as handle:
            handle.write("{not json")
        before = open(index_path, "rb").read()
        with self.assertRaises(contracts.ScenePlanError) as caught:
            scene_plan_store.load_plan_index(self.project)
        self.assertEqual(caught.exception.code, "PLAN_NOT_FOUND")
        with self.assertRaises(contracts.ScenePlanError):
            scene_plan_store.store_plan(self.project, self.make_plan("plan_1760000000061_aaaaaaaa"))
        self.assertEqual(open(index_path, "rb").read(), before)

    def test_plan_ids_cannot_escape_the_project(self):
        with self.assertRaises(contracts.ScenePlanError) as caught:
            scene_plan_store.load_plan(self.project, "../../outside")
        self.assertEqual(caught.exception.code, "PLAN_NOT_FOUND")


class PlanStoreRetentionTests(PlanStoreTestCase):
    def test_retention_keeps_current_plus_twenty_and_deletes_old_plans_and_tokens(self):
        first_plan = None
        for index in range(25):
            plan = self.make_plan(f"plan_{1760000001000 + index}_{index:08d}")
            if index == 0:
                first_plan = plan
            scene_plan_store.store_plan(self.project, plan, now_ms=1760000001000 + index)
        index_data = scene_plan_store.load_plan_index(self.project)
        self.assertEqual(len(index_data["plans"]), 21)
        self.assertEqual(index_data["revision"], 25)
        self.assertEqual(index_data["plans"][0]["revision"], 5)
        self.assertEqual(index_data["plans"][-1]["revision"], 25)
        self.assertFalse(os.path.isfile(scene_plan_store._plan_file_path(self.project, first_plan["plan_id"])))
        self.assertTrue(os.path.isfile(scene_plan_store._plan_file_path(self.project, index_data["current_plan_id"])))

    def test_retention_deletes_tokens_for_pruned_plans(self):
        plans = [self.make_plan(f"plan_{1760000002000 + index}_{index:08d}") for index in range(22)]
        scene_plan_store.store_plan(self.project, plans[0])
        token_path = os.path.join(scene_plan_store._tokens_folder(self.project, create=True), "oldtoken.json")
        scene_plan_store._write_json(token_path, {
            "schema_version": 1,
            "plan_id": plans[0]["plan_id"],
            "plan_hash": plans[0]["hashes"]["plan_hash"],
            "base_save_revision": 1,
            "expires_at_ms": 9999999999999,
            "scene_fingerprint": "f" * 64,
        })
        for plan in plans[1:]:
            scene_plan_store.store_plan(self.project, plan)
        self.assertFalse(os.path.isfile(token_path))


class PlanStoreProtectedFileTests(PlanStoreTestCase):
    def test_plan_storage_does_not_touch_protected_project_files(self):
        protected = {
            os.path.join(self.project, "project_audio", "approved_timing.srt"): b"1\n00:00:00,000 --> 00:00:01,000\nline\n",
            os.path.join(self.project, "project_audio", "timing_stems", "approved_words.json"): b"{}",
            os.path.join(self.project, "project_audio", "timing_stems", "stem", "source.wav"): b"audio",
            os.path.join(self.project, "project_audio", "project_audio.wav"): b"main-audio",
            os.path.join(self.project, "vrgdg_builder_session.json"): b'{"builder_save_revision":1}',
            os.path.join(self.project, "builder_segments.srt"): b"1\n00:00:00,000 --> 00:00:01,000\nscene\n",
        }
        for path, data in protected.items():
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "wb") as handle:
                handle.write(data)
        plan = self.make_plan("plan_1760000003001_aaaaaaaa")
        scene_plan_store.store_plan(self.project, plan)
        scene_plan_store.load_plan(self.project, plan["plan_id"])
        scene_plan_store.mark_plan_status(self.project, plan["plan_id"], "stale")
        for path, data in protected.items():
            with open(path, "rb") as handle:
                self.assertEqual(handle.read(), data, path)


if __name__ == "__main__":
    unittest.main()
