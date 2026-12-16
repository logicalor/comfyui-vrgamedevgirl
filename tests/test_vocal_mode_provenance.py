"""Timing provenance: a fresh approval records the mix SHA-256, and only that can make a binding verified.

Exercises the real `approve_timing` write path (no stubbed approval dicts), then reads it back through
`scene_plan_store.load_planned_source` and `audio_affect_speech.approved_cues`. Run with::

    python -m pytest tests/test_vocal_mode_provenance.py -q
"""

import hashlib
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
TESTS = ROOT / "tests"
for entry in (str(TESTS),):
    if entry not in sys.path:
        sys.path.insert(0, entry)

from test_builder_timing_stems import TimingStemTestCase, TWO_LINES, timing_stems, write_wav  # noqa: E402

import importlib  # noqa: E402

_pkg = "vrgdg_timing_pkg"
vm = importlib.import_module(f"{_pkg}.builder.audio_affect_speech")
scene_plan_store = importlib.import_module(f"{_pkg}.builder.scene_plan_store")


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class ApprovalProvenanceTests(TimingStemTestCase):
    def approve_two_lines(self, **extra):
        stem = self.add_stem()
        self.add_timing(stem["id"])
        return timing_stems.approve_timing({"project_folder": self.project, "stem_id": stem["id"], **extra})

    def manifest_path(self):
        return os.path.join(timing_stems.timing_stems_folder(self.project), timing_stems.MANIFEST_NAME)

    def persisted_approval(self):
        manifest = timing_stems.load_manifest(self.project)
        return manifest["approval"]

    def test_a_fresh_approval_records_the_mix_fingerprint(self):
        result = self.approve_two_lines()
        expected = sha256_file(self.main_audio)
        self.assertEqual(result["main_audio_sha256"], expected)
        persisted = self.persisted_approval()
        self.assertEqual(persisted["main_audio_sha256"], expected)
        self.assertEqual(persisted["main_audio_size_bytes"], os.path.getsize(self.main_audio))
        self.assertEqual(persisted["main_audio_basename"], os.path.basename(self.main_audio))
        self.assertEqual(result["main_audio_provenance_warning"], "")

    def test_a_main_audio_change_during_approval_aborts(self):
        stem = self.add_stem()
        self.add_timing(stem["id"])
        real_hash = timing_stems._hash_file
        calls = {"n": 0}

        def flaky(path):
            if os.path.abspath(path) == os.path.abspath(self.main_audio):
                calls["n"] += 1
                return "a" * 64 if calls["n"] == 1 else "b" * 64
            return real_hash(path)

        with patch.object(timing_stems, "_hash_file", side_effect=flaky):
            with pytest.raises(ValueError) as caught:
                timing_stems.approve_timing({"project_folder": self.project, "stem_id": stem["id"]})
        self.assertIn("main audio changed", str(caught.value))
        self.assertIsNone(timing_stems.load_manifest(self.project)["approval"],
                          "a failed provenance check must leave no approval behind")

    def test_an_unreadable_audio_saves_no_fingerprint_and_warns(self):
        stem = self.add_stem()
        self.add_timing(stem["id"])
        real_hash = timing_stems._hash_file

        def unreadable(path):
            if os.path.abspath(path) == os.path.abspath(self.main_audio):
                raise OSError("simulated read failure")
            return real_hash(path)

        with patch.object(timing_stems, "_hash_file", side_effect=unreadable):
            result = timing_stems.approve_timing({"project_folder": self.project, "stem_id": stem["id"]})
        self.assertIsNone(result["main_audio_sha256"])
        self.assertIn("no main-audio fingerprint", result["main_audio_provenance_warning"])
        self.assertIn(result["main_audio_provenance_warning"], result["warnings"])
        self.assertIsNone(self.persisted_approval()["main_audio_sha256"])

    def test_the_snapshot_carries_the_fingerprint_and_the_binding_is_verified(self):
        result = self.approve_two_lines()
        snapshot = scene_plan_store.load_planned_source(self.project)
        self.assertEqual(snapshot["approval"]["main_audio_sha256"], result["main_audio_sha256"])
        approved = vm.approved_cues(self.project)
        self.assertTrue(approved["available"])
        self.assertEqual(approved["source"], "timing_stems_snapshot")
        self.assertEqual(approved["binding"], "verified",
                         "a fingerprint recorded at approval time and still matching proves the binding")

    def test_replacing_the_audio_makes_the_approval_stale(self):
        result = self.approve_two_lines()
        write_wav(self.main_audio, 4.0, value=b"\x05\x00\x06\x00")  # same duration, different bytes
        approved = vm.approved_cues(self.project)
        self.assertEqual(approved["binding"], "stale")
        self.assertTrue(approved["stale"])
        self.assertEqual(approved["cues"], [], "a fingerprint mismatch withholds the cues")
        self.assertIn("no longer matches", approved["reason"])
        self.assertNotEqual(sha256_file(self.main_audio), result["main_audio_sha256"])

    def test_a_legacy_approval_stays_unverified_and_is_never_upgraded(self):
        self.approve_two_lines()
        manifest = timing_stems.load_manifest(self.project)
        approval = dict(manifest["approval"])
        approval.pop("main_audio_sha256")
        approval.pop("main_audio_size_bytes")
        approval.pop("main_audio_basename")
        manifest["approval"] = approval
        timing_stems._save_manifest(self.project, manifest)
        before = sha256_file(self.manifest_path())

        approved = vm.approved_cues(self.project)
        self.assertEqual(approved["binding"], "unverified")
        self.assertIn("re-approve", approved["reason"].lower())
        self.assertEqual(before, sha256_file(self.manifest_path()),
                         "reading an approval must never write a fingerprint back")
        self.assertNotIn("main_audio_sha256", timing_stems.load_manifest(self.project)["approval"])

    def test_the_real_loader_carries_the_approved_mix_duration(self):
        """Finding (2): the snapshot used to drop this field, so the legacy duration guard could never fire."""
        result = self.approve_two_lines()
        snapshot = scene_plan_store.load_planned_source(self.project)
        self.assertEqual(snapshot["approval"]["main_audio_duration_seconds"], 4.0)
        self.assertEqual(result["main_audio_duration_seconds"], 4.0)
        # Provenance is not part of the cue/audio content identity, so the snapshot hash is unchanged from a
        # snapshot built for the same cues and audio.
        from vrgdg_timing_pkg.builder import scene_plan_snapshot as contracts
        stripped = json.loads(json.dumps(snapshot))
        stripped["approval"].pop("main_audio_duration_seconds")
        stripped["approval"].pop("main_audio_sha256")
        self.assertEqual(contracts.source_snapshot_hash(stripped), contracts.source_snapshot_hash(snapshot))

    def test_a_legacy_approval_with_duration_only_proves_a_duration_change(self):
        """A pre-provenance approval keeps a duration; a different-length audio is provably other audio."""
        self.approve_two_lines()
        manifest = timing_stems.load_manifest(self.project)
        approval = dict(manifest["approval"])
        for key in ("main_audio_sha256", "main_audio_size_bytes", "main_audio_basename"):
            approval.pop(key, None)
        approval["main_audio_duration_seconds"] = 4.0
        manifest["approval"] = approval
        timing_stems._save_manifest(self.project, manifest)

        legacy = vm.approved_cues(self.project)
        self.assertEqual(legacy["binding"], "unverified", "a duration alone never proves the bytes")

        write_wav(self.main_audio, 8.0, value=b"\x07\x00\x08\x00")  # different length
        changed = vm.approved_cues(self.project)
        self.assertTrue(changed["stale"])
        self.assertEqual(changed["binding"], "stale")
        self.assertEqual(changed["cues"], [])
        self.assertIn("4.0", changed["reason"])
        self.assertIn("8.0", changed["reason"])

    def test_a_stale_approval_withholds_the_saved_cue_map_too(self):
        """Finding (3): a proven-stale approval must not fall through to the unverified map."""
        self.approve_two_lines()
        # A saved cue map exists for the same project, which the fallback would otherwise use.
        session_path = os.path.join(self.project, "vrgdg_builder_session.json")
        session = json.load(open(session_path))
        session["segments"] = [{"id": "seg_1", "start": 0.0, "end": 4.0, "lyric_cue_map": [
            {"type": "vocal", "text": "a line", "start": 0.0, "end": 4.0,
             "vocal_start": 0.5, "vocal_end": 3.5},
        ]}]
        with open(session_path, "w") as handle:
            json.dump(session, handle)

        self.assertTrue(vm._builder_cues(self.project), "the map is there and would otherwise be used")

        write_wav(self.main_audio, 4.0, value=b"\x09\x00\x0a\x00")  # same length, different bytes
        approved = vm.approved_cues(self.project)
        self.assertTrue(approved["stale"])
        self.assertFalse(approved["available"])
        self.assertEqual(approved["binding"], "stale")
        self.assertEqual(approved["source"], "timing_stems_snapshot",
                         "the stale approval is reported, not the map")
        self.assertEqual(approved["cues"], [], "no cue content from either source reaches the planner")
        self.assertIn("not the saved lyric cue map either", approved["reason"])

    def test_a_missing_fingerprint_on_the_snapshot_is_unverified_too(self):
        """Even a snapshot without the provenance field cannot imply a verified binding."""
        self.approve_two_lines()
        snapshot = scene_plan_store.load_planned_source(self.project)
        snapshot = json.loads(json.dumps(snapshot))
        snapshot["approval"].pop("main_audio_sha256", None)
        with patch.object(scene_plan_store, "load_planned_source", return_value=snapshot):
            approved = vm.approved_cues(self.project)
        self.assertEqual(approved["binding"], "unverified")
        self.assertIn("Measurements remain available", approved["reason"])


if __name__ == "__main__":
    pytest.main([__file__, "-q"])
