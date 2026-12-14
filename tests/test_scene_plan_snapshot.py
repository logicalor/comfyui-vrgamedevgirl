"""Approval-bound word snapshot: midpoint assignment, flags, hashes and accountability validation.

Synthetic cues and word payloads only. No project files, audio or LLM.
"""

import copy
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from builder import scene_plan_snapshot as contracts  # noqa: E402


def cue(start, end, text, stem_id="lead"):
    return {"start": start, "end": end, "text": text, "stem_id": stem_id}


def word(start, end, text):
    return {"start": start, "end": end, "text": text}


def stem(words, basename="lead.words.json", sha="a" * 64):
    return {
        "words": words,
        "words_path_basename": basename,
        "words_file_sha256": sha,
    }


TWO_LINES = [
    cue(0.5, 2.0, "first line"),
    cue(2.2, 3.8, "second line"),
]
TWO_LINE_WORDS = {
    "lead": stem([
        word(0.5, 1.0, "first"),
        word(1.2, 2.0, "line"),
        word(2.2, 3.0, "second"),
        word(3.1, 3.8, "line"),
    ])
}


class BuildSnapshotTests(unittest.TestCase):
    def build(self, cues=None, stems=None, created_at_ms=1760000000000):
        return contracts.build_approved_word_snapshot(
            cues if cues is not None else TWO_LINES,
            stems if stems is not None else TWO_LINE_WORDS,
            "s" * 64,
            created_at_ms,
        )

    def test_basic_structure_and_stable_ids(self):
        snapshot = self.build()
        self.assertEqual(snapshot["schema_version"], 1)
        self.assertEqual(snapshot["approval_srt_hash"], "s" * 64)
        self.assertEqual(snapshot["created_at_ms"], 1760000000000)
        self.assertEqual(snapshot["unassigned_word_count"], 0)
        self.assertEqual([c["source_cue_id"] for c in snapshot["cues"]], ["c0001", "c0002"])
        self.assertEqual([c["index"] for c in snapshot["cues"]], [1, 2])
        first = snapshot["cues"][0]
        self.assertEqual(first["words_status"], "complete")
        self.assertTrue(first["text_agreement"])
        self.assertFalse(first["boundary_conflict"])
        self.assertEqual(
            [w["source_word_id"] for w in first["words"]],
            ["c0001:w0001", "c0001:w0002"],
        )
        self.assertEqual([w["start_us"] for w in first["words"]], [500000, 1200000])
        self.assertRegex(first["words_sha256"], r"^[0-9a-f]{64}$")
        self.assertEqual(snapshot["stem_word_files"][0]["word_count"], 4)

    def test_word_outside_the_audio_duration_is_rejected(self):
        cues = [cue(0.5, 4.0, "first")]
        stems = {"lead": stem([word(0.5, 4.5, "first")])}
        snapshot = self.build(cues, stems)
        with self.assertRaises(contracts.ScenePlanError) as caught:
            contracts.validate_approved_word_snapshot(snapshot, 4_000_000)
        self.assertEqual(caught.exception.code, "WORD_BEYOND_AUDIO")

    def test_repeated_lyric_text_is_assigned_by_time_not_text(self):
        cues = [cue(0, 1.0, "la la"), cue(1.0, 2.0, "la la")]
        stems = {"lead": stem([word(0.1, 0.4, "la"), word(0.5, 0.9, "la"),
                               word(1.1, 1.4, "la"), word(1.5, 1.9, "la")])}
        snapshot = self.build(cues, stems)
        self.assertEqual([c["words_status"] for c in snapshot["cues"]], ["complete", "complete"])
        self.assertEqual(
            [w["start_us"] for w in snapshot["cues"][0]["words"]],
            [100000, 500000],
        )
        self.assertEqual(
            [w["start_us"] for w in snapshot["cues"][1]["words"]],
            [1100000, 1500000],
        )

    def test_a_word_crossing_a_cue_edge_makes_the_receiving_cue_ambiguous(self):
        cues = [cue(0, 1.0, "one"), cue(1.0, 2.0, "two")]
        stems = {"lead": stem([word(0.8, 1.2, "two")])}
        snapshot = self.build(cues, stems)
        # The midpoint 1.0 belongs to the half-open interval of the second cue.
        self.assertEqual(snapshot["cues"][0]["words_status"], "none")
        second = snapshot["cues"][1]
        self.assertTrue(second["boundary_conflict"])
        self.assertEqual(second["words_status"], "ambiguous")

    def test_missing_words_are_none_not_ambiguous(self):
        stems = {"lead": stem([])}
        snapshot = self.build([cue(0, 1.0, "only line")], stems)
        entry = snapshot["cues"][0]
        self.assertEqual(entry["words_status"], "none")
        self.assertIsNone(entry["words_sha256"])
        self.assertFalse(entry["text_agreement"])
        self.assertEqual(snapshot["unassigned_word_count"], 0)

    def test_text_disagreement_is_ambiguous_and_never_repaired(self):
        cues = [cue(0, 1.0, "hello world")]
        stems = {"lead": stem([word(0.1, 0.4, "goodbye"), word(0.5, 0.9, "world")])}
        snapshot = self.build(cues, stems)
        entry = snapshot["cues"][0]
        self.assertFalse(entry["text_agreement"])
        self.assertEqual(entry["words_status"], "ambiguous")
        self.assertEqual([w["text"] for w in entry["words"]], ["goodbye", "world"])

    def test_a_stem_used_by_non_contiguous_lines_counts_unmatched_words(self):
        cues = [
            cue(0, 1.0, "a", "lead"),
            cue(1.0, 2.0, "b", "backing"),
            cue(2.0, 3.0, "a", "lead"),
        ]
        stems = {
            "lead": stem([word(0.1, 0.5, "a"), word(1.1, 1.5, "b"), word(2.1, 2.5, "a")]),
            "backing": stem([word(1.1, 1.5, "b")], "backing.words.json", "b" * 64),
        }
        snapshot = self.build(cues, stems)
        # The lead stem's word at the backing cue's time is unassigned, never moved to another stem.
        self.assertEqual(snapshot["unassigned_word_count"], 1)
        self.assertEqual(
            [c["words_status"] for c in snapshot["cues"]],
            ["complete", "complete", "complete"],
        )
        self.assertEqual([len(c["words"]) for c in snapshot["cues"]], [1, 1, 1])

    def test_snapshot_hash_excludes_an_embedded_hash_field(self):
        snapshot = self.build()
        first = contracts.approved_word_snapshot_sha256(snapshot)
        with_hash = dict(snapshot)
        with_hash["sha256"] = "f" * 64
        self.assertEqual(contracts.approved_word_snapshot_sha256(with_hash), first)

    def test_build_is_deterministic(self):
        self.assertEqual(self.build(), self.build())
        self.assertEqual(
            contracts.approved_word_snapshot_sha256(self.build()),
            contracts.approved_word_snapshot_sha256(self.build()),
        )

    def test_build_rejects_overlap_and_invalid_cues(self):
        with self.assertRaisesRegex(ValueError, "overlaps"):
            self.build([cue(0, 2.0, "a"), cue(1.0, 3.0, "b")])
        with self.assertRaisesRegex(ValueError, "positive duration"):
            self.build([cue(1.0, 1.0, "a")])
        with self.assertRaisesRegex(ValueError, "stem id"):
            self.build([{"start": 0, "end": 1, "text": "a"}])
        with self.assertRaisesRegex(ValueError, "in increasing start order"):
            self.build([cue(1.0, 2.0, "a"), cue(0, 0.5, "b")])


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.snapshot = contracts.build_approved_word_snapshot(
            TWO_LINES, TWO_LINE_WORDS, "s" * 64, 1760000000000
        )

    def assert_code(self, code, snapshot, duration_us=None):
        with self.assertRaises(contracts.ScenePlanError) as caught:
            contracts.validate_approved_word_snapshot(snapshot, duration_us)
        self.assertEqual(caught.exception.code, code)
        return caught.exception

    def test_valid_snapshot_passes(self):
        contracts.validate_approved_word_snapshot(self.snapshot, 4_000_000)

    def test_sub_millisecond_overlap_is_rejected(self):
        cues = [
            {"source_cue_id": "c0001", "index": 1, "start_us": 0, "end_us": 1_000_000,
             "text": "", "stem_id": "lead", "words": []},
            {"source_cue_id": "c0002", "index": 2, "start_us": 999_999, "end_us": 2_000_000,
             "text": "", "stem_id": "lead", "words": []},
        ]
        with self.assertRaises(contracts.ScenePlanError) as caught:
            contracts.validate_cue_sequence(cues)
        self.assertEqual(caught.exception.code, "CUE_OVERLAP")
        self.assertEqual(caught.exception.details["overlap_us"], 1)

    def test_cue_beyond_audio_is_rejected(self):
        error = self.assert_code("CUE_BEYOND_AUDIO", self.snapshot, 3_000_000)
        self.assertEqual(error.details["cue"], 2)

    def test_unsorted_cues_are_rejected(self):
        snapshot = copy.deepcopy(self.snapshot)
        snapshot["cues"] = [snapshot["cues"][1], snapshot["cues"][0]]
        error = self.assert_code("SOURCE_CHANGED", snapshot)
        self.assertEqual(error.details["field"], "cues_unsorted")

    def test_moved_word_breaks_accountability(self):
        snapshot = copy.deepcopy(self.snapshot)
        moved = snapshot["cues"][0]["words"].pop()
        snapshot["cues"][1]["words"].append(moved)
        # Renumber so only the midpoint rule can catch it.
        for position, entry in enumerate(snapshot["cues"][1]["words"], start=1):
            entry["source_word_id"] = contracts.source_word_id("c0002", position)
        self.assert_code("WORDS_INCONSISTENT", snapshot)

    def test_duplicate_word_ids_are_rejected(self):
        snapshot = copy.deepcopy(self.snapshot)
        snapshot["cues"][1]["words"][0]["source_word_id"] = snapshot["cues"][0]["words"][0]["source_word_id"]
        self.assert_code("WORDS_INCONSISTENT", snapshot)

    def test_wrong_unassigned_count_is_rejected(self):
        snapshot = copy.deepcopy(self.snapshot)
        snapshot["unassigned_word_count"] = 1
        self.assert_code("WORDS_INCONSISTENT", snapshot)

    def test_tampered_words_status_is_rejected(self):
        snapshot = copy.deepcopy(self.snapshot)
        snapshot["cues"][0]["words_status"] = "ambiguous"
        self.assert_code("WORDS_INCONSISTENT", snapshot)

    def test_tampered_words_hash_is_rejected(self):
        snapshot = copy.deepcopy(self.snapshot)
        snapshot["cues"][0]["words_sha256"] = "0" * 64
        self.assert_code("WORDS_INCONSISTENT", snapshot)

    def test_duplicate_stem_entry_is_rejected(self):
        snapshot = copy.deepcopy(self.snapshot)
        snapshot["stem_word_files"].append(dict(snapshot["stem_word_files"][0]))
        self.assert_code("WORDS_INCONSISTENT", snapshot)


class ApprovalRevisionTests(unittest.TestCase):
    def revision(self, **overrides):
        values = {
            "srt_hash": "s" * 64,
            "cue_count": 2,
            "default_stem_id": "lead",
            "line_sources": {"1": "backing", "0": "lead"},
            "approved_at_ms": 1760000000000,
            "stem_sources": [
                {"stem_id": "lead", "audio_source_hash": "a" * 64, "words_file_sha256": "w" * 64},
                {"stem_id": "backing", "audio_source_hash": "b" * 64, "words_file_sha256": None},
            ],
            "word_snapshot_sha256": "x" * 64,
        }
        values.update(overrides)
        return contracts.compute_approval_revision(**values)

    def test_revision_is_content_derived_and_order_independent(self):
        self.assertEqual(self.revision(), self.revision())
        reversed_stems = [
            {"stem_id": "backing", "audio_source_hash": "b" * 64, "words_file_sha256": None},
            {"stem_id": "lead", "audio_source_hash": "a" * 64, "words_file_sha256": "w" * 64},
        ]
        self.assertEqual(self.revision(), self.revision(stem_sources=reversed_stems))
        self.assertRegex(self.revision(), r"^[0-9a-f]{64}$")

    def test_reapproval_time_changes_the_revision(self):
        self.assertNotEqual(self.revision(), self.revision(approved_at_ms=1760000000001))

    def test_words_and_srt_and_stems_change_the_revision(self):
        base = self.revision()
        self.assertNotEqual(base, self.revision(word_snapshot_sha256="y" * 64))
        self.assertNotEqual(base, self.revision(srt_hash="t" * 64))
        self.assertNotEqual(base, self.revision(cue_count=3))
        changed_stems = [
            {"stem_id": "lead", "audio_source_hash": "a" * 64, "words_file_sha256": "z" * 64},
        ]
        self.assertNotEqual(base, self.revision(stem_sources=changed_stems))


class SourceSnapshotHashTests(unittest.TestCase):
    def setUp(self):
        word_snapshot = contracts.build_approved_word_snapshot(
            TWO_LINES, TWO_LINE_WORDS, "s" * 64, 1760000000000
        )
        self.approval = {
            "approval_revision": "r" * 64,
            "approved_at_ms": 1760000000000,
            "srt_hash": "s" * 64,
            "cue_count": 2,
            "default_stem_id": "lead",
            "line_sources": {"0": "lead"},
            "stem_sources": [{
                "stem_id": "lead",
                "label": "Lead vocal",
                "role": "lead_vocal",
                "audio_source_hash": "a" * 64,
                "words_file_sha256": "w" * 64,
                "cue_ids": ["c0001", "c0002"],
            }],
            "word_snapshot_sha256": contracts.approved_word_snapshot_sha256(word_snapshot),
        }
        self.audio = {"content_sha256": "c" * 64, "duration_us": 4_000_000, "sample_rate": 44100}
        self.snapshot = contracts.build_source_snapshot(self.approval, word_snapshot, self.audio)

    def test_snapshot_shape_and_flags(self):
        self.assertEqual(self.snapshot["approval"]["revision"], "r" * 64)
        self.assertEqual(self.snapshot["audio"]["duration_us"], 4_000_000)
        self.assertEqual(self.snapshot["cues"][0]["stem_label"], "Lead vocal")
        self.assertTrue(all(self.snapshot["validation"].values()))

    def test_hash_ignores_display_only_fields(self):
        before = contracts.source_snapshot_hash(self.snapshot)
        snapshot = copy.deepcopy(self.snapshot)
        snapshot["approval"]["stem_sources"][0]["label"] = "Renamed vocal"
        snapshot["cues"][0]["stem_label"] = "Renamed vocal"
        snapshot["audio"]["path_basename"] = "renamed.wav"
        self.assertEqual(contracts.source_snapshot_hash(snapshot), before)

    def test_hash_tracks_content_identity(self):
        before = contracts.source_snapshot_hash(self.snapshot)
        changed_audio = copy.deepcopy(self.snapshot)
        changed_audio["audio"]["content_sha256"] = "d" * 64
        self.assertNotEqual(contracts.source_snapshot_hash(changed_audio), before)
        changed_words = copy.deepcopy(self.snapshot)
        changed_words["cues"][0]["words"][0]["text"] = "changed"
        self.assertNotEqual(contracts.source_snapshot_hash(changed_words), before)
        changed_duration = copy.deepcopy(self.snapshot)
        changed_duration["audio"]["duration_us"] = 5_000_000
        self.assertNotEqual(contracts.source_snapshot_hash(changed_duration), before)


if __name__ == "__main__":
    unittest.main()
