"""Vocal timing stems: upload metadata, SRT generation and validation, line-by-line approval and apply."""

import ast
import hashlib
import importlib
import json
import os
import sys
import tempfile
import threading
import types
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def _load_modules():
    """Import timing_stems and builder.audio without starting ComfyUI (folder_paths stub, stand-in package)."""
    stubbed = "folder_paths" not in sys.modules
    if stubbed:
        sys.modules["folder_paths"] = types.SimpleNamespace(
            get_output_directory=lambda: tempfile.gettempdir(),
            get_input_directory=lambda: tempfile.gettempdir(),
            get_temp_directory=lambda: tempfile.gettempdir(),
        )
    package_name = "vrgdg_timing_pkg"
    if package_name not in sys.modules:
        package = types.ModuleType(package_name)
        package.__path__ = [str(ROOT)]
        sys.modules[package_name] = package
    try:
        timing = importlib.import_module(f"{package_name}.builder.timing_stems")
        # Import the Builder's SRT path now so the stub is only needed during this import.
        audio = importlib.import_module(f"{package_name}.builder.audio")
    finally:
        if stubbed:
            sys.modules.pop("folder_paths", None)
    return timing, audio


timing_stems, builder_audio = _load_modules()
whisperx_alignment = importlib.import_module("vrgdg_timing_pkg.general.whisperx_alignment")
ROUTES_SOURCE = (ROOT / "builder" / "routes.py").read_text(encoding="utf-8")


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
    """A timestamped lyrics payload: each line is ``(start, end, text, [(word, start, end), ...])``."""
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


class TimingStemTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.project = os.path.join(self._tmp.name, "project")
        os.makedirs(os.path.join(self.project, "project_audio"), exist_ok=True)
        self.main_audio = write_wav(os.path.join(self.project, "project_audio", "project_audio.wav"), 4.0)
        # The Builder session is what names the active main audio; duration checks must follow it, not a scan.
        with open(os.path.join(self.project, "vrgdg_builder_session.json"), "w", encoding="utf-8") as handle:
            json.dump({"audio_path": self.main_audio}, handle)
        self.stem_audio = write_wav(os.path.join(self._tmp.name, "vocals.wav"), 1.0)

    def add_stem(self, label="Lead vocal", role="lead_vocal", source=None, **extra):
        return timing_stems.import_timing_stem({
            "project_folder": self.project,
            "label": label,
            "role": role,
            "source_path": source or self.stem_audio,
            **extra,
        })["stem"]

    def add_timing(self, stem_id, data=None):
        return timing_stems.save_timing_result({
            "project_folder": self.project,
            "stem_id": stem_id,
            "payload": data or TWO_LINES,
            "duration_seconds": 4.0,
            "settings": {"segment_mode": "exact_reference_lines", "language": "english"},
        })

    def approve(self, stem_id, **extra):
        return timing_stems.approve_timing({"project_folder": self.project, "stem_id": stem_id, **extra})

    def main_audio_bytes(self):
        with open(self.main_audio, "rb") as handle:
            return handle.read()


class UploadMetadataTests(TimingStemTestCase):
    def test_stem_metadata_is_recorded_and_the_main_audio_is_untouched(self):
        before = self.main_audio_bytes()
        record = self.add_stem()
        self.assertTrue(os.path.isfile(record["file_path"]))
        self.assertEqual(record["role"], "lead_vocal")
        self.assertEqual(record["review_status"], "no_timing")
        self.assertTrue(record["estimated"])
        self.assertAlmostEqual(record["duration_seconds"], 1.0, places=2)
        self.assertEqual(record["sample_rate"], 44100)
        with open(record["file_path"], "rb") as handle:
            self.assertEqual(record["source_hash"], hashlib.sha256(handle.read()).hexdigest())
        self.assertEqual(self.main_audio_bytes(), before)
        self.assertIn(os.path.join("project_audio", "timing_stems"), record["file_path"])

        manifest = timing_stems.load_manifest(self.project)
        self.assertEqual([stem["id"] for stem in manifest["stems"]], [record["id"]])
        self.assertEqual(manifest["approval"], None)

    def test_an_existing_stem_is_not_overwritten_without_an_explicit_replace(self):
        first = self.add_stem()
        with open(first["file_path"], "rb") as handle:
            original = handle.read()
        other = write_wav(os.path.join(self._tmp.name, "other.wav"), 2.0, value=b"\x05\x00\x06\x00")
        with self.assertRaises(ValueError) as caught:
            self.add_stem(source=other)
        self.assertIn("already exists", str(caught.exception))
        with open(first["file_path"], "rb") as handle:
            self.assertEqual(handle.read(), original)

        replaced = self.add_stem(source=other, replace=True)
        self.assertEqual(replaced["id"], first["id"])
        self.assertAlmostEqual(replaced["duration_seconds"], 2.0, places=2)
        self.assertNotEqual(replaced["source_hash"], first["source_hash"])

    def test_replacing_audio_marks_the_saved_timing_stale(self):
        record = self.add_stem()
        self.add_timing(record["id"])
        other = write_wav(os.path.join(self._tmp.name, "other.wav"), 2.0, value=b"\x05\x00\x06\x00")
        replaced = self.add_stem(source=other, replace=True)
        self.assertTrue(replaced["timing"]["stale"])
        self.assertEqual(replaced["review_status"], "needs_review")

    def test_unknown_roles_are_rejected_and_a_blank_label_falls_back_to_the_file_name(self):
        with self.assertRaises(ValueError):
            self.add_stem(role="drums")
        record = timing_stems.import_timing_stem({
            "project_folder": self.project, "label": "   ", "role": "lead_vocal", "source_path": self.stem_audio,
        })["stem"]
        self.assertEqual(record["label"], "vocals")


class SrtGenerationAndValidationTests(TimingStemTestCase):
    def test_payload_builds_a_valid_estimated_srt_and_word_payload(self):
        record = self.add_stem()
        result = self.add_timing(record["id"])
        self.assertEqual([(cue["start"], cue["end"]) for cue in result["cues"]], [(0.5, 2.0), (2.2, 3.8)])
        self.assertIn("first line", result["srt_text"])
        self.assertTrue(result["estimated"])
        self.assertIn("Estimated", result["estimated_note"])
        saved = timing_stems.load_manifest(self.project)["stems"][0]
        self.assertEqual(saved["review_status"], "needs_review")
        self.assertEqual(saved["timing"]["model_name"], "large-v3")
        self.assertEqual(saved["timing"]["segment_mode"], "exact_reference_lines")
        self.assertTrue(saved["timing"]["estimated"])
        self.assertFalse(saved["timing"]["exact"])
        self.assertTrue(os.path.isfile(saved["timing"]["words_path"]))
        self.assertEqual(saved["timing"]["cue_count"], 2)

    def test_overlapping_or_reversed_cues_are_rejected_even_when_supplied_as_srt(self):
        record = self.add_stem()
        bad = "1\n00:00:00,000 --> 00:00:04,000\none\n\n2\n00:00:03,000 --> 00:00:05,000\ntwo\n"
        with self.assertRaises(ValueError) as caught:
            timing_stems.save_timing_result({
                "project_folder": self.project, "stem_id": record["id"], "srt_text": bad, "duration_seconds": 5.0,
            })
        self.assertIn("overlaps", str(caught.exception))
        saved = timing_stems.load_manifest(self.project)["stems"][0]
        self.assertEqual(saved["review_status"], "error")
        self.assertIn("overlaps", saved["last_error"])

        reversed_cue = "1\n00:00:02,000 --> 00:00:02,500\na\n\n2\n00:00:03,000 --> 00:00:03,000\nb\n"
        with self.assertRaises(ValueError):
            timing_stems.save_timing_result({
                "project_folder": self.project, "stem_id": record["id"], "srt_text": reversed_cue,
            })

    def test_validate_cues_accepts_touching_boundaries_and_flags_bad_times(self):
        cues = [
            {"index": 1, "start": 0.0, "end": 1.0, "text": "a"},
            {"index": 2, "start": 1.0, "end": 2.0, "text": "b"},
        ]
        self.assertTrue(timing_stems.validate_cues(cues)["ok"])
        self.assertFalse(timing_stems.validate_cues([])["ok"])
        self.assertFalse(timing_stems.validate_cues([{"start": "x", "end": 1.0}])["ok"])
        self.assertFalse(timing_stems.validate_cues([{"start": 0.0, "end": float("inf")}])["ok"])
        self.assertFalse(timing_stems.validate_cues([{"start": 2.0, "end": 1.0}])["ok"])

    def test_edited_srt_is_validated_before_it_is_saved(self):
        record = self.add_stem()
        self.add_timing(record["id"])
        good = "1\n00:00:00,400 --> 00:00:02,000\nfirst line\n\n2\n00:00:02,200 --> 00:00:03,700\nsecond line\n"
        reviewed = timing_stems.save_review({
            "project_folder": self.project, "stem_id": record["id"], "srt_text": good,
        })
        self.assertEqual([(cue["start"], cue["end"]) for cue in reviewed["cues"]], [(0.4, 2.0), (2.2, 3.7)])
        self.assertTrue(reviewed["stem"]["timing"]["edited"])
        bad = "1\n00:00:02,000 --> 00:00:01,000\nnope\n"
        with self.assertRaises(ValueError):
            timing_stems.save_review({"project_folder": self.project, "stem_id": record["id"], "srt_text": bad})


class WhisperModelTests(TimingStemTestCase):
    def test_selected_model_is_saved_and_default_is_unchanged(self):
        record = self.add_stem()
        result = timing_stems.save_timing_result({
            "project_folder": self.project,
            "stem_id": record["id"],
            "payload": TWO_LINES,
            "model_name": "small",
            "duration_seconds": 4.0,
        })
        self.assertEqual(result["stem"]["timing"]["model_name"], "small")
        state = timing_stems.timing_stems_state({"project_folder": self.project})
        self.assertEqual(state["model_name"], "large-v3")
        self.assertIn("small", state["model_options"])

    def test_unknown_model_is_rejected(self):
        record = self.add_stem()
        with self.assertRaisesRegex(ValueError, "Unsupported Whisper model"):
            timing_stems.save_timing_result({
                "project_folder": self.project,
                "stem_id": record["id"],
                "payload": TWO_LINES,
                "model_name": "not-a-model",
            })


class MultipleStemApprovalTests(TimingStemTestCase):
    def setUp(self):
        super().setUp()
        self.lead = self.add_stem("Lead vocal", "lead_vocal")
        self.backing = self.add_stem("Backing vocal", "backing_vocal", source=write_wav(os.path.join(self._tmp.name, "backing.wav"), 1.0, value=b"\x03\x00\x04\x00"))
        self.add_timing(self.lead["id"])
        shifted = payload(
            (0.6, 2.1, "first line", [("first", 0.6, 1.1), ("line", 1.3, 2.1)]),
            (2.3, 3.9, "second line", [("second", 2.3, 3.1), ("line", 3.2, 3.9)]),
        )
        self.add_timing(self.backing["id"], shifted)

    def test_one_line_can_be_approved_from_a_different_stem(self):
        result = self.approve(self.lead["id"], line_sources={1: self.backing["id"]})
        self.assertTrue(result["approved"])
        cues = result["cues"]
        self.assertEqual((cues[0]["start"], cues[0]["end"]), (0.5, 2.0))
        self.assertEqual((cues[1]["start"], cues[1]["end"]), (2.3, 3.9))
        self.assertEqual(cues[1]["stem_id"], self.backing["id"])
        manifest = timing_stems.load_manifest(self.project)
        self.assertEqual(manifest["approval"]["default_stem_id"], self.lead["id"])
        self.assertEqual(manifest["approval"]["line_sources"], {"1": self.backing["id"]})
        self.assertTrue(manifest["approval"]["estimated"])
        with open(manifest["approval"]["srt_path"], "r", encoding="utf-8") as handle:
            self.assertIn("00:00:02,300 --> 00:00:03,900", handle.read())

    def test_stems_with_different_line_counts_cannot_be_mixed(self):
        third = self.add_stem("Other vocal", "other", source=write_wav(os.path.join(self._tmp.name, "third.wav"), 1.0, value=b"\x07\x00\x08\x00"))
        one_line = payload((1.0, 2.0, "only line", [("only", 1.0, 1.5), ("line", 1.6, 2.0)]))
        self.add_timing(third["id"], one_line)
        with self.assertRaises(ValueError) as caught:
            self.approve(self.lead["id"], line_sources={0: third["id"]})
        self.assertIn("same reference lyrics", str(caught.exception))

    def test_word_splitting_boundary_is_flagged_and_needs_acknowledgement(self):
        split = payload(
            (0.5, 2.0, "first line", [("first", 0.5, 1.0), ("line", 1.6, 2.4)]),
            (2.6, 3.8, "second line", [("second", 2.6, 3.1), ("line", 3.2, 3.8)]),
        )
        self.add_timing(self.lead["id"], split)
        approved = self.approve(self.lead["id"])
        self.assertEqual(len(approved["conflicts"]), 1)
        self.assertEqual(approved["conflicts"][0]["word"], "line")
        cues_before = [(cue["start"], cue["end"]) for cue in approved["cues"]]
        with self.assertRaises(ValueError) as caught:
            timing_stems.apply_approved_timing({"project_folder": self.project, "mode": "create", "confirm": True})
        self.assertIn("acknowledge", str(caught.exception))
        applied = timing_stems.apply_approved_timing({
            "project_folder": self.project, "mode": "create", "confirm": True, "acknowledge_conflicts": True,
        })
        self.assertEqual([(scene["start"], scene["end"]) for scene in applied["segments"]], cues_before)
        self.assertEqual(len(applied["conflicts"]), 1)


class ApplyTests(TimingStemTestCase):
    def setUp(self):
        super().setUp()
        self.stem = self.add_stem()
        self.add_timing(self.stem["id"])
        self.approve(self.stem["id"])

    def test_apply_requires_explicit_confirmation(self):
        with self.assertRaises(ValueError) as caught:
            timing_stems.apply_approved_timing({"project_folder": self.project, "mode": "create"})
        self.assertIn("Confirm", str(caught.exception))
        self.assertFalse(os.path.isfile(os.path.join(self.project, "builder_segments.srt")))

    def test_regenerating_timing_after_approval_marks_the_approval_stale(self):
        self.add_timing(self.stem["id"])
        manifest = timing_stems.load_manifest(self.project)
        self.assertTrue(manifest["approval"]["stale"])
        self.assertIn("stale", manifest["approval"]["stale_reason"])
        with self.assertRaises(ValueError) as caught:
            timing_stems.preview_apply({"project_folder": self.project, "mode": "create"})
        self.assertIn("stale", str(caught.exception))
        self.approve(self.stem["id"])
        self.assertFalse(timing_stems.load_manifest(self.project)["approval"].get("stale"))
        self.assertTrue(timing_stems.apply_approved_timing({
            "project_folder": self.project, "mode": "create", "confirm": True,
        })["applied"])

    def test_create_scenes_uses_the_existing_srt_import_and_keeps_the_main_audio(self):
        before = self.main_audio_bytes()
        result = timing_stems.apply_approved_timing({"project_folder": self.project, "mode": "create", "confirm": True})
        self.assertTrue(result["applied"])
        self.assertTrue(result["timing_frozen"])
        self.assertEqual([(scene["start"], scene["end"]) for scene in result["segments"]], [(0.5, 2.0), (2.2, 3.8)])
        self.assertEqual([scene["label"] for scene in result["segments"]], ["first line", "second line"])
        self.assertEqual([scene["source"] for scene in result["segments"]], ["srt", "srt"])
        self.assertEqual(self.main_audio_bytes(), before)
        # Apply parses only; the project SRT is written after the session commit.
        self.assertFalse(os.path.isfile(os.path.join(self.project, "builder_segments.srt")))
        committed = timing_stems.commit_approved_srt({"project_folder": self.project})
        self.assertEqual(committed["scene_count"], 2)
        with open(os.path.join(self.project, "builder_segments.srt"), "r", encoding="utf-8") as handle:
            text = handle.read()
        self.assertIn("00:00:00,500 --> 00:00:02,000", text)
        self.assertIn("00:00:02,200 --> 00:00:03,800", text)

    def test_realign_moves_boundaries_and_keeps_scene_content(self):
        scenes = [
            {"id": "a", "start": 0.0, "end": 1.0, "label": "Scene 1", "t2i_prompt": "a castle", "ref_image_path": "/x/a.png",
             "lyric_text": "first line", "image_history": ["/x/history.png"]},
            {"id": "b", "start": 1.0, "end": 2.5, "label": "Scene 2", "i2v_prompt": "wind", "lyric_text": "second line"},
        ]
        preview = timing_stems.preview_apply({
            "project_folder": self.project, "mode": "realign", "segments": scenes,
        })
        self.assertEqual(preview["cue_count"], 2)
        self.assertEqual([change["id"] for change in preview["changes"]], ["a", "b"])
        self.assertEqual(preview["changes"][0]["previous_end"], 1.0)

        result = timing_stems.apply_approved_timing({
            "project_folder": self.project, "mode": "realign", "segments": scenes, "confirm": True,
        })
        self.assertEqual([scene["id"] for scene in result["segments"]], ["a", "b"])
        self.assertEqual([(scene["start"], scene["end"]) for scene in result["segments"]], [(0.5, 2.0), (2.2, 3.8)])
        self.assertEqual(result["segments"][0]["t2i_prompt"], "a castle")
        self.assertEqual(result["segments"][0]["ref_image_path"], "/x/a.png")
        self.assertEqual(result["segments"][0]["image_history"], ["/x/history.png"])
        self.assertEqual(result["segments"][1]["i2v_prompt"], "wind")
        self.assertEqual(sorted(result["changed_ids"]), ["a", "b"])

    def test_create_over_existing_scenes_needs_an_explicit_replace_acknowledgement(self):
        scenes = [{"id": "a", "start": 0.0, "end": 1.0, "t2i_prompt": "keep me"}]
        with self.assertRaises(ValueError) as caught:
            timing_stems.apply_approved_timing({
                "project_folder": self.project, "mode": "create", "segments": scenes, "confirm": True,
            })
        self.assertIn("replaces the 1 current scene", str(caught.exception))
        result = timing_stems.apply_approved_timing({
            "project_folder": self.project, "mode": "create", "segments": scenes, "confirm": True,
            "acknowledge_replace": True,
        })
        self.assertTrue(result["applied"])

    def test_realign_refuses_a_different_scene_count_and_writes_nothing(self):
        scenes = [{"id": "a", "start": 0.0, "end": 4.0, "t2i_prompt": "keep"}]
        before = self.main_audio_bytes()
        with self.assertRaises(ValueError) as caught:
            timing_stems.apply_approved_timing({
                "project_folder": self.project, "mode": "realign", "segments": scenes, "confirm": True,
            })
        self.assertIn("timeline has 1 scene", str(caught.exception))
        self.assertEqual(self.main_audio_bytes(), before)
        audio = timing_stems.load_manifest(self.project)
        self.assertIsNotNone(audio["approval"])


class NoStemCompatibilityTests(TimingStemTestCase):
    def test_reading_a_project_with_no_stems_is_empty_and_creates_nothing(self):
        folder = os.path.join(self.project, "project_audio", "timing_stems")
        self.assertFalse(os.path.isdir(folder))
        state = timing_stems.timing_stems_state({"project_folder": self.project})
        self.assertTrue(state["ok"])
        self.assertFalse(state["exists"])
        self.assertEqual(state["stems"], [])
        self.assertIsNone(state["approval"])
        self.assertFalse(os.path.isdir(folder))
        self.assertFalse(os.path.isfile(os.path.join(folder, "timing_stems.json")))
        empty = timing_stems.timing_stems_state({"project_folder": ""})
        self.assertEqual(empty["stems"], [])

    def test_apply_without_an_approval_changes_nothing(self):
        with self.assertRaises(ValueError) as caught:
            timing_stems.apply_approved_timing({"project_folder": self.project, "mode": "create", "confirm": True})
        self.assertIn("approved", str(caught.exception))
        self.assertFalse(os.path.isfile(os.path.join(self.project, "builder_segments.srt")))

    def test_existing_project_srt_is_not_touched_until_the_commit(self):
        srt_path = os.path.join(self.project, "builder_segments.srt")
        with open(srt_path, "w", encoding="utf-8") as handle:
            handle.write("1\n00:00:00,000 --> 00:00:04,000\nExisting scene\n")
        record = self.add_stem()
        self.add_timing(record["id"])
        self.approve(record["id"])
        with open(srt_path, "r", encoding="utf-8") as handle:
            self.assertIn("Existing scene", handle.read())
        timing_stems.apply_approved_timing({"project_folder": self.project, "mode": "create", "confirm": True})
        with open(srt_path, "r", encoding="utf-8") as handle:
            self.assertIn("Existing scene", handle.read())
        timing_stems.commit_approved_srt({"project_folder": self.project})
        with open(srt_path, "r", encoding="utf-8") as handle:
            self.assertNotIn("Existing scene", handle.read())


class ActiveAudioPathTests(TimingStemTestCase):
    def test_duration_follows_the_session_audio_not_a_directory_scan(self):
        # A longer decoy in project_audio must not win; the session names the 4 s main audio.
        write_wav(os.path.join(self.project, "project_audio", "project_audio_backup.wav"), 10.0)
        self.assertAlmostEqual(timing_stems._main_audio_duration(self.project, {}), 4.0, places=2)

    def test_request_audio_path_wins_over_the_session(self):
        other = write_wav(os.path.join(self._tmp.name, "other_main.wav"), 2.5)
        self.assertAlmostEqual(
            timing_stems._main_audio_duration(self.project, {"audio_path": other}), 2.5, places=2,
        )

    def test_current_duration_is_only_the_fallback(self):
        session_path = os.path.join(self.project, "vrgdg_builder_session.json")
        with open(session_path, "w", encoding="utf-8") as handle:
            json.dump({"audio_path": os.path.join(self.project, "missing_audio.wav")}, handle)
        self.assertEqual(
            timing_stems._main_audio_duration(self.project, {"main_audio_duration_seconds": 7.5}), 7.5,
        )
        self.assertIsNone(timing_stems._main_audio_duration(self.project, {}))
        self.assertAlmostEqual(timing_stems._main_audio_duration(self.project, {"audio_path": self.main_audio}), 4.0, places=2)


class ExpectedSourceHashTests(TimingStemTestCase):
    def test_result_is_rejected_when_the_stem_changed_during_generation(self):
        first = self.add_stem("Lead vocal", "lead_vocal")
        expected_hash = first["source_hash"]
        other = write_wav(os.path.join(self._tmp.name, "replacement.wav"), 2.0, value=b"\x07\x00\x08\x00")
        self.add_stem("Lead vocal", "lead_vocal", source=other, replace=True)
        with self.assertRaises(ValueError) as caught:
            timing_stems.save_timing_result({
                "project_folder": self.project,
                "stem_id": first["id"],
                "payload": TWO_LINES,
                "reference_lyrics": "First line\nSecond line",
                "expected_source_hash": expected_hash,
                "duration_seconds": 4.0,
            })
        self.assertIn("changed while its timing was being generated", str(caught.exception))
        saved = timing_stems.load_manifest(self.project)["stems"][0]
        self.assertIsNone(saved.get("timing"))
        self.assertEqual(saved["review_status"], "error")

    def test_result_saves_when_the_expected_hash_matches(self):
        record = self.add_stem()
        result = timing_stems.save_timing_result({
            "project_folder": self.project,
            "stem_id": record["id"],
            "payload": TWO_LINES,
            "reference_lyrics": "First line\nSecond line",
            "expected_source_hash": record["source_hash"],
            "duration_seconds": 4.0,
        })
        self.assertEqual(result["cue_count"], 2)


if __name__ == "__main__":
    unittest.main()


class ApprovalFreshnessTests(TimingStemTestCase):
    def test_approval_rejects_a_stale_timing(self):
        record = self.add_stem()
        self.add_timing(record["id"], TWO_LINES)
        other = write_wav(os.path.join(self._tmp.name, "new_vocal.wav"), 2.0, value=b"\x09\x00\x0a\x00")
        self.add_stem(source=other, replace=True)
        with self.assertRaises(ValueError) as caught:
            self.approve(record["id"])
        self.assertIn("stale", str(caught.exception).lower())

    def test_approval_rejects_audio_changed_on_disk(self):
        record = self.add_stem()
        self.add_timing(record["id"], TWO_LINES)
        with open(record["file_path"], "wb") as handle:
            handle.write(b"different audio bytes")
        with self.assertRaises(ValueError) as caught:
            self.approve(record["id"])
        self.assertIn("changed on disk", str(caught.exception))

    def test_approval_rejects_timing_recorded_for_another_audio_hash(self):
        record = self.add_stem()
        self.add_timing(record["id"], TWO_LINES)
        manifest = timing_stems.load_manifest(self.project)
        manifest["stems"][0]["timing"]["source_hash"] = "0" * 64
        timing_stems._save_manifest(self.project, manifest)
        with self.assertRaises(ValueError) as caught:
            self.approve(record["id"])
        self.assertIn("different audio", str(caught.exception))

    def test_a_line_source_with_stale_timing_cannot_be_approved(self):
        lead = self.add_stem("Lead vocal", "lead_vocal")
        backing = self.add_stem("Backing vocal", "backing_vocal", source=write_wav(os.path.join(self._tmp.name, "b3.wav"), 1.0, value=b"\x03\x00\x04\x00"))
        self.add_timing(lead["id"], TWO_LINES)
        self.add_timing(backing["id"], TWO_LINES)
        self.add_stem("Backing vocal", "backing_vocal", source=write_wav(os.path.join(self._tmp.name, "b4.wav"), 2.0, value=b"\x05\x00\x06\x00"), replace=True)
        with self.assertRaises(ValueError) as caught:
            self.approve(lead["id"], line_sources={1: backing["id"]})
        self.assertIn("stale", str(caught.exception).lower())

    def test_reference_lyrics_hash_is_persisted_with_the_timing(self):
        record = self.add_stem()
        timing_stems.save_timing_result({
            "project_folder": self.project,
            "stem_id": record["id"],
            "payload": TWO_LINES,
            "reference_lyrics": "  First line\n\nSecond line  ",
            "duration_seconds": 4.0,
        })
        saved = timing_stems.load_manifest(self.project)["stems"][0]
        expected = timing_stems.reference_lyrics_hash("First line\nSecond line")
        self.assertEqual(saved["timing"]["reference_lyrics_hash"], expected)
        self.assertEqual(saved["timing"]["reference_lyrics_line_count"], 2)

    def test_mixed_sources_must_share_reference_lyrics(self):
        lead = self.add_stem("Lead vocal", "lead_vocal")
        backing = self.add_stem("Backing vocal", "backing_vocal", source=write_wav(os.path.join(self._tmp.name, "b.wav"), 1.0, value=b"\x03\x00\x04\x00"))
        save = lambda stem, data, lyrics: timing_stems.save_timing_result({
            "project_folder": self.project, "stem_id": stem["id"], "payload": data,
            "reference_lyrics": lyrics, "duration_seconds": 4.0,
        })
        save(lead, TWO_LINES, "First line\nSecond line")
        other_lyrics = payload(
            (0.6, 2.1, "totally other", [("totally", 0.6, 1.1), ("other", 1.3, 2.1)]),
            (2.3, 3.9, "words here", [("words", 2.3, 3.1), ("here", 3.2, 3.9)]),
        )
        save(backing, other_lyrics, "Totally other\nWords here")
        with self.assertRaises(ValueError) as caught:
            self.approve(lead["id"], line_sources={1: backing["id"]})
        self.assertIn("different reference lyrics", str(caught.exception))

    def test_mixed_sources_reject_different_line_text_even_without_hashes(self):
        lead = self.add_stem("Lead vocal", "lead_vocal")
        backing = self.add_stem("Backing vocal", "backing_vocal", source=write_wav(os.path.join(self._tmp.name, "b2.wav"), 1.0, value=b"\x03\x00\x04\x00"))
        # No reference lyrics supplied: both hashes are empty, so only the line-by-line text can catch this.
        self.add_timing(lead["id"], TWO_LINES)
        edited = payload(
            (0.6, 2.1, "first line", [("first", 0.6, 1.1), ("line", 1.3, 2.1)]),
            (2.3, 3.9, "a different second line", [("a", 2.3, 2.4), ("different", 2.4, 3.0), ("second", 3.0, 3.5), ("line", 3.5, 3.9)]),
        )
        self.add_timing(backing["id"], edited)
        with self.assertRaises(ValueError) as caught:
            self.approve(lead["id"], line_sources={1: backing["id"]})
        self.assertIn("Line 2 differs", str(caught.exception))


class ApprovedSnapshotTests(TimingStemTestCase):
    def setUp(self):
        super().setUp()
        self.stem = self.add_stem()
        self.add_timing(self.stem["id"], TWO_LINES)
        self.approval = self.approve(self.stem["id"])

    def test_approval_hash_matches_the_saved_srt_and_tampering_is_rejected(self):
        manifest = timing_stems.load_manifest(self.project)
        approval = manifest["approval"]
        with open(approval["srt_path"], "rb") as handle:
            actual = hashlib.sha256(handle.read()).hexdigest()
        self.assertEqual(approval["srt_hash"], actual)
        with open(approval["srt_path"], "w", encoding="utf-8") as handle:
            handle.write("1\n00:00:00,000 --> 00:00:01,000\nchanged outside\n")
        with self.assertRaises(ValueError) as caught:
            timing_stems.preview_apply({"project_folder": self.project, "mode": "create"})
        self.assertIn("changed outside", str(caught.exception))
        with self.assertRaises(ValueError):
            timing_stems.apply_approved_timing({"project_folder": self.project, "mode": "create", "confirm": True})

    def test_commit_rejects_a_tampered_approved_srt_and_writes_nothing(self):
        manifest = timing_stems.load_manifest(self.project)
        with open(manifest["approval"]["srt_path"], "w", encoding="utf-8") as handle:
            handle.write("1\n00:00:00,000 --> 00:00:01,000\nchanged outside\n")
        srt_path = os.path.join(self.project, "builder_segments.srt")
        with self.assertRaises(ValueError) as caught:
            timing_stems.commit_approved_srt({"project_folder": self.project})
        self.assertIn("changed outside", str(caught.exception))
        self.assertFalse(os.path.isfile(srt_path))

    def test_srt_text_in_the_request_cannot_override_the_approval(self):
        preview = timing_stems.preview_apply({
            "project_folder": self.project,
            "mode": "create",
            "srt_text": "1\n00:00:00,000 --> 00:00:01,000\nfake override\n",
        })
        self.assertEqual(preview["cue_count"], 2)
        self.assertNotIn("fake override", preview["srt_text"])

    def test_cues_beyond_the_main_audio_are_rejected_before_apply(self):
        short_audio = write_wav(os.path.join(self._tmp.name, "short_main.wav"), 3.0)
        with self.assertRaises(ValueError) as caught:
            timing_stems.approve_timing({
                "project_folder": self.project,
                "stem_id": self.stem["id"],
                "audio_path": short_audio,
            })
        self.assertIn("after the main audio", str(caught.exception))
        self.assertFalse(os.path.isfile(os.path.join(self.project, "builder_segments.srt")))


class AudioBoundaryTests(TimingStemTestCase):
    def test_one_millisecond_boundaries_match_enforce_audio_timeline_end(self):
        allowed = [{"index": 1, "start": 0.0, "end": 4.001, "text": "a"}]
        timing_stems._assert_cues_within_audio(allowed, 4.0)
        with self.assertRaises(ValueError):
            timing_stems._assert_cues_within_audio([{"index": 1, "start": 0.0, "end": 4.0011, "text": "a"}], 4.0)
        with self.assertRaises(ValueError):
            timing_stems._assert_cues_within_audio([{"index": 1, "start": 3.999, "end": 4.5, "text": "a"}], 4.0)
        timing_stems._assert_cues_within_audio([{"index": 1, "start": 3.998, "end": 4.0, "text": "a"}], 4.0)

    def test_a_cue_starting_at_the_audio_end_is_rejected_before_any_write(self):
        stem = self.add_stem()
        late = payload(
            (0.5, 2.0, "first line", [("first", 0.5, 1.0)]),
            (4.0, 4.8, "second line", [("second", 4.0, 4.8)]),
        )
        timing_stems.save_timing_result({
            "project_folder": self.project, "stem_id": stem["id"], "payload": late,
            "reference_lyrics": "First line\nSecond line", "duration_seconds": 5.0,
        })
        with self.assertRaises(ValueError) as caught:
            timing_stems.approve_timing({"project_folder": self.project, "stem_id": stem["id"]})
        self.assertIn("starts at", str(caught.exception))
        self.assertFalse(os.path.isfile(os.path.join(self.project, "builder_segments.srt")))


class AudioOverflowApplyTests(TimingStemTestCase):
    def test_apply_rejects_cues_past_the_main_audio_and_keeps_the_project_srt(self):
        stem = self.add_stem()
        long_payload = payload(
            (0.5, 2.0, "first line", [("first", 0.5, 1.0)]),
            (2.2, 5.0, "second line", [("second", 2.2, 3.0), ("line", 3.1, 5.0)]),
        )
        timing_stems.save_timing_result({
            "project_folder": self.project, "stem_id": stem["id"], "payload": long_payload,
            "reference_lyrics": "First line\nSecond line", "duration_seconds": 6.0,
        })
        # Point the session at a 10 s file so the approval is allowed, then switch it back to the real 4 s file.
        long_audio = write_wav(os.path.join(self._tmp.name, "long_main.wav"), 10.0)
        session_path = os.path.join(self.project, "vrgdg_builder_session.json")
        with open(session_path, "w", encoding="utf-8") as handle:
            json.dump({"audio_path": long_audio}, handle)
        timing_stems.approve_timing({"project_folder": self.project, "stem_id": stem["id"]})
        with open(session_path, "w", encoding="utf-8") as handle:
            json.dump({"audio_path": self.main_audio}, handle)
        srt_path = os.path.join(self.project, "builder_segments.srt")
        with self.assertRaises(ValueError) as caught:
            timing_stems.apply_approved_timing({"project_folder": self.project, "mode": "create", "confirm": True})
        self.assertIn("after the main audio", str(caught.exception))
        self.assertFalse(os.path.isfile(srt_path))


class RealignIntegrationTests(TimingStemTestCase):
    def setUp(self):
        super().setUp()
        self.stem = self.add_stem()
        self.add_timing(self.stem["id"], TWO_LINES)
        self.approve(self.stem["id"])

    def test_realign_marks_only_changed_video_scenes_for_rerender_and_keeps_media(self):
        scenes = [
            {"id": "a", "start": 0.0, "end": 1.0, "video_path": "/p/a.mp4", "video_history": ["/p/a.mp4", "/p/a-old.mp4"],
             "video_thumbnail_history": ["/p/a.png", "/p/a-old.png"], "video_status": "done", "t2i_prompt": "keep",
             "minimax_h3_draft": {"id": "draft-a", "video_path": "/p/a.mp4"}},
            {"id": "b", "start": 1.0, "end": 2.5, "video_path": "", "video_status": "none", "i2v_prompt": "keep b"},
        ]
        preview = timing_stems.preview_apply({
            "project_folder": self.project, "mode": "realign", "segments": scenes,
        })
        self.assertEqual(preview["invalidated_video_scene_ids"], ["a"])
        self.assertEqual(preview["invalidated_draft_scene_ids"], ["a"])
        self.assertEqual(preview["invalidated_draft_count"], 1)
        self.assertTrue(preview["needs_video_acknowledgement"])
        with self.assertRaises(ValueError) as caught:
            timing_stems.apply_approved_timing({
                "project_folder": self.project, "mode": "realign", "segments": scenes, "confirm": True,
            })
        self.assertIn("marked for rerender", str(caught.exception))
        result = timing_stems.apply_approved_timing({
            "project_folder": self.project, "mode": "realign", "segments": scenes, "confirm": True,
            "acknowledge_invalidated_videos": True,
        })
        first, second = result["segments"]
        self.assertEqual((first["start"], first["end"]), (0.5, 2.0))
        self.assertEqual(first["video_status"], "none")
        self.assertTrue(first["video_timing_invalidated"])
        self.assertEqual(first["video_path"], "/p/a.mp4")
        self.assertEqual(first["video_history"], ["/p/a.mp4", "/p/a-old.mp4"])
        self.assertIsNone(first["minimax_h3_draft"])
        self.assertEqual(result["invalidated_draft_scene_ids"], ["a"])
        self.assertEqual(first["t2i_prompt"], "keep")
        self.assertNotIn("video_timing_invalidated", second)
        self.assertEqual(second["i2v_prompt"], "keep b")
        self.assertEqual(result["scene_count"], 2)

    def test_realign_shifts_custom_audio_start_by_the_scene_delta(self):
        scenes = [
            {"id": "a", "start": 0.0, "end": 1.0, "custom_audio_path": "/p/a.wav", "custom_audio_timeline_start": 0.5,
             "custom_audio_duration": 1.2, "custom_audio_source_start": 0.25},
            {"id": "b", "start": 1.0, "end": 2.5, "custom_audio_path": "/p/b.wav", "custom_audio_timeline_start": 1.0,
             "custom_audio_duration": 1.5, "custom_audio_source_start": 0.0},
        ]
        preview = timing_stems.preview_apply({
            "project_folder": self.project, "mode": "realign", "segments": scenes,
        })
        self.assertEqual(preview["custom_audio_scene_ids"], ["a", "b"])
        self.assertIn("keeps its own length", preview["custom_audio_note"])
        result = timing_stems.apply_approved_timing({
            "project_folder": self.project, "mode": "realign", "segments": scenes, "confirm": True,
        })
        first, second = result["segments"]
        # Scene A moves +0.5 s, scene B moves +1.2 s. The audio duration and source offset stay as they were.
        self.assertAlmostEqual(first["custom_audio_timeline_start"], 1.0, places=4)
        self.assertEqual(first["custom_audio_duration"], 1.2)
        self.assertEqual(first["custom_audio_source_start"], 0.25)
        self.assertAlmostEqual(second["custom_audio_timeline_start"], 2.2, places=4)
        self.assertEqual(second["custom_audio_duration"], 1.5)

    def test_realign_rejects_a_scene_that_is_still_rendering(self):
        scenes = [
            {"id": "a", "start": 0.0, "end": 1.0, "video_status": "running"},
            {"id": "b", "start": 1.0, "end": 2.5, "video_status": "none"},
        ]
        with self.assertRaises(ValueError) as caught:
            timing_stems.preview_apply({"project_folder": self.project, "mode": "realign", "segments": scenes})
        self.assertIn("still rendering", str(caught.exception))

    def test_realign_preserves_overlays_and_discloses_them(self):
        preview = timing_stems.preview_apply({
            "project_folder": self.project,
            "mode": "realign",
            "segments": [{"id": "a", "start": 0, "end": 1}, {"id": "b", "start": 1, "end": 2.5}],
            "overlay_segments": [{"id": "overlay-1"}, {"id": "overlay-2"}],
        })
        self.assertTrue(preview["overlays_preserved"])
        self.assertEqual(preview["overlay_count"], 2)
        self.assertFalse(preview["would_clear_overlays"])


class CreateOverlayAndCountTests(TimingStemTestCase):
    def setUp(self):
        super().setUp()
        self.stem = self.add_stem()
        self.add_timing(self.stem["id"], TWO_LINES)
        self.approve(self.stem["id"])

    def test_create_discloses_and_requires_overlay_acknowledgement(self):
        overlays = [{"id": "overlay-1", "start": 0.0, "end": 1.0}]
        preview = timing_stems.preview_apply({
            "project_folder": self.project, "mode": "create", "segments": [], "overlay_segments": overlays,
        })
        self.assertTrue(preview["would_clear_overlays"])
        self.assertTrue(preview["needs_overlay_acknowledgement"])
        self.assertFalse(preview["would_replace_existing_scenes"])
        self.assertEqual(preview["scene_count"], 2)
        with self.assertRaises(ValueError) as caught:
            timing_stems.apply_approved_timing({
                "project_folder": self.project, "mode": "create", "segments": [], "overlay_segments": overlays,
                "confirm": True,
            })
        self.assertIn("overlay clip", str(caught.exception))

    def test_create_acknowledges_overlays_and_reports_the_saved_scene_count(self):
        overlays = [{"id": "overlay-1", "start": 0.0, "end": 1.0}]
        result = timing_stems.apply_approved_timing({
            "project_folder": self.project,
            "mode": "create",
            "segments": [],
            "overlay_segments": overlays,
            "confirm": True,
            "acknowledge_overlays": True,
        })
        self.assertTrue(result["overlays_cleared"])
        self.assertEqual(result["overlay_count"], 1)
        self.assertEqual(result["scene_count"], 2)
        self.assertEqual(len(result["segments"]), 2)
        self.assertEqual([(scene["start"], scene["end"]) for scene in result["segments"]], [(0.5, 2.0), (2.2, 3.8)])


class LocalRefineTests(TimingStemTestCase):
    """Local two-pass refinement: padded crop, offset mapping and single-line replacement."""

    def setUp(self):
        super().setUp()
        self.refine_audio = write_wav(os.path.join(self._tmp.name, "long_vocal.wav"), 5.0)
        self.stem = self.add_stem(source=self.refine_audio)
        self.add_timing(self.stem["id"])

    def prepare(self, line, stem=None, **extra):
        stem = stem or self.stem
        return timing_stems.prepare_refine_crop({
            "project_folder": self.project,
            "stem_id": stem["id"],
            "line": line,
            "expected_source_hash": stem["source_hash"],
            **extra,
        })

    def apply(self, line, refined, prepared=None, stem=None, **extra):
        stem = stem or self.stem
        prepared = prepared or self.prepare(line, stem=stem)
        return timing_stems.apply_refine_result({
            "project_folder": self.project,
            "stem_id": stem["id"],
            "line": line,
            "crop_path": prepared["crop_path"],
            "crop_token": prepared["crop_token"],
            "crop_sha256": prepared["crop_sha256"],
            "crop_start": prepared["crop_start"],
            "crop_end": prepared["crop_end"],
            "reference_lyric": prepared["reference_lyric"],
            "expected_source_hash": prepared["expected_source_hash"],
            "expected_srt_hash": prepared["expected_srt_hash"],
            "expected_cue": prepared["expected_cue"],
            "payload": refined,
            "model_name": "small",
            "settings": {"segment_mode": "exact_reference_lines", "adjust_gaps": False},
            "duration_seconds": prepared["crop_duration_seconds"],
            **extra,
        })

    def test_crop_bounds_follow_the_cue_padding_and_stem_duration(self):
        self.assertEqual(timing_stems.refine_crop_bounds(0.5, 2.0, 0.5, 5.0), (0.0, 2.5, 0.5))
        self.assertEqual(timing_stems.refine_crop_bounds(4.5, 4.9, 1.0, 5.0), (3.5, 5.0, 1.0))
        self.assertEqual(timing_stems.refine_crop_bounds(0.5, 2.0, 9.0, 5.0), (0.0, 3.0, 1.0))
        self.assertEqual(timing_stems.normalize_refine_padding(0.0), 0.25)
        self.assertEqual(timing_stems.normalize_refine_padding(2.0), 1.0)
        self.assertEqual(timing_stems.normalize_refine_padding("x"), 0.5)
        with self.assertRaises(ValueError):
            timing_stems.refine_crop_bounds(2.0, 1.0, 0.5, 5.0)
        with self.assertRaises(ValueError):
            timing_stems.refine_crop_bounds(0.5, 2.0, 0.5, None)

    def test_prepare_writes_a_crop_in_the_stem_folder_and_keeps_the_main_audio(self):
        before = self.main_audio_bytes()
        prepared = self.prepare(2)
        self.assertEqual((prepared["crop_start"], prepared["crop_end"]), (1.7, 4.3))
        self.assertTrue(os.path.isfile(prepared["crop_path"]))
        self.assertIn(os.path.join("project_audio", "timing_stems", self.stem["id"], "refine"), prepared["crop_path"])
        self.assertEqual(prepared["reference_lyric"], "second line")
        self.assertEqual(prepared["expected_source_hash"], self.stem["source_hash"])
        self.assertAlmostEqual(timing_stems._probe_audio(prepared["crop_path"])["duration_seconds"], 2.6, places=2)
        self.assertTrue(prepared["main_audio_unchanged"])
        self.assertEqual(self.main_audio_bytes(), before)

    def test_prepare_rejects_an_unknown_line_and_a_stem_without_timing(self):
        with self.assertRaises(ValueError) as caught:
            self.prepare(3)
        self.assertIn("outside", str(caught.exception))
        with self.assertRaises(ValueError):
            self.prepare(0)
        bare = self.add_stem("No timing", "other", source=write_wav(os.path.join(self._tmp.name, "bare.wav"), 2.0))
        with self.assertRaises(ValueError) as caught:
            timing_stems.prepare_refine_crop({
                "project_folder": self.project, "stem_id": bare["id"], "line": 1,
            })
        self.assertIn("Generate timing", str(caught.exception))

    def test_refined_result_is_mapped_by_crop_start_and_replaces_only_its_line(self):
        refined = payload((0.4, 1.2, "second line", [("second", 0.4, 0.8), ("line", 0.9, 1.2)]))
        result = self.apply(2, refined)
        self.assertTrue(result["applied"])
        self.assertEqual((result["refined"]["start"], result["refined"]["end"]), (2.1, 2.9))
        self.assertEqual((result["old"]["start"], result["old"]["end"]), (2.2, 3.8))
        cues = result["cues"]
        self.assertEqual((cues[0]["start"], cues[0]["end"], cues[0]["text"]), (0.5, 2.0, "first line"))
        self.assertEqual((cues[1]["start"], cues[1]["end"], cues[1]["text"]), (2.1, 2.9, "second line"))
        self.assertTrue(result["estimated"])
        self.assertFalse(result["exact"])
        manifest = timing_stems.load_manifest(self.project)
        saved = manifest["stems"][0]["timing"]
        with open(saved["srt_path"], "r", encoding="utf-8") as handle:
            self.assertIn("00:00:00,500 --> 00:00:02,000", handle.read())
        with open(saved["words_path"], "r", encoding="utf-8") as handle:
            merged = json.load(handle)
        self.assertEqual([segment["text"] for segment in merged["segments"]], ["first line", "second line"])
        self.assertEqual((merged["segments"][0]["start"], merged["segments"][0]["end"]), (0.5, 2.0))
        self.assertEqual((merged["segments"][1]["start"], merged["segments"][1]["end"]), (2.1, 2.9))
        self.assertTrue(result["word_payload_updated"])
        self.assertEqual(saved["review_status"], "needs_review")

    def test_a_result_with_different_text_is_rejected(self):
        refined = payload((0.4, 1.2, "another line", [("another", 0.4, 0.8), ("line", 0.9, 1.2)]))
        with self.assertRaises(ValueError) as caught:
            self.apply(2, refined)
        self.assertIn("does not match line 2", str(caught.exception))
        manifest = timing_stems.load_manifest(self.project)
        self.assertEqual(manifest["stems"][0]["timing"]["cue_count"], 2)
        with open(manifest["stems"][0]["timing"]["srt_path"], "r", encoding="utf-8") as handle:
            self.assertIn("00:00:02,200 --> 00:00:03,800", handle.read())

    def test_a_changed_source_hash_or_line_text_is_rejected(self):
        prepared = self.prepare(2)
        refined = payload((0.4, 1.2, "second line", [("second", 0.4, 0.8), ("line", 0.9, 1.2)]))
        with self.assertRaises(ValueError) as caught:
            self.apply(2, refined, prepared=prepared, expected_source_hash="0" * 64)
        self.assertIn("changed after this refinement was prepared", str(caught.exception))
        timing_stems.save_review({
            "project_folder": self.project,
            "stem_id": self.stem["id"],
            "srt_text": "1\n00:00:00,500 --> 00:00:02,000\nfirst line\n\n2\n00:00:02,200 --> 00:00:03,800\nchanged line\n",
        })
        with self.assertRaises(ValueError) as caught:
            self.apply(2, refined, prepared=prepared)
        self.assertIn("changed while this refinement was queued", str(caught.exception))

    def test_a_result_outside_the_crop_is_rejected(self):
        refined = payload((0.0, 3.0, "second line", [("second", 0.0, 1.0), ("line", 2.0, 3.0)]))
        with self.assertRaises(ValueError) as caught:
            self.apply(2, refined)
        self.assertIn("outside the prepared crop", str(caught.exception))

    def test_a_malformed_or_missing_result_payload_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "no timestamped segments"):
            self.apply(2, {"segments": []})
        with self.assertRaisesRegex(ValueError, "missing or non-numeric time"):
            self.apply(2, {"segments": [{"start": "x", "end": 1.0, "text": "second line"}]})

    def test_a_crop_outside_the_stem_refine_folder_is_rejected(self):
        prepared = self.prepare(2)
        refined = payload((0.4, 1.2, "second line", [("second", 0.4, 0.8), ("line", 0.9, 1.2)]))
        with self.assertRaisesRegex(ValueError, "refine folder"):
            self.apply(2, refined, prepared=prepared, crop_path=self.main_audio)

    def test_a_large_difference_is_reported_as_a_conflict(self):
        refined = payload((0.8, 1.3, "second line", [("second", 0.8, 1.0), ("line", 1.1, 1.3)]))
        result = self.apply(2, refined)
        self.assertEqual((result["refined"]["start"], result["refined"]["end"]), (2.5, 3.0))
        self.assertEqual(len(result["conflicts"]), 1)
        self.assertEqual(result["conflicts"][0]["kind"], "refine_disagreement")
        self.assertAlmostEqual(result["conflicts"][0]["start_delta"], 0.3, places=3)
        self.assertTrue(any("moved more than 0.15s" in warning for warning in result["warnings"]))

    def test_refining_after_approval_marks_the_approval_stale(self):
        self.approve(self.stem["id"])
        refined = payload((0.4, 1.2, "second line", [("second", 0.4, 0.8), ("line", 0.9, 1.2)]))
        result = self.apply(2, refined)
        self.assertTrue(result["approval_stale"])
        manifest = timing_stems.load_manifest(self.project)
        self.assertTrue(manifest["approval"]["stale"])
        self.assertIn("line 2 was refined", manifest["approval"]["stale_reason"])
        with self.assertRaises(ValueError) as caught:
            timing_stems.preview_apply({"project_folder": self.project, "mode": "create"})
        self.assertIn("stale", str(caught.exception))
        self.approve(self.stem["id"])
        self.assertFalse(timing_stems.load_manifest(self.project)["approval"].get("stale"))

    def test_selected_lines_can_be_refined_sequentially(self):
        first = payload((0.6, 1.4, "first line", [("first", 0.6, 1.0), ("line", 1.1, 1.4)]))
        self.apply(1, first)
        second = payload((0.4, 1.2, "second line", [("second", 0.4, 0.8), ("line", 0.9, 1.2)]))
        result = self.apply(2, second)
        self.assertEqual([(cue["start"], cue["end"]) for cue in result["cues"]], [(0.6, 1.4), (2.1, 2.9)])
        with open(timing_stems.load_manifest(self.project)["stems"][0]["timing"]["words_path"], "r", encoding="utf-8") as handle:
            merged = json.load(handle)
        self.assertEqual([(segment["start"], segment["end"]) for segment in merged["segments"]], [(0.6, 1.4), (2.1, 2.9)])
        self.assertEqual(len(timing_stems.load_manifest(self.project)["stems"][0]["timing"]["refinements"]), 2)

    def test_apply_rejects_an_srt_changed_while_queued(self):
        prepared = self.prepare(2)
        refined = payload((0.4, 1.2, "second line", [("second", 0.4, 0.8), ("line", 0.9, 1.2)]))
        timing_stems.save_review({
            "project_folder": self.project,
            "stem_id": self.stem["id"],
            "srt_text": "1\n00:00:00,400 --> 00:00:02,000\nfirst line\n\n2\n00:00:02,200 --> 00:00:03,800\nsecond line\n",
        })
        with self.assertRaises(ValueError) as caught:
            self.apply(2, refined, prepared=prepared)
        self.assertIn("changed while this refinement was queued", str(caught.exception))

    def test_apply_rejects_a_selected_cue_changed_while_queued(self):
        prepared = self.prepare(2)
        refined = payload((0.4, 1.2, "second line", [("second", 0.4, 0.8), ("line", 0.9, 1.2)]))
        timing_stems.save_review({
            "project_folder": self.project,
            "stem_id": self.stem["id"],
            "srt_text": "1\n00:00:00,500 --> 00:00:02,000\nfirst line\n\n2\n00:00:02,300 --> 00:00:03,700\nsecond line\n",
        })
        with self.assertRaises(ValueError) as caught:
            self.apply(2, refined, prepared=prepared)
        self.assertIn("changed while this refinement was queued", str(caught.exception))

    def test_srt_and_word_payload_keep_the_same_exact_line_text(self):
        stem = self.add_stem("Case line", "other", source=write_wav(os.path.join(self._tmp.name, "case.wav"), 5.0, value=b"\x0b\x00\x0c\x00"))
        timing_stems.save_timing_result({
            "project_folder": self.project,
            "stem_id": stem["id"],
            "payload": payload(
                (0.5, 2.0, "First line", [("First", 0.5, 1.0), ("line", 1.2, 2.0)]),
                (2.2, 3.8, "Second Line,", [("Second", 2.2, 3.0), ("Line", 3.1, 3.8)]),
            ),
            "duration_seconds": 5.0,
        })
        prepared = self.prepare(2, stem=stem)
        self.assertEqual(prepared["expected_cue"]["text"], "Second Line,")
        refined = payload((0.4, 1.2, "second line", [("second", 0.4, 0.8), ("line", 0.9, 1.2)]))
        result = self.apply(2, refined, prepared=prepared, stem=stem)
        self.assertEqual(result["cues"][1]["text"], "Second Line,")
        with open(timing_stems.load_manifest(self.project)["stems"][1]["timing"]["words_path"], "r", encoding="utf-8") as handle:
            merged = json.load(handle)
        self.assertEqual(merged["segments"][1]["text"], "Second Line,")

    def test_a_second_preparation_does_not_overwrite_the_first_queued_crop(self):
        first = self.prepare(2)
        second = self.prepare(2)
        self.assertNotEqual(first["crop_token"], second["crop_token"])
        self.assertNotEqual(first["crop_path"], second["crop_path"])
        self.assertTrue(os.path.isfile(first["crop_path"]))
        self.assertTrue(os.path.isfile(second["crop_path"]))
        self.assertEqual(timing_stems._hash_file(first["crop_path"]), first["crop_sha256"])
        refined = payload((0.4, 1.2, "second line", [("second", 0.4, 0.8), ("line", 0.9, 1.2)]))
        result = self.apply(2, refined, prepared=first)
        self.assertTrue(result["applied"])

    def test_a_tampered_or_mismatched_crop_is_rejected(self):
        prepared = self.prepare(2)
        refined = payload((0.4, 1.2, "second line", [("second", 0.4, 0.8), ("line", 0.9, 1.2)]))
        with self.assertRaisesRegex(ValueError, "token does not match"):
            self.apply(2, refined, prepared=prepared, crop_token="deadbeef")
        with open(prepared["crop_path"], "wb") as handle:
            handle.write(b"tampered crop")
        with self.assertRaisesRegex(ValueError, "crop changed or was replaced"):
            self.apply(2, refined, prepared=prepared)

    def test_repeated_lyric_lines_without_an_index_are_rejected(self):
        stem = self.add_stem("Repeated", "other", source=write_wav(os.path.join(self._tmp.name, "repeated.wav"), 5.0, value=b"\x0d\x00\x0e\x00"))
        repeated = payload(
            (0.5, 2.0, "same line", [("same", 0.5, 1.0), ("line", 1.2, 2.0)]),
            (2.2, 3.8, "same line", [("same", 2.2, 3.0), ("line", 3.1, 3.8)]),
        )
        timing_stems.save_timing_result({
            "project_folder": self.project, "stem_id": stem["id"], "payload": repeated, "duration_seconds": 5.0,
        })
        prepared = self.prepare(2, stem=stem)
        refined = payload((0.4, 1.2, "same line", [("same", 0.4, 0.8), ("line", 0.9, 1.2)]))
        with self.assertRaisesRegex(ValueError, "identical segments"):
            self.apply(2, refined, prepared=prepared, stem=stem)

    def test_a_segment_index_selects_the_selected_line_for_repeated_lines(self):
        stem = self.add_stem("Repeated index", "other", source=write_wav(os.path.join(self._tmp.name, "repeated_index.wav"), 5.0, value=b"\x0f\x00\x10\x00"))
        repeated = payload(
            (0.5, 2.0, "same line", [("same", 0.5, 1.0), ("line", 1.2, 2.0)]),
            (2.2, 3.8, "same line", [("same", 2.2, 3.0), ("line", 3.1, 3.8)]),
        )
        timing_stems.save_timing_result({
            "project_folder": self.project, "stem_id": stem["id"], "payload": repeated, "duration_seconds": 5.0,
        })
        saved = timing_stems.load_manifest(self.project)["stems"][1]["timing"]
        with open(saved["words_path"], "r", encoding="utf-8") as handle:
            stored = json.load(handle)
        stored["segments"][0]["index"] = 1
        stored["segments"][1]["index"] = 2
        with open(saved["words_path"], "w", encoding="utf-8") as handle:
            json.dump(stored, handle)
        prepared = self.prepare(2, stem=stem)
        refined = payload((0.4, 1.2, "same line", [("same", 0.4, 0.8), ("line", 0.9, 1.2)]))
        result = self.apply(2, refined, prepared=prepared, stem=stem)
        self.assertTrue(result["word_payload_updated"])
        with open(saved["words_path"], "r", encoding="utf-8") as handle:
            merged = json.load(handle)
        self.assertEqual((merged["segments"][0]["start"], merged["segments"][0]["end"]), (0.5, 2.0))
        self.assertEqual((merged["segments"][1]["start"], merged["segments"][1]["end"]), (2.1, 2.9))

    def test_a_stored_index_without_the_selected_line_is_rejected(self):
        stem = self.add_stem("Bad index", "other", source=write_wav(os.path.join(self._tmp.name, "bad_index.wav"), 5.0, value=b"\x11\x00\x12\x00"))
        timing_stems.save_timing_result({
            "project_folder": self.project, "stem_id": stem["id"], "payload": TWO_LINES, "duration_seconds": 5.0,
        })
        saved = timing_stems.load_manifest(self.project)["stems"][1]["timing"]
        with open(saved["words_path"], "r", encoding="utf-8") as handle:
            stored = json.load(handle)
        stored["segments"][0]["index"] = 10
        stored["segments"][1]["index"] = 20
        with open(saved["words_path"], "w", encoding="utf-8") as handle:
            json.dump(stored, handle)
        prepared = self.prepare(2, stem=stem)
        refined = payload((0.4, 1.2, "second line", [("second", 0.4, 0.8), ("line", 0.9, 1.2)]))
        with self.assertRaisesRegex(ValueError, "no segment for line 2"):
            self.apply(2, refined, prepared=prepared, stem=stem)

    def test_a_malformed_saved_srt_is_rejected_before_a_crop(self):
        manifest = timing_stems.load_manifest(self.project)
        srt_path = manifest["stems"][0]["timing"]["srt_path"]
        with open(srt_path, "w", encoding="utf-8") as handle:
            handle.write("this is not an srt\n")
        with self.assertRaises(ValueError) as caught:
            self.prepare(1)
        self.assertIn("not usable", str(caught.exception))


class NoStemRefineCompatibilityTests(TimingStemTestCase):
    def test_prepare_and_apply_without_stems_change_nothing(self):
        with self.assertRaises(ValueError):
            timing_stems.prepare_refine_crop({"project_folder": self.project, "stem_id": "missing", "line": 1})
        with self.assertRaises(ValueError):
            timing_stems.apply_refine_result({
                "project_folder": self.project, "stem_id": "missing", "line": 1,
                "expected_source_hash": "x", "payload": TWO_LINES,
            })
        folder = os.path.join(self.project, "project_audio", "timing_stems")
        self.assertFalse(os.path.isdir(folder))
        self.assertFalse(os.path.isfile(os.path.join(self.project, "builder_segments.srt")))


class ApprovalSourceRevalidationTests(TimingStemTestCase):
    """Preview, apply and commit must re-check every stem the approval used against the files on disk."""

    def setUp(self):
        super().setUp()
        self.stem = self.add_stem()
        self.add_timing(self.stem["id"], TWO_LINES)
        self.approve(self.stem["id"])

    def test_audio_edited_on_disk_after_approval_is_rejected_everywhere(self):
        with open(self.stem["file_path"], "wb") as handle:
            handle.write(b"different audio bytes after approval")
        with self.assertRaisesRegex(ValueError, "changed on disk"):
            timing_stems.preview_apply({"project_folder": self.project, "mode": "create"})
        with self.assertRaisesRegex(ValueError, "changed on disk"):
            timing_stems.apply_approved_timing({"project_folder": self.project, "mode": "create", "confirm": True})
        with self.assertRaisesRegex(ValueError, "changed on disk"):
            timing_stems.commit_approved_srt({"project_folder": self.project})
        self.assertFalse(os.path.isfile(os.path.join(self.project, "builder_segments.srt")))

    def test_an_older_approval_without_default_stem_id_still_revalidates_its_sources(self):
        manifest = timing_stems.load_manifest(self.project)
        manifest["approval"].pop("default_stem_id", None)
        timing_stems._save_manifest(self.project, manifest)
        with open(self.stem["file_path"], "wb") as handle:
            handle.write(b"edited after approval")
        with self.assertRaisesRegex(ValueError, "changed on disk"):
            timing_stems.preview_apply({"project_folder": self.project, "mode": "create"})

    def test_an_older_approval_with_only_line_sources_still_revalidates_the_listed_stem(self):
        manifest = timing_stems.load_manifest(self.project)
        manifest["approval"].pop("default_stem_id", None)
        manifest["approval"].pop("cue_sources", None)
        manifest["approval"]["line_sources"] = {"0": self.stem["id"]}
        timing_stems._save_manifest(self.project, manifest)
        with open(self.stem["file_path"], "wb") as handle:
            handle.write(b"edited after approval again")
        with self.assertRaisesRegex(ValueError, "changed on disk"):
            timing_stems.commit_approved_srt({"project_folder": self.project})


class RefineApprovalRaceTests(TimingStemTestCase):
    """Refinement and approval must not interleave into a fresh approval of stale timing."""

    def setUp(self):
        super().setUp()
        self.stem = self.add_stem(source=write_wav(os.path.join(self._tmp.name, "race.wav"), 5.0, value=b"\x21\x00\x22\x00"))
        self.add_timing(self.stem["id"])
        self.prepared = timing_stems.prepare_refine_crop({
            "project_folder": self.project,
            "stem_id": self.stem["id"],
            "line": 2,
            "expected_source_hash": self.stem["source_hash"],
        })
        self.refined = payload((0.4, 1.2, "second line", [("second", 0.4, 0.8), ("line", 0.9, 1.2)]))

    def apply_payload(self):
        return {
            "project_folder": self.project,
            "stem_id": self.stem["id"],
            "line": 2,
            "crop_path": self.prepared["crop_path"],
            "crop_token": self.prepared["crop_token"],
            "crop_sha256": self.prepared["crop_sha256"],
            "crop_start": self.prepared["crop_start"],
            "crop_end": self.prepared["crop_end"],
            "reference_lyric": self.prepared["reference_lyric"],
            "expected_source_hash": self.prepared["expected_source_hash"],
            "expected_srt_hash": self.prepared["expected_srt_hash"],
            "expected_cue": self.prepared["expected_cue"],
            "payload": self.refined,
            "model_name": "small",
            "settings": {"segment_mode": "exact_reference_lines"},
            "duration_seconds": self.prepared["crop_duration_seconds"],
        }

    def approve_payload(self):
        return {"project_folder": self.project, "stem_id": self.stem["id"]}

    def test_approval_refuses_when_a_refinement_changes_the_sources_midflight(self):
        original = timing_stems._stored_srt
        state = {"injected": False}

        def stored(stem):
            text = original(stem)
            if not state["injected"] and str(stem.get("id")) == self.stem["id"]:
                state["injected"] = True
                # Same-thread, re-entrant lock: this is exactly the interleaving the revision check guards.
                timing_stems.apply_refine_result(self.apply_payload())
            return text

        with patch.object(timing_stems, "_stored_srt", side_effect=stored):
            with self.assertRaisesRegex(ValueError, "changed while it was being approved"):
                timing_stems.approve_timing(self.approve_payload())
        manifest = timing_stems.load_manifest(self.project)
        self.assertIsNone(manifest["approval"])
        with open(manifest["stems"][0]["timing"]["srt_path"], "r", encoding="utf-8") as handle:
            self.assertIn("00:00:02,100 --> 00:00:02,900", handle.read())
        # A fresh approval reads the refined data and succeeds.
        approved = timing_stems.approve_timing(self.approve_payload())
        self.assertTrue(approved["approved"])
        self.assertEqual(
            timing_stems.load_manifest(self.project)["approval"]["srt_hash"],
            approved["approval"]["srt_hash"],
        )

    def test_a_second_project_operation_waits_for_the_project_lock(self):
        started = threading.Event()
        result = {}

        def run_approval():
            started.set()
            try:
                result["value"] = timing_stems.approve_timing(self.approve_payload())
            except Exception as exc:  # pragma: no cover - reported by the assertion below
                result["error"] = exc

        with timing_stems._project_lock(self.project):
            thread = threading.Thread(target=run_approval)
            thread.start()
            self.assertTrue(started.wait(1))
            thread.join(0.05)
            self.assertTrue(thread.is_alive())
        thread.join(5)
        self.assertFalse(thread.is_alive())
        self.assertNotIn("error", result)
        self.assertTrue(result["value"]["approved"])


class RefineAtomicityTests(TimingStemTestCase):
    """A failed refinement write must restore the previous SRT, word payload and approval state."""

    def setUp(self):
        super().setUp()
        self.stem = self.add_stem(source=write_wav(os.path.join(self._tmp.name, "atomic.wav"), 5.0, value=b"\x23\x00\x24\x00"))
        self.add_timing(self.stem["id"])
        self.approve(self.stem["id"])
        self.prepared = timing_stems.prepare_refine_crop({
            "project_folder": self.project,
            "stem_id": self.stem["id"],
            "line": 2,
            "expected_source_hash": self.stem["source_hash"],
        })
        self.refined = payload((0.4, 1.2, "second line", [("second", 0.4, 0.8), ("line", 0.9, 1.2)]))
        timing = timing_stems.load_manifest(self.project)["stems"][0]["timing"]
        self.srt_path = timing["srt_path"]
        self.words_path = timing["words_path"]
        with open(self.srt_path, "rb") as handle:
            self.before_srt = handle.read()
        with open(self.words_path, "rb") as handle:
            self.before_words = handle.read()
        self.before_manifest = timing_stems.load_manifest(self.project)

    def apply_payload(self):
        return {
            "project_folder": self.project,
            "stem_id": self.stem["id"],
            "line": 2,
            "crop_path": self.prepared["crop_path"],
            "crop_token": self.prepared["crop_token"],
            "crop_sha256": self.prepared["crop_sha256"],
            "crop_start": self.prepared["crop_start"],
            "crop_end": self.prepared["crop_end"],
            "reference_lyric": self.prepared["reference_lyric"],
            "expected_source_hash": self.prepared["expected_source_hash"],
            "expected_srt_hash": self.prepared["expected_srt_hash"],
            "expected_cue": self.prepared["expected_cue"],
            "payload": self.refined,
            "model_name": "small",
            "settings": {"segment_mode": "exact_reference_lines"},
            "duration_seconds": self.prepared["crop_duration_seconds"],
        }

    def assert_files_and_approval_unchanged(self):
        with open(self.srt_path, "rb") as handle:
            self.assertEqual(handle.read(), self.before_srt)
        with open(self.words_path, "rb") as handle:
            self.assertEqual(handle.read(), self.before_words)
        self.assertEqual(timing_stems.load_manifest(self.project), self.before_manifest)
        self.assertFalse(timing_stems.load_manifest(self.project)["approval"].get("stale"))

    def assert_retry_succeeds(self):
        result = timing_stems.apply_refine_result(self.apply_payload())
        self.assertTrue(result["applied"])
        with open(self.srt_path, "rb") as handle:
            self.assertNotEqual(handle.read(), self.before_srt)
        self.assertTrue(timing_stems.load_manifest(self.project)["approval"].get("stale"))

    def test_a_failed_srt_write_changes_nothing(self):
        original = timing_stems._atomic_write_text

        def failing(path, text, *args, **kwargs):
            if os.path.abspath(path) == os.path.abspath(self.srt_path):
                raise OSError("injected SRT write failure")
            return original(path, text, *args, **kwargs)

        with patch.object(timing_stems, "_atomic_write_text", side_effect=failing):
            with self.assertRaisesRegex(OSError, "injected SRT write failure"):
                timing_stems.apply_refine_result(self.apply_payload())
        self.assert_files_and_approval_unchanged()
        self.assert_retry_succeeds()

    def test_a_failed_words_write_restores_the_srt(self):
        original = timing_stems._atomic_write_json

        def failing(path, value, *args, **kwargs):
            if os.path.abspath(path) == os.path.abspath(self.words_path):
                raise OSError("injected words write failure")
            return original(path, value, *args, **kwargs)

        with patch.object(timing_stems, "_atomic_write_json", side_effect=failing):
            with self.assertRaisesRegex(OSError, "injected words write failure"):
                timing_stems.apply_refine_result(self.apply_payload())
        self.assert_files_and_approval_unchanged()
        self.assert_retry_succeeds()

    def test_a_failed_manifest_write_restores_both_files(self):
        with patch.object(timing_stems, "_save_manifest", side_effect=OSError("injected manifest write failure")):
            with self.assertRaisesRegex(OSError, "injected manifest write failure"):
                timing_stems.apply_refine_result(self.apply_payload())
        self.assert_files_and_approval_unchanged()
        self.assert_retry_succeeds()


class FakeWhisperX(types.ModuleType):
    """A stand-in ``whisperx`` module: records calls and returns configured local words."""

    def __init__(self, words=None):
        super().__init__("whisperx")
        self.words = words if words is not None else [("second", 0.4, 0.8, 0.9), ("line", 0.9, 1.2, 0.9)]
        self.loads = 0
        self.aligns = 0
        self.audio_loads = 0
        self.last_transcript = None

    def load_align_model(self, language_code, device, model_name=None, model_dir=None):
        self.loads += 1
        return object(), {"language": language_code, "type": "torchaudio", "dictionary": {"a": 1, "b": 2}}

    def load_audio(self, path):
        self.audio_loads += 1
        return [0.0] * 16000

    def align(self, transcript, model, metadata, audio, device, **kwargs):
        self.aligns += 1
        self.last_transcript = transcript
        words = [{"word": text, "start": start, "end": end, "score": score} for text, start, end, score in self.words]
        return {
            "segments": [{
                "start": transcript[0]["start"],
                "end": transcript[0]["end"],
                "text": transcript[0]["text"],
                "words": words,
            }],
            "word_segments": words,
        }


class WhisperXLazyImportTests(unittest.TestCase):
    def test_the_helper_has_no_top_level_torch_or_whisperx_import(self):
        tree = ast.parse(Path(whisperx_alignment.__file__).read_text(encoding="utf-8"))
        imported = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        self.assertNotIn("torch", imported)
        self.assertNotIn("torchaudio", imported)
        self.assertNotIn("whisperx", imported)

    def test_a_missing_package_raises_a_clear_no_deps_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            crop = write_wav(os.path.join(tmp, "crop.wav"), 1.0)
            whisperx_alignment.clear_align_model_cache()
            with patch.dict(sys.modules, {"whisperx": None}):
                with self.assertRaises(RuntimeError) as caught:
                    whisperx_alignment.align_reference_line(crop, "hello world", crop_duration=1.0)
        message = str(caught.exception)
        self.assertIn("WhisperX alignment is unavailable", message)
        self.assertIn("--no-deps whisperx==3.8.6", message)

    def test_availability_does_not_require_the_package(self):
        availability = whisperx_alignment.whisperx_availability()
        self.assertEqual(availability["engine"], "whisperx")
        self.assertEqual(availability["alignment_model"], "WAV2VEC2_ASR_BASE_960H")
        self.assertIn("available", availability)
        self.assertEqual(availability["device"], os.environ.get("VRGDG_WHISPERX_DEVICE") or "cpu")

    def test_environment_sets_device_and_model_directory(self):
        with patch.dict(os.environ, {"VRGDG_WHISPERX_DEVICE": "cuda:1", "VRGDG_WHISPERX_MODEL_DIR": "/models/wx"}):
            self.assertEqual(whisperx_alignment.whisperx_device(), "cuda:1")
            self.assertEqual(whisperx_alignment.whisperx_model_dir(), "/models/wx")
        with patch.dict(os.environ, {"VRGDG_WHISPERX_DEVICE": "", "VRGDG_WHISPERX_MODEL_DIR": ""}):
            self.assertEqual(whisperx_alignment.whisperx_device(), "cpu")
            self.assertIsNone(whisperx_alignment.whisperx_model_dir())


class WhisperXAlignmentHelperTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.crop = write_wav(os.path.join(self._tmp.name, "crop.wav"), 3.0)
        self.fake = FakeWhisperX()
        whisperx_alignment.clear_align_model_cache()
        patcher = patch.dict(sys.modules, {"whisperx": self.fake})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(whisperx_alignment.clear_align_model_cache)

    def test_alignment_returns_words_and_scores_and_caches_the_model(self):
        first = whisperx_alignment.align_reference_line(self.crop, "second line", crop_duration=3.0)
        second = whisperx_alignment.align_reference_line(self.crop, "second line", crop_duration=3.0)
        self.assertEqual(self.fake.loads, 1)
        self.assertEqual(self.fake.aligns, 2)
        self.assertEqual(self.fake.audio_loads, 2)
        self.assertEqual([word["text"] for word in first["words"]], ["second", "line"])
        self.assertEqual([word["score"] for word in first["words"]], [0.9, 0.9])
        self.assertEqual(first["model_metadata"]["dictionary_size"], 2)
        self.assertNotIn("dictionary", first["model_metadata"])
        self.assertEqual(second["alignment_model"], "WAV2VEC2_ASR_BASE_960H")
        self.assertEqual(first["device"], "cpu")
        self.assertEqual(self.fake.last_transcript, [{"start": 0.0, "end": 3.0, "text": "second line"}])

    def test_empty_text_or_missing_audio_is_rejected_before_loading(self):
        with self.assertRaisesRegex(ValueError, "lyric line"):
            whisperx_alignment.align_reference_line(self.crop, "   ")
        with self.assertRaisesRegex(ValueError, "not found"):
            whisperx_alignment.align_reference_line(os.path.join(self._tmp.name, "missing.wav"), "text")
        self.assertEqual(self.fake.loads, 0)

    def test_missing_word_times_are_counted_not_guessed(self):
        self.fake.words = [("second", 0.4, 0.8, 0.9), ("line", None, None, None)]
        result = whisperx_alignment.align_reference_line(self.crop, "second line", crop_duration=3.0)
        self.assertEqual([word["text"] for word in result["words"]], ["second"])
        self.assertEqual(result["dropped_words"], 1)


class WhisperXCandidateTests(TimingStemTestCase):
    def setUp(self):
        super().setUp()
        self.stem_audio = write_wav(os.path.join(self._tmp.name, "long_vocal.wav"), 5.0)
        self.stem = self.add_stem(source=self.stem_audio)
        self.add_timing(self.stem["id"])
        self.fake = FakeWhisperX()
        whisperx_alignment.clear_align_model_cache()
        patcher = patch.dict(sys.modules, {"whisperx": self.fake})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(whisperx_alignment.clear_align_model_cache)

    def candidate(self, line=2, **extra):
        return timing_stems.whisperx_refine_candidate({
            "project_folder": self.project,
            "stem_id": self.stem["id"],
            "line": line,
            "expected_source_hash": self.stem["source_hash"],
            **extra,
        })

    def accept_payload(self, candidate):
        return {
            "project_folder": self.project,
            "stem_id": candidate["stem_id"],
            "line": candidate["line"],
            "crop_path": candidate["crop_path"],
            "crop_token": candidate["crop_token"],
            "crop_sha256": candidate["crop_sha256"],
            "crop_start": candidate["crop_start"],
            "crop_end": candidate["crop_end"],
            "reference_lyric": candidate["reference_lyric"],
            "expected_source_hash": candidate["expected_source_hash"],
            "expected_srt_hash": candidate["expected_srt_hash"],
            "expected_cue": candidate["expected_cue"],
            "payload": candidate["payload"],
            "engine": candidate["engine"],
            "alignment_model": candidate["alignment_model"],
            "settings": {"refinement": True, "engine": "whisperx", "alignment_model": candidate["alignment_model"]},
            "duration_seconds": candidate["crop_duration_seconds"],
        }

    def test_candidate_maps_local_words_to_the_full_song_and_warns_on_scores(self):
        self.fake.words = [("second", 0.4, 0.8, 0.2), ("line", 0.9, 1.2, 0.9)]
        candidate = self.candidate(2)
        self.assertTrue(candidate["ok"])
        self.assertEqual(candidate["engine"], "whisperx")
        self.assertEqual(candidate["alignment_model"], "WAV2VEC2_ASR_BASE_960H")
        self.assertEqual(candidate["device"], "cpu")
        self.assertEqual(candidate["crop_start"], 1.7)
        self.assertEqual(candidate["old"], {"start": 2.2, "end": 3.8})
        self.assertEqual(candidate["candidate"], {"start": 2.1, "end": 2.9})
        self.assertEqual([(word["text"], word["start"], word["end"]) for word in candidate["words"]], [
            ("second", 2.1, 2.5), ("line", 2.6, 2.9),
        ])
        self.assertEqual(candidate["word_scores"], [0.2, 0.9])
        self.assertAlmostEqual(candidate["mean_word_score"], 0.55, places=3)
        self.assertEqual(candidate["min_word_score"], 0.2)
        self.assertEqual(candidate["payload"]["segments"][0]["text"], "second line")
        self.assertEqual(candidate["payload"]["segments"][0]["start"], 0.4)
        self.assertEqual(candidate["payload"]["segments"][0]["words"][0]["score"], 0.2)
        self.assertTrue(candidate["estimated"])
        self.assertFalse(candidate["exact"])
        self.assertFalse(candidate["applies_automatically"])
        self.assertTrue(candidate["requires_accept"])
        self.assertTrue(any("scored below 0.50" in warning for warning in candidate["warnings"]))
        self.assertTrue(any("mean word score" in warning for warning in candidate["warnings"]))
        self.assertFalse(any("outside the prepared crop" in warning for warning in candidate["warnings"]))
        self.assertEqual(len(candidate["conflicts"]), 1)
        self.assertTrue(any("moved more than 0.15s" in warning for warning in candidate["warnings"]))

    def test_a_candidate_does_not_change_the_srt_word_payload_manifest_or_approval(self):
        self.approve(self.stem["id"])
        timing = timing_stems.load_manifest(self.project)["stems"][0]["timing"]
        with open(timing["srt_path"], "rb") as handle:
            srt_before = handle.read()
        with open(timing["words_path"], "rb") as handle:
            words_before = handle.read()
        manifest_before = json.dumps(timing_stems.load_manifest(self.project), sort_keys=True)
        self.candidate(2)
        with open(timing["srt_path"], "rb") as handle:
            self.assertEqual(handle.read(), srt_before)
        with open(timing["words_path"], "rb") as handle:
            self.assertEqual(handle.read(), words_before)
        self.assertEqual(json.dumps(timing_stems.load_manifest(self.project), sort_keys=True), manifest_before)
        self.assertFalse(timing_stems.load_manifest(self.project)["approval"].get("stale"))

    def test_accept_uses_the_existing_binding_and_preserves_scores(self):
        self.approve(self.stem["id"])
        candidate = self.candidate(2)
        applied = timing_stems.apply_refine_result(self.accept_payload(candidate))
        self.assertTrue(applied["applied"])
        self.assertEqual(applied["refined"], {"start": 2.1, "end": 2.9})
        self.assertEqual(applied["engine"], "whisperx")
        self.assertEqual(applied["word_scores"], [0.9, 0.9])
        manifest = timing_stems.load_manifest(self.project)
        timing = manifest["stems"][0]["timing"]
        refinement = timing["refinements"][-1]
        self.assertEqual(refinement["engine"], "whisperx")
        self.assertEqual(refinement["alignment_model"], "WAV2VEC2_ASR_BASE_960H")
        self.assertEqual(refinement["word_scores"], [0.9, 0.9])
        with open(timing["words_path"], "r", encoding="utf-8") as handle:
            stored = json.load(handle)
        merged = next(segment for segment in stored["segments"] if segment["text"] == "second line")
        self.assertEqual([word.get("score") for word in merged["words"]], [0.9, 0.9])
        self.assertTrue(manifest["approval"].get("stale"))

    def test_accept_still_rejects_a_changed_srt_revision(self):
        candidate = self.candidate(2)
        timing = timing_stems.load_manifest(self.project)["stems"][0]["timing"]
        with open(timing["srt_path"], "a", encoding="utf-8") as handle:
            handle.write("\n")
        with self.assertRaisesRegex(ValueError, "changed while this refinement was queued"):
            timing_stems.apply_refine_result(self.accept_payload(candidate))

    def test_a_candidate_that_misses_words_or_text_is_reported_for_review(self):
        self.fake.words = [("first", 0.4, 0.8, 0.9)]
        candidate = self.candidate(2)
        self.assertTrue(candidate["ok"])
        self.assertTrue(any("aligned 1 word(s) but the saved line has 2" in warning for warning in candidate["warnings"]))
        self.assertTrue(any("do not spell the saved line" in warning for warning in candidate["warnings"]))

    def test_a_word_outside_the_crop_is_warned_and_still_never_applied(self):
        self.fake.words = [("second", 2.5, 2.8, 0.9), ("line", 2.9, 3.2, 0.9)]
        candidate = self.candidate(2)
        self.assertTrue(any("outside the prepared crop" in warning for warning in candidate["warnings"]))

    def test_the_state_exposes_the_engines_and_availability_without_torch(self):
        state = timing_stems.timing_stems_state({"project_folder": self.project})
        self.assertEqual(state["refinement_engines"], ["stable-ts", "whisperx"])
        self.assertEqual(state["whisperx"]["engine"], "whisperx")
        self.assertIn("available", state["whisperx"])
        self.assertEqual(state["whisperx"]["alignment_model"], "WAV2VEC2_ASR_BASE_960H")

    def test_the_route_is_registered_and_runs_the_candidate_off_the_event_loop(self):
        self.assertIn(
            '@server_instance.routes.post("/vrgdg/music_builder/timing_stems/refine_whisperx")',
            ROUTES_SOURCE,
        )
        self.assertIn("asyncio.to_thread(whisperx_refine_candidate, payload)", ROUTES_SOURCE)


if __name__ == "__main__":
    unittest.main()
