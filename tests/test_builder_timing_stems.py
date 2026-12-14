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
vad_crop_selector = importlib.import_module("vrgdg_timing_pkg.general.vad_crop_selector")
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


class ApprovalWordSnapshotTests(TimingStemTestCase):
    """Approval writes and atomically commits the approval-bound word snapshot."""

    BACKING_LINES = payload(
        (0.6, 2.1, "first line", [("first", 0.6, 1.1), ("line", 1.3, 2.1)]),
        (2.3, 3.9, "second line", [("second", 2.3, 3.1), ("line", 3.2, 3.9)]),
    )

    def setUp(self):
        super().setUp()
        self.stem = self.add_stem()
        self.add_timing(self.stem["id"], TWO_LINES)
        self.approved = self.approve(self.stem["id"])
        self.approval = self.approved["approval"]

    def add_backing(self):
        backing = self.add_stem(
            "Backing vocal",
            "backing_vocal",
            source=write_wav(os.path.join(self._tmp.name, "backing.wav"), 1.0, value=b"\x03\x00\x04\x00"),
        )
        self.add_timing(backing["id"], self.BACKING_LINES)
        return backing

    def read_bytes(self, path):
        with open(path, "rb") as handle:
            return handle.read()

    def test_approval_records_the_snapshot_path_hash_and_stem_sources(self):
        manifest = timing_stems.load_manifest(self.project)
        approval = manifest["approval"]
        self.assertTrue(os.path.isfile(approval["word_snapshot_path"]))
        self.assertRegex(approval["word_snapshot_sha256"], r"^[0-9a-f]{64}$")
        self.assertRegex(approval["approval_revision"], r"^[0-9a-f]{64}$")
        self.assertIsInstance(approval["approved_at_ms"], int)
        with open(approval["word_snapshot_path"], "r", encoding="utf-8") as handle:
            snapshot = json.load(handle)
        self.assertEqual(snapshot["approval_srt_hash"], approval["srt_hash"])
        self.assertEqual(
            timing_stems.scene_plan_snapshot.approved_word_snapshot_sha256(snapshot),
            approval["word_snapshot_sha256"],
        )
        self.assertEqual([cue["source_cue_id"] for cue in snapshot["cues"]], ["c0001", "c0002"])
        self.assertEqual(snapshot["unassigned_word_count"], 0)
        source = approval["stem_sources"][0]
        self.assertEqual(source["stem_id"], self.stem["id"])
        self.assertEqual(source["cue_ids"], ["c0001", "c0002"])
        self.assertEqual(source["words_file_sha256"], snapshot["stem_word_files"][0]["words_file_sha256"])
        self.assertEqual(approval["approval_revision"], timing_stems.scene_plan_snapshot.compute_approval_revision(
            srt_hash=approval["srt_hash"],
            cue_count=approval["cue_count"],
            default_stem_id=approval["default_stem_id"],
            line_sources=approval["line_sources"],
            approved_at_ms=approval["approved_at_ms"],
            stem_sources=approval["stem_sources"],
            word_snapshot_sha256=approval["word_snapshot_sha256"],
        ))

    def test_state_does_not_expose_full_words(self):
        state = timing_stems.timing_stems_state({"project_folder": self.project})
        self.assertIn("word_snapshot_sha256", state["approval"])
        self.assertNotIn("cues", state["approval"])
        serialized = json.dumps(state)
        self.assertNotIn('"source_word_id"', serialized)
        self.assertNotIn('"words"', serialized)

    def test_mixed_stem_approval_merges_every_stem_source(self):
        backing = self.add_backing()
        approved = self.approve(self.stem["id"], line_sources={1: backing["id"]})
        approval = approved["approval"]
        self.assertEqual(
            [source["stem_id"] for source in approval["stem_sources"]],
            sorted([self.stem["id"], backing["id"]]),
        )
        cue_ids = {
            source["stem_id"]: source["cue_ids"] for source in approval["stem_sources"]
        }
        self.assertEqual(cue_ids[self.stem["id"]], ["c0001"])
        self.assertEqual(cue_ids[backing["id"]], ["c0002"])
        with open(approval["word_snapshot_path"], "r", encoding="utf-8") as handle:
            snapshot = json.load(handle)
        self.assertEqual([cue["stem_id"] for cue in snapshot["cues"]], [self.stem["id"], backing["id"]])

    def test_reapproval_of_identical_data_at_a_new_time_is_a_new_revision(self):
        with patch.object(timing_stems, "time", types.SimpleNamespace(time=lambda: 1000.0)):
            first = self.approve(self.stem["id"])["approval"]
        with patch.object(timing_stems, "time", types.SimpleNamespace(time=lambda: 1005.0)):
            second = self.approve(self.stem["id"])["approval"]
        self.assertNotEqual(first["approval_revision"], second["approval_revision"])
        self.assertNotEqual(first["word_snapshot_sha256"], second["word_snapshot_sha256"])
        self.assertEqual(second["approved_at_ms"] - first["approved_at_ms"], 5000)

    def test_words_changed_mid_approval_are_rejected_and_nothing_is_written(self):
        manifest_path = timing_stems._manifest_path(self.project)
        manifest_before = self.read_bytes(manifest_path)
        snapshot_before = self.read_bytes(self.approval["word_snapshot_path"])
        original = timing_stems._stem_words_bundle
        state = {"mutated": False}

        def bundle(stem):
            result = original(stem)
            if not state["mutated"] and result["words_path"]:
                state["mutated"] = True
                with open(result["words_path"], "ab") as handle:
                    handle.write(b" ")
            return result

        with patch.object(timing_stems, "_stem_words_bundle", side_effect=bundle):
            with self.assertRaisesRegex(ValueError, "words for"):
                self.approve(self.stem["id"])
        self.assertEqual(self.read_bytes(manifest_path), manifest_before)
        self.assertEqual(self.read_bytes(self.approval["word_snapshot_path"]), snapshot_before)
        self.assertEqual(
            timing_stems.load_manifest(self.project)["approval"]["word_snapshot_sha256"],
            self.approval["word_snapshot_sha256"],
        )

    def test_a_failed_srt_write_leaves_the_previous_approval_intact(self):
        backing = self.add_backing()
        paths = (
            self.approval["srt_path"],
            self.approval["json_path"],
            self.approval["word_snapshot_path"],
            timing_stems._manifest_path(self.project),
        )
        before = {path: self.read_bytes(path) for path in paths}
        with patch.object(timing_stems, "_atomic_write_text", side_effect=OSError("simulated SRT failure")):
            with self.assertRaises(OSError):
                self.approve(self.stem["id"], line_sources={1: backing["id"]})
        for path, data in before.items():
            self.assertEqual(self.read_bytes(path), data, path)

    def test_a_failed_snapshot_write_restores_the_previous_approval(self):
        backing = self.add_backing()
        srt_path = self.approval["srt_path"]
        json_path = self.approval["json_path"]
        snapshot_path = self.approval["word_snapshot_path"]
        manifest_path = timing_stems._manifest_path(self.project)
        before = {
            path: self.read_bytes(path)
            for path in (srt_path, json_path, snapshot_path, manifest_path)
        }
        original_write = timing_stems._atomic_write_json

        def write_json(path, value):
            if os.path.basename(path) == timing_stems.APPROVED_WORDS_NAME:
                raise OSError("simulated snapshot write failure")
            return original_write(path, value)

        with patch.object(timing_stems, "_atomic_write_json", side_effect=write_json):
            with self.assertRaises(OSError):
                self.approve(self.stem["id"], line_sources={1: backing["id"]})
        for path, data in before.items():
            self.assertEqual(self.read_bytes(path), data, path)
        # The previous approval is still the one the legacy apply path reads.
        preview = timing_stems.preview_apply({"project_folder": self.project, "mode": "create"})
        self.assertEqual(preview["srt_text"], before[srt_path].decode("utf-8"))

    def test_a_failed_manifest_write_restores_every_approval_file(self):
        backing = self.add_backing()
        paths = (
            self.approval["srt_path"],
            self.approval["json_path"],
            self.approval["word_snapshot_path"],
            timing_stems._manifest_path(self.project),
        )
        before = {path: self.read_bytes(path) for path in paths}
        with patch.object(timing_stems, "_save_manifest", side_effect=OSError("simulated manifest failure")):
            with self.assertRaises(OSError):
                self.approve(self.stem["id"], line_sources={1: backing["id"]})
        for path, data in before.items():
            self.assertEqual(self.read_bytes(path), data, path)
        self.assertEqual(
            timing_stems.load_manifest(self.project)["approval"]["approval_revision"],
            self.approval["approval_revision"],
        )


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


class FakeSileroVAD(types.ModuleType):
    """A stand-in ``silero_vad`` module: configurable speech regions and load counting."""

    def __init__(self, sections=None):
        super().__init__("silero_vad")
        self.sections = list(sections if sections is not None else [{"start": 0.45, "end": 2.15}])
        self.loads = 0
        self.calls = 0
        self.last_kwargs = {}

    def load_silero_vad(self, *args, **kwargs):
        self.loads += 1
        return object()

    def get_speech_timestamps(self, audio, model, **kwargs):
        self.calls += 1
        self.last_kwargs = kwargs
        return [dict(section) for section in self.sections]


class VadCropSelectorTests(unittest.TestCase):
    """Region selection is pure logic; Silero and torch are only reached through the model loader."""

    def test_one_plausible_region_is_confident_and_padded_inside_the_crop(self):
        result = vad_crop_selector.select_region([{"start": 1.0, "end": 2.5}], 1.1, 2.4, 4.0)
        self.assertTrue(result["confident"])
        self.assertEqual(result["method"], "silero")
        self.assertTrue(result["changed"])
        self.assertAlmostEqual(result["local"]["start"], 1.0 - vad_crop_selector.CONTEXT_PAD_SECONDS, places=3)
        self.assertAlmostEqual(result["local"]["end"], 2.5 + vad_crop_selector.CONTEXT_PAD_SECONDS, places=3)
        self.assertEqual(result["reasons"], [])

    def test_a_lone_region_with_zero_cue_overlap_is_uncertain(self):
        result = vad_crop_selector.select_region([{"start": 0.0, "end": 0.5}], 1.0, 2.0, 4.0)
        self.assertFalse(result["confident"])
        self.assertEqual(result["local"], {"start": 1.0, "end": 2.0})
        self.assertIn("does not overlap", " ".join(result["reasons"]))

    def test_a_lone_region_with_only_minimal_overlap_is_uncertain(self):
        result = vad_crop_selector.select_region([{"start": 1.01, "end": 1.11}], 1.1, 2.4, 4.0)
        self.assertFalse(result["confident"])
        self.assertEqual(result["local"], {"start": 1.1, "end": 2.4})

    def test_a_clearly_dominant_overlap_is_confident(self):
        result = vad_crop_selector.select_region(
            [{"start": 1.0, "end": 2.6}, {"start": 3.5, "end": 3.7}],
            1.2,
            2.5,
            4.0,
        )
        self.assertTrue(result["confident"])
        self.assertAlmostEqual(result["local"]["start"], 0.94, places=3)

    def test_two_similarly_overlapping_regions_are_uncertain_and_never_confident(self):
        result = vad_crop_selector.select_region(
            [{"start": 0.2, "end": 1.2}, {"start": 1.3, "end": 2.3}],
            0.5,
            2.1,
            2.6,
        )
        self.assertFalse(result["confident"])
        self.assertTrue(result["reasons"])
        self.assertIn("similarly", " ".join(result["reasons"]))
        self.assertTrue(result["warnings"])

    def test_no_region_without_fallback_reports_the_full_interval_as_uncertain(self):
        result = vad_crop_selector.select_region([], 1.0, 2.0, 4.0)
        self.assertFalse(result["confident"])
        self.assertEqual(result["method"], "none")
        self.assertEqual(result["local"], {"start": 1.0, "end": 2.0})
        self.assertIn("no speech", " ".join(result["reasons"]).lower())

    def test_energy_fallback_is_never_confident(self):
        result = vad_crop_selector.select_region([], 1.1, 2.0, 4.0, fallback_region={"start": 1.1, "end": 2.1})
        self.assertFalse(result["confident"])
        self.assertEqual(result["method"], "energy")
        self.assertAlmostEqual(result["local"]["start"], 1.04, places=3)
        self.assertIn("never treated as a confident", " ".join(result["reasons"]))

    def test_short_blips_are_weak_detection(self):
        result = vad_crop_selector.select_region(
            [{"start": 1.0, "end": 1.02}, {"start": 2.0, "end": 2.02}],
            1.0,
            2.0,
            3.0,
        )
        self.assertFalse(result["confident"])
        self.assertIn("weak detection", " ".join(result["reasons"]))

    def test_energy_region_finds_the_loud_window(self):
        samples = [0.0] * (vad_crop_selector.SAMPLE_RATE * 4)
        for index in range(vad_crop_selector.SAMPLE_RATE * 1, vad_crop_selector.SAMPLE_RATE * 2):
            samples[index] = 0.5
        region = vad_crop_selector.energy_guided_region(samples, 1.12, 1.9, 4.0)
        self.assertIsNotNone(region)
        self.assertAlmostEqual(region["start"], 1.0, places=2)
        self.assertAlmostEqual(region["end"], 2.0, places=2)

    def test_sections_that_still_return_sample_indices_are_converted(self):
        sections = vad_crop_selector.normalize_sections(
            [{"start": 16000, "end": 32000}],
            4.0,
        )
        self.assertEqual(sections, [{"start": 1.0, "end": 2.0}])

    def test_the_selector_imports_neither_torch_nor_silero_at_module_scope(self):
        tree = ast.parse(Path(vad_crop_selector.__file__).read_text(encoding="utf-8"))
        imported = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        self.assertNotIn("torch", imported)
        self.assertNotIn("silero_vad", imported)

    def test_the_model_is_loaded_once_behind_the_cache_lock(self):
        fake = FakeSileroVAD()
        vad_crop_selector.clear_model_cache()
        self.addCleanup(vad_crop_selector.clear_model_cache)
        with patch.dict(sys.modules, {"silero_vad": fake}), \
                patch.object(vad_crop_selector, "decode_audio_16k_mono", lambda path: [0.0] * 32000), \
                patch.object(vad_crop_selector, "_to_model_audio", lambda samples: samples):
            with tempfile.TemporaryDirectory() as tmp:
                crop = write_wav(os.path.join(tmp, "crop.wav"), 2.0)
                vad_crop_selector.select_crop_region(crop, cue_local_start=0.5, cue_local_end=1.5, crop_duration=2.0)
                vad_crop_selector.select_crop_region(crop, cue_local_start=0.5, cue_local_end=1.5, crop_duration=2.0)
        self.assertEqual(fake.loads, 1)
        self.assertEqual(fake.calls, 2)
        self.assertEqual(fake.last_kwargs["return_seconds"], True)
        self.assertEqual(fake.last_kwargs["sampling_rate"], 16000)

    def test_a_missing_package_raises_a_clear_no_deps_error(self):
        vad_crop_selector.clear_model_cache()
        with patch.dict(sys.modules, {"silero_vad": None}):
            with tempfile.TemporaryDirectory() as tmp:
                crop = write_wav(os.path.join(tmp, "crop.wav"), 1.0)
                with self.assertRaisesRegex(RuntimeError, "Silero VAD is unavailable"):
                    vad_crop_selector.select_crop_region(crop, cue_local_start=0.5, cue_local_end=1.0, crop_duration=1.0)


class WhisperXAlignmentWindowTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.crop = write_wav(os.path.join(self._tmp.name, "crop.wav"), 3.0)
        self.fake = FakeWhisperX()
        whisperx_alignment.clear_align_model_cache()
        self.addCleanup(whisperx_alignment.clear_align_model_cache)
        patcher = patch.dict(sys.modules, {"whisperx": self.fake})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_the_alignment_window_is_honored_and_word_times_stay_crop_relative(self):
        self.fake.words = [("second", 0.6, 0.9, 0.9), ("line", 1.0, 1.3, 0.9)]
        result = whisperx_alignment.align_reference_line(
            self.crop,
            "second line",
            crop_duration=3.0,
            alignment_start=0.4,
            alignment_end=1.6,
        )
        self.assertEqual(self.fake.last_transcript, [{"start": 0.4, "end": 1.6, "text": "second line"}])
        self.assertEqual(result["alignment_start"], 0.4)
        self.assertEqual(result["alignment_end"], 1.6)
        # Word times are the helper's local values; the caller maps them with the crop start.
        self.assertEqual([(word["text"], word["start"]) for word in result["words"]], [("second", 0.6), ("line", 1.0)])

    def test_default_window_is_the_whole_crop_as_before(self):
        whisperx_alignment.align_reference_line(self.crop, "second line", crop_duration=3.0)
        self.assertEqual(self.fake.last_transcript, [{"start": 0.0, "end": 3.0, "text": "second line"}])

    def test_an_empty_window_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "alignment window is empty"):
            whisperx_alignment.align_reference_line(
                self.crop, "second line", crop_duration=3.0, alignment_start=1.0, alignment_end=1.0,
            )


class ClearTimingStemsTests(TimingStemTestCase):
    def test_clear_moves_stems_and_approval_to_backup_without_touching_project_audio_or_srt(self):
        stem = self.add_stem()
        self.add_timing(stem["id"])
        self.approve(stem["id"])
        project_srt = os.path.join(self.project, "builder_segments.srt")
        with open(project_srt, "wb") as handle:
            handle.write(b"applied scene timing must survive")
        main_before = self.main_audio_bytes()
        with self.assertRaisesRegex(ValueError, "Confirm clearing Timing Stems"):
            timing_stems.clear_timing_stems({"project_folder": self.project})

        result = timing_stems.clear_timing_stems({"project_folder": self.project, "confirm": True})
        self.assertTrue(result["cleared"])
        self.assertEqual(result["cleared_stem_count"], 1)
        self.assertTrue(result["approval_cleared"])
        self.assertTrue(result["main_audio_unchanged"])
        self.assertTrue(result["project_srt_unchanged"])
        self.assertTrue(result["scenes_unchanged"])
        backup = result["backup_path"]
        self.assertTrue(os.path.isdir(backup))
        self.assertFalse(os.path.exists(timing_stems.timing_stems_folder(self.project)))
        with open(os.path.join(backup, "timing_stems.json"), "r", encoding="utf-8") as handle:
            archived = json.load(handle)
        self.assertEqual(len(archived["stems"]), 1)
        self.assertIsNotNone(archived["approval"])
        self.assertEqual(self.main_audio_bytes(), main_before)
        with open(project_srt, "rb") as handle:
            self.assertEqual(handle.read(), b"applied scene timing must survive")
        state = timing_stems.timing_stems_state({"project_folder": self.project})
        self.assertEqual(state["stems"], [])
        self.assertIsNone(state["approval"])

        again = timing_stems.clear_timing_stems({"project_folder": self.project, "confirm": True})
        self.assertFalse(again["cleared"])
        self.assertTrue(again["already_empty"])
        self.assertEqual(again["backup_path"], "")

    def test_repeated_clears_create_distinct_backups(self):
        self.add_stem()
        first = timing_stems.clear_timing_stems({"project_folder": self.project, "confirm": True})
        self.add_stem()
        second = timing_stems.clear_timing_stems({"project_folder": self.project, "confirm": True})
        self.assertNotEqual(first["backup_path"], second["backup_path"])
        self.assertTrue(os.path.isdir(first["backup_path"]))
        self.assertTrue(os.path.isdir(second["backup_path"]))

    def test_clear_route_requires_the_locked_backend_and_confirmation(self):
        self.assertIn('@server_instance.routes.post("/vrgdg/music_builder/timing_stems/clear")', ROUTES_SOURCE)
        self.assertIn("asyncio.to_thread(clear_timing_stems, payload)", ROUTES_SOURCE)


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

    def refine_folder(self):
        return os.path.join(os.path.dirname(self.stem["file_path"]), "refine")

    def refine_wavs(self):
        folder = self.refine_folder()
        if not os.path.isdir(folder):
            return []
        return sorted(name for name in os.listdir(folder) if name.lower().endswith(".wav"))

    def test_a_failed_alignment_deletes_only_the_new_crop(self):
        existing = timing_stems.prepare_refine_crop({
            "project_folder": self.project,
            "stem_id": self.stem["id"],
            "line": 1,
            "expected_source_hash": self.stem["source_hash"],
        })
        timing = timing_stems.load_manifest(self.project)["stems"][0]["timing"]
        with open(timing["srt_path"], "rb") as handle:
            srt_before = handle.read()
        with open(timing["words_path"], "rb") as handle:
            words_before = handle.read()
        manifest_before = json.dumps(timing_stems.load_manifest(self.project), sort_keys=True)
        main_before = self.main_audio_bytes()
        with open(self.stem["file_path"], "rb") as handle:
            stem_before = handle.read()

        with patch.object(self.fake, "align", side_effect=RuntimeError("alignment exploded")):
            with self.assertRaisesRegex(RuntimeError, "alignment exploded"):
                self.candidate(2)

        # Only the crop prepared for the failed attempt is gone; the earlier prepared crop is kept.
        self.assertTrue(os.path.isfile(existing["crop_path"]))
        self.assertEqual(self.refine_wavs(), [os.path.basename(existing["crop_path"])])
        with open(timing["srt_path"], "rb") as handle:
            self.assertEqual(handle.read(), srt_before)
        with open(timing["words_path"], "rb") as handle:
            self.assertEqual(handle.read(), words_before)
        self.assertEqual(json.dumps(timing_stems.load_manifest(self.project), sort_keys=True), manifest_before)
        self.assertEqual(self.main_audio_bytes(), main_before)
        with open(self.stem["file_path"], "rb") as handle:
            self.assertEqual(handle.read(), stem_before)

    def test_a_successful_candidate_keeps_its_prepared_crop(self):
        candidate = self.candidate(2)
        self.assertTrue(candidate["ok"])
        self.assertTrue(os.path.isfile(candidate["crop_path"]))
        self.assertEqual(self.refine_wavs(), [os.path.basename(candidate["crop_path"])])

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

    def test_a_confident_candidate_passes_the_quality_gate_and_require_quality(self):
        self.fake.words = [("second", 0.4, 0.8, 0.9), ("line", 0.9, 1.2, 0.88)]
        candidate = self.candidate(2)
        self.assertTrue(candidate["auto_acceptable"])
        self.assertEqual(candidate["quality_reasons"], [])
        self.assertAlmostEqual(candidate["mean_word_score"], 0.89, places=3)
        self.assertEqual(candidate["min_word_score"], 0.88)
        applied = timing_stems.apply_refine_result({**self.accept_payload(candidate), "require_quality": True})
        self.assertTrue(applied["applied"])
        self.assertTrue(applied["auto_accepted"])

    def test_a_high_mean_with_one_warning_band_word_is_still_auto_acceptable(self):
        # The measured calibration shape: mean 0.624 and lowest 0.484. A single word in the 0.30-0.49
        # band is a review warning, not a hard failure, so this candidate stays eligible for auto-accept.
        self.fake.words = [("second", 0.4, 0.8, 0.484), ("line", 0.9, 1.2, 0.764)]
        candidate = self.candidate(2)
        self.assertAlmostEqual(candidate["mean_word_score"], 0.624, places=3)
        self.assertEqual(candidate["min_word_score"], 0.484)
        self.assertTrue(candidate["auto_acceptable"])
        self.assertEqual(candidate["quality_reasons"], [])
        self.assertTrue(any("scored below 0.50" in warning for warning in candidate["warnings"]))

    def test_a_low_mean_candidate_is_held_for_review(self):
        self.fake.words = [("second", 0.4, 0.8, 0.5), ("line", 0.9, 1.2, 0.55)]
        candidate = self.candidate(2)
        self.assertFalse(candidate["auto_acceptable"])
        self.assertEqual(candidate["mean_word_score"], 0.525)
        self.assertTrue(any("mean word score" in reason for reason in candidate["quality_reasons"]))

    def test_a_single_very_low_word_is_held_even_when_the_mean_reaches_the_floor(self):
        self.fake.words = [("second", 0.4, 0.8, 0.25), ("line", 0.9, 1.2, 0.95)]
        candidate = self.candidate(2)
        self.assertEqual(candidate["mean_word_score"], 0.6)
        self.assertFalse(candidate["auto_acceptable"])
        self.assertTrue(any("lowest word score" in reason for reason in candidate["quality_reasons"]))

    def test_a_missing_word_score_is_held(self):
        self.fake.words = [("second", 0.4, 0.8, None), ("line", 0.9, 1.2, 0.9)]
        candidate = self.candidate(2)
        self.assertFalse(candidate["auto_acceptable"])
        self.assertTrue(any("no usable confidence score" in reason for reason in candidate["quality_reasons"]))

    def test_a_zero_duration_word_is_held(self):
        self.fake.words = [("second", 0.4, 0.4, 0.9), ("line", 0.9, 1.2, 0.9)]
        candidate = self.candidate(2)
        self.assertFalse(candidate["auto_acceptable"])
        self.assertTrue(any("no positive duration" in reason for reason in candidate["quality_reasons"]))

    def test_a_word_count_or_text_mismatch_is_held(self):
        self.fake.words = [("first", 0.4, 0.8, 0.9)]
        candidate = self.candidate(2)
        self.assertFalse(candidate["auto_acceptable"])
        reasons = " ".join(candidate["quality_reasons"])
        self.assertIn("the saved line has 2", reasons)
        self.assertIn("do not spell the saved line", reasons)

    def test_a_dropped_word_is_held(self):
        self.fake.words = [("second", 0.4, 0.8, 0.9), ("line", None, None, None)]
        candidate = self.candidate(2)
        self.assertEqual(candidate["dropped_words"], 1)
        self.assertFalse(candidate["auto_acceptable"])
        self.assertIn("dropped 1 word(s)", " ".join(candidate["quality_reasons"]))

    def test_a_long_internal_gap_alone_does_not_block_auto_accept(self):
        # A sung line may pause mid-phrase; only scores, durations, text and dropped words gate acceptance.
        self.fake.words = [("second", 0.4, 0.7, 0.9), ("line", 2.3, 2.5, 0.9)]
        candidate = self.candidate(2)
        self.assertTrue(candidate["auto_acceptable"])
        self.assertEqual(candidate["quality_reasons"], [])

    def test_require_quality_rejects_before_any_write_and_manual_accept_still_works(self):
        self.fake.words = [("second", 0.4, 0.8, 0.25), ("line", 0.9, 1.2, 0.35)]
        candidate = self.candidate(2)
        self.assertFalse(candidate["auto_acceptable"])
        timing = timing_stems.load_manifest(self.project)["stems"][0]["timing"]
        with open(timing["srt_path"], "rb") as handle:
            srt_before = handle.read()
        with open(timing["words_path"], "rb") as handle:
            words_before = handle.read()
        manifest_before = json.dumps(timing_stems.load_manifest(self.project), sort_keys=True)
        auto_payload = {**self.accept_payload(candidate), "require_quality": True}
        with self.assertRaisesRegex(ValueError, "held for review instead of being auto-accepted"):
            timing_stems.apply_refine_result(auto_payload)
        with open(timing["srt_path"], "rb") as handle:
            self.assertEqual(handle.read(), srt_before)
        with open(timing["words_path"], "rb") as handle:
            self.assertEqual(handle.read(), words_before)
        self.assertEqual(json.dumps(timing_stems.load_manifest(self.project), sort_keys=True), manifest_before)

        manual = timing_stems.apply_refine_result(self.accept_payload(candidate))
        self.assertTrue(manual["applied"])
        self.assertFalse(manual["auto_accepted"])
        self.assertTrue(timing_stems.load_manifest(self.project)["stems"][0]["timing"]["refined"])

    def test_accept_keeps_candidate_warnings_and_stores_mean_and_min(self):
        self.fake.words = [("second", 0.4, 0.8, 0.2), ("line", 0.9, 1.2, 0.9)]
        candidate = self.candidate(2)
        duplicated = list(candidate["warnings"]) + [candidate["warnings"][0]]
        applied = timing_stems.apply_refine_result({
            **self.accept_payload(candidate),
            "candidate_warnings": duplicated,
        })
        self.assertTrue(applied["applied"])
        self.assertEqual(len(applied["warnings"]), len(set(applied["warnings"])))
        for warning in candidate["warnings"]:
            self.assertIn(warning, applied["warnings"])
        self.assertAlmostEqual(applied["mean_word_score"], 0.55, places=3)
        self.assertEqual(applied["min_word_score"], 0.2)
        self.assertEqual(applied["candidate_warnings"], list(dict.fromkeys(candidate["warnings"])))

        timing = timing_stems.load_manifest(self.project)["stems"][0]["timing"]
        self.assertEqual(len(timing["warnings"]), len(set(timing["warnings"])))
        for warning in candidate["warnings"]:
            self.assertIn(warning, timing["warnings"])
        record = timing["refinements"][-1]
        for warning in candidate["warnings"]:
            self.assertIn(warning, record["warnings"])
        self.assertAlmostEqual(record["mean_word_score"], 0.55, places=3)
        self.assertEqual(record["min_word_score"], 0.2)
        self.assertEqual(record["candidate_warnings"], list(dict.fromkeys(candidate["warnings"])))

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


class StabletsCandidateTests(TimingStemTestCase):
    """Stable-ts refinement returns review candidates; Accept remains the only write (via refine_apply)."""

    def setUp(self):
        super().setUp()
        self.stem_audio = write_wav(os.path.join(self._tmp.name, "long_vocal.wav"), 5.0)
        self.stem = self.add_stem(source=self.stem_audio)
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

    def candidate_payload(self, line, refined, prepared=None, stem=None, **extra):
        stem = stem or self.stem
        prepared = prepared or self.prepare(line, stem=stem)
        return {
            "project_folder": self.project,
            "stem_id": stem["id"],
            "line": line,
            "crop_path": prepared["crop_path"],
            "crop_token": prepared["crop_token"],
            "crop_sha256": prepared["crop_sha256"],
            "crop_start": prepared["crop_start"],
            "crop_end": prepared["crop_end"],
            "padding_seconds": prepared["padding_seconds"],
            "reference_lyric": prepared["reference_lyric"],
            "expected_source_hash": prepared["expected_source_hash"],
            "expected_srt_hash": prepared["expected_srt_hash"],
            "expected_cue": prepared["expected_cue"],
            "payload": refined,
            "model_name": "small",
            "settings": {"refinement": True, "engine": "stable-ts", "model_name": "small"},
            "duration_seconds": prepared["crop_duration_seconds"],
            **extra,
        }

    def candidate(self, line=2, refined=None, prepared=None, **extra):
        refined = refined or payload((0.4, 1.2, "second line", [("second", 0.4, 0.8), ("line", 0.9, 1.2)]))
        request = self.candidate_payload(line, refined, prepared=prepared, **extra)
        return timing_stems.stablets_refine_candidate(request)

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
            "model_name": candidate["model_name"],
            "settings": candidate["settings"],
            "duration_seconds": candidate["crop_duration_seconds"],
        }

    def test_candidate_maps_local_words_to_full_song_without_scores(self):
        candidate = self.candidate(2)
        self.assertTrue(candidate["ok"])
        self.assertEqual(candidate["engine"], "stable-ts")
        self.assertEqual(candidate["alignment_engine"], "stable-ts")
        self.assertEqual(candidate["model_name"], "small")
        self.assertEqual(candidate["crop_start"], 1.7)
        self.assertEqual(candidate["old"], {"start": 2.2, "end": 3.8})
        self.assertEqual(candidate["candidate"], {"start": 2.1, "end": 2.9})
        self.assertEqual([(word["text"], word["start"], word["end"]) for word in candidate["words"]], [
            ("second", 2.1, 2.5), ("line", 2.6, 2.9),
        ])
        self.assertTrue(all("score" not in word for word in candidate["words"]))
        self.assertEqual(
            [(word["text"], word["start"], word["end"]) for word in candidate["local_words"]],
            [("second", 0.4, 0.8), ("line", 0.9, 1.2)],
        )
        self.assertEqual(candidate["payload"]["engine"], "stable-ts")
        self.assertEqual(candidate["payload"]["model_name"], "small")
        self.assertEqual(candidate["payload"]["segments"][0]["start"], 0.4)
        self.assertEqual(candidate["payload"]["segments"][0]["end"], 1.2)
        self.assertEqual(candidate["payload"]["segments"][0]["text"], "second line")
        self.assertTrue(all("score" not in word for word in candidate["payload"]["segments"][0]["words"]))
        self.assertTrue(candidate["auto_acceptable"])
        self.assertEqual(candidate["quality_reasons"], [])
        self.assertTrue(candidate["requires_accept"])
        self.assertFalse(candidate["applies_automatically"])
        self.assertFalse(candidate["applied"])
        self.assertTrue(candidate["estimated"])
        self.assertFalse(candidate["exact"])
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

    def test_a_changed_srt_binding_is_rejected(self):
        prepared = self.prepare(2)
        timing = timing_stems.load_manifest(self.project)["stems"][0]["timing"]
        with open(timing["srt_path"], "a", encoding="utf-8") as handle:
            handle.write("\n")
        with self.assertRaisesRegex(ValueError, "changed while this Stable-ts candidate was queued"):
            self.candidate(2, prepared=prepared)

    def test_a_mismatched_result_text_is_rejected(self):
        refined = payload((0.4, 1.2, "another line", [("another", 0.4, 0.8), ("line", 0.9, 1.2)]))
        with self.assertRaisesRegex(ValueError, "does not match line 2"):
            self.candidate(2, refined=refined)

    def test_a_result_outside_the_crop_or_without_segments_is_rejected(self):
        outside = payload((2.7, 3.2, "second line", [("second", 2.7, 2.9), ("line", 3.0, 3.2)]))
        with self.assertRaisesRegex(ValueError, "outside the prepared crop"):
            self.candidate(2, refined=outside)
        with self.assertRaisesRegex(ValueError, "no timestamped segments"):
            self.candidate(2, refined={"segments": []})

    def test_a_missing_or_replaced_crop_is_rejected(self):
        prepared = self.prepare(2)
        with open(prepared["crop_path"], "ab") as handle:
            handle.write(b"\x00")
        with self.assertRaisesRegex(ValueError, "changed or was replaced"):
            self.candidate(2, prepared=prepared)

    def test_accept_is_the_only_write_and_records_stable_ts(self):
        self.approve(self.stem["id"])
        candidate = self.candidate(2)
        applied = timing_stems.apply_refine_result(self.accept_payload(candidate))
        self.assertTrue(applied["applied"])
        self.assertEqual(applied["engine"], "stable-ts")
        self.assertEqual(applied["refined"], {"start": 2.1, "end": 2.9})
        self.assertEqual(applied["word_scores"], [])
        self.assertIsNone(applied["mean_word_score"])
        self.assertIsNone(applied["min_word_score"])
        manifest = timing_stems.load_manifest(self.project)
        timing = manifest["stems"][0]["timing"]
        refinement = timing["refinements"][-1]
        self.assertEqual(refinement["engine"], "stable-ts")
        self.assertEqual(refinement["model_name"], "small")
        self.assertEqual(refinement["word_scores"], [])
        with open(timing["words_path"], "r", encoding="utf-8") as handle:
            stored = json.load(handle)
        merged = next(segment for segment in stored["segments"] if segment["text"] == "second line")
        self.assertTrue(all("score" not in word for word in merged["words"]))
        self.assertTrue(manifest["approval"].get("stale"))

    def test_a_candidate_without_the_mandatory_binding_is_rejected(self):
        prepared = self.prepare(2)
        refined = payload((0.4, 1.2, "second line", [("second", 0.4, 0.8), ("line", 0.9, 1.2)]))
        base = self.candidate_payload(2, refined, prepared=prepared)
        # expected_cue is still present in every case, so a missing SRT revision cannot be bypassed by it.
        cases = [
            ("expected_source_hash", "no expected source hash"),
            ("expected_srt_hash", "no expected SRT revision"),
            ("crop_token", "no crop token"),
            ("crop_sha256", "no crop hash"),
        ]
        for key, fragment in cases:
            with self.subTest(missing=key):
                broken = {field: value for field, value in base.items() if field != key}
                with self.assertRaisesRegex(ValueError, fragment):
                    timing_stems.stablets_refine_candidate(broken)

    def test_a_candidate_token_that_does_not_match_the_filename_is_rejected(self):
        prepared = self.prepare(2)
        refined = payload((0.4, 1.2, "second line", [("second", 0.4, 0.8), ("line", 0.9, 1.2)]))
        broken = {**self.candidate_payload(2, refined, prepared=prepared), "crop_token": "deadbeef"}
        with self.assertRaisesRegex(ValueError, "crop token does not match its file"):
            timing_stems.stablets_refine_candidate(broken)

    def test_accept_enforces_the_same_stablets_binding(self):
        candidate = self.candidate(2)
        base = self.accept_payload(candidate)
        # expected_cue is still present, so a missing SRT revision cannot be bypassed by it.
        cases = [
            ("expected_source_hash", "no expected source hash"),
            ("expected_srt_hash", "no expected SRT revision"),
            ("crop_token", "no crop token"),
        ]
        for key, fragment in cases:
            with self.subTest(missing=key):
                broken = {field: value for field, value in base.items() if field != key}
                with self.assertRaisesRegex(ValueError, fragment):
                    timing_stems.apply_refine_result(broken)
        with self.assertRaisesRegex(ValueError, "crop token does not match its file"):
            timing_stems.apply_refine_result({**base, "crop_token": "deadbeef"})

    def test_legacy_whisperx_accept_still_uses_expected_cue_without_a_srt_hash(self):
        candidate = self.candidate(2)
        legacy = {key: value for key, value in self.accept_payload(candidate).items() if key != "expected_srt_hash"}
        legacy["engine"] = "whisperx"
        applied = timing_stems.apply_refine_result(legacy)
        self.assertTrue(applied["applied"])
        self.assertEqual(applied["engine"], "whisperx")

    def test_accept_preserves_stablets_gap_settings(self):
        candidate = self.candidate(2)
        settings = {
            "refinement": True,
            "engine": "stable-ts",
            "model_name": "small",
            "adjust_gaps": True,
            "duration_threshold": 0.3,
            "one_section": True,
        }
        accept = self.accept_payload(candidate)
        accept["settings"] = settings
        applied = timing_stems.apply_refine_result(accept)
        self.assertTrue(applied["applied"])
        record = timing_stems.load_manifest(self.project)["stems"][0]["timing"]["refinements"][-1]
        self.assertTrue(record["adjusted_gaps"])
        self.assertEqual(record["settings"], settings)

    def test_the_route_is_registered_and_runs_the_candidate_off_the_event_loop(self):
        self.assertIn(
            '@server_instance.routes.post("/vrgdg/music_builder/timing_stems/refine_stablets_candidate")',
            ROUTES_SOURCE,
        )
        self.assertIn("asyncio.to_thread(stablets_refine_candidate, payload)", ROUTES_SOURCE)


class VadGuidedWhisperXCandidateTests(WhisperXCandidateTests):
    """Opt-in VAD guidance narrows the alignment window but never rewrites the prepared crop."""

    def setUp(self):
        super().setUp()
        self.silero = FakeSileroVAD()
        vad_crop_selector.clear_model_cache()
        self.addCleanup(vad_crop_selector.clear_model_cache)
        silero_patcher = patch.dict(sys.modules, {"silero_vad": self.silero})
        silero_patcher.start()
        self.addCleanup(silero_patcher.stop)
        decode_patcher = patch.object(
            vad_crop_selector, "decode_audio_16k_mono", lambda path: [0.0] * 64000
        )
        decode_patcher.start()
        self.addCleanup(decode_patcher.stop)
        tensor_patcher = patch.object(vad_crop_selector, "_to_model_audio", lambda samples: samples)
        tensor_patcher.start()
        self.addCleanup(tensor_patcher.stop)

    def test_a_confident_region_narrows_the_window_and_keeps_the_original_crop(self):
        self.silero.sections = [{"start": 0.45, "end": 2.15}]
        self.fake.words = [("second", 0.5, 0.9, 0.9), ("line", 1.0, 1.3, 0.9)]
        before = timing_stems.prepare_refine_crop({
            "project_folder": self.project,
            "stem_id": self.stem["id"],
            "line": 2,
            "expected_source_hash": self.stem["source_hash"],
        })
        candidate = self.candidate(2, vad_guided=True)
        selection = candidate["crop_selection"]
        self.assertTrue(selection["enabled"])
        self.assertTrue(selection["confident"])
        self.assertTrue(selection["changed"])
        self.assertEqual(selection["method"], "silero")
        # The prepared crop bytes, bounds and binding are unchanged by VAD guidance.
        self.assertEqual(candidate["crop_sha256"], before["crop_sha256"])
        self.assertEqual(candidate["crop_start"], before["crop_start"])
        self.assertEqual(candidate["crop_end"], before["crop_end"])
        # WhisperX was asked for the selected sub-range only...
        self.assertAlmostEqual(self.fake.last_transcript[0]["start"], selection["alignment"]["start"], places=3)
        self.assertAlmostEqual(self.fake.last_transcript[0]["end"], selection["alignment"]["end"], places=3)
        self.assertAlmostEqual(selection["alignment"]["start"], 0.39, places=3)
        # ...but word times remain relative to the original crop.
        self.assertEqual([(word["text"], word["start"]) for word in candidate["words"]], [
            ("second", candidate["crop_start"] + 0.5), ("line", candidate["crop_start"] + 1.0),
        ])
        self.assertEqual(candidate["old"], {"start": 2.2, "end": 3.8})
        self.assertTrue(candidate["auto_acceptable"])
        self.assertEqual(candidate["selection_quality_reasons"], [])
        self.assertEqual(selection["full_song"]["start"], round(candidate["crop_start"] + 0.39, 3))

    def test_an_ambiguous_selection_aligns_the_full_crop_and_blocks_auto_accept(self):
        self.silero.sections = [{"start": 0.2, "end": 1.2}, {"start": 1.3, "end": 2.3}]
        self.fake.words = [("second", 0.4, 0.8, 0.2), ("line", 0.9, 1.2, 0.9)]
        candidate = self.candidate(2, vad_guided=True)
        selection = candidate["crop_selection"]
        self.assertFalse(selection["confident"])
        self.assertEqual(selection["alignment"], {"start": 0.0, "end": 2.6})
        self.assertEqual(self.fake.last_transcript[0]["start"], 0.0)
        self.assertEqual(self.fake.last_transcript[0]["end"], 2.6)
        self.assertFalse(candidate["auto_acceptable"])
        self.assertTrue(candidate["selection_quality_reasons"])
        joined = " ".join(candidate["quality_reasons"])
        self.assertIn("similarly", joined)
        # Acoustic reasons are not lost when both kinds are present.
        self.assertIn("mean word score", joined)

    def test_uncertain_selection_blocks_require_quality_before_writes_but_manual_accept_works(self):
        self.silero.sections = [{"start": 0.2, "end": 1.2}, {"start": 1.3, "end": 2.3}]
        self.fake.words = [("second", 0.4, 0.8, 0.9), ("line", 0.9, 1.2, 0.9)]
        candidate = self.candidate(2, vad_guided=True)
        self.assertFalse(candidate["auto_acceptable"])
        timing = timing_stems.load_manifest(self.project)["stems"][0]["timing"]
        with open(timing["srt_path"], "rb") as handle:
            srt_before = handle.read()
        with open(timing["words_path"], "rb") as handle:
            words_before = handle.read()
        manifest_before = json.dumps(timing_stems.load_manifest(self.project), sort_keys=True)
        auto_payload = {
            **self.accept_payload(candidate),
            "require_quality": True,
            "selection_quality_reasons": candidate["selection_quality_reasons"],
        }
        with self.assertRaisesRegex(ValueError, "held for review instead of being auto-accepted"):
            timing_stems.apply_refine_result(auto_payload)
        with open(timing["srt_path"], "rb") as handle:
            self.assertEqual(handle.read(), srt_before)
        with open(timing["words_path"], "rb") as handle:
            self.assertEqual(handle.read(), words_before)
        self.assertEqual(json.dumps(timing_stems.load_manifest(self.project), sort_keys=True), manifest_before)

        manual = timing_stems.apply_refine_result({
            **self.accept_payload(candidate),
            "selection_quality_reasons": candidate["selection_quality_reasons"],
        })
        self.assertTrue(manual["applied"])
        self.assertFalse(manual["auto_accepted"])
        self.assertEqual(manual["selection_quality_reasons"], candidate["selection_quality_reasons"])
        record = timing_stems.load_manifest(self.project)["stems"][0]["timing"]["refinements"][-1]
        self.assertEqual(record["selection_quality_reasons"], candidate["selection_quality_reasons"])

    def test_vad_off_changes_nothing_and_still_aligns_the_whole_crop(self):
        self.fake.words = [("second", 0.4, 0.8, 0.9), ("line", 0.9, 1.2, 0.9)]
        candidate = self.candidate(2)
        selection = candidate["crop_selection"]
        self.assertFalse(selection["enabled"])
        self.assertEqual(selection["method"], "none")
        self.assertEqual(selection["alignment"], {"start": 0.0, "end": 2.6})
        self.assertEqual(self.fake.last_transcript, [{"start": 0.0, "end": 2.6, "text": "second line"}])
        self.assertTrue(candidate["auto_acceptable"])
        self.assertEqual(candidate["selection_quality_reasons"], [])
        self.assertEqual(self.silero.calls, 0)

    def test_vad_models_are_cached_across_candidates(self):
        self.fake.words = [("second", 0.4, 0.8, 0.9), ("line", 0.9, 1.2, 0.9)]
        self.candidate(1, vad_guided=True)
        self.candidate(2, vad_guided=True)
        self.assertEqual(self.silero.loads, 1)

    def test_a_missing_silero_package_asks_the_user_to_install_or_turn_it_off(self):
        with patch.dict(sys.modules, {"silero_vad": None}):
            with self.assertRaisesRegex(RuntimeError, "Turn the 'Use VAD/energy-guided crop selection"):
                self.candidate(2, vad_guided=True)


class ReviewCropMediaTests(TimingStemTestCase):
    """Audio review of one candidate: the prepared crop is served by binding, never by path."""

    def setUp(self):
        super().setUp()
        self.stem_audio = write_wav(os.path.join(self._tmp.name, "long_vocal.wav"), 5.0)
        self.stem = self.add_stem(source=self.stem_audio)
        self.add_timing(self.stem["id"])

    def prepare(self, line=2, stem=None):
        stem = stem or self.stem
        return timing_stems.prepare_refine_crop({
            "project_folder": self.project,
            "stem_id": stem["id"],
            "line": line,
            "expected_source_hash": stem["source_hash"],
        })

    def review_payload(self, prepared, **extra):
        return {
            "project_folder": self.project,
            "stem_id": prepared["stem_id"],
            "line": prepared["line"],
            "crop_token": prepared["crop_token"],
            "crop_sha256": prepared["crop_sha256"],
            **extra,
        }

    def assert_review_error(self, payload, status, text):
        with self.assertRaises(timing_stems.TimingReviewError) as caught:
            timing_stems.resolve_review_crop(payload)
        self.assertEqual(caught.exception.status, status)
        self.assertIn(text, str(caught.exception))
        return caught.exception

    def test_the_prepared_crop_is_resolved_from_the_manifest_binding(self):
        prepared = self.prepare(2)
        resolved = timing_stems.resolve_review_crop(self.review_payload(prepared))
        self.assertEqual(resolved["stem_id"], self.stem["id"])
        self.assertEqual(resolved["line"], 2)
        self.assertEqual(resolved["crop_path"], os.path.realpath(prepared["crop_path"]))
        self.assertEqual(resolved["crop_sha256"], prepared["crop_sha256"])
        # A JSON number that arrives as an integral float still means line 2.
        self.assertEqual(timing_stems.resolve_review_crop(self.review_payload(prepared, line=2.0))["line"], 2)
        self.assertEqual((resolved["cue"]["start"], resolved["cue"]["end"]), (2.2, 3.8))
        self.assertEqual(
            timing_stems.review_crop_audio_path(self.review_payload(prepared)),
            os.path.realpath(prepared["crop_path"]),
        )

    def test_peaks_read_only_the_crop_and_report_its_full_song_bounds(self):
        prepared = self.prepare(2)
        result = timing_stems.review_crop_peaks(self.review_payload(prepared, max_points=128))
        self.assertEqual(
            sorted(result),
            ["channels", "crop_end", "crop_start", "duration", "ok", "peaks", "sample_rate"],
        )
        self.assertTrue(result["ok"])
        self.assertGreater(len(result["peaks"]), 0)
        self.assertLessEqual(len(result["peaks"]), 128)
        self.assertTrue(all(0.0 <= peak <= 1.0 for peak in result["peaks"]))
        self.assertAlmostEqual(result["duration"], 2.6, places=2)
        self.assertGreater(result["sample_rate"], 0)
        self.assertGreaterEqual(result["channels"], 1)
        # Padding is equal on both sides of the saved cue (2.2-3.8 s), so the crop is 1.7-4.3 s.
        self.assertEqual((result["crop_start"], result["crop_end"]), (1.7, 4.3))

    def test_review_uses_original_crop_bounds_after_the_cue_is_edited(self):
        prepared = self.prepare(2)
        timing = timing_stems.load_manifest(self.project)["stems"][0]["timing"]
        with open(timing["srt_path"], "r", encoding="utf-8") as handle:
            edited = handle.read().replace("00:00:02,200", "00:00:03,000").replace("00:00:03,800", "00:00:04,800")
        with open(timing["srt_path"], "w", encoding="utf-8") as handle:
            handle.write(edited)
        result = timing_stems.review_crop_peaks(self.review_payload(
            prepared,
            crop_start=prepared["crop_start"],
            crop_end=prepared["crop_end"],
        ))
        self.assertEqual((result["crop_start"], result["crop_end"]), (prepared["crop_start"], prepared["crop_end"]))
        with self.assertRaisesRegex(timing_stems.TimingReviewError, "bounds do not match"):
            timing_stems.review_crop_peaks(self.review_payload(prepared, crop_start=0.0, crop_end=1.0))

    def test_peaks_default_to_a_bounded_canvas_count(self):
        prepared = self.prepare(2)
        default = timing_stems.review_crop_peaks(self.review_payload(prepared))
        self.assertLessEqual(len(default["peaks"]), timing_stems.REVIEW_DEFAULT_PEAKS)
        self.assertGreater(len(default["peaks"]), timing_stems.REVIEW_DEFAULT_PEAKS // 2)
        capped = timing_stems.review_crop_peaks(self.review_payload(prepared, max_points=timing_stems.REVIEW_MAX_PEAKS))
        self.assertLessEqual(len(capped["peaks"]), timing_stems.REVIEW_MAX_PEAKS)
        self.assertGreater(len(capped["peaks"]), timing_stems.REVIEW_DEFAULT_PEAKS)
        self.assertEqual(timing_stems.normalize_review_max_points(None), 2000)
        self.assertEqual(timing_stems.normalize_review_max_points("64"), 64)

    def test_crop_bounds_are_rebuilt_from_the_crop_length_and_edge_clamps(self):
        self.assertEqual(timing_stems.review_crop_bounds(0.5, 2.0, 2.5, 5.0), (0.0, 2.5))
        self.assertEqual(timing_stems.review_crop_bounds(4.5, 4.9, 1.5, 5.0), (3.5, 5.0))
        self.assertEqual(timing_stems.review_crop_bounds(2.2, 3.8, 2.6, 5.0), (1.7, 4.3))
        with self.assertRaises(timing_stems.TimingReviewError):
            timing_stems.review_crop_bounds(2.2, 3.8, 1.0, 5.0)
        with self.assertRaises(timing_stems.TimingReviewError):
            timing_stems.review_crop_bounds(3.8, 2.2, 2.6, 5.0)
        with self.assertRaises(timing_stems.TimingReviewError):
            timing_stems.review_crop_bounds(0.5, 2.0, 0.0, 5.0)

    def test_a_missing_project_stem_timing_or_crop_is_not_found(self):
        missing_project = self.review_payload(self.prepare(2))
        missing_project["project_folder"] = os.path.join(self._tmp.name, "not-a-project")
        self.assert_review_error(missing_project, 400, "does not exist")

        prepared = self.prepare(2)
        unknown_stem = self.review_payload(prepared, stem_id="no-such-stem")
        self.assert_review_error(unknown_stem, 404, "Timing stem not found")

        bare = self.add_stem("No timing", "other", source=write_wav(os.path.join(self._tmp.name, "bare.wav"), 2.0))
        no_timing = self.review_payload(prepared, stem_id=bare["id"])
        self.assert_review_error(no_timing, 404, "Generate timing")

        os.unlink(prepared["crop_path"])
        self.assert_review_error(self.review_payload(prepared), 404, "was not found")

    def test_a_token_or_hash_that_does_not_match_the_crop_is_rejected(self):
        prepared = self.prepare(2)
        self.assert_review_error(
            self.review_payload(prepared, crop_token="deadbeefdeadbeef"), 404, "was not found"
        )
        self.assert_review_error(self.review_payload(prepared, crop_sha256="0" * 64), 400, "changed or was replaced")
        self.assert_review_error(self.review_payload(prepared, crop_sha256="not-a-hash"), 400, "SHA-256")
        self.assert_review_error(self.review_payload(prepared, crop_sha256=""), 400, "SHA-256")
        self.assert_review_error(self.review_payload(prepared, crop_token=""), 400, "crop token")

    def test_traversal_attempts_never_name_a_file(self):
        prepared = self.prepare(2)
        for token in ("../../project_audio/project_audio.wav", "/etc/passwd", "line-0002-..", "A" * 16):
            self.assert_review_error(self.review_payload(prepared, crop_token=token), 400, "crop token")
        for line in ("2/../../x", "0", "-1", "abc", "2.5", True):
            self.assert_review_error(self.review_payload(prepared, line=line), 400, "1-based line")
        # A valid number beyond the saved SRT is refused instead of probing another file.
        self.assert_review_error(self.review_payload(prepared, line=3), 400, "outside")
        # The request cannot carry a path at all: only the binding fields are read.
        extra_path = self.review_payload(prepared, audio_path=self.main_audio, crop_path=self.main_audio)
        self.assertEqual(
            timing_stems.resolve_review_crop(extra_path)["crop_path"], os.path.realpath(prepared["crop_path"])
        )

    def test_a_symlink_escape_from_the_crop_or_refine_folder_is_rejected(self):
        prepared = self.prepare(2)
        outside = os.path.join(self._tmp.name, "outside")
        os.makedirs(outside, exist_ok=True)
        outside_crop = os.path.join(outside, "line-0002-copy.wav")
        os.replace(prepared["crop_path"], outside_crop)
        os.symlink(outside_crop, prepared["crop_path"])
        self.assert_review_error(self.review_payload(prepared), 400, "outside this stem's refine folder")

        prepared = self.prepare(2)
        refine_folder = os.path.dirname(prepared["crop_path"])
        outside_refine = os.path.join(self._tmp.name, "outside_refine")
        os.replace(refine_folder, outside_refine)
        os.symlink(outside_refine, refine_folder)
        self.assert_review_error(self.review_payload(prepared), 400, "outside the Timing Stems folder")

    def test_invalid_max_points_is_rejected_before_any_audio_is_decoded(self):
        prepared = self.prepare(2)
        for value in (0, -1, 100000, "many", 2.5, True):
            with self.assertRaises(timing_stems.TimingReviewError) as caught:
                timing_stems.review_crop_peaks(self.review_payload(prepared, max_points=value))
            self.assertEqual(caught.exception.status, 400)
            self.assertIn("max_points", str(caught.exception))

    def test_review_leaves_the_manifest_srt_and_main_audio_untouched(self):
        prepared = self.prepare(2)
        timing = timing_stems.load_manifest(self.project)["stems"][0]["timing"]
        with open(timing["srt_path"], "rb") as handle:
            srt_before = handle.read()
        manifest_before = json.dumps(timing_stems.load_manifest(self.project), sort_keys=True)
        main_before = self.main_audio_bytes()

        timing_stems.resolve_review_crop(self.review_payload(prepared))
        timing_stems.review_crop_peaks(self.review_payload(prepared))

        with open(timing["srt_path"], "rb") as handle:
            self.assertEqual(handle.read(), srt_before)
        self.assertEqual(json.dumps(timing_stems.load_manifest(self.project), sort_keys=True), manifest_before)
        self.assertEqual(self.main_audio_bytes(), main_before)

        # The existing Accept path still works with the same prepared crop binding.
        applied = timing_stems.apply_refine_result({
            "project_folder": self.project,
            "stem_id": self.stem["id"],
            "line": 2,
            "crop_path": prepared["crop_path"],
            "crop_token": prepared["crop_token"],
            "crop_sha256": prepared["crop_sha256"],
            "crop_start": prepared["crop_start"],
            "crop_end": prepared["crop_end"],
            "reference_lyric": prepared["reference_lyric"],
            "expected_source_hash": prepared["expected_source_hash"],
            "expected_srt_hash": prepared["expected_srt_hash"],
            "expected_cue": prepared["expected_cue"],
            "payload": payload((0.4, 1.2, "second line", [("second", 0.4, 0.8), ("line", 0.9, 1.2)])),
            "duration_seconds": prepared["crop_duration_seconds"],
        })
        self.assertTrue(applied["applied"])
        self.assertEqual(applied["refined"], {"start": 2.1, "end": 2.9})

    def test_review_routes_are_registered_and_run_off_the_event_loop(self):
        self.assertIn(
            '@server_instance.routes.get("/vrgdg/music_builder/timing_stems/review_audio")', ROUTES_SOURCE
        )
        self.assertIn(
            '@server_instance.routes.post("/vrgdg/music_builder/timing_stems/review_peaks")', ROUTES_SOURCE
        )
        self.assertIn("asyncio.to_thread(review_crop_audio_path, payload)", ROUTES_SOURCE)
        self.assertIn("asyncio.to_thread(review_crop_peaks, payload)", ROUTES_SOURCE)
        self.assertIn("except TimingReviewError as exc", ROUTES_SOURCE)
        self.assertIn("return web.FileResponse(crop_path)", ROUTES_SOURCE)
        self.assertIn('"crop_sha256": request.query.get("crop_sha256", "")', ROUTES_SOURCE)


class FullStemSourceMediaTests(TimingStemTestCase):
    """The whole stem audio and its waveform, resolved from the manifest, never by path."""

    def setUp(self):
        super().setUp()
        self.stem_audio = write_wav(os.path.join(self._tmp.name, "full_vocal.wav"), 5.0)
        self.stem = self.add_stem(source=self.stem_audio)
        self.add_timing(self.stem["id"])
        timing_stems.clear_stem_peaks_cache()
        self.addCleanup(timing_stems.clear_stem_peaks_cache)

    def media_payload(self, **extra):
        return {
            "project_folder": self.project,
            "stem_id": self.stem["id"],
            "source_hash": self.stem["source_hash"],
            **extra,
        }

    def stem_record(self, **changes):
        manifest = timing_stems.load_manifest(self.project)
        stem = next(record for record in manifest["stems"] if record["id"] == self.stem["id"])
        stem.update(changes)
        timing_stems._save_manifest(self.project, manifest)
        return stem

    def assert_media_error(self, payload, status, text):
        with self.assertRaises(timing_stems.TimingStemMediaError) as caught:
            timing_stems.resolve_stem_source_audio(payload)
        self.assertEqual(caught.exception.status, status)
        self.assertIn(text, str(caught.exception))
        return caught.exception

    def counting_reader(self):
        """The real peak reader with a call log, so cache reuse is measured instead of assumed."""
        calls = []
        real = builder_audio._read_audio_peaks

        def reader(audio_path, target_peaks=1600):
            calls.append((audio_path, target_peaks))
            return real(audio_path, target_peaks)

        return calls, reader

    def test_the_whole_stem_audio_is_served_from_the_manifest_record(self):
        resolved = timing_stems.resolve_stem_source_audio(self.media_payload())
        expected_path = os.path.realpath(self.stem["file_path"])
        self.assertEqual(resolved["stem_id"], self.stem["id"])
        self.assertEqual(resolved["audio_path"], expected_path)
        self.assertEqual(resolved["source_hash"], self.stem["source_hash"])
        self.assertEqual(timing_stems.stem_source_audio_path(self.media_payload()), expected_path)
        # The served file is the full five-second stem copy, not a prepared line crop.
        with open(resolved["audio_path"], "rb") as handle:
            self.assertEqual(handle.read(), Path(self.stem_audio).read_bytes())
        # An upper-case hash is still the same hash.
        self.assertEqual(
            timing_stems.stem_source_audio_path(self.media_payload(source_hash=self.stem["source_hash"].upper())),
            expected_path,
        )
        # Fields that name other files are ignored: only the manifest binding is read.
        extra = self.media_payload(audio_path=self.main_audio, file_path=self.main_audio, path=self.main_audio)
        self.assertEqual(timing_stems.stem_source_audio_path(extra), expected_path)

    def test_the_whole_stem_media_routes_leave_the_rest_of_the_project_untouched(self):
        timing = timing_stems.load_manifest(self.project)["stems"][0]["timing"]
        with open(timing["srt_path"], "rb") as handle:
            srt_before = handle.read()
        manifest_before = json.dumps(timing_stems.load_manifest(self.project), sort_keys=True)
        main_before = self.main_audio_bytes()

        timing_stems.resolve_stem_source_audio(self.media_payload())
        timing_stems.stem_source_peaks(self.media_payload(max_points=256))

        with open(timing["srt_path"], "rb") as handle:
            self.assertEqual(handle.read(), srt_before)
        self.assertEqual(json.dumps(timing_stems.load_manifest(self.project), sort_keys=True), manifest_before)
        self.assertEqual(self.main_audio_bytes(), main_before)

    def test_peaks_cover_the_whole_stem_and_report_its_format(self):
        result = timing_stems.stem_source_peaks(self.media_payload(max_points=128))
        self.assertEqual(sorted(result), ["channels", "duration", "ok", "peaks", "sample_rate"])
        self.assertTrue(result["ok"])
        self.assertGreater(len(result["peaks"]), 0)
        self.assertLessEqual(len(result["peaks"]), 128)
        self.assertTrue(all(0.0 <= peak <= 1.0 for peak in result["peaks"]))
        # The whole stem is measured, not one line crop.
        self.assertAlmostEqual(result["duration"], 5.0, places=2)
        self.assertGreater(result["sample_rate"], 0)
        self.assertGreaterEqual(result["channels"], 1)

        default = timing_stems.stem_source_peaks(self.media_payload())
        self.assertLessEqual(len(default["peaks"]), timing_stems.STEM_PEAKS_DEFAULT_POINTS)
        self.assertGreater(len(default["peaks"]), timing_stems.STEM_PEAKS_DEFAULT_POINTS // 2)
        capped = timing_stems.stem_source_peaks(self.media_payload(max_points=timing_stems.STEM_PEAKS_MAX_POINTS))
        self.assertLessEqual(len(capped["peaks"]), timing_stems.STEM_PEAKS_MAX_POINTS)
        self.assertGreater(len(capped["peaks"]), timing_stems.STEM_PEAKS_DEFAULT_POINTS)

    def test_the_peaks_cache_reuses_a_decode_and_a_changed_hash_decodes_again(self):
        calls, reader = self.counting_reader()
        with patch.object(builder_audio, "_read_audio_peaks", reader):
            first = timing_stems.stem_source_peaks(self.media_payload(max_points=256))
            second = timing_stems.stem_source_peaks(self.media_payload(max_points=256))
            self.assertEqual(len(calls), 1)
            self.assertEqual(first, second)

            # A different point count is a different waveform and decodes once of its own.
            timing_stems.stem_source_peaks(self.media_payload(max_points=512))
            self.assertEqual(len(calls), 2)
            timing_stems.stem_source_peaks(self.media_payload(max_points=512))
            self.assertEqual(len(calls), 2)

            # Replace the stem audio: the recorded and requested hash move together, so the file is
            # accepted again, but the old cached waveform (keyed by the old hash) is never returned.
            write_wav(self.stem["file_path"], 2.0)
            new_hash = hashlib.sha256(Path(self.stem["file_path"]).read_bytes()).hexdigest()
            self.assertNotEqual(new_hash, self.stem["source_hash"])
            self.stem_record(source_hash=new_hash)
            replaced = timing_stems.stem_source_peaks(self.media_payload(source_hash=new_hash, max_points=256))
            self.assertEqual(len(calls), 3)
            self.assertAlmostEqual(replaced["duration"], 2.0, places=2)

        # The stale cached waveform is gone from the request path, not merely unused.
        with patch.object(builder_audio, "_read_audio_peaks", side_effect=AssertionError("stale cache")):
            with self.assertRaises(timing_stems.TimingStemMediaError):
                timing_stems.stem_source_peaks(self.media_payload(source_hash=self.stem["source_hash"]))

    def test_the_cache_is_small_and_evicts_the_oldest_entry(self):
        entries = []
        for points in range(1, timing_stems.STEM_PEAKS_CACHE_ENTRIES + 3):
            entries.append(timing_stems.stem_source_peaks(self.media_payload(max_points=points))["peaks"])
        self.assertLessEqual(len(timing_stems._STEM_PEAKS_CACHE), timing_stems.STEM_PEAKS_CACHE_ENTRIES)
        self.assertEqual(len(entries), timing_stems.STEM_PEAKS_CACHE_ENTRIES + 2)
        # A cached entry is returned as a copy, so a caller cannot mutate the shared waveform.
        cached = timing_stems.stem_source_peaks(
            self.media_payload(max_points=timing_stems.STEM_PEAKS_CACHE_ENTRIES + 2)
        )["peaks"]
        cached[0] = 99.0
        self.assertNotEqual(
            timing_stems.stem_source_peaks(
                self.media_payload(max_points=timing_stems.STEM_PEAKS_CACHE_ENTRIES + 2)
            )["peaks"][0],
            99.0,
        )

    def test_a_missing_project_stem_or_audio_file_is_not_found(self):
        missing_project = self.media_payload(project_folder=os.path.join(self._tmp.name, "not-a-project"))
        self.assert_media_error(missing_project, 400, "does not exist")
        self.assert_media_error(self.media_payload(stem_id="no-such-stem"), 404, "Timing stem not found")

        # A stem with no recorded audio, then a manifest that names a file that is gone.
        self.stem_record(file_path="")
        self.assert_media_error(self.media_payload(), 404, "is missing")
        self.stem_record(file_path=self.stem["file_path"])
        os.unlink(self.stem["file_path"])
        self.assert_media_error(self.media_payload(), 404, "was not found")

    def test_a_malformed_mismatched_or_stale_source_hash_is_rejected(self):
        self.assert_media_error(self.media_payload(source_hash=""), 400, "SHA-256")
        self.assert_media_error(self.media_payload(source_hash="not-a-hash"), 400, "SHA-256")
        self.assert_media_error(self.media_payload(source_hash="0" * 64), 400, "changed since it was added")

        # Same recorded hash, different bytes on disk: the hash is re-read, not trusted from the manifest.
        write_wav(os.path.join(self._tmp.name, "other.wav"), 1.0, value=b"\x03\x00\x04\x00")
        os.replace(os.path.join(self._tmp.name, "other.wav"), self.stem["file_path"])
        self.assert_media_error(self.media_payload(), 400, "changed on disk")

    def test_a_traversal_or_symlink_escape_is_rejected_without_serving_another_file(self):
        main_hash = hashlib.sha256(Path(self.main_audio).read_bytes()).hexdigest()
        stems_root = os.path.join(self.project, "project_audio", "timing_stems")
        # A manifest path that climbs out of the Timing Stems folder to the main project audio.
        self.stem_record(file_path=os.path.join(stems_root, "..", "project_audio.wav"), source_hash=main_hash)
        self.assert_media_error(
            self.media_payload(source_hash=main_hash), 400, "outside the Timing Stems folder"
        )

        # A symlink inside the folder that points at the main project audio is resolved and rejected.
        outside = os.path.join(self._tmp.name, "outside_main.wav")
        os.replace(self.main_audio, outside)
        self.stem_record(file_path=self.stem["file_path"], source_hash=main_hash)
        os.unlink(self.stem["file_path"])
        os.symlink(outside, self.stem["file_path"])
        self.assert_media_error(
            self.media_payload(source_hash=main_hash), 400, "outside the Timing Stems folder"
        )

        # A file inside the folder that is not supported audio is rejected, never served.
        text_file = os.path.join(stems_root, "notes.txt")
        with open(text_file, "w", encoding="utf-8") as handle:
            handle.write("not audio")
        text_hash = hashlib.sha256(Path(text_file).read_bytes()).hexdigest()
        self.stem_record(file_path=text_file, source_hash=text_hash)
        self.assert_media_error(self.media_payload(source_hash=text_hash), 400, "not a supported audio format")

    def test_max_points_is_validated_before_any_audio_is_decoded(self):
        calls, reader = self.counting_reader()
        with patch.object(builder_audio, "_read_audio_peaks", reader):
            for value in (0, -1, 20001, "many", 2.5, True):
                with self.assertRaises(timing_stems.TimingStemMediaError) as caught:
                    timing_stems.stem_source_peaks(self.media_payload(max_points=value))
                self.assertEqual(caught.exception.status, 400)
                self.assertIn("max_points", str(caught.exception))
            self.assertEqual(calls, [])
        self.assertEqual(timing_stems.normalize_stem_max_points(None), 4000)
        self.assertEqual(timing_stems.normalize_stem_max_points("64"), 64)
        self.assertEqual(timing_stems.normalize_stem_max_points(timing_stems.STEM_PEAKS_MAX_POINTS), 20000)

    def test_the_stem_media_routes_are_registered_and_run_off_the_event_loop(self):
        self.assertIn(
            '@server_instance.routes.get("/vrgdg/music_builder/timing_stems/stem_audio")', ROUTES_SOURCE
        )
        self.assertIn(
            '@server_instance.routes.post("/vrgdg/music_builder/timing_stems/stem_peaks")', ROUTES_SOURCE
        )
        self.assertIn("asyncio.to_thread(stem_source_audio_path, payload)", ROUTES_SOURCE)
        self.assertIn("asyncio.to_thread(stem_source_peaks, payload)", ROUTES_SOURCE)
        self.assertIn("except TimingStemMediaError as exc", ROUTES_SOURCE)
        self.assertIn("return web.FileResponse(audio_path)", ROUTES_SOURCE)
        self.assertIn('"source_hash": request.query.get("source_hash", "")', ROUTES_SOURCE)
        self.assertIn("from .timing_stems import", ROUTES_SOURCE)


class ReviewCropDeleteTests(TimingStemTestCase):
    """Dispose of one candidate's prepared crop by the same binding the review routes already use."""

    def setUp(self):
        super().setUp()
        self.stem_audio = write_wav(os.path.join(self._tmp.name, "long_vocal.wav"), 5.0)
        self.stem = self.add_stem(source=self.stem_audio)
        self.add_timing(self.stem["id"])

    def prepare(self, line=2):
        return timing_stems.prepare_refine_crop({
            "project_folder": self.project,
            "stem_id": self.stem["id"],
            "line": line,
            "expected_source_hash": self.stem["source_hash"],
        })

    def delete_payload(self, prepared, **extra):
        return {
            "project_folder": self.project,
            "stem_id": prepared["stem_id"],
            "line": prepared["line"],
            "crop_token": prepared["crop_token"],
            "crop_sha256": prepared["crop_sha256"],
            **extra,
        }

    def assert_delete_error(self, payload, status, text):
        with self.assertRaises(timing_stems.TimingReviewError) as caught:
            timing_stems.delete_review_crop(payload)
        self.assertEqual(caught.exception.status, status)
        self.assertIn(text, str(caught.exception))
        return caught.exception

    def stem_files(self):
        timing = timing_stems.load_manifest(self.project)["stems"][0]["timing"]
        return timing

    def test_a_valid_delete_removes_only_the_prepared_crop(self):
        self.approve(self.stem["id"])
        prepared = self.prepare(2)
        crop_path = prepared["crop_path"]
        refine_folder = os.path.dirname(crop_path)
        timing = self.stem_files()
        with open(timing["srt_path"], "rb") as handle:
            srt_before = handle.read()
        with open(timing["words_path"], "rb") as handle:
            words_before = handle.read()
        manifest_before = json.dumps(timing_stems.load_manifest(self.project), sort_keys=True)
        main_before = self.main_audio_bytes()
        with open(self.stem["file_path"], "rb") as handle:
            stem_before = handle.read()

        result = timing_stems.delete_review_crop(self.delete_payload(prepared))

        self.assertEqual(result, {"ok": True, "deleted": True})
        self.assertFalse(os.path.exists(crop_path))
        self.assertTrue(os.path.isdir(refine_folder))
        with open(timing["srt_path"], "rb") as handle:
            self.assertEqual(handle.read(), srt_before)
        with open(timing["words_path"], "rb") as handle:
            self.assertEqual(handle.read(), words_before)
        self.assertEqual(json.dumps(timing_stems.load_manifest(self.project), sort_keys=True), manifest_before)
        self.assertEqual(self.main_audio_bytes(), main_before)
        with open(self.stem["file_path"], "rb") as handle:
            self.assertEqual(handle.read(), stem_before)
        # An approval that used the stem is not made stale by disposing of a review crop.
        self.assertFalse(timing_stems.load_manifest(self.project)["approval"].get("stale"))

    def test_a_token_or_hash_mismatch_deletes_nothing(self):
        prepared_line_one = self.prepare(1)
        prepared_line_two = self.prepare(2)
        # A token from another prepared line resolves to a file that does not exist for line 2.
        self.assert_delete_error(
            self.delete_payload(prepared_line_two, crop_token=prepared_line_one["crop_token"]),
            404,
            "was not found",
        )
        self.assertTrue(os.path.isfile(prepared_line_one["crop_path"]))
        self.assertTrue(os.path.isfile(prepared_line_two["crop_path"]))
        # A stale or invented hash is refused before anything is removed.
        self.assert_delete_error(
            self.delete_payload(prepared_line_two, crop_sha256="0" * 64), 400, "changed or was replaced"
        )
        self.assert_delete_error(self.delete_payload(prepared_line_two, crop_sha256="not-a-hash"), 400, "SHA-256")
        self.assert_delete_error(self.delete_payload(prepared_line_two, crop_token=""), 400, "crop token")
        self.assertTrue(os.path.isfile(prepared_line_two["crop_path"]))

    def test_a_second_delete_of_the_same_crop_is_not_found(self):
        prepared = self.prepare(2)
        first = timing_stems.delete_review_crop(self.delete_payload(prepared))
        self.assertEqual(first, {"ok": True, "deleted": True})
        self.assert_delete_error(self.delete_payload(prepared), 404, "was not found")

    def test_traversal_and_extra_paths_cannot_name_another_file(self):
        prepared = self.prepare(2)
        for token in ("../../project_audio/project_audio.wav", "/etc/passwd", "line-0002-..", "A" * 16):
            self.assert_delete_error(self.delete_payload(prepared, crop_token=token), 400, "crop token")
        for line in ("2/../../x", "0", "-1", "abc", "2.5", True):
            self.assert_delete_error(self.delete_payload(prepared, line=line), 400, "1-based line")
        # A path in the request is ignored: only the manifest binding is read, and the main audio survives.
        extra_path = self.delete_payload(prepared, audio_path=self.main_audio, crop_path=self.main_audio)
        self.assertEqual(timing_stems.delete_review_crop(extra_path), {"ok": True, "deleted": True})
        self.assertTrue(os.path.isfile(self.main_audio))
        self.assertFalse(os.path.exists(prepared["crop_path"]))

    def test_a_symlink_escape_is_rejected_and_deletes_nothing(self):
        prepared = self.prepare(2)
        outside = os.path.join(self._tmp.name, "outside")
        os.makedirs(outside, exist_ok=True)
        outside_crop = os.path.join(outside, "line-0002-copy.wav")
        os.replace(prepared["crop_path"], outside_crop)
        os.symlink(outside_crop, prepared["crop_path"])
        self.assert_delete_error(self.delete_payload(prepared), 400, "outside this stem's refine folder")
        self.assertTrue(os.path.isfile(outside_crop))

        prepared = self.prepare(2)
        refine_folder = os.path.dirname(prepared["crop_path"])
        outside_refine = os.path.join(self._tmp.name, "outside_refine")
        os.replace(refine_folder, outside_refine)
        os.symlink(outside_refine, refine_folder)
        self.assert_delete_error(self.delete_payload(prepared), 400, "outside the Timing Stems folder")
        self.assertTrue(os.path.isfile(prepared["crop_path"]))

    def test_the_delete_route_is_registered_and_runs_off_the_event_loop(self):
        self.assertIn(
            '@server_instance.routes.post("/vrgdg/music_builder/timing_stems/review_crop/delete")', ROUTES_SOURCE
        )
        self.assertIn("asyncio.to_thread(delete_review_crop, payload)", ROUTES_SOURCE)
        self.assertIn("from .timing_stems import", ROUTES_SOURCE)
        self.assertIn('{"ok": True, "deleted": True}', Path(
            ROOT / "builder" / "timing_stems.py"
        ).read_text(encoding="utf-8"))


class SaveReviewRevisionTests(TimingStemTestCase):
    """An SRT buffer opened before a newer generation/refinement must not overwrite newer cues."""

    def setUp(self):
        super().setUp()
        self.stem = self.add_stem()
        self.add_timing(self.stem["id"])

    def timing(self):
        return timing_stems.load_manifest(self.project)["stems"][0]["timing"]

    def srt_text(self):
        with open(self.timing()["srt_path"], "r", encoding="utf-8") as handle:
            return handle.read()

    def srt_bytes(self):
        with open(self.timing()["srt_path"], "rb") as handle:
            return handle.read()

    def test_a_matching_revision_saves_the_edit(self):
        opened = self.srt_text()
        revision = hashlib.sha256(opened.encode("utf-8")).hexdigest()
        edited = opened.replace("00:00:02,200", "00:00:02,300")
        self.assertNotEqual(edited, opened)

        result = timing_stems.save_review({
            "project_folder": self.project,
            "stem_id": self.stem["id"],
            "expected_srt_hash": revision,
            "srt_text": edited,
        })

        self.assertTrue(result["ok"])
        self.assertEqual(self.srt_text(), edited)
        timing = self.timing()
        self.assertTrue(timing["edited"])
        self.assertEqual(timing["srt_hash"], hashlib.sha256(edited.encode("utf-8")).hexdigest())
        self.assertEqual([(cue["start"], cue["end"]) for cue in result["cues"]], [(0.5, 2.0), (2.3, 3.8)])

    def test_a_changed_current_srt_is_rejected_before_any_write(self):
        self.approve(self.stem["id"])
        stale_revision = hashlib.sha256(self.srt_text().encode("utf-8")).hexdigest()
        stale_buffer = self.srt_text().replace("00:00:02,200", "00:00:02,900")
        # A newer generation replaces the SRT after the editor opened, so the buffered revision is stale.
        self.add_timing(self.stem["id"], data=payload(
            (0.5, 2.0, "first line", [("first", 0.5, 1.0), ("line", 1.2, 2.0)]),
            (2.2, 3.6, "second line", [("second", 2.2, 3.0), ("line", 3.1, 3.6)]),
        ))
        newer_bytes = self.srt_bytes()
        newer_hash = self.timing()["srt_hash"]
        manifest_before = json.dumps(timing_stems.load_manifest(self.project), sort_keys=True)
        approval_before = json.dumps(
            timing_stems.load_manifest(self.project).get("approval"), sort_keys=True
        )

        with self.assertRaisesRegex(ValueError, "changed while it was open for review"):
            timing_stems.save_review({
                "project_folder": self.project,
                "stem_id": self.stem["id"],
                "expected_srt_hash": stale_revision,
                "srt_text": stale_buffer,
                "review_status": "approved",
            })

        self.assertEqual(self.srt_bytes(), newer_bytes)
        self.assertEqual(self.timing()["srt_hash"], newer_hash)
        self.assertEqual(json.dumps(timing_stems.load_manifest(self.project), sort_keys=True), manifest_before)
        self.assertEqual(
            json.dumps(timing_stems.load_manifest(self.project).get("approval"), sort_keys=True),
            approval_before,
        )

    def test_a_missing_expected_hash_keeps_the_legacy_behavior(self):
        opened = self.srt_text()
        edited = opened.replace("00:00:02,200", "00:00:02,300")
        result = timing_stems.save_review({
            "project_folder": self.project,
            "stem_id": self.stem["id"],
            "srt_text": edited,
        })
        self.assertTrue(result["ok"])
        self.assertEqual(self.srt_text(), edited)
        self.assertTrue(self.timing()["edited"])

        # An empty hash is treated the same as an absent one.
        second = edited.replace("00:00:02,300", "00:00:02,350")
        timing_stems.save_review({
            "project_folder": self.project,
            "stem_id": self.stem["id"],
            "expected_srt_hash": "",
            "srt_text": second,
        })
        self.assertEqual(self.srt_text(), second)

    def test_a_malformed_expected_hash_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "not a SHA-256 revision"):
            timing_stems.save_review({
                "project_folder": self.project,
                "stem_id": self.stem["id"],
                "expected_srt_hash": "not-a-hash",
                "srt_text": self.srt_text(),
            })


def indexed_payload(*lines):
    """A timestamped payload whose segments record their 1-based line index, as the extractor writes it."""
    data = payload(*lines)
    for position, segment in enumerate(data["segments"], start=1):
        segment["index"] = position
    return data


REPEATED_LINES = payload(
    (0.2, 1.0, "la la", [("la", 0.2, 0.6), ("la", 0.7, 1.0)]),
    (1.2, 2.0, "la la", [("la", 1.2, 1.6), ("la", 1.7, 2.0)]),
)
REPEATED_LINES_INDEXED = indexed_payload(
    (0.2, 1.0, "la la", [("la", 0.2, 0.6), ("la", 0.7, 1.0)]),
    (1.2, 2.0, "la la", [("la", 1.2, 1.6), ("la", 1.7, 2.0)]),
)


class SaveTimingLinesTests(TimingStemTestCase):
    """The unified line editor: the complete lyric list saved with its word payload, atomically."""

    def setUp(self):
        super().setUp()
        # This route rejects a line past the stem's end, so the stem audio must cover the edited cues.
        self.stem = self.add_stem(
            source=write_wav(os.path.join(self._tmp.name, "line-editor.wav"), 5.0, value=b"\x11\x00\x12\x00")
        )
        self.add_timing(self.stem["id"])

    def timing(self):
        return timing_stems.load_manifest(self.project)["stems"][0]["timing"]

    def srt_text(self):
        with open(self.timing()["srt_path"], "r", encoding="utf-8") as handle:
            return handle.read()

    def srt_bytes(self):
        with open(self.timing()["srt_path"], "rb") as handle:
            return handle.read()

    def words_bytes(self):
        with open(self.timing()["words_path"], "rb") as handle:
            return handle.read()

    def words(self):
        return json.loads(self.words_bytes().decode("utf-8"))

    def revision(self):
        return hashlib.sha256(self.srt_text().encode("utf-8")).hexdigest()

    def current_lines(self):
        return [dict(cue) for cue in timing_stems.parse_srt_cues(self.srt_text())]

    def save(self, lines, expected_srt_hash=None, **extra):
        return timing_stems.save_timing_lines({
            "project_folder": self.project,
            "stem_id": self.stem["id"],
            "expected_srt_hash": self.revision() if expected_srt_hash is None else expected_srt_hash,
            "lines": lines,
            **extra,
        })

    def edited(self, index, **changes):
        lines = self.current_lines()
        lines[index - 1].update(changes)
        return lines

    def snapshot(self):
        return {
            "srt": self.srt_bytes(),
            "words": self.words_bytes(),
            "manifest": json.dumps(timing_stems.load_manifest(self.project), sort_keys=True),
        }

    def assert_snapshot_unchanged(self, before):
        self.assertEqual(self.srt_bytes(), before["srt"])
        self.assertEqual(self.words_bytes(), before["words"])
        self.assertEqual(json.dumps(timing_stems.load_manifest(self.project), sort_keys=True), before["manifest"])

    def test_the_complete_matching_list_is_a_no_op(self):
        before = self.snapshot()
        result = self.save(self.current_lines())
        self.assertTrue(result["ok"])
        self.assertEqual(result["edited"], 0)
        self.assertEqual(result["cue_count"], 2)
        self.assertEqual(result["edited_lines"], [])
        self.assertEqual(result["manual_warnings"], [])
        self.assertTrue(result["estimated"])
        self.assertFalse(result["exact"])
        self.assert_snapshot_unchanged(before)

    def test_a_matching_revision_saves_the_srt_and_the_manifest(self):
        result = self.save(self.edited(2, start=2.3, end=3.9))
        self.assertTrue(result["ok"])
        self.assertEqual(result["edited"], 1)
        self.assertEqual(result["stem_id"], self.stem["id"])
        self.assertTrue(result["estimated"])
        self.assertFalse(result["exact"])
        self.assertEqual(
            [(cue["start"], cue["end"]) for cue in result["cues"]],
            [(0.5, 2.0), (2.3, 3.9)],
        )
        self.assertEqual(self.srt_text(), result["srt_text"])
        self.assertIn("00:00:02,300 --> 00:00:03,900", self.srt_text())
        self.assertEqual(result["srt_hash"], self.revision())
        timing = self.timing()
        self.assertTrue(timing["edited"])
        self.assertEqual(timing["cue_count"], 2)
        self.assertEqual(timing["manual_edit_count"], 1)
        self.assertNotIn("refinements", timing)  # a manual edit is not a WhisperX refinement
        self.assertEqual(timing["manual_edits"][0]["transformation"], "shift")
        self.assertEqual(timing["manual_edits"][0]["timing_source"], "manual_shift")
        self.assertEqual(timing["manual_edits"][0]["old"], {"start": 2.2, "end": 3.8, "text": "second line"})
        self.assertEqual(timing["manual_edits"][0]["new"], {"start": 2.3, "end": 3.9, "text": "second line"})

    def test_a_start_move_shifts_word_times_by_the_same_delta(self):
        result = self.save(self.edited(2, start=2.3, end=3.9))
        self.assertEqual(result["edited_lines"][0]["transformation"], "shift")
        self.assertEqual(result["edited_lines"][0]["word_timing"], "shifted")
        self.assertTrue(result["word_payload_updated"])
        words = self.words()["segments"][1]["words"]
        self.assertEqual([(word["text"], word["start"], word["end"]) for word in words], [
            ("second", 2.3, 3.1),
            ("line", 3.2, 3.9),
        ])
        segment = self.words()["segments"][1]
        self.assertEqual(segment["timing_source"], "manual_shift")
        self.assertEqual((segment["start"], segment["end"]), (2.3, 3.9))
        self.assertEqual(segment["text"], "second line")
        # The unchanged first line keeps its words and gains no timing source.
        self.assertEqual(self.words()["segments"][0]["words"][0]["start"], 0.5)
        self.assertNotIn("timing_source", self.words()["segments"][0])

    def test_a_text_only_edit_keeps_the_word_tokens_and_syncs_the_segment_text(self):
        before_words = self.words()
        result = self.save(self.edited(1, text="First line!"))
        self.assertEqual(result["edited"], 1)
        self.assertEqual(result["edited_lines"][0]["transformation"], "text_only")
        self.assertEqual(result["manual_warnings"], [])
        segment = self.words()["segments"][0]
        self.assertEqual(segment["text"], "First line!")
        self.assertEqual(segment["words"], before_words["segments"][0]["words"])
        self.assertNotIn("timing_source", segment)
        self.assertIn("First line!", self.srt_text())
        self.assertEqual(self.timing()["warnings"], [])

    def test_a_changed_normalized_text_keeps_old_word_times_and_warns(self):
        before_words = self.words()["segments"][0]["words"]
        result = self.save(self.edited(1, text="first rhyme"))
        self.assertEqual(result["edited"], 1)
        self.assertEqual(result["edited_lines"][0]["transformation"], "text_only")
        self.assertEqual(result["edited_lines"][0]["word_timing"], "preserved")
        self.assertEqual(len(result["manual_warnings"]), 1)
        self.assertEqual(result["manual_warnings"][0]["line"], 1)
        self.assertEqual(result["manual_warnings"][0]["kind"], "text_unverified")
        self.assertIn("not aligned to the new text", result["manual_warnings"][0]["message"])
        segment = self.words()["segments"][0]
        self.assertEqual(segment["text"], "first rhyme")
        self.assertEqual(segment["timing_source"], "text_unverified")
        self.assertEqual(segment["words"], before_words)  # never pretend the new words were aligned
        self.assertEqual((segment["start"], segment["end"]), (0.5, 2.0))
        timing = self.timing()
        self.assertEqual(timing["manual_warnings"], result["manual_warnings"])
        self.assertIn(result["manual_warnings"][0]["message"], timing["warnings"])

    def test_a_duration_change_scales_word_times_and_warns_for_review(self):
        result = self.save(self.edited(2, start=2.2, end=4.6))
        self.assertEqual(result["edited_lines"][0]["transformation"], "scale")
        self.assertEqual(result["edited_lines"][0]["word_timing"], "scaled")
        self.assertEqual(len(result["manual_warnings"]), 1)
        self.assertEqual(result["manual_warnings"][0]["kind"], "manual_scaled")
        self.assertIn("scaled", result["manual_warnings"][0]["message"])
        segment = self.words()["segments"][1]
        self.assertEqual(segment["timing_source"], "manual_scaled")
        words = segment["words"]
        self.assertEqual([(word["text"], word["start"], word["end"]) for word in words], [
            ("second", 2.2, 3.4),
            ("line", 3.55, 4.6),
        ])
        self.assertEqual(segment["duration"], 2.4)
        self.assertTrue(all(2.2 <= word["start"] < word["end"] <= 4.6 for word in words))
        self.assertEqual([word["start"] for word in words], sorted(word["start"] for word in words))

    def test_a_repeated_lyric_line_without_an_index_is_rejected_as_ambiguous(self):
        self.add_timing(self.stem["id"], data=REPEATED_LINES)
        before = self.snapshot()
        with self.assertRaisesRegex(ValueError, "identical segments and no line index"):
            self.save(self.edited(2, start=1.3, end=2.1))
        self.assert_snapshot_unchanged(before)

    def test_a_repeated_lyric_line_is_edited_by_its_recorded_index(self):
        self.add_timing(self.stem["id"], data=REPEATED_LINES_INDEXED)
        first_words_before = self.words()["segments"][0]["words"]
        result = self.save(self.edited(2, start=1.3, end=2.1))
        self.assertEqual(result["edited"], 1)
        segments = self.words()["segments"]
        self.assertEqual(segments[0]["words"], first_words_before)
        self.assertEqual([(word["start"], word["end"]) for word in segments[1]["words"]], [(1.3, 1.7), (1.8, 2.1)])
        self.assertEqual(segments[1]["timing_source"], "manual_shift")

    def test_a_stale_srt_revision_is_rejected_before_any_write(self):
        stale_revision = self.revision()
        stale_lines = self.edited(1, start=0.4, end=1.9)
        # A newer generation replaces the SRT after the editor opened.
        self.add_timing(self.stem["id"], data=payload(
            (0.5, 2.0, "first line", [("first", 0.5, 1.0), ("line", 1.2, 2.0)]),
            (2.2, 3.6, "second line", [("second", 2.2, 3.0), ("line", 3.1, 3.6)]),
        ))
        before = self.snapshot()
        with self.assertRaisesRegex(ValueError, "changed while it was open in the line editor"):
            self.save(stale_lines, expected_srt_hash=stale_revision)
        self.assert_snapshot_unchanged(before)

    def test_the_revision_is_required_and_must_be_a_sha256(self):
        with self.assertRaisesRegex(ValueError, "must send the SRT revision"):
            self.save(self.current_lines(), expected_srt_hash="")
        with self.assertRaisesRegex(ValueError, "not a SHA-256 revision"):
            self.save(self.current_lines(), expected_srt_hash="not-a-hash")

    def test_a_cue_count_or_index_mismatch_is_rejected(self):
        before = self.snapshot()
        with self.assertRaisesRegex(ValueError, "has 2 timed lines"):
            self.save(self.current_lines()[:1])
        extra = self.current_lines() + [{"index": 3, "start": 4.0, "end": 4.5, "text": "third"}]
        with self.assertRaisesRegex(ValueError, "has 2 timed lines"):
            self.save(extra)
        duplicate = self.current_lines()
        duplicate[1]["index"] = 1
        with self.assertRaisesRegex(ValueError, "more than once"):
            self.save(duplicate)
        out_of_range = self.current_lines()
        out_of_range[1]["index"] = 3
        with self.assertRaisesRegex(ValueError, "outside the saved timing"):
            self.save(out_of_range)
        self.assert_snapshot_unchanged(before)

    def test_impossible_lines_are_rejected_before_any_write(self):
        before = self.snapshot()
        with self.assertRaisesRegex(ValueError, "may not overlap"):
            self.save(self.edited(2, start=1.5))
        with self.assertRaisesRegex(ValueError, "positive duration"):
            self.save(self.edited(1, end=0.5))
        with self.assertRaisesRegex(ValueError, "no lyric text"):
            self.save(self.edited(1, text="   "))
        with self.assertRaisesRegex(ValueError, "non-finite"):
            self.save(self.edited(1, start=float("nan")))
        with self.assertRaisesRegex(ValueError, "ends at"):
            self.save(self.edited(2, end=5.5))
        self.assert_snapshot_unchanged(before)

    def test_an_approval_becomes_stale_while_the_main_audio_and_scenes_are_untouched(self):
        approval = self.approve(self.stem["id"])
        with open(approval["approval"]["srt_path"], "rb") as handle:
            approved_bytes = handle.read()
        main_audio_bytes = self.main_audio_bytes()
        result = self.save(self.edited(2, start=2.3, end=3.9))
        self.assertTrue(result["approval_stale"])
        manifest = timing_stems.load_manifest(self.project)
        self.assertTrue(manifest["approval"]["stale"])
        self.assertIn("line editor", manifest["approval"]["stale_reason"])
        with open(approval["approval"]["srt_path"], "rb") as handle:
            self.assertEqual(handle.read(), approved_bytes)
        self.assertEqual(self.main_audio_bytes(), main_audio_bytes)
        self.assertFalse(os.path.exists(os.path.join(self.project, "builder_segments.srt")))

    def test_a_failed_srt_write_changes_nothing(self):
        before = self.snapshot()
        srt_path = os.path.abspath(self.timing()["srt_path"])
        original = timing_stems._atomic_write_text

        def failing(path, text, *args, **kwargs):
            if os.path.abspath(path) == srt_path:
                raise OSError("injected SRT write failure")
            return original(path, text, *args, **kwargs)

        with patch.object(timing_stems, "_atomic_write_text", side_effect=failing):
            with self.assertRaisesRegex(OSError, "injected SRT write failure"):
                self.save(self.edited(2, start=2.3, end=3.9))
        self.assert_snapshot_unchanged(before)

    def test_a_failed_words_write_restores_the_srt(self):
        before = self.snapshot()
        words_path = os.path.abspath(self.timing()["words_path"])
        original = timing_stems._atomic_write_json

        def failing(path, value, *args, **kwargs):
            if os.path.abspath(path) == words_path:
                raise OSError("injected words write failure")
            return original(path, value, *args, **kwargs)

        with patch.object(timing_stems, "_atomic_write_json", side_effect=failing):
            with self.assertRaisesRegex(OSError, "injected words write failure"):
                self.save(self.edited(2, start=2.3, end=3.9))
        self.assert_snapshot_unchanged(before)

    def test_a_failed_manifest_write_restores_both_files(self):
        before = self.snapshot()
        with patch.object(timing_stems, "_save_manifest", side_effect=OSError("injected manifest write failure")):
            with self.assertRaisesRegex(OSError, "injected manifest write failure"):
                self.save(self.edited(2, start=2.3, end=3.9))
        self.assert_snapshot_unchanged(before)
        # The same request still saves once the injected failure is gone.
        result = self.save(self.edited(2, start=2.3, end=3.9))
        self.assertEqual(result["edited"], 1)

    def test_a_later_refinement_clears_that_lines_manual_warning(self):
        self.save(self.edited(2, start=2.2, end=4.6))
        self.assertEqual(len(self.timing()["manual_warnings"]), 1)
        prepared = timing_stems.prepare_refine_crop({
            "project_folder": self.project,
            "stem_id": self.stem["id"],
            "line": 2,
            "expected_source_hash": self.stem["source_hash"],
        })
        timing_stems.apply_refine_result({
            "project_folder": self.project,
            "stem_id": self.stem["id"],
            "line": 2,
            "crop_path": prepared["crop_path"],
            "crop_token": prepared["crop_token"],
            "crop_sha256": prepared["crop_sha256"],
            "crop_start": prepared["crop_start"],
            "crop_end": prepared["crop_end"],
            "reference_lyric": prepared["reference_lyric"],
            "expected_source_hash": prepared["expected_source_hash"],
            "expected_srt_hash": prepared["expected_srt_hash"],
            "expected_cue": prepared["expected_cue"],
            "payload": payload((0.4, 1.2, "second line", [("second", 0.4, 0.8), ("line", 0.9, 1.2)])),
        })
        timing = self.timing()
        self.assertEqual(timing["manual_warnings"], [])
        self.assertEqual(timing["manual_edits"], [])
        self.assertFalse([item for item in timing["warnings"] if "scaled" in item.lower()])
        self.assertEqual(self.words()["segments"][1]["timing_source"], "local_refine")

    def test_a_word_payload_without_segments_still_saves_the_srt_and_warns(self):
        with open(self.timing()["words_path"], "w", encoding="utf-8") as handle:
            json.dump({"segments": []}, handle)
        result = self.save(self.edited(2, start=2.3, end=3.9))
        self.assertEqual(result["edited"], 1)
        self.assertFalse(result["word_payload_updated"])
        self.assertTrue(any("no segments" in warning for warning in result["warnings"]))
        self.assertIn("00:00:02,300 --> 00:00:03,900", self.srt_text())

    def test_scaling_keeps_every_word_positive_and_inside_the_new_line(self):
        self.add_timing(self.stem["id"], data=indexed_payload(
            (0.5, 2.0, "first line", [("first", 0.5, 1.0), ("line", 1.2, 2.0)]),
            (2.2, 3.8, "second line", [("second", 2.2, 3.0), ("line", 3.1, 3.8)]),
        ))
        # A stored token with no width at all must not survive the scale as a zero-duration word.
        payload_doc = self.words()
        payload_doc["segments"][1]["words"][1]["end"] = payload_doc["segments"][1]["words"][1]["start"]
        with open(self.timing()["words_path"], "w", encoding="utf-8") as handle:
            json.dump(payload_doc, handle)
        result = self.save(self.edited(2, start=2.2, end=2.6))
        self.assertEqual(result["edited"], 1)
        words = self.words()["segments"][1]["words"]
        self.assertTrue(all(word["end"] > word["start"] for word in words))
        self.assertTrue(all(2.2 <= word["start"] and word["end"] <= 2.6 for word in words))
        self.assertEqual([word["start"] for word in words], sorted(word["start"] for word in words))

    def test_a_timing_only_save_keeps_text_unverified_words_and_source(self):
        # 1) A text change keeps the old words and marks the line text_unverified.
        self.save(self.edited(1, text="first rhyme"))
        segment_after_text = self.words()["segments"][0]
        self.assertEqual(segment_after_text["timing_source"], "text_unverified")
        words_before = segment_after_text["words"]
        # 2) A start move on that same line must not shift word times any more.
        result = self.save(self.edited(1, start=0.4, end=1.9))
        self.assertEqual(result["edited"], 1)
        item = result["edited_lines"][0]
        self.assertEqual(item["transformation"], "shift")
        self.assertEqual(item["timing_source"], "text_unverified")
        self.assertEqual(item["word_timing"], "preserved")
        self.assertTrue(item["text_unverified"])
        segment = self.words()["segments"][0]
        self.assertEqual(segment["words"], words_before)
        self.assertEqual(segment["timing_source"], "text_unverified")
        self.assertEqual((segment["start"], segment["end"]), (0.5, 2.0))
        self.assertEqual(segment["text"], "first rhyme")
        # The cue itself did move, and the retained warning still explains the untouched words.
        self.assertEqual((result["cues"][0]["start"], result["cues"][0]["end"]), (0.4, 1.9))
        self.assertIn("00:00:00,400 --> 00:00:01,900", self.srt_text())
        self.assertTrue(any("not aligned to the new text" in warning for warning in result["warnings"]))
        timing = self.timing()
        self.assertEqual(len(timing["manual_warnings"]), 1)
        self.assertEqual([edit["transformation"] for edit in timing["manual_edits"]], ["text_only", "shift"])
        self.assertTrue(timing["manual_edits"][1]["text_unverified"])
        # 3) A duration change on the same line must not scale them either.
        result = self.save(self.edited(1, start=0.4, end=2.1))
        self.assertEqual(result["edited_lines"][0]["transformation"], "scale")
        self.assertEqual(result["edited_lines"][0]["word_timing"], "preserved")
        segment = self.words()["segments"][0]
        self.assertEqual(segment["words"], words_before)
        self.assertEqual(segment["timing_source"], "text_unverified")
        self.assertEqual(len(self.timing()["manual_warnings"]), 1)
        self.assertEqual(
            [edit["transformation"] for edit in self.timing()["manual_edits"]], ["text_only", "shift", "scale"]
        )
        # The other line's words were never involved.
        self.assertEqual(self.words()["segments"][1]["words"][0]["start"], 2.2)

    def test_a_refinement_after_a_text_unverified_timing_edit_still_clears_the_line(self):
        self.save(self.edited(1, text="first rhyme"))
        self.save(self.edited(1, start=0.4, end=1.9))
        prepared = timing_stems.prepare_refine_crop({
            "project_folder": self.project,
            "stem_id": self.stem["id"],
            "line": 1,
            "expected_source_hash": self.stem["source_hash"],
        })
        timing_stems.apply_refine_result({
            "project_folder": self.project,
            "stem_id": self.stem["id"],
            "line": 1,
            "crop_path": prepared["crop_path"],
            "crop_token": prepared["crop_token"],
            "crop_sha256": prepared["crop_sha256"],
            "crop_start": prepared["crop_start"],
            "crop_end": prepared["crop_end"],
            "reference_lyric": prepared["reference_lyric"],
            "expected_source_hash": prepared["expected_source_hash"],
            "expected_srt_hash": prepared["expected_srt_hash"],
            "expected_cue": prepared["expected_cue"],
            "payload": payload((0.4, 1.2, "first rhyme", [("first", 0.4, 0.8), ("rhyme", 0.9, 1.2)])),
        })
        timing = self.timing()
        self.assertEqual(timing["manual_warnings"], [])
        self.assertEqual(timing["manual_edits"], [])
        self.assertEqual(self.words()["segments"][0]["timing_source"], "local_refine")

    def test_the_save_lines_route_is_registered_and_runs_off_the_event_loop(self):
        self.assertIn(
            '@server_instance.routes.post("/vrgdg/music_builder/timing_stems/save_lines")', ROUTES_SOURCE
        )
        self.assertIn("asyncio.to_thread(save_timing_lines, payload)", ROUTES_SOURCE)
        imported = ROUTES_SOURCE.split("from .timing_stems import", 1)[1].split(")", 1)[0]
        self.assertIn("save_timing_lines", imported)


THREE_LINES_INDEXED = indexed_payload(
    (0.2, 1.0, "one two", [("one", 0.2, 0.6), ("two", 0.7, 1.0)]),
    (1.6, 2.4, "three four", [("three", 1.6, 2.0), ("four", 2.1, 2.4)]),
    (3.0, 3.8, "five six", [("five", 3.0, 3.4), ("six", 3.5, 3.8)]),
)


class AddTimingLinesTests(TimingStemTestCase):
    """Adding SRT cues in the line editor: identity by source_index, renumbering and placeholders."""

    def setUp(self):
        super().setUp()
        self.stem = self.add_stem(
            source=write_wav(os.path.join(self._tmp.name, "adding.wav"), 5.0, value=b"\x21\x00\x22\x00")
        )
        self.add_timing(self.stem["id"], data=THREE_LINES_INDEXED)

    def timing(self):
        return timing_stems.load_manifest(self.project)["stems"][0]["timing"]

    def srt_text(self):
        with open(self.timing()["srt_path"], "r", encoding="utf-8") as handle:
            return handle.read()

    def srt_bytes(self):
        with open(self.timing()["srt_path"], "rb") as handle:
            return handle.read()

    def words_bytes(self):
        with open(self.timing()["words_path"], "rb") as handle:
            return handle.read()

    def words(self):
        return json.loads(self.words_bytes().decode("utf-8"))

    def revision(self):
        return hashlib.sha256(self.srt_text().encode("utf-8")).hexdigest()

    def current_lines(self):
        return [dict(cue) for cue in timing_stems.parse_srt_cues(self.srt_text())]

    def save(self, lines, expected_srt_hash=None, **extra):
        return timing_stems.save_timing_lines({
            "project_folder": self.project,
            "stem_id": self.stem["id"],
            "expected_srt_hash": self.revision() if expected_srt_hash is None else expected_srt_hash,
            "lines": lines,
            **extra,
        })

    @staticmethod
    def kept(index, source_index, start, end, text):
        return {"index": index, "source_index": source_index, "start": start, "end": end, "text": text}

    @staticmethod
    def added(index, start, end, text):
        return {"index": index, "source_index": None, "start": start, "end": end, "text": text}

    def snapshot(self):
        return {
            "srt": self.srt_bytes(),
            "words": self.words_bytes(),
            "manifest": json.dumps(timing_stems.load_manifest(self.project), sort_keys=True),
        }

    def assert_snapshot_unchanged(self, before):
        self.assertEqual(self.srt_bytes(), before["srt"])
        self.assertEqual(self.words_bytes(), before["words"])
        self.assertEqual(json.dumps(timing_stems.load_manifest(self.project), sort_keys=True), before["manifest"])

    def test_a_line_added_at_the_beginning_renumbers_the_saved_lines_and_words(self):
        before_segments = self.words()["segments"]
        result = self.save([
            self.added(1, 0.02, 0.15, "zero one"),
            self.kept(2, 1, 0.2, 1.0, "one two"),
            self.kept(3, 2, 1.6, 2.4, "three four"),
            self.kept(4, 3, 3.0, 3.8, "five six"),
        ])
        self.assertTrue(result["ok"])
        self.assertEqual(result["cue_count"], 4)
        self.assertEqual(result["edited"], 1)
        self.assertEqual(result["added_lines"], [1])
        self.assertEqual(result["line_map"], [
            {"source_index": None, "new_index": 1},
            {"source_index": 1, "new_index": 2},
            {"source_index": 2, "new_index": 3},
            {"source_index": 3, "new_index": 4},
        ])
        self.assertEqual(
            [cue["text"] for cue in result["cues"]],
            ["zero one", "one two", "three four", "five six"],
        )
        self.assertEqual(result["srt_hash"], self.revision())
        self.assertIn("4\n00:00:03,000 --> 00:00:03,800\nfive six", self.srt_text())
        segments = self.words()["segments"]
        self.assertEqual([segment["index"] for segment in segments], [1, 2, 3, 4])
        self.assertEqual(segments[0]["words"], [])
        self.assertEqual(segments[0]["timing_source"], "manual_unverified")
        self.assertEqual((segments[0]["start"], segments[0]["end"]), (0.02, 0.15))
        self.assertEqual([segment["words"] for segment in segments[1:]], [
            item["words"] for item in before_segments
        ])
        self.assertEqual([segment["text"] for segment in segments[1:]], ["one two", "three four", "five six"])
        item = result["edited_lines"][0]
        self.assertEqual(item["line"], 1)
        self.assertEqual(item["source_index"], None)
        self.assertEqual(item["transformation"], "add")
        self.assertEqual(item["word_timing"], "none")
        self.assertEqual(self.timing()["cue_count"], 4)
        self.assertEqual(self.timing()["manual_edit_count"], 1)
        self.assertEqual(self.timing()["history"][-1]["edited_lines"], [1])
        self.assertEqual(self.timing()["history"][-1]["added_lines"], [1])

    def test_a_line_added_in_the_middle_keeps_each_saved_lines_words_and_text(self):
        before_segments = self.words()["segments"]
        result = self.save([
            self.kept(1, 1, 0.2, 1.0, "one two"),
            self.added(2, 1.05, 1.5, "between them"),
            self.kept(3, 2, 1.6, 2.4, "three four"),
            self.kept(4, 3, 3.0, 3.8, "five six"),
        ])
        self.assertEqual(result["added_lines"], [2])
        self.assertEqual(result["line_map"][1], {"source_index": None, "new_index": 2})
        self.assertIn("2\n00:00:01,050 --> 00:00:01,500\nbetween them", self.srt_text())
        segments = self.words()["segments"]
        self.assertEqual([segment["index"] for segment in segments], [1, 2, 3, 4])
        self.assertEqual(segments[0]["words"], before_segments[0]["words"])
        self.assertEqual(segments[1]["words"], [])
        self.assertEqual(segments[2]["words"], before_segments[1]["words"])
        self.assertEqual(segments[3]["words"], before_segments[2]["words"])
        self.assertEqual(segments[2]["text"], "three four")
        self.assertEqual(result["edited_lines"], [{
            "line": 2,
            "source_index": None,
            "added": True,
            "transformation": "add",
            "timing_source": "manual_unverified",
            "word_timing": "none",
            "text_unverified": True,
            "start_delta": None,
            "duration_delta": None,
            "text_changed": False,
        }])

    def test_a_line_added_at_the_end_keeps_every_saved_word(self):
        before_segments = self.words()["segments"]
        result = self.save([
            self.kept(1, 1, 0.2, 1.0, "one two"),
            self.kept(2, 2, 1.6, 2.4, "three four"),
            self.kept(3, 3, 3.0, 3.8, "five six"),
            self.added(4, 3.9, 4.6, "after all"),
        ])
        self.assertEqual(result["added_lines"], [4])
        segments = self.words()["segments"]
        self.assertEqual([segment["index"] for segment in segments], [1, 2, 3, 4])
        self.assertEqual([segment["words"] for segment in segments[:3]], [item["words"] for item in before_segments])
        self.assertEqual(segments[3]["words"], [])
        self.assertEqual(segments[3]["timing_source"], "manual_unverified")
        self.assertIn("4\n00:00:03,900 --> 00:00:04,600\nafter all", self.srt_text())

    def test_two_added_lines_get_placeholders_and_the_saved_words_follow_their_identity(self):
        before_segments = self.words()["segments"]
        result = self.save([
            self.kept(1, 1, 0.2, 1.0, "one two"),
            self.added(2, 1.05, 1.45, "first insert"),
            self.kept(3, 2, 1.6, 2.4, "three four"),
            self.kept(4, 3, 3.0, 3.8, "five six"),
            self.added(5, 4.0, 4.9, "second insert"),
        ])
        self.assertEqual(result["added_lines"], [2, 5])
        self.assertEqual(result["cue_count"], 5)
        segments = self.words()["segments"]
        self.assertEqual([segment["index"] for segment in segments], [1, 2, 3, 4, 5])
        self.assertEqual([
            segments[0]["words"], segments[1]["words"], segments[2]["words"],
            segments[3]["words"], segments[4]["words"],
        ], [
            before_segments[0]["words"], [], before_segments[1]["words"],
            before_segments[2]["words"], [],
        ])
        self.assertEqual(segments[1]["timing_source"], "manual_unverified")
        self.assertEqual(segments[4]["timing_source"], "manual_unverified")
        for position in (0, 2, 3):
            self.assertNotIn("timing_source", segments[position])

    def test_a_same_count_request_without_source_index_keeps_the_legacy_behavior(self):
        lines = self.current_lines()
        lines[1]["start"] = 1.7
        lines[1]["end"] = 2.5
        result = self.save(lines)
        self.assertEqual(result["edited"], 1)
        self.assertEqual(result["added_lines"], [])
        self.assertEqual(result["line_map"], [
            {"source_index": 1, "new_index": 1},
            {"source_index": 2, "new_index": 2},
            {"source_index": 3, "new_index": 3},
        ])
        self.assertEqual(result["edited_lines"][0]["transformation"], "shift")
        segments = self.words()["segments"]
        self.assertEqual([(word["start"], word["end"]) for word in segments[1]["words"]], [(1.7, 2.1), (2.2, 2.5)])
        self.assertEqual(segments[1]["timing_source"], "manual_shift")

    def test_a_same_count_request_may_send_the_identity_of_every_line(self):
        lines = [
            {"index": cue["index"], "source_index": cue["index"], **{
                key: cue[key] for key in ("start", "end", "text")
            }}
            for cue in self.current_lines()
        ]
        result = self.save(lines)
        self.assertTrue(result["ok"])
        self.assertEqual(result["edited"], 0)
        self.assertEqual(result["added_lines"], [])
        self.assertEqual([item["source_index"] for item in result["line_map"]], [1, 2, 3])

    def test_an_added_line_is_a_real_cue_with_no_invented_word_timings(self):
        result = self.save([
            self.kept(1, 1, 0.2, 1.0, "one two"),
            self.kept(2, 2, 1.6, 2.4, "three four"),
            self.kept(3, 3, 3.0, 3.8, "five six"),
            self.added(4, 3.9, 4.6, "after all"),
        ])
        item = result["edited_lines"][0]
        self.assertEqual(item["transformation"], "add")
        self.assertEqual(item["timing_source"], "manual_unverified")
        self.assertEqual(item["word_timing"], "none")
        self.assertTrue(item["text_unverified"])
        self.assertIsNone(item["start_delta"])
        self.assertIsNone(item["duration_delta"])
        segment = self.words()["segments"][-1]
        self.assertEqual(segment, {
            "index": 4,
            "start": 3.9,
            "end": 4.6,
            "duration": 0.7,
            "text": "after all",
            "words": [],
            "timing_source": "manual_unverified",
        })
        self.assertEqual(self.timing()["word_count"], 6)  # the six saved words only; nothing invented
        self.assertEqual(len(result["manual_warnings"]), 1)
        self.assertEqual(result["manual_warnings"][0]["line"], 4)
        self.assertEqual(result["manual_warnings"][0]["kind"], "manual_unverified")
        self.assertIn("no word timings", result["manual_warnings"][0]["message"])
        edit = self.timing()["manual_edits"][-1]
        self.assertEqual(edit["transformation"], "add")
        self.assertEqual(edit["timing_source"], "manual_unverified")
        self.assertIsNone(edit["old"])
        self.assertEqual(edit["new"], {"start": 3.9, "end": 4.6, "text": "after all"})

    def test_a_repeated_lyric_line_is_placed_by_identity_not_text_when_a_line_is_added(self):
        self.add_timing(self.stem["id"], data=REPEATED_LINES_INDEXED)
        before_segments = self.words()["segments"]
        result = self.save([
            self.kept(1, 1, 0.2, 1.0, "la la"),
            self.added(2, 1.05, 1.15, "la"),
            self.kept(3, 2, 1.2, 2.0, "la la"),
        ])
        self.assertEqual(result["added_lines"], [2])
        segments = self.words()["segments"]
        self.assertEqual([segment["index"] for segment in segments], [1, 2, 3])
        self.assertEqual(segments[0]["words"], before_segments[0]["words"])
        self.assertEqual(segments[2]["words"], before_segments[1]["words"])
        # The repeated text alone cannot tell these lines apart; the times prove the words stayed put.
        self.assertEqual([(word["start"], word["end"]) for word in segments[2]["words"]], [(1.2, 1.6), (1.7, 2.0)])

    def test_shift_and_text_edits_after_an_insertion_target_the_source_cue(self):
        result = self.save([
            self.added(1, 0.02, 0.15, "zero one"),
            self.kept(2, 1, 0.2, 1.0, "one two"),
            self.kept(3, 2, 1.7, 2.5, "three four"),
            self.kept(4, 3, 3.0, 3.8, "six seven"),
        ])
        segments = self.words()["segments"]
        self.assertEqual([(word["text"], word["start"], word["end"]) for word in segments[2]["words"]], [
            ("three", 1.7, 2.1),
            ("four", 2.2, 2.5),
        ])
        self.assertEqual(segments[2]["timing_source"], "manual_shift")
        self.assertEqual(segments[3]["text"], "six seven")
        self.assertEqual([word["text"] for word in segments[3]["words"]], ["five", "six"])
        self.assertEqual([(word["start"], word["end"]) for word in segments[3]["words"]], [(3.0, 3.4), (3.5, 3.8)])
        self.assertEqual(segments[3]["timing_source"], "text_unverified")
        item = [entry for entry in result["edited_lines"] if entry["line"] == 4][0]
        self.assertEqual(item["transformation"], "text_only")
        self.assertEqual(item["word_timing"], "preserved")
        self.assertTrue(item["text_unverified"])
        warning = [entry for entry in result["manual_warnings"] if entry["line"] == 4][0]
        self.assertEqual(warning["kind"], "text_unverified")
        self.assertTrue(warning["message"].startswith("Line 4:"))
        self.assertIn("not aligned to the new text", warning["message"])

    def test_a_scaled_source_line_after_an_insertion_still_targets_that_source(self):
        result = self.save([
            self.added(1, 0.02, 0.15, "zero one"),
            self.kept(2, 1, 0.2, 1.05, "one two"),
            self.kept(3, 2, 1.6, 2.4, "three four"),
            self.kept(4, 3, 3.0, 3.8, "five six"),
        ])
        segment = self.words()["segments"][1]
        self.assertEqual(segment["timing_source"], "manual_scaled")
        self.assertEqual(segment["duration"], 0.85)
        self.assertTrue(all(0.2 <= word["start"] < word["end"] <= 1.05 for word in segment["words"]))
        self.assertTrue(any(
            entry["line"] == 2 and entry["kind"] == "manual_scaled" for entry in result["manual_warnings"]
        ))

    def test_missing_duplicate_or_out_of_range_identity_is_rejected_without_writing(self):
        before = self.snapshot()
        base = [
            self.added(1, 0.02, 0.15, "zero one"),
            self.kept(2, 1, 0.2, 1.0, "one two"),
            self.kept(3, 2, 1.6, 2.4, "three four"),
            self.kept(4, 3, 3.0, 3.8, "five six"),
        ]
        missing = [dict(item) for item in base]
        missing[1].pop("source_index")
        with self.assertRaisesRegex(ValueError, "source_index for some lines only"):
            self.save(missing)
        for value, pattern in (
            (1.5, "fractional source_index"),
            (True, "invalid source_index"),
            (9, "outside 'Lead vocal'"),
        ):
            lines = [dict(item) for item in base]
            lines[1]["source_index"] = value
            with self.assertRaisesRegex(ValueError, pattern):
                self.save(lines)
        duplicate = [dict(item) for item in base]
        duplicate[2]["source_index"] = 1
        with self.assertRaisesRegex(ValueError, "[Ss]aved line 1 was sent more than once"):
            self.save(duplicate)
        # A numeric string is a whole line number, so this line is the second occurrence of saved line 2.
        numeric_text = [dict(item) for item in base]
        numeric_text[1]["source_index"] = "2"
        with self.assertRaisesRegex(ValueError, "[Ss]aved line 2 was sent more than once"):
            self.save(numeric_text)
        self.assert_snapshot_unchanged(before)

    def test_a_deletion_or_a_gap_in_the_new_indices_is_rejected_without_writing(self):
        before = self.snapshot()
        with self.assertRaisesRegex(ValueError, "Removing a saved lyric line is not supported"):
            self.save([
                self.kept(1, 1, 0.2, 1.0, "one two"),
                self.kept(2, 2, 1.6, 2.4, "three four"),
            ])
        with self.assertRaisesRegex(ValueError, "missing saved line 3"):
            self.save([
                self.kept(1, 1, 0.2, 1.0, "one two"),
                self.kept(2, 2, 1.6, 2.4, "three four"),
                self.added(3, 3.0, 3.8, "five six"),
            ])
        with self.assertRaisesRegex(ValueError, "outside the saved timing"):
            self.save([
                self.kept(1, 1, 0.2, 1.0, "one two"),
                self.kept(2, 2, 1.6, 2.4, "three four"),
                self.kept(3, 3, 3.0, 3.8, "five six"),
                self.added(5, 3.9, 4.6, "after all"),
            ])
        with self.assertRaisesRegex(ValueError, "must send source_index"):
            self.save([
                {"index": 1, "start": 0.2, "end": 1.0, "text": "one two"},
                {"index": 2, "start": 1.6, "end": 2.4, "text": "three four"},
                {"index": 3, "start": 3.0, "end": 3.8, "text": "five six"},
                {"index": 4, "start": 3.9, "end": 4.6, "text": "after all"},
            ])
        with self.assertRaisesRegex(ValueError, "source_index for some lines only"):
            self.save([
                self.kept(1, 1, 0.2, 1.0, "one two"),
                self.kept(2, 2, 1.6, 2.4, "three four"),
                self.kept(3, 3, 3.0, 3.8, "five six"),
                {"index": 4, "start": 3.9, "end": 4.6, "text": "after all"},
            ])
        self.assert_snapshot_unchanged(before)

    def test_prior_manual_history_and_warnings_are_remapped_to_the_new_indices(self):
        lines = self.current_lines()
        lines[1]["end"] = 2.9  # a duration change scales line 2 and records a "Line 2:" warning
        self.save(lines)
        self.assertEqual(self.timing()["manual_warnings"][0]["line"], 2)
        self.assertTrue(self.timing()["manual_warnings"][0]["message"].startswith("Line 2:"))
        result = self.save([
            self.added(1, 0.02, 0.15, "zero one"),
            self.kept(2, 1, 0.2, 1.0, "one two"),
            self.kept(3, 2, 1.6, 2.9, "three four"),
            self.kept(4, 3, 3.0, 3.8, "five six"),
        ])
        self.assertEqual(result["added_lines"], [1])
        timing = self.timing()
        self.assertEqual([entry["line"] for entry in timing["manual_edits"]], [3, 1])
        self.assertEqual([entry["line"] for entry in timing["manual_warnings"]], [3, 1])
        self.assertTrue(timing["manual_warnings"][0]["message"].startswith("Line 3:"))
        self.assertTrue(timing["manual_edits"][0]["warning"].startswith("Line 3:"))
        self.assertIn(timing["manual_warnings"][0]["message"], timing["warnings"])
        self.assertFalse([item for item in timing["warnings"] if item.startswith("Line 2:")])
        self.assertEqual(timing["manual_edit_count"], 2)

    def test_an_insertion_before_a_text_unverified_line_keeps_refinement_clearing_it(self):
        lines = self.current_lines()
        lines[1]["text"] = "brand new lyric"
        self.save(lines)
        self.assertEqual(self.words()["segments"][1]["timing_source"], "text_unverified")
        self.save([
            self.added(1, 0.02, 0.15, "zero one"),
            self.kept(2, 1, 0.2, 1.0, "one two"),
            self.kept(3, 2, 1.6, 2.4, "brand new lyric"),
            self.kept(4, 3, 3.0, 3.8, "five six"),
        ])
        self.assertEqual([entry["line"] for entry in self.timing()["manual_edits"]], [3, 1])
        prepared = timing_stems.prepare_refine_crop({
            "project_folder": self.project,
            "stem_id": self.stem["id"],
            "line": 3,
            "expected_source_hash": self.stem["source_hash"],
        })
        self.assertEqual(prepared["reference_lyric"], "brand new lyric")
        timing_stems.apply_refine_result({
            "project_folder": self.project,
            "stem_id": self.stem["id"],
            "line": 3,
            "crop_path": prepared["crop_path"],
            "crop_token": prepared["crop_token"],
            "crop_sha256": prepared["crop_sha256"],
            "crop_start": prepared["crop_start"],
            "crop_end": prepared["crop_end"],
            "reference_lyric": prepared["reference_lyric"],
            "expected_source_hash": prepared["expected_source_hash"],
            "expected_srt_hash": prepared["expected_srt_hash"],
            "expected_cue": prepared["expected_cue"],
            "payload": payload((0.5, 1.1, "brand new lyric", [
                ("brand", 0.5, 0.7), ("new", 0.75, 0.9), ("lyric", 0.95, 1.1),
            ])),
        })
        timing = self.timing()
        self.assertEqual([entry["line"] for entry in timing["manual_edits"]], [1])
        self.assertEqual([entry["line"] for entry in timing["manual_warnings"]], [1])
        self.assertEqual(self.words()["segments"][2]["timing_source"], "local_refine")

    def test_a_stale_srt_revision_is_rejected_before_any_write_when_a_line_is_added(self):
        stale_revision = self.revision()
        stale_lines = [
            self.kept(1, 1, 0.2, 1.0, "one two"),
            self.kept(2, 2, 1.6, 2.4, "three four"),
            self.kept(3, 3, 3.0, 3.8, "five six"),
            self.added(4, 3.9, 4.6, "after all"),
        ]
        self.add_timing(self.stem["id"], data=indexed_payload(
            (0.2, 1.0, "one two", [("one", 0.2, 0.6), ("two", 0.7, 1.0)]),
            (1.6, 2.4, "three four", [("three", 1.6, 2.0), ("four", 2.1, 2.4)]),
            (3.0, 3.9, "five six", [("five", 3.0, 3.4), ("six", 3.5, 3.9)]),
        ))
        before = self.snapshot()
        with self.assertRaisesRegex(ValueError, "changed while it was open in the line editor"):
            self.save(stale_lines, expected_srt_hash=stale_revision)
        self.assert_snapshot_unchanged(before)

    def test_a_failed_word_write_restores_the_srt_and_leaves_the_saved_lines(self):
        before = self.snapshot()
        words_path = os.path.abspath(self.timing()["words_path"])
        original = timing_stems._atomic_write_json

        def failing(path, value, *args, **kwargs):
            if os.path.abspath(path) == words_path:
                raise OSError("injected words write failure")
            return original(path, value, *args, **kwargs)

        with patch.object(timing_stems, "_atomic_write_json", side_effect=failing):
            with self.assertRaisesRegex(OSError, "injected words write failure"):
                self.save([
                    self.kept(1, 1, 0.2, 1.0, "one two"),
                    self.kept(2, 2, 1.6, 2.4, "three four"),
                    self.kept(3, 3, 3.0, 3.8, "five six"),
                    self.added(4, 3.9, 4.6, "after all"),
                ])
        self.assert_snapshot_unchanged(before)

    def test_a_word_payload_without_segments_still_saves_the_srt_and_warns(self):
        with open(self.timing()["words_path"], "w", encoding="utf-8") as handle:
            json.dump({"segments": []}, handle)
        result = self.save([
            self.kept(1, 1, 0.2, 1.0, "one two"),
            self.kept(2, 2, 1.6, 2.4, "three four"),
            self.kept(3, 3, 3.0, 3.8, "five six"),
            self.added(4, 3.9, 4.6, "after all"),
        ])
        self.assertEqual(result["cue_count"], 4)
        self.assertFalse(result["word_payload_updated"])
        self.assertTrue(any("no segments" in warning for warning in result["warnings"]))
        self.assertIn("4\n00:00:03,900 --> 00:00:04,600", self.srt_text())

    def test_a_legacy_unindexed_payload_is_rebuilt_by_unique_text(self):
        self.add_timing(self.stem["id"], data=TWO_LINES)
        before_segments = self.words()["segments"]
        result = self.save([
            self.kept(1, 1, 0.5, 2.0, "first line"),
            self.kept(2, 2, 2.2, 3.8, "second line"),
            self.added(3, 3.9, 4.8, "third line"),
        ])
        self.assertEqual(result["added_lines"], [3])
        segments = self.words()["segments"]
        self.assertEqual([segment["index"] for segment in segments], [1, 2, 3])
        self.assertEqual(segments[0]["words"], before_segments[0]["words"])
        self.assertEqual(segments[1]["words"], before_segments[1]["words"])
        self.assertEqual(segments[2]["words"], [])

    def test_a_legacy_unindexed_repeated_line_is_rejected_before_any_write(self):
        self.add_timing(self.stem["id"], data=REPEATED_LINES)
        before = self.snapshot()
        with self.assertRaisesRegex(ValueError, "identical segments and no line index"):
            self.save([
                self.kept(1, 1, 0.2, 1.0, "la la"),
                self.kept(2, 2, 1.2, 2.0, "la la"),
                self.added(3, 2.1, 2.9, "la"),
            ])
        self.assert_snapshot_unchanged(before)

    def test_an_addition_makes_the_approval_stale_and_leaves_main_audio_and_scenes_alone(self):
        approval = self.approve(self.stem["id"])
        with open(approval["approval"]["srt_path"], "rb") as handle:
            approved_bytes = handle.read()
        main_audio_bytes = self.main_audio_bytes()
        result = self.save([
            self.kept(1, 1, 0.2, 1.0, "one two"),
            self.added(2, 1.05, 1.5, "between them"),
            self.kept(3, 2, 1.6, 2.4, "three four"),
            self.kept(4, 3, 3.0, 3.8, "five six"),
        ])
        self.assertTrue(result["approval_stale"])
        manifest = timing_stems.load_manifest(self.project)
        self.assertTrue(manifest["approval"]["stale"])
        self.assertIn("line editor", manifest["approval"]["stale_reason"])
        self.assertIn("added", manifest["approval"]["stale_reason"])
        with open(approval["approval"]["srt_path"], "rb") as handle:
            self.assertEqual(handle.read(), approved_bytes)
        self.assertEqual(self.main_audio_bytes(), main_audio_bytes)
        self.assertFalse(os.path.exists(os.path.join(self.project, "builder_segments.srt")))
        self.assertTrue(result["main_audio_unchanged"])
        self.assertTrue(result["scenes_unchanged"])


GENERATION_PAYLOAD = payload(
    (0.5, 2.0, "first line", [("first", 0.5, 1.0), ("line", 1.2, 2.0)]),
    (2.2, 3.6, "second line", [("second", 2.2, 3.0), ("line", 3.1, 3.6)]),
)


class GenerationSrtRevisionTests(TimingStemTestCase):
    """A generation started from an older SRT revision must not overwrite newer line edits."""

    def setUp(self):
        super().setUp()
        self.stem = self.add_stem(
            source=write_wav(os.path.join(self._tmp.name, "revision.wav"), 5.0, value=b"\x31\x00\x32\x00")
        )
        self.add_timing(self.stem["id"])

    def timing(self):
        return timing_stems.load_manifest(self.project)["stems"][0]["timing"]

    def srt_text(self):
        with open(self.timing()["srt_path"], "r", encoding="utf-8") as handle:
            return handle.read()

    def srt_bytes(self):
        with open(self.timing()["srt_path"], "rb") as handle:
            return handle.read()

    def words_bytes(self):
        with open(self.timing()["words_path"], "rb") as handle:
            return handle.read()

    def srt_hash(self):
        return hashlib.sha256(self.srt_text().encode("utf-8")).hexdigest()

    def snapshot(self):
        manifest = timing_stems.load_manifest(self.project)
        return {
            "srt": self.srt_bytes(),
            "words": self.words_bytes(),
            "manifest": json.dumps(manifest, sort_keys=True),
            "approval": json.dumps(manifest.get("approval"), sort_keys=True),
        }

    def assert_snapshot_unchanged(self, before):
        self.assertEqual(self.srt_bytes(), before["srt"])
        self.assertEqual(self.words_bytes(), before["words"])
        manifest = timing_stems.load_manifest(self.project)
        self.assertEqual(json.dumps(manifest, sort_keys=True), before["manifest"])
        self.assertEqual(json.dumps(manifest.get("approval"), sort_keys=True), before["approval"])

    def generate(self, expected_srt_hash=None, data=None, stem_id=None):
        request = {
            "project_folder": self.project,
            "stem_id": stem_id or self.stem["id"],
            "payload": data or GENERATION_PAYLOAD,
            "duration_seconds": 5.0,
            "settings": {"segment_mode": "exact_reference_lines", "language": "english"},
        }
        if expected_srt_hash is not None:
            request["expected_srt_hash"] = expected_srt_hash
        return timing_stems.save_timing_result(request)

    def newer_line_edit(self):
        """Another tab saves an edited line, which produces a newer SRT revision."""
        opened = self.srt_text()
        edited = opened.replace("00:00:02,200", "00:00:02,400")
        self.assertNotEqual(edited, opened)
        timing_stems.save_review({
            "project_folder": self.project,
            "stem_id": self.stem["id"],
            "expected_srt_hash": hashlib.sha256(opened.encode("utf-8")).hexdigest(),
            "srt_text": edited,
        })
        return edited

    def test_a_generation_from_an_older_revision_is_rejected_and_writes_nothing(self):
        stale_revision = self.srt_hash()
        self.approve(self.stem["id"])
        newer_srt = self.newer_line_edit()
        before = self.snapshot()
        status_before = timing_stems.load_manifest(self.project)["stems"][0]["review_status"]
        with self.assertRaisesRegex(ValueError, "changed while its timing was being generated"):
            self.generate(expected_srt_hash=stale_revision)
        self.assert_snapshot_unchanged(before)
        self.assertEqual(self.srt_text(), newer_srt)
        # The rejection is not recorded as a stem error: nothing about the stem changed at all.
        self.assertEqual(timing_stems.load_manifest(self.project)["stems"][0]["review_status"], status_before)
        self.assertNotEqual(status_before, "error")
        self.assertEqual(self.timing()["srt_hash"], hashlib.sha256(newer_srt.encode("utf-8")).hexdigest())

    def test_a_generation_from_the_current_revision_is_saved(self):
        result = self.generate(expected_srt_hash=self.srt_hash())
        self.assertTrue(result["ok"])
        self.assertEqual(result["cue_count"], 2)
        self.assertIn("00:00:03,600", self.srt_text())
        self.assertEqual(self.timing()["srt_hash"], hashlib.sha256(self.srt_text().encode("utf-8")).hexdigest())

    def test_an_absent_revision_hash_keeps_the_legacy_behavior(self):
        self.newer_line_edit()
        result = self.generate()
        self.assertTrue(result["ok"])
        # The generation replaced the timing it knew nothing about, as before this check existed.
        self.assertIn("00:00:03,600", self.srt_text())
        self.assertEqual(result["cue_count"], 2)

    def test_a_malformed_revision_hash_is_rejected_before_any_write(self):
        before = self.snapshot()
        with self.assertRaisesRegex(ValueError, "not a SHA-256 revision"):
            self.generate(expected_srt_hash="not-a-hash")
        self.assert_snapshot_unchanged(before)

    def test_a_revision_hash_with_no_saved_timing_is_rejected(self):
        fresh = self.add_stem(label="Backing", source=write_wav(os.path.join(self._tmp.name, "fresh.wav"), 5.0))
        before = self.snapshot()
        with self.assertRaisesRegex(ValueError, "no longer"):
            timing_stems.save_timing_result({
                "project_folder": self.project,
                "stem_id": fresh["id"],
                "payload": GENERATION_PAYLOAD,
                "duration_seconds": 5.0,
                "expected_srt_hash": hashlib.sha256(b"never-written").hexdigest(),
            })
        self.assert_snapshot_unchanged(before)
        self.assertFalse(timing_stems.load_manifest(self.project)["stems"][1].get("timing"))

    def stem_record(self, stem_id):
        return next(stem for stem in timing_stems.load_manifest(self.project)["stems"] if stem["id"] == stem_id)

    def stem_snapshot(self, stem_id):
        record = self.stem_record(stem_id)
        timing = record.get("timing") if isinstance(record.get("timing"), dict) else {}
        srt_path = str(timing.get("srt_path") or "")
        words_path = str(timing.get("words_path") or "")
        return {
            "record": json.dumps(record, sort_keys=True),
            "srt": open(srt_path, "rb").read() if srt_path and os.path.isfile(srt_path) else b"",
            "words": open(words_path, "rb").read() if words_path and os.path.isfile(words_path) else b"",
        }

    def assert_stem_snapshot_unchanged(self, stem_id, before):
        after = self.stem_snapshot(stem_id)
        self.assertEqual(after["record"], before["record"])
        self.assertEqual(after["srt"], before["srt"])
        self.assertEqual(after["words"], before["words"])

    def test_a_first_generation_with_the_no_timing_token_is_allowed(self):
        fresh = self.add_stem(label="Backing", source=write_wav(os.path.join(self._tmp.name, "first.wav"), 5.0))
        self.assertFalse(self.stem_record(fresh["id"]).get("timing"))
        result = self.generate(expected_srt_hash="No_Timing", stem_id=fresh["id"])
        self.assertTrue(result["ok"])
        self.assertEqual(result["cue_count"], 2)
        record = self.stem_record(fresh["id"])
        self.assertTrue(os.path.isfile(record["timing"]["srt_path"]))
        self.assertEqual(record["review_status"], "needs_review")

    def test_the_no_timing_token_is_rejected_when_a_timing_appeared_meanwhile(self):
        fresh = self.add_stem(label="Backing", source=write_wav(os.path.join(self._tmp.name, "raced.wav"), 5.0))
        self.assertFalse(self.stem_record(fresh["id"]).get("timing"))
        # Another tab finishes its own first generation while this one is still running.
        self.add_timing(fresh["id"])
        before = self.stem_snapshot(fresh["id"])
        with self.assertRaisesRegex(ValueError, "A timing appeared for"):
            self.generate(expected_srt_hash="no_timing", stem_id=fresh["id"])
        self.assert_stem_snapshot_unchanged(fresh["id"], before)
        self.assertEqual(
            self.stem_record(fresh["id"])["timing"]["srt_hash"],
            hashlib.sha256(before["srt"]).hexdigest(),
        )


GENERATION_PAYLOAD_V2 = payload(
    (0.5, 2.0, "first line", [("first", 0.5, 1.0), ("line", 1.2, 2.0)]),
    (2.2, 3.7, "second line", [("second", 2.2, 3.1), ("line", 3.2, 3.7)]),
)


class GenerationAtomicityTests(TimingStemTestCase):
    """A failed generation write must restore the previous SRT, word payload and manifest state."""

    def setUp(self):
        super().setUp()
        self.stem = self.add_stem(
            source=write_wav(os.path.join(self._tmp.name, "atomic-generation.wav"), 5.0, value=b"\x41\x00\x42\x00")
        )
        self.add_timing(self.stem["id"], data=GENERATION_PAYLOAD)
        self.approve(self.stem["id"])
        timing = timing_stems.load_manifest(self.project)["stems"][0]["timing"]
        self.srt_path = timing["srt_path"]
        self.words_path = timing["words_path"]
        with open(self.srt_path, "rb") as handle:
            self.before_srt = handle.read()
        with open(self.words_path, "rb") as handle:
            self.before_words = handle.read()
        self.before_manifest = json.dumps(timing_stems.load_manifest(self.project), sort_keys=True)

    def generate(self, stem_id=None):
        return timing_stems.save_timing_result({
            "project_folder": self.project,
            "stem_id": stem_id or self.stem["id"],
            "payload": GENERATION_PAYLOAD_V2,
            "duration_seconds": 5.0,
            "settings": {"segment_mode": "exact_reference_lines", "language": "english"},
        })

    def manifest_state(self):
        return timing_stems.load_manifest(self.project)

    def assert_everything_unchanged(self):
        with open(self.srt_path, "rb") as handle:
            self.assertEqual(handle.read(), self.before_srt)
        with open(self.words_path, "rb") as handle:
            self.assertEqual(handle.read(), self.before_words)
        manifest = self.manifest_state()
        self.assertEqual(json.dumps(manifest, sort_keys=True), self.before_manifest)
        stem = manifest["stems"][0]
        self.assertEqual(stem["review_status"], "approved")
        self.assertEqual(stem["timing"]["srt_hash"], hashlib.sha256(self.before_srt).hexdigest())
        self.assertFalse(manifest["approval"].get("stale"))

    def assert_retry_succeeds(self):
        result = self.generate()
        self.assertTrue(result["ok"])
        with open(self.srt_path, "rb") as handle:
            self.assertNotEqual(handle.read(), self.before_srt)
        manifest = self.manifest_state()
        stem = manifest["stems"][0]
        self.assertEqual(stem["review_status"], "needs_review")
        self.assertTrue(manifest["approval"].get("stale"))
        with open(self.srt_path, "rb") as handle:
            self.assertEqual(stem["timing"]["srt_hash"], hashlib.sha256(handle.read()).hexdigest())

    def test_a_failed_words_write_restores_the_previous_srt_and_manifest(self):
        original = timing_stems._atomic_write_json

        def failing(path, value, *args, **kwargs):
            if os.path.abspath(path) == os.path.abspath(self.words_path):
                raise OSError("injected words write failure")
            return original(path, value, *args, **kwargs)

        with patch.object(timing_stems, "_atomic_write_json", side_effect=failing):
            with self.assertRaisesRegex(OSError, "injected words write failure"):
                self.generate()
        self.assert_everything_unchanged()
        self.assert_retry_succeeds()

    def test_a_failed_manifest_write_restores_both_files_and_the_approval(self):
        with patch.object(timing_stems, "_save_manifest", side_effect=OSError("injected manifest write failure")):
            with self.assertRaisesRegex(OSError, "injected manifest write failure"):
                self.generate()
        self.assert_everything_unchanged()
        self.assert_retry_succeeds()

    def test_a_failed_first_generation_leaves_no_new_files_or_timing(self):
        fresh = self.add_stem(label="Backing", source=write_wav(os.path.join(self._tmp.name, "plain.wav"), 5.0))
        fresh_folder = os.path.dirname(fresh["file_path"])
        fresh_srt = os.path.join(fresh_folder, f"{fresh['id']}.srt")
        fresh_words = os.path.join(fresh_folder, f"{fresh['id']}.words.json")

        def failing(path, value, *args, **kwargs):
            if os.path.abspath(path) == os.path.abspath(fresh_words):
                raise OSError("injected words write failure")
            return timing_stems._atomic_write_json(path, value, *args, **kwargs)

        with patch.object(timing_stems, "_atomic_write_json", side_effect=failing):
            with self.assertRaisesRegex(OSError, "injected words write failure"):
                self.generate(stem_id=fresh["id"])
        self.assertFalse(os.path.exists(fresh_srt))
        self.assertFalse(os.path.exists(fresh_words))
        record = next(stem for stem in self.manifest_state()["stems"] if stem["id"] == fresh["id"])
        self.assertFalse(record.get("timing"))
        self.assertEqual(record["review_status"], "no_timing")
        # The same generation still saves once the injected failure is gone.
        result = self.generate(stem_id=fresh["id"])
        self.assertTrue(result["ok"])
        self.assertTrue(os.path.isfile(fresh_srt))
        self.assertTrue(os.path.isfile(fresh_words))


if __name__ == "__main__":
    unittest.main()
