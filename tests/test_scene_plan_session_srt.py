"""Routine Builder session saves keep compiled scene-plan SRT semantics."""

import sys
import tempfile
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

def _load_audio():
    """Import builder.audio with a temporary ComfyUI folder_paths stub."""
    stubbed = "folder_paths" not in sys.modules
    if stubbed:
        sys.modules["folder_paths"] = types.SimpleNamespace(
            get_output_directory=lambda: tempfile.gettempdir(),
            get_input_directory=lambda: tempfile.gettempdir(),
            get_temp_directory=lambda: tempfile.gettempdir(),
        )
    try:
        import importlib

        return importlib.import_module("builder.audio")
    finally:
        if stubbed:
            sys.modules.pop("folder_paths", None)


builder_audio = _load_audio()


class ScenePlanSessionSrtTests(unittest.TestCase):
    def test_scene_plan_segments_use_aggregated_lyric_text_not_scene_labels(self):
        segments = [
            {"source": "scene_plan", "label": "Scene 1", "lyric_text": "First line\nSecond line", "start": 0.0, "end": 10.25},
            {"source": "scene_plan", "label": "Scene 2", "lyric_text": "   ", "start": 10.25, "end": 12.5},
            {"label": "Legacy scene", "lyric_text": "Ignored legacy lyric", "start": 12.5, "end": 14.0},
        ]
        text = builder_audio._segments_to_srt(segments, respect_scene_plan=True)
        self.assertIn("First line\nSecond line", text)
        self.assertIn("[instrumental]", text)
        self.assertIn("Legacy scene", text)
        self.assertNotIn("Scene 1", text)
        self.assertNotIn("Scene 2", text)
        self.assertIn("00:00:10,250 --> 00:00:12,500", text)
        parsed = builder_audio._parse_srt_segments(text)
        self.assertEqual(len(parsed), 3)
        self.assertEqual(parsed[0]["end"], 10.25)
        self.assertEqual(parsed[1]["end"], 12.5)

    def test_legacy_callers_keep_using_the_label_text(self):
        segments = [{"source": "scene_plan", "label": "Legacy label", "lyric_text": "Exact lyric", "start": 0, "end": 1}]
        text = builder_audio._segments_to_srt(segments)
        self.assertIn("Legacy label", text)
        self.assertNotIn("Exact lyric", text)

    def test_scene_plan_short_boundaries_are_not_expanded_to_100ms(self):
        text = builder_audio._segments_to_srt(
            [{"source": "scene_plan", "lyric_text": "one", "start": 1.0, "end": 1.04}],
            respect_scene_plan=True,
        )
        self.assertIn("00:00:01,000 --> 00:00:01,040", text)
        self.assertNotIn("00:00:01,100", text)

    def test_scene_plan_serialization_does_not_apply_the_legacy_100ms_minimum(self):
        segments = [
            {"source": "scene_plan", "lyric_text": "", "start": 0.0, "end": 0.05},
            {"source": "scene_plan", "lyric_text": "line", "start": 0.05, "end": 4.0},
        ]
        text = builder_audio._segments_to_srt(segments, respect_scene_plan=True)
        self.assertIn("00:00:00,000 --> 00:00:00,050", text)
        self.assertIn("00:00:00,050 --> 00:00:04,000", text)
        parsed = builder_audio._parse_srt_segments(text, minimum_duration=0.0)
        self.assertEqual([(round(item["start"], 3), round(item["end"], 3)) for item in parsed], [(0.0, 0.05), (0.05, 4.0)])

    def test_one_millisecond_scene_roundtrips_without_collapsing(self):
        segments = [
            {"source": "scene_plan", "lyric_text": "", "start": 0.0, "end": 0.001},
            {"source": "scene_plan", "lyric_text": "line", "start": 0.001, "end": 0.01},
        ]
        text = builder_audio._segments_to_srt(segments, respect_scene_plan=True)
        self.assertIn("00:00:00,000 --> 00:00:00,001", text)
        self.assertIn("00:00:00,001 --> 00:00:00,010", text)
        parsed = builder_audio._parse_srt_segments(text, minimum_duration=0.0)
        self.assertEqual([(round(item["start"], 3), round(item["end"], 3)) for item in parsed], [(0.0, 0.001), (0.001, 0.01)])

    def test_project_session_save_uses_the_scene_plan_aware_serializer(self):
        source = (ROOT / "builder" / "project.py").read_text(encoding="utf-8")
        self.assertIn("_segments_to_srt(segments, respect_scene_plan=True)", source)


if __name__ == "__main__":
    unittest.main()
