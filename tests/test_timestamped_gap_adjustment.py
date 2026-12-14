"""Optional Stable-ts gap adjustment: the helper call and the graph options it is built from."""

import importlib
import importlib.util
import json
import os
import sys
import tempfile
import types
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def _load_gap_module():
    """Load general/lyrics_gap.py without importing general/lyrics.py (which needs torch)."""
    spec = importlib.util.spec_from_file_location("vrgdg_lyrics_gap_test", ROOT / "general" / "lyrics_gap.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


gap = _load_gap_module()


def _load_utility_workflows():
    """Import runner.utility_workflows with a folder_paths stub and stand-in packages."""
    stubbed = "folder_paths" not in sys.modules
    if stubbed:
        sys.modules["folder_paths"] = types.SimpleNamespace(
            get_output_directory=lambda: tempfile.gettempdir(),
            get_input_directory=lambda: tempfile.gettempdir(),
            get_temp_directory=lambda: tempfile.gettempdir(),
        )
    package_name = "vrgdg_gap_pkg"
    if package_name not in sys.modules:
        package = types.ModuleType(package_name)
        package.__path__ = [str(ROOT)]
        sys.modules[package_name] = package
        runner = types.ModuleType(f"{package_name}.runner")
        runner.__path__ = [str(ROOT / "runner")]
        sys.modules[f"{package_name}.runner"] = runner
        core = types.ModuleType(f"{package_name}.core")
        core.__path__ = [str(ROOT / "core")]
        sys.modules[f"{package_name}.core"] = core
    try:
        return importlib.import_module(f"{package_name}.runner.utility_workflows")
    finally:
        if stubbed:
            sys.modules.pop("folder_paths", None)


utility_workflows = _load_utility_workflows()


def write_wav(path, seconds=0.1, rate=16000):
    frames = int(round(seconds * rate))
    with wave.open(path, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(b"\x01\x00" * frames)
    return path


class FakeResult:
    def __init__(self, raises=None):
        self.calls = []
        self.raises = raises
        self.segments = []

    def adjust_gaps(self, duration_threshold, one_section):
        self.calls.append({"duration_threshold": duration_threshold, "one_section": one_section})
        if self.raises:
            raise self.raises
        return self


class GapAdjustmentHelperTests(unittest.TestCase):
    def test_disabled_by_default_and_nothing_is_called(self):
        result = FakeResult()
        returned, metadata = gap.apply_gap_adjustment(result)
        self.assertIs(returned, result)
        self.assertEqual(result.calls, [])
        self.assertEqual(metadata, {"enabled": False, "applied": False})

    def test_enabled_calls_adjust_gaps_with_the_defaults(self):
        result = FakeResult()
        returned, metadata = gap.apply_gap_adjustment(result, adjust_gaps=True)
        self.assertIs(returned, result)
        self.assertEqual(result.calls, [{"duration_threshold": 0.75, "one_section": False}])
        self.assertTrue(metadata["enabled"])
        self.assertTrue(metadata["applied"])
        self.assertEqual(metadata["duration_threshold"], 0.75)
        self.assertFalse(metadata["one_section"])

    def test_threshold_is_clamped_to_the_stable_ts_range(self):
        result = FakeResult()
        _, metadata = gap.apply_gap_adjustment(result, adjust_gaps=True, duration_threshold=9.0, one_section=True)
        self.assertEqual(result.calls, [{"duration_threshold": 1.0, "one_section": True}])
        self.assertEqual(metadata["duration_threshold"], 1.0)
        result = FakeResult()
        gap.apply_gap_adjustment(result, adjust_gaps=True, duration_threshold=-3, one_section=False)
        self.assertEqual(result.calls[0]["duration_threshold"], 0.0)

    def test_a_result_without_adjust_gaps_is_reported_not_fatal(self):
        returned, metadata = gap.apply_gap_adjustment(object(), adjust_gaps=True)
        self.assertIsInstance(returned, object)
        self.assertFalse(metadata["applied"])
        self.assertIn("no adjust_gaps", metadata["warning"])

    def test_a_failed_adjustment_is_reported_and_the_original_result_is_kept(self):
        result = FakeResult(raises=RuntimeError("no nonspeech sections"))
        returned, metadata = gap.apply_gap_adjustment(result, adjust_gaps=True)
        self.assertIs(returned, result)
        self.assertFalse(metadata["applied"])
        self.assertIn("no nonspeech sections", metadata["warning"])


class TimestampedGraphOptionTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.audio = write_wav(os.path.join(self._tmp.name, "line.wav"))

    def extractor_inputs(self, payload):
        built = utility_workflows._build_timestamped_transcribe_api_prompt({"audio_path": self.audio, **payload})
        prompt = built["prompt"]
        node = next(
            value for value in prompt.values()
            if isinstance(value, dict) and value.get("class_type") == "VRGDG_TimestampedLyricsExtractor"
        )
        return node["inputs"]

    def test_gap_adjustment_is_off_by_default_in_the_graph(self):
        inputs = self.extractor_inputs({})
        self.assertIs(inputs["adjust_gaps"], False)
        self.assertEqual(inputs["duration_threshold"], 0.75)
        self.assertIs(inputs["one_section"], False)

    def test_gap_adjustment_options_are_passed_through(self):
        inputs = self.extractor_inputs({
            "adjust_gaps": True,
            "duration_threshold": 0.3,
            "one_section": True,
        })
        self.assertIs(inputs["adjust_gaps"], True)
        self.assertEqual(inputs["duration_threshold"], 0.3)
        self.assertIs(inputs["one_section"], True)

    def test_graph_values_are_clamped(self):
        inputs = self.extractor_inputs({"adjust_gaps": True, "duration_threshold": 5.0, "one_section": "yes"})
        self.assertEqual(inputs["duration_threshold"], 1.0)
        self.assertIs(inputs["one_section"], True)


class TimedWordsMergeTests(unittest.TestCase):
    def test_external_words_bypass_stable_ts_and_report_gap_adjustment_skipped(self):
        import torch

        package_name = "vrgdg_gap_pkg.general"
        if package_name not in sys.modules:
            package = types.ModuleType(package_name)
            package.__path__ = [str(ROOT / "general")]
            sys.modules[package_name] = package
        lyrics = importlib.import_module(f"{package_name}.lyrics")
        words = [{"text": "hello", "start": 0.2, "end": 0.6}]
        audio = {"waveform": torch.zeros((1, 1, 16000)), "sample_rate": 16000}
        with patch.object(lyrics, "_save_waveform_as_pcm16_wav"):
            (raw,) = lyrics.VRGDG_TimestampedLyricsExtractor().extract_timestamped_lyrics(
                audio, timed_words_json=json.dumps(words), adjust_gaps=True,
                include_instrumental_gaps=False,
            )
        payload = json.loads(raw)
        self.assertEqual(payload["mode"], "timed_words")
        self.assertEqual(payload["segments"][0]["words"], words)
        self.assertFalse(payload["gap_adjustment"]["applied"])
        self.assertIn("externally timed words", payload["gap_adjustment"]["warning"])


if __name__ == "__main__":
    unittest.main()
