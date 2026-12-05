"""Structured video-prompt responses are unwrapped without changing image-prompt defaults."""

import importlib.util
import unittest
from pathlib import Path


MODULE_PATH = Path(__file__).resolve().parents[1] / "llm" / "text_cleaning.py"
SPEC = importlib.util.spec_from_file_location("video_prompt_text_cleaning", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
extract = MODULE.extract_prompt_text_from_gemma_output
VIDEO_KEYS = ("video_prompt", "i2v_prompt", "video", "prompt")


class VideoPromptExtractionTests(unittest.TestCase):
    def test_json_array_with_trailing_direction(self):
        raw = '[ { "scene_number": 1, "video_prompt": "A slow lateral camera move." } ] Facial performance direction: blink naturally.'
        self.assertEqual(extract(raw, 1, prompt_keys=VIDEO_KEYS), "A slow lateral camera move.")

    def test_json_array_after_duplicate_prose(self):
        raw = 'An earlier prose answer. [ { "scene_number": 1, "video_prompt": "The subject stands and crosses the room." } ] trailing text'
        self.assertEqual(extract(raw, 1, prompt_keys=VIDEO_KEYS), "The subject stands and crosses the room.")

    def test_selects_requested_scene(self):
        raw = '[{"scene_number": 1, "video_prompt": "First"}, {"scene_number": 2, "video_prompt": "Second"}]'
        self.assertEqual(extract(raw, 2, prompt_keys=VIDEO_KEYS), "Second")

    def test_plain_prompt_is_unchanged(self):
        raw = "A plain one-paragraph video prompt with camera movement."
        self.assertEqual(extract(raw, 1, prompt_keys=VIDEO_KEYS), raw)

    def test_default_image_keys_do_not_claim_video_prompt(self):
        raw = '[{"scene_number": 1, "video_prompt": "Video only"}]'
        self.assertEqual(extract(raw, 1), raw)


if __name__ == "__main__":
    unittest.main()
