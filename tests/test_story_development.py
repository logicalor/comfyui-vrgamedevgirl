import importlib
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))
module = importlib.import_module(f"{ROOT.name}.storyboard.story_development")


class StoryDevelopmentTest(unittest.TestCase):
    def run_turn(self, result, **payload):
        with patch.object(module, "_affect_brief", return_value={"prompt_text": "quiet bridge"}), \
                patch.object(module, "_run", return_value=(json.dumps(result), {})) as runner:
            response = module.develop_story(payload)
            self.prompt = runner.call_args.args[1]
            return response

    def test_interview_preserves_locks_and_uses_context(self):
        result = self.run_turn({"reply": "Where?", "option1": "Pier", "tone": "sad", "cast": "Bob",
                                "story": "unsolicited"}, locks=["cast"], brief={"cast": "Alice"},
                               lyrics="song lyrics", timeline="timed change",
                               messages=[{"role": "user", "text": "Keep the fog"}])
        self.assertEqual(result["changes"], {"tone": "sad"})
        self.assertNotIn("story", result)
        self.assertEqual(result["options"][0], "Pier")
        for text in ("quiet bridge", "Alice", "song lyrics", "timed change", "Keep the fog"):
            self.assertIn(text, self.prompt)

    def test_long_reply_and_followup_reach_next_generation_intact(self):
        reply = "Scene direction. " * 800 + "End of scene 32."
        result = self.run_turn({"reply": reply})
        self.assertEqual(result["reply"], reply)
        followup = "Keep this. " * 500 + "Change the ending."
        self.run_turn({"reply": "Done"}, mode="interview", messages=[
            {"role": "assistant", "text": result["reply"]},
            {"role": "user", "text": followup},
        ])
        self.assertIn(reply, self.prompt)
        self.assertIn(followup, self.prompt)

    def test_oversize_draft_is_never_silently_cut(self):
        with self.assertRaisesRegex(ValueError, "30,000"):
            self.run_turn({"reply": "Done", "story": "Chapter 1: A\nSetting: Hall\n" + "x" * 30000}, mode="draft")

    def test_tool_routing_is_read_or_propose_only(self):
        data = {"reply": "Checking", "tool": "get_word_alignment", "first_scene": 2, "last_scene": 3,
                "tone": "should not apply"}
        self.assertNotIn("tool", self.run_turn(data))
        result = self.run_turn(data, tools_enabled=True)
        self.assertEqual((result["tool"], result["first"], result["last"]), ("get_word_alignment", 2, 3))
        self.assertEqual(result["changes"], {})
        self.assertNotIn("tool", self.run_turn(dict(data, tool="apply_shot_plan"), tools_enabled=True))
        self.run_turn({"reply": "ok"}, tool_result={"absolute_words": [["HOLY", 305.237, 306.141]]})
        self.assertIn("305.237", self.prompt)

    def test_scene_regrouping_uses_complete_approved_srt_instead_of_saved_scene_text(self):
        data = self.run_turn({"tool": "create_scene_plan", "first_scene": 0, "last_scene": 0},
                             tools_enabled=True, approved_srt="cue " * 5000 + "last line", timeline="old layout")
        self.assertEqual(data["tool"], "create_scene_plan")
        self.assertNotIn("old layout", self.prompt)
        self.assertIn("last line", self.prompt)

    def test_shot_result_is_whitelisted(self):
        item = {"start_frame": 0, "direction": "Move.", "takes": ["forged"], "id": "bad"}
        result = self.run_turn({"shots": [item]}, mode="shots", scene={"frames": 72})
        self.assertEqual(result["shots"], [{"start": 0, "body": "Move.", "match": "", "contextFrames": 0}])
        with self.assertRaises(ValueError):
            self.run_turn({"shots": [dict(item, start_frame=2.5)]}, mode="shots", scene={"frames": 72})

    def test_revision_needs_settings(self):
        with self.assertRaises(ValueError):
            self.run_turn({"reply": "ok", "story": "no chapters"}, mode="draft")
        story = "Chapter 1: Arrival\nSetting: Pier\n\nMara waits."
        self.assertEqual(self.run_turn({"reply": "ok", "story": story}, mode="draft",
                                       story="previous draft")["story"], story)
        self.assertIn("previous draft", self.prompt)


if __name__ == "__main__":
    unittest.main()
