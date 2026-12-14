"""Read-only approved-lyric/affect alignment tests.

Uses the real Timing Stems approval builders and pure aggregation. No model, network or browser. The tests
also assert that the saved session, approved timing files and affect store do not change during a read.
"""

import importlib
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT.parent) not in sys.path:
    sys.path.insert(0, str(ROOT.parent))

from builder import audio_affect as aa  # noqa: E402
from builder import audio_affect_lyrics  # noqa: E402
from builder import audio_affect_routes as routes  # noqa: E402
from builder.audio_affect_providers import signal as signal_provider  # noqa: E402
story_plan = importlib.import_module(f"{ROOT.name}.storyboard.story_plan")  # noqa: E402
import scene_plan_fixtures as fx  # noqa: E402


class LyricAlignmentTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        fixture = fx.make_approved_project(self._tmp.name, fx.basic_song(), name="project")
        self.project = fixture["project"]
        self.main_audio = fixture["main_audio"]
        fx.update_session(
            self.project,
            segments=[
                {"id": "scene_1", "start": 0.0, "end": 6.0, "label": "SCENE 1"},
                {"id": "scene_2", "start": 6.0, "end": 12.2, "label": "SCENE 2"},
            ],
        )

    def analyze(self, *, modeled=True):
        source = aa.resolve_source(self.project)
        measured = signal_provider.analyze_signal(self.main_audio)
        context = []
        if modeled:
            context = [{
                "start_us": 0,
                "end_us": 30_000_000,
                "support_start_us": 0,
                "support_end_us": source["duration_us"],
                "pad_us": 30_000_000 - source["duration_us"],
                "context": {
                    "valence_native": 6.0,
                    "arousal_native": 7.0,
                    "mood_scores": {"happy": 0.8, "sad": 0.1},
                },
                "coverage": {"valid_model_frames": 1},
            }]
        record = aa.build_main_record(
            source,
            signal_windows=measured["signal_windows"],
            context_windows=context,
            signal_analysis=measured["signal_analysis"],
        )
        aa.write_analysis_record(self.project, record)
        aa.save_current(self.project, main_analysis_id=record["analysis_id"], preferences_revision=0)
        return record

    def bytes_snapshot(self):
        root = Path(self.project)
        paths = [root / "vrgdg_builder_session.json"]
        paths.extend(path for path in (root / "project_audio").rglob("*") if path.is_file())
        return {str(path): path.read_bytes() for path in paths}

    def test_approved_cues_and_scene_summaries_are_read_only(self):
        analysis = self.analyze()
        before = self.bytes_snapshot()
        result = audio_affect_lyrics.build_lyric_alignment(self.project)
        self.assertTrue(result["approved"])
        self.assertTrue(result["available"])
        self.assertFalse(result["story_build_enabled"], "raw review does not require Story Build opt-in")
        self.assertEqual(result["analysis_id"], analysis["analysis_id"])
        self.assertEqual(len(result["cues"]), 4)
        self.assertEqual([cue["text"] for cue in result["cues"]], ["first line", "second line", "third line", "fourth line"])
        self.assertEqual(result["cues"][0]["words"][0]["text"], "first")
        self.assertEqual(result["cues"][0]["start_us"], 1_000_000)
        self.assertEqual(result["cues"][0]["end_us"], 3_000_000)
        evidence = result["cues"][0]["evidence"]
        self.assertEqual(evidence["context"]["valence_native_mean"], 6.0)
        self.assertEqual(evidence["context"]["arousal_native_mean"], 7.0)
        self.assertGreater(evidence["coverage"]["context_ratio"], 0)
        self.assertIn("observation_text", evidence)
        self.assertEqual([scene["cue_ids"] for scene in result["scenes"]], [["c0001", "c0002"], ["c0003", "c0004"]])
        self.assertTrue(all(scene["evidence"]["observation_text"] for scene in result["scenes"]))
        self.assertEqual(self.bytes_snapshot(), before, "a read must not change session, timing or affect files")

    def test_missing_approval_is_explicit(self):
        os.unlink(os.path.join(self.project, "project_audio", "timing_stems", "timing_stems.json"))
        before = fx.read_session(self.project)
        result = audio_affect_lyrics.build_lyric_alignment(self.project)
        self.assertFalse(result["approved"])
        self.assertFalse(result["available"])
        self.assertEqual(result["approval"]["code"], "NO_APPROVAL")
        self.assertEqual(result["cues"], [])
        self.assertEqual(fx.read_session(self.project), before)

    def test_approved_cues_remain_visible_without_analysis(self):
        result = audio_affect_lyrics.build_lyric_alignment(self.project)
        self.assertTrue(result["approved"])
        self.assertFalse(result["available"])
        self.assertEqual(len(result["cues"]), 4)
        self.assertTrue(all(cue["evidence"]["status"] == "no_analysis" for cue in result["cues"]))
        self.assertIn("No current", result["reason"])

    def test_changed_audio_never_reuses_old_alignment(self):
        self.analyze()
        fx.write_wav(self.main_audio, 12.2, value=b"\x03\x00\x04\x00")
        result = audio_affect_lyrics.build_lyric_alignment(self.project)
        self.assertTrue(result["approved"])
        self.assertFalse(result["available"])
        self.assertFalse(result["source_fresh"])
        self.assertTrue(all(cue["evidence"]["status"] == "stale_source" for cue in result["cues"]))
        self.assertIn("changed", result["reason"].lower())

    def test_local_only_alignment_does_not_invent_model_values(self):
        self.analyze(modeled=False)
        result = audio_affect_lyrics.build_lyric_alignment(self.project)
        self.assertTrue(result["available"])
        for cue in result["cues"]:
            context = cue["evidence"]["context"]
            self.assertEqual(context["status"], "insufficient_coverage")
            self.assertIsNone(context["valence_native_mean"])
            self.assertIsNone(context["arousal_native_mean"])
            self.assertIn("no modeled context coverage", cue["evidence"]["observation_text"])

    def test_scene_prompt_adds_bounded_approved_lyric_notes(self):
        self.analyze()
        aa.save_preferences(self.project, {"use_affect_in_story_build": True})
        scenes = [
            {"id": "scene_1", "start": 0.0, "end": 6.0},
            {"id": "scene_2", "start": 6.0, "end": 12.2},
        ]
        evidence = story_plan.affect_evidence_for_scenes(
            {"project_folder": self.project}, scenes, ["scene_1", "scene_2"]
        )
        self.assertEqual(len(evidence["scene_1"]["lyric_cues"]), 2)
        self.assertEqual(evidence["scene_1"]["lyric_cues"][0]["text"], "first line")
        line = story_plan._affect_line(evidence["scene_1"])
        self.assertIn("Approved lyric “first line”", line)
        self.assertIn("Approved lyric “second line”", line)
        self.assertLessEqual(line.count("Approved lyric"), 2)

    def test_route_is_read_only_and_registered(self):
        self.analyze()
        before = self.bytes_snapshot()
        result = routes.lyric_alignment_operation({"project_folder": self.project})
        self.assertTrue(result["approved"])
        self.assertIn("/lyric_alignment", routes.ROUTES)
        self.assertEqual(self.bytes_snapshot(), before)


if __name__ == "__main__":
    unittest.main()
