"""Story Scene Plan integration for measured vocal mode (singing vs. speaking).

Synthetic projects, WAVs and an injected classifier only. No LLM runs: every LLM step is a fake runner. The
point of these tests is the boundary — measured evidence reaches the prompt only when the project opted in
and the analysis still describes the saved audio, and it never rewrites the plan's own decisions.
"""

import copy
import hashlib
import importlib
import json
import math
import os
import sys
import tempfile
import types
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT.parent) not in sys.path:
    sys.path.insert(0, str(ROOT.parent))

_pkg = ROOT.name
aa = importlib.import_module(f"{_pkg}.builder.audio_affect")
vm = importlib.import_module(f"{_pkg}.builder.audio_affect_speech")
smad = importlib.import_module(f"{_pkg}.builder.audio_affect_providers.smad")
story_plan = importlib.import_module(f"{_pkg}.storyboard.story_plan")
prompts = importlib.import_module(f"{_pkg}.llm.prompts.story_mode")


def setUpModule():
    global _stubbed_folder_paths
    _stubbed_folder_paths = "folder_paths" not in sys.modules
    if _stubbed_folder_paths:
        sys.modules["folder_paths"] = types.SimpleNamespace(
            get_output_directory=lambda: tempfile.gettempdir(),
            get_input_directory=lambda: tempfile.gettempdir(),
            get_temp_directory=lambda: tempfile.gettempdir(),
        )


def tearDownModule():
    if globals().get("_stubbed_folder_paths"):
        sys.modules.pop("folder_paths", None)


def write_wav(path, seconds=12.0, rate=8000, amplitude=0.2, frequency=440.0):
    import array

    os.makedirs(os.path.dirname(path), exist_ok=True)
    samples = array.array("h")
    for index in range(int(round(seconds * rate))):
        value = amplitude * math.sin(2.0 * math.pi * frequency * index / rate)
        samples.append(int(max(-1.0, min(1.0, value)) * 32767))
    with wave.open(path, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(samples.tobytes())
    return path


SUNG = {"speech_noise": 0.02, "speech_music": 0.03, "singing_music": 0.92, "none": 0.03}
SPOKEN = {"speech_noise": 0.02, "speech_music": 0.90, "singing_music": 0.05, "none": 0.03}

#: Two scenes of 6 s: long enough for one whole 4 s window, so both get a real measurement.
SCENES = [
    {"id": "seg_a", "start": 0.0, "end": 6.0, "lyric_text": "hold on", "lyric_section": "Verse 1"},
    {"id": "seg_b", "start": 6.0, "end": 12.0, "lyric_text": "let go", "lyric_section": "Verse 2"},
]

STORY_LAYER = {
    "story_flow_version": 2,
    "story_book": {"title": "T", "chapters": [
        {"id": "ch_1", "title": "Home", "setting_id": "setting_home", "paragraphs": ["Mara waits."]},
    ]},
    "story_settings": [{"id": "setting_home", "name": "Home", "look": ""}],
    "story_acts": [
        {"id": "act_1", "chapter_id": "ch_1", "title": "Wait", "summary": "Mara waits.",
         "cast_ids": [], "scene_ids": ["seg_a"]},
        {"id": "act_2", "chapter_id": "ch_1", "title": "Leave", "summary": "Mara leaves.",
         "cast_ids": [], "scene_ids": ["seg_b"]},
    ],
    "story_scene_plan": [
        {"scene_id": "seg_a", "act_id": "act_1", "story_slice": "Mara waits.", "spot": "Kitchen",
         "mood": "calm", "performance_mode": "singing"},
        {"scene_id": "seg_b", "act_id": "act_2", "story_slice": "Mara leaves.", "spot": "Kitchen",
         "mood": "calm", "performance_mode": "singing"},
    ],
}


class FakeRunner:
    def __init__(self, replies=None, raises=None):
        self.replies = dict(replies or {})
        self.raises = raises
        self.calls = []

    def __call__(self, payload, instruction, *, label, **kwargs):
        self.calls.append({"label": label, "instruction": instruction, "kwargs": kwargs})
        if self.raises:
            raise self.raises
        reply = self.replies.get(label) or {}
        return (reply if isinstance(reply, str) else json.dumps(reply)), {"runner": "fake", "used_model": "m"}


class VocalModeFixture(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.project = os.path.join(self._tmp.name, "project")
        os.makedirs(os.path.join(self.project, "project_audio"), exist_ok=True)
        self.main_audio = write_wav(os.path.join(self.project, "project_audio", "project_audio.wav"), 12.0)
        self.write_session()
        self._descriptor = patch.object(vm, "_provider_descriptor",
                                        side_effect=lambda: {"id": "smad", "version": "1.0", "test": True})
        self._descriptor.start()
        self.addCleanup(self._descriptor.stop)

    def write_session(self, layer=None, segments=None):
        data = {
            "audio_path": self.main_audio,
            "builder_save_revision": 5,
            "segments": copy.deepcopy(SCENES if segments is None else segments),
            "builder_story_layer": copy.deepcopy(STORY_LAYER if layer is None else layer),
        }
        with open(os.path.join(self.project, "vrgdg_builder_session.json"), "w", encoding="utf-8") as handle:
            json.dump(data, handle)

    def classifier(self, sung_until_second=6):
        def classify(path, duration_us):
            plan = smad.plan(int(duration_us))
            predictions = []
            for window in plan:
                second = window["start_us"] // 1_000_000
                predictions.append({"probabilities": dict(SUNG if second < sung_until_second else SPOKEN)})
            return {"voice_windows": smad.voice_windows_from_predictions(predictions, plan),
                    "warnings": [], "errors": []}

        return classify

    def install_analysis(self, *, opt_in=True, sung_until_second=6):
        vm.analyze(self.project, classifier=self.classifier(sung_until_second))
        aa.save_preferences(self.project, {"use_vocal_mode_in_story_build": opt_in})
        return vm.load_current(self.project)["analysis_id"]

    def payload(self, layer=None, **extra):
        data = {
            "project_folder": self.project,
            "story_layer": copy.deepcopy(STORY_LAYER if layer is None else layer),
            "scenes": copy.deepcopy(SCENES),
            "reference_builder": {"subjects": []},
        }
        data.update(extra)
        return data

    def ranges(self):
        return [{"scene_id": scene["id"], "start": scene["start"], "end": scene["end"]} for scene in SCENES]

    def plan_runner(self, performance=("singing", "singing")):
        return FakeRunner({"Story Mode Scene Plan": {"scenes": [
            {"scene": 1, "story_slice": "Slice 1.", "spot": "Kitchen", "mood": "tense",
             "performance": performance[0]},
            {"scene": 2, "story_slice": "Slice 2.", "spot": "Kitchen", "mood": "tense",
             "performance": performance[1]},
        ]}})


class SceneLineTests(VocalModeFixture):
    def test_user_override_is_in_scene_line(self):
        scene = {**SCENES[0], "vocal_mode_override": "speaking"}
        line = story_plan._scene_line(1, scene, [], with_notes=True, vocal_mode_line="measured vocal mode: sung")
        self.assertIn("USER PERFORMANCE OVERRIDE: speaking", line)
        self.assertIn("measured vocal mode: sung", line)

    def test_vocal_mode_line_is_optional_and_appended(self):
        line = story_plan._scene_line(1, SCENES[0], [], with_notes=True)
        self.assertNotIn("measured vocal mode", line)
        with_mode = story_plan._scene_line(1, SCENES[0], [], with_notes=True,
                                          vocal_mode_line="measured vocal mode: sung voice")
        self.assertIn("measured vocal mode: sung voice", with_mode)
        self.assertTrue(with_mode.startswith(line), "the evidence is appended; nothing else changes")

    def test_affect_and_vocal_mode_lines_coexist(self):
        line = story_plan._scene_line(1, SCENES[0], [], with_notes=True,
                                      affect_line="Observed audio affect: x.",
                                      vocal_mode_line="measured vocal mode: sung voice")
        self.assertIn("Observed audio affect: x.", line)
        self.assertIn("measured vocal mode: sung voice", line)


class EvidenceLoaderTests(VocalModeFixture):
    def test_evidence_needs_the_opt_in(self):
        self.install_analysis(opt_in=False)
        self.assertEqual(story_plan.vocal_mode_evidence_for_scenes(self.payload(), SCENES,
                                                                   ["seg_a", "seg_b"]), {})
        aa.save_preferences(self.project, {"use_vocal_mode_in_story_build": True})
        evidence = story_plan.vocal_mode_evidence_for_scenes(self.payload(), SCENES, ["seg_a", "seg_b"])
        self.assertEqual(sorted(evidence), ["seg_a", "seg_b"])
        self.assertEqual(evidence["seg_a"]["mode"], "sung")
        self.assertEqual(evidence["seg_b"]["mode"], "spoken")

    def test_evidence_needs_a_current_analysis(self):
        aa.save_preferences(self.project, {"use_vocal_mode_in_story_build": True})
        self.assertEqual(story_plan.vocal_mode_evidence_for_scenes(self.payload(), SCENES,
                                                                   ["seg_a", "seg_b"]), {})

    def test_evidence_needs_a_project_folder(self):
        self.install_analysis()
        payload = self.payload()
        payload["project_folder"] = ""
        self.assertEqual(story_plan.vocal_mode_evidence_for_scenes(payload, SCENES, ["seg_a", "seg_b"]), {})

    def test_replaced_audio_yields_no_evidence(self):
        self.install_analysis()
        write_wav(self.main_audio, 12.0, frequency=880.0)
        self.assertEqual(story_plan.vocal_mode_evidence_for_scenes(self.payload(), SCENES,
                                                                   ["seg_a", "seg_b"]), {})

    def test_payload_ranges_are_used(self):
        self.install_analysis()
        evidence = story_plan.vocal_mode_evidence_for_scenes(
            self.payload(), [SCENES[0]], ["seg_a"]
        )
        self.assertEqual(evidence["seg_a"]["end_us"], 6_000_000)

    def test_short_scene_gets_no_usable_line(self):
        self.install_analysis()
        short = [{"id": "seg_a", "start": 0.0, "end": 2.0}]
        evidence = story_plan.vocal_mode_evidence_for_scenes(self.payload(), short, ["seg_a"])
        self.assertEqual(evidence["seg_a"]["status"], "short_section")
        self.assertEqual(vm.plan_line(evidence["seg_a"]), "")


class InstructionTests(VocalModeFixture):
    def instruction(self, **extra):
        base = dict(act_title="A", act_summary="S", setting_name="Home", chapter_text="C",
                    scenes_text="Scene 1", cast_text="C", spot_min_scenes=2, previous_spot="",
                    lyric_guidance="L", known_spots="", video_style="music_video", act_cast="C", main_name="M")
        base.update(extra)
        return prompts.story_scene_plan_instruction(**base)

    def test_instruction_text_is_optional(self):
        without = self.instruction()
        self.assertNotIn("MEASURED VOCAL MODE", without)
        with_mode = self.instruction(vocal_mode_instruction=prompts.STORY_VOCAL_MODE_EVIDENCE_INSTRUCTION)
        self.assertIn("MEASURED VOCAL MODE", with_mode)
        self.assertIn("never overrides an explicit scene override", with_mode)
        self.assertIn("A missing measurement is never", with_mode)

    def test_instruction_states_the_remainder_is_unchanged(self):
        without = self.instruction()
        with_mode = self.instruction(vocal_mode_instruction=prompts.STORY_VOCAL_MODE_EVIDENCE_INSTRUCTION)
        self.assertIn(without.split("Return JSON only")[0].strip()[:200], with_mode)


class PlanIntegrationTests(VocalModeFixture):
    def test_measured_mode_reaches_only_the_act_that_has_it(self):
        self.install_analysis()
        runner = self.plan_runner()
        with patch.object(story_plan, "_run", runner):
            story_plan.build_story_scene_plan(self.payload())
        act1, act2 = runner.calls
        self.assertIn("measured vocal mode", act1["instruction"])
        self.assertIn("sung voice", act1["instruction"])
        self.assertIn(prompts.STORY_VOCAL_MODE_EVIDENCE_INSTRUCTION, act1["instruction"])
        self.assertIn("measured vocal mode", act2["instruction"])
        self.assertIn("spoken voice", act2["instruction"])

    def test_an_opted_out_project_gets_no_vocal_mode_evidence(self):
        self.install_analysis(opt_in=False)
        runner = self.plan_runner()
        with patch.object(story_plan, "_run", runner):
            story_plan.build_story_scene_plan(self.payload())
        self.assertTrue(all("measured vocal mode" not in call["instruction"] for call in runner.calls))
        self.assertTrue(all(prompts.STORY_VOCAL_MODE_EVIDENCE_INSTRUCTION not in call["instruction"]
                            for call in runner.calls))

    def test_stale_analysis_gets_no_vocal_mode_evidence(self):
        self.install_analysis()
        write_wav(self.main_audio, 12.0, frequency=880.0)
        runner = self.plan_runner()
        with patch.object(story_plan, "_run", runner):
            story_plan.build_story_scene_plan(self.payload())
        self.assertTrue(all("measured vocal mode" not in call["instruction"] for call in runner.calls))

    def test_established_measurement_updates_generated_performance(self):
        self.install_analysis()
        runner = self.plan_runner(performance=("no_lip_sync", "speaking"))
        with patch.object(story_plan, "_run", runner):
            result = story_plan.build_story_scene_plan(self.payload())
        plan = {entry["scene_id"]: entry for entry in result["story_layer"]["story_scene_plan"]}
        self.assertEqual(plan["seg_a"]["performance_mode"], "singing")
        self.assertEqual(plan["seg_b"]["performance_mode"], "speaking")
        self.assertEqual(plan["seg_a"]["performance_mode_source"], "story",
                         "evidence is not a source of an accepted performance")
        self.assertEqual(plan["seg_b"]["performance_mode_source"], "story")

    def test_override_without_existing_plan_wins_over_measurement(self):
        self.install_analysis()
        layer = copy.deepcopy(STORY_LAYER)
        layer["story_scene_plan"] = []
        scenes = copy.deepcopy(SCENES)
        scenes[0]["vocal_mode_override"] = "speaking"
        runner = self.plan_runner()
        with patch.object(story_plan, "_run", runner):
            result = story_plan.build_story_scene_plan(self.payload(layer=layer, scenes=scenes))
        plan = {entry["scene_id"]: entry for entry in result["story_layer"]["story_scene_plan"]}
        self.assertEqual((plan["seg_a"]["performance_mode"], plan["seg_a"]["performance_mode_source"]),
                         ("speaking", "manual"))
        self.assertIn("USER PERFORMANCE OVERRIDE: speaking", runner.calls[0]["instruction"])

    def test_a_verified_complete_cue_scene_reaches_the_prompt_with_its_cue_lines(self):
        self.install_analysis()
        cues = {"seg_a": [{"cue_id": "c1", "text": "hold on", "start_us": 0, "end_us": 4_000_000}]}
        approved = {"available": True, "binding": "verified", "source": "timing_stems_snapshot",
                    "stale": False, "reason": "", "cues": cues["seg_a"]}
        runner = self.plan_runner()
        with patch.object(vm, "approved_cues", return_value=approved), \
                patch.object(vm, "lyric_cues_by_scene", return_value=cues), \
                patch.object(story_plan, "_run", runner):
            story_plan.build_story_scene_plan(self.payload())
        instruction = runner.calls[0]["instruction"]
        self.assertIn("scene reads sung", instruction)
        self.assertIn("“hold on”", instruction)
        self.assertNotIn("INCOMPLETE", instruction)

    def test_an_unverified_cue_scene_reaches_the_prompt_and_dropdown(self):
        self.install_analysis()
        cues = {"seg_a": [{"cue_id": "c1", "text": "hold on", "start_us": 0, "end_us": 4_000_000}]}
        approved = {"available": True, "binding": "unverified", "source": "builder_lyric_cue_map",
                    "stale": False, "reason": "no audio hash", "cues": cues["seg_a"]}
        runner = self.plan_runner()
        with patch.object(vm, "approved_cues", return_value=approved), \
                patch.object(vm, "lyric_cues_by_scene", return_value=cues), \
                patch.object(story_plan, "_run", runner):
            result = story_plan.build_story_scene_plan(self.payload())
        instruction = runner.calls[0]["instruction"]
        self.assertIn("scene reads sung", instruction)
        self.assertIn("Timing provenance is unverified", instruction)
        self.assertNotIn("INCOMPLETE cue-level account", instruction)
        plan = {entry["scene_id"]: entry for entry in result["story_layer"]["story_scene_plan"]}
        self.assertEqual(plan["seg_a"]["performance_mode"], "singing")

    def test_a_scene_with_an_untimed_cue_reaches_the_prompt_as_incomplete(self):
        self.install_analysis()
        cues = {
            "seg_a": [
                {"cue_id": "c1", "text": "hold on", "start_us": 0, "end_us": 4_000_000},
                {"cue_id": "c2", "text": "no window", "start_us": None, "end_us": None, "incomplete": True,
                 "reason": "This saved vocal cue has no usable vocal_start/vocal_end."},
            ],
        }
        approved = {"available": True, "binding": "verified", "source": "builder_lyric_cue_map",
                    "stale": False, "reason": "", "cues": cues["seg_a"]}
        runner = self.plan_runner()
        with patch.object(vm, "approved_cues", return_value=approved), \
                patch.object(vm, "lyric_cues_by_scene", return_value=cues), \
                patch.object(story_plan, "_run", runner):
            story_plan.build_story_scene_plan(self.payload())
        instruction = runner.calls[0]["instruction"]
        self.assertIn("INCOMPLETE cue-level account", instruction)
        self.assertIn("cue untimed", instruction)
        self.assertIn("no window", instruction)

    def test_a_manual_performance_survives_a_replan_that_has_evidence(self):
        self.install_analysis()
        layer = copy.deepcopy(STORY_LAYER)
        layer["story_scene_plan"][0].update({"performance_mode": "speaking",
                                             "performance_mode_source": "manual"})
        runner = self.plan_runner(performance=("singing", "singing"))
        with patch.object(story_plan, "_run", runner):
            result = story_plan.build_story_scene_plan(self.payload(layer=layer))
        plan = {entry["scene_id"]: entry for entry in result["story_layer"]["story_scene_plan"]}
        self.assertEqual(plan["seg_a"]["performance_mode"], "speaking",
                         "the user's own performance is kept even though the audio measured singing")
        self.assertEqual(plan["seg_a"]["performance_mode_source"], "manual")
        self.assertEqual(plan["seg_b"]["performance_mode"], "speaking",
                         "a measured conclusion informs the non-manual scene")
        self.assertEqual(plan["seg_b"]["performance_mode_source"], "story")

    def test_a_manual_performance_survives_a_replan_without_a_manual_cast(self):
        self.install_analysis()
        layer = copy.deepcopy(STORY_LAYER)
        layer["story_scene_plan"][1].update({"performance_mode": "instrumental",
                                             "performance_mode_source": "manual"})
        runner = self.plan_runner(performance=("singing", "singing"))
        with patch.object(story_plan, "_run", runner):
            result = story_plan.build_story_scene_plan(self.payload(layer=layer))
        plan = {entry["scene_id"]: entry for entry in result["story_layer"]["story_scene_plan"]}
        self.assertEqual(plan["seg_b"]["performance_mode"], "instrumental")
        self.assertEqual(plan["seg_b"]["performance_mode_source"], "manual")

    def test_an_act_rebuild_keeps_a_manual_performance(self):
        """Rebuilding acts carries the plan entry, so the user's performance must survive it too."""
        self.install_analysis()
        layer = copy.deepcopy(STORY_LAYER)
        layer["story_scene_plan"][0].update({"performance_mode": "speaking",
                                             "performance_mode_source": "manual"})
        runner = FakeRunner({"Story Mode Acts": {"acts": [
            {"first_scene": 1, "title": "One", "summary": "Mara waits.", "cast": []},
            {"first_scene": 2, "title": "Two", "summary": "Mara leaves.", "cast": []},
        ]}})
        with patch.object(story_plan, "_run", runner):
            result = story_plan.build_story_acts(self.payload(layer=layer))
        plan = {entry["scene_id"]: entry for entry in result["story_layer"]["story_scene_plan"]}
        self.assertEqual(plan["seg_a"]["performance_mode"], "speaking")
        self.assertEqual(plan["seg_a"]["performance_mode_source"], "manual")

    def test_performance_source_rejects_affect_and_legacy_values(self):
        mode = importlib.import_module(f"{_pkg}.storyboard.story_mode")
        self.assertEqual(mode.normalize_performance_source("manual"), "manual")
        self.assertEqual(mode.normalize_performance_source("story"), "story")
        self.assertEqual(mode.normalize_performance_source("affect"), "",
                         "vocal mode is evidence, never the source of an accepted performance")
        self.assertEqual(mode.normalize_performance_source("nonsense"), "")
        self.assertEqual(mode.normalize_performance_source(None), "")

    def test_preserved_performance_fields_keep_a_manual_choice_and_mark_a_story_one(self):
        mode = importlib.import_module(f"{_pkg}.storyboard.story_mode")
        manual = mode.preserved_performance_fields(
            {"performance_mode": "speaking", "performance_mode_source": "manual"}, "instrumental")
        self.assertEqual(manual, {"performance_mode": "speaking", "performance_mode_source": "manual"})
        story = mode.preserved_performance_fields(
            {"performance_mode": "speaking", "performance_mode_source": "story"}, "no_lip_sync")
        self.assertEqual(story, {"performance_mode": "no_lip_sync", "performance_mode_source": "story"})
        legacy = mode.preserved_performance_fields({"performance_mode": "singing"}, "speaking")
        self.assertEqual(legacy["performance_mode_source"], "story")

    def test_the_scene_laws_report_the_saved_story_slice_unchanged(self):
        self.install_analysis()
        runner = self.plan_runner()
        with patch.object(story_plan, "_run", runner):
            result = story_plan.build_story_scene_plan(self.payload())
        plan = {entry["scene_id"]: entry for entry in result["story_layer"]["story_scene_plan"]}
        self.assertEqual(plan["seg_a"]["story_slice"], "Slice 1.")

    def test_build_story_acts_never_receives_vocal_mode_evidence(self):
        self.install_analysis()
        runner = FakeRunner({"Story Mode Acts": {"acts": [
            {"first_scene": 1, "title": "One", "summary": "Mara waits.", "cast": []},
        ]}})
        with patch.object(story_plan, "_run", runner):
            story_plan.build_story_acts(self.payload())
        self.assertFalse(any("measured vocal mode" in call["instruction"] for call in runner.calls))
        self.assertFalse(any(prompts.STORY_VOCAL_MODE_EVIDENCE_INSTRUCTION in call["instruction"]
                             for call in runner.calls))

    def test_an_act_with_only_short_scenes_gets_no_instruction(self):
        self.install_analysis()
        layer = copy.deepcopy(STORY_LAYER)
        segments = [{"id": "seg_a", "start": 0.0, "end": 6.0}, {"id": "seg_short", "start": 6.0, "end": 8.0}]
        layer["story_acts"] = [layer["story_acts"][0],
                               {**layer["story_acts"][1], "scene_ids": ["seg_short"]}]
        layer["story_scene_plan"][1]["scene_id"] = "seg_short"
        payload = self.payload(layer=layer)
        payload["scenes"] = segments
        runner = FakeRunner({"Story Mode Scene Plan": {"scenes": [
            {"scene": 1, "story_slice": "Slice 1.", "spot": "Kitchen", "mood": "tense", "performance": "singing"},
            {"scene": 2, "story_slice": "Slice 2.", "spot": "Kitchen", "mood": "tense", "performance": "singing"},
        ]}})
        with patch.object(story_plan, "_run", runner):
            story_plan.build_story_scene_plan(payload)
        act1, act2 = runner.calls
        self.assertIn("measured vocal mode", act1["instruction"])
        self.assertNotIn("measured vocal mode", act2["instruction"])
        self.assertNotIn(prompts.STORY_VOCAL_MODE_EVIDENCE_INSTRUCTION, act2["instruction"])

    def test_per_cue_evidence_reaches_the_scene_plan_prompt(self):
        """The plan sees each approved cue's own mode and times, not one number for the whole scene."""
        self.install_analysis()
        cues = {
            "seg_a": [{"cue_id": "c1", "text": "hold on", "start_us": 0, "end_us": 4_000_000}],
            "seg_b": [{"cue_id": "c2", "text": "let go", "start_us": 8_000_000, "end_us": 12_000_000}],
        }
        runner = self.plan_runner()
        with patch.object(vm, "lyric_cues_by_scene", return_value=cues), \
                patch.object(story_plan, "_run", runner):
            story_plan.build_story_scene_plan(self.payload())
        act_a, act_b = runner.calls
        self.assertIn("measured vocal mode per approved cue", act_a["instruction"])
        self.assertIn("cue 0:00.00-0:04.00", act_a["instruction"])
        self.assertIn("sung voice", act_a["instruction"])
        self.assertIn("“hold on”", act_a["instruction"])
        self.assertIn("cue 0:08.00-0:12.00", act_b["instruction"])
        self.assertIn("“let go”", act_b["instruction"])
        self.assertIn("spoken voice", act_b["instruction"])

    def test_affect_and_vocal_mode_can_both_reach_one_prompt(self):
        from_test = importlib.import_module(f"{_pkg}.tests.test_story_affect")
        with patch.object(aa, "scene_affect_evidence",
                          return_value={"seg_a": {"observation_text": "Observed audio affect: steady.",
                                                  "coverage": {"quality": "ok"}}}):
            self.install_analysis()
            runner = self.plan_runner()
            with patch.object(story_plan, "_run", runner):
                story_plan.build_story_scene_plan(self.payload())
        instruction = runner.calls[0]["instruction"]
        self.assertIn("Observed audio affect: steady.", instruction)
        self.assertIn("measured vocal mode", instruction)
        self.assertIn(prompts.STORY_AFFECT_EVIDENCE_INSTRUCTION, instruction)
        self.assertIn(prompts.STORY_VOCAL_MODE_EVIDENCE_INSTRUCTION, instruction)
        del from_test


if __name__ == "__main__":
    unittest.main()
