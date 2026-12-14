"""Slice 3 Story Build integration: conditional affect evidence, suggestions and mood preservation.

Synthetic projects, WAVs and analysis records only. No real project, session, audio or media is touched and no
LLM runs: every LLM step is a fake runner. The Agent API parity check lives in
``tests/test_agent_api_story_affect.py`` (it needs ComfyUI's ``server`` module).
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
from unittest.mock import patch
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT.parent) not in sys.path:
    sys.path.insert(0, str(ROOT.parent))

_pkg = ROOT.name
aa = importlib.import_module(f"{_pkg}.builder.audio_affect")
audio_affect_lyrics = importlib.import_module(f"{_pkg}.builder.audio_affect_lyrics")
story_plan = importlib.import_module(f"{_pkg}.storyboard.story_plan")
story_book = importlib.import_module(f"{_pkg}.storyboard.story_book")
song_structure = importlib.import_module(f"{_pkg}.storyboard.song_structure")
song_structure_prompts = importlib.import_module(f"{_pkg}.llm.prompts.song_structure")
affect_guidance = importlib.import_module(f"{_pkg}.llm.prompts.affect_guidance")
prompts = importlib.import_module(f"{_pkg}.llm.prompts.story_mode")


def setUpModule():
    # ComfyUI's folder_paths is only needed by the project's own instruction overrides; stub it so these
    # pure Story Mode tests run outside ComfyUI.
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


def write_wav(path, seconds=4.0, rate=8000, amplitude=0.2, frequency=440.0):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    import array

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


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def context_window(start, end, valence, arousal, moods=None):
    return {
        "start_us": int(round(start * 1_000_000)),
        "end_us": int(round(end * 1_000_000)),
        "support_start_us": int(round(start * 1_000_000)),
        "support_end_us": int(round(end * 1_000_000)),
        "context": {"valence_native": valence, "arousal_native": arousal, "mood_scores": dict(moods or {})},
        "coverage": {"valid_model_frames": 1},
    }


def signal_window(start, end, rms):
    return {
        "start_us": int(round(start * 1_000_000)),
        "end_us": int(round(end * 1_000_000)),
        "local": {"rms": rms, "onset_density": 0.0, "attack": 0.0},
        "coverage": {"valid_signal_frames": 1},
    }


SCENES = [
    {"id": "seg_one", "start": 0.0, "end": 2.0, "lyric_text": "line one", "lyric_section": "Verse 1"},
    {"id": "seg_two", "start": 2.0, "end": 4.0, "lyric_text": "line two", "lyric_section": "Verse 1"},
]

STORY_LAYER = {
    "story_flow_version": 2,
    "story_book": {"title": "T", "chapters": [
        {"id": "ch_1", "title": "Home", "setting_id": "setting_home", "paragraphs": ["Mara waits."]},
    ]},
    "story_settings": [{"id": "setting_home", "name": "Home", "look": ""}],
    "story_acts": [
        {"id": "act_1", "chapter_id": "ch_1", "title": "Wait", "summary": "Mara waits.",
         "cast_ids": [], "scene_ids": ["seg_one"]},
        {"id": "act_2", "chapter_id": "ch_1", "title": "Leave", "summary": "Mara leaves.",
         "cast_ids": [], "scene_ids": ["seg_two"]},
    ],
    "story_scene_plan": [
        {"scene_id": "seg_one", "act_id": "act_1", "story_slice": "Mara waits.", "spot": "Kitchen",
         "mood": "calm", "performance_mode": "singing"},
        {"scene_id": "seg_two", "act_id": "act_2", "story_slice": "Mara leaves.", "spot": "Kitchen",
         "mood": "calm", "performance_mode": "singing"},
    ],
}


class FakeRunner:
    """A fake LLM runner: records each instruction and returns canned replies by label."""

    def __init__(self, replies=None, raises=None):
        self.replies = dict(replies or {})
        self.raises = raises
        self.calls = []

    def __call__(self, payload, instruction, *, label, **kwargs):
        self.calls.append({"label": label, "instruction": instruction, "kwargs": kwargs})
        if self.raises:
            raise self.raises
        reply = self.replies.get(label)
        if reply is None:
            reply = {}
        return (reply if isinstance(reply, str) else json.dumps(reply)), {"runner": "fake", "used_model": "m"}


class AffectFixture(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.project = os.path.join(self._tmp.name, "project")
        os.makedirs(os.path.join(self.project, "project_audio"), exist_ok=True)
        self.main_audio = write_wav(os.path.join(self.project, "project_audio", "project_audio.wav"))
        self.write_session()

    def write_session(self, layer=None, segments=None, revision=5):
        data = {
            "audio_path": self.main_audio,
            "revision": revision,
            "builder_save_revision": revision,
            "segments": copy.deepcopy(SCENES if segments is None else segments),
            "builder_story_layer": copy.deepcopy(STORY_LAYER if layer is None else layer),
        }
        with open(os.path.join(self.project, "vrgdg_builder_session.json"), "w", encoding="utf-8") as handle:
            json.dump(data, handle)

    def read_session_bytes(self):
        with open(os.path.join(self.project, "vrgdg_builder_session.json"), "rb") as handle:
            return handle.read()

    def source(self, main_sha=None):
        return {
            "path": self.main_audio,
            "basename": os.path.basename(self.main_audio),
            "content_sha256": main_sha or sha256_file(self.main_audio),
            "duration_us": 4_000_000,
            "sample_rate": 8000,
        }

    def main_record(self, *, context_windows=None, signal_windows=None):
        return aa.build_main_record(
            self.source(),
            context_windows=context_windows or [],
            signal_windows=signal_windows or [],
            created_at="2026-01-01T00:00:00Z",
        )

    def install_record(self, record, *, use=True):
        aa.write_analysis_record(self.project, record)
        aa.save_current(self.project, main_analysis_id=record["analysis_id"], vocal_analysis_id=None,
                        preferences_revision=0)
        if use:
            aa.save_preferences(self.project, {"use_affect_in_story_build": True})
        return record

    def evidence_record(self):
        """Scene 1 covered by context and signal; scene 2 has no coverage at all."""
        return self.main_record(
            context_windows=[context_window(0.0, 1.0, 1.8, 2.2, {"melancholic": 0.6}),
                             context_window(1.0, 2.0, 2.4, 2.0, {"melancholic": 0.5})],
            signal_windows=[signal_window(0.0, 1.0, 0.10), signal_window(1.0, 2.0, 0.20)],
        )

    def payload(self, layer=None, **extra):
        data = {
            "project_folder": self.project,
            "story_layer": copy.deepcopy(STORY_LAYER if layer is None else layer),
            "scenes": copy.deepcopy(SCENES),
            "reference_builder": {"subjects": []},
        }
        data.update(extra)
        return data

    def ranges(self, scenes=None):
        return [
            {"scene_id": scene["id"], "start": scene["start"], "end": scene["end"]}
            for scene in (SCENES if scenes is None else scenes)
        ]


class SceneLineTests(AffectFixture):
    def test_affect_line_is_optional(self):
        line = story_plan._scene_line(1, SCENES[0], [], with_notes=True)
        self.assertNotIn("Observed audio affect", line)
        with_affect = story_plan._scene_line(1, SCENES[0], [], with_notes=True,
                                             affect_line="Observed audio affect (estimated, non-binding): x.")
        self.assertIn("Observed audio affect (estimated, non-binding): x.", with_affect)
        self.assertTrue(with_affect.startswith(line), "the affect evidence is appended, nothing else changes")


class EvidenceLoaderTests(AffectFixture):
    def test_evidence_needs_the_opt_in_and_a_valid_project_folder(self):
        self.install_record(self.evidence_record())
        aa.save_preferences(self.project, {"use_affect_in_story_build": False})
        self.assertEqual(aa.scene_affect_evidence(self.project, self.ranges()), {})
        aa.save_preferences(self.project, {"use_affect_in_story_build": True})
        self.assertTrue(aa.scene_affect_evidence(self.project, self.ranges()))
        self.assertEqual(aa.scene_affect_evidence("", self.ranges()), {}, "an empty folder reads nothing")
        self.assertEqual(aa.scene_affect_evidence(os.path.join(self._tmp.name, "nope"), self.ranges()), {},
                         "a missing folder yields no evidence, not an error or an arbitrary read")

    def test_evidence_needs_a_current_analysis(self):
        aa.save_preferences(self.project, {"use_affect_in_story_build": True})
        self.assertEqual(aa.scene_affect_evidence(self.project, self.ranges()), {})

    def test_payload_ranges_are_reaggregated_not_reused_from_a_stale_view(self):
        record = self.install_record(self.evidence_record())
        stale = aa.aggregate_scenes(record, [{"scene_id": "seg_one", "start": 0.0, "end": 1.0}], scene_revision=1)
        stale["scenes"][0]["observation_text"] = "STALE OBSERVATION from other boundaries"
        aa.save_scene_affect(self.project, stale)
        evidence = aa.scene_affect_evidence(self.project, self.ranges())
        self.assertEqual(evidence["seg_one"]["start_us"], 0)
        self.assertEqual(evidence["seg_one"]["end_us"], 2_000_000, "the payload's own range is used")
        self.assertNotIn("STALE", evidence["seg_one"]["observation_text"])
        self.assertNotIn("seg_two", evidence, "a scene with no coverage has no evidence")

    def test_evidence_only_reports_usable_coverage(self):
        record = self.main_record(context_windows=[context_window(0.0, 2.0, 5.0, 5.0)],
                                  signal_windows=[signal_window(0.0, 2.0, 0.1)])
        self.install_record(record)
        evidence = aa.scene_affect_evidence(self.project, self.ranges())
        self.assertEqual(list(evidence), ["seg_one"])
        self.assertIn("Observed audio affect", evidence["seg_one"]["observation_text"])
        self.assertEqual(evidence["seg_one"]["analysis_id"], record["analysis_id"])


class PlanEvidenceTests(AffectFixture):
    def plan_runner(self):
        return FakeRunner({"Story Mode Scene Plan": {"scenes": [
            {"scene": 1, "story_slice": "Slice 1.", "spot": "Kitchen", "mood": "tense", "performance": "singing"},
            {"scene": 2, "story_slice": "Slice 2.", "spot": "Kitchen", "mood": "tense", "performance": "singing"},
        ]}})

    def test_evidence_and_its_instruction_reach_only_the_act_that_has_it(self):
        self.install_record(self.evidence_record())
        runner = self.plan_runner()
        with patch.object(story_plan, "_run", runner):
            result = story_plan.build_story_scene_plan(self.payload())
        act1, act2 = runner.calls
        self.assertIn("Observed audio affect", act1["instruction"])
        self.assertIn(prompts.STORY_AFFECT_EVIDENCE_INSTRUCTION, act1["instruction"])
        self.assertNotIn("Observed audio affect", act2["instruction"])
        self.assertNotIn(prompts.STORY_AFFECT_EVIDENCE_INSTRUCTION, act2["instruction"])
        plan = {entry["scene_id"]: entry for entry in result["story_layer"]["story_scene_plan"]}
        self.assertEqual(plan["seg_one"]["mood_source"], "story", "the LLM's mood is the story's")
        self.assertEqual(plan["seg_one"]["mood"], "tense")
        self.assertEqual(plan["seg_one"]["affect_suggestion"], "")
        self.assertEqual(plan["seg_one"]["affect_analysis_id"], "")

    def test_interpretation_contract_reaches_only_the_evidence_act(self):
        self.install_record(self.evidence_record())
        runner = self.plan_runner()
        with patch.object(story_plan, "_run", runner):
            story_plan.build_story_scene_plan(self.payload())
        act1, act2 = runner.calls
        self.assertIn(affect_guidance.AFFECT_INTERPRETATION_CONTRACT, act1["instruction"])
        self.assertNotIn(affect_guidance.AFFECT_INTERPRETATION_CONTRACT, act2["instruction"])

    def test_an_opted_out_or_folderless_project_gets_no_evidence(self):
        self.install_record(self.evidence_record())
        aa.save_preferences(self.project, {"use_affect_in_story_build": False})
        runner = self.plan_runner()
        with patch.object(story_plan, "_run", runner):
            story_plan.build_story_scene_plan(self.payload())
        self.assertTrue(all("Observed audio affect" not in call["instruction"] for call in runner.calls))
        runner = self.plan_runner()
        payload = self.payload()
        payload["project_folder"] = ""
        with patch.object(story_plan, "_run", runner):
            story_plan.build_story_scene_plan(payload)
        self.assertTrue(all("Observed audio affect" not in call["instruction"] for call in runner.calls))

    def test_build_story_acts_never_receives_affect(self):
        self.install_record(self.evidence_record())
        runner = FakeRunner({"Story Mode Acts": {"acts": [
            {"first_scene": 1, "title": "One", "summary": "Mara waits.", "cast": []},
        ]}})
        with patch.object(story_plan, "_run", runner):
            story_plan.build_story_acts(self.payload())
        self.assertFalse(any("Observed audio affect" in call["instruction"] for call in runner.calls))
        self.assertFalse(any(prompts.STORY_AFFECT_EVIDENCE_INSTRUCTION in call["instruction"]
                             for call in runner.calls))


class ReplanMoodPreservationTests(AffectFixture):
    def layer_with_states(self):
        layer = copy.deepcopy(STORY_LAYER)
        layer["story_acts"] = [{"id": "act_1", "chapter_id": "ch_1", "title": "Wait", "summary": "Mara waits.",
                                "cast_ids": [], "scene_ids": ["seg_one", "seg_two", "seg_three", "seg_four"]}]
        layer["story_scene_plan"] = [
            # Locked with an intentionally empty mood.
            {"scene_id": "seg_one", "act_id": "act_1", "mood": "", "mood_source": "story", "mood_locked": True},
            # Manual mood, unlocked.
            {"scene_id": "seg_two", "act_id": "act_1", "mood": "ironic cheer", "mood_source": "manual"},
            # Accepted affect mood with a suggestion and its analysis id.
            {"scene_id": "seg_three", "act_id": "act_1", "mood": "brittle restraint", "mood_source": "affect",
             "affect_suggestion": "brittle restraint", "affect_analysis_id": "main_" + "a" * 64},
            # A legacy replaceable mood with a pending suggestion and its analysis id.
            {"scene_id": "seg_four", "act_id": "act_1", "mood": "old story mood", "mood_source": "",
             "affect_suggestion": "cold resolve", "affect_analysis_id": "main_" + "b" * 64},
        ]
        return layer

    def scenes(self):
        return [{"id": f"seg_{name}", "start": index * 1.0, "end": (index + 1) * 1.0, "lyric_text": f"line {index}"}
                for index, name in enumerate(("one", "two", "three", "four"))]

    def payload(self, layer):
        return {"project_folder": self.project, "story_layer": layer, "scenes": self.scenes(),
                "reference_builder": {"subjects": []}}

    def reply(self, moods):
        return FakeRunner({"Story Mode Scene Plan": {"scenes": [
            {"scene": number, "story_slice": f"Slice {number}.", "spot": "Kitchen", "mood": mood,
             "performance": "singing"} for number, mood in enumerate(moods, start=1)
        ]}})

    def run_plan(self, runner, layer):
        with patch.object(story_plan, "_run", runner):
            return story_plan.build_story_scene_plan(self.payload(layer))["story_layer"]["story_scene_plan"]

    def test_locked_manual_and_accepted_affect_moods_survive_a_replan(self):
        plan = {entry["scene_id"]: entry for entry in
                self.run_plan(self.reply(["tense", "joyful", "warm", "fresh"]), self.layer_with_states())}
        self.assertEqual([plan["seg_one"]["mood"], plan["seg_one"]["mood_source"], plan["seg_one"]["mood_locked"]],
                         ["", "story", True], "an intentionally empty locked mood stays empty")
        self.assertEqual([plan["seg_two"]["mood"], plan["seg_two"]["mood_source"]], ["ironic cheer", "manual"])
        self.assertEqual([plan["seg_three"]["mood"], plan["seg_three"]["mood_source"],
                          plan["seg_three"]["affect_analysis_id"]],
                         ["brittle restraint", "affect", "main_" + "a" * 64],
                         "an accepted affect mood survives and keeps its analysis id")
        self.assertEqual([plan["seg_four"]["mood"], plan["seg_four"]["mood_source"]], ["fresh", "story"],
                         "a legacy mood is still replaced by the replan")
        self.assertEqual(plan["seg_four"]["affect_analysis_id"], "main_" + "b" * 64,
                         "a pending suggestion keeps its analysis id")

    def test_an_llm_failure_never_erases_a_locked_manual_or_affect_mood(self):
        plan = {entry["scene_id"]: entry for entry in
                self.run_plan(FakeRunner(raises=RuntimeError("LLM down")), self.layer_with_states())}
        self.assertEqual(plan["seg_one"]["mood"], "", "the locked empty mood is not filled in")
        self.assertEqual(plan["seg_two"]["mood"], "ironic cheer")
        self.assertEqual(plan["seg_three"]["mood"], "brittle restraint")
        self.assertEqual(plan["seg_four"]["mood"], "", "a legacy mood still follows the failed replan")
        self.assertEqual(plan["seg_four"]["mood_source"], "story")

    def test_a_stale_analysis_id_without_a_suggestion_is_cleared(self):
        layer = self.layer_with_states()
        layer["story_scene_plan"][3]["affect_suggestion"] = ""
        plan = {entry["scene_id"]: entry for entry in
                self.run_plan(self.reply(["tense", "joyful", "warm", "fresh"]), layer)}
        self.assertEqual(plan["seg_four"]["mood"], "fresh")
        self.assertEqual(plan["seg_four"]["affect_analysis_id"], "",
                         "no suggestion and no accepted affect mood means no analysis id")


class ActRebuildMoodPreservationTests(ReplanMoodPreservationTests):
    def acts_reply(self):
        return FakeRunner({"Story Mode Acts": {"acts": [
            {"first_scene": 1, "title": "One", "summary": "Mara waits.", "cast": []},
        ]}})

    def test_act_rebuild_carries_locked_manual_and_affect_moods(self):
        layer = self.layer_with_states()
        with patch.object(story_plan, "_run", self.acts_reply()):
            result = story_plan.build_story_acts(self.payload(layer))["story_layer"]
        plan = {entry["scene_id"]: entry for entry in result["story_scene_plan"]}
        self.assertEqual(
            [plan["seg_one"]["mood"], plan["seg_one"]["mood_source"], plan["seg_one"]["mood_locked"]],
            ["", "story", True],
            "a locked intentionally empty mood survives an act rebuild",
        )
        self.assertEqual([plan["seg_two"]["mood"], plan["seg_two"]["mood_source"]], ["ironic cheer", "manual"])
        self.assertEqual(
            [plan["seg_three"]["mood"], plan["seg_three"]["mood_source"], plan["seg_three"]["affect_analysis_id"]],
            ["brittle restraint", "affect", "main_" + "a" * 64],
        )
        self.assertTrue(all(entry["act_id"] for entry in plan.values()),
                        "carried entries point at the rebuilt acts")

    def test_act_rebuild_llm_failure_keeps_every_protected_mood(self):
        with patch.object(story_plan, "_run", FakeRunner(raises=RuntimeError("LLM down"))):
            result = story_plan.build_story_acts(self.payload(self.layer_with_states()))["story_layer"]
        plan = {entry["scene_id"]: entry for entry in result["story_scene_plan"]}
        self.assertEqual(plan["seg_one"]["mood"], "")
        self.assertEqual(plan["seg_two"]["mood"], "ironic cheer")
        self.assertEqual(plan["seg_three"]["mood"], "brittle restraint")

    def test_the_next_plan_step_refreshes_only_ordinary_moods(self):
        layer = self.layer_with_states()
        with patch.object(story_plan, "_run", self.acts_reply()):
            rebuilt = story_plan.build_story_acts(self.payload(layer))["story_layer"]
        merged = {**layer, **rebuilt}
        runner = self.reply(["fresh one", "fresh two", "fresh three", "fresh four"])
        with patch.object(story_plan, "_run", runner):
            plan = {entry["scene_id"]: entry for entry in
                    story_plan.build_story_scene_plan(self.payload(merged))["story_layer"]["story_scene_plan"]}
        self.assertEqual([plan["seg_one"]["mood"], plan["seg_one"]["mood_locked"]], ["", True])
        self.assertEqual([plan["seg_two"]["mood"], plan["seg_two"]["mood_source"]], ["ironic cheer", "manual"])
        self.assertEqual([plan["seg_three"]["mood"], plan["seg_three"]["mood_source"]],
                         ["brittle restraint", "affect"])
        self.assertEqual([plan["seg_four"]["mood"], plan["seg_four"]["mood_source"]], ["fresh four", "story"],
                         "an ordinary story mood still refreshes after a rebuild")

    def test_act_rebuild_drops_entries_for_scenes_no_longer_on_the_timeline(self):
        layer = self.layer_with_states()
        layer["story_scene_plan"].append({"scene_id": "seg_gone", "act_id": "act_1", "mood": "lost", "mood_source": "manual"})
        with patch.object(story_plan, "_run", self.acts_reply()):
            result = story_plan.build_story_acts(self.payload(layer))["story_layer"]
        self.assertNotIn("seg_gone", {entry["scene_id"] for entry in result["story_scene_plan"]})


class SuggestionProducerTests(AffectFixture):
    def test_no_evidence_calls_nothing_and_returns_empty_suggestions(self):
        self.install_record(self.evidence_record())
        runner = FakeRunner()
        result = story_plan.build_affect_suggestions(self.payload(act_id="act_2"), runner=runner)
        self.assertFalse(result["called"])
        self.assertEqual(runner.calls, [])
        self.assertEqual([entry["affect_suggestion"] for entry in result["entries"]], [""])
        self.assertEqual(result["entries"][0]["affect_analysis_id"], "")
        self.assertIn("No valid observed audio affect evidence", result["reason"])

    def test_suggestions_use_the_separate_schema_and_never_touch_accepted_mood(self):
        record = self.install_record(self.evidence_record())
        layer = copy.deepcopy(STORY_LAYER)
        layer["story_acts"] = [{"id": "act_1", "chapter_id": "ch_1", "title": "Wait", "summary": "Mara waits.",
                                "cast_ids": [], "scene_ids": ["seg_one", "seg_two"]}]
        before = self.read_session_bytes()
        runner = FakeRunner({"Story Mode Affect Suggestion": {"suggestions": [
            {"scene": 1, "suggestion": "brittle restraint"},
            {"scene": 2, "suggestion": "ignored: no evidence"},
        ]}})
        result = story_plan.build_affect_suggestions(self.payload(layer=layer, act_id="act_1"), runner=runner)
        self.assertEqual(before, self.read_session_bytes(), "the producer writes nothing")
        self.assertTrue(result["called"])
        self.assertEqual(len(runner.calls), 1)
        call = runner.calls[0]
        self.assertEqual(call["label"], "Story Mode Affect Suggestion")
        self.assertIs(call["kwargs"]["json_schema"], prompts.AFFECT_SUGGESTION_SCHEMA)
        self.assertIn("Observed audio affect", call["instruction"])
        self.assertEqual(list(prompts.AFFECT_SUGGESTION_SCHEMA["properties"]), ["suggestions"])
        self.assertNotEqual(prompts.AFFECT_SUGGESTION_SCHEMA, prompts.STORY_SCENE_PLAN_SCHEMA)
        entries = {entry["scene_id"]: entry for entry in result["entries"]}
        self.assertEqual(entries["seg_one"]["affect_suggestion"], "brittle restraint")
        self.assertEqual(entries["seg_one"]["affect_analysis_id"], record["analysis_id"])
        self.assertEqual(entries["seg_two"]["affect_suggestion"], "", "no evidence means no suggestion")
        self.assertEqual(entries["seg_two"]["affect_analysis_id"], "")
        for entry in result["entries"]:
            self.assertEqual(set(entry), {"scene_id", "affect_suggestion", "affect_analysis_id"})

    def test_suggestion_prompt_uses_the_interpretation_contract(self):
        self.install_record(self.evidence_record())
        runner = FakeRunner({"Story Mode Affect Suggestion": {"suggestions": []}})
        story_plan.build_affect_suggestions(self.payload(act_id="act_1"), runner=runner)
        self.assertIn(affect_guidance.AFFECT_INTERPRETATION_CONTRACT, runner.calls[0]["instruction"])

    def test_an_empty_or_failed_suggestion_reply_stays_empty(self):
        self.install_record(self.evidence_record())
        empty = story_plan.build_affect_suggestions(
            self.payload(act_id="act_1"),
            runner=FakeRunner({"Story Mode Affect Suggestion": {"suggestions": [{"scene": 1, "suggestion": ""}]}}),
        )
        self.assertEqual(empty["entries"][0]["affect_suggestion"], "")
        self.assertEqual(empty["entries"][0]["affect_analysis_id"], "")
        failed = story_plan.build_affect_suggestions(
            self.payload(act_id="act_1"), runner=FakeRunner(raises=RuntimeError("LLM down")),
        )
        self.assertEqual([entry["affect_suggestion"] for entry in failed["entries"]], [""],
                         "a failed suggestion step leaves every suggestion empty")

    def test_the_act_is_required_and_must_exist(self):
        self.install_record(self.evidence_record())
        with self.assertRaises(ValueError):
            story_plan.build_affect_suggestions(self.payload(), runner=FakeRunner())
        with self.assertRaises(ValueError):
            story_plan.build_affect_suggestions(self.payload(act_id="nope"), runner=FakeRunner())


class AffectContractTests(AffectFixture):
    def test_contract_teaches_reasoning_and_boundaries(self):
        contract = affect_guidance.AFFECT_INTERPRETATION_CONTRACT
        self.assertEqual(affect_guidance.AFFECT_INTERPRETATION_VERSION, "affect-interpretation-v1")
        normalized = " ".join(contract.split())
        for phrase in (
            "Valence is a modeled unpleasant-to-pleasant dimension, not happiness",
            "Out-of-range values are abstentions, not values to clamp",
            "Prefer changes over time",
            "OBSERVATION (what changed and when)",
            "does not mean the story should become happier",
            "never substitute",
        ):
            self.assertIn(phrase, normalized)

    def test_structure_prompt_starts_with_the_contract(self):
        prompt = song_structure_prompts.song_structure_instruction(
            song_map_text="0:00-0:04 Verse: line",
            timeline_evidence="Scene 1: intensity rises",
            lyric_guidance="lyrics guide mood only",
        )
        self.assertTrue(prompt.startswith(affect_guidance.AFFECT_INTERPRETATION_CONTRACT))
        self.assertIn("Return 1-6 contiguous sections", prompt)
        self.assertIn("never invent timestamps", prompt)


class MusicalBriefTests(AffectFixture):
    BOOK = "Title: T\nPremise: P\n\nChapter 1: Night\nSetting: Street\n\nBrandon walks."

    def test_track_brief_uses_thirds_without_requiring_approved_lyrics(self):
        record = self.install_record(self.evidence_record())
        before = self.read_session_bytes()
        result = audio_affect_lyrics.build_musical_brief(self.project)
        self.assertTrue(result["available"])
        self.assertEqual([section["label"] for section in result["sections"]], ["Opening", "Middle", "Ending"])
        self.assertIn("Track overview", result["brief_text"])
        self.assertIn("Opening 0:", result["brief_text"])
        self.assertIn("Middle 0:", result["brief_text"])
        self.assertIn("Ending 0:", result["brief_text"])
        self.assertIn("Arc reading:", result["brief_text"])
        self.assertIn("Creative options (not rules)", result["brief_text"])
        self.assertTrue(result["notable_moments"])
        self.assertTrue(result["creative_implications"])
        self.assertIn("valence", result["track_summary"])
        self.assertIn("arousal", result["track_summary"])
        self.assertIn("intensity", result["track_summary"])
        self.assertTrue(any("native 1–9 scale" in moment["text"] for moment in result["notable_moments"]))
        self.assertIn("context coverage", result["brief_text"])
        self.assertEqual(result["brief_text"].count("Observed audio affect (estimated, non-binding)"), 0)
        self.assertEqual(result["brief_text"].count("Model estimates only"), 1)
        self.assertEqual(result["analysis_id"], record["analysis_id"])
        self.assertEqual(result["structure"]["source"], "fallback_time_thirds")
        self.assertFalse(result["lyric_approval"]["approved"])
        self.assertEqual(self.read_session_bytes(), before)

    def test_track_brief_opt_out_stays_empty(self):
        self.install_record(self.evidence_record())
        aa.save_preferences(self.project, {"use_affect_in_story_build": False})
        result = audio_affect_lyrics.build_musical_brief(self.project)
        self.assertFalse(result["available"])
        self.assertEqual(result["prompt_text"], "")
        self.assertEqual(result["brief_text"], "")

    def test_draft_story_includes_the_brief_only_when_enabled(self):
        record = self.install_record(self.evidence_record())
        runner = FakeRunner({"Story Mode Book": self.BOOK, "Story Mode Cast Check": {"characters": []}})
        with patch.object(story_book, "_run", runner):
            result = story_book.draft_story_book(self.payload())
        prompt = next(call["instruction"] for call in runner.calls if call["label"] == "Story Mode Book")
        self.assertTrue(prompt.startswith(affect_guidance.AFFECT_INTERPRETATION_CONTRACT))
        self.assertIn("Observed musical brief", prompt)
        self.assertIn("Opening 0:", prompt)
        self.assertIn("tone and pacing only", prompt)
        self.assertEqual(result["affect_analysis_id"], record["analysis_id"])
        self.assertTrue(result["affect_brief"]["available"])

        aa.save_preferences(self.project, {"use_affect_in_story_build": False})
        disabled = FakeRunner({"Story Mode Book": self.BOOK, "Story Mode Cast Check": {"characters": []}})
        with patch.object(story_book, "_run", disabled):
            story_book.draft_story_book(self.payload())
        disabled_prompt = next(call["instruction"] for call in disabled.calls if call["label"] == "Story Mode Book")
        self.assertNotIn("Observed musical brief", disabled_prompt)
        self.assertNotIn(affect_guidance.AFFECT_INTERPRETATION_CONTRACT, disabled_prompt)


class SongStructureTests(AffectFixture):
    SECTIONS = {"sections": [
        {"label": "Verse", "first_scene": 1, "last_scene": 1, "rationale": "Restrained setup"},
        {"label": "Chorus lift", "first_scene": 2, "last_scene": 2, "rationale": "Intensity and activity rise"},
    ]}

    def test_inferred_partition_preserves_exact_scene_times(self):
        runner = FakeRunner({"Story Mode Song Structure": self.SECTIONS})
        result = song_structure.infer_song_structure(
            self.payload(), SCENES, "0:00-0:04 Verse 1: line one / line two",
            lyric_guidance="lyrics guide mood only", runner=runner,
        )
        self.assertEqual(result["source"], "llm_inferred")
        self.assertEqual(result["sections"][0]["start_us"], 0)
        self.assertEqual(result["sections"][0]["end_us"], 2_000_000)
        self.assertEqual(result["sections"][1]["start_us"], 2_000_000)
        self.assertEqual(result["sections"][1]["end_us"], 4_000_000)
        self.assertEqual(result["sections"][1]["label"], "Chorus lift")

    def test_invalid_partition_falls_back_without_changing_boundaries(self):
        runner = FakeRunner({"Story Mode Song Structure": {"sections": [
            {"label": "Bad", "first_scene": 2, "last_scene": 2, "rationale": "Does not start at 1"},
        ]}})
        result = song_structure.infer_song_structure(
            self.payload(), SCENES, "map", lyric_guidance="x", runner=runner,
        )
        self.assertEqual(result["source"], "fallback_time_thirds")
        self.assertEqual(result["sections"], [])
        self.assertIn("contiguous", result["reason"])

    def test_draft_story_uses_inferred_section_labels(self):
        self.install_record(self.evidence_record())
        runner = FakeRunner({
            "Story Mode Song Structure": self.SECTIONS,
            "Story Mode Book": MusicalBriefTests.BOOK,
            "Story Mode Cast Check": {"characters": []},
        })
        with patch.object(song_structure, "_run", runner), patch.object(story_book, "_run", runner):
            result = story_book.draft_story_book(self.payload())
        prompt = next(call["instruction"] for call in runner.calls if call["label"] == "Story Mode Book")
        self.assertIn("Verse 0:00.0–0:02.0", prompt)
        self.assertIn("Chorus lift 0:02.0–0:04.0", prompt)
        self.assertNotIn("Opening 0:", prompt)
        self.assertNotIn("Middle 0:", prompt)
        self.assertNotIn("Ending 0:", prompt)
        self.assertEqual(result["affect_brief"]["structure"]["source"], "llm_inferred")
        self.assertEqual([call["label"] for call in runner.calls[:2]],
                         ["Story Mode Song Structure", "Story Mode Book"])


if __name__ == "__main__":
    unittest.main()
