"""Agent API parity for Slice 3: an existing Audio Affect map feeds the same Story Scene Plan evidence.

Needs ComfyUI's ``server`` module and the Agent API's dependencies, like the other ``test_agent_api_*`` suites.
When those are unavailable the module is skipped so the rest of the Story Mode tests still run.
"""

import array
import copy
import hashlib
import importlib
import json
import math
import os
import re
import sys
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT.parent) not in sys.path:
    sys.path.insert(0, str(ROOT.parent))
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))

_pkg = ROOT.name
_IMPORT_ERROR = None
try:
    aa = importlib.import_module(f"{_pkg}.builder.audio_affect")
    story_plan = importlib.import_module(f"{_pkg}.storyboard.story_plan")
    story_mode = importlib.import_module(f"{_pkg}.agent_api.orchestrator.story_mode_orchestrator")
    prompts = importlib.import_module(f"{_pkg}.llm.prompts.story_mode")
    affect_guidance = importlib.import_module(f"{_pkg}.llm.prompts.affect_guidance")
    builder_runner = importlib.import_module(f"{_pkg}.llm.builder_runner")
    from test_agent_api_references_llm import Base  # noqa: E402
except Exception as exc:  # noqa: BLE001 - a host without ComfyUI skips this suite
    _IMPORT_ERROR = exc
    Base = unittest.TestCase


def setUpModule():
    if _IMPORT_ERROR is not None:
        raise unittest.SkipTest(f"Agent API dependencies are unavailable: {_IMPORT_ERROR}")


def write_wav(path, seconds=40.0, rate=8000, amplitude=0.2, frequency=440.0):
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


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def context_window(start, end, valence, arousal):
    return {
        "start_us": int(round(start * 1_000_000)),
        "end_us": int(round(end * 1_000_000)),
        "support_start_us": int(round(start * 1_000_000)),
        "support_end_us": int(round(end * 1_000_000)),
        "context": {"valence_native": valence, "arousal_native": arousal, "mood_scores": {}},
        "coverage": {"valid_model_frames": 1},
    }


def signal_window(start, end, rms):
    return {
        "start_us": int(round(start * 1_000_000)),
        "end_us": int(round(end * 1_000_000)),
        "local": {"rms": rms, "onset_density": 0.0, "attack": 0.0},
        "coverage": {"valid_signal_frames": 1},
    }


class FakePlanLLM:
    def __init__(self):
        self.calls = []

    def __call__(self, payload, instruction, *, label, **kwargs):
        self.calls.append(instruction)
        if label == "Story Mode Acts":
            numbers = [int(number) for number in re.findall(r"^Scene (\d+) \(", instruction, re.M)]
            acts = [{"first_scene": n, "title": f"Act at {n}", "summary": f"Things happen from {n}.", "cast": []}
                    for n in numbers[::5]]
            return json.dumps({"acts": acts}), {"runner": "fake", "used_model": "m"}
        numbers = [int(number) for number in re.findall(r"^Scene (\d+) \(", instruction, re.M)]
        scenes = [{"scene": number, "story_slice": f"Slice {number}.", "spot": "Kitchen", "mood": "tense",
                   "performance": "singing"} for number in numbers]
        return json.dumps({"scenes": scenes}), {"runner": "fake", "used_model": "m"}


class FakeBookLLM:
    def __init__(self):
        self.prompts = []

    def __call__(self, payload, instruction, **kwargs):
        self.prompts.append(instruction)
        if kwargs.get("label") == "Story Mode Song Structure":
            return json.dumps({"sections": [
                {"label": "Verse", "first_scene": 1, "last_scene": 5, "rationale": "Restrained setup"},
                {"label": "Chorus lift", "first_scene": 6, "last_scene": 10, "rationale": "Intensity rises"},
            ]}), {"runner": "fake", "used_model": "m"}
        if kwargs.get("label") == "Story Mode Cast Check":
            return json.dumps({"characters": []}), {"runner": "fake", "used_model": "m"}
        return "Title: T\nPremise: P\n\nChapter 1: Night\nSetting: Street\n\nBrandon walks.", {"runner": "fake", "used_model": "m"}


class AgentParityTests(Base):
    def setUp(self):
        super().setUp()
        # A real WAV, saved as the session's main audio, so record hashes and the consumption freshness
        # gate agree. The previous fixture used fake bytes and a fake hash, which the freshness gate now
        # correctly rejects.
        audio = write_wav(os.path.join(self.temp, "song.wav"), seconds=40.0)
        session = self.read_session()
        session["audio_path"] = audio
        session["builder_save_revision"] = 4
        session["builder_story_layer"] = {
            "story_flow_version": 2,
            "story_book": {"title": "T", "chapters": [
                {"id": "ch_1", "title": "Home", "setting_id": "setting_home",
                 "paragraphs": ["Mara waits.", "Mara leaves."]},
            ]},
            "story_settings": [{"id": "setting_home", "name": "Home", "look": ""}],
            "story_acts": [
                {"id": "act_1", "chapter_id": "ch_1", "title": "Wait", "summary": "Mara waits.",
                 "cast_ids": [], "scene_ids": [f"seg_{i}" for i in range(5)]},
                {"id": "act_2", "chapter_id": "ch_1", "title": "Leave", "summary": "Mara leaves.",
                 "cast_ids": [], "scene_ids": [f"seg_{i}" for i in range(5, 10)]},
            ],
            "story_scene_plan": [
                {"scene_id": f"seg_{i}", "act_id": "act_1" if i < 5 else "act_2", "mood": "calm",
                 "mood_source": "" if i == 0 else "story"}
                for i in range(10)
            ],
        }
        self.write_session(session)
        source = {
            "path": audio,
            "basename": "song.wav",
            "content_sha256": sha256_file(audio),
            "duration_us": 40_000_000,
            "sample_rate": 8000,
            "audio_input": aa.audio_input_identity(audio),
        }
        record = aa.build_main_record(
            source,
            context_windows=[context_window(i, i + 1, 2.0, 2.5) for i in range(20)],
            signal_windows=[signal_window(i, i + 1, 0.1 + i / 100.0) for i in range(20)],
            created_at="2026-01-01T00:00:00Z",
        )
        aa.write_analysis_record(self.folder, record)
        aa.save_current(self.folder, main_analysis_id=record["analysis_id"], vocal_analysis_id=None,
                        preferences_revision=0)
        aa.save_preferences(self.folder, {"use_affect_in_story_build": True})
        self.record = record

    def test_agent_story_scene_plan_gets_the_same_evidence_as_the_browser_path(self):
        llm = FakePlanLLM()
        with patch.object(story_plan, "_run", llm):
            result = story_mode.create_story_scene_plan("Song", {})
        self.assertEqual(len(llm.calls), 2, "one plan call per act")
        first, second = llm.calls
        evidence = aa.scene_affect_evidence(self.folder, [
            {"scene_id": f"seg_{i}", "start": i * 4.0, "end": (i + 1) * 4.0} for i in range(10)
        ])
        observation = evidence["seg_0"]["observation_text"]
        self.assertIn(observation, first, "the Agent path sends the observed evidence")
        self.assertIn(prompts.STORY_AFFECT_EVIDENCE_INSTRUCTION, first)
        self.assertNotIn("Observed audio affect", second, "an act without evidence stays unchanged")
        self.assertNotIn(prompts.STORY_AFFECT_EVIDENCE_INSTRUCTION, second)
        plan = {entry["scene_id"]: entry for entry in result["story_scene_plan"]}
        self.assertEqual([plan["seg_0"]["mood"], plan["seg_0"]["mood_source"]], ["tense", "story"],
                         "the LLM's mood is accepted as the story's, not the classifier's")
        self.assertEqual(result["revision"], 5, "the Agent save advances the server revision")

    def test_the_opt_out_suppresses_evidence_even_when_an_analysis_exists(self):
        aa.save_preferences(self.folder, {"use_affect_in_story_build": False})
        llm = FakePlanLLM()
        with patch.object(story_plan, "_run", llm):
            story_mode.create_story_scene_plan("Song", {})
        self.assertTrue(all("Observed audio affect" not in call for call in llm.calls))

    def test_agent_draft_story_gets_the_musical_brief(self):
        llm = FakeBookLLM()
        with patch.object(builder_runner, "_run_builder_text_llm", llm):
            result = story_mode.create_story_book("Song", {})
        book_prompt = next(prompt for prompt in llm.prompts if "Observed musical brief" in prompt)
        self.assertTrue(book_prompt.startswith(affect_guidance.AFFECT_INTERPRETATION_CONTRACT))
        self.assertIn("Verse", book_prompt)
        self.assertEqual(result["affect_analysis_id"], self.record["analysis_id"])
        self.assertTrue(result["affect_brief"]["available"])
        self.assertEqual(result["affect_brief"]["structure"]["source"], "llm_inferred", result["affect_brief"]["structure"])


if __name__ == "__main__":
    unittest.main()
