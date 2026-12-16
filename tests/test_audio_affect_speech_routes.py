"""Vocal mode routes: read-only state, explicit analysis, and the registration set.

Synthetic project and an injected classifier. No model, no browser, no ComfyUI server: the operations are
called directly, exactly as the existing Audio Affect route tests do.
"""

import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from builder import audio_affect as aa  # noqa: E402
from builder import audio_affect_speech as vm  # noqa: E402
from builder import audio_affect_speech_routes as routes  # noqa: E402
from builder.audio_affect_providers import smad  # noqa: E402


def write_wav(path, seconds=12.0, rate=8000, amplitude=0.2, frequency=440.0):
    import array
    import wave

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


class RouteCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.project = os.path.join(self._tmp.name, "project")
        os.makedirs(os.path.join(self.project, "project_audio"), exist_ok=True)
        self.main_audio = write_wav(os.path.join(self.project, "project_audio", "project_audio.wav"), 12.0)
        with open(os.path.join(self.project, "vrgdg_builder_session.json"), "w", encoding="utf-8") as handle:
            json.dump({
                "audio_path": self.main_audio,
                "builder_save_revision": 2,
                "segments": [
                    {"id": "seg_a", "start": 0.0, "end": 6.0},
                    {"id": "seg_b", "start": 6.0, "end": 12.0},
                ],
            }, handle)
        self._real_provider_descriptor = vm._provider_descriptor
        self._descriptor = patch.object(vm, "_provider_descriptor",
                                        side_effect=lambda: {"id": "smad", "version": "1.0", "test": True})
        self._descriptor.start()
        self.addCleanup(self._descriptor.stop)

    def classifier(self):
        def classify(path, duration_us):
            plan = smad.plan(int(duration_us))
            predictions = []
            for window in plan:
                second = window["start_us"] // 1_000_000
                predictions.append({"probabilities": dict(SUNG if second < 6 else SPOKEN)})
            return {"voice_windows": smad.voice_windows_from_predictions(predictions, plan),
                    "warnings": [], "errors": []}

        return classify

    def analyze(self):
        return routes.analyze_operation({"project_folder": self.project}, classifier=self.classifier())


class RegistrationTests(unittest.TestCase):
    class FakeRoutes:
        def __init__(self):
            self.calls = []

        def _record(self, method, path):
            self.calls.append((method, path))

            def decorator(function):
                return function

            return decorator

        def get(self, path):
            return self._record("GET", path)

        def post(self, path):
            return self._record("POST", path)

    class FakeServer:
        def __init__(self):
            self.routes = RegistrationTests.FakeRoutes()

    def test_route_set_and_idempotence(self):
        server = self.FakeServer()
        routes.register_vocal_mode_routes(server)
        routes.register_vocal_mode_routes(server)
        self.assertEqual(server.routes.calls, [
            ("GET", routes.ROUTE_PREFIX),
            ("POST", routes.ROUTE_PREFIX + "/analyze"),
        ])

    def test_route_paths_stay_under_the_audio_affect_prefix(self):
        self.assertTrue(routes.ROUTE_PREFIX.startswith("/vrgdg/music_builder/audio_affect/"))
        self.assertEqual(routes.ROUTES, ("", "/analyze"))


class StateTests(RouteCase):
    def test_state_reports_an_unavailable_provider_and_no_record(self):
        with patch.dict(os.environ, {"VRGDG_AUDIO_AFFECT_SMAD_MANIFEST": "/nonexistent/smad.manifest.json"}):
            result = routes.state_operation({"project_folder": self.project})
        self.assertFalse(result["available"])
        self.assertFalse(result["provider_available"])
        self.assertTrue(result["provider_reason"].strip())
        self.assertIsNone(result["record_summary"])
        self.assertEqual(result["scenes"], [])
        self.assertEqual(result["provider"]["id"], "smad")

    def test_state_after_analysis_lists_one_entry_per_scene(self):
        self.analyze()
        result = routes.state_operation({"project_folder": self.project})
        self.assertTrue(result["available"])
        self.assertTrue(result["source_fresh"])
        self.assertEqual([entry["scene_id"] for entry in result["scenes"]], ["seg_a", "seg_b"])
        self.assertEqual(result["scenes"][0]["mode"], "sung")
        self.assertEqual(result["scenes"][0]["performance_hint"], "singing")
        self.assertEqual(result["scenes"][1]["performance_hint"], "speaking")
        self.assertTrue(result["scenes"][0]["observation_text"].strip())
        self.assertEqual(result["record_summary"]["window_us"], 4_000_000)

    def test_state_surfaces_cue_provenance_and_precision(self):
        self.analyze()
        result = routes.state_operation({"project_folder": self.project})
        self.assertEqual(result["precision_us"], 4_000_000)
        self.assertTrue(result["limitations"])
        self.assertIn("lyric_source", result)
        self.assertIn("lyric_available", result)
        self.assertIn("lyric_reason", result)
        # No approved timing exists in this fixture, so the basis is stated, never implied per cue.
        self.assertFalse(result["lyric_available"])
        self.assertTrue(all(entry["basis"] == "scene_windows" for entry in result["scenes"]))

    def test_state_requires_a_saved_project(self):
        other = os.path.join(self._tmp.name, "not-a-project")
        os.makedirs(other, exist_ok=True)
        with self.assertRaises(aa.AudioAffectError) as caught:
            routes.state_operation({"project_folder": other})
        self.assertIn(caught.exception.code, ("SESSION_MISSING", "PROJECT_MISSING"))

    def test_record_identity_survives_an_unavailable_scene_view(self):
        self.analyze()
        pointer = vm.load_current(self.project)["analysis_id"]
        write_wav(self.main_audio, 12.0, frequency=880.0)  # the record no longer describes the audio
        result = routes.state_operation({"project_folder": self.project})
        self.assertFalse(result["available"])
        self.assertFalse(result["source_fresh"])
        self.assertEqual(result["analysis_id"], pointer, "the stale record stays inspectable")
        self.assertEqual(result["scenes"], [])
        self.assertIn("has changed", result["reason"])


class AnalyzeTests(RouteCase):
    def test_analyze_returns_the_record_summary_and_scenes(self):
        result = self.analyze()
        self.assertTrue(result["created"])
        self.assertTrue(result["analysis_id"].startswith("speech_"))
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["window_count"], 9)
        self.assertEqual(len(result["scenes"]["scenes"]), 2)

    def test_a_wholly_failed_analyze_is_refused_and_keeps_state(self):
        plan = smad.plan(12_000_000)
        blank = {"voice_windows": smad.voice_windows_from_predictions([None] * len(plan), plan),
                 "warnings": [], "errors": []}
        with self.assertRaises(aa.AudioAffectError) as caught:
            routes.analyze_operation({"project_folder": self.project}, classifier=lambda p, d: blank)
        self.assertEqual(caught.exception.code, "PROVIDER_OUTPUT_INVALID")
        self.assertEqual(vm.list_records(self.project), [])
        self.assertEqual(routes.state_operation({"project_folder": self.project})["analysis_id"], "")

    def test_a_second_analyze_is_a_cache_hit(self):
        first = self.analyze()
        second = self.analyze()
        self.assertFalse(second["created"])
        self.assertEqual(first["analysis_id"], second["analysis_id"])

    def test_malformed_hash_is_refused(self):
        with self.assertRaises(aa.AudioAffectError) as caught:
            routes.analyze_operation({"project_folder": self.project, "main_audio_sha256": "short"})
        self.assertEqual(caught.exception.code, "INVALID_REQUEST")

    def test_stale_hash_is_refused_without_writing(self):
        with self.assertRaises(aa.AudioAffectError) as caught:
            routes.analyze_operation({"project_folder": self.project, "main_audio_sha256": "0" * 64},
                                     classifier=self.classifier())
        self.assertEqual(caught.exception.code, "SOURCE_CHANGED")
        self.assertEqual(vm.list_records(self.project), [])

    def test_unavailable_provider_is_refused(self):
        real = self._real_provider_descriptor
        # Independent of whether this machine happens to have a provider installed.
        with patch.dict(os.environ, {"VRGDG_AUDIO_AFFECT_SMAD_MANIFEST": "/nonexistent/smad.manifest.json"}), \
                patch.object(vm, "_provider_descriptor", real):
            with self.assertRaises(aa.AudioAffectError) as caught:
                routes.analyze_operation({"project_folder": self.project})
        self.assertEqual(caught.exception.code, "PROVIDER_UNAVAILABLE")


class ErrorMappingTests(unittest.TestCase):
    def test_known_codes_have_http_statuses(self):
        self.assertEqual(routes._HTTP_STATUS["PROVIDER_UNAVAILABLE"], 409)
        self.assertEqual(routes._HTTP_STATUS["AUDIO_TOO_SHORT"], 400)
        self.assertEqual(routes._HTTP_STATUS["SOURCE_CHANGED"], 409)
        self.assertEqual(routes._HTTP_STATUS["PROVIDER_OUTPUT_INVALID"], 502)

    def test_error_body_shape(self):
        response = routes._error_response(aa.AudioAffectError("AUDIO_TOO_SHORT", "too short"))
        self.assertEqual(response.status, 400)
        body = json.loads(response.body.decode("utf-8"))
        self.assertFalse(body["ok"])
        self.assertEqual(body["code"], "AUDIO_TOO_SHORT")
        self.assertEqual(body["error"], "too short")


if __name__ == "__main__":
    unittest.main()
