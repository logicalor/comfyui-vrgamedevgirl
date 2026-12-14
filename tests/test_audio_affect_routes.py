"""Audio Affect backend route tests: state, preferences, analyze jobs, scenes, cancel.

Synthetic projects and WAVs only. Direct operation helpers are used for deterministic tests; the
worker CLI is exercised once as a real subprocess. No real project, Torch or ComfyUI is touched.
"""

import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from builder import audio_affect as aa  # noqa: E402
from builder import audio_affect_routes as routes  # noqa: E402
from builder import timing_stems  # noqa: E402
from builder.audio_affect_providers import signal as signal_provider  # noqa: E402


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


class RouteFixture(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.project = os.path.join(self._tmp.name, "project")
        self._provider_env = {
            key: os.environ.get(key)
            for key in (
                "VRGDG_AUDIO_AFFECT_MUSIC2EMO_MANIFEST",
                "VRGDG_AUDIO_AFFECT_MUSIC2EMO_ROOT",
                "VRGDG_AUDIO_AFFECT_ESSENTIA_MANIFEST",
                "VRGDG_AUDIO_AFFECT_ESSENTIA_ROOT",
            )
        }
        for key in self._provider_env:
            os.environ[key] = os.path.join(self._tmp.name, "absent", key.lower())
        self.addCleanup(self._restore_provider_env)
        os.makedirs(os.path.join(self.project, "project_audio"), exist_ok=True)
        self.main_audio = write_wav(os.path.join(self.project, "project_audio", "project_audio.wav"))
        self.segments = [
            {"id": "seg_one", "start": 0.0, "end": 2.0, "label": "SCENE 1"},
            {"id": "seg_two", "start": 2.0, "end": 4.0, "label": "SCENE 2"},
        ]
        self.write_session()

    def _restore_provider_env(self):
        for key, value in self._provider_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    def write_session(self, audio_path=None, revision=7, segments=None, extra=None):
        data = {
            "audio_path": audio_path or self.main_audio,
            "builder_save_revision": revision,
            "revision": revision,
            "segments": self.segments if segments is None else segments,
        }
        if extra:
            data.update(extra)
        with open(os.path.join(self.project, "vrgdg_builder_session.json"), "w", encoding="utf-8") as handle:
            json.dump(data, handle)

    def payload(self, **overrides):
        data = {"project_folder": self.project, "main_audio_sha256": sha256_file(self.main_audio)}
        data.update(overrides)
        return data

    def fake_worker(self, project, analysis_id, include_vocal, preferences, source, *, run_id=""):
        output = aa.analyze_project_audio(project, include_vocal=include_vocal, preferences=preferences, write=True)
        main = output["main"]["record"]
        vocal = output["vocal"].get("record")
        self.assertEqual(main["analysis_id"], analysis_id)
        return aa.write_job_record(
            project,
            analysis_id=analysis_id,
            run_id=run_id,
            status="complete",
            provider=main["provider"],
            source_hashes={"main_audio_sha256": source["content_sha256"]},
            pid=os.getpid(),
            process_group_id=os.getpgid(0),
            process_start_time=aa._process_start_time(os.getpid()),
            started_at=aa._utc_now(),
            finished_at=aa._utc_now(),
            result={
                "main_analysis_id": main["analysis_id"],
                "vocal_analysis_id": (vocal or {}).get("analysis_id"),
                "vocal_reason": str(output["vocal"].get("reason") or ""),
            },
        )

    def dummy_process(self):
        process = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            start_new_session=True,
        )

        def cleanup():
            if process.poll() is None:
                process.kill()
                process.wait(timeout=5)

        self.addCleanup(cleanup)
        return process

    def write_job(self, analysis_id="main_" + "a" * 64, **overrides):
        identity = aa.process_identity(os.getpid())
        values = {
            "status": "running",
            "provider": {"id": "local_signal"},
            "source_hashes": {"main_audio_sha256": sha256_file(self.main_audio)},
            "pid": identity["pid"],
            "process_group_id": identity["process_group_id"],
            "process_start_time": identity["process_start_time"],
            "started_at": aa._utc_now(),
        }
        values.update(overrides)
        return aa.write_job_record(self.project, analysis_id=analysis_id, **values)


class StateAndPreferencesTests(RouteFixture):
    def test_defaults_revisions_and_provider_catalog(self):
        state = routes.state_operation({"project_folder": self.project})
        self.assertEqual(state["preferences"]["preferences_revision"], 0)
        self.assertFalse(state["preferences"]["use_affect_in_story_build"])
        catalog = {entry["id"]: entry for entry in state["providers"]}
        self.assertTrue(catalog["local_signal"]["available"])
        self.assertFalse(catalog["music2emo"]["available"])
        self.assertFalse(catalog["essentia"]["available"])

        first = routes.preferences_operation({"project_folder": self.project, "include_vocal": True})
        self.assertEqual(first["preferences"]["preferences_revision"], 1)
        second = routes.preferences_operation({"project_folder": self.project, "use_affect_in_story_build": True})
        self.assertEqual(second["preferences"]["preferences_revision"], 2)
        self.assertTrue(second["preferences"]["use_affect_in_story_build"])

    def test_model_provider_is_listed_but_never_silently_run(self):
        result = routes.preferences_operation({"project_folder": self.project, "provider_id": "music2emo"})
        self.assertEqual(result["preferences"]["provider_id"], "music2emo")
        with self.assertRaises(aa.AudioAffectError) as caught:
            routes.analyze_operation(self.payload(), queue_check=lambda: {"active": False})
        self.assertEqual(caught.exception.code, "PROVIDER_UNAVAILABLE")
        self.assertIn("manifest", caught.exception.message.lower())
        self.assertFalse(caught.exception.details.get("artifacts_valid"))
        self.assertEqual(routes._read_job_records(self.project), [])

    def test_unknown_provider_is_rejected(self):
        with self.assertRaises(aa.AudioAffectError) as caught:
            routes.preferences_operation({"project_folder": self.project, "provider_id": "bogus"})
        self.assertEqual(caught.exception.code, "UNSUPPORTED_PROVIDER")

    def test_state_history_source_freshness_and_jobs(self):
        aa.analyze_project_audio(self.project, include_vocal=False, write=True)
        self.write_job(status="complete", finished_at=aa._utc_now())
        state = routes.state_operation({"project_folder": self.project})
        self.assertIsNotNone(state["current"]["main_analysis_id"])
        self.assertTrue(state["source_fresh"])
        self.assertEqual(len(state["history"]), 1)
        self.assertEqual(len(state["jobs"]), 1)
        self.assertEqual(state["jobs"][0]["status"], "complete")
        write_wav(self.main_audio, 4.0, amplitude=0.7)
        self.assertFalse(routes.state_operation({"project_folder": self.project})["source_fresh"])

    def test_invalid_project_paths(self):
        file_path = os.path.join(self._tmp.name, "not_a_folder")
        with open(file_path, "w", encoding="utf-8") as handle:
            handle.write("x")
        with self.assertRaises(aa.AudioAffectError) as caught:
            routes.state_operation({"project_folder": file_path})
        self.assertEqual(caught.exception.code, "PROJECT_MISSING")

        project = os.path.join(self._tmp.name, "symlink_project")
        outside = os.path.join(self._tmp.name, "outside_affect")
        os.makedirs(project)
        os.makedirs(outside)
        os.symlink(outside, os.path.join(project, "project_audio"))
        with self.assertRaises(aa.AudioAffectError) as caught:
            routes.state_operation({"project_folder": project})
        self.assertEqual(caught.exception.code, "PROJECT_UNSAFE")

    def test_error_payload_contract(self):
        body, status = routes._error_payload(aa.AudioAffectError("SOURCE_CHANGED", "changed"))
        self.assertEqual(body["code"], "SOURCE_CHANGED")
        self.assertEqual(status, 409)
        body, status = routes._error_payload(ValueError("bad"))
        self.assertEqual(body["code"], "INVALID_REQUEST")
        self.assertEqual(status, 400)


class AnalyzeTests(RouteFixture):
    def test_analyze_success_sets_job_and_current_without_session_writes(self):
        with open(os.path.join(self.project, "vrgdg_builder_session.json"), "rb") as handle:
            before_session = handle.read()
        result = routes.analyze_operation(
            self.payload(),
            spawner=self.fake_worker,
            queue_check=lambda: {"active": False},
        )
        self.assertEqual(result["job"]["status"], "complete")
        self.assertEqual(aa.load_current(self.project)["main_analysis_id"], result["analysis_id"])
        with open(os.path.join(self.project, "vrgdg_builder_session.json"), "rb") as handle:
            self.assertEqual(handle.read(), before_session)
        self.assertTrue(os.path.isfile(aa.analysis_path(self.project, result["analysis_id"])))

    def test_available_model_uses_matching_job_and_worker_identity(self):
        routes.preferences_operation({"project_folder": self.project, "provider_id": "music2emo"})
        descriptor = {
            "id": "music2emo",
            "version": "1.0",
            "code_revision": "a" * 40,
            "artifact_sha256": "b" * 64,
            "label_taxonomy_sha256": "c" * 64,
            "execution": "cpu",
            "dimensional_label_scope": "static-model-estimate",
            "window_us": 30_000_000,
            "hop_us": 5_000_000,
            "min_support_us": 5_000_000,
            "input_sample_rate": 24_000,
        }
        adapter = Mock()
        adapter.run_context_analysis.return_value = {
            "provider": descriptor,
            "context_windows": [{
                "start_us": 0,
                "end_us": 30_000_000,
                "support_start_us": 0,
                "support_end_us": 4_000_000,
                "pad_us": 26_000_000,
                "context": {"valence_native": 5.5, "arousal_native": 6.5, "mood_scores": {"happy": 0.7}},
                "coverage": {"valid_model_frames": 1},
            }],
            "warnings": [],
            "errors": [],
        }
        with patch.object(aa.provider_registry, "catalog_entry", return_value={"available": True}), \
                patch.object(aa.provider_registry, "model_module", return_value=adapter), \
                patch.object(aa.provider_registry, "descriptor", return_value=descriptor):
            result = routes.analyze_operation(
                self.payload(),
                spawner=self.fake_worker,
                queue_check=lambda: {"active": False},
            )
        self.assertEqual(result["job"]["status"], "complete")
        self.assertEqual(result["job"]["provider"]["id"], "music2emo")
        record = aa.load_analysis_record(self.project, result["analysis_id"])
        self.assertEqual(record["provider"]["id"], "music2emo")
        self.assertEqual(record["context_windows"][0]["context"]["valence_native"], 5.5)
        adapter.run_context_analysis.assert_called_once()

    def test_analyze_rejects_stale_source_hash(self):
        with self.assertRaises(aa.AudioAffectError) as caught:
            routes.analyze_operation(
                self.payload(main_audio_sha256="0" * 64),
                queue_check=lambda: {"active": False},
            )
        self.assertEqual(caught.exception.code, "SOURCE_CHANGED")
        self.assertEqual(routes._read_job_records(self.project), [])

    def test_analyze_requires_source_hash(self):
        payload = {"project_folder": self.project}
        with self.assertRaises(aa.AudioAffectError) as caught:
            routes.analyze_operation(payload, queue_check=lambda: {"active": False})
        self.assertEqual(caught.exception.code, "INVALID_REQUEST")

    def test_queue_active_refuses_before_starting(self):
        with self.assertRaises(aa.AudioAffectError) as caught:
            routes.analyze_operation(
                self.payload(),
                spawner=self.fake_worker,
                queue_check=lambda: {"active": True, "reasons": ["Test render active"]},
            )
        self.assertEqual(caught.exception.code, "QUEUE_BUSY")
        self.assertIn("render queue", caught.exception.message.lower())
        self.assertEqual(routes._read_job_records(self.project), [])

    def test_active_job_refuses_another_analyze(self):
        self.write_job()
        with self.assertRaises(aa.AudioAffectError) as caught:
            routes.analyze_operation(
                self.payload(),
                spawner=self.fake_worker,
                queue_check=lambda: {"active": False},
            )
        self.assertEqual(caught.exception.code, "JOB_ACTIVE")

    def test_worker_start_failure_is_actionable(self):
        def boom(*_args, **_kwargs):
            raise RuntimeError("exec failed")

        with self.assertRaises(aa.AudioAffectError) as caught:
            routes.analyze_operation(
                self.payload(),
                spawner=boom,
                queue_check=lambda: {"active": False},
            )
        self.assertEqual(caught.exception.code, "JOB_START_FAILED")
        self.assertIn("exec failed", caught.exception.message)

    def test_missing_vocal_stem_degrades_main_only(self):
        stem_dir = os.path.join(self.project, "project_audio", "timing_stems")
        stem_path = write_wav(os.path.join(stem_dir, "lead.wav"))
        timing_stems._save_manifest(
            self.project,
            {
                "version": 1,
                "approval": None,
                "stems": [
                    {
                        "id": "lead",
                        "role": "lead_vocal",
                        "label": "Lead",
                        "file_path": stem_path,
                        "source_hash": sha256_file(stem_path),
                    }
                ],
            },
        )
        os.unlink(stem_path)
        result = routes.analyze_operation(
            self.payload(include_vocal=True),
            spawner=self.fake_worker,
            queue_check=lambda: {"active": False},
        )
        self.assertIsNone(aa.load_current(self.project)["vocal_analysis_id"])
        self.assertIn("missing", result["job"]["result"]["vocal_reason"].lower())


class ScenesTests(RouteFixture):
    def test_opt_out_returns_no_evidence_and_state_stays_available(self):
        aa.analyze_project_audio(self.project, include_vocal=False, write=True)
        result = routes.scenes_operation({"project_folder": self.project})
        self.assertFalse(result["enabled"])
        self.assertEqual(result["scenes"], [])
        state = routes.state_operation({"project_folder": self.project})
        self.assertIsNotNone(state["current"]["main_analysis_id"])

    def test_enabled_reaggregates_without_inference(self):
        aa.analyze_project_audio(self.project, include_vocal=False, write=True)
        routes.preferences_operation({"project_folder": self.project, "use_affect_in_story_build": True})
        with patch.object(signal_provider, "analyze_signal", side_effect=AssertionError("provider rerun")):
            result = routes.scenes_operation({"project_folder": self.project})
        self.assertTrue(result["enabled"])
        self.assertEqual([scene["scene_id"] for scene in result["scenes"]], ["seg_one", "seg_two"])
        self.assertEqual(result["scene_revision"], 7)

    def test_enabled_without_current_analysis_returns_empty_reason(self):
        routes.preferences_operation({"project_folder": self.project, "use_affect_in_story_build": True})
        result = routes.scenes_operation({"project_folder": self.project})
        self.assertTrue(result["enabled"])
        self.assertEqual(result["scenes"], [])
        self.assertIn("current", result["reason"].lower())


class CancelTests(RouteFixture):
    def _job_for_process(self, process, *, start_offset=0):
        identity = aa.process_identity(process.pid)
        return aa.write_job_record(
            self.project,
            analysis_id="main_" + "b" * 64,
            status="running",
            provider={"id": "local_signal"},
            source_hashes={"main_audio_sha256": sha256_file(self.main_audio)},
            pid=process.pid,
            process_group_id=identity["process_group_id"],
            process_start_time=(identity["process_start_time"] or 0) + start_offset,
            started_at=aa._utc_now(),
        )

    def test_cancel_verified_process_group(self):
        process = self.dummy_process()
        self._job_for_process(process)
        result = routes.cancel_operation({"project_folder": self.project, "analysis_id": "main_" + "b" * 64})
        self.assertEqual(result["status"], "cancelled")
        self.assertTrue(result["signalled"])
        self.assertEqual(process.wait(timeout=5), -15)
        self.assertEqual(
            aa.read_job_record(self.project, "main_" + "b" * 64)["status"],
            "cancelled",
        )

    def test_pid_reuse_start_mismatch_is_not_signalled(self):
        process = self.dummy_process()
        job = self._job_for_process(process, start_offset=1)
        direct = routes._cancel_process(job)
        self.assertEqual(direct, "orphaned")
        self.assertIsNone(process.poll())
        result = routes.cancel_operation({"project_folder": self.project, "analysis_id": "main_" + "b" * 64})
        self.assertEqual(result["status"], "orphaned")
        self.assertFalse(result["signalled"])
        self.assertEqual(aa.read_job_record(self.project, "main_" + "b" * 64)["status"], "orphaned")
        self.assertIsNone(process.poll())

    def test_dead_process_is_marked_orphaned(self):
        process = self.dummy_process()
        identity = aa.process_identity(process.pid)
        process.terminate()
        process.wait(timeout=5)
        aa.write_job_record(
            self.project,
            analysis_id="main_" + "c" * 64,
            status="running",
            provider={"id": "local_signal"},
            source_hashes={"main_audio_sha256": sha256_file(self.main_audio)},
            pid=process.pid,
            process_group_id=identity["process_group_id"],
            process_start_time=identity["process_start_time"],
            started_at=aa._utc_now(),
        )
        result = routes.cancel_operation({"project_folder": self.project, "analysis_id": "main_" + "c" * 64})
        self.assertEqual(result["status"], "orphaned")
        self.assertFalse(result["signalled"])
        self.assertEqual(aa.read_job_record(self.project, "main_" + "c" * 64)["status"], "orphaned")

    def test_cancel_never_signals_the_server_own_process_group(self):
        job = self.write_job()
        self.assertEqual(routes._cancel_process(job), "orphaned")
        result = routes.cancel_operation({"project_folder": self.project, "analysis_id": job["analysis_id"]})
        self.assertEqual(result["status"], "orphaned")
        self.assertFalse(result["signalled"])

    def test_missing_job_is_reported(self):
        with self.assertRaises(aa.AudioAffectError) as caught:
            routes.cancel_operation({"project_folder": self.project, "analysis_id": "main_" + "d" * 64})
        self.assertEqual(caught.exception.code, "JOB_NOT_FOUND")


class RegistrationAndWorkerTests(RouteFixture):
    def test_registration_is_idempotent_and_has_eight_routes(self):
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
                self.routes = FakeRoutes()

        server = FakeServer()
        routes.register_audio_affect_routes(server)
        routes.register_audio_affect_routes(server)
        self.assertEqual(
            server.routes.calls,
            [
                ("GET", routes.ROUTE_PREFIX + "/state"),
                ("POST", routes.ROUTE_PREFIX + "/preferences"),
                ("POST", routes.ROUTE_PREFIX + "/analyze"),
                ("GET", routes.ROUTE_PREFIX + "/scenes"),
                ("GET", routes.ROUTE_PREFIX + "/lyric_alignment"),
                ("POST", routes.ROUTE_PREFIX + "/suggest"),
                ("POST", routes.ROUTE_PREFIX + "/apply"),
                ("POST", routes.ROUTE_PREFIX + "/cancel"),
            ],
        )

    def test_worker_cli_runs_real_subprocess_and_finishes_job(self):
        preferences = aa.load_preferences(self.project)
        analysis_id = routes._analysis_id(self.project, preferences, sha256_file(self.main_audio))
        run_id = aa.new_run_id()
        # Mimic the parent: the running record carries the run id before the worker starts.
        aa.write_job_record(
            self.project, analysis_id=analysis_id, status="running", run_id=run_id,
            started_at=aa._utc_now(),
        )
        command = [
            sys.executable,
            "-m",
            "builder.audio_affect_worker",
            "--project",
            self.project,
            "--analysis-id",
            analysis_id,
            "--run-id",
            run_id,
            "--include-vocal",
            "0",
            "--provider-id",
            preferences["provider_id"],
            "--preferences-revision",
            str(preferences["preferences_revision"]),
            "--use-affect-in-story-build",
            "0",
            "--signal-version",
            preferences["signal_version"],
        ]
        result = subprocess.run(command, cwd=str(ROOT), capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        job = aa.read_job_record(self.project, analysis_id)
        self.assertEqual(job["status"], "complete")
        self.assertEqual(job["run_id"], run_id, "the parent's run id survives the worker's finish")
        self.assertEqual(aa.load_current(self.project)["main_analysis_id"], analysis_id)
        self.assertTrue(os.path.isfile(aa.analysis_path(self.project, analysis_id)))


if __name__ == "__main__":
    unittest.main()


STORY_LAYER = {
    "story_flow_version": 2,
    "story_book": {"title": "T", "chapters": [
        {"id": "ch_1", "title": "Home", "setting_id": "setting_home", "paragraphs": ["Mara waits."]},
    ]},
    "story_settings": [{"id": "setting_home", "name": "Home", "look": ""}],
    "story_acts": [
        {"id": "act_1", "chapter_id": "ch_1", "title": "Wait", "summary": "Mara waits.", "cast_ids": [],
         "scene_ids": ["seg_one", "seg_two"]},
    ],
    "story_scene_plan": [
        {"scene_id": "seg_one", "act_id": "act_1", "mood": "calm", "mood_source": "story",
         "affect_suggestion": "brittle restraint", "affect_analysis_id": "main_" + "a" * 64},
        {"scene_id": "seg_two", "act_id": "act_1", "mood": "calm", "mood_source": "story",
         "affect_suggestion": "", "affect_analysis_id": ""},
    ],
}


class SuggestAndApplyTests(RouteFixture):
    def setUp(self):
        super().setUp()
        self.write_session(extra={"builder_story_layer": json.loads(json.dumps(STORY_LAYER))})
        aa.save_preferences(self.project, {"use_affect_in_story_build": True})

    def session_data(self):
        with open(os.path.join(self.project, "vrgdg_builder_session.json"), "r", encoding="utf-8") as handle:
            return json.load(handle)

    def fake_persist(self, folder, session, change=None):
        """Stands in for agent_api.mutations._persist_session: both counters advance and the file is written."""
        session["revision"] = max(int(session.get("revision") or 0), int(session.get("builder_save_revision") or 0)) + 1
        session["builder_save_revision"] = int(session["revision"]) + 1
        with open(os.path.join(folder, "vrgdg_builder_session.json"), "w", encoding="utf-8") as handle:
            json.dump(session, handle)
        return {"session": session, "revision": session["revision"], "change": change}

    def fake_runner(self, reply):
        calls = []

        def runner(payload, instruction, *, label, **kwargs):
            calls.append({"label": label, "instruction": instruction, "kwargs": kwargs, "payload": payload})
            return (reply if isinstance(reply, str) else json.dumps(reply)), {"runner": "fake", "used_model": "m"}

        runner.calls = calls
        return runner

    def test_suggest_is_disabled_until_the_project_opts_in(self):
        aa.save_preferences(self.project, {"use_affect_in_story_build": False})
        with self.assertRaises(aa.AudioAffectError) as caught:
            routes.suggest_operation(self.payload(act_id="act_1"), runner=self.fake_runner({"suggestions": []}))
        self.assertEqual(caught.exception.code, "AFFECT_DISABLED")

    def test_suggest_returns_only_suggestion_fields_and_never_writes_the_session(self):
        before = open(os.path.join(self.project, "vrgdg_builder_session.json"), "rb").read()
        runner = self.fake_runner({"suggestions": []})
        seen = {}

        def suggestion_builder(request, runner=None):
            seen["request"] = request
            seen["runner"] = runner
            return {
                "entries": [
                    {"scene_id": "seg_one", "affect_suggestion": "brittle restraint",
                     "affect_analysis_id": "main_" + "a" * 64},
                    {"scene_id": "seg_two", "affect_suggestion": "", "affect_analysis_id": ""},
                ],
                "suggestions": [{"scene": 1, "suggestion": "brittle restraint"}],
                "scene_affect": {"seg_one": "Observed audio affect (estimated, non-binding): ..."},
                "called": True, "reason": "", "runner": "fake", "used_model": "m",
            }

        result = routes.suggest_operation(self.payload(act_id="act_1"), runner=runner,
                                          suggestion_builder=suggestion_builder)
        after = open(os.path.join(self.project, "vrgdg_builder_session.json"), "rb").read()
        self.assertEqual(before, after, "suggest never writes the session")
        self.assertTrue(result["called"])
        self.assertEqual(seen["request"]["act_id"], "act_1")
        self.assertEqual(seen["request"]["project_folder"], self.project)
        self.assertIs(seen["runner"], runner, "the injected runner reaches the producer")
        self.assertEqual([entry["scene_id"] for entry in result["entries"]], ["seg_one", "seg_two"])
        self.assertEqual(result["entries"][0]["affect_suggestion"], "brittle restraint")
        self.assertEqual(result["entries"][1]["affect_suggestion"], "")
        for entry in result["entries"]:
            self.assertEqual(set(entry), {"scene_id", "affect_suggestion", "affect_analysis_id"})
        self.assertEqual(result["suggestion_schema"], "affect_suggestion_1")

    def test_apply_rejects_a_stale_revision_before_writing(self):
        before = self.session_data()
        with self.assertRaises(aa.AudioAffectError) as caught:
            routes.apply_operation(self.payload(scene_ids=["seg_one"], expected_save_revision=3),
                                   persist=self.fake_persist)
        self.assertEqual(caught.exception.code, "STALE_REVISION")
        self.assertEqual(self.session_data(), before)

    def test_apply_rejects_a_changed_source_before_writing(self):
        before = self.session_data()
        with self.assertRaises(aa.AudioAffectError) as caught:
            routes.apply_operation(self.payload(scene_ids=["seg_one"], expected_save_revision=7,
                                               main_audio_sha256="0" * 64), persist=self.fake_persist)
        self.assertEqual(caught.exception.code, "SOURCE_CHANGED")
        self.assertEqual(self.session_data(), before)

    def test_apply_rejects_missing_scenes_empty_suggestions_and_locks(self):
        with self.assertRaises(aa.AudioAffectError) as missing_scene:
            routes.apply_operation(self.payload(scene_ids=["seg_nope"], expected_save_revision=7),
                                   persist=self.fake_persist)
        self.assertEqual(missing_scene.exception.code, "INVALID_REQUEST")
        with self.assertRaises(aa.AudioAffectError) as empty:
            routes.apply_operation(self.payload(scene_ids=["seg_two"], expected_save_revision=7),
                                   persist=self.fake_persist)
        self.assertEqual(empty.exception.code, "SUGGESTION_MISSING")
        session = self.session_data()
        session["builder_story_layer"]["story_scene_plan"][0]["mood_locked"] = True
        self.write_session(extra={"builder_story_layer": session["builder_story_layer"]})
        with self.assertRaises(aa.AudioAffectError) as locked:
            routes.apply_operation(self.payload(scene_ids=["seg_one"], expected_save_revision=7),
                                   persist=self.fake_persist)
        self.assertEqual(locked.exception.code, "MOOD_LOCKED")

    def test_apply_sets_accepted_affect_fields_and_advances_both_counters(self):
        changes = []

        def persist(folder, session, change=None):
            changes.append(change)
            return self.fake_persist(folder, session, change)

        result = routes.apply_operation(
            self.payload(scene_ids=["seg_one"], expected_save_revision=7), persist=persist,
        )
        self.assertEqual(result["applied_scene_ids"], ["seg_one"])
        self.assertEqual(result["revision"], 8)
        self.assertEqual(result["builder_save_revision"], 9)
        self.assertEqual(changes, [{"kind": "project"}], "an external change is emitted")
        saved = self.session_data()["builder_story_layer"]["story_scene_plan"][0]
        self.assertEqual([saved["mood"], saved["mood_source"], saved["mood_locked"], saved["affect_analysis_id"]],
                         ["brittle restraint", "affect", False, "main_" + "a" * 64])
        self.assertEqual(saved["affect_suggestion"], "brittle restraint", "the accepted suggestion is kept")
        untouched = self.session_data()["builder_story_layer"]["story_scene_plan"][1]
        self.assertEqual([untouched["mood"], untouched["mood_source"]], ["calm", "story"])
        self.assertEqual([entry["scene_id"] for entry in result["story_scene_plan"]], ["seg_one", "seg_two"])
