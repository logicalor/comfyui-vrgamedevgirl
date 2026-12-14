"""Hardening regressions for the Audio Affect map.

Covers the independent runtime review findings: stale-evidence consumption, non-WAV deterministic
decode, apply atomicity, job races, poll cost, ordering, project trust, trend rule, scene-view budget,
cleanup bounds and corrupt-record quarantine.

Synthetic projects and WAV/FFmpeg-generated audio only. No real project, session, model or ComfyUI
import is touched. Run with::

    python -m pytest tests/test_audio_affect_hardening.py -q
"""

import array
import copy
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from builder import audio_affect as aa  # noqa: E402
from builder import audio_affect_routes as routes  # noqa: E402
from builder import timing_stems  # noqa: E402
from builder.audio_affect_providers import signal as signal_provider  # noqa: E402
from core.atomic_write import atomic_write_json  # noqa: E402


def write_wav(path, seconds=4.0, rate=8000, amplitude=0.2, frequency=440.0):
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


def ffmpeg_available():
    return bool(shutil.which("ffmpeg"))


def encode(source, target, codec_args):
    result = subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", source, "-vn", *codec_args, target],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise AssertionError(f"ffmpeg encode failed: {result.stderr[-400:]}")
    return target


def context_window(start, end, valence=5.0, arousal=5.0):
    return {
        "start_us": int(round(start * 1_000_000)),
        "end_us": int(round(end * 1_000_000)),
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


SEGMENTS = [
    {"id": "seg_one", "start": 0.0, "end": 2.0},
    {"id": "seg_two", "start": 2.0, "end": 4.0},
]


class HardeningFixture(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.project = os.path.join(self._tmp.name, "project")
        os.makedirs(os.path.join(self.project, "project_audio"), exist_ok=True)
        self.main_audio = write_wav(os.path.join(self.project, "project_audio", "project_audio.wav"))
        self.segments = copy.deepcopy(SEGMENTS)
        self.write_session()

    def write_session(self, audio_path=None, segments=None, revision=7, extra=None):
        data = {
            "audio_path": audio_path or self.main_audio,
            "revision": revision,
            "builder_save_revision": revision,
            "segments": self.segments if segments is None else segments,
        }
        if extra:
            data.update(extra)
        with open(os.path.join(self.project, aa.SESSION_NAME), "w", encoding="utf-8") as handle:
            json.dump(data, handle)
        return data

    def new_project(self, suffix):
        folder = os.path.join(self._tmp.name, f"project_{suffix}")
        os.makedirs(os.path.join(folder, "project_audio"), exist_ok=True)
        return folder

    def write_stem(self, project=None, name="vocals.wav", role="lead_vocal", stem_id=None, amplitude=0.2):
        project = project or self.project
        stem_dir = os.path.join(project, "project_audio", "timing_stems")
        path = write_wav(os.path.join(stem_dir, name), 4.0, amplitude=amplitude)
        manifest = timing_stems.load_manifest(project)
        stems = [stem for stem in manifest.get("stems") or [] if isinstance(stem, dict)]
        record = {
            "id": stem_id or role.replace("_", "-"),
            "label": role.replace("_", " ").title(),
            "role": role,
            "file_path": path,
            "source_hash": sha256_file(path),
        }
        stems = [stem for stem in stems if stem.get("id") != record["id"]] + [record]
        manifest["stems"] = stems
        manifest["approval"] = {"default_stem_id": record["id"]}
        timing_stems._save_manifest(project, manifest)
        return record

    def resave_stem_hash(self, project, stem_id, path):
        manifest = timing_stems.load_manifest(project)
        for stem in manifest.get("stems") or []:
            if isinstance(stem, dict) and str(stem.get("id")) == stem_id:
                stem["source_hash"] = sha256_file(path)
        timing_stems._save_manifest(project, manifest)


# ----------------------------------------------------------------------------------------------------------------------
# Non-WAV: deterministic FFmpeg decode, temp cleanup and source identity
# ----------------------------------------------------------------------------------------------------------------------

@unittest.skipUnless(ffmpeg_available(), "FFmpeg is required for the compressed-source decode tests")
class NonWavDecodeTests(HardeningFixture):
    def _analyze_encoded(self, suffix, codec_args):
        project = self.new_project(suffix)
        source = write_wav(os.path.join(project, "project_audio", "source.wav"))
        target = encode(source, os.path.join(project, "project_audio", f"main.{suffix}"), codec_args)
        os.unlink(source)
        with open(os.path.join(project, aa.SESSION_NAME), "w", encoding="utf-8") as handle:
            json.dump({"audio_path": target, "revision": 3, "builder_save_revision": 3,
                       "segments": copy.deepcopy(SEGMENTS)}, handle)
        result = aa.analyze_project_audio(project, include_vocal=False, write=True)
        return project, target, result

    def test_mp3_flac_and_ogg_analyse_from_their_original_bytes(self):
        cases = (
            ("mp3", ["-c:a", "libmp3lame", "-q:a", "2"]),
            ("flac", ["-c:a", "flac"]),
            ("ogg", ["-c:a", "libvorbis", "-q:a", "4"]),
        )
        for suffix, codec_args in cases:
            with self.subTest(suffix=suffix):
                project, target, result = self._analyze_encoded(suffix, codec_args)
                record = result["main"]["record"]
                self.assertEqual(record["status"], "complete")
                self.assertEqual(record["source"]["main_audio_sha256"], sha256_file(target),
                                 "source identity stays the SHA-256 of the original bytes")
                self.assertEqual(record["decode"]["kind"], "ffmpeg")
                self.assertEqual(record["decode"]["sample_rate_hz"], aa.DECODER_SAMPLE_RATE_HZ)
                self.assertTrue(record["signal_windows"])
                current = aa.load_current(project)
                self.assertEqual(current["main_analysis_id"], record["analysis_id"])
                preferences = aa.load_preferences(project)
                source = aa.resolve_source(project, force_hash=True)
                self.assertEqual(
                    routes._analysis_id(project, preferences, source["content_sha256"], source["audio_input"]),
                    record["analysis_id"],
                    "the route's job id uses the same decoder identity as the worker",
                )
                tmp = os.path.join(aa.affect_folder(project), aa.TMP_DIR_NAME)
                self.assertFalse(os.path.isdir(tmp) and os.listdir(tmp), "the decoded PCM is removed")

    def test_wav_fast_path_never_decodes(self):
        with patch.object(aa, "_decode_audio_to_wav", side_effect=AssertionError("decoded a WAV")):
            record = aa.analyze_main(self.project)["record"]
        self.assertEqual(record["decode"]["kind"], "wav")
        self.assertEqual(record["status"], "complete")

    def test_a_compressed_vocal_stem_uses_its_own_decoded_input(self):
        project = self.new_project("vocal_decode")
        main = write_wav(os.path.join(project, "project_audio", "main.wav"))
        with open(os.path.join(project, aa.SESSION_NAME), "w", encoding="utf-8") as handle:
            json.dump({"audio_path": main, "revision": 2, "builder_save_revision": 2,
                       "segments": copy.deepcopy(SEGMENTS)}, handle)
        stem_wav = write_wav(os.path.join(project, "project_audio", "stem_source.wav"), amplitude=0.3)
        stem = encode(stem_wav, os.path.join(project, "project_audio", "stem.mp3"),
                      ["-c:a", "libmp3lame", "-q:a", "2"])
        os.unlink(stem_wav)
        timing_stems._save_manifest(project, {
            "version": 1,
            "approval": {"default_stem_id": "lead"},
            "stems": [{"id": "lead", "role": "lead_vocal", "label": "Lead",
                       "file_path": stem, "source_hash": sha256_file(stem)}],
        })
        result = aa.analyze_project_audio(project, include_vocal=True, write=True)
        vocal = result["vocal"]["record"]
        self.assertIsNotNone(vocal)
        self.assertEqual(vocal["status"], "complete")
        self.assertEqual(vocal["decode"]["source"]["kind"], "ffmpeg")
        self.assertEqual(vocal["decode"]["reference"]["kind"], "wav")
        tmp = os.path.join(aa.affect_folder(project), aa.TMP_DIR_NAME)
        self.assertFalse(os.path.isdir(tmp) and os.listdir(tmp), "the decoded stem is removed")

    def test_decoder_settings_are_part_of_the_analysis_identity(self):
        provider = aa._provider_descriptor(aa.DEFAULT_PROVIDER_ID)
        source_hash = sha256_file(self.main_audio)
        wav_identity = aa.audio_input_identity(self.main_audio)
        decoded_identity = {
            "kind": "ffmpeg",
            "version": aa.DECODER_VERSION,
            "codec": "pcm_s16le",
            "container": "wav",
            "sample_rate_hz": aa.DECODER_SAMPLE_RATE_HZ,
            "channels": aa.DECODER_CHANNELS,
            "source_suffix": "mp3",
        }
        self.assertNotEqual(
            aa.main_analysis_id(source_hash, provider, None, wav_identity),
            aa.main_analysis_id(source_hash, provider, None, decoded_identity),
        )

    def test_compressed_source_change_mid_run_promotes_nothing(self):
        project = self.new_project("race")
        source = write_wav(os.path.join(project, "project_audio", "source.wav"))
        target = encode(source, os.path.join(project, "project_audio", "main.mp3"),
                        ["-c:a", "libmp3lame", "-q:a", "2"])
        os.unlink(source)
        with open(os.path.join(project, aa.SESSION_NAME), "w", encoding="utf-8") as handle:
            json.dump({"audio_path": target, "revision": 3, "builder_save_revision": 3,
                       "segments": copy.deepcopy(SEGMENTS)}, handle)
        original = signal_provider.analyze_signal

        def mutate_after_measure(path, **kwargs):
            measured = original(path, **kwargs)
            encode(write_wav(os.path.join(project, "project_audio", "other.wav"), amplitude=0.8),
                   target, ["-c:a", "libmp3lame", "-q:a", "2"])
            return measured

        with patch.object(signal_provider, "analyze_signal", side_effect=mutate_after_measure):
            with self.assertRaises(aa.AudioAffectError) as caught:
                aa.analyze_project_audio(project, include_vocal=False, write=True)
        self.assertEqual(caught.exception.code, "SOURCE_CHANGED")
        self.assertEqual(aa.list_analysis_records(project), [])
        self.assertIsNone(aa.load_current(project)["main_analysis_id"])


# ----------------------------------------------------------------------------------------------------------------------
# Stale evidence at consumption
# ----------------------------------------------------------------------------------------------------------------------

class StaleEvidenceTests(HardeningFixture):
    def analyze_and_opt_in(self, **kwargs):
        aa.analyze_project_audio(self.project, **kwargs)
        aa.save_preferences(self.project, {"use_affect_in_story_build": True})
        return aa.load_current(self.project)

    def test_replaced_main_audio_disables_evidence_and_scenes(self):
        self.analyze_and_opt_in(include_vocal=False)
        ranges = [{"scene_id": seg["id"], "start": seg["start"], "end": seg["end"]} for seg in SEGMENTS]
        self.assertTrue(aa.scene_affect_evidence(self.project, ranges))

        write_wav(self.main_audio, 4.0, amplitude=0.83)
        self.assertEqual(aa.scene_affect_evidence(self.project, ranges), {},
                         "evidence from replaced bytes is never consumed")

        result = routes.scenes_operation({"project_folder": self.project})
        self.assertTrue(result["enabled"])
        self.assertEqual(result["scenes"], [])
        self.assertIs(result["source_fresh"], False)
        self.assertIn("changed", result["reason"].lower())

        state = routes.state_operation({"project_folder": self.project})
        self.assertIs(state["source_fresh"], False)
        self.assertIn("re-analyz", state["source_reanalyze_reason"].lower())

    def test_replaced_vocal_stem_invalidates_only_vocal_fields(self):
        stem = self.write_stem()
        self.analyze_and_opt_in(include_vocal=True)
        ranges = [{"scene_id": seg["id"], "start": seg["start"], "end": seg["end"]} for seg in SEGMENTS]
        before = aa.scene_affect_evidence(self.project, ranges)
        self.assertTrue(before)
        self.assertTrue(all(entry["vocal_analysis_id"] for entry in before.values()))

        write_wav(stem["file_path"], 4.0, amplitude=0.9)
        self.resave_stem_hash(self.project, stem["id"], stem["file_path"])

        evidence = aa.scene_affect_evidence(self.project, ranges)
        self.assertTrue(evidence, "main evidence survives a vocal replacement")
        for entry in evidence.values():
            self.assertIsNone(entry["vocal_analysis_id"])
            self.assertIs(entry["vocal_fresh"], False)
            self.assertIn("changed", entry["vocal_reanalyze_reason"].lower())
            self.assertIsNone(entry["local_intensity"]["vocal_activity_mean"])

        state = routes.state_operation({"project_folder": self.project})
        self.assertIs(state["source_fresh"], True)
        self.assertIs(state["vocal_fresh"], False)
        self.assertFalse(state["vocal_joined"])
        self.assertIsNotNone(state["current"]["vocal_analysis_id"], "the record itself is kept")

        scenes = routes.scenes_operation({"project_folder": self.project})
        self.assertEqual([entry["scene_id"] for entry in scenes["scenes"]], ["seg_one", "seg_two"])
        self.assertIs(scenes["vocal_fresh"], False)
        self.assertIsNone(scenes["vocal_analysis_id"])
        self.assertIn("vocal", scenes["reason"].lower())

    def test_missing_vocal_stem_invalidates_only_vocal_fields(self):
        stem = self.write_stem()
        self.analyze_and_opt_in(include_vocal=True)
        ranges = [{"scene_id": seg["id"], "start": seg["start"], "end": seg["end"]} for seg in SEGMENTS]
        os.unlink(stem["file_path"])
        evidence = aa.scene_affect_evidence(self.project, ranges)
        self.assertTrue(evidence)
        self.assertTrue(all(entry["vocal_analysis_id"] is None for entry in evidence.values()))
        state = routes.state_operation({"project_folder": self.project})
        self.assertIs(state["vocal_fresh"], False)
        self.assertIn("missing", state["vocal_reanalyze_reason"].lower())


# ----------------------------------------------------------------------------------------------------------------------
# Ordering: history and jobs by their own timestamps
# ----------------------------------------------------------------------------------------------------------------------

class OrderingTests(HardeningFixture):
    def test_history_is_newest_first_by_created_at(self):
        source_hash = sha256_file(self.main_audio)
        older = aa.build_main_record(
            {"path": self.main_audio, "basename": "a.wav", "content_sha256": source_hash,
             "duration_us": 4_000_000, "sample_rate": 8000,
             "audio_input": aa.audio_input_identity(self.main_audio)},
            signal_windows=[], created_at="2026-01-01T00:00:00Z",
        )
        newer = copy.deepcopy(older)
        newer["provider"] = {**older["provider"], "version": "signal-v1-newer"}
        newer["analysis_id"] = aa.main_analysis_id(source_hash, newer["provider"], None, older["decode"])
        newer["created_at"] = "2026-02-01T00:00:00Z"
        aa.write_analysis_record(self.project, older)
        aa.write_analysis_record(self.project, newer)
        aa.save_current(self.project, main_analysis_id=newer["analysis_id"], preferences_revision=0)

        history = aa.list_analysis_records(self.project)
        self.assertEqual([entry["created_at"] for entry in history],
                         ["2026-02-01T00:00:00Z", "2026-01-01T00:00:00Z"])
        state = routes.state_operation({"project_folder": self.project})
        self.assertEqual(state["history"][0]["analysis_id"], newer["analysis_id"])

    def test_jobs_are_newest_first_by_started_at(self):
        ids = ["main_" + f"{index:064x}" for index in range(3)]
        for index, analysis_id in enumerate(reversed(ids)):
            aa.write_job_record(
                self.project, analysis_id=analysis_id, status="complete",
                started_at=f"2026-01-0{index + 1}T00:00:00Z", finished_at=f"2026-01-0{index + 1}T00:01:00Z",
            )
        jobs = aa.list_job_records(self.project)
        self.assertEqual([job["analysis_id"] for job in jobs], ids)
        state = routes.state_operation({"project_folder": self.project})
        self.assertEqual(state["jobs"][0]["analysis_id"], ids[0])


# ----------------------------------------------------------------------------------------------------------------------
# Trend rule boundary
# ----------------------------------------------------------------------------------------------------------------------

class TrendBoundaryTests(unittest.TestCase):
    def test_mixed_needs_a_wide_range_and_an_inconsistent_slope_sign(self):
        # Range exactly at the boundary and no agreeing slope: mixed.
        self.assertEqual(aa._trend([0.0, 0.25, 0.0], 1.0)[0], "mixed")
        # Just below the boundary: stable.
        self.assertEqual(aa._trend([0.0, 0.2499, 0.0], 1.0)[0], "stable")
        # A wide range with a small endpoint delta whose slope agrees: stable, not mixed.
        self.assertEqual(aa._trend([0.038, 0.3, 0.016, 0.099], 1.0)[0], "stable")
        # Wide range whose slope disagrees with the endpoint delta: mixed.
        self.assertEqual(aa._trend([0.0, 0.5, 0.4, 0.2], 1.0)[0], "mixed")
        # A consistent, large move is still rising.
        self.assertEqual(aa._trend([0.0, 0.1, 0.2], 1.0)[0], "rising")


# ----------------------------------------------------------------------------------------------------------------------
# Scene-view retention: the global cap is enforced
# ----------------------------------------------------------------------------------------------------------------------

class SceneViewCapTests(HardeningFixture):
    def test_global_scene_view_budget_is_enforced_without_dropping_protected_views(self):
        current = None
        for index in range(5):
            source_hash = f"{index + 1:064x}"
            record = aa.build_main_record(
                {"path": self.main_audio, "basename": "a.wav", "content_sha256": source_hash,
                 "duration_us": 4_000_000, "sample_rate": 8000,
                 "audio_input": aa.audio_input_identity(self.main_audio)},
                signal_windows=[],
            )
            aa.write_analysis_record(self.project, record)
            if index == 0:
                current = record
        aa.save_current(self.project, main_analysis_id=current["analysis_id"], preferences_revision=0)
        records = {record["analysis_id"]: record for record in aa.list_analysis_records(self.project)}
        for record in records.values():
            for bump in range(5):
                view = aa.aggregate_scenes(record, [{"scene_id": "s", "start": 0.0, "end": 1.0 + bump}])
                aa.save_scene_affect(self.project, view)

        folder = os.path.join(aa.affect_folder(self.project), aa.SCENES_DIR_NAME)
        identities = [aa._scene_view_identity(os.path.join(folder, name)) for name in os.listdir(folder)]
        protected_views = [item for item in identities if item[0] == current["analysis_id"]]
        self.assertEqual(len(protected_views), aa.MAX_SCENE_VIEWS_PER_ANALYSIS)
        unprotected = [item for item in identities if item[0] != current["analysis_id"]]
        self.assertEqual(len(unprotected), aa.MAX_SCENE_VIEWS - aa.MAX_SCENE_VIEWS_PER_ANALYSIS,
                         "the shared budget after protected views is actually enforced")
        self.assertLess(len(identities), 5 * 5, "the per-group caps alone would have kept every view")


# ----------------------------------------------------------------------------------------------------------------------
# Jobs, temp folders and corrupt records: bounded cleanup that protects live work
# ----------------------------------------------------------------------------------------------------------------------

class CleanupAndJobRaceTests(HardeningFixture):
    def test_same_run_terminal_is_not_downgraded_by_a_late_parent_write(self):
        analysis_id = "main_" + "a" * 64
        aa.write_job_record(self.project, analysis_id=analysis_id, status="complete", run_id="1" * 32,
                            started_at="2026-01-01T00:00:00Z", finished_at="2026-01-01T00:01:00Z")
        parent = aa.write_job_record(self.project, analysis_id=analysis_id, status="running", run_id="1" * 32)
        self.assertEqual(parent["status"], "complete")
        self.assertEqual(aa.read_job_record(self.project, analysis_id)["status"], "complete")

    def test_a_new_run_supersedes_a_terminal_record_and_finishes(self):
        analysis_id = "main_" + "b" * 64
        aa.write_job_record(self.project, analysis_id=analysis_id, status="complete", run_id="1" * 32)
        started = aa.write_job_record(self.project, analysis_id=analysis_id, status="running", run_id="2" * 32)
        self.assertEqual((started["status"], started["run_id"]), ("running", "2" * 32))
        loaded = aa.read_job_record(self.project, analysis_id)
        self.assertEqual((loaded["status"], loaded["run_id"]), ("running", "2" * 32),
                         "a rerun is visible instead of the old terminal record")

        finished = aa.write_job_record(self.project, analysis_id=analysis_id, status="complete", run_id="2" * 32)
        self.assertEqual((finished["status"], finished["run_id"]), ("complete", "2" * 32),
                         "the new run's terminal finish is accepted")

    def test_an_old_run_cannot_overwrite_the_newer_run(self):
        analysis_id = "main_" + "c" * 64
        aa.write_job_record(self.project, analysis_id=analysis_id, status="complete", run_id="1" * 32)
        aa.write_job_record(self.project, analysis_id=analysis_id, status="running", run_id="2" * 32)
        stale = aa.write_job_record(self.project, analysis_id=analysis_id, status="complete", run_id="1" * 32)
        self.assertEqual((stale["status"], stale["run_id"]), ("running", "2" * 32))
        self.assertEqual(aa.read_job_record(self.project, analysis_id)["run_id"], "2" * 32)

    def test_another_live_run_is_never_overwritten(self):
        analysis_id = "main_" + "d" * 64
        first = aa.write_job_record(self.project, analysis_id=analysis_id, status="running", run_id="1" * 32)
        second = aa.write_job_record(self.project, analysis_id=analysis_id, status="running", run_id="2" * 32)
        self.assertEqual(second["run_id"], first["run_id"])
        self.assertEqual(aa.read_job_record(self.project, analysis_id)["run_id"], "1" * 32)

    def test_a_crashed_running_record_does_not_block_a_new_run(self):
        if not aa._process_identity_supported():
            self.skipTest("verified process identity is unavailable on this platform")
        analysis_id = "main_" + "e" * 64
        process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)
        identity = aa.process_identity(process.pid)
        aa.write_job_record(
            self.project, analysis_id=analysis_id, status="running", run_id="1" * 32,
            pid=process.pid, process_group_id=identity["process_group_id"],
            process_start_time=identity["process_start_time"],
        )
        process.terminate()
        process.wait(timeout=5)
        started = aa.write_job_record(self.project, analysis_id=analysis_id, status="running", run_id="2" * 32)
        self.assertEqual((started["status"], started["run_id"]), ("running", "2" * 32),
                         "an orphaned run is superseded instead of blocking the rerun forever")


    def test_job_pruning_keeps_active_and_referenced_jobs(self):
        old_protected = "main_" + f"{0:064x}"
        self.write_session(extra={"affect_analysis_id": old_protected})
        aa.write_job_record(
            self.project, analysis_id=old_protected, status="complete",
            started_at="2025-12-30T00:00:00Z",
        )
        for index in range(55):
            aa.write_job_record(
                self.project, analysis_id="main_" + f"{index + 1:064x}", status="complete",
                started_at=f"2026-01-01T{index // 60:02d}:{index % 60:02d}:00Z",
            )
        identity = aa.process_identity(os.getpid())
        aa.write_job_record(
            self.project, analysis_id="main_" + "f" * 64, status="running",
            pid=identity["pid"], process_group_id=identity["process_group_id"],
            process_start_time=identity["process_start_time"], started_at="2025-12-31T00:00:00Z",
        )
        aa.maintenance(self.project)
        remaining = {job["analysis_id"] for job in aa.list_job_records(self.project)}
        self.assertIn("main_" + "f" * 64, remaining, "an active process job is never deleted")
        self.assertIn(old_protected, remaining, "a referenced analysis job is never deleted")
        self.assertLessEqual(len(remaining), aa.MAX_JOB_RECORDS + 2)

    def test_tmp_cleanup_removes_only_stale_inactive_folders(self):
        tmp_root = os.path.join(aa.affect_folder(self.project), aa.TMP_DIR_NAME)
        stale = os.path.join(tmp_root, "main_" + "1" * 64)
        active = os.path.join(tmp_root, "main_" + "2" * 64)
        fresh = os.path.join(tmp_root, "main_" + "3" * 64)
        for folder in (stale, active, fresh):
            os.makedirs(folder)
            write_wav(os.path.join(folder, "decoded.wav"), 0.2)
        old = time.time() - (aa.TMP_MAX_AGE_SECONDS + 60)
        os.utime(stale, (old, old))
        os.utime(active, (old, old))
        identity = aa.process_identity(os.getpid())
        aa.write_job_record(
            self.project, analysis_id="main_" + "2" * 64, status="running",
            pid=identity["pid"], process_group_id=identity["process_group_id"],
            process_start_time=identity["process_start_time"],
        )
        removed = aa._cleanup_tmp(self.project)
        self.assertFalse(os.path.isdir(stale))
        self.assertIn(stale, removed)
        self.assertTrue(os.path.isdir(active), "an active job's temp folder is kept")
        self.assertTrue(os.path.isdir(fresh), "a fresh temp folder is kept")

    def test_tmp_cleanup_unlinks_stale_symlink_without_touching_target(self):
        tmp_root = os.path.join(aa.affect_folder(self.project), aa.TMP_DIR_NAME)
        os.makedirs(tmp_root, exist_ok=True)
        outside = os.path.join(self._tmp.name, "outside-media")
        os.makedirs(outside)
        protected = os.path.join(outside, "session.json")
        with open(protected, "w", encoding="utf-8") as handle:
            handle.write('{"must_survive": true}')
        link = os.path.join(tmp_root, "main_" + "9" * 64)
        os.symlink(outside, link)
        old = time.time() - (aa.TMP_MAX_AGE_SECONDS + 60)
        os.utime(link, (old, old), follow_symlinks=False)
        removed = aa._cleanup_tmp(self.project)
        self.assertIn(link, removed)
        self.assertFalse(os.path.lexists(link))
        self.assertTrue(os.path.isfile(protected))
        with open(protected, "r", encoding="utf-8") as handle:
            self.assertEqual(handle.read(), '{"must_survive": true}')

    def test_corrupt_records_are_quarantined_only_when_unreferenced(self):
        analyses = os.path.join(aa.affect_folder(self.project), aa.ANALYSES_DIR_NAME)
        os.makedirs(analyses, exist_ok=True)
        unreferenced = "main_" + "4" * 64
        protected = "main_" + "5" * 64
        valid = "main_" + "6" * 64
        for analysis_id in (unreferenced, protected):
            with open(os.path.join(analyses, f"{analysis_id}.json"), "w", encoding="utf-8") as handle:
                handle.write("{not json")
        aa.save_current(self.project, main_analysis_id=protected, preferences_revision=0)
        valid_record = aa.build_main_record(
            {"path": self.main_audio, "basename": "a.wav", "content_sha256": "7" * 64,
             "duration_us": 4_000_000, "sample_rate": 8000,
             "audio_input": aa.audio_input_identity(self.main_audio)},
            signal_windows=[],
        )
        aa.write_analysis_record(self.project, valid_record)

        # A real analysis write runs bounded housekeeping, so the unreferenced corrupt file is moved then.
        self.assertFalse(os.path.isfile(os.path.join(analyses, f"{unreferenced}.json")))
        self.assertTrue(os.path.isfile(os.path.join(analyses, f"{protected}.json")),
                        "the current pointer's corrupt file is preserved for inspection")
        self.assertTrue(os.path.isfile(os.path.join(analyses, f"{valid_record['analysis_id']}.json")))
        quarantine = os.path.join(aa.affect_folder(self.project), aa.QUARANTINE_DIR_NAME)
        self.assertTrue(any(name.startswith(f"{unreferenced}.json") for name in os.listdir(quarantine)))
        self.assertEqual(aa.quarantine_corrupt_records(self.project), [], "quarantine is idempotent")


# ----------------------------------------------------------------------------------------------------------------------
# Project trust
# ----------------------------------------------------------------------------------------------------------------------

class JobRunRouteTests(HardeningFixture):
    def payload(self, **overrides):
        data = {"project_folder": self.project, "main_audio_sha256": sha256_file(self.main_audio)}
        data.update(overrides)
        return data

    def holding_worker(self):
        holder = {}

        def worker(project, analysis_id, include_vocal, preferences, source, *, run_id=""):
            process = subprocess.Popen(
                [sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True
            )

            def cleanup():
                if process.poll() is None:
                    process.kill()
                    process.wait(timeout=5)

            self.addCleanup(cleanup)
            holder["process"] = process
            identity = aa.process_identity(process.pid)
            return aa.write_job_record(
                project,
                analysis_id=analysis_id,
                status="running",
                run_id=run_id,
                pid=process.pid,
                process_group_id=identity["process_group_id"],
                process_start_time=identity["process_start_time"],
                started_at=aa._utc_now(),
            )

        worker.holder = holder
        return worker

    def analysis_id(self):
        preferences = aa.load_preferences(self.project)
        source = aa.resolve_source(self.project, force_hash=True)
        return routes._analysis_id(self.project, preferences, source["content_sha256"], source["audio_input"])

    def test_a_new_run_after_terminal_is_running_active_and_cancellable(self):
        analysis_id = self.analysis_id()
        aa.write_job_record(self.project, analysis_id=analysis_id, status="complete", run_id="1" * 32)
        worker = self.holding_worker()
        result = routes.analyze_operation(self.payload(), spawner=worker, queue_check=lambda: {"active": False})
        self.assertEqual(result["job"]["status"], "running")
        self.assertNotEqual(result["run_id"], "1" * 32, "a rerun gets its own run id")
        self.assertEqual(result["job"]["run_id"], result["run_id"])
        self.assertEqual([job["analysis_id"] for job in routes._active_jobs(self.project)], [analysis_id],
                         "the rerun is the one active job")
        state = routes.state_operation({"project_folder": self.project})
        self.assertEqual(state["jobs"][0]["run_id"], result["run_id"], "state exposes the run id")

        with self.assertRaises(aa.AudioAffectError) as caught:
            routes.analyze_operation(self.payload(), spawner=self.holding_worker(),
                                     queue_check=lambda: {"active": False})
        self.assertEqual(caught.exception.code, "JOB_ACTIVE", "a second concurrent run is refused")

        cancelled = routes.cancel_operation({"project_folder": self.project, "analysis_id": analysis_id})
        self.assertEqual(cancelled["status"], "cancelled")
        self.assertEqual(worker.holder["process"].wait(timeout=5), -15)
        job = aa.read_job_record(self.project, analysis_id)
        self.assertEqual((job["status"], job["run_id"]), ("cancelled", result["run_id"]),
                         "cancel keeps the new run's identity")

    def test_spawn_worker_refuses_when_another_live_run_owns_the_record(self):
        analysis_id = self.analysis_id()
        process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)

        def cleanup():
            if process.poll() is None:
                process.kill()
                process.wait(timeout=5)

        self.addCleanup(cleanup)
        identity = aa.process_identity(process.pid)
        aa.write_job_record(
            self.project, analysis_id=analysis_id, status="running", run_id="1" * 32,
            pid=process.pid, process_group_id=identity["process_group_id"],
            process_start_time=identity["process_start_time"],
        )
        preferences = aa.load_preferences(self.project)
        source = aa.resolve_source(self.project, force_hash=True)

        class FakeProcess:
            pid = process.pid

        with patch.object(routes.subprocess, "Popen", return_value=FakeProcess()):
            with self.assertRaises(aa.AudioAffectError) as caught:
                routes._spawn_worker(self.project, analysis_id, False, preferences, source, run_id="2" * 32)
        self.assertEqual(caught.exception.code, "JOB_ACTIVE")
        self.assertEqual(process.wait(timeout=5), -15, "the just-spawned duplicate worker is stopped")
        self.assertEqual(aa.read_job_record(self.project, analysis_id)["run_id"], "1" * 32,
                         "the live run's record is untouched")

    def test_a_vocal_enable_rerun_after_terminal_is_a_new_run(self):
        analysis_id = self.analysis_id()
        aa.write_job_record(self.project, analysis_id=analysis_id, status="complete", run_id="1" * 32)
        worker = self.holding_worker()
        result = routes.analyze_operation(
            self.payload(include_vocal=True), spawner=worker, queue_check=lambda: {"active": False}
        )
        self.assertEqual(result["job"]["status"], "running")
        self.assertTrue(result["include_vocal"])
        self.assertNotEqual(result["run_id"], "1" * 32)
        routes.cancel_operation({"project_folder": self.project, "analysis_id": analysis_id})
        self.assertEqual(aa.read_job_record(self.project, analysis_id)["status"], "cancelled")


class ProjectTrustTests(HardeningFixture):
    def test_write_helpers_require_a_saved_session(self):
        bare = os.path.join(self._tmp.name, "bare")
        os.makedirs(os.path.join(bare, "project_audio"))
        record = aa.build_main_record(
            {"path": self.main_audio, "basename": "a.wav", "content_sha256": "8" * 64,
             "duration_us": 4_000_000, "sample_rate": 8000,
             "audio_input": aa.audio_input_identity(self.main_audio)},
            signal_windows=[],
        )
        calls = (
            lambda: aa.affect_folder(bare, create=True),
            lambda: aa.save_preferences(bare, {"include_vocal": True}),
            lambda: aa.save_current(bare, main_analysis_id=None),
            lambda: aa.write_analysis_record(bare, record),
            lambda: aa.write_job_record(bare, analysis_id="main_" + "a" * 64, status="running"),
        )
        for index, call in enumerate(calls):
            with self.subTest(index=index):
                with self.assertRaises(aa.AudioAffectError) as caught:
                    call()
                self.assertEqual(caught.exception.code, "SESSION_MISSING")
        self.assertFalse(os.path.exists(os.path.join(bare, "project_audio", "affect")),
                         "no affect folder is created for an arbitrary existing directory")

    def test_routes_refuse_an_existing_directory_without_a_session(self):
        bare = os.path.join(self._tmp.name, "bare_routes")
        os.makedirs(os.path.join(bare, "project_audio"))
        payload = {"project_folder": bare}
        for operation in (
            lambda: routes.state_operation(payload),
            lambda: routes.scenes_operation(payload),
            lambda: routes.analyze_operation(payload, queue_check=lambda: {"active": False}),
            lambda: routes.apply_operation({**payload, "scene_ids": ["s"], "expected_save_revision": 0,
                                            "main_audio_sha256": "a" * 64}),
        ):
            with self.assertRaises(aa.AudioAffectError) as caught:
                operation()
            self.assertEqual(caught.exception.code, "SESSION_MISSING")


# ----------------------------------------------------------------------------------------------------------------------
# /state poll cost
# ----------------------------------------------------------------------------------------------------------------------

class StatePollCostTests(HardeningFixture):
    def test_state_resolves_the_source_once_without_a_forced_hash(self):
        aa.analyze_project_audio(self.project, include_vocal=False, write=True)
        from builder import scene_plan_store

        calls = {"resolve": 0, "hashes": [], "forced": 0}
        real_resolve = aa.resolve_source
        real_hash = scene_plan_store.audio_content_sha256

        def counting_resolve(project_folder, *, force_hash=True):
            calls["resolve"] += 1
            return real_resolve(project_folder, force_hash=force_hash)

        def counting_hash(path, *, force=False):
            calls["hashes"].append(bool(force))
            if force:
                calls["forced"] += 1
            return real_hash(path, force=force)

        with patch.object(routes.aa, "resolve_source", counting_resolve), \
                patch.object(scene_plan_store, "audio_content_sha256", counting_hash):
            state = routes.state_operation({"project_folder": self.project})
        self.assertEqual(calls["resolve"], 1, "one source resolution per state poll")
        self.assertEqual(calls["forced"], 0, "the poll uses the metadata-cached hash")
        self.assertIs(state["source_fresh"], True)


# ----------------------------------------------------------------------------------------------------------------------
# Apply atomicity against real files (not an in-memory fake)
# ----------------------------------------------------------------------------------------------------------------------

STORY_LAYER = {
    "story_flow_version": 2,
    "story_book": {"title": "T", "chapters": [
        {"id": "ch_1", "title": "Home", "setting_id": "setting_home", "paragraphs": ["Mara waits."]},
    ]},
    "story_settings": [{"id": "setting_home", "name": "Home", "look": ""}],
    "story_acts": [
        {"id": "act_1", "chapter_id": "ch_1", "title": "Wait", "summary": "Mara waits.",
         "cast_ids": [], "scene_ids": ["seg_one", "seg_two"]},
    ],
    "story_scene_plan": [
        {"scene_id": "seg_one", "act_id": "act_1", "mood": "calm", "mood_source": "story",
         "affect_suggestion": "brittle restraint", "affect_analysis_id": "main_" + "a" * 64},
        {"scene_id": "seg_two", "act_id": "act_1", "mood": "calm", "mood_source": "story",
         "affect_suggestion": "", "affect_analysis_id": ""},
    ],
}


class StaleSaveConflict(RuntimeError):
    def __init__(self, current_revision):
        super().__init__("stale")
        self.current_revision = current_revision


class ApplyAtomicityTests(HardeningFixture):
    def setUp(self):
        super().setUp()
        self.write_session(extra={"builder_story_layer": json.loads(json.dumps(STORY_LAYER))})
        self.session_path = os.path.join(self.project, aa.SESSION_NAME)

    def test_apply_uses_the_shared_builder_save_lock(self):
        from builder.save_lock import BUILDER_SAVE_LOCK

        self.assertIs(routes.BUILDER_SAVE_LOCK, BUILDER_SAVE_LOCK)
        self.assertIs(aa.BUILDER_SAVE_LOCK, BUILDER_SAVE_LOCK)

    def real_save(self, folder, session, change=None):
        """A real file-backed save with the production revision rule and the shared lock."""
        path = os.path.join(folder, aa.SESSION_NAME)
        with aa.BUILDER_SAVE_LOCK:
            existing = {}
            if os.path.isfile(path):
                with open(path, "r", encoding="utf-8") as handle:
                    existing = json.load(handle)
            current = max(int(existing.get("revision") or 0), int(existing.get("builder_save_revision") or 0))
            incoming = int(session.get("builder_save_revision") or 0)
            if current > incoming:
                raise StaleSaveConflict(current)
            session["revision"] = current + 1
            session["builder_save_revision"] = current + 2
            atomic_write_json(path, session)
            return {"session": session, "revision": session["revision"]}

    def session_data(self):
        with open(self.session_path, "r", encoding="utf-8") as handle:
            return json.load(handle)

    def payload(self, expected_revision):
        return {
            "project_folder": self.project,
            "scene_ids": ["seg_one"],
            "expected_save_revision": expected_revision,
            "main_audio_sha256": sha256_file(self.main_audio),
        }

    def test_a_concurrent_real_save_wins_and_apply_reports_stale_revision(self):
        real_resolve = aa.resolve_source
        calls = {"n": 0}
        saved = {}

        def concurrent_autosave():
            data = self.session_data()
            data["builder_story_layer"]["story_scene_plan"][1]["mood"] = "moved on"
            saved["result"] = self.real_save(self.project, data)

        def racing_resolve(project_folder, *, force_hash=True):
            calls["n"] += 1
            result = real_resolve(project_folder, force_hash=force_hash)
            if calls["n"] == 1:
                # The write lands after the pre-lock hash and before the lock is taken.
                thread = threading.Thread(target=concurrent_autosave)
                thread.start()
                thread.join()
            return result

        with patch.object(routes.aa, "resolve_source", racing_resolve):
            with self.assertRaises(aa.AudioAffectError) as caught:
                routes.apply_operation(self.payload(7), persist=self.real_save)
        self.assertEqual(caught.exception.code, "STALE_REVISION")
        final = self.session_data()
        self.assertEqual(final["builder_story_layer"]["story_scene_plan"][1]["mood"], "moved on",
                         "the concurrent save is preserved")
        self.assertEqual(final["builder_story_layer"]["story_scene_plan"][0]["mood"], "calm",
                         "the stale apply wrote nothing")

    def test_a_source_replaced_after_the_pre_lock_hash_is_refused(self):
        real_resolve = aa.resolve_source
        calls = {"n": 0}

        def racing_resolve(project_folder, *, force_hash=True):
            calls["n"] += 1
            result = real_resolve(project_folder, force_hash=force_hash)
            if calls["n"] == 1:
                write_wav(self.main_audio, 4.0, amplitude=0.91)
            return result

        before = self.session_data()
        with patch.object(routes.aa, "resolve_source", racing_resolve):
            with self.assertRaises(aa.AudioAffectError) as caught:
                routes.apply_operation(self.payload(7), persist=self.real_save)
        self.assertEqual(caught.exception.code, "SOURCE_CHANGED")
        self.assertEqual(self.session_data(), before, "nothing was written after the source change")


# ----------------------------------------------------------------------------------------------------------------------
# Cancel and record-promotion race
# ----------------------------------------------------------------------------------------------------------------------

class CancelAfterPromotionTests(HardeningFixture):
    def test_cancel_after_record_promotion_reports_complete(self):
        source = aa.resolve_source(self.project, force_hash=True)
        record = aa.build_main_record(source, signal_windows=[])
        aa.write_analysis_record(self.project, record)
        process = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True
        )

        def cleanup():
            if process.poll() is None:
                process.kill()
                process.wait(timeout=5)

        self.addCleanup(cleanup)
        identity = aa.process_identity(process.pid)
        aa.write_job_record(
            self.project, analysis_id=record["analysis_id"], status="running",
            pid=process.pid, process_group_id=identity["process_group_id"],
            process_start_time=identity["process_start_time"], started_at=aa._utc_now(),
        )
        result = routes.cancel_operation({"project_folder": self.project, "analysis_id": record["analysis_id"]})
        self.assertEqual(result["status"], "complete")
        self.assertIn("promoted", result["reason"].lower())
        self.assertEqual(aa.read_job_record(self.project, record["analysis_id"])["status"], "complete")
        self.assertTrue(os.path.isfile(aa.analysis_path(self.project, record["analysis_id"])))


if __name__ == "__main__":
    unittest.main()
