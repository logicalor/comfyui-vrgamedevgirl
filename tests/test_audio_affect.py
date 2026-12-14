"""Audio Affect foundation slice: source identity, immutable records, signal features and aggregation.

Synthetic projects and WAV files only. No Torch, ComfyUI, model download, real project, session write
or provider call. Run with::

    python -m pytest tests/test_audio_affect.py -q
"""

import copy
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
from builder import timing_stems  # noqa: E402
from builder.audio_affect_providers import signal as signal_provider  # noqa: E402


def write_wav(path, seconds=3.0, rate=8000, amplitude=0.2, frequency=440.0, ramp=False, silent=False):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    frames = int(round(seconds * rate))
    import array

    samples = array.array("h")
    for index in range(frames):
        value = 0.0 if silent else amplitude * math.sin(2.0 * math.pi * frequency * index / rate)
        if ramp:
            value *= index / max(1, frames)
        samples.append(int(max(-1.0, min(1.0, value)) * 32767))
    with wave.open(path, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(samples.tobytes())
    return path


def write_wav_24_stereo(path, seconds=1.0, rate=8000, amplitude=0.4, frequency=440.0):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    frames = int(round(seconds * rate))
    payload = bytearray()
    for index in range(frames):
        value = amplitude * math.sin(2.0 * math.pi * frequency * index / rate)
        sample = int(max(-1.0, min(1.0, value)) * 8388607)
        for _channel in range(2):
            payload.extend(int(sample).to_bytes(3, "little", signed=True))
    with wave.open(path, "wb") as handle:
        handle.setnchannels(2)
        handle.setsampwidth(3)
        handle.setframerate(rate)
        handle.writeframes(bytes(payload))
    return path


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def context_window(start, end, valence, arousal, moods=None, valid=1, support=None):
    support_start, support_end = support if support else (start, end)
    return {
        "start_us": int(round(start * 1_000_000)),
        "end_us": int(round(end * 1_000_000)),
        "support_start_us": int(round(support_start * 1_000_000)),
        "support_end_us": int(round(support_end * 1_000_000)),
        "context": {
            "valence_native": valence,
            "arousal_native": arousal,
            "mood_scores": dict(moods or {}),
        },
        "coverage": {"valid_model_frames": valid},
    }


def signal_window(start, end, rms, valid=1):
    return {
        "start_us": int(round(start * 1_000_000)),
        "end_us": int(round(end * 1_000_000)),
        "local": {"rms": rms, "onset_density": 0.0, "attack": 0.0},
        "coverage": {"valid_signal_frames": valid},
    }


def tiled_context(values, window_seconds=1.0):
    return [
        context_window(index * window_seconds, (index + 1) * window_seconds, value, value)
        for index, value in enumerate(values)
    ]


class ProjectFixture(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.project = os.path.join(self._tmp.name, "project")
        os.makedirs(os.path.join(self.project, "project_audio"), exist_ok=True)
        self.audio_dir = os.path.join(self.project, "project_audio")
        self.main_audio = write_wav(os.path.join(self.audio_dir, "project_audio.wav"), 4.0)
        self.segments = [
            {"id": "seg_one", "start": 0.0, "end": 2.0, "label": "SCENE 1"},
            {"id": "seg_two", "start": 2.0, "end": 4.0, "label": "SCENE 2"},
        ]
        self.write_session()
        aa.affect_folder(self.project, create=False)  # must be callable before any write

    def write_session(self, audio_path=None, segments=None, revision=7, extra=None):
        data = {
            "audio_path": audio_path or self.main_audio,
            "builder_save_revision": revision,
            "segments": self.segments if segments is None else segments,
        }
        if extra:
            data.update(extra)
        with open(os.path.join(self.project, "vrgdg_builder_session.json"), "w", encoding="utf-8") as handle:
            json.dump(data, handle)

    def write_stem(self, name="vocals.wav", role="lead_vocal", stem_id=None, approval=False, amplitude=0.2):
        stem_dir = os.path.join(self.audio_dir, "timing_stems")
        path = write_wav(os.path.join(stem_dir, name), 4.0, amplitude=amplitude)
        manifest = timing_stems.load_manifest(self.project)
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
        manifest["approval"] = {"default_stem_id": record["id"]} if approval else None
        timing_stems._save_manifest(self.project, manifest)
        return record

    def source(self, main_sha=None, duration_us=4_000_000):
        return {
            "path": self.main_audio,
            "basename": os.path.basename(self.main_audio),
            "content_sha256": main_sha or sha256_file(self.main_audio),
            "duration_us": duration_us,
            "sample_rate": 8000,
        }

    def main_record(self, *, context_windows=None, signal_windows=None, main_sha="a" * 64, created_at=None):
        return aa.build_main_record(
            self.source(main_sha=main_sha),
            signal_windows=signal_windows or [],
            context_windows=context_windows or [],
            created_at=created_at or "2026-01-01T00:00:00Z",
        )

    def vocal_dict(self, stem_sha="b" * 64, stem_id="lead-vocal", role="lead_vocal", path=None):
        return {
            "stem_id": stem_id,
            "stem_sha256": stem_sha,
            "role": role,
            "path": path or self.main_audio,
            "reason": "test",
        }

    def vocal_record(self, *, main_sha="a" * 64, signal_windows=None, stem_sha="b" * 64):
        return aa.build_vocal_record(
            self.source(main_sha=main_sha),
            self.vocal_dict(stem_sha=stem_sha),
            signal_windows=signal_windows or [],
            created_at="2026-01-01T00:00:00Z",
        )


# ----------------------------------------------------------------------------------------------------------------------
# Signal features
# ----------------------------------------------------------------------------------------------------------------------

class SignalFeatureTests(ProjectFixture):
    def test_signal_analysis_is_deterministic(self):
        path = write_wav(os.path.join(self._tmp.name, "tone.wav"), 2.0, amplitude=0.5)
        first = signal_provider.analyze_signal(path)
        second = signal_provider.analyze_signal(path)
        self.assertEqual(first, second)
        self.assertEqual(first["signal_analysis"]["version"], "signal-v1")

    def test_signal_window_count_and_rms(self):
        path = write_wav(os.path.join(self._tmp.name, "tone.wav"), 2.0, amplitude=0.5)
        result = signal_provider.analyze_signal(path)
        windows = result["signal_windows"]
        self.assertEqual([window["start_us"] for window in windows], [0, 500_000, 1_000_000, 1_500_000])
        self.assertAlmostEqual(windows[0]["local"]["rms"], 0.5 / math.sqrt(2.0), places=3)
        self.assertTrue(all(window["coverage"]["valid_signal_frames"] == 1 for window in windows))

    def test_signal_silence_has_zero_intensity(self):
        path = write_wav(os.path.join(self._tmp.name, "silence.wav"), 1.0, silent=True)
        result = signal_provider.analyze_signal(path)
        self.assertEqual(result["signal_windows"][0]["local"]["rms"], 0.0)
        self.assertEqual(result["signal_windows"][0]["local"]["onset_density"], 0.0)
        self.assertEqual(result["signal_windows"][0]["local"]["attack"], 0.0)

    def test_signal_vocal_ratio_and_activity(self):
        mix = write_wav(os.path.join(self._tmp.name, "mix.wav"), 1.0, amplitude=0.4)
        vocal = write_wav(os.path.join(self._tmp.name, "vocal.wav"), 1.0, amplitude=0.2)
        result = signal_provider.analyze_signal(vocal, reference_path=mix, role="vocal")
        local = result["signal_windows"][0]["local"]
        self.assertAlmostEqual(local["vocal_to_mix_energy_ratio"], 0.25, places=2)
        self.assertEqual(local["vocal_activity"], 1.0)
        self.assertGreater(local["vocal_rms"], 0.0)

    def test_signal_has_no_emotion_labels(self):
        path = write_wav(os.path.join(self._tmp.name, "tone.wav"), 1.0, amplitude=0.3, ramp=True)
        local = signal_provider.analyze_signal(path)["signal_windows"][0]["local"]
        self.assertNotIn("valence", local)
        self.assertNotIn("arousal", local)
        self.assertNotIn("emotion", local)
        self.assertGreaterEqual(local["attack"], 0.0)
        self.assertLessEqual(local["attack"], 1.0)

    def test_signal_rejects_non_wav(self):
        path = os.path.join(self._tmp.name, "missing.wav")
        with self.assertRaises(signal_provider.SignalError):
            signal_provider.analyze_signal(path)


# ----------------------------------------------------------------------------------------------------------------------
# Source identity, records, preferences and current pointer
# ----------------------------------------------------------------------------------------------------------------------

class SourceAndRecordTests(ProjectFixture):
    def test_source_uses_saved_session_never_a_newer_decoy(self):
        decoy = write_wav(os.path.join(self.audio_dir, "zz_newer.wav"), 4.0, amplitude=0.9)
        os.utime(decoy, (2_000_000_000, 2_000_000_000))
        source = aa.resolve_source(self.project)
        self.assertEqual(source["path"], self.main_audio)
        self.assertEqual(source["content_sha256"], sha256_file(self.main_audio))
        self.assertEqual(source["duration_us"], 4_000_000)

    def test_identical_identity_is_a_cache_hit_without_a_rewrite(self):
        record = self.main_record()
        first = aa.write_analysis_record(self.project, record)
        self.assertTrue(first["created"])
        path = aa.analysis_path(self.project, record["analysis_id"])
        before = os.stat(path).st_mtime_ns
        with open(path, "r", encoding="utf-8") as handle:
            before_text = handle.read()
        second = aa.write_analysis_record(self.project, record)
        self.assertFalse(second["created"])
        self.assertEqual(os.stat(path).st_mtime_ns, before)
        with open(path, "r", encoding="utf-8") as handle:
            self.assertEqual(handle.read(), before_text)

    def test_changed_source_creates_a_new_identity(self):
        first = aa.resolve_source(self.project)
        write_wav(self.main_audio, 4.0, amplitude=0.6)
        second = aa.resolve_source(self.project)
        self.assertNotEqual(first["content_sha256"], second["content_sha256"])
        self.assertNotEqual(aa.main_analysis_id(first["content_sha256"]), aa.main_analysis_id(second["content_sha256"]))

    def test_records_are_immutable_and_distinct_identities_coexist(self):
        first = self.main_record()
        aa.write_analysis_record(self.project, first)
        changed = copy.deepcopy(first)
        changed["provider"]["artifact_sha256"] = "c" * 64
        with self.assertRaises(aa.AudioAffectError) as caught:
            aa.write_analysis_record(self.project, changed)
        self.assertEqual(caught.exception.code, "IMMUTABLE_RECORD")
        self.assertEqual(aa.load_analysis_record(self.project, first["analysis_id"])["warnings"], [])

        second = self.main_record(main_sha="d" * 64)
        result = aa.write_analysis_record(self.project, second)
        self.assertTrue(result["created"])
        self.assertNotEqual(first["analysis_id"], second["analysis_id"])

    def test_new_record_id_must_match_its_canonical_identity(self):
        record = self.main_record()
        record["analysis_id"] = "main_" + "0" * 64
        with self.assertRaises(aa.AudioAffectError) as caught:
            aa.write_analysis_record(self.project, record)
        self.assertEqual(caught.exception.code, "INVALID_ANALYSIS_ID")

    def test_partial_write_failure_exposes_no_record(self):
        record = self.main_record()
        with patch.object(aa, "_promote_tmp_record", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                aa.write_analysis_record(self.project, record)
        self.assertFalse(os.path.isfile(aa.analysis_path(self.project, record["analysis_id"])))
        self.assertTrue(os.path.isdir(os.path.join(aa.affect_folder(self.project), "tmp", record["analysis_id"])))
        self.assertTrue(aa.write_analysis_record(self.project, record)["created"])

    def test_current_pointer_is_only_a_pointer(self):
        record = self.main_record()
        aa.write_analysis_record(self.project, record)
        aa.save_current(self.project, main_analysis_id=record["analysis_id"], preferences_revision=2)
        with open(os.path.join(aa.affect_folder(self.project), "current.json"), "r", encoding="utf-8") as handle:
            pointer = json.load(handle)
        self.assertEqual(set(pointer), {"main_analysis_id", "vocal_analysis_id", "preferences_revision"})
        self.assertEqual(pointer["main_analysis_id"], record["analysis_id"])
        self.assertIsNone(pointer["vocal_analysis_id"])

    def test_preferences_default_opt_in_false_and_increment(self):
        defaults = aa.load_preferences(self.project)
        self.assertFalse(defaults["use_affect_in_story_build"])
        self.assertEqual(defaults["preferences_revision"], 0)
        first = aa.save_preferences(self.project, {"provider_id": "local_signal"})
        self.assertEqual(first["preferences_revision"], 1)
        second = aa.save_preferences(self.project, {"include_vocal": True})
        self.assertEqual(second["preferences_revision"], 2)
        self.assertTrue(second["include_vocal"])
        self.assertFalse(second["use_affect_in_story_build"])
        aa.analyze_project_audio(self.project, include_vocal=False, write=True)
        self.assertFalse(aa.load_preferences(self.project)["use_affect_in_story_build"])

    def test_record_io_supports_context_and_signal_windows_separately(self):
        record = self.main_record(
            context_windows=[context_window(0, 30, 4.0, 6.0, {"melancholic": 0.5})],
            signal_windows=[signal_window(0, 1, 0.2)],
        )
        record["status"] = "partial"
        record["warnings"] = ["synthetic warning"]
        record["errors"] = []
        aa.write_analysis_record(self.project, record)
        loaded = aa.load_analysis_record(self.project, record["analysis_id"])
        self.assertEqual(loaded["status"], "partial")
        self.assertEqual(loaded["warnings"], ["synthetic warning"])
        self.assertEqual(len(loaded["context_windows"]), 1)
        self.assertEqual(loaded["context_windows"][0]["support_start_us"], 0)
        self.assertEqual(len(loaded["signal_windows"]), 1)
        self.assertEqual(loaded["signal_windows"][0]["local"]["rms"], 0.2)

    def test_prune_keeps_twenty_and_never_prunes_current(self):
        source_hash = "e" * 64
        base = self.main_record(main_sha=source_hash)
        ids = []
        for index in range(20):
            provider = aa._provider_descriptor()
            provider["version"] = f"signal-v1-{index:02d}"
            record = copy.deepcopy(base)
            record["provider"] = provider
            record["analysis_id"] = "main_" + aa._sha256_canonical(aa._main_identity(source_hash, provider))
            record["created_at"] = f"2026-01-01T00:{index:02d}:00Z"
            aa.write_analysis_record(self.project, record)
            ids.append(record["analysis_id"])
        self.assertEqual(len(aa.list_analysis_records(self.project, kind="main")), 20)

        aa.save_current(self.project, main_analysis_id=ids[0], preferences_revision=0)
        provider = aa._provider_descriptor()
        provider["version"] = "signal-v1-99"
        newest = copy.deepcopy(base)
        newest["provider"] = provider
        newest["analysis_id"] = "main_" + aa._sha256_canonical(aa._main_identity(source_hash, provider))
        newest["created_at"] = "2026-01-02T00:00:00Z"
        aa.write_analysis_record(self.project, newest)
        remaining = {record["analysis_id"] for record in aa.list_analysis_records(self.project, kind="main")}
        self.assertIn(ids[0], remaining)  # current record protected beyond the 20 newest
        self.assertIn(newest["analysis_id"], remaining)
        self.assertEqual(len(remaining), 21)

    def test_referenced_analysis_id_is_protected_from_pruning(self):
        source_hash = "f" * 64
        base = self.main_record(main_sha=source_hash)
        referenced = []
        for index in range(21):
            provider = aa._provider_descriptor()
            provider["version"] = f"ref-{index:02d}"
            record = copy.deepcopy(base)
            record["provider"] = provider
            record["analysis_id"] = "main_" + aa._sha256_canonical(aa._main_identity(source_hash, provider))
            record["created_at"] = f"2026-02-01T00:{index:02d}:00Z"
            aa.write_analysis_record(self.project, record)
            referenced.append(record["analysis_id"])
        # The oldest was already pruned. Reference a later one, then force another prune.
        survivor = referenced[5]
        self.write_session(extra={"story_scene_plan": [{"scene_id": "seg_one", "affect_analysis_id": survivor}]})
        provider = aa._provider_descriptor()
        provider["version"] = "ref-99"
        newest = copy.deepcopy(base)
        newest["provider"] = provider
        newest["analysis_id"] = "main_" + aa._sha256_canonical(aa._main_identity(source_hash, provider))
        newest["created_at"] = "2026-02-02T00:00:00Z"
        aa.write_analysis_record(self.project, newest)
        remaining = {record["analysis_id"] for record in aa.list_analysis_records(self.project, kind="main")}
        self.assertIn(survivor, remaining)

    def test_history_and_current_state(self):
        record = self.main_record(main_sha=sha256_file(self.main_audio))
        aa.write_analysis_record(self.project, record)
        aa.save_current(self.project, main_analysis_id=record["analysis_id"], preferences_revision=1)
        state = aa.current_state(self.project)
        self.assertEqual(state["main_record"]["analysis_id"], record["analysis_id"])
        self.assertTrue(state["source_fresh"])
        self.assertIsNone(state["vocal_record"])
        self.assertEqual(len(state["history"]), 1)

    def test_job_record_has_process_identity(self):
        record = aa.write_job_record(
            self.project,
            analysis_id="main_" + "a" * 64,
            status="running",
            pid=os.getpid(),
            source_hashes={"main_audio_sha256": "a" * 64},
        )
        self.assertEqual(record["pid"], os.getpid())
        self.assertEqual(record["process_group_id"], os.getpgid(os.getpid()))
        self.assertIsNotNone(record["process_start_time"])
        loaded = aa.read_job_record(self.project, "main_" + "a" * 64)
        self.assertEqual(loaded["status"], "running")

    def test_no_torch_or_comfyui_import_at_module_load(self):
        code = (
            "import sys;"
            "import builder.audio_affect;"
            "assert 'torch' not in sys.modules, 'torch imported';"
            "assert 'comfy' not in sys.modules, 'comfy imported';"
            "assert 'folder_paths' not in sys.modules, 'folder_paths imported';"
            "print('clean')"
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("clean", result.stdout)


# ----------------------------------------------------------------------------------------------------------------------
# Vocal source resolution and join
# ----------------------------------------------------------------------------------------------------------------------

class VocalSourceTests(ProjectFixture):
    def test_approval_default_vocal_role_wins_then_first_lead(self):
        self.write_stem(name="lead.wav", role="lead_vocal", stem_id="lead")
        self.write_stem(name="backing.wav", role="backing_vocal", stem_id="backing", approval=True)
        chosen = aa.resolve_vocal_stem(self.project)
        self.assertEqual(chosen["stem_id"], "backing")
        self.assertEqual(chosen["role"], "backing_vocal")
        self.assertEqual(chosen["reason"], "approval.default_stem_id")

        timing_stems._save_manifest(
            self.project,
            {"version": 1, "stems": timing_stems.load_manifest(self.project)["stems"], "approval": None},
        )
        fallback = aa.resolve_vocal_stem(self.project)
        self.assertEqual(fallback["stem_id"], "lead")
        self.assertEqual(fallback["reason"], "first lead_vocal")

    def test_missing_vocal_stem_yields_a_reason(self):
        resolved = aa.resolve_vocal_stem(self.project)
        self.assertIsNone(resolved["stem_id"])
        self.assertIn("No vocal timing stem", resolved["reason"])

    def test_vocal_record_is_independent_and_main_id_survives_replacement(self):
        self.write_stem(name="lead.wav", role="lead_vocal", stem_id="lead")
        first = aa.analyze_project_audio(self.project, include_vocal=True, write=True)
        main_id = first["main"]["record"]["analysis_id"]
        vocal_id = first["vocal"]["record"]["analysis_id"]
        self.assertIsNotNone(vocal_id)

        # Replace the vocal audio: only the vocal identity changes.
        self.write_stem(name="lead.wav", role="lead_vocal", stem_id="lead", amplitude=0.7)
        second = aa.analyze_vocal(self.project)
        self.assertNotEqual(second["record"]["analysis_id"], vocal_id)
        self.assertEqual(aa.load_analysis_record(self.project, main_id)["analysis_id"], main_id)

    def test_vocal_join_requires_matching_main_hash(self):
        main = self.main_record(main_sha="a" * 64)
        vocal = self.vocal_record(main_sha="b" * 64, signal_windows=[signal_window(0, 1, 0.2)])
        scene_record = aa.aggregate_scenes(main, [{"scene_id": "s", "start": 0.0, "end": 2.0}], vocal_record=vocal)
        self.assertIsNone(scene_record["vocal_analysis_id"])
        self.assertIsNone(scene_record["scenes"][0]["local_intensity"]["vocal_activity_mean"])

        joined = self.vocal_record(main_sha="a" * 64, signal_windows=[signal_window(0, 1, 0.2)])
        scene_record = aa.aggregate_scenes(main, [{"scene_id": "s", "start": 0.0, "end": 2.0}], vocal_record=joined)
        self.assertEqual(scene_record["vocal_analysis_id"], joined["analysis_id"])


# ----------------------------------------------------------------------------------------------------------------------
# Scene aggregation
# ----------------------------------------------------------------------------------------------------------------------

class AggregationTests(ProjectFixture):
    def test_seconds_conversion_and_sorted_scene_hash(self):
        scenes = [
            {"scene_id": "b", "start": 1.234567, "end": 2.0},
            {"scene_id": "a", "start": 0.1, "end": 1.0},
        ]
        normalized = aa.normalize_scenes(scenes)
        self.assertEqual(normalized[0]["start_us"], 1_234_567)
        self.assertEqual(normalized[1]["start_us"], 100_000)
        self.assertEqual(
            aa.scene_ranges_sha256(scenes),
            aa.scene_ranges_sha256(list(reversed(scenes))),
        )

    def test_partial_overlap_is_overlap_weighted(self):
        windows = [
            context_window(0, 20, 3.0, 4.0),
            context_window(0, 10, 7.0, 8.0),
        ]
        record = self.main_record(context_windows=windows)
        result = aa.aggregate_scenes(record, [{"scene_id": "s", "start": 0.0, "end": 20.0}])
        context = result["scenes"][0]["context"]
        self.assertAlmostEqual(context["valence_native_mean"], (3 * 20 + 7 * 10) / 30.0, places=6)
        self.assertEqual(context["valence_native_range"], [3.0, 7.0])
        self.assertEqual(context["overlap_window_count"], 2)
        self.assertEqual(result["scenes"][0]["coverage"]["context_ratio"], 1.0)

    def test_zero_overlap_returns_insufficient_coverage_not_zero_emotion(self):
        record = self.main_record(context_windows=[context_window(0, 30, 3.0, 6.0)])
        result = aa.aggregate_scenes(record, [{"scene_id": "s", "start": 100.0, "end": 110.0}])
        scene = result["scenes"][0]
        self.assertEqual(scene["context"]["status"], "insufficient_coverage")
        self.assertIsNone(scene["context"]["valence_native_mean"])
        self.assertIsNone(scene["context"]["arousal_native_mean"])
        self.assertEqual(scene["context"]["mood_scores_weighted"], {})
        self.assertEqual(scene["local_intensity"]["trend"], "insufficient_context")
        self.assertEqual(scene["coverage"]["quality"], "insufficient_coverage")

    def test_short_scene_does_not_fabricate_a_modeled_trend(self):
        record = self.main_record(context_windows=[context_window(0, 30, 3.0, 6.0)])
        result = aa.aggregate_scenes(record, [{"scene_id": "short", "start": 0.0, "end": 2.0}])
        context = result["scenes"][0]["context"]
        self.assertEqual(context["status"], "ok")
        self.assertEqual(context["valence_trend"], "insufficient_context")
        self.assertEqual(context["trend_window_count"], 0)
        self.assertIn("No modeled within-scene trend", result["scenes"][0]["observation_text"])

    def test_three_centers_are_required_for_a_modeled_trend(self):
        two_windows = [
            context_window(0, 2.5, 3.0, 3.0),
            context_window(2.5, 5.0, 7.0, 7.0),
        ]
        result = aa.aggregate_scenes(self.main_record(context_windows=two_windows), [{"scene_id": "s", "start": 0.0, "end": 5.0}])
        self.assertEqual(result["scenes"][0]["context"]["valence_trend"], "insufficient_context")

        three_windows = [
            context_window(0, 1.5, 3.0, 3.0),
            context_window(1.5, 3.0, 5.0, 5.0),
            context_window(3.0, 5.0, 7.0, 7.0),
        ]
        result = aa.aggregate_scenes(self.main_record(context_windows=three_windows), [{"scene_id": "s", "start": 0.0, "end": 5.0}])
        self.assertEqual(result["scenes"][0]["context"]["valence_trend"], "rising")

    def test_rising_falling_mixed_stable_and_native_normalization(self):
        scene = [{"scene_id": "s", "start": 0.0, "end": 6.0}]
        cases = {
            "rising": [3, 3, 3, 7, 7, 7],
            "falling": [7, 7, 7, 3, 3, 3],
            "mixed": [3, 7, 3, 7, 3, 7],
            "stable": [5, 5, 5, 5, 5, 5],
        }
        for expected, values in cases.items():
            result = aa.aggregate_scenes(self.main_record(context_windows=tiled_context(values, 1.0)), scene)
            context = result["scenes"][0]["context"]
            self.assertEqual(context["valence_trend"], expected, values)
            # Native values stay native; normalized values are display-only.
            self.assertAlmostEqual(context["valence_native_mean"], sum(values) / len(values), places=6)
        rising = aa.aggregate_scenes(self.main_record(context_windows=tiled_context([3, 3, 3, 7, 7, 7], 1.0)), scene)
        self.assertAlmostEqual(rising["scenes"][0]["context"]["valence_endpoint_delta"], 1.0, places=6)

    def test_context_ratio_does_not_double_count_overlapping_windows(self):
        windows = [context_window(0, 10, 5.0, 5.0), context_window(5, 15, 5.0, 5.0)]
        result = aa.aggregate_scenes(self.main_record(context_windows=windows), [{"scene_id": "s", "start": 0.0, "end": 15.0}])
        self.assertEqual(result["scenes"][0]["coverage"]["context_ratio"], 1.0)

    def test_local_trend_requires_signal_ratio(self):
        scene = [{"scene_id": "s", "start": 0.0, "end": 4.0}]
        partial = [signal_window(index * 0.5, index * 0.5 + 1.0, 0.1 + index * 0.1) for index in range(4)]
        result = aa.aggregate_scenes(self.main_record(signal_windows=partial), scene)
        self.assertLess(result["scenes"][0]["coverage"]["signal_ratio"], 0.8)
        self.assertEqual(result["scenes"][0]["local_intensity"]["trend"], "insufficient_context")

        full = [signal_window(index * 0.5, index * 0.5 + 1.0, 0.1 + index * 0.1) for index in range(8)]
        result = aa.aggregate_scenes(self.main_record(signal_windows=full), scene)
        self.assertEqual(result["scenes"][0]["coverage"]["signal_ratio"], 1.0)
        local = result["scenes"][0]["local_intensity"]
        self.assertEqual(local["trend"], "rising")
        self.assertIsNotNone(local["first_third_median"])
        self.assertIsNotNone(local["last_third_median"])
        self.assertGreater(local["last_third_median"], local["first_third_median"])

    def test_mood_distribution_is_weighted_and_top_three_exposed(self):
        moods = {"a": 0.1, "b": 0.9, "c": 0.5, "d": 0.7}
        record = self.main_record(context_windows=[context_window(0, 10, 5.0, 5.0, moods)])
        result = aa.aggregate_scenes(record, [{"scene_id": "s", "start": 0.0, "end": 10.0}])
        context = result["scenes"][0]["context"]
        self.assertEqual(set(context["mood_scores_weighted"]), {"a", "b", "c", "d"})
        self.assertEqual([entry["label"] for entry in context["mood_top"]], ["b", "d", "c"])

    def test_scene_record_shape_and_revision(self):
        record = self.main_record(context_windows=[context_window(0, 4, 5.0, 5.0)], signal_windows=[signal_window(0, 1, 0.2)])
        result = aa.aggregate_scenes(record, aa.scenes_from_session(self.project), scene_revision=aa.session_scene_revision(self.project))
        self.assertEqual(
            set(result),
            {"schema_version", "main_analysis_id", "vocal_analysis_id", "scene_revision", "scene_ranges_sha256", "scenes"},
        )
        self.assertEqual(result["scene_revision"], 7)
        self.assertEqual([scene["scene_id"] for scene in result["scenes"]], ["seg_one", "seg_two"])
        self.assertRegex(result["scene_ranges_sha256"], r"^[0-9a-f]{64}$")

    def test_observation_text_is_uncertain_and_not_a_feeling_claim(self):
        record = self.main_record(
            context_windows=tiled_context([3, 3, 3, 4, 4, 5], 1.0),
            signal_windows=[signal_window(index * 0.5, index * 0.5 + 1.0, 0.1 + index * 0.05) for index in range(12)],
        )
        result = aa.aggregate_scenes(record, [{"scene_id": "s", "start": 0.0, "end": 6.0}])
        text = result["scenes"][0]["observation_text"]
        self.assertIn("estimated, non-binding", text)
        self.assertNotIn("singer", text.lower())
        self.assertNotIn("audience", text.lower())
        self.assertNotIn("feels", text.lower())

    def test_payload_range_mismatch_drops_evidence(self):
        record = self.main_record(context_windows=[context_window(0, 4, 5.0, 5.0)], signal_windows=[signal_window(0, 1, 0.2)])
        scene_record = aa.aggregate_scenes(record, [{"scene_id": "s", "start": 0.0, "end": 4.0}])
        matching = aa.filter_scene_affect(scene_record, [{"scene_id": "s", "start": 0.0, "end": 4.0}])
        self.assertTrue(matching["complete"])
        self.assertEqual(len(matching["scenes"]), 1)

        moved = aa.filter_scene_affect(scene_record, [{"scene_id": "s", "start": 0.0, "end": 5.0}])
        self.assertFalse(moved["complete"])
        self.assertEqual(moved["scenes"], [])
        self.assertEqual(moved["dropped_scene_ids"], ["s"])

    def test_scene_realignment_reaggregates_without_a_provider_call(self):
        record = self.main_record(
            context_windows=tiled_context([3, 4, 5, 6, 7, 8], 1.0),
            signal_windows=[signal_window(index * 0.5, index * 0.5 + 1.0, 0.1 + index * 0.05) for index in range(12)],
        )
        with patch.object(signal_provider, "analyze_signal", side_effect=AssertionError("provider rerun")):
            first = aa.aggregate_scenes(record, [{"scene_id": "a", "start": 0.0, "end": 3.0}])
            second = aa.aggregate_scenes(record, [{"scene_id": "a", "start": 0.0, "end": 4.0}])
        self.assertNotEqual(first["scene_ranges_sha256"], second["scene_ranges_sha256"])
        self.assertEqual(first["main_analysis_id"], second["main_analysis_id"])

    def test_build_scene_affect_uses_saved_scene_revision_and_is_disposable(self):
        result = aa.analyze_project_audio(self.project, include_vocal=False, write=True)
        scene_record = aa.build_scene_affect(self.project)
        self.assertEqual(scene_record["scene_revision"], 7)
        self.assertEqual(scene_record["main_analysis_id"], result["main"]["record"]["analysis_id"])
        path = aa.scene_affect_path(self.project, scene_record)
        self.assertTrue(os.path.isfile(path))
        # A scene view is disposable: rewriting the same ranges is allowed.
        aa.save_scene_affect(self.project, scene_record)
        self.assertTrue(os.path.isfile(path))

    def test_analysis_writes_only_inside_affect(self):
        before = {}
        for root, _dirs, files in os.walk(self.project):
            for name in files:
                path = os.path.join(root, name)
                if os.path.abspath(path).startswith(aa.affect_folder(self.project)):
                    continue
                before[os.path.relpath(path, self.project)] = sha256_file(path)
        aa.analyze_project_audio(self.project, include_vocal=False, write=True)
        after = {}
        for root, _dirs, files in os.walk(self.project):
            for name in files:
                path = os.path.join(root, name)
                if os.path.abspath(path).startswith(aa.affect_folder(self.project)):
                    continue
                after[os.path.relpath(path, self.project)] = sha256_file(path)
        self.assertEqual(before, after)
        # The session is byte-identical and no affect record was written outside the affect folder.
        self.assertTrue(after)


class RegressionTests(ProjectFixture):
    def test_missing_selected_vocal_stem_promotes_main_only_with_reason(self):
        stem = self.write_stem(name="lead.wav", role="lead_vocal", stem_id="lead")
        os.unlink(stem["file_path"])
        result = aa.analyze_project_audio(self.project, include_vocal=True, write=True)
        self.assertIsNone(result["vocal"]["record"])
        self.assertIn("missing", result["vocal"]["reason"].lower())
        current = aa.load_current(self.project)
        self.assertIsNotNone(current["main_analysis_id"])
        self.assertIsNone(current["vocal_analysis_id"])
        self.assertTrue(os.path.isfile(aa.analysis_path(self.project, current["main_analysis_id"])))
        self.assertEqual(aa.list_analysis_records(self.project, kind="vocal"), [])

    def test_stale_manifest_hash_is_skipped_not_measured(self):
        stem = self.write_stem(name="lead.wav", role="lead_vocal", stem_id="lead")
        write_wav(stem["file_path"], 4.0, amplitude=0.8)  # bytes changed, manifest hash stale
        result = aa.analyze_project_audio(self.project, include_vocal=True, write=True)
        self.assertIsNone(result["vocal"]["record"])
        self.assertIn("source_hash", result["vocal"]["reason"])
        self.assertIsNone(aa.load_current(self.project)["vocal_analysis_id"])
        self.assertEqual(aa.list_analysis_records(self.project, kind="vocal"), [])

    def test_mid_run_main_change_promotes_nothing(self):
        original = signal_provider.analyze_signal

        def mutate_after_measure(path, **kwargs):
            measured = original(path, **kwargs)
            if path == self.main_audio:
                write_wav(self.main_audio, 4.0, amplitude=0.9)
            return measured

        with patch.object(signal_provider, "analyze_signal", side_effect=mutate_after_measure):
            with self.assertRaises(aa.AudioAffectError) as caught:
                aa.analyze_project_audio(self.project, include_vocal=False, write=True)
        self.assertEqual(caught.exception.code, "SOURCE_CHANGED")
        self.assertEqual(aa.list_analysis_records(self.project), [])
        self.assertIsNone(aa.load_current(self.project)["main_analysis_id"])

    def test_mid_run_main_change_during_vocal_measurement_aborts_before_promotion(self):
        stem = self.write_stem(name="lead.wav", role="lead_vocal", stem_id="lead")
        old = self.main_record(main_sha="9" * 64)
        aa.write_analysis_record(self.project, old)
        aa.save_current(self.project, main_analysis_id=old["analysis_id"], preferences_revision=0)
        before_records = {record["analysis_id"] for record in aa.list_analysis_records(self.project)}
        original = signal_provider.analyze_signal

        def mutate_main_after_vocal_measure(path, **kwargs):
            measured = original(path, **kwargs)
            if path == stem["file_path"]:
                write_wav(self.main_audio, 4.0, amplitude=0.82)
            return measured

        with patch.object(signal_provider, "analyze_signal", side_effect=mutate_main_after_vocal_measure):
            with self.assertRaises(aa.AudioAffectError) as caught:
                aa.analyze_project_audio(self.project, include_vocal=True, write=True)
        self.assertEqual(caught.exception.code, "SOURCE_CHANGED")
        current = aa.load_current(self.project)
        self.assertEqual(current["main_analysis_id"], old["analysis_id"])
        self.assertIsNone(current["vocal_analysis_id"])
        after_records = {record["analysis_id"] for record in aa.list_analysis_records(self.project)}
        self.assertEqual(after_records, before_records)

    def test_mid_run_vocal_change_promotes_main_only(self):
        stem = self.write_stem(name="lead.wav", role="lead_vocal", stem_id="lead")
        original = signal_provider.analyze_signal

        def mutate_vocal_after_measure(path, **kwargs):
            measured = original(path, **kwargs)
            if path == stem["file_path"]:
                write_wav(stem["file_path"], 4.0, amplitude=0.95)
            return measured

        with patch.object(signal_provider, "analyze_signal", side_effect=mutate_vocal_after_measure):
            result = aa.analyze_project_audio(self.project, include_vocal=True, write=True)
        self.assertIsNone(result["vocal"]["record"])
        self.assertIn("changed", result["vocal"]["reason"].lower())
        self.assertIsNotNone(aa.load_current(self.project)["main_analysis_id"])
        self.assertIsNone(aa.load_current(self.project)["vocal_analysis_id"])
        self.assertEqual(aa.list_analysis_records(self.project, kind="vocal"), [])

    def test_main_signal_error_maps_to_audio_affect_error_and_promotes_nothing(self):
        with patch.object(signal_provider, "analyze_signal", side_effect=signal_provider.SignalError("bad wav")):
            with self.assertRaises(aa.AudioAffectError) as caught:
                aa.analyze_main(self.project)
        self.assertEqual(caught.exception.code, "AUDIO_SIGNAL_FAILED")
        self.assertEqual(aa.list_analysis_records(self.project), [])

    def test_invalid_non_wav_bytes_fail_to_decode_without_a_record(self):
        fake = os.path.join(self.audio_dir, "main.mp3")
        with open(fake, "wb") as handle:
            handle.write(b"not really audio")
        self.write_session(audio_path=fake)
        with patch.object(timing_stems, "_probe_audio", return_value={"duration_seconds": 1.0, "sample_rate": 8000}):
            with self.assertRaises(aa.AudioAffectError) as caught:
                aa.analyze_main(self.project)
        self.assertEqual(caught.exception.code, "AUDIO_DECODE_FAILED")
        self.assertEqual(aa.list_analysis_records(self.project), [])
        tmp = os.path.join(aa.affect_folder(self.project), aa.TMP_DIR_NAME)
        self.assertFalse(os.path.isdir(tmp) and os.listdir(tmp), "a failed decode leaves no temp folder")

    def test_missing_arousal_is_reported_not_neutralized(self):
        record = self.main_record(context_windows=[context_window(0, 4, 4.0, None)])
        result = aa.aggregate_scenes(record, [{"scene_id": "s", "start": 0.0, "end": 4.0}])
        context = result["scenes"][0]["context"]
        text = result["scenes"][0]["observation_text"]
        self.assertIsNone(context["arousal_native_mean"])
        self.assertIn("arousal activity unavailable", text)
        self.assertNotIn("mid-activity", text)

    def test_error_status_vocal_is_not_joined_or_pointed_at(self):
        main = self.main_record(main_sha="a" * 64)
        vocal = self.vocal_record(main_sha="a" * 64, signal_windows=[signal_window(0, 1, 0.2)])
        vocal["status"] = "error"
        aa.write_analysis_record(self.project, main)
        aa.write_analysis_record(self.project, vocal)
        aa.save_current(
            self.project,
            main_analysis_id=main["analysis_id"],
            vocal_analysis_id=vocal["analysis_id"],
            preferences_revision=0,
        )
        state = aa.current_state(self.project)
        self.assertFalse(state["vocal_joined"])
        result = aa.aggregate_scenes(main, [{"scene_id": "s", "start": 0.0, "end": 2.0}], vocal_record=vocal)
        self.assertIsNone(result["vocal_analysis_id"])
        self.assertIsNone(result["scenes"][0]["local_intensity"]["vocal_activity_mean"])

    def test_include_vocal_toggle_clears_pointer_but_keeps_history(self):
        self.write_stem(name="lead.wav", role="lead_vocal", stem_id="lead")
        first = aa.analyze_project_audio(self.project, include_vocal=True, write=True)
        main_id = first["main"]["record"]["analysis_id"]
        self.assertIsNotNone(aa.load_current(self.project)["vocal_analysis_id"])
        second = aa.analyze_project_audio(self.project, include_vocal=False, write=True)
        self.assertEqual(second["main"]["record"]["analysis_id"], main_id)
        self.assertIsNone(aa.load_current(self.project)["vocal_analysis_id"])
        self.assertEqual(len(aa.list_analysis_records(self.project, kind="vocal")), 1)

    def test_main_and_vocal_pruning_are_independent(self):
        source_hash = "1" * 64
        stem_hash = "2" * 64
        vocal_base = self.vocal_record(main_sha=source_hash, stem_sha=stem_hash)
        for index in range(21):
            provider = aa._provider_descriptor()
            provider["version"] = f"vocal-prune-{index:02d}"
            record = copy.deepcopy(vocal_base)
            record["provider"] = provider
            record["analysis_id"] = "vocal_" + aa._sha256_canonical(
                aa._vocal_identity(source_hash, stem_hash, "lead-vocal", "lead_vocal", provider)
            )
            record["created_at"] = f"2026-03-01T00:{index:02d}:00Z"
            aa.write_analysis_record(self.project, record)
        main_base = self.main_record(main_sha=source_hash)
        for index in range(21):
            provider = aa._provider_descriptor()
            provider["version"] = f"main-prune-{index:02d}"
            record = copy.deepcopy(main_base)
            record["provider"] = provider
            record["analysis_id"] = "main_" + aa._sha256_canonical(
                aa._main_identity(source_hash, provider)
            )
            record["created_at"] = f"2026-03-02T00:{index:02d}:00Z"
            aa.write_analysis_record(self.project, record)
        self.assertEqual(len(aa.list_analysis_records(self.project, kind="main")), 20)
        self.assertEqual(len(aa.list_analysis_records(self.project, kind="vocal")), 20)

    def test_scene_views_drop_dangling_and_keep_current(self):
        main_a = self.main_record(main_sha="3" * 64)
        main_b = self.main_record(main_sha="4" * 64)
        aa.write_analysis_record(self.project, main_a)
        aa.write_analysis_record(self.project, main_b)
        aa.save_current(self.project, main_analysis_id=main_a["analysis_id"], preferences_revision=0)
        view_a = aa.aggregate_scenes(main_a, [{"scene_id": "s", "start": 0.0, "end": 1.0}])
        view_b = aa.aggregate_scenes(main_b, [{"scene_id": "s", "start": 0.0, "end": 1.0}])
        path_a = aa.save_scene_affect(self.project, view_a)["path"]
        path_b = aa.save_scene_affect(self.project, view_b)["path"]
        os.unlink(aa.analysis_path(self.project, main_b["analysis_id"]))
        aa.save_scene_affect(self.project, view_a)
        self.assertTrue(os.path.isfile(path_a))
        self.assertFalse(os.path.isfile(path_b))

    def test_scene_realignments_are_capped(self):
        main = self.main_record(main_sha="5" * 64)
        aa.write_analysis_record(self.project, main)
        aa.save_current(self.project, main_analysis_id=main["analysis_id"], preferences_revision=0)
        for index in range(8):
            view = aa.aggregate_scenes(main, [{"scene_id": "s", "start": 0.0, "end": 1.0 + index}])
            aa.save_scene_affect(self.project, view)
        folder = os.path.join(aa.affect_folder(self.project), "scenes")
        self.assertLessEqual(len([name for name in os.listdir(folder) if name.endswith(".json")]), aa.MAX_SCENE_VIEWS_PER_ANALYSIS)

    def test_current_prefix_and_scene_hash_validation(self):
        with self.assertRaises(aa.AudioAffectError) as caught:
            aa.save_current(self.project, main_analysis_id="vocal_" + "a" * 64)
        self.assertEqual(caught.exception.code, "INVALID_ANALYSIS_ID")
        with self.assertRaises(aa.AudioAffectError) as caught:
            aa.save_current(self.project, vocal_analysis_id="main_" + "a" * 64)
        self.assertEqual(caught.exception.code, "INVALID_ANALYSIS_ID")
        main = self.main_record(main_sha="6" * 64)
        view = aa.aggregate_scenes(main, [{"scene_id": "s", "start": 0.0, "end": 1.0}])
        view["scene_ranges_sha256"] = "not-a-hash"
        with self.assertRaises(aa.AudioAffectError) as caught:
            aa.scene_affect_path(self.project, view)
        self.assertEqual(caught.exception.code, "INVALID_SCENE_RECORD")

    def test_load_current_drops_wrong_prefix(self):
        folder = aa.affect_folder(self.project, create=True)
        with open(os.path.join(folder, "current.json"), "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "main_analysis_id": "vocal_" + "a" * 64,
                    "vocal_analysis_id": "main_" + "b" * 64,
                    "preferences_revision": 1,
                },
                handle,
            )
        current = aa.load_current(self.project)
        self.assertIsNone(current["main_analysis_id"])
        self.assertIsNone(current["vocal_analysis_id"])

    def test_duplicate_scene_ids_are_rejected(self):
        with self.assertRaises(aa.AudioAffectError) as caught:
            aa.normalize_scenes(
                [
                    {"scene_id": "same", "start_us": 0, "end_us": 1},
                    {"scene_id": "same", "start_us": 1, "end_us": 2},
                ]
            )
        self.assertEqual(caught.exception.code, "INVALID_SCENES")

    def test_model_provider_preference_never_silently_runs_local_signal(self):
        absent = os.path.join(self._tmp.name, "absent-provider-manifest.json")
        with patch.dict(os.environ, {"VRGDG_AUDIO_AFFECT_MUSIC2EMO_MANIFEST": absent}):
            prefs = aa.save_preferences(self.project, {"provider_id": "music2emo"})
            with self.assertRaises(aa.AudioAffectError) as caught:
                aa.analyze_project_audio(self.project, preferences=prefs, include_vocal=False)
            self.assertEqual(caught.exception.code, "PROVIDER_UNAVAILABLE")
            self.assertIn("manifest", caught.exception.message.lower())

            prefs = aa.save_preferences(self.project, {"provider_id": "local_signal"})
            result = aa.analyze_project_audio(self.project, preferences=prefs, include_vocal=False)
            self.assertEqual(result["main"]["record"]["provider"]["id"], "local_signal")
            self.assertNotIn("selected_provider_id", result["main"]["record"]["provider"])

            with self.assertRaises(aa.AudioAffectError) as caught:
                aa.build_main_record(self.source(), signal_windows=[], provider_id="music2emo")
            self.assertEqual(caught.exception.code, "PROVIDER_UNAVAILABLE")

        bad = self.main_record()
        bad["provider"]["id"] = "bogus"
        bad["analysis_id"] = aa.main_analysis_id(
            bad["source"]["main_audio_sha256"],
            bad["provider"],
            bad["signal_analysis"],
        )
        with self.assertRaises(aa.AudioAffectError) as caught:
            aa.write_analysis_record(self.project, bad)
        self.assertEqual(caught.exception.code, "UNSUPPORTED_PROVIDER")

    def test_available_model_adds_context_and_keeps_local_signal(self):
        self.write_stem(name="lead.wav", role="lead_vocal", stem_id="lead")
        prefs = aa.save_preferences(self.project, {"provider_id": "music2emo"})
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
        modeled = {
            "provider": descriptor,
            "context_windows": [context_window(0, 4, 6.25, 7.5, moods={"energetic": 0.8})],
            "warnings": ["static estimate"],
            "errors": [],
        }
        adapter = Mock()
        def run_model(*_args, **kwargs):
            self._model_tmp = kwargs["output_dir"]
            self.assertTrue(os.path.isdir(self._model_tmp))
            return modeled
        adapter.run_context_analysis.side_effect = run_model
        with patch.object(aa.provider_registry, "catalog_entry", return_value={"available": True}), \
                patch.object(aa.provider_registry, "model_module", return_value=adapter), \
                patch.object(aa.provider_registry, "descriptor", return_value=descriptor):
            result = aa.analyze_project_audio(self.project, preferences=prefs, include_vocal=True)
        record = result["main"]["record"]
        self.assertEqual(record["provider"]["id"], "music2emo")
        self.assertEqual(record["context_windows"], modeled["context_windows"])
        self.assertTrue(record["signal_windows"])
        self.assertIn("static estimate", record["warnings"])
        vocal = result["vocal"]["record"]
        self.assertEqual(vocal["provider"]["id"], "local_signal")
        self.assertEqual(vocal["provider"]["selected_provider_id"], "music2emo")
        self.assertEqual(vocal["context_windows"], [])
        adapter.run_context_analysis.assert_called_once()
        call = adapter.run_context_analysis.call_args
        self.assertEqual(call.args[0], self.main_audio)
        self.assertEqual(call.args[1], 4_000_000)
        self.assertFalse(os.path.exists(self._model_tmp))

    def test_model_abstention_marks_partial_record_and_keeps_valid_windows(self):
        write_wav(self.main_audio, 12.0)
        self.write_session()
        prefs = aa.save_preferences(self.project, {"provider_id": "music2emo"})
        descriptor = {
            "id": "music2emo", "version": "1.0", "code_revision": "a" * 40,
            "artifact_sha256": "b" * 64, "label_taxonomy_sha256": "c" * 64,
            "execution": "cpu", "dimensional_label_scope": "static-model-estimate",
            "window_us": 30_000_000, "hop_us": 5_000_000,
            "min_support_us": 5_000_000, "input_sample_rate": 24_000,
        }
        invalid = {
            "start_us": 5_000_000, "end_us": 35_000_000,
            "support_start_us": 5_000_000, "support_end_us": 12_000_000,
            "pad_us": 23_000_000, "context": {}, "coverage": {"valid_model_frames": 0},
        }
        adapter = Mock()
        adapter.run_context_analysis.return_value = {
            "provider": descriptor,
            "context_windows": [context_window(0, 5, 5.5, 6.5), invalid],
            "warnings": ["Window 1 was not inferred: VA outside the native 1-9 scale."],
            "errors": [],
        }
        with patch.object(aa, "_provider_descriptor", return_value=descriptor), \
                patch.object(aa.provider_registry, "catalog_entry", return_value={"available": True}), \
                patch.object(aa.provider_registry, "model_module", return_value=adapter):
            result = aa.analyze_project_audio(self.project, preferences=prefs, include_vocal=False)
        record = result["main"]["record"]
        self.assertEqual(record["status"], "partial")
        self.assertEqual(record["context_windows"][0]["coverage"]["valid_model_frames"], 1)
        self.assertEqual(record["context_windows"][1]["coverage"]["valid_model_frames"], 0)
        self.assertEqual(record["context_windows"][1]["context"], {})
        self.assertTrue(record["signal_windows"])
        self.assertIn("outside the native 1-9 scale", record["warnings"][0])

    def test_model_execution_identity_mismatch_promotes_nothing(self):
        prefs = aa.save_preferences(self.project, {"provider_id": "music2emo"})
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
            "provider": {**descriptor, "artifact_sha256": "e" * 64},
            "context_windows": [],
            "warnings": [],
            "errors": [],
        }
        with patch.object(aa.provider_registry, "catalog_entry", return_value={"available": True}), \
                patch.object(aa.provider_registry, "model_module", return_value=adapter), \
                patch.object(aa.provider_registry, "descriptor", return_value=descriptor):
            with self.assertRaises(aa.AudioAffectError) as caught:
                aa.analyze_project_audio(self.project, preferences=prefs, include_vocal=False)
        self.assertEqual(caught.exception.code, "PROVIDER_IDENTITY_CHANGED")
        self.assertEqual(aa.list_analysis_records(self.project), [])
        self.assertIsNone(aa.load_current(self.project)["main_analysis_id"])

    def test_expected_analysis_id_mismatch_is_rejected_before_promotion(self):
        with self.assertRaises(aa.AudioAffectError) as caught:
            aa.analyze_project_audio(
                self.project,
                include_vocal=False,
                expected_analysis_id="main_" + "0" * 64,
            )
        self.assertEqual(caught.exception.code, "ANALYSIS_ID_CHANGED")
        self.assertEqual(aa.list_analysis_records(self.project), [])
        self.assertIsNone(aa.load_current(self.project)["main_analysis_id"])

    def test_signal_artifact_includes_provider_source_bytes(self):
        original = aa.signal_artifact_sha256()
        with tempfile.NamedTemporaryFile("wb", delete=False) as handle:
            handle.write(b"different signal source")
            changed_path = handle.name
        try:
            with patch.object(signal_provider, "__file__", changed_path):
                self.assertNotEqual(aa.signal_artifact_sha256(), original)
        finally:
            os.unlink(changed_path)

    def test_custom_signal_window_is_carried_into_identity(self):
        measured = signal_provider.analyze_signal(self.main_audio, window_us=2_000_000, hop_us=1_000_000)
        record = aa.build_main_record(
            self.source(),
            signal_windows=measured["signal_windows"],
            signal_analysis=measured["signal_analysis"],
        )
        default = self.main_record()
        self.assertEqual(record["signal_analysis"]["window_us"], 2_000_000)
        self.assertEqual(record["provider"]["window_us"], 2_000_000)
        self.assertNotEqual(record["analysis_id"], default["analysis_id"])
        self.assertTrue(aa.write_analysis_record(self.project, record)["created"])

    def test_malformed_schema_is_skipped_and_state_survives(self):
        record = self.main_record()
        path = aa.analysis_path(self.project, record["analysis_id"])
        os.makedirs(os.path.dirname(path), exist_ok=True)
        malformed = copy.deepcopy(record)
        malformed["schema_version"] = "not-an-int"
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(malformed, handle)
        aa.save_current(self.project, main_analysis_id=record["analysis_id"], preferences_revision=0)
        self.assertEqual(aa.list_analysis_records(self.project), [])
        state = aa.current_state(self.project)
        self.assertIsNone(state["main_record"])
        self.assertTrue(state["main_error"])
        newer = self.main_record(main_sha="7" * 64)
        self.assertTrue(aa.write_analysis_record(self.project, newer)["created"])
        self.assertEqual(len(aa.list_analysis_records(self.project)), 1)

    def test_validate_record_schema_error_is_audio_affect_error(self):
        record = self.main_record()
        record["schema_version"] = "not-an-int"
        with self.assertRaises(aa.AudioAffectError) as caught:
            aa._validate_record(record)
        self.assertEqual(caught.exception.code, "INVALID_RECORD")
        future = self.main_record()
        future["schema_version"] = 999
        with self.assertRaises(aa.AudioAffectError):
            aa._validate_record(future)

    def test_source_fresh_false_when_record_hash_does_not_match(self):
        record = self.main_record(main_sha="8" * 64)
        aa.write_analysis_record(self.project, record)
        aa.save_current(self.project, main_analysis_id=record["analysis_id"], preferences_revision=0)
        self.assertFalse(aa.current_state(self.project)["source_fresh"])

    def test_affect_folder_rejects_symlink_escape(self):
        project = os.path.join(self._tmp.name, "symlink_project")
        outside = os.path.join(self._tmp.name, "outside_affect")
        os.makedirs(project)
        os.makedirs(outside)
        os.symlink(outside, os.path.join(project, "project_audio"))
        with self.assertRaises(aa.AudioAffectError) as caught:
            aa.affect_folder(project, create=True)
        self.assertEqual(caught.exception.code, "PROJECT_UNSAFE")

    def test_signal_supports_24bit_stereo(self):
        path = write_wav_24_stereo(os.path.join(self._tmp.name, "stereo24.wav"), 1.0, amplitude=0.4)
        result = signal_provider.analyze_signal(path)
        self.assertEqual(len(result["signal_windows"]), 2)
        self.assertAlmostEqual(result["signal_windows"][0]["local"]["rms"], 0.4 / math.sqrt(2.0), places=2)

    def test_exact_trend_boundaries(self):
        rising = aa.aggregate_scenes(
            self.main_record(context_windows=tiled_context([5, 5, 5, 5, 5.6001, 5.6001], 1.0)),
            [{"scene_id": "s", "start": 0.0, "end": 6.0}],
        )
        self.assertEqual(rising["scenes"][0]["context"]["valence_trend"], "rising")
        mixed = aa.aggregate_scenes(
            self.main_record(context_windows=tiled_context([4.5, 5.5, 4.5, 5.5, 4.5, 5.5], 1.0)),
            [{"scene_id": "s", "start": 0.0, "end": 6.0}],
        )
        self.assertEqual(mixed["scenes"][0]["context"]["valence_trend"], "mixed")

        windows = [
            context_window(index, index + 1, 3.0 + index, 3.0 + index)
            for index in range(4)
        ]
        ratio = aa.aggregate_scenes(
            self.main_record(context_windows=windows),
            [{"scene_id": "s", "start": 0.0, "end": 5.0}],
        )
        self.assertEqual(ratio["scenes"][0]["coverage"]["context_ratio"], 0.8)
        self.assertEqual(ratio["scenes"][0]["context"]["valence_trend"], "rising")

        signal_windows = [signal_window(index * 0.5, index * 0.5 + 1.0, 0.1 + index * 0.05) for index in range(7)]
        local = aa.aggregate_scenes(
            self.main_record(signal_windows=signal_windows),
            [{"scene_id": "s", "start": 0.0, "end": 5.0}],
        )
        self.assertEqual(local["scenes"][0]["coverage"]["signal_ratio"], 0.8)
        self.assertEqual(local["scenes"][0]["local_intensity"]["trend"], "rising")

    def test_padded_support_bounds_do_not_inflate_overlap_or_coverage(self):
        padded = context_window(0, 30, 3.0, 5.0, support=(0, 2.0))
        record = self.main_record(context_windows=[padded])
        result = aa.aggregate_scenes(record, [{"scene_id": "s", "start": 0.0, "end": 10.0}])
        scene = result["scenes"][0]
        self.assertEqual(scene["coverage"]["context_ratio"], 0.2)
        self.assertEqual(scene["context"]["overlap_window_count"], 1)
        self.assertAlmostEqual(scene["context"]["valence_native_mean"], 3.0, places=6)
        self.assertEqual(scene["context"]["trend_window_count"], 1)
        self.assertEqual(record["context_windows"][0]["start_us"], 0)
        self.assertEqual(record["context_windows"][0]["end_us"], 30_000_000)


if __name__ == "__main__":
    unittest.main()
