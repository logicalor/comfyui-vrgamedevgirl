"""Vocal mode evidence: immutable records, scene aggregation, staleness and the opt-in gate.

Synthetic projects, synthetic WAV files and an injected classifier. No Torch, no model, no download, no
ComfyUI, and no write to the session or the story layer. Run with::

    python -m pytest tests/test_audio_affect_speech.py -q
"""

import hashlib
import json
import math
import os
import subprocess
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
from builder.audio_affect_providers import contract  # noqa: E402
from builder.audio_affect_providers import smad  # noqa: E402


def write_wav(path, seconds=24.0, rate=8000, amplitude=0.2, frequency=440.0):
    import array
    import wave

    os.makedirs(os.path.dirname(path), exist_ok=True)
    frames = int(round(seconds * rate))
    samples = array.array("h")
    for index in range(frames):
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


SUNG = {"speech_noise": 0.02, "speech_music": 0.03, "singing_music": 0.92, "none": 0.03}
SPOKEN = {"speech_noise": 0.02, "speech_music": 0.90, "singing_music": 0.05, "none": 0.03}
NO_VOICE = {"speech_noise": 0.01, "speech_music": 0.01, "singing_music": 0.03, "none": 0.95}
#: Two speech labels share the mass, so the group wins while the single-label probability stays low.
LOW_CONFIDENCE_SPOKEN = {"speech_noise": 0.30, "speech_music": 0.35, "singing_music": 0.20, "none": 0.15}
#: A window the classifier cannot separate: sung and spoken mass at the same level.
AMBIGUOUS = {"speech_noise": 0.05, "speech_music": 0.45, "singing_music": 0.45, "none": 0.05}


def classifier_for(labels_by_second, *, invalid_seconds=()):
    """A fake classifier that returns a fixed class per whole second of the source."""

    def classify(path, duration_us):
        plan = smad.plan(int(duration_us))
        predictions = []
        for window in plan:
            second = window["start_us"] // 1_000_000
            if second in invalid_seconds:
                predictions.append(None)
                continue
            probabilities = labels_by_second.get(second, NO_VOICE)
            predictions.append({"probabilities": dict(probabilities)})
        return {
            "voice_windows": smad.voice_windows_from_predictions(predictions, plan),
            "warnings": ["synthetic"],
            "errors": [],
        }

    return classify


class VocalModeCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.project = os.path.join(self._tmp.name, "project")
        self.audio_dir = os.path.join(self.project, "project_audio")
        os.makedirs(self.audio_dir, exist_ok=True)
        self.main_audio = write_wav(os.path.join(self.audio_dir, "project_audio.wav"), 24.0)
        self.segments = [
            {"id": "seg_sung", "start": 0.0, "end": 8.0},
            {"id": "seg_spoken", "start": 8.0, "end": 16.0},
            {"id": "seg_no_voice", "start": 16.0, "end": 24.0},
        ]
        self.write_session()
        self._real_provider_descriptor = vm._provider_descriptor
        self._descriptor = patch.object(vm, "_provider_descriptor",
                                        side_effect=lambda: {"id": "smad", "version": "1.0", "test": True})
        self._descriptor.start()
        self.addCleanup(self._descriptor.stop)

    def write_session(self, audio_path=None, segments=None):
        data = {
            "audio_path": audio_path or self.main_audio,
            "builder_save_revision": 5,
            "segments": self.segments if segments is None else segments,
        }
        with open(os.path.join(self.project, "vrgdg_builder_session.json"), "w", encoding="utf-8") as handle:
            json.dump(data, handle)

    def session_bytes(self):
        with open(os.path.join(self.project, "vrgdg_builder_session.json"), "rb") as handle:
            return handle.read()

    def analyze(self, labels=None, *, invalid_seconds=()):
        labels = labels or {
            **{second: SUNG for second in range(0, 8)},
            **{second: SPOKEN for second in range(8, 16)},
            **{second: NO_VOICE for second in range(16, 24)},
        }
        return vm.analyze(self.project, classifier=classifier_for(labels, invalid_seconds=invalid_seconds))

    def scene(self, scene_id, start_us, end_us):
        return {"scene_id": scene_id, "start_us": start_us, "end_us": end_us}

    def entry_for(self, record, start_s, end_s, scene_id="scene"):
        return vm.scene_entry(record, self.scene(scene_id, int(start_s * 1_000_000), int(end_s * 1_000_000)))


class RecordTests(VocalModeCase):
    def test_padded_cues_are_stored_with_timing_dependent_identity(self):
        ranges = [{"start_us": 9_000_000, "end_us": 10_000_000}]
        timing = {"cues": ranges, "available": True}
        def run(path, duration, *, cue_ranges):
            result = classifier_for({0: SPOKEN})(path, duration)
            result['padded_cues'] = [dict(cue_ranges[0], padding_us=3_000_000,
                voice={'valid': True, 'mode': 'spoken', 'probability': 0.9, 'probabilities': SPOKEN})]
            return result
        with patch.object(vm, 'approved_cues', return_value=timing), patch.object(smad, 'run_voice_analysis', side_effect=run):
            result = vm.analyze(self.project)
        record = vm.load_record(self.project, result['record']['analysis_id'])
        self.assertEqual(vm.measure_range(record, 9_000_000, 10_000_000)['mode'], 'spoken')
        self.assertTrue(record['padded_cue_digest'])
        self.assertEqual(vm.measure_range(record, 9_000_000, 11_000_000)['status'], 'short_section')

    def test_analysis_writes_one_immutable_record_and_the_pointer(self):
        result = self.analyze()
        record = result["record"]
        self.assertTrue(result["created"])
        self.assertEqual(record["status"], "complete")
        self.assertTrue(record["analysis_id"].startswith("speech_"))
        self.assertTrue(os.path.isfile(vm.record_path(self.project, record["analysis_id"])))
        self.assertEqual(vm.load_current(self.project)["analysis_id"], record["analysis_id"])
        self.assertEqual(record["provider"]["id"], "smad")
        self.assertEqual(record["settings"]["provider_settings"]["labels"], list(smad.LABELS))

    def test_repeat_analysis_is_a_cache_hit(self):
        first = self.analyze()
        second = self.analyze()
        self.assertFalse(second["created"])
        self.assertEqual(first["record"]["analysis_id"], second["record"]["analysis_id"])

    def test_analysis_never_writes_the_session(self):
        before = self.session_bytes()
        self.analyze()
        self.assertEqual(before, self.session_bytes())

    def test_expected_hash_mismatch_is_refused(self):
        with self.assertRaises(aa.AudioAffectError) as caught:
            vm.analyze(self.project, expected_main_audio_sha256="0" * 64,
                       classifier=classifier_for({}))
        self.assertEqual(caught.exception.code, "SOURCE_CHANGED")
        self.assertEqual(vm.list_records(self.project), [])

    def test_source_change_during_analysis_is_refused(self):
        calls = {"count": 0}

        def rewrite_then_classify(path, duration_us):
            calls["count"] += 1
            write_wav(path, 24.0, frequency=880.0)
            return classifier_for({})(path, duration_us)

        with self.assertRaises(aa.AudioAffectError) as caught:
            vm.analyze(self.project, classifier=rewrite_then_classify)
        self.assertEqual(caught.exception.code, "SOURCE_CHANGED")
        self.assertEqual(vm.list_records(self.project), [])
        self.assertEqual(vm.load_current(self.project)["analysis_id"], "")

    def test_unavailable_provider_is_refused_before_any_work(self):
        with patch.dict(os.environ, {"VRGDG_AUDIO_AFFECT_SMAD_MANIFEST": "/nonexistent/smad.manifest.json"}), \
                patch.object(vm, "_provider_descriptor", self._real_provider_descriptor):
            with self.assertRaises(aa.AudioAffectError) as caught:
                vm.analyze(self.project)
        self.assertEqual(caught.exception.code, "PROVIDER_UNAVAILABLE")
        self.assertTrue(caught.exception.message.strip())
        self.assertEqual(vm.list_records(self.project), [])

    def test_a_provider_that_breaks_after_resolution_is_a_stable_error(self):
        """A late provider failure (not just an unavailable descriptor) must not leak a raw contract error."""
        from builder.audio_affect_providers import contract as provider_contract

        def broken(path, duration_us):
            raise provider_contract.ProviderContractError(
                provider_contract.PROVIDER_UNAVAILABLE, "The pinned provider interpreter is missing.")

        with self.assertRaises(aa.AudioAffectError) as caught:
            vm.analyze(self.project, classifier=broken)
        self.assertEqual(caught.exception.code, "PROVIDER_UNAVAILABLE")
        self.assertIn("interpreter is missing", caught.exception.message)
        self.assertEqual(vm.list_records(self.project), [], "nothing is recorded for a failed provider")

    def test_audio_shorter_than_one_window_is_refused(self):
        short = write_wav(os.path.join(self.audio_dir, "short.wav"), 3.0)
        self.write_session(audio_path=short)
        with self.assertRaises(aa.AudioAffectError) as caught:
            vm.analyze(self.project, classifier=classifier_for({}))
        self.assertEqual(caught.exception.code, "AUDIO_TOO_SHORT")

    def test_empty_classifier_output_is_refused(self):
        with self.assertRaises(aa.AudioAffectError) as caught:
            vm.analyze(self.project, classifier=lambda path, duration: {"voice_windows": []})
        self.assertEqual(caught.exception.code, "PROVIDER_OUTPUT_INVALID")
        self.assertEqual(vm.list_records(self.project), [])

    def test_decision_settings_change_the_identity(self):
        provider = {"id": "smad", "version": "1.0"}
        before = vm.vocal_mode_analysis_id("a" * 64, provider)
        with patch.object(vm, "MIN_SCENE_COVERAGE", 0.80):
            after = vm.vocal_mode_analysis_id("a" * 64, provider)
        self.assertNotEqual(before, after)

    def test_identity_rejects_a_record_whose_id_is_not_its_hash(self):
        result = self.analyze()
        record = dict(result["record"])
        record["analysis_id"] = "speech_" + "0" * 64
        with self.assertRaises(aa.AudioAffectError) as caught:
            vm.write_record(self.project, record)
        self.assertEqual(caught.exception.code, "INVALID_ANALYSIS_ID")

    def test_a_different_record_with_the_same_id_is_refused(self):
        result = self.analyze()
        record = result["record"]
        tampered = json.loads(json.dumps(record))
        tampered["settings"]["dominant_share"] = 0.99
        with self.assertRaises(aa.AudioAffectError) as caught:
            vm.write_record(self.project, tampered)
        self.assertEqual(caught.exception.code, "IMMUTABLE_RECORD")

    def test_record_path_rejects_a_malformed_id(self):
        with self.assertRaises(aa.AudioAffectError) as caught:
            vm.record_path(self.project, "../escape")
        self.assertEqual(caught.exception.code, "INVALID_ANALYSIS_ID")

    def test_store_requires_a_saved_session(self):
        other = os.path.join(self._tmp.name, "not-a-project")
        os.makedirs(other, exist_ok=True)
        with self.assertRaises(aa.AudioAffectError) as caught:
            vm.write_record(other, {"analysis_id": "speech_" + "0" * 64})
        self.assertIn(caught.exception.code, ("SESSION_MISSING", "PROJECT_MISSING", "INVALID_RECORD"))

    def test_history_is_pruned_to_the_newest_twenty(self):
        for index in range(21):
            with patch.object(vm, "SPEECH_ANALYSIS_VERSION", f"vocal-mode-test-{index}"):
                self.analyze()
        records = vm.list_records(self.project)
        self.assertEqual(len(records), vm.MAX_RECORDS_PER_SOURCE)
        self.assertIn(vm.load_current(self.project)["analysis_id"], {item["analysis_id"] for item in records})


class RecordRecoveryTests(VocalModeCase):
    """A wholly failed run is never cached, and a partial record can be superseded without deleting it."""

    def invalid_all(self, path, duration_us):
        plan = smad.plan(int(duration_us))
        return {"voice_windows": smad.voice_windows_from_predictions([None] * len(plan), plan),
                "warnings": [], "errors": []}

    def test_a_wholly_failed_run_writes_nothing_and_keeps_the_pointer(self):
        with self.assertRaises(aa.AudioAffectError) as caught:
            vm.analyze(self.project, classifier=self.invalid_all)
        self.assertEqual(caught.exception.code, "PROVIDER_OUTPUT_INVALID")
        self.assertIn("Every one of the", caught.exception.message)
        self.assertEqual(vm.list_records(self.project), [], "an unusable attempt must not be promoted")
        self.assertEqual(vm.load_current(self.project)["analysis_id"], "")

    def test_a_wholly_failed_rerun_never_replaces_a_good_record(self):
        good = self.analyze()["record"]
        with self.assertRaises(aa.AudioAffectError):
            vm.analyze(self.project, classifier=self.invalid_all)
        self.assertEqual(vm.load_current(self.project)["analysis_id"], good["analysis_id"])
        self.assertTrue(os.path.isfile(vm.record_path(self.project, good["analysis_id"])))

    def test_a_partial_record_is_superseded_by_a_better_attempt_and_kept(self):
        # First attempt: most windows have no prediction, so the record is stored as partial.
        partial = self.analyze(invalid_seconds=tuple(range(0, 20)))
        self.assertEqual(partial["record"]["status"], "partial")
        partial_id = partial["record"]["analysis_id"]

        recovered = self.analyze()
        self.assertTrue(recovered["created"])
        self.assertEqual(recovered["record"]["status"], "complete")
        self.assertNotEqual(recovered["record"]["analysis_id"], partial_id)
        self.assertEqual(recovered["record"]["recovery_of"], partial_id,
                         "the new record says which partial record it supersedes")
        self.assertTrue(os.path.isfile(vm.record_path(self.project, partial_id)),
                        "the partial record is kept, not deleted")
        self.assertEqual(vm.load_current(self.project)["analysis_id"],
                         recovered["record"]["analysis_id"])
        self.assertEqual(len(vm.list_records(self.project)), 2)

    def test_a_worse_attempt_does_not_supersede_a_stored_partial(self):
        # 3 usable windows stored; the next attempt measures only 1, so the better record stays current.
        partial = self.analyze(invalid_seconds=tuple(range(0, 18)))
        self.assertEqual(partial["record"]["status"], "partial")
        partial_id = partial["record"]["analysis_id"]
        worse = vm.analyze(self.project, classifier=classifier_for({}, invalid_seconds=tuple(range(0, 20))))
        self.assertFalse(worse["created"])
        self.assertEqual(worse["record"]["analysis_id"], partial_id)
        self.assertIn("already measured", worse.get("reason", "") or "")
        self.assertEqual(vm.load_current(self.project)["analysis_id"], partial_id)

    def test_a_complete_record_is_never_rewritten(self):
        first = self.analyze()
        second = self.analyze()
        self.assertFalse(second["created"])
        self.assertEqual(first["record"]["analysis_id"], second["record"]["analysis_id"])
        self.assertEqual(second["record"]["recovery_of"], "")


class AggregationTests(VocalModeCase):
    def test_sung_section_produces_a_singing_hint(self):
        record = self.analyze()["record"]
        entry = self.entry_for(record, 0, 8)
        self.assertEqual(entry["mode"], "sung")
        self.assertEqual(entry["status"], "ok")
        self.assertEqual(entry["performance_hint"], "singing")
        self.assertGreaterEqual(entry["coverage"], 0.99)

    def test_spoken_section_produces_a_speaking_hint(self):
        record = self.analyze()["record"]
        entry = self.entry_for(record, 8, 16)
        self.assertEqual(entry["mode"], "spoken")
        self.assertEqual(entry["performance_hint"], "speaking")

    def test_no_voice_produces_an_instrumental_hint(self):
        record = self.analyze()["record"]
        entry = self.entry_for(record, 16, 24)
        self.assertEqual(entry["mode"], "instrumental")
        self.assertEqual(entry["performance_hint"], "instrumental")

    def test_section_shorter_than_one_window_is_not_classified(self):
        record = self.analyze()["record"]
        entry = self.entry_for(record, 2, 3.5)
        self.assertEqual(entry["mode"], "unknown")
        self.assertEqual(entry["status"], "short_section")
        self.assertEqual(entry["performance_hint"], "")
        self.assertIn("shorter than one", entry["reason"])

    def test_two_modes_across_one_section_is_mixed_and_forces_no_hint(self):
        labels = {second: AMBIGUOUS for second in range(0, 24)}
        record = self.analyze(labels)["record"]
        entry = self.entry_for(record, 8, 16)
        self.assertEqual(entry["mode"], "mixed")
        self.assertEqual(entry["status"], "mixed")
        self.assertEqual(entry["performance_hint"], "")
        self.assertIn("more than one voice mode", entry["reason"].lower())

    def test_low_single_label_confidence_is_reported(self):
        labels = {second: LOW_CONFIDENCE_SPOKEN for second in range(0, 24)}
        record = self.analyze(labels)["record"]
        entry = self.entry_for(record, 8, 16)
        self.assertEqual(entry["mode"], "spoken")
        self.assertEqual(entry["status"], "low_confidence")
        self.assertLess(entry["confidence"], vm.LOW_CONFIDENCE_MEAN)

    def test_uncovered_section_is_insufficient_coverage_not_a_guess(self):
        labels = {second: SUNG for second in range(0, 24)}
        record = self.analyze(labels, invalid_seconds=tuple(range(8, 15)))["record"]
        entry = self.entry_for(record, 8, 16)
        self.assertEqual(entry["mode"], "unknown")
        self.assertEqual(entry["status"], "insufficient_coverage")
        self.assertEqual(entry["performance_hint"], "")
        self.assertLess(entry["coverage"], vm.MIN_SCENE_COVERAGE)

    def test_partial_record_status_when_windows_are_uncovered(self):
        result = self.analyze(invalid_seconds=(3, 4))
        self.assertEqual(result["record"]["status"], "partial")
        self.assertTrue(any("carry no label" in warning for warning in result["record"]["warnings"]))

    def test_union_coverage_never_exceeds_one(self):
        record = self.analyze()["record"]
        measured = vm.scene_shares(record, self.scene("s", 0, 8_000_000))
        self.assertLessEqual(measured["coverage"], 1.0)
        self.assertAlmostEqual(sum(measured["shares"].values()), 1.0, places=5)

    def test_performance_hint_keeps_conclusions_but_not_unknowns(self):
        for status in ("short_section", "mixed", "uncertain", "insufficient_coverage"):
            entry = {"mode": "sung", "status": status}
            self.assertEqual(vm.performance_hint(entry), "", status)
        self.assertEqual(vm.performance_hint({"mode": "sung", "status": "ok"}), "singing")
        self.assertEqual(vm.performance_hint({"mode": "spoken", "status": "low_confidence"}), "speaking")
        self.assertEqual(vm.performance_hint({"mode": "instrumental", "status": "lyric_conflict"}), "instrumental")
        self.assertEqual(vm.performance_hint({}), "")
        self.assertEqual(vm.performance_hint(None), "")

    def test_decide_mode_returns_unknown_without_shares(self):
        decision = vm.decide_mode({}, 0.0)
        self.assertEqual(decision["mode"], "unknown")
        self.assertEqual(decision["status"], "insufficient_coverage")


def cue(cue_id, start_s, end_s, text="line"):
    return {"cue_id": cue_id, "text": text, "start_us": int(start_s * 1_000_000), "end_us": int(end_s * 1_000_000)}


class CueLevelTests(VocalModeCase):
    """The measured unit is the approved timed vocal cue, not the whole scene."""

    def record(self, labels=None, invalid_seconds=()):
        return self.analyze(labels, invalid_seconds=invalid_seconds)["record"]

    def test_each_cue_is_measured_on_its_own_range(self):
        record = self.record()
        sung = vm.cue_entry(record, cue("c1", 0.0, 4.0, "hold on"), scene_id="seg")
        spoken = vm.cue_entry(record, cue("c2", 12.0, 16.0, "say it"), scene_id="seg")
        self.assertEqual(sung["mode"], "sung")
        self.assertEqual(sung["performance_hint"], "singing")
        self.assertEqual(sung["text"], "hold on")
        self.assertEqual(sung["cue_id"], "c1")
        self.assertEqual(spoken["mode"], "spoken")
        self.assertEqual(spoken["performance_hint"], "speaking")

    def test_every_cue_is_measured_not_just_the_first_two(self):
        record = self.record()
        cues = [cue(f"c{index}", index * 1.0, index * 1.0 + 4.0, f"line {index}") for index in range(5)]
        entries = vm.cue_entries(record, cues, scene_id="seg")
        self.assertEqual([entry["cue_id"] for entry in entries], ["c0", "c1", "c2", "c3", "c4"])
        self.assertTrue(all(entry["cue_id"] for entry in entries))
        self.assertTrue(all(entry["mode"] in ("sung", "spoken") for entry in entries))

    def test_a_cue_inside_overlapping_windows_uses_all_of_them_once(self):
        record = self.record()
        entry = vm.cue_entry(record, cue("c1", 2.0, 6.0), scene_id="seg")
        self.assertEqual(entry["mode"], "sung")
        self.assertGreaterEqual(entry["window_count"], 3, "the overlapping windows all contribute")
        self.assertLessEqual(entry["coverage"], 1.0, "union coverage is never double counted")
        self.assertAlmostEqual(sum(entry["shares"].values()), 1.0, places=5)

    def test_a_cue_shorter_than_one_window_is_not_classified(self):
        record = self.record()
        entry = vm.cue_entry(record, cue("c1", 1.0, 3.0), scene_id="seg")
        self.assertEqual(entry["status"], "short_section")
        self.assertEqual(entry["mode"], "unknown")
        self.assertEqual(entry["performance_hint"], "")
        self.assertIn("shorter than one", entry["reason"])

    def test_an_ambiguous_cue_is_mixed_and_forces_no_hint(self):
        record = self.record({second: AMBIGUOUS for second in range(0, 24)})
        entry = vm.cue_entry(record, cue("c1", 4.0, 12.0), scene_id="seg")
        self.assertEqual(entry["mode"], "mixed")
        self.assertEqual(entry["performance_hint"], "")

    def test_an_uncovered_cue_is_insufficient_coverage(self):
        record = self.record(invalid_seconds=tuple(range(4, 12)))
        entry = vm.cue_entry(record, cue("c1", 4.0, 12.0), scene_id="seg")
        self.assertEqual(entry["status"], "insufficient_coverage")
        self.assertEqual(entry["performance_hint"], "")

    def test_approved_lyric_over_measured_no_voice_is_a_cue_level_conflict(self):
        record = self.record()
        entry = vm.cue_entry(record, cue("c1", 16.0, 20.0, "a line"), scene_id="seg_no_voice")
        self.assertEqual(entry["mode"], "instrumental")
        self.assertEqual(entry["status"], "lyric_conflict")
        self.assertEqual(entry["performance_hint"], "instrumental")
        self.assertIn("lyric text", entry["reason"])
        scene = vm.scene_entry(record, self.scene("seg", 16_000_000, 20_000_000),
                               [cue("c1", 16.0, 20.0, "a line")], binding="unverified")
        self.assertEqual(scene["performance_hint"], "instrumental")
        self.assertIn("model measured no voice, conflicting with lyric text", vm.plan_line(scene))
        self.assertIn("a line", vm.plan_line(scene))

    def test_a_scene_summarises_its_cues(self):
        record = self.record()
        scene = self.scene("seg", 0, 16_000_000)
        entry = vm.scene_entry(record, scene, [cue("c1", 0.0, 4.0), cue("c2", 4.0, 8.0)])
        self.assertEqual(entry["basis"], "approved_cues")
        self.assertEqual(entry["cue_count"], 2)
        self.assertEqual(entry["mode"], "sung")
        self.assertEqual(entry["performance_hint"], "singing")
        self.assertEqual(len(entry["cues"]), 2)

    def test_a_scene_whose_cues_disagree_is_mixed(self):
        record = self.record()
        scene = self.scene("seg", 0, 16_000_000)
        entry = vm.scene_entry(record, scene, [cue("c1", 0.0, 4.0), cue("c2", 12.0, 16.0)])
        self.assertEqual(entry["mode"], "mixed")
        self.assertEqual(entry["performance_hint"], "")
        self.assertEqual({cue["mode"] for cue in entry["cues"]}, {"sung", "spoken"})

    def test_a_scene_with_no_cues_states_the_window_basis(self):
        record = self.record()
        entry = self.entry_for(record, 0, 8, scene_id="seg_sung")
        self.assertEqual(entry["basis"], "scene_windows")
        self.assertEqual(entry["cue_count"], 0)
        self.assertEqual(entry["mode"], "sung")

    def test_a_scene_with_only_short_cues_is_not_classified(self):
        record = self.record()
        scene = self.scene("seg", 0, 4_000_000)
        entry = vm.scene_entry(record, scene, [cue("c1", 0.0, 2.0)])
        self.assertEqual(entry["status"], "short_section")
        self.assertEqual(entry["performance_hint"], "")

    def test_aggregate_groups_cues_by_scene(self):
        record = self.record()
        scenes = [self.scene("seg_sung", 0, 8_000_000), self.scene("seg_spoken", 8_000_000, 16_000_000)]
        grouped = {
            "seg_sung": [cue("a1", 0.0, 3.0)],
            "seg_spoken": [cue("b1", 12.0, 16.0)],
        }
        entries = vm.aggregate(record, scenes, grouped)
        self.assertEqual([entry["scene_id"] for entry in entries], ["seg_sung", "seg_spoken"])
        self.assertEqual(entries[0]["cues"][0]["cue_id"], "a1")
        self.assertEqual(entries[1]["cues"][0]["mode"], "spoken")

    def test_scenes_evidence_carries_the_approved_cues_end_to_end(self):
        record = self.record()
        with patch.object(vm, "lyric_cues_by_scene", return_value={
            "seg_sung": [cue("c1", 0.0, 4.0, "hold on"), cue("c2", 4.0, 8.0, "let go")],
        }):
            result = vm.scenes_evidence(self.project)
        first = result["scenes"][0]
        self.assertEqual(first["basis"], "approved_cues")
        self.assertEqual([cue["cue_id"] for cue in first["cues"]], ["c1", "c2"])
        self.assertEqual(first["cues"][0]["text"], "hold on")
        self.assertEqual(result["scenes"][1]["basis"], "scene_windows")
        self.assertIsNotNone(record)

    def test_plan_line_lists_every_cue_with_its_times_and_lyric(self):
        record = self.record()
        scene = self.scene("seg", 0, 8_000_000)
        entry = vm.scene_entry(record, scene, [cue("c1", 0.0, 4.0, "hold on"), cue("c2", 4.0, 8.0, "let go")])
        line = vm.plan_line(entry)
        self.assertIn("measured vocal mode per approved cue", line)
        self.assertIn("cue 0:00.00-0:04.00", line)
        self.assertIn("cue 0:04.00-0:08.00", line)
        self.assertIn("“hold on”", line)
        self.assertIn("“let go”", line)

    def test_plan_line_lists_every_measured_cue(self):
        record = self.record()
        cues = [cue(f"c{index}", index * 1.0, index * 1.0 + 4.0) for index in range(9)]
        entry = vm.scene_entry(record, self.scene("seg", 0, 16_000_000), cues)
        measured = len([item for item in entry["cues"] if item["status"] in ("ok", "low_confidence")])
        self.assertGreater(measured, vm.MAX_PLAN_CUES, "the fixture must exceed the detailed-line budget")
        line = vm.plan_line(entry)
        cue_lines = [item for item in line.splitlines() if item.startswith("cue ")]
        self.assertEqual(len(cue_lines), len(entry["cues"]),
                         "every cue appears in the prompt, measured or not")
        self.assertNotIn("truncated", line, "the whole list fits the safety budget")
        self.assertIn(vm.PRECISION_NOTE, line)

    def test_plan_line_reports_truncation_instead_of_pretending(self):
        record = self.record()
        cues = [cue(f"c{index}", index * 1.0, index * 1.0 + 4.0) for index in range(9)]
        entry = vm.scene_entry(record, self.scene("seg", 0, 16_000_000), cues)
        with patch.object(vm, "MAX_PROMPT_CUES", 3):
            line = vm.plan_line(entry)
        self.assertIn("cue list truncated", line)
        self.assertIn("incomplete", line.lower())
        self.assertIn("review panel holds all of them", line)

    def test_plan_line_names_a_scene_whose_only_cue_is_too_short(self):
        """Regression from a real run: a 3 s cue must not make the scene look cue-less in the prompt."""
        record = self.record()
        entry = vm.scene_entry(record, self.scene("seg", 8_000_000, 16_000_000),
                               [cue("a", 9.0, 12.0, "short line")], binding="verified")
        self.assertEqual(entry["status"], "short_section")
        line = vm.plan_line(entry)
        self.assertIn("INCOMPLETE cue-level account", line)
        self.assertIn("1 cue(s) could not be classified", line)
        self.assertIn("cue 0:09.00-0:12.00", line)
        self.assertIn("shorter than one window", line)
        self.assertIn("“short line”", line)
        self.assertNotIn("scene reads", line)

    def test_plan_line_marks_an_incomplete_scene_and_claims_no_performance(self):
        record = self.record()
        entry = vm.scene_entry(record, self.scene("seg", 0, 16_000_000), [
            cue("c1", 0.0, 4.0, "hold on"),
            {"cue_id": "c2", "text": "untimed line", "start_us": None, "end_us": None, "incomplete": True,
             "reason": "This saved vocal cue has no usable vocal_start/vocal_end."},
        ])
        line = vm.plan_line(entry)
        self.assertIn("INCOMPLETE cue-level account", line)
        self.assertIn("Measured cue consensus: sung", line)
        self.assertIn("cue untimed", line)
        self.assertIn("untimed line", line)
        self.assertNotIn("scene reads", line)

    def test_plan_line_is_empty_when_nothing_is_measured(self):
        self.assertEqual(vm.plan_line({"status": "short_section", "mode": "unknown"}), "")
        self.assertEqual(vm.plan_line({"status": "lyric_conflict", "mode": "unknown", "cues": []}), "")
        self.assertEqual(vm.plan_line({}), "")
        self.assertEqual(vm.plan_line(None), "")

    def test_plan_line_states_the_basis_without_cues(self):
        record = self.record()
        line = vm.plan_line(self.entry_for(record, 0, 8, scene_id="seg_sung"))
        self.assertIn("whole scene, no timed lyrics", line)


class ApprovedCueTests(VocalModeCase):
    """Cue timings come from the approved sources directly, never through an affect analysis."""

    def snapshot(self, cues, audio_sha=None, approval=None):
        """A loaded snapshot. Its ``audio`` block is derived at load time, so it is never proof of anything."""
        record = {"id": "approval_1", "main_audio_duration_seconds": 24.0}
        record.update(approval or {})
        return {
            "cues": cues,
            "audio": {"content_sha256": audio_sha or sha256_file(self.main_audio), "duration_us": 24_000_000},
            "approval": record,
        }

    def test_snapshot_cues_are_used_without_any_affect_analysis(self):
        snapshot = self.snapshot([
            {"source_cue_id": "a", "position": 1, "start_us": 0, "end_us": 4_000_000, "text": "hold on"},
            {"source_cue_id": "b", "position": 2, "start_us": 8_000_000, "end_us": 12_000_000, "text": "let go"},
        ])
        with patch("builder.scene_plan_store.load_planned_source", return_value=snapshot), \
                patch.object(aa, "scene_affect_consumption", side_effect=AssertionError("affect must not be read")):
            approved = vm.approved_cues(self.project)
        self.assertTrue(approved["available"])
        self.assertEqual(approved["source"], "timing_stems_snapshot")
        self.assertEqual([cue["cue_id"] for cue in approved["cues"]], ["a", "b"])

    def test_a_persisted_hash_that_no_longer_matches_is_stale_and_withholds_its_cues(self):
        snapshot = self.snapshot(
            [{"source_cue_id": "a", "position": 1, "start_us": 0, "end_us": 4_000_000, "text": "hold on"}],
            approval={"main_audio_sha256": "0" * 64},
        )
        with patch("builder.scene_plan_store.load_planned_source", return_value=snapshot):
            approved = vm.approved_cues(self.project)
        self.assertFalse(approved["available"])
        self.assertTrue(approved["stale"])
        self.assertEqual(approved["binding"], "stale")
        self.assertEqual(approved["cues"], [])
        self.assertIn("no longer matches", approved["reason"])
        self.assertIn("not the saved lyric cue map either", approved["reason"])

    def test_a_persisted_hash_that_matches_is_the_only_verified_binding(self):
        snapshot = self.snapshot(
            [{"source_cue_id": "a", "position": 1, "start_us": 0, "end_us": 4_000_000, "text": "hold on"}],
            approval={"main_audio_sha256": sha256_file(self.main_audio)},
        )
        with patch("builder.scene_plan_store.load_planned_source", return_value=snapshot):
            approved = vm.approved_cues(self.project)
        self.assertTrue(approved["available"])
        self.assertEqual(approved["binding"], "verified",
                         "only a hash recorded at approval time can bind the timing to these bytes")

    def test_audio_changed_after_approval_with_stems_unchanged_is_never_verified(self):
        """The named regression: same duration, stems untouched, different mix bytes.

        The approval persists no mix hash, so nothing proves the timing still belongs to this audio. The
        verdict remains unverified, while the user can still use the measured result.
        """
        cues = [{"source_cue_id": "a", "position": 1, "start_us": 0, "end_us": 4_000_000, "text": "hold on"}]
        snapshot = self.snapshot(cues, approval={"main_audio_duration_seconds": 24.0})
        with patch("builder.scene_plan_store.load_planned_source", return_value=snapshot):
            before = vm.approved_cues(self.project)
        self.assertEqual(before["binding"], "unverified")

        # Replace the mix with different content of the same length; the approval and stems are untouched.
        write_wav(self.main_audio, 24.0, frequency=880.0)
        with patch("builder.scene_plan_store.load_planned_source", return_value=snapshot):
            after = vm.approved_cues(self.project)
            self.analyze()
            self.write_session(segments=[
                {"id": "seg_sung", "start": 0.0, "end": 8.0, "lyric_cue_map": [
                    {"type": "vocal", "text": "hold on", "start": 0.0, "end": 4.0,
                     "vocal_start": 0.0, "vocal_end": 4.0},
                ]},
            ])
            result = vm.scenes_evidence(self.project)
        self.assertEqual(after["binding"], "unverified",
                         "a replaced mix cannot be proven to match an approval that recorded no hash")
        self.assertFalse(after["stale"], "duration is unchanged, so staleness cannot be proven either")
        self.assertEqual(result["lyric_binding"], "unverified")
        self.assertTrue(result["scenes"][0]["complete"])
        self.assertEqual(result["scenes"][0]["performance_hint"], "singing")

    def test_the_load_time_audio_hash_is_never_accepted_as_proof(self):
        """A snapshot's own audio block is computed from the current file, so it proves nothing."""
        snapshot = self.snapshot(
            [{"source_cue_id": "a", "position": 1, "start_us": 0, "end_us": 4_000_000, "text": "hold on"}],
            audio_sha=sha256_file(self.main_audio),
        )
        with patch("builder.scene_plan_store.load_planned_source", return_value=snapshot):
            approved = vm.approved_cues(self.project)
        self.assertEqual(approved["binding"], "unverified")
        self.assertFalse(approved["stale"])
        self.assertIn("without an audio fingerprint", approved["reason"])
        self.assertIn("Measurements remain available", approved["reason"])
        self.assertIn("re-approve", approved["reason"].lower(), "the message tells the user what to do")

    def test_a_recorded_duration_mismatch_proves_other_audio(self):
        snapshot = self.snapshot(
            [{"source_cue_id": "a", "position": 1, "start_us": 0, "end_us": 4_000_000, "text": "hold on"}],
            approval={"main_audio_duration_seconds": 31.5},
        )
        with patch("builder.scene_plan_store.load_planned_source", return_value=snapshot):
            approved = vm.approved_cues(self.project)
        self.assertTrue(approved["stale"])
        self.assertFalse(approved["available"])
        self.assertIn("31.5", approved["reason"])

    def test_builder_cue_map_times_are_scene_relative_and_use_the_vocal_range(self):
        """Scene 2 starts at 8 s: vocal 1-3 s inside it is 9-11 s absolute, never shot 1-3 s."""
        self.write_session(segments=[
            {"id": "seg_one", "start": 0.0, "end": 8.0, "lyric_cue_map": [
                {"type": "vocal", "text": "hold on", "start": 0.0, "end": 8.0,
                 "vocal_start": 0.0, "vocal_end": 4.0},
                {"type": "instrumental", "text": "", "start": 4.0, "end": 8.0,
                 "vocal_start": None, "vocal_end": None},
            ]},
            {"id": "seg_two", "start": 8.0, "end": 16.0, "lyric_cue_map": [
                {"type": "vocal", "text": "say it", "start": 0.0, "end": 8.0,
                 "vocal_start": 1.0, "vocal_end": 3.0},
            ]},
        ])
        with patch("builder.scene_plan_store.load_planned_source", side_effect=RuntimeError("no approval")):
            approved = vm.approved_cues(self.project)
        self.assertTrue(approved["available"])
        self.assertEqual(approved["source"], "builder_lyric_cue_map")
        self.assertEqual(approved["binding"], "unverified")
        times = {cue["text"]: (cue["start_us"], cue["end_us"]) for cue in approved["cues"]}
        self.assertEqual(times["hold on"], (0, 4_000_000))
        self.assertEqual(times["say it"], (9_000_000, 11_000_000),
                         "scene.start + vocal_start/vocal_end, not the shot bounds")
        self.assertNotIn("", times, "the instrumental row is a statement, not a vocal cue")

    def test_builder_cue_without_a_vocal_window_is_explicitly_untimed(self):
        self.write_session(segments=[
            {"id": "seg_one", "start": 0.0, "end": 8.0, "lyric_cue_map": [
                {"type": "vocal", "text": "no window", "start": 1.0, "end": 4.0},
                {"type": "vocal", "text": "bad window", "start": 5.0, "end": 8.0,
                 "vocal_start": 3.0, "vocal_end": 3.0},
            ]},
        ])
        with patch("builder.scene_plan_store.load_planned_source", side_effect=RuntimeError("no approval")):
            approved = vm.approved_cues(self.project)
        self.assertEqual(len(approved["cues"]), 2)
        self.assertTrue(all(cue["incomplete"] for cue in approved["cues"]))
        self.assertTrue(all(cue["start_us"] is None for cue in approved["cues"]),
                        "the shot bounds are never used as a vocal window")
        self.assertIn("no usable vocal_start/vocal_end", approved["cues"][0]["reason"])

    def test_microsecond_vocal_fields_are_scene_relative_too(self):
        self.write_session(segments=[
            {"id": "seg_two", "start": 8.0, "end": 16.0, "lyric_cue_map": [
                {"type": "vocal", "text": "later", "start": 0.0, "end": 8.0,
                 "vocal_start_us": 2_000_000, "vocal_end_us": 5_000_000},
            ]},
        ])
        with patch("builder.scene_plan_store.load_planned_source", side_effect=RuntimeError("no approval")):
            approved = vm.approved_cues(self.project)
        self.assertEqual((approved["cues"][0]["start_us"], approved["cues"][0]["end_us"]),
                         (10_000_000, 13_000_000))

    def test_builder_cue_map_is_never_reported_as_bound(self):
        self.write_session(segments=[
            {"id": "seg_one", "start": 0.0, "end": 8.0, "lyric_cue_map": [
                {"type": "vocal", "text": "hold on", "start": 0.0, "end": 4.0,
                 "vocal_start": 0.0, "vocal_end": 4.0},
            ]},
        ])
        with patch("builder.scene_plan_store.load_planned_source", side_effect=RuntimeError("no approval")):
            approved = vm.approved_cues(self.project)
        self.assertEqual(approved["binding"], "unverified",
                         "the session records no audio hash, so the map cannot be proven current")
        self.assertIn("provisional", approved["reason"])

    def test_cues_map_to_the_request_ranges_not_the_saved_session(self):
        cues = [
            {"cue_id": "a", "text": "one", "start_us": 0, "end_us": 4_000_000},
            {"cue_id": "b", "text": "two", "start_us": 8_000_000, "end_us": 12_000_000},
        ]
        ranges = [
            {"scene_id": "left", "start_us": 0, "end_us": 10_000_000},
            {"scene_id": "right", "start_us": 10_000_000, "end_us": 24_000_000},
        ]
        grouped = vm.cues_for_scenes(cues, ranges)
        # Assigned by each cue's midpoint, using these ranges (the saved session has 0-8 / 8-16 instead).
        self.assertEqual([cue["cue_id"] for cue in grouped["left"]], ["a"])
        self.assertEqual([cue["cue_id"] for cue in grouped["right"]], ["b"])
        self.assertTrue(all(cue["scene_id"] == "left" for cue in grouped["left"]))
        self.assertNotIn("seg_sung", grouped, "the saved session's scene ids are never invented")

    def test_a_cue_in_a_gap_goes_to_the_scene_it_overlaps_most(self):
        cues = [{"cue_id": "g", "text": "gap", "start_us": 4_500_000, "end_us": 6_500_000}]
        ranges = [
            {"scene_id": "first", "start_us": 0, "end_us": 5_000_000},
            {"scene_id": "second", "start_us": 6_000_000, "end_us": 12_000_000},
        ]
        grouped = vm.cues_for_scenes(cues, ranges)
        self.assertEqual(list(grouped), ["first"], "5.5 s midpoint is in the gap; overlap 0.5 s vs 0.5 s")

    def test_scenes_evidence_states_the_lyric_source_and_the_limits(self):
        snapshot = self.snapshot([
            {"source_cue_id": "a", "position": 1, "start_us": 0, "end_us": 4_000_000, "text": "hold on"},
        ])
        self.analyze()
        with patch("builder.scene_plan_store.load_planned_source", return_value=snapshot):
            result = vm.scenes_evidence(self.project)
        self.assertEqual(result["lyric_source"], "timing_stems_snapshot")
        self.assertTrue(result["lyric_available"])
        self.assertEqual(result["precision_us"], smad.WINDOW_US)
        self.assertTrue(any("4 s windows" in line for line in result["limitations"]))
        first = result["scenes"][0]
        self.assertEqual(first["basis"], "approved_cues")
        self.assertEqual(first["cues"][0]["precision_us"], smad.WINDOW_US)
        self.assertTrue(first["cues"][0]["limitations"])

    def test_evidence_for_ranges_maps_cues_with_the_request_boundaries(self):
        snapshot = self.snapshot([
            {"source_cue_id": "a", "position": 1, "start_us": 0, "end_us": 4_000_000, "text": "hold on"},
            {"source_cue_id": "b", "position": 2, "start_us": 8_000_000, "end_us": 12_000_000, "text": "let go"},
        ])
        self.analyze()
        aa.save_preferences(self.project, {"use_vocal_mode_in_story_build": True})
        with patch("builder.scene_plan_store.load_planned_source", return_value=snapshot):
            evidence = vm.evidence_for_ranges(self.project, [
                {"scene_id": "whole", "start": 0.0, "end": 24.0},
            ])
        self.assertEqual([cue["cue_id"] for cue in evidence["whole"]["cues"]], ["a", "b"])
        self.assertEqual(evidence["whole"]["cue_count"], 2)

    def test_no_approved_timing_means_the_whole_scene_basis(self):
        self.analyze()
        with patch("builder.scene_plan_store.load_planned_source", side_effect=RuntimeError("no approval")):
            result = vm.scenes_evidence(self.project)
        self.assertFalse(result["lyric_available"])
        self.assertEqual(result["lyric_source"], "")
        self.assertTrue(all(entry["basis"] == "scene_windows" for entry in result["scenes"]))


class SceneCompletenessTests(VocalModeCase):
    def test_scene_consensus_counts_vocal_entries_and_ignores_no_voice(self):
        def entry(mode, start, end, status="ok"):
            return {"mode": mode, "status": status, "confidence": 0.9,
                    "start_us": start, "end_us": end, "window_count": 1}
        scene = self.scene("seg", 0, 20_000_000)
        # Two short spoken entries beat one long sung entry: consensus counts entries, not duration.
        rows = [entry("spoken", 0, 1_000_000), entry("spoken", 1_000_000, 2_000_000),
                entry("sung", 2_000_000, 12_000_000), entry("instrumental", 12_000_000, 20_000_000, "lyric_conflict")]
        summary = vm.scene_entry_from_cues(scene, rows)
        self.assertEqual(summary["mode"], "spoken")
        self.assertEqual(summary["performance_hint"], "speaking")
        self.assertEqual(summary["discarded_no_voice_count"], 1)
        self.assertEqual(len(summary["cues"]), 4)
        self.assertIn("Excluded 1 no-voice", summary["reason"])
        # A tie remains mixed even if there are many no-voice entries.
        tied = vm.scene_entry_from_cues(scene, rows[1:])
        self.assertEqual((tied["mode"], tied["performance_hint"]), ("mixed", ""))
        # No-voice remains the conclusion if there are no vocal entries at all.
        no_voice = vm.scene_entry_from_cues(scene, [rows[-1]])
        self.assertEqual((no_voice["mode"], no_voice["performance_hint"]), ("instrumental", "instrumental"))

    def test_a_narrow_majority_is_still_a_consensus(self):
        rows = [{"mode": "sung" if i < 4 else "spoken", "status": "ok", "confidence": 0.9,
                 "start_us": i * 1000000, "end_us": (i + 1) * 1000000} for i in range(7)]
        summary = vm.scene_entry_from_cues(self.scene("seg", 0, 8000000), rows)
        self.assertEqual((summary["mode"], summary["performance_hint"]), ("sung", "singing"))
        self.assertIn("4 of 7", summary["reason"])

    """A scene-wide performance is claimed only when every vocal cue is measured and bound to this audio."""

    def record(self, labels=None):
        return self.analyze(labels)["record"]

    def test_a_fully_measured_bound_scene_is_complete_and_hints(self):
        record = self.record()
        entry = vm.scene_entry(record, self.scene("seg", 0, 8_000_000),
                               [cue("a", 0.0, 4.0), cue("b", 4.0, 8.0)], binding="verified")
        self.assertTrue(entry["complete"])
        self.assertFalse(entry["partial"])
        self.assertEqual(entry["mode"], "sung")
        self.assertEqual(entry["performance_hint"], "singing")

    def test_one_untimed_vocal_cue_makes_the_scene_partial(self):
        record = self.record()
        entry = vm.scene_entry(record, self.scene("seg", 0, 8_000_000), [
            cue("a", 0.0, 4.0),
            {"cue_id": "b", "text": "no window", "start_us": None, "end_us": None, "incomplete": True,
             "reason": "no usable vocal_start/vocal_end"},
        ], binding="verified")
        self.assertFalse(entry["complete"])
        self.assertTrue(entry["partial"])
        self.assertEqual(entry["mode"], "sung", "the measured cue is still reported")
        self.assertEqual(entry["performance_hint"], "singing")
        self.assertEqual(entry["status"], "partial")
        self.assertIn("1 of 2 vocal cue(s)", entry["reason"])
        self.assertEqual(entry["cues"][1]["status"], "incomplete")

    def test_one_short_vocal_cue_makes_the_scene_partial(self):
        record = self.record()
        entry = vm.scene_entry(record, self.scene("seg", 0, 8_000_000),
                               [cue("a", 0.0, 4.0), cue("short", 4.0, 6.0)], binding="verified")
        self.assertTrue(entry["partial"])
        self.assertEqual(entry["performance_hint"], "singing")
        self.assertEqual(entry["cues"][1]["status"], "short_section")

    def test_unbound_map_retains_the_established_conclusion(self):
        record = self.record()
        entry = vm.scene_entry(record, self.scene("seg", 0, 8_000_000),
                               [cue("a", 0.0, 4.0), cue("b", 4.0, 8.0)], binding="unverified")
        self.assertFalse(entry["partial"])
        self.assertFalse(entry["bound"])
        self.assertEqual(entry["performance_hint"], "singing")
        self.assertIn("provenance is unverified", entry["reason"])

    def test_a_mixed_scene_with_one_unknown_cue_is_partial_not_mixed(self):
        record = self.record({second: AMBIGUOUS for second in range(0, 24)})
        entry = vm.scene_entry(record, self.scene("seg", 0, 16_000_000), [
            cue("a", 0.0, 4.0),
            {"cue_id": "b", "text": "unreadable", "start_us": None, "end_us": None, "incomplete": True},
        ], binding="verified")
        self.assertIn(entry["status"], ("partial", "incomplete"),
                      "no cue is usable, so the scene names the most specific gap")
        self.assertEqual(entry["performance_hint"], "")
        self.assertTrue(entry["partial"])
        self.assertFalse(entry["complete"])

    def test_scenes_evidence_uses_the_binding_verdict_end_to_end(self):
        self.analyze()
        self.write_session(segments=[
            {"id": "seg_sung", "start": 0.0, "end": 8.0, "lyric_cue_map": [
                {"type": "vocal", "text": "hold on", "start": 0.0, "end": 4.0,
                 "vocal_start": 0.0, "vocal_end": 4.0},
            ]},
        ])
        with patch("builder.scene_plan_store.load_planned_source", side_effect=RuntimeError("no approval")):
            result = vm.scenes_evidence(self.project)
        self.assertEqual(result["lyric_binding"], "unverified")
        first = next(item for item in result["scenes"] if item["scene_id"] == "seg_sung")
        self.assertTrue(first["complete"])
        self.assertEqual(first["performance_hint"], "singing")


class NoFalseConflictTests(VocalModeCase):
    """A scene with no lyrics is judged on the audio alone; nothing is called a lyric conflict."""

    def test_a_whole_scene_measurement_is_complete_without_a_cue_account(self):
        """No timed lyrics means the whole-scene reading stands on its own; it never implies cue precision."""
        self.analyze()
        with patch("builder.scene_plan_store.load_planned_source", side_effect=RuntimeError("no approval")):
            result = vm.scenes_evidence(self.project)
        entry = next(item for item in result["scenes"] if item["scene_id"] == "seg_sung")
        self.assertEqual(entry["basis"], "scene_windows")
        self.assertTrue(entry["complete"])
        self.assertFalse(entry["partial"])
        self.assertEqual(entry["performance_hint"], "singing")

    def test_an_instrumental_scene_with_no_lyrics_stays_instrumental(self):
        self.analyze()
        with patch("builder.scene_plan_store.load_planned_source", side_effect=RuntimeError("no approval")):
            result = vm.scenes_evidence(self.project)
        entry = next(item for item in result["scenes"] if item["scene_id"] == "seg_no_voice")
        self.assertEqual(entry["mode"], "instrumental", "no lyrics exist, so nothing can conflict")
        self.assertEqual(entry["status"], "ok")
        self.assertEqual(entry["performance_hint"], "instrumental")
        self.assertNotIn("lyric_conflict", {item["status"] for item in result["scenes"]})

    def test_a_cue_without_text_is_not_a_lyric_conflict(self):
        record = self.analyze()["record"]
        entry = vm.cue_entry(record, {"cue_id": "c", "text": "", "start_us": 16_000_000,
                                      "end_us": 20_000_000}, scene_id="seg")
        self.assertEqual(entry["mode"], "instrumental")
        self.assertEqual(entry["status"], "ok")


class ConsumptionTests(VocalModeCase):
    def test_opt_in_defaults_off_and_gates_story_evidence(self):
        self.analyze()
        ranges = [{"scene_id": "seg_sung", "start": 0.0, "end": 8.0}]
        self.assertFalse(vm.vocal_mode_enabled(self.project))
        self.assertEqual(vm.evidence_for_ranges(self.project, ranges), {})
        aa.save_preferences(self.project, {"use_vocal_mode_in_story_build": True})
        evidence = vm.evidence_for_ranges(self.project, ranges)
        self.assertIn("seg_sung", evidence)
        self.assertEqual(evidence["seg_sung"]["mode"], "sung")

    def test_analysis_does_not_enable_the_opt_in(self):
        self.analyze()
        self.assertFalse(aa.load_preferences(self.project)["use_vocal_mode_in_story_build"])

    def test_replaced_main_audio_hides_the_evidence_but_keeps_the_record(self):
        record = self.analyze()["record"]
        aa.save_preferences(self.project, {"use_vocal_mode_in_story_build": True})
        write_wav(self.main_audio, 24.0, frequency=880.0)
        current = vm.current_record(self.project)
        self.assertFalse(current["source_fresh"])
        self.assertIsNotNone(current["record"])
        self.assertIn("has changed", current["reanalyze_reason"])
        result = vm.scenes_evidence(self.project)
        self.assertFalse(result["available"])
        self.assertEqual(result["scenes"], [])
        self.assertTrue(os.path.isfile(vm.record_path(self.project, record["analysis_id"])))

    def test_missing_analysis_returns_an_explicit_reason(self):
        result = vm.scenes_evidence(self.project)
        self.assertFalse(result["available"])
        self.assertIn("No vocal mode analysis", result["reason"])

    def test_supplied_ranges_are_used_instead_of_the_saved_session(self):
        self.analyze()
        aa.save_preferences(self.project, {"use_vocal_mode_in_story_build": True})
        evidence = vm.evidence_for_ranges(
            self.project, [{"scene_id": "custom", "start": 8.0, "end": 16.0}]
        )
        self.assertIn("custom", evidence)
        self.assertEqual(evidence["custom"]["mode"], "spoken")

    def test_invalid_scene_ranges_yield_no_evidence(self):
        self.analyze()
        aa.save_preferences(self.project, {"use_vocal_mode_in_story_build": True})
        self.assertEqual(vm.evidence_for_ranges(self.project, [{"scene_id": "x", "start": 5.0, "end": 1.0}]), {})

    def test_state_reports_the_provider_reason_without_raising(self):
        with patch.dict(os.environ, {"VRGDG_AUDIO_AFFECT_SMAD_MANIFEST": "/nonexistent/smad.manifest.json"}):
            state = vm.state(self.project)
        self.assertFalse(state["provider_available"])
        self.assertTrue(state["provider_reason"].strip())
        self.assertEqual(state["provider"]["id"], "smad")
        self.assertIsNone(state["record_summary"])

    def test_state_after_analysis_reports_the_record_and_history(self):
        self.analyze()
        state = vm.state(self.project)
        self.assertTrue(state["source_fresh"])
        self.assertIsNotNone(state["record_summary"])
        self.assertEqual(len(state["history"]), 1)


class ImportIsolationTests(unittest.TestCase):
    def test_module_import_does_not_pull_torch_or_comfyui(self):
        code = (
            "import sys\n"
            "import builder.audio_affect_speech as vm\n"
            "print(','.join(sorted(name for name in ('torch', 'comfy', 'folder_paths', 'transformers')\n"
            "                  if name in sys.modules)))\n"
        )
        result = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), capture_output=True, text=True,
                                check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "")


if __name__ == "__main__":
    unittest.main()
