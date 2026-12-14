"""Contract tests for the Music2Emotion / Essentia Audio Affect adapters.

Synthetic manifests and tiny artifact files only. No model, no network, no real project and no
ComfyUI/Torch import. Every test asserts an actionable error instead of a silent fallback.
"""

from __future__ import annotations

import ast
import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
RUNNER_ROOT = ROOT / "builder" / "audio_affect_providers" / "runner"
if str(RUNNER_ROOT) not in sys.path:
    sys.path.insert(0, str(RUNNER_ROOT))

from builder import audio_affect as aa  # noqa: E402
from builder.audio_affect_providers import contract  # noqa: E402
from builder.audio_affect_providers import essentia  # noqa: E402
from builder.audio_affect_providers import music2emo  # noqa: E402
from builder.audio_affect_providers import registry  # noqa: E402
from vrgdg_audio_affect_runner import essentia as essentia_runner  # noqa: E402
from vrgdg_audio_affect_runner import music2emo as music2emo_runner  # noqa: E402

_MODULES = (music2emo, essentia)
_ENV_KEYS = (
    music2emo.MANIFEST_ENV,
    music2emo.ARTIFACTS_ROOT_ENV,
    essentia.MANIFEST_ENV,
    essentia.ARTIFACTS_ROOT_ENV,
)

_READY = {"ready": True, "reason": ""}


def _sha(path):
    return contract.sha256_file(str(path))


class ProviderFixture(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.base = os.path.join(self._tmp.name, "provider")
        os.makedirs(self.base, exist_ok=True)
        self._saved_env = {key: os.environ.get(key) for key in _ENV_KEYS}
        # A developer machine may have a real sealed provider installed at the default location. Every
        # contract test starts from an explicit absent bundle unless it creates its own fixture.
        for key in _ENV_KEYS:
            os.environ[key] = os.path.join(self.base, "absent", key.lower())
        self.addCleanup(self._restore_env)
        contract.clear_availability_cache()
        self.addCleanup(contract.clear_availability_cache)

    def _restore_env(self):
        for key, value in self._saved_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    # -- bundle construction --------------------------------------------------------------------

    def make_bundle(
        self,
        module,
        *,
        sample_rate=None,
        window_us=None,
        hop_us=None,
        min_support_us=None,
        labels=("happy", "sad"),
        name="manifest.json",
    ):
        provider_dir = os.path.join(self.base, module.PROVIDER_ID)
        artifacts_dir = os.path.join(provider_dir, "artifacts")
        os.makedirs(artifacts_dir, exist_ok=True)
        artifacts = []
        for artifact_id, role, filename, payload in (
            ("provider-weights", "weights", "weights.bin", b"weights-bytes"),
            ("provider-code", "code", "code.bin", b"code-bytes"),
            ("provider-config", "config", "config.json", b'{"config": true}'),
        ):
            path = os.path.join(artifacts_dir, filename)
            with open(path, "wb") as handle:
                handle.write(payload)
            artifacts.append(
                {
                    "id": artifact_id,
                    "role": role,
                    "path": filename,
                    "sha256": _sha(path),
                    "size_bytes": os.path.getsize(path),
                    "required": True,
                }
            )
        taxonomy = {
            "provider_id": module.PROVIDER_ID,
            "provider_version": module.PROVIDER_VERSION,
            "dimensional_scope": "static-model-estimate",
            "labels": list(labels),
        }
        taxonomy_path = os.path.join(provider_dir, "taxonomy.json")
        with open(taxonomy_path, "w", encoding="utf-8") as handle:
            json.dump(taxonomy, handle, sort_keys=True)
        manifest = {
            "schema_version": 1,
            "provider": {
                "id": module.PROVIDER_ID,
                "version": module.PROVIDER_VERSION,
                "code_revision": "a" * 40,
                "code_source": "https://example.invalid/pinned-repository@commit",
            },
            "execution": {
                "device": "cpu",
                "python": os.path.join(provider_dir, "venv", "bin", "python"),
                "runner_module": f"vrgdg_audio_affect_runner.{module.PROVIDER_ID}",
                "timeout_seconds": 600,
            },
            "audio": {
                "input_sample_rate": int(sample_rate or module.INPUT_SAMPLE_RATE),
                "channels": 1,
                "window_us": int(window_us or getattr(module, "WINDOW_US", 45_000_000)),
                "hop_us": int(hop_us or module.HOP_US),
                "min_support_us": int(min_support_us or module.MIN_SUPPORT_US),
            },
            "artifacts": artifacts,
            "taxonomy": {"path": "taxonomy.json", "sha256": _sha(taxonomy_path)},
            "license_audit": {
                "audited": True,
                "auditor": "test-auditor",
                "date": "2026-12-10",
                "whole_chain": True,
                "commercial_use": True,
                "redistribution": True,
                "entries": [
                    {
                        "component_id": artifact["id"],
                        "component": artifact["id"],
                        "kind": artifact["role"],
                        "spdx": "Apache-2.0",
                        "source": "https://example.invalid/pinned-repository@commit",
                        "commercial_use": True,
                        "redistribution": True,
                    }
                    for artifact in artifacts
                ] + [
                    {
                        "component_id": "taxonomy",
                        "component": "label taxonomy",
                        "kind": "taxonomy",
                        "spdx": "Apache-2.0",
                        "source": "https://example.invalid/pinned-repository@commit",
                        "commercial_use": True,
                        "redistribution": True,
                    }
                ],
            },
        }
        manifest = contract.seal_manifest(manifest)
        manifest_path = os.path.join(provider_dir, name)
        self.write_manifest_file(manifest_path, manifest)
        os.environ[module.MANIFEST_ENV] = manifest_path
        os.environ[module.ARTIFACTS_ROOT_ENV] = artifacts_dir
        contract.clear_availability_cache()
        return {"manifest": manifest, "manifest_path": manifest_path, "artifacts_root": artifacts_dir,
                "provider_dir": provider_dir}

    def write_manifest_file(self, path, manifest):
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(manifest, handle, sort_keys=True)

    def use_manifest(self, module, manifest, *, name="mutated.json", seal=True):
        provider_dir = os.path.dirname(os.environ[module.MANIFEST_ENV])
        value = copy.deepcopy(manifest)
        if seal:
            value = contract.seal_manifest(value)
        path = os.path.join(provider_dir, name)
        self.write_manifest_file(path, value)
        os.environ[module.MANIFEST_ENV] = path
        contract.clear_availability_cache()
        return value

    def availability(self, module):
        contract.clear_availability_cache()
        return module.availability()


class ValidManifestTests(ProviderFixture):
    def test_music2emo_descriptor_and_catalog(self):
        bundle = self.make_bundle(music2emo)
        with patch.object(contract, "probe_runtime", return_value=dict(_READY)), \
                patch.object(music2emo, "EXECUTION_ENABLED", True):
            entry = self.availability(music2emo)
            descriptor = music2emo.descriptor()
            catalog = music2emo.catalog_entry()
        self.assertTrue(entry["available"])
        self.assertTrue(entry["artifacts_valid"])
        self.assertEqual(entry["reason"], "")
        self.assertEqual(descriptor["id"], "music2emo")
        self.assertEqual(descriptor["version"], "1.0")
        self.assertEqual(descriptor["code_revision"], "a" * 40)
        self.assertEqual(descriptor["artifact_sha256"], entry["manifest_sha256"])
        self.assertEqual(descriptor["label_taxonomy_sha256"], entry["label_taxonomy_sha256"])
        self.assertEqual(descriptor["window_us"], 30_000_000)
        self.assertEqual(descriptor["hop_us"], 5_000_000)
        self.assertEqual(descriptor["min_support_us"], 5_000_000)
        self.assertEqual(descriptor["input_sample_rate"], 24_000)
        self.assertEqual(descriptor["dimensional_label_scope"], "static-model-estimate")
        self.assertTrue(catalog["available"])
        self.assertEqual(catalog["kind"], "model")

    def test_valid_artifacts_but_execution_disabled(self):
        self.make_bundle(essentia)
        with patch.object(contract, "probe_runtime", return_value=dict(_READY)), \
                patch.object(essentia, "EXECUTION_ENABLED", False):
            entry = self.availability(essentia)
            catalog = essentia.catalog_entry()
        self.assertFalse(entry["available"])
        self.assertTrue(entry["artifacts_valid"])
        self.assertTrue(entry["runtime_ready"])
        self.assertFalse(entry["execution_enabled"])
        self.assertIn("not enabled", entry["reason"])
        self.assertFalse(catalog["available"])
        self.assertEqual(catalog["artifacts_valid"], True)

    def test_runtime_missing_is_unavailable_not_invalid(self):
        self.make_bundle(music2emo)
        entry = self.availability(music2emo)
        self.assertFalse(entry["available"])
        self.assertTrue(entry["artifacts_valid"])
        self.assertFalse(entry["runtime_ready"])
        self.assertEqual(entry["code"], contract.PROVIDER_UNAVAILABLE)
        self.assertIn("interpreter", entry["reason"])

    def test_essentia_accepts_empty_labels_and_native_window(self):
        bundle = self.make_bundle(essentia, window_us=40_000_000, labels=())
        with patch.object(contract, "probe_runtime", return_value=dict(_READY)):
            descriptor = essentia.descriptor()
        self.assertEqual(descriptor["window_us"], 40_000_000)
        self.assertEqual(descriptor["hop_us"], 5_000_000)
        self.assertEqual(descriptor["input_sample_rate"], 16_000)
        validated = essentia.validated_manifest()
        self.assertEqual(validated["taxonomy"]["labels"], [])

    def test_music2emo_rejects_empty_labels(self):
        self.make_bundle(music2emo, labels=())
        entry = self.availability(music2emo)
        self.assertEqual(entry["code"], contract.ARTIFACT_INVALID)
        self.assertIn("no labels", entry["reason"].lower())


class ManifestFailureTests(ProviderFixture):
    def assert_failure(self, module, expected_code, expected_reason, *, manifest=None, seal=True):
        if manifest is not None:
            self.use_manifest(module, manifest, seal=seal)
        entry = self.availability(module)
        self.assertFalse(entry["artifacts_valid"])
        self.assertEqual(entry["code"], expected_code, entry["reason"])
        self.assertIn(expected_reason.lower(), entry["reason"].lower())
        self.assertTrue(entry["reason"])
        return entry

    def test_missing_manifest(self):
        os.environ[music2emo.MANIFEST_ENV] = os.path.join(self.base, "absent.json")
        contract.clear_availability_cache()
        entry = music2emo.availability()
        self.assertEqual(entry["code"], contract.PROVIDER_UNAVAILABLE)
        self.assertIn("no pinned provider manifest", entry["reason"].lower())

    def test_malformed_manifest_json(self):
        path = os.path.join(self.base, "broken.json")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("{not json")
        os.environ[music2emo.MANIFEST_ENV] = path
        entry = self.availability(music2emo)
        self.assertEqual(entry["code"], contract.ARTIFACT_INVALID)
        self.assertIn("not readable json", entry["reason"].lower())

    def test_unsealed_manifest(self):
        bundle = self.make_bundle(music2emo)
        manifest = copy.deepcopy(bundle["manifest"])
        manifest["manifest_sha256"] = "0" * 64
        self.assert_failure(music2emo, contract.ARTIFACT_INVALID, "does not match the manifest content",
                            manifest=manifest, seal=False)

    def test_placeholder_code_revision(self):
        bundle = self.make_bundle(music2emo)
        manifest = copy.deepcopy(bundle["manifest"])
        manifest["provider"]["code_revision"] = "REPLACE_WITH_PINNED_COMMIT"
        self.assert_failure(music2emo, contract.ARTIFACT_INVALID, "code_revision", manifest=manifest)

    def test_builder_interpreter_is_rejected(self):
        bundle = self.make_bundle(music2emo)
        manifest = copy.deepcopy(bundle["manifest"])
        manifest["execution"]["python"] = sys.executable
        self.assert_failure(music2emo, contract.ARTIFACT_INVALID, "separate pinned environment",
                            manifest=manifest)

    def test_venv_symlink_to_builder_binary_is_allowed(self):
        bundle = self.make_bundle(music2emo)
        venv_bin = os.path.join(self.base, "overlay", "bin")
        os.makedirs(venv_bin)
        os.symlink(sys.executable, os.path.join(venv_bin, "python"))
        with open(os.path.join(self.base, "overlay", "pyvenv.cfg"), "w", encoding="utf-8") as handle:
            handle.write("include-system-site-packages = true\n")
        manifest = copy.deepcopy(bundle["manifest"])
        manifest["execution"]["python"] = os.path.join(venv_bin, "python")
        self.use_manifest(music2emo, manifest)
        with patch.object(contract, "probe_runtime", return_value=dict(_READY)):
            entry = self.availability(music2emo)
        self.assertTrue(entry["artifacts_valid"])

    def test_wrong_sample_rate(self):
        bundle = self.make_bundle(music2emo)
        manifest = copy.deepcopy(bundle["manifest"])
        manifest["audio"]["input_sample_rate"] = 16000
        self.assert_failure(music2emo, contract.ARTIFACT_INVALID, "input_sample_rate", manifest=manifest)

    def test_wrong_window(self):
        bundle = self.make_bundle(music2emo)
        manifest = copy.deepcopy(bundle["manifest"])
        manifest["audio"]["window_us"] = 20_000_000
        self.assert_failure(music2emo, contract.ARTIFACT_INVALID, "window_us", manifest=manifest)

    def test_wrong_min_support(self):
        bundle = self.make_bundle(music2emo)
        manifest = copy.deepcopy(bundle["manifest"])
        manifest["audio"]["min_support_us"] = 1_000_000
        self.assert_failure(music2emo, contract.ARTIFACT_INVALID, "min_support_us", manifest=manifest)

    def test_wrong_hop(self):
        bundle = self.make_bundle(music2emo)
        manifest = copy.deepcopy(bundle["manifest"])
        manifest["audio"]["hop_us"] = 1_000_000
        self.assert_failure(music2emo, contract.ARTIFACT_INVALID, "hop_us", manifest=manifest)

    def test_essentia_hop_is_still_pinned(self):
        bundle = self.make_bundle(essentia)
        manifest = copy.deepcopy(bundle["manifest"])
        manifest["audio"]["hop_us"] = 1_000_000
        manifest["audio"]["min_support_us"] = 1_000_000
        self.assert_failure(essentia, contract.ARTIFACT_INVALID, "hop_us", manifest=manifest)

    def test_essentia_min_support_is_independently_pinned(self):
        bundle = self.make_bundle(essentia)
        manifest = copy.deepcopy(bundle["manifest"])
        manifest["audio"]["min_support_us"] = 1_000_000
        self.assert_failure(essentia, contract.ARTIFACT_INVALID, "min_support_us", manifest=manifest)

    def test_missing_artifact(self):
        bundle = self.make_bundle(music2emo)
        os.unlink(os.path.join(bundle["artifacts_root"], "weights.bin"))
        self.assert_failure(music2emo, contract.ARTIFACT_INVALID, "missing")

    def test_artifact_hash_mismatch(self):
        bundle = self.make_bundle(music2emo)
        with open(os.path.join(bundle["artifacts_root"], "weights.bin"), "ab") as handle:
            handle.write(b"tampered")
        self.assert_failure(music2emo, contract.ARTIFACT_INVALID, "hash mismatch")

    def test_artifact_path_escape(self):
        bundle = self.make_bundle(music2emo)
        manifest = copy.deepcopy(bundle["manifest"])
        manifest["artifacts"][0]["path"] = "../outside.bin"
        self.assert_failure(music2emo, contract.ARTIFACT_INVALID, "escapes", manifest=manifest)

    def test_artifact_url_is_rejected(self):
        bundle = self.make_bundle(music2emo)
        manifest = copy.deepcopy(bundle["manifest"])
        manifest["artifacts"][0]["path"] = "https://example.invalid/weights.bin"
        self.assert_failure(music2emo, contract.ARTIFACT_INVALID, "runtime downloads are forbidden",
                            manifest=manifest)

    def test_taxonomy_hash_mismatch(self):
        bundle = self.make_bundle(music2emo)
        with open(os.path.join(bundle["provider_dir"], "taxonomy.json"), "ab") as handle:
            handle.write(b" ")
        self.assert_failure(music2emo, contract.ARTIFACT_INVALID, "taxonomy hash mismatch")

    def test_taxonomy_provider_version_mismatch(self):
        bundle = self.make_bundle(music2emo)
        manifest = copy.deepcopy(bundle["manifest"])
        taxonomy_path = os.path.join(bundle["provider_dir"], "taxonomy.json")
        with open(taxonomy_path, "r", encoding="utf-8") as handle:
            taxonomy = json.load(handle)
        taxonomy["provider_version"] = "0.9"
        with open(taxonomy_path, "w", encoding="utf-8") as handle:
            json.dump(taxonomy, handle)
        manifest["taxonomy"]["sha256"] = _sha(taxonomy_path)
        self.assert_failure(music2emo, contract.ARTIFACT_INVALID, "provider_version", manifest=manifest)

    def test_no_weights_artifact(self):
        bundle = self.make_bundle(music2emo)
        manifest = copy.deepcopy(bundle["manifest"])
        manifest["artifacts"] = [item for item in manifest["artifacts"] if item["role"] != "weights"]
        manifest["license_audit"]["entries"] = [
            item for item in manifest["license_audit"]["entries"]
            if item["component_id"] != "provider-weights"
        ]
        self.assert_failure(music2emo, contract.ARTIFACT_INVALID, "no weights artifact", manifest=manifest)

    def test_license_audit_not_audited(self):
        bundle = self.make_bundle(music2emo)
        manifest = copy.deepcopy(bundle["manifest"])
        manifest["license_audit"]["audited"] = False
        self.assert_failure(music2emo, contract.LICENSE_INVALID, "not marked audited", manifest=manifest)

    def test_license_whole_chain_false(self):
        bundle = self.make_bundle(music2emo)
        manifest = copy.deepcopy(bundle["manifest"])
        manifest["license_audit"]["whole_chain"] = False
        self.assert_failure(music2emo, contract.LICENSE_INVALID, "whole_chain", manifest=manifest)

    def test_license_missing_artifact_entry(self):
        bundle = self.make_bundle(music2emo)
        manifest = copy.deepcopy(bundle["manifest"])
        manifest["license_audit"]["entries"] = [
            item for item in manifest["license_audit"]["entries"] if item["component_id"] != "provider-weights"
        ]
        self.assert_failure(music2emo, contract.LICENSE_INVALID, "no license entry", manifest=manifest)

    def test_license_unknown_spdx(self):
        bundle = self.make_bundle(music2emo)
        manifest = copy.deepcopy(bundle["manifest"])
        manifest["license_audit"]["entries"][0]["spdx"] = "UNKNOWN"
        self.assert_failure(music2emo, contract.LICENSE_INVALID, "spdx", manifest=manifest)

    def test_license_commercial_contradiction(self):
        bundle = self.make_bundle(music2emo)
        manifest = copy.deepcopy(bundle["manifest"])
        manifest["license_audit"]["entries"][0]["commercial_use"] = False
        self.assert_failure(music2emo, contract.LICENSE_INVALID, "commercial_use", manifest=manifest)

    def test_duplicate_artifact_id(self):
        bundle = self.make_bundle(music2emo)
        manifest = copy.deepcopy(bundle["manifest"])
        manifest["artifacts"][1]["id"] = manifest["artifacts"][0]["id"]
        self.assert_failure(music2emo, contract.ARTIFACT_INVALID, "duplicate artifact", manifest=manifest)

    def test_optional_artifact_is_rejected(self):
        bundle = self.make_bundle(music2emo)
        manifest = copy.deepcopy(bundle["manifest"])
        manifest["artifacts"][0]["required"] = False
        self.assert_failure(music2emo, contract.ARTIFACT_INVALID, "required", manifest=manifest)


class DecodeCommandTests(unittest.TestCase):
    def test_exact_deterministic_argv(self):
        first = music2emo.decode_command("/music/song.wav")
        second = music2emo.decode_command("/music/song.wav")
        self.assertEqual(first, second)
        self.assertEqual(
            first,
            [
                "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-i", "/music/song.wav",
                "-map", "0:a:0", "-vn", "-sn", "-dn", "-ac", "1", "-ar", "24000",
                "-c:a", "pcm_f32le", "-f", "f32le", "pipe:1",
            ],
        )
        self.assertEqual(essentia.decode_command("/music/song.wav")[15], "16000")

    def test_model_sample_rate_is_used(self):
        self.assertEqual(music2emo.decode_command("/x.wav")[15], "24000")
        self.assertEqual(essentia.decode_command("/x.wav")[15], "16000")

    def test_path_with_spaces_stays_one_argument(self):
        command = music2emo.decode_command("/music/a song (final)!.wav")
        self.assertEqual(command[6], "/music/a song (final)!.wav")

    def test_unsafe_paths_are_rejected(self):
        for path in ("", "-af", "bad\x00path"):
            with self.subTest(path=path):
                with self.assertRaises(contract.ProviderContractError):
                    music2emo.decode_command(path)

    def test_ffmpeg_bin_shell_metacharacters_rejected(self):
        with self.assertRaises(contract.ProviderContractError):
            music2emo.decode_command("/x.wav", ffmpeg_bin="ffmpeg; rm -rf /")

    def test_run_decode_uses_shell_false(self):
        with patch("builder.audio_affect_providers.contract.subprocess.run") as run:
            run.return_value.returncode = 0
            run.return_value.stdout = b"\x00\x00"
            run.return_value.stderr = b""
            contract.run_decode(["ffmpeg", "-i", "x.wav", "pipe:1"])
        self.assertIs(run.call_args.kwargs["shell"], False)
        self.assertIsInstance(run.call_args.args[0], list)


class WindowPlanTests(unittest.TestCase):
    def test_exact_window(self):
        windows = music2emo.plan(30_000_000)
        self.assertEqual(len(windows), 6)
        self.assertEqual(windows[0]["support_start_us"], 0)
        self.assertEqual(windows[0]["support_end_us"], 30_000_000)
        self.assertEqual(windows[0]["pad_us"], 0)
        self.assertEqual(windows[-1]["start_us"], 25_000_000)
        self.assertEqual(windows[-1]["support_end_us"], 30_000_000)
        self.assertEqual(windows[-1]["pad_us"], 25_000_000)

    def test_long_track_starts_every_hop_and_support_is_real_audio(self):
        windows = music2emo.plan(33_000_000)
        self.assertEqual([window["start_us"] for window in windows],
                         [0, 5_000_000, 10_000_000, 15_000_000, 20_000_000, 25_000_000])
        for window in windows:
            self.assertLessEqual(window["support_end_us"], window["end_us"])
            self.assertGreaterEqual(window["support_end_us"] - window["support_start_us"], 5_000_000)
        self.assertEqual(windows[-1]["support_end_us"], 33_000_000)
        self.assertEqual(windows[-1]["pad_us"], 22_000_000)

    def test_tail_exactly_min_support_is_kept(self):
        windows = music2emo.plan(35_000_000)
        self.assertEqual(windows[-1]["start_us"], 30_000_000)
        self.assertEqual(windows[-1]["support_end_us"], 35_000_000)
        self.assertEqual(windows[-1]["support_end_us"] - windows[-1]["support_start_us"], 5_000_000)

    def test_short_tail_is_merged_into_previous(self):
        windows = music2emo.plan(35_100_000)
        self.assertEqual(windows[-1]["start_us"], 30_000_000)
        self.assertEqual(windows[-1]["support_end_us"], 35_100_000)
        self.assertEqual(len(windows), 7)
        self.assertNotIn(35_000_000, [window["start_us"] for window in windows])

    def test_source_shorter_than_window_still_yields_one_window(self):
        windows = music2emo.plan(4_000_000)
        self.assertEqual(len(windows), 1)
        self.assertEqual(windows[0]["support_end_us"], 4_000_000)
        self.assertEqual(windows[0]["pad_us"], 26_000_000)
        self.assertEqual(windows[0]["end_us"], 30_000_000)

    def test_invalid_durations(self):
        for duration in (0, -1):
            with self.subTest(duration=duration):
                with self.assertRaises(contract.ProviderContractError):
                    music2emo.plan(duration)
        with self.assertRaises(contract.ProviderContractError):
            contract.plan_windows(10_000_000, window_us=5_000_000, hop_us=6_000_000, min_support_us=1_000_000)
        with self.assertRaises(contract.ProviderContractError):
            contract.plan_windows(10_000_000, window_us=5_000_000, hop_us=1_000_000, min_support_us=9_000_000)

    def test_essentia_native_window_config(self):
        windows = essentia.plan(50_000_000, window_us=45_000_000)
        self.assertEqual([window["start_us"] for window in windows],
                         [0, 5_000_000, 10_000_000, 15_000_000, 20_000_000, 25_000_000,
                          30_000_000, 35_000_000, 40_000_000, 45_000_000])
        self.assertEqual(windows[-1]["support_end_us"] - windows[-1]["support_start_us"], 5_000_000)


class PredictionMappingTests(unittest.TestCase):
    def setUp(self):
        self.windows = music2emo.plan(60_000_000)
        self.labels = ["happy", "sad"]

    def test_maps_native_values_and_moods(self):
        predictions = [
            {"valence_native": 4.1234567, "arousal_native": 6.5, "mood_scores": {"happy": 0.8, "sad": 0.1}},
            {"valence_native": 7, "arousal_native": 2, "mood_scores": {}},
        ]
        windows = contract.context_windows_from_predictions(
            predictions, self.windows[:2], taxonomy_labels=self.labels
        )
        self.assertEqual(len(windows), 2)
        self.assertEqual(windows[0]["context"]["valence_native"], 4.123457)
        self.assertEqual(windows[0]["context"]["mood_scores"], {"happy": 0.8, "sad": 0.1})
        self.assertEqual(windows[0]["coverage"]["valid_model_frames"], 1)
        self.assertEqual(windows[0]["support_end_us"], 30_000_000)
        for window in windows:
            start, end = aa._effective_bounds(window)
            self.assertEqual((start, end), (window["support_start_us"], window["support_end_us"]))

    def test_invalid_prediction_marks_uncovered_window(self):
        predictions = [None, {"valid": False}]
        windows = contract.context_windows_from_predictions(
            predictions, self.windows[:2], taxonomy_labels=self.labels
        )
        self.assertEqual(windows[0]["coverage"]["valid_model_frames"], 0)
        self.assertEqual(windows[0]["context"], {})
        self.assertEqual(windows[1]["coverage"]["valid_model_frames"], 0)

    def test_out_of_range_native_value_is_rejected(self):
        for value in (0.9, 9.1, float("nan"), True):
            with self.subTest(value=value):
                with self.assertRaises(contract.ProviderContractError) as caught:
                    contract.context_windows_from_predictions(
                        [{"valence_native": value, "arousal_native": 5.0}], self.windows[:1],
                        taxonomy_labels=self.labels,
                    )
                self.assertEqual(caught.exception.code, contract.PROVIDER_OUTPUT_INVALID)

    def test_unknown_mood_label_is_rejected(self):
        with self.assertRaises(contract.ProviderContractError) as caught:
            contract.context_windows_from_predictions(
                [{"valence_native": 5.0, "arousal_native": 5.0, "mood_scores": {"angry": 0.2}}],
                self.windows[:1],
                taxonomy_labels=self.labels,
            )
        self.assertEqual(caught.exception.code, contract.PROVIDER_OUTPUT_INVALID)
        self.assertIn("angry", caught.exception.message)

    def test_essentia_retains_and_validates_model_variants(self):
        variants = {
            model_id: {"valence_native": 4.0 + index, "arousal_native": 5.0 + index, "patch_count": 29}
            for index, model_id in enumerate(("deam", "emomusic", "muse"))
        }
        records = essentia.build_context_windows(
            [{"valence_native": 5.0, "arousal_native": 6.0, "mood_scores": {}, "model_variants": variants}],
            self.windows[:1],
            taxonomy_labels=[],
        )
        self.assertEqual(records[0]["model_variants"], variants)
        with self.assertRaises(contract.ProviderContractError):
            essentia.build_context_windows(
                [{"valence_native": 5.0, "arousal_native": 6.0,
                  "model_variants": {key: value for key, value in variants.items() if key != "muse"}}],
                self.windows[:1],
                taxonomy_labels=[],
            )

    def test_count_mismatch_is_rejected(self):
        with self.assertRaises(contract.ProviderContractError) as caught:
            contract.context_windows_from_predictions([], self.windows, taxonomy_labels=self.labels)
        self.assertEqual(caught.exception.code, contract.PROVIDER_OUTPUT_INVALID)

    def test_mood_scores_require_taxonomy_labels(self):
        with self.assertRaises(contract.ProviderContractError):
            contract.context_windows_from_predictions(
                [{"valence_native": 5.0, "arousal_native": 5.0, "mood_scores": {"happy": 0.2}}],
                self.windows[:1],
                taxonomy_labels=[],
            )


class ExecutionUnavailableTests(ProviderFixture):
    def test_run_context_analysis_without_manifest_is_actionable(self):
        with self.assertRaises(contract.ProviderContractError) as caught:
            music2emo.run_context_analysis("/music/song.wav", 60_000_000)
        self.assertEqual(caught.exception.code, contract.PROVIDER_UNAVAILABLE)
        self.assertIn("no pinned provider manifest", caught.exception.message.lower())

    def test_run_context_analysis_without_runtime_is_actionable(self):
        self.make_bundle(music2emo)
        with self.assertRaises(contract.ProviderContractError) as caught:
            music2emo.run_context_analysis("/music/song.wav", 60_000_000)
        self.assertEqual(caught.exception.code, contract.PROVIDER_UNAVAILABLE)
        self.assertIn("interpreter", caught.exception.message.lower())

    def test_cli_entrypoint_exits_unavailable_without_writing_output(self):
        output = os.path.join(self._tmp.name, "out.json")
        env = dict(os.environ)
        for key in _ENV_KEYS:
            env.pop(key, None)
        env[music2emo.MANIFEST_ENV] = os.path.join(self.base, "absent.json")
        result = subprocess.run(
            [sys.executable, "-m", "builder.audio_affect_providers.music2emo",
             "--source", "/music/song.wav", "--duration-us", "60000000", "--output", output],
            cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(result.returncode, 3, result.stderr)
        self.assertIn("PROVIDER_UNAVAILABLE", result.stderr)
        self.assertIn("no pinned provider manifest", result.stderr.lower())
        self.assertFalse(os.path.exists(output))

    def test_no_model_or_network_imports(self):
        forbidden = {
            "torch", "tensorflow", "essentia", "transformers", "huggingface_hub", "requests",
            "urllib", "urllib3", "httpx", "http", "socket", "aiohttp", "ftplib",
        }
        sources = [
            ROOT / "builder/audio_affect_providers/contract.py",
            ROOT / "builder/audio_affect_providers/music2emo.py",
            ROOT / "builder/audio_affect_providers/essentia.py",
            ROOT / "builder/audio_affect_providers/registry.py",
        ]
        for source in sources:
            tree = ast.parse(source.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names = [alias.name.split(".")[0] for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    names = [(node.module or "").split(".")[0]]
                else:
                    continue
                for name in names:
                    self.assertNotIn(name, forbidden, f"{source} imports {name}")

    def test_no_download_helpers_or_shell_true(self):
        for name in ("contract.py", "music2emo.py", "essentia.py", "registry.py"):
            source_path = ROOT / "builder/audio_affect_providers" / name
            text = source_path.read_text(encoding="utf-8")
            for token in ("hf_hub_download", "torch.hub", "urlretrieve", "wget ", "curl "):
                self.assertNotIn(token, text, f"{name} contains {token}")
            tree = ast.parse(text)
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                for keyword in node.keywords:
                    if keyword.arg != "shell":
                        continue
                    self.assertFalse(
                        isinstance(keyword.value, ast.Constant) and keyword.value.value is True,
                        f"{name} executes a subprocess with shell=True",
                    )


class DynamicCatalogTests(ProviderFixture):
    def test_catalog_lists_local_signal_and_unavailable_models(self):
        rows = {entry["id"]: entry for entry in registry.provider_catalog()}
        self.assertEqual(set(rows), {"local_signal", "music2emo", "essentia"})
        self.assertTrue(rows["local_signal"]["available"])
        self.assertFalse(rows["music2emo"]["available"])
        self.assertFalse(rows["essentia"]["available"])
        self.assertIn("manifest", rows["music2emo"]["reason"].lower())

    def test_catalog_becomes_available_when_chain_is_valid(self):
        self.make_bundle(music2emo)
        with patch.object(contract, "probe_runtime", return_value=dict(_READY)), \
                patch.object(music2emo, "EXECUTION_ENABLED", True):
            rows = {entry["id"]: entry for entry in registry.provider_catalog()}
        self.assertTrue(rows["music2emo"]["available"])
        self.assertTrue(rows["music2emo"]["artifacts_valid"])
        self.assertTrue(rows["music2emo"]["runtime_ready"])

    def test_corrupt_manifest_does_not_break_catalog(self):
        path = os.path.join(self.base, "corrupt.json")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("{")
        os.environ[music2emo.MANIFEST_ENV] = path
        contract.clear_availability_cache()
        rows = {entry["id"]: entry for entry in registry.provider_catalog()}
        self.assertFalse(rows["music2emo"]["available"])
        self.assertEqual(rows["music2emo"]["code"], contract.ARTIFACT_INVALID)

    def test_unknown_provider_descriptor_is_rejected(self):
        with self.assertRaises(contract.ProviderContractError) as caught:
            registry.descriptor("bogus")
        self.assertEqual(caught.exception.code, registry.UNSUPPORTED_PROVIDER)


class IntegrationTests(ProviderFixture):
    def test_local_signal_descriptor_is_unchanged(self):
        descriptor = aa._provider_descriptor()
        self.assertEqual(descriptor["id"], "local_signal")
        self.assertEqual(descriptor["dimensional_label_scope"], "none")
        self.assertEqual(descriptor["window_us"], 1_000_000)
        self.assertEqual(descriptor["hop_us"], 500_000)

    def test_model_provider_descriptor_never_falls_back(self):
        with self.assertRaises(aa.AudioAffectError) as caught:
            aa._provider_descriptor("music2emo")
        self.assertEqual(caught.exception.code, "PROVIDER_UNAVAILABLE")
        self.assertIn("manifest", caught.exception.message.lower())

    def test_model_identity_includes_local_signal_source_hash(self):
        raw = {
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
        with patch.object(aa.provider_registry, "descriptor", return_value=raw), \
                patch.object(aa, "signal_artifact_sha256", return_value="d" * 64):
            first = aa._provider_descriptor("music2emo")
            first_identity = aa._sha256_canonical(aa._main_identity("1" * 64, first))
        with patch.object(aa.provider_registry, "descriptor", return_value=raw), \
                patch.object(aa, "signal_artifact_sha256", return_value="e" * 64):
            second = aa._provider_descriptor("music2emo")
            second_identity = aa._sha256_canonical(aa._main_identity("1" * 64, second))
        self.assertEqual(first["signal_artifact_sha256"], "d" * 64)
        self.assertEqual(second["signal_artifact_sha256"], "e" * 64)
        self.assertNotEqual(first_identity, second_identity)

    def test_model_identity_includes_adapter_and_runner_source(self):
        for module in (music2emo, essentia):
            with self.subTest(provider=module.PROVIDER_ID):
                self.make_bundle(module)
                adapter = os.path.join(self.base, module.PROVIDER_ID + "-adapter.py")
                runner = os.path.join(self.base, module.PROVIDER_ID + "-runner.py")
                with open(adapter, "w", encoding="utf-8") as handle:
                    handle.write("adapter-v1\n")
                with open(runner, "w", encoding="utf-8") as handle:
                    handle.write("runner-v1\n")
                with patch.object(module, "__file__", adapter), \
                        patch.object(module, "_RUNNER_SOURCE_PATH", runner):
                    first = module.descriptor()
                    with open(runner, "w", encoding="utf-8") as handle:
                        handle.write("runner-v2\n")
                    second = module.descriptor()
                self.assertNotEqual(first["integration_sha256"], second["integration_sha256"])
                first_id = aa._sha256_canonical(aa._main_identity("1" * 64, first))
                second_id = aa._sha256_canonical(aa._main_identity("1" * 64, second))
                self.assertNotEqual(first_id, second_id)

    def test_unknown_provider_is_unsupported(self):
        with self.assertRaises(aa.AudioAffectError) as caught:
            aa._provider_descriptor("bogus")
        self.assertEqual(caught.exception.code, "UNSUPPORTED_PROVIDER")

    def test_supported_provider_ids_include_models(self):
        self.assertEqual(set(aa.SUPPORTED_ANALYSIS_PROVIDERS), {"local_signal", "music2emo", "essentia"})


class RunnerImplementationTests(ProviderFixture):
    def test_validated_artifacts_root_is_forwarded_to_runner(self):
        bundle = self.make_bundle(essentia)
        validated = essentia.validated_manifest()
        output = os.path.join(self.base, "predictions.json")

        def fake_run(command, **kwargs):
            with open(output, "w", encoding="utf-8") as handle:
                json.dump({"predictions": []}, handle)
            return subprocess.CompletedProcess(command, 0, stdout=b"", stderr=b"")

        with patch.object(contract, "probe_runtime", return_value=dict(_READY)), \
                patch.object(contract.subprocess, "run", side_effect=fake_run) as run:
            contract.run_pinned_provider(
                validated,
                source_path="/music/song.wav",
                duration_us=60_000_000,
                output_path=output,
            )
        command = run.call_args.args[0]
        self.assertEqual(
            command[command.index("--artifacts-root") + 1],
            os.path.realpath(bundle["artifacts_root"]),
        )

    def test_support_segment_never_includes_nominal_padding(self):
        import numpy as np
        samples = np.ones(45 * 16_000, dtype=np.float32)
        window = essentia.plan(12_000_000, window_us=45_000_000)[0]
        segment = essentia_runner._support_segment(samples, window, 16_000)
        self.assertEqual(segment.size, 12 * 16_000)
        self.assertTrue(np.array_equal(segment, samples[: 12 * 16_000]))
        self.assertEqual(window["pad_us"], 33_000_000)

    def test_out_of_range_va_abstains_without_clamping_or_failing_run(self):
        valence = 5.467130184173584
        arousal = 9.155966758728027
        pair, error = music2emo_runner._native_pair_or_error(valence, arousal)
        self.assertIsNone(pair)
        self.assertIn("9.155967", error)
        pair, error = essentia_runner._native_pair_or_error([valence, arousal], "Window 11")
        self.assertIsNone(pair)
        self.assertIn("outside", error)
        windows = music2emo.plan(60_000_000)
        records = contract.context_windows_from_predictions(
            [{"valid": False}, {"valence_native": 5.5, "arousal_native": 6.5}],
            windows[:2],
            taxonomy_labels=[],
        )
        self.assertEqual(records[0]["coverage"]["valid_model_frames"], 0)
        self.assertEqual(records[0]["context"], {})
        self.assertEqual(records[1]["coverage"]["valid_model_frames"], 1)
        self.assertEqual(records[1]["context"]["arousal_native"], 6.5)

    def test_installed_runtime_must_match_pinned_wheel_payload(self):
        installed = Path(self.base) / "site-packages"
        payload = installed / "essentia" / "__init__.py"
        payload.parent.mkdir(parents=True)
        payload.write_bytes(b"trusted-payload\n")
        wheel_path = Path(self.base) / "provider-code.whl"
        with zipfile.ZipFile(wheel_path, "w") as wheel:
            wheel.writestr("essentia/__init__.py", b"trusted-payload\n")
            wheel.writestr("essentia_tensorflow.dist-info/RECORD", "")
        distribution = SimpleNamespace(locate_file=lambda value="": installed / value)
        manifest = {"runner": {"essentia_package_version": "test-version"}}
        with patch("importlib.metadata.version", return_value="test-version"), \
                patch("importlib.metadata.distribution", return_value=distribution):
            essentia_runner._validate_installed_runtime(manifest, {"provider-code": wheel_path})
            payload.write_bytes(b"tampered-payload\n")
            with self.assertRaises(essentia_runner.RunnerError):
                essentia_runner._validate_installed_runtime(manifest, {"provider-code": wheel_path})


if __name__ == "__main__":
    unittest.main()
