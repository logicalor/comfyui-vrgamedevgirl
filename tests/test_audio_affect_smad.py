"""SMAD provider adapter: manifest policy, window plan and class-probability mapping.

No Torch, no ComfyUI, no model, no network, no download. The adapter is exercised through its pure
functions plus a fully synthetic sealed manifest written into a temporary directory. Run with::

    python -m pytest tests/test_audio_affect_smad.py -q
"""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from builder.audio_affect_providers import contract  # noqa: E402
from builder.audio_affect_providers import smad  # noqa: E402


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def artifact(root, relative, data):
    path = os.path.join(root, relative)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as handle:
        handle.write(data)
    return {"id": os.path.basename(relative).split(".")[0], "path": relative, "sha256": sha256_bytes(data),
            "size_bytes": len(data)}


class SmadManifestCase(unittest.TestCase):
    """Synthetic pinned environment: real hashed files, a sealed manifest, no model runtime."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = os.path.join(self._tmp.name, "artifacts")
        os.makedirs(self.root, exist_ok=True)
        self.manifest_path = os.path.join(self._tmp.name, "smad.manifest.json")
        self.taxonomy_path = os.path.join(self._tmp.name, "smad.taxonomy.json")
        with open(self.taxonomy_path, "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "provider_id": "smad",
                    "provider_version": "1.0",
                    "dimensional_scope": "static-model-estimate",
                    "labels": list(smad.LABELS),
                },
                handle,
            )
        with open(self.taxonomy_path, "rb") as handle:
            taxonomy_hash = sha256_bytes(handle.read())

        weights = artifact(self.root, "weights/model.safetensors", b"weights-bytes")
        weights["id"] = "smad-weights"
        weights["role"] = "weights"
        config = artifact(self.root, "weights/config.json", b"{}")
        config["id"] = "smad-config"
        config["role"] = "config"
        code = artifact(self.root, "code/modeling_smad_crnn.py", b"# pinned modelling code\n")
        code["id"] = "smad-modeling-code"
        code["role"] = "code"
        for entry in (weights, config, code):
            entry["required"] = True
        self.artifacts = [weights, config, code]

        self.manifest = {
            "schema_version": 1,
            "provider": {
                "id": "smad",
                "version": "1.0",
                "code_revision": "0123456789abcdef0123456789abcdef01234567",
                "code_source": "https://huggingface.co/duclvQ/smad/tree/0123456",
                "custom_code": {
                    "pinned": True,
                    "reviewed": True,
                    "reviewer": "test",
                    "reviewed_date": "2026-12-15",
                    "source": "https://huggingface.co/duclvQ/smad/tree/0123456",
                    "training_data_position": "noncommercial",
                },
            },
            "execution": {
                "device": "cpu",
                "python": "/nonexistent/smad-venv/bin/python",
                "runner_module": "vrgdg_audio_affect_runner.smad",
                "timeout_seconds": 600,
            },
            "audio": {
                "input_sample_rate": 16000,
                "channels": 1,
                "window_us": 4000000,
                "hop_us": 1000000,
                "min_support_us": 4000000,
            },
            "artifacts": self.artifacts,
            "taxonomy": {"path": "smad.taxonomy.json", "sha256": taxonomy_hash},
            "license_audit": {
                "audited": True,
                "auditor": "test",
                "date": "2026-12-15",
                "whole_chain": True,
                "commercial_use": False,
                "redistribution": False,
                "entries": [
                    {"component_id": "smad-weights", "kind": "weights", "spdx": "MIT",
                     "source": "https://huggingface.co/duclvQ/smad", "commercial_use": False,
                     "redistribution": True},
                    {"component_id": "smad-config", "kind": "config", "spdx": "MIT",
                     "source": "https://huggingface.co/duclvQ/smad", "commercial_use": False,
                     "redistribution": True},
                    {"component_id": "smad-modeling-code", "kind": "code", "spdx": "MIT",
                     "source": "https://huggingface.co/duclvQ/smad", "commercial_use": False,
                     "redistribution": True},
                    {"component_id": "taxonomy", "kind": "taxonomy", "spdx": "MIT",
                     "source": "https://huggingface.co/duclvQ/smad", "commercial_use": False,
                     "redistribution": True},
                    {"component_id": "musdb18hq", "kind": "weights", "spdx": "CC-BY-NC-SA-4.0",
                     "source": "https://huggingface.co/datasets/danjacobellis/musdb18HQ",
                     "commercial_use": False, "redistribution": False},
                ],
            },
        }

    def write_manifest(self, mutate=None):
        manifest = json.loads(json.dumps(self.manifest))
        if mutate:
            mutate(manifest)
        sealed = contract.seal_manifest(manifest)
        with open(self.manifest_path, "w", encoding="utf-8") as handle:
            json.dump(sealed, handle)
        return self.manifest_path

    def validate(self, mutate=None):
        path = self.write_manifest(mutate)
        return smad.validated_manifest(path, self.root)


class ManifestValidationTests(SmadManifestCase):
    def test_valid_manifest_validates_and_builds_identity(self):
        validated = self.validate()
        self.assertEqual(validated["provider"]["id"], "smad")
        self.assertEqual(validated["audio"]["input_sample_rate"], 16000)
        self.assertEqual(validated["audio"]["window_us"], 4000000)
        self.assertEqual(validated["taxonomy"]["labels"], list(smad.LABELS))
        self.assertEqual(validated["custom_code"]["reviewed"], True)
        descriptor = smad.descriptor(self.manifest_path, self.root)
        self.assertEqual(descriptor["id"], "smad")
        self.assertEqual(descriptor["classifier_labels"], list(smad.LABELS))
        self.assertEqual(descriptor["temperature"], smad.TEMPERATURE)
        self.assertIn("integration_sha256", descriptor)

    def test_missing_manifest_is_actionable_unavailable(self):
        with self.assertRaises(contract.ProviderContractError) as caught:
            smad.validated_manifest(os.path.join(self._tmp.name, "absent.json"), self.root)
        self.assertEqual(caught.exception.code, contract.PROVIDER_UNAVAILABLE)
        self.assertIn("manifest", caught.exception.message.lower())

    def test_trust_remote_code_is_refused(self):
        def mutate(manifest):
            manifest["execution"]["trust_remote_code"] = True

        with self.assertRaises(contract.ProviderContractError) as caught:
            self.validate(mutate)
        self.assertEqual(caught.exception.code, contract.ARTIFACT_INVALID)
        self.assertIn("trust_remote_code", caught.exception.message)

    def test_missing_code_artifacts_are_refused(self):
        def mutate(manifest):
            manifest["artifacts"] = [item for item in manifest["artifacts"] if item["role"] != "code"]

        with self.assertRaises(contract.ProviderContractError) as caught:
            self.validate(mutate)
        self.assertEqual(caught.exception.code, contract.ARTIFACT_INVALID)
        self.assertIn("role='code'", caught.exception.message)

    def test_unreviewed_custom_code_is_refused(self):
        def mutate(manifest):
            manifest["provider"]["custom_code"]["reviewed"] = False

        with self.assertRaises(contract.ProviderContractError) as caught:
            self.validate(mutate)
        self.assertEqual(caught.exception.code, contract.ARTIFACT_INVALID)
        self.assertIn("reviewed", caught.exception.message)

    def test_unpinned_custom_code_is_refused(self):
        def mutate(manifest):
            manifest["provider"]["custom_code"]["pinned"] = False

        with self.assertRaises(contract.ProviderContractError) as caught:
            self.validate(mutate)
        self.assertIn("pinned", caught.exception.message)

    def test_missing_review_attribution_is_refused(self):
        def mutate(manifest):
            manifest["provider"]["custom_code"]["reviewer"] = "  "

        with self.assertRaises(contract.ProviderContractError) as caught:
            self.validate(mutate)
        self.assertIn("reviewer", caught.exception.message)

    def test_missing_training_data_position_is_refused(self):
        def mutate(manifest):
            manifest["provider"]["custom_code"].pop("training_data_position", None)

        with self.assertRaises(contract.ProviderContractError) as caught:
            self.validate(mutate)
        self.assertIn("training_data_position", caught.exception.message)

    def test_wrong_sample_rate_is_refused_not_resampled(self):
        def mutate(manifest):
            manifest["audio"]["input_sample_rate"] = 24000

        with self.assertRaises(contract.ProviderContractError) as caught:
            self.validate(mutate)
        self.assertEqual(caught.exception.code, contract.ARTIFACT_INVALID)
        self.assertIn("input_sample_rate", caught.exception.message)

    def test_wrong_window_or_hop_is_refused(self):
        for key, value in (("window_us", 8000000), ("hop_us", 2000000), ("min_support_us", 2000000)):
            def mutate(manifest, key=key, value=value):
                manifest["audio"][key] = value

            with self.assertRaises(contract.ProviderContractError) as caught:
                self.validate(mutate)
            self.assertEqual(caught.exception.code, contract.ARTIFACT_INVALID, key)
            self.assertIn(key, caught.exception.message)

    def test_artifact_hash_mismatch_is_refused(self):
        def mutate(manifest):
            manifest["artifacts"][0]["sha256"] = "0" * 64

        with self.assertRaises(contract.ProviderContractError) as caught:
            self.validate(mutate)
        self.assertEqual(caught.exception.code, contract.ARTIFACT_INVALID)
        self.assertIn("hash mismatch", caught.exception.message)

    def test_license_claim_contradicting_training_corpus_is_refused(self):
        def mutate(manifest):
            manifest["license_audit"]["commercial_use"] = True

        with self.assertRaises(contract.ProviderContractError) as caught:
            self.validate(mutate)
        self.assertEqual(caught.exception.code, contract.LICENSE_INVALID)
        self.assertIn("contradicts", caught.exception.message)

    def test_edited_manifest_must_be_resealed(self):
        self.write_manifest()
        with open(self.manifest_path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        data["audio"]["hop_us"] = 1000000
        data["provider"]["code_source"] = "https://example.invalid/changed"
        with open(self.manifest_path, "w", encoding="utf-8") as handle:
            json.dump(data, handle)
        with self.assertRaises(contract.ProviderContractError) as caught:
            smad.validated_manifest(self.manifest_path, self.root)
        self.assertEqual(caught.exception.code, contract.ARTIFACT_INVALID)
        self.assertIn("reseal", caught.exception.message)


class WindowPlanTests(unittest.TestCase):
    def test_plan_keeps_only_full_support_windows(self):
        windows = smad.plan(10_000_000)
        self.assertTrue(windows)
        self.assertTrue(all(window["pad_us"] == 0 for window in windows))
        self.assertEqual([window["start_us"] for window in windows], [0, 1_000_000, 2_000_000, 3_000_000,
                                                                     4_000_000, 5_000_000, 6_000_000])

    def test_plan_is_empty_for_audio_shorter_than_one_window(self):
        self.assertEqual(smad.plan(3_000_000), [])
        self.assertEqual(smad.plan(1), [])

    def test_exact_window_length_yields_one_window(self):
        windows = smad.plan(4_000_000)
        self.assertEqual(len(windows), 1)
        self.assertEqual(windows[0]["pad_us"], 0)


def prediction(**probabilities):
    return {"probabilities": probabilities}


class ProbabilityMappingTests(unittest.TestCase):
    def windows(self, duration=8_000_000):
        return smad.plan(duration)

    def test_dominant_label_maps_to_a_mode(self):
        top = smad.label_for_probabilities(
            {"speech_noise": 0.02, "speech_music": 0.03, "singing_music": 0.92, "none": 0.03}
        )
        self.assertEqual(top["label"], "singing_music")
        self.assertEqual(top["mode"], "sung")
        self.assertAlmostEqual(top["margin"], 0.89, places=6)

    def test_tie_resolves_to_the_pinned_order(self):
        top = smad.label_for_probabilities(
            {"speech_noise": 0.25, "speech_music": 0.25, "singing_music": 0.25, "none": 0.25}
        )
        self.assertEqual(top["label"], "speech_noise")
        self.assertEqual(top["margin"], 0.0)

    def test_voice_windows_preserve_support_and_probabilities(self):
        windows = self.windows()
        preds = [prediction(speech_noise=0.02, speech_music=0.03, singing_music=0.92, none=0.03) for _ in windows]
        mapped = smad.voice_windows_from_predictions(preds, windows)
        self.assertEqual(len(mapped), len(windows))
        for entry in mapped:
            self.assertTrue(entry["voice"]["valid"])
            self.assertEqual(entry["voice"]["mode"], "sung")
            self.assertEqual(sorted(entry["voice"]["probabilities"]), sorted(smad.LABELS))
            self.assertEqual(entry["pad_us"], 0)

    def test_null_and_invalid_predictions_are_uncovered_not_neutral(self):
        windows = self.windows()
        preds = [None] + [{"valid": False}] + [
            prediction(speech_noise=0.02, speech_music=0.03, singing_music=0.92, none=0.03)
            for _ in windows[2:]
        ]
        mapped = smad.voice_windows_from_predictions(preds, windows)
        self.assertEqual(mapped[0]["voice"], {"valid": False, "reason": "provider_returned_no_prediction"})
        self.assertEqual(mapped[1]["voice"], {"valid": False, "reason": "provider_returned_no_prediction"})
        self.assertTrue(mapped[2]["voice"]["valid"])

    def test_explicit_invalid_reason_is_kept(self):
        windows = self.windows()
        preds = [{"valid": False, "reason": "model returned non-finite logits"}] + [
            prediction(speech_noise=0.02, speech_music=0.03, singing_music=0.92, none=0.03)
            for _ in windows[1:]
        ]
        mapped = smad.voice_windows_from_predictions(preds, windows)
        self.assertEqual(mapped[0]["voice"]["reason"], "model returned non-finite logits")

    def test_count_mismatch_is_refused(self):
        with self.assertRaises(contract.ProviderContractError) as caught:
            smad.voice_windows_from_predictions([], self.windows())
        self.assertEqual(caught.exception.code, contract.PROVIDER_OUTPUT_INVALID)

    def test_unknown_label_is_refused_not_guessed(self):
        preds = [{"probabilities": {"speech_noise": 0.5, "sung": 0.5}}]
        with self.assertRaises(contract.ProviderContractError) as caught:
            smad.voice_windows_from_predictions(preds, self.windows(4_000_000))
        self.assertEqual(caught.exception.code, contract.PROVIDER_OUTPUT_INVALID)
        self.assertIn("Unknown class labels", caught.exception.message)

    def test_unnormalised_probabilities_are_refused_not_rescaled(self):
        preds = [prediction(speech_noise=5.2, speech_music=0.1, singing_music=0.1, none=0.1)]
        with self.assertRaises(contract.ProviderContractError) as caught:
            smad.voice_windows_from_predictions(preds, self.windows(4_000_000))
        self.assertEqual(caught.exception.code, contract.PROVIDER_OUTPUT_INVALID)

    def test_probabilities_that_do_not_sum_to_one_are_refused(self):
        preds = [prediction(speech_noise=0.2, speech_music=0.2, singing_music=0.2, none=0.2)]
        with self.assertRaises(contract.ProviderContractError) as caught:
            smad.voice_windows_from_predictions(preds, self.windows(4_000_000))
        self.assertEqual(caught.exception.code, contract.PROVIDER_OUTPUT_INVALID)
        self.assertIn("sum", caught.exception.message)

    def test_out_of_range_probability_is_refused_not_clamped(self):
        preds = [prediction(speech_noise=-0.4, speech_music=0.3, singing_music=0.6, none=0.5)]
        with self.assertRaises(contract.ProviderContractError) as caught:
            smad.voice_windows_from_predictions(preds, self.windows(4_000_000))
        self.assertEqual(caught.exception.code, contract.PROVIDER_OUTPUT_INVALID)

    def test_non_finite_probability_is_refused(self):
        preds = [{"probabilities": {"speech_noise": float("nan"), "speech_music": 0.3,
                                   "singing_music": 0.6, "none": 0.1}}]
        with self.assertRaises(contract.ProviderContractError) as caught:
            smad.voice_windows_from_predictions(preds, self.windows(4_000_000))
        self.assertEqual(caught.exception.code, contract.PROVIDER_OUTPUT_INVALID)


class AvailabilityTests(unittest.TestCase):
    def test_availability_never_raises_and_names_a_reason(self):
        entry = smad.availability()
        self.assertIn("available", entry)
        self.assertIn(entry["code"], ("", contract.PROVIDER_UNAVAILABLE, contract.ARTIFACT_INVALID,
                                      contract.LICENSE_INVALID))
        if not entry["available"]:
            self.assertTrue(str(entry["reason"]).strip())

    def test_catalog_entry_has_the_pinned_contract(self):
        catalog = smad.catalog_entry()
        self.assertEqual(catalog["id"], "smad")
        self.assertEqual(catalog["window_us"], 4_000_000)
        self.assertEqual(catalog["hop_us"], 1_000_000)
        self.assertEqual(catalog["input_sample_rate"], 16_000)
        self.assertEqual(catalog["classifier_labels"], list(smad.LABELS))

    def test_adapter_import_does_not_pull_torch_or_comfyui(self):
        code = (
            "import sys\n"
            "import builder.audio_affect_providers.smad as smad\n"
            "print(','.join(sorted(name for name in ('torch', 'comfy', 'folder_paths') if name in sys.modules)))\n"
        )
        result = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "")


if __name__ == "__main__":
    unittest.main()
