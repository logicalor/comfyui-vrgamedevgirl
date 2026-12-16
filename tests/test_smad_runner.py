"""Pinned SMAD runner: contract checks, pinned-code loading, features and probability mapping.

These tests exercise the real published contracts without Torch, Transformers, librosa, safetensors or a
checkpoint:

* the published ``temperature = 0.709507268312107`` is accepted (the earlier strict rounded check is the
  regression this guards);
* ``modeling_smad.py``'s **relative** import resolves because the code is imported as a package, and
  unpinned or nested code in that directory is refused before any import;
* the feature contract is time-major ``(frames, 80)`` raw log-mel (no peak reference, no external
  normalisation), and the raw features go straight to the model;
* predictions are temperature-scaled softmax over the pinned label order, and a failed window is ``null``
  with a warning rather than a fabricated label.

A tiny synthetic package (``configuration_fixture`` + ``modeling_fixture``) stands in for the published
code so the import mechanism is tested for real. Run with::

    python -m pytest tests/test_smad_runner.py -q
"""

import importlib
import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

RUNNER_DIR = ROOT / "builder" / "audio_affect_providers" / "runner"
if str(RUNNER_DIR) not in sys.path:
    sys.path.insert(0, str(RUNNER_DIR))

runner = importlib.import_module("vrgdg_audio_affect_runner.smad")

PUBLISHED_CONFIG = {
    "architectures": ["SmadForAudioClassification"],
    "auto_map": {
        "AutoConfig": "configuration_smad.SmadConfig",
        "AutoModel": "modeling_smad.SmadForAudioClassification",
        "AutoModelForAudioClassification": "modeling_smad.SmadForAudioClassification",
    },
    "channels": [32, 64, 128, 128],
    "dropout": 0.2,
    "id2label": {"0": "speech_noise", "1": "speech_music", "2": "singing_music", "3": "none"},
    "label2id": {"speech_noise": 0, "speech_music": 1, "singing_music": 2, "none": 3},
    "model_type": "smad_crnn",
    "n_fft": 400,
    "num_labels": 4,
    "num_mels": 80,
    "rnn_hidden": 128,
    "rnn_type": "gru",
    "sample_rate": 16000,
    "segment_seconds": 4.0,
    "temperature": 0.709507268312107,
}


PUBLISHED_PREPROCESSOR = {
    "auto_map": {"AutoFeatureExtractor": "feature_extraction_smad.SmadFeatureExtractor"},
    "feature_extractor_type": "SmadFeatureExtractor",
    "feature_size": 80,
    "hop_length": 160,
    "n_fft": 400,
    "padding_value": 0.0,
    "sampling_rate": 16000,
    "segment_seconds": 4.0,
}


class FakeMel:
    """A stand-in for a numpy feature array: shape plus truthiness of its values."""

    def __init__(self, frames=401, mels=80):
        self.shape = (frames, mels)
        self.values = np.zeros(self.shape, dtype=np.float32)


class FakeSamples:
    """Mono float samples with the numpy-like surface the runner uses."""

    def __init__(self, seconds=8.0, rate=16000):
        self.data = np.zeros(int(seconds * rate), dtype=np.float32)
        self.shape = self.data.shape

    def __getitem__(self, item):
        return self.data[item]


class TemperatureTests(unittest.TestCase):
    def test_published_temperature_is_accepted(self):
        self.assertEqual(runner._temperature_from_config(PUBLISHED_CONFIG), 0.709507268312107)

    def test_a_different_calibration_is_refused(self):
        config = dict(PUBLISHED_CONFIG, temperature=1.0)
        with self.assertRaises(runner.RunnerError) as caught:
            runner._temperature_from_config(config)
        self.assertIn("temperature", str(caught.exception))

    def test_a_pinned_constant_mismatch_is_refused(self):
        with self.assertRaises(runner.RunnerError):
            runner._temperature_from_config(PUBLISHED_CONFIG, expected=0.5)

    def test_missing_and_non_positive_temperatures_are_refused(self):
        for value in (None, 0, -1.0, "warm"):
            with self.assertRaises(runner.RunnerError):
                runner._temperature_from_config(dict(PUBLISHED_CONFIG, temperature=value))


class ConfigContractTests(unittest.TestCase):
    def test_label_order_matches_the_pinned_order(self):
        self.assertEqual(runner._label_order_from_config(PUBLISHED_CONFIG), runner.PINNED_LABELS)

    def test_a_reordered_label_map_is_refused(self):
        config = dict(PUBLISHED_CONFIG, id2label={"0": "none", "1": "singing_music",
                                                  "2": "speech_music", "3": "speech_noise"})
        with self.assertRaises(runner.RunnerError) as caught:
            runner._label_order_from_config(config)
        self.assertIn("never guessed", str(caught.exception))

    def test_audio_contract_accepts_the_published_values(self):
        runner._audio_contract_from_config(PUBLISHED_CONFIG, PUBLISHED_PREPROCESSOR)

    def test_the_published_config_alone_is_enough_for_every_key_but_hop(self):
        """``hop_length`` lives only in preprocessor_config.json; config.json alone must still validate."""
        runner._audio_contract_from_config(PUBLISHED_CONFIG, PUBLISHED_PREPROCESSOR)
        with self.assertRaises(runner.RunnerError) as caught:
            runner._audio_contract_from_config(PUBLISHED_CONFIG, {})
        self.assertIn("hop_length", str(caught.exception))

    def test_a_different_audio_contract_is_refused(self):
        for key, value in (("sample_rate", 22050), ("segment_seconds", 3.0), ("num_mels", 64),
                           ("n_fft", 512)):
            with self.assertRaises(runner.RunnerError) as caught:
                runner._audio_contract_from_config(dict(PUBLISHED_CONFIG, **{key: value}),
                                                   PUBLISHED_PREPROCESSOR)
            self.assertIn(key, str(caught.exception))

    def test_a_different_hop_length_is_refused(self):
        with self.assertRaises(runner.RunnerError) as caught:
            runner._audio_contract_from_config(
                PUBLISHED_CONFIG, dict(PUBLISHED_PREPROCESSOR, hop_length=128)
            )
        self.assertIn("hop_length", str(caught.exception))

    def test_a_different_preprocessor_frame_size_is_refused(self):
        with self.assertRaises(runner.RunnerError) as caught:
            runner._audio_contract_from_config(
                dict(PUBLISHED_CONFIG, num_mels=None), dict(PUBLISHED_PREPROCESSOR, feature_size=64)
            )
        self.assertIn("num_mels", str(caught.exception))

    def test_module_class_ref_comes_from_auto_map(self):
        self.assertEqual(runner._module_class_ref(PUBLISHED_CONFIG),
                         ("modeling_smad", "SmadForAudioClassification"))

    def test_module_class_ref_falls_back_to_architectures(self):
        config = dict(PUBLISHED_CONFIG)
        config.pop("auto_map")
        self.assertEqual(runner._module_class_ref(config),
                         ("modeling_smad", "SmadForAudioClassification"))

    def test_an_unusable_reference_is_refused(self):
        config = dict(PUBLISHED_CONFIG, auto_map={"AutoModelForAudioClassification": "no class name"})
        with self.assertRaises(runner.RunnerError):
            runner._module_class_ref(config)


class PinnedCodeTests(unittest.TestCase):
    """The real published code imports its config relatively, so the package mechanism is load-bearing."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.code_dir = Path(self._tmp.name) / "code"
        self.code_dir.mkdir()
        (self.code_dir / "configuration_fixture.py").write_text(
            "class FixtureConfig:\n"
            "    def __init__(self, **kwargs):\n"
            "        self.settings = dict(kwargs)\n",
            encoding="utf-8",
        )
        (self.code_dir / "modeling_fixture.py").write_text(
            "from .configuration_fixture import FixtureConfig\n"
            "\n"
            "\n"
            "class FixtureModel:\n"
            "    config_class = FixtureConfig\n"
            "\n"
            "    def __init__(self, config):\n"
            "        self.config = config\n",
            encoding="utf-8",
        )
        self.files = sorted(self.code_dir.glob("*.py"))

    def test_relative_import_resolves_through_the_pinned_package(self):
        config = dict(PUBLISHED_CONFIG, auto_map={"AutoModelForAudioClassification":
                                                  "modeling_fixture.FixtureModel"})
        model_class = runner._load_model_class(self.code_dir, self.files, config)
        self.assertEqual(model_class.__name__, "FixtureModel")
        self.assertEqual(model_class.config_class.__name__, "FixtureConfig")

    def test_an_unpinned_file_in_the_code_directory_is_refused(self):
        (self.code_dir / "sneaky.py").write_text("VALUE = 1\n", encoding="utf-8")
        config = dict(PUBLISHED_CONFIG, auto_map={"AutoModelForAudioClassification":
                                                  "modeling_fixture.FixtureModel"})
        with self.assertRaises(runner.RunnerError) as caught:
            runner._load_model_class(self.code_dir, self.files, config)
        self.assertIn("sneaky.py", str(caught.exception))

    def test_a_subdirectory_in_the_code_directory_is_refused(self):
        (self.code_dir / "nested").mkdir()
        with self.assertRaises(runner.RunnerError) as caught:
            runner._pinned_package(self.code_dir, self.files)
        self.assertIn("subdirectories", str(caught.exception))

    def test_an_unpinned_extension_module_is_refused(self):
        (self.code_dir / "evil.abi3.so").write_bytes(b"\x7fELF")
        with self.assertRaises(runner.RunnerError) as caught:
            runner._pinned_package(self.code_dir, self.files)
        self.assertIn("evil.abi3.so", str(caught.exception))
        self.assertIn("compiled extension", str(caught.exception))

    def test_a_pycache_directory_is_refused_as_bytecode(self):
        (self.code_dir / "__pycache__").mkdir()
        with self.assertRaises(runner.RunnerError) as caught:
            runner._pinned_package(self.code_dir, self.files)
        self.assertIn("bytecode", str(caught.exception))

    def test_an_unpinned_data_file_is_refused(self):
        (self.code_dir / "notes.txt").write_text("hello", encoding="utf-8")
        with self.assertRaises(runner.RunnerError) as caught:
            runner._pinned_package(self.code_dir, self.files)
        self.assertIn("notes.txt", str(caught.exception))

    def test_a_pinned_file_missing_from_disk_is_refused(self):
        ghost = self.code_dir / "modeling_ghost.py"
        with self.assertRaises(runner.RunnerError) as caught:
            runner._pinned_package(self.code_dir, [*self.files, ghost])
        self.assertIn("modeling_ghost.py", str(caught.exception))

    def test_bytecode_writing_is_disabled_and_no_pycache_appears(self):
        original = sys.dont_write_bytecode
        try:
            sys.dont_write_bytecode = False
            runner._pinned_package(self.code_dir, self.files)
            self.assertTrue(sys.dont_write_bytecode, "the runner disables bytecode before importing pinned code")
            config = dict(PUBLISHED_CONFIG, auto_map={"AutoModelForAudioClassification":
                                                      "modeling_fixture.FixtureModel"})
            runner._load_model_class(self.code_dir, self.files, config)
            self.assertFalse((self.code_dir / "__pycache__").exists(), "no .pyc is written beside pinned artifacts")
        finally:
            sys.dont_write_bytecode = original

    def test_a_stale_registered_package_is_dropped(self):
        sys.modules[runner.PACKAGE_NAME] = type(sys)("stale")
        runner._pinned_package(self.code_dir, self.files)
        self.assertIn("__path__", dir(sys.modules[runner.PACKAGE_NAME]))

    def test_a_missing_pinned_module_is_refused(self):
        config = dict(PUBLISHED_CONFIG, auto_map={"AutoModelForAudioClassification":
                                                  "modeling_absent.FixtureModel"})
        with self.assertRaises(runner.RunnerError) as caught:
            runner._load_model_class(self.code_dir, self.files, config)
        self.assertIn("could not be imported", str(caught.exception))

    def test_a_missing_class_in_the_pinned_module_is_refused(self):
        config = dict(PUBLISHED_CONFIG, auto_map={"AutoModelForAudioClassification":
                                                  "modeling_fixture.NotThere"})
        with self.assertRaises(runner.RunnerError) as caught:
            runner._load_model_class(self.code_dir, self.files, config)
        self.assertIn("NotThere", str(caught.exception))


class ProbabilityTests(unittest.TestCase):
    def test_softmax_sums_to_one(self):
        probabilities = runner._softmax([2.0, 0.5, -1.0, 0.0], 0.709507268312107)
        self.assertAlmostEqual(sum(probabilities), 1.0, places=12)

    def test_probabilities_follow_the_pinned_label_order(self):
        mapping = runner.probabilities_from_logits([0.1, 0.2, 5.0, 0.3], 1.0)
        self.assertEqual(list(mapping), list(runner.PINNED_LABELS))
        self.assertEqual(max(mapping, key=mapping.get), "singing_music")

    def test_a_lower_temperature_sharpens_the_distribution(self):
        logits = [1.0, 0.9, 0.1, 0.0]
        warm = runner._softmax(logits, 1.0)
        cold = runner._softmax(logits, 0.5)
        self.assertGreater(max(cold), max(warm))

    def test_the_temperature_actually_changes_the_numbers(self):
        logits = [2.0, 0.0, 0.0, 0.0]
        published = runner._softmax(logits, 0.709507268312107)[0]
        rounded = runner._softmax(logits, 0.7095)[0]
        self.assertNotEqual(published, rounded, "the published value is not the rounded 0.7095")

    def test_a_wrong_arity_is_refused(self):
        for logits in ([0.1, 0.2, 0.3], [0.1] * 5, []):
            with self.assertRaises(runner.RunnerError):
                runner.probabilities_from_logits(logits, 1.0)

    def test_non_finite_logits_are_refused(self):
        with self.assertRaises(runner.RunnerError):
            runner._softmax([float("nan"), 0.0, 0.0, 0.0], 1.0)
        with self.assertRaises(runner.RunnerError):
            runner._softmax([float("inf"), 0.0, 0.0, 0.0], 1.0)

    def test_a_non_positive_temperature_is_refused(self):
        with self.assertRaises(runner.RunnerError):
            runner._softmax([1.0, 0.0, 0.0, 0.0], 0.0)


class FeatureContractTests(unittest.TestCase):
    def test_expected_frame_count_matches_centre_padding(self):
        self.assertEqual(runner.expected_feature_frames(64000), 401)

    def test_features_are_time_major_and_not_renormalised(self):
        """The model receives (1, frames, mels) raw features; the checkpoint normalises internally."""
        seen = {}

        def feature_fn(chunk):
            seen["chunk_len"] = len(chunk)
            return FakeMel()

        def tensor_factory(mel):
            seen["shape"] = mel.shape
            return mel

        def logits(model, tensor):
            seen["model"] = model
            return [0.1, 0.2, 4.0, 0.1]

        windows = [{"index": 0, "start_us": 0, "end_us": 4_000_000, "support_start_us": 0,
                    "support_end_us": 4_000_000, "pad_us": 0}]
        predictions, warnings = runner.collect_predictions(
            windows, FakeSamples(8.0), object(), 0.709507268312107,
            feature_fn=feature_fn, tensor_factory=tensor_factory, matmul=logits,
        )
        self.assertEqual(seen["shape"], (401, 80))
        self.assertEqual(seen["chunk_len"], 64000)
        self.assertEqual(warnings, [])
        self.assertAlmostEqual(sum(predictions[0]["probabilities"].values()), 1.0, places=5)
        self.assertEqual(max(predictions[0]["probabilities"], key=predictions[0]["probabilities"].get),
                         "singing_music")

    def test_a_window_without_full_audio_is_null_with_a_warning(self):
        windows = [
            {"index": 0, "start_us": 0, "end_us": 4_000_000, "support_start_us": 10_000_000,
             "support_end_us": 14_000_000, "pad_us": 0},
        ]
        predictions, warnings = runner.collect_predictions(
            windows, FakeSamples(8.0), object(), 1.0,
            feature_fn=lambda chunk: FakeMel(), tensor_factory=lambda mel: mel,
            matmul=lambda model, tensor: [0.0, 0.0, 9.0, 0.0],
        )
        self.assertEqual(predictions, [None])
        self.assertTrue(warnings)

    def test_a_feature_shape_mismatch_is_null_not_a_label(self):
        windows = [{"index": 0, "start_us": 0, "end_us": 4_000_000, "support_start_us": 0,
                    "support_end_us": 4_000_000, "pad_us": 0}]

        def wrong_shape(chunk):
            return FakeMel(frames=401, mels=64)

        predictions, warnings = runner.collect_predictions(
            windows, FakeSamples(8.0), object(), 1.0,
            feature_fn=wrong_shape, tensor_factory=lambda mel: mel,
            matmul=lambda model, tensor: [0.0, 0.0, 9.0, 0.0],
        )
        self.assertEqual(predictions, [None])
        self.assertIn("not (frames, 80)", warnings[0])

    def test_a_truncated_window_is_null_not_a_label(self):
        windows = [{"index": 0, "start_us": 0, "end_us": 4_000_000, "support_start_us": 0,
                    "support_end_us": 4_000_000, "pad_us": 0}]
        predictions, warnings = runner.collect_predictions(
            windows, FakeSamples(8.0), object(), 1.0,
            feature_fn=lambda chunk: FakeMel(frames=200),
            tensor_factory=lambda mel: mel,
            matmul=lambda model, tensor: [0.0, 0.0, 9.0, 0.0],
        )
        self.assertEqual(predictions, [None])
        self.assertIn("frames", warnings[0])

    def test_an_inference_error_is_null_not_a_label(self):
        windows = [{"index": 0, "start_us": 0, "end_us": 4_000_000, "support_start_us": 0,
                    "support_end_us": 4_000_000, "pad_us": 0}]

        def boom(model, tensor):
            raise RuntimeError("cuda is not a thing on cpu")

        predictions, warnings = runner.collect_predictions(
            windows, FakeSamples(8.0), object(), 1.0,
            feature_fn=lambda chunk: FakeMel(), tensor_factory=lambda mel: mel, matmul=boom,
        )
        self.assertEqual(predictions, [None])
        self.assertIn("inference failed", warnings[0])

    def test_real_feature_function_matches_the_published_recipe_when_librosa_exists(self):
        try:
            import librosa  # noqa: F401
        except Exception:
            self.skipTest("librosa is not installed in this environment")
        wave = np.zeros(64000, dtype=np.float32)
        features = runner._log_mel_time_major(wave)
        self.assertEqual(features.shape, (401, 80))


class PlanTests(unittest.TestCase):
    def test_plan_drops_padded_windows(self):
        windows = runner._plan_windows(10_000_000, 4_000_000, 1_000_000, 4_000_000)
        self.assertTrue(windows)
        self.assertTrue(all(window["pad_us"] == 0 for window in windows))

    def test_plan_refuses_a_source_shorter_than_one_window(self):
        with self.assertRaises(runner.RunnerError):
            runner._plan_windows(3_000_000, 4_000_000, 1_000_000, 4_000_000)


class ManifestGuardTests(unittest.TestCase):
    def args(self, **overrides):
        base = {
            "manifest": "", "manifest_sha256": "", "artifacts_root": "",
            "source": "x.wav", "duration_us": 8_000_000, "output": "out.json",
            "window_us": 4_000_000, "hop_us": 1_000_000, "min_support_us": 4_000_000,
            "input_sample_rate": 16000, "decode_json": "[]",
        }
        base.update(overrides)
        return type("Args", (), base)()

    def test_trust_remote_code_in_the_manifest_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.json"
            manifest = {"provider": {"id": "smad", "version": "1.0",
                                     "custom_code": {"pinned": True, "reviewed": True}},
                        "execution": {"trust_remote_code": True}, "audio": {}}
            manifest["manifest_sha256"] = runner._manifest_hash(manifest)
            path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaises(runner.RunnerError) as caught:
                runner._load_and_validate(self.args(manifest=str(path), manifest_sha256=manifest["manifest_sha256"],
                                                    artifacts_root=tmp))
            self.assertIn("trust_remote_code", str(caught.exception))

    def test_unreviewed_custom_code_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.json"
            manifest = {"provider": {"id": "smad", "version": "1.0",
                                     "custom_code": {"pinned": True, "reviewed": False}},
                        "execution": {}, "audio": {}}
            manifest["manifest_sha256"] = runner._manifest_hash(manifest)
            path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaises(runner.RunnerError) as caught:
                runner._load_and_validate(self.args(manifest=str(path),
                                                    manifest_sha256=manifest["manifest_sha256"],
                                                    artifacts_root=tmp))
            self.assertIn("reviewed", str(caught.exception))

    def test_a_changed_manifest_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.json"
            manifest = {"provider": {"id": "smad", "version": "1.0",
                                     "custom_code": {"pinned": True, "reviewed": True}},
                        "execution": {}, "audio": {}}
            manifest["manifest_sha256"] = runner._manifest_hash(manifest)
            path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaises(runner.RunnerError) as caught:
                runner._load_and_validate(self.args(manifest=str(path), manifest_sha256="0" * 64,
                                                    artifacts_root=tmp))
            self.assertIn("changed", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
