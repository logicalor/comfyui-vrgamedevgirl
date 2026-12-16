"""SMAD speech-vs-singing provider adapter (vocal mode evidence).

SMAD (``duclvQ/smad``) is a small CRNN that labels a **4-second** mono **16 kHz** clip as one of four
classes: spoken voice over noise, spoken voice over music, sung voice over music, or no voice. The
adapter reuses the shared Audio Affect provider contract for its manifest, artifact hashes, license
chain, deterministic FFmpeg decode, window plan and isolated subprocess invocation. It adds only what
is specific to a classifier: the pinned label order, the temperature-scaled probability mapping and the
custom-code policy below.

Why the **full mix** and not the isolated vocal stem
--------------------------------------------------
The two speech classes are defined by what the voice is mixed with (``speech_noise`` vs
``speech_music``), and the sung class is ``singing_music``. A separated vocal stem has no music bed, so
the model would see a distribution it was not trained on. Analysis therefore reads the authoritative
full mix only; the original audio is never modified or replaced.

Custom-code policy (no ``trust_remote_code``)
---------------------------------------------
The published repository ships custom modelling code (``modeling_smad.py``, ``configuration_smad.py``,
``feature_extraction_smad.py``), which the Hugging Face ``AutoModel`` path loads only with
``trust_remote_code=True``. This adapter never sets that flag and refuses a manifest that asks for it.
Instead the pinned code files must be listed as ``role: "code"`` artifacts with their SHA-256 values
**and** a ``provider.custom_code`` block that records a completed review (``pinned``, ``reviewed``,
``reviewer``, ``reviewed_date``, ``source``). The isolated runner imports that local code as a package
(``modeling_smad`` uses a relative import for its config) and verifies every hash first, so unreviewed or
changed remote code can never execute.

Feature and output contract (verified against the published files)
------------------------------------------------------------------
* ``config.json`` publishes ``temperature = 0.709507268312107``. The runner divides by the published value
  and checks it with a tolerance; the rounded ``0.7095`` is not used.
* ``SmadFeatureExtractor`` computes ``librosa.power_to_db(mel).T`` with the **default** reference, so the
  model input is **time-major** ``(frames, 80 mels)`` and is not peak-normalised.
* ``TinyAudioCRNN.forward`` normalises with its own ``feat_mean``/``feat_std`` buffers (held on
  ``model.smad``) and then transposes to channel-first. The Builder therefore feeds **raw** log-mel.
* ``forward(input_features=...)`` returns ``SequenceClassifierOutput``; probabilities are
  ``softmax(logits / temperature)``.

Environment
-----------
``VRGDG_AUDIO_AFFECT_SMAD_MANIFEST``
    Absolute path to the sealed manifest (default: ``manifests/smad.manifest.json``).
``VRGDG_AUDIO_AFFECT_SMAD_ROOT``
    Absolute path to the artifact root holding the hashed checkpoint, config and pinned code.

A bundled example lives at ``manifests/smad.manifest.example.json``, is intentionally invalid until it
is copied, populated and sealed, and is never used directly.

License
-------
The published checkpoint is MIT, but its training corpora are not: MUSDB18-HQ supplies the
singing/accompaniment stems under CC BY-NC-SA-4.0 (non-commercial), and a crawled real-world training
subset carries no license grant. The manifest's ``license_audit`` must state that whole-chain position;
this adapter refuses a manifest that claims otherwise without evidence.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Any, Dict, List, Optional, Sequence

from . import contract

PROVIDER_ID = "smad"
PROVIDER_LABEL = "SMAD speech/singing"
PROVIDER_VERSION = "1.0"
PROVIDER_KIND = "model"

#: SMAD consumes 16 kHz mono audio. The adapter decodes directly to this rate with no lossy intermediate.
INPUT_SAMPLE_RATE = 16_000
#: The 4-second window is fixed by training. Shorter audio is zero-padded by the model, so the Builder
#: never classifies a padded window and never reports a full-window label for a shorter section.
WINDOW_US = 4_000_000
#: 1 s hop: a decision boundary is only accurate to within one 4 s window, and a finer hop gives a
#: better per-scene time share at linear cost.
HOP_US = 1_000_000
#: A final partial window needs a full 4 s of real audio; a shorter tail merges into the previous window.
MIN_SUPPORT_US = 4_000_000

#: Calibrated softmax temperature published in the checkpoint's ``config.json``. The real value is not the
#: rounded ``0.7095``; the runner divides by the published number and checks it with a tolerance.
TEMPERATURE = 0.709507268312107
#: Pinned label order. Index i of the four logits is ``LABELS[i]``; the mapping is not guessed.
LABELS = ("speech_noise", "speech_music", "singing_music", "none")
#: Class groups as they relate to a scene's performance.
LABEL_MODES = {
    "speech_noise": "spoken",
    "speech_music": "spoken",
    "singing_music": "sung",
    "none": "instrumental",
}
MODES = ("spoken", "sung", "instrumental")
#: Probability mass is compared after temperature scaling; a response that does not sum to ~1 is refused.
PROBABILITY_SUM_TOLERANCE = 0.02
#: Absolute tolerance for a single probability being outside [0, 1]. Never clamped.
PROBABILITY_TOLERANCE = 1e-6

#: Execution still requires the complete dynamic manifest/artifact/license/runtime validation below.
EXECUTION_ENABLED = True

MANIFEST_ENV = "VRGDG_AUDIO_AFFECT_SMAD_MANIFEST"
ARTIFACTS_ROOT_ENV = "VRGDG_AUDIO_AFFECT_SMAD_ROOT"
_PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MANIFEST_PATH = os.path.join(_PACKAGE_DIR, "manifests", "smad.manifest.json")
DEFAULT_ARTIFACTS_ROOT = os.path.join(_PACKAGE_DIR, "artifacts", "smad")
_RUNNER_SOURCE_PATH = os.path.join(_PACKAGE_DIR, "runner", "vrgdg_audio_affect_runner", "smad.py")

EXIT_OK = 0
EXIT_USAGE = 2
EXIT_UNAVAILABLE = 3
EXIT_ARTIFACT_INVALID = 4
EXIT_LICENSE_INVALID = 5
EXIT_OUTPUT_INVALID = 6

_EXIT_BY_CODE = {
    contract.PROVIDER_UNAVAILABLE: EXIT_UNAVAILABLE,
    contract.ARTIFACT_INVALID: EXIT_ARTIFACT_INVALID,
    contract.LICENSE_INVALID: EXIT_LICENSE_INVALID,
    contract.PROVIDER_OUTPUT_INVALID: EXIT_OUTPUT_INVALID,
}


def _manifest_path(override: Optional[str] = None) -> str:
    return str(override or os.environ.get(MANIFEST_ENV) or DEFAULT_MANIFEST_PATH)


def _artifacts_root(override: Optional[str] = None) -> str:
    return str(override or os.environ.get(ARTIFACTS_ROOT_ENV) or DEFAULT_ARTIFACTS_ROOT)


def _descriptor_from_validated(validated: Dict[str, Any]) -> Dict[str, Any]:
    """Provider identity including this adapter and runner's own source bytes."""
    descriptor = contract.with_source_identity(
        contract.build_provider_descriptor(validated),
        (("adapter", __file__), ("runner", _RUNNER_SOURCE_PATH)),
    )
    descriptor["classifier_labels"] = list(LABELS)
    descriptor["temperature"] = TEMPERATURE
    return descriptor


def voice_settings() -> Dict[str, Any]:
    """Identity-relevant decision settings, so a threshold change cannot reuse an old analysis."""
    return {
        "version": "smad-vocal-mode-1",
        "labels": list(LABELS),
        "label_modes": dict(LABEL_MODES),
        "temperature": TEMPERATURE,
        "window_us": WINDOW_US,
        "hop_us": HOP_US,
        "min_support_us": MIN_SUPPORT_US,
        "probability_sum_tolerance": PROBABILITY_SUM_TOLERANCE,
    }


# ----------------------------------------------------------------------------------------------------------------------
# Custom-code policy (never trust_remote_code)
# ----------------------------------------------------------------------------------------------------------------------

def validate_code_policy(manifest: Dict[str, Any]) -> Dict[str, Any]:
    """Refuse remote-code execution and require a pinned, reviewed local code set.

    Raises ``ARTIFACT_INVALID`` with an actionable message. Called before the shared contract validation so
    a manifest that asks for remote code is rejected for that reason rather than for a missing hash.
    """
    execution = manifest.get("execution") if isinstance(manifest, dict) else None
    if isinstance(execution, dict) and bool(execution.get("trust_remote_code")):
        raise contract.ProviderContractError(
            contract.ARTIFACT_INVALID,
            "execution.trust_remote_code is set. The Builder never executes downloaded model code: pin the "
            "model's code files as role='code' artifacts with their SHA-256 values, review them, and record "
            "the review in provider.custom_code.",
            provider_id=PROVIDER_ID,
        )
    artifacts = manifest.get("artifacts") if isinstance(manifest, dict) else None
    code_artifacts = [
        entry for entry in artifacts or []
        if isinstance(entry, dict) and str(entry.get("role") or "").strip().lower() == "code"
    ]
    if not code_artifacts:
        raise contract.ProviderContractError(
            contract.ARTIFACT_INVALID,
            "SMAD ships custom modelling code, so the manifest must pin at least one role='code' artifact "
            "before the runner can load the checkpoint. Unpinned remote code is never imported.",
            provider_id=PROVIDER_ID,
        )
    provider = manifest.get("provider") if isinstance(manifest, dict) else None
    block = (provider or {}).get("custom_code")
    if not isinstance(block, dict):
        raise contract.ProviderContractError(
            contract.ARTIFACT_INVALID,
            "The manifest has no provider.custom_code block. Record pinned=true, reviewed=true, a reviewer, "
            "a reviewed_date and the code source after reviewing the pinned model code.",
            provider_id=PROVIDER_ID,
        )
    if block.get("pinned") is not True:
        raise contract.ProviderContractError(
            contract.ARTIFACT_INVALID,
            "provider.custom_code.pinned must be true: the code files are pinned by revision and SHA-256.",
            provider_id=PROVIDER_ID,
        )
    if block.get("reviewed") is not True:
        raise contract.ProviderContractError(
            contract.ARTIFACT_INVALID,
            "provider.custom_code.reviewed must be true. Unreviewed model code is never imported, even when "
            "it is hash-pinned.",
            provider_id=PROVIDER_ID,
        )
    for key in ("reviewer", "reviewed_date", "source"):
        if not str(block.get(key) or "").strip():
            raise contract.ProviderContractError(
                contract.ARTIFACT_INVALID,
                f"provider.custom_code.{key} is missing; the code review must be attributable.",
                provider_id=PROVIDER_ID,
            )
    noncommercial = str(block.get("training_data_position") or "").strip().lower()
    if noncommercial not in ("noncommercial", "non-commercial", "unverified"):
        raise contract.ProviderContractError(
            contract.ARTIFACT_INVALID,
            "provider.custom_code.training_data_position must record the training-corpus position "
            "('noncommercial' or 'unverified'); the published MIT tag covers code and weights only.",
            provider_id=PROVIDER_ID,
        )
    return {
        "pinned": True,
        "reviewed": True,
        "reviewer": str(block.get("reviewer")),
        "reviewed_date": str(block.get("reviewed_date")),
        "source": str(block.get("source")),
        "training_data_position": noncommercial,
        "code_artifact_ids": [str(entry.get("id") or "") for entry in code_artifacts],
    }


# ----------------------------------------------------------------------------------------------------------------------
# Availability, catalog and identity
# ----------------------------------------------------------------------------------------------------------------------

def availability() -> Dict[str, Any]:
    """Return the dynamic availability record. Never raises."""
    entry = contract.availability(
        provider_id=PROVIDER_ID,
        provider_version=PROVIDER_VERSION,
        default_manifest_path=DEFAULT_MANIFEST_PATH,
        manifest_env=MANIFEST_ENV,
        default_artifacts_root=DEFAULT_ARTIFACTS_ROOT,
        artifacts_root_env=ARTIFACTS_ROOT_ENV,
        expected_sample_rate=INPUT_SAMPLE_RATE,
        expected_window_us=WINDOW_US,
        expected_hop_us=HOP_US,
        expected_min_support_us=MIN_SUPPORT_US,
        execution_enabled=EXECUTION_ENABLED,
    )
    entry["label"] = PROVIDER_LABEL
    entry["kind"] = PROVIDER_KIND
    entry["classifier_labels"] = list(LABELS)
    return entry


def catalog_entry() -> Dict[str, Any]:
    """Catalog row for the vocal-mode provider. ``available`` is false unless the whole chain is runnable."""
    entry = availability()
    return {
        "id": PROVIDER_ID,
        "label": PROVIDER_LABEL,
        "kind": PROVIDER_KIND,
        "available": bool(entry.get("available")),
        "reason": str(entry.get("reason") or ""),
        "version": str(entry.get("version") or PROVIDER_VERSION),
        "artifacts_valid": bool(entry.get("artifacts_valid")),
        "runtime_ready": bool(entry.get("runtime_ready")),
        "execution_enabled": bool(entry.get("execution_enabled")),
        "code": str(entry.get("code") or ""),
        "window_us": int(entry.get("window_us") or WINDOW_US),
        "hop_us": int(entry.get("hop_us") or HOP_US),
        "input_sample_rate": int(entry.get("input_sample_rate") or INPUT_SAMPLE_RATE),
        "classifier_labels": list(entry.get("classifier_labels") or LABELS),
    }


def validated_manifest(manifest_path: Optional[str] = None, artifacts_root: Optional[str] = None) -> Dict[str, Any]:
    """Load, check the code policy and fully validate the pinned manifest.

    Raises an actionable contract error when the environment is missing, the code is unpinned/unreviewed,
    an artifact hash or the license chain does not validate, or a window/rate declaration disagrees with
    this adapter.
    """
    path = _manifest_path(manifest_path)
    manifest = contract.load_manifest(path)
    custom_code = validate_code_policy(manifest)
    validated = contract.validate_manifest(
        manifest,
        manifest_path=path,
        artifacts_root=_artifacts_root(artifacts_root),
        provider_id=PROVIDER_ID,
        provider_version=PROVIDER_VERSION,
        expected_sample_rate=INPUT_SAMPLE_RATE,
        expected_window_us=WINDOW_US,
        expected_hop_us=HOP_US,
        expected_min_support_us=MIN_SUPPORT_US,
    )
    validated["custom_code"] = custom_code
    return validated


def descriptor(manifest_path: Optional[str] = None, artifacts_root: Optional[str] = None) -> Dict[str, Any]:
    """Provider identity block for the analysis record. Never guesses a revision or hash."""
    return _descriptor_from_validated(validated_manifest(manifest_path, artifacts_root))


def decode_command(source_path: str, *, ffmpeg_bin: str = "ffmpeg") -> List[str]:
    """Deterministic FFmpeg argv at the model-required 16 kHz mono rate."""
    return contract.decode_command(source_path, sample_rate=INPUT_SAMPLE_RATE, ffmpeg_bin=ffmpeg_bin)


def plan(duration_us: int) -> List[Dict[str, Any]]:
    """4 s / 1 s window plan keeping only windows that hold a full 4 s of real audio.

    The model's unit of decision is one whole 4 s window, so a window that would be zero-padded is not
    planned at all: it can never receive a label. A source shorter than 4 s therefore has no plan and the
    Builder reports that instead of classifying padded silence.
    """
    windows = contract.plan_windows(duration_us, window_us=WINDOW_US, hop_us=HOP_US, min_support_us=MIN_SUPPORT_US)
    return [window for window in windows if int(window.get("pad_us") or 0) == 0]


# ----------------------------------------------------------------------------------------------------------------------
# Prediction mapping
# ----------------------------------------------------------------------------------------------------------------------

def _probability(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise contract.ProviderContractError(
            contract.PROVIDER_OUTPUT_INVALID,
            f"The class probability for {label!r} must be a number.",
        )
    number = float(value)
    if not math.isfinite(number):
        raise contract.ProviderContractError(
            contract.PROVIDER_OUTPUT_INVALID, f"The class probability for {label!r} is not finite."
        )
    if number < -PROBABILITY_TOLERANCE or number > 1.0 + PROBABILITY_TOLERANCE:
        raise contract.ProviderContractError(
            contract.PROVIDER_OUTPUT_INVALID,
            f"The class probability for {label!r} is {number}, outside [0, 1]. Do not clamp provider output.",
        )
    return round(min(1.0, max(0.0, number)), 6)


def _validate_label_set(probabilities: Dict[str, float]) -> None:
    """Refuse an unknown or missing class label before any arithmetic, so the message names the cause."""
    unknown = sorted(set(probabilities) - set(LABELS))
    if unknown:
        raise contract.ProviderContractError(
            contract.PROVIDER_OUTPUT_INVALID,
            f"Unknown class labels {unknown}; the pinned labels are {list(LABELS)}. A label order is never guessed.",
        )
    missing = [label for label in LABELS if label not in probabilities]
    if missing:
        raise contract.ProviderContractError(
            contract.PROVIDER_OUTPUT_INVALID,
            f"Missing class probabilities for {missing}; the pinned labels are {list(LABELS)}.",
        )


def label_for_probabilities(probabilities: Dict[str, float]) -> Dict[str, Any]:
    """Dominant label, its probability, the mode group and the runner-up margin.

    Ties resolve to the earlier label in the pinned order so the result is deterministic. A near-tie is
    reported as a small margin rather than being hidden; callers decide how to treat it.
    """
    _validate_label_set(probabilities)
    ordered = [(label, float(probabilities[label])) for label in LABELS]
    best_label, best_probability = ordered[0]
    for label, probability in ordered[1:]:
        if probability > best_probability:
            best_label, best_probability = label, probability
    runner_up = max((probability for label, probability in ordered if label != best_label), default=0.0)
    return {
        "label": best_label,
        "probability": round(best_probability, 6),
        "mode": LABEL_MODES[best_label],
        "margin": round(best_probability - runner_up, 6),
    }


def voice_windows_from_predictions(
    predictions: Sequence[Any],
    windows: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Map per-window class probabilities onto record-compatible ``voice_windows``.

    A ``None`` prediction, ``{"valid": false}`` or a zero-real-audio window becomes an uncovered window
    (``valid: false`` with a reason) instead of a neutral label. Nothing is clamped, rescaled or invented.
    """
    if len(predictions) != len(windows):
        raise contract.ProviderContractError(
            contract.PROVIDER_OUTPUT_INVALID,
            f"The provider returned {len(predictions)} predictions for {len(windows)} planned windows.",
        )
    result: List[Dict[str, Any]] = []
    for prediction, window in zip(predictions, windows):
        record_window: Dict[str, Any] = {
            "index": int(window["index"]),
            "start_us": int(window["start_us"]),
            "end_us": int(window["end_us"]),
            "support_start_us": int(window["support_start_us"]),
            "support_end_us": int(window["support_end_us"]),
            "pad_us": int(window.get("pad_us") or 0),
        }
        if int(window.get("pad_us") or 0) > 0:
            record_window["voice"] = {"valid": False, "reason": "no_full_window_audio"}
            result.append(record_window)
            continue
        if prediction is None or (isinstance(prediction, dict) and prediction.get("valid") is False):
            reason = "provider_returned_no_prediction"
            if isinstance(prediction, dict) and str(prediction.get("reason") or "").strip():
                reason = str(prediction["reason"]).strip()
            record_window["voice"] = {"valid": False, "reason": reason}
            result.append(record_window)
            continue
        if not isinstance(prediction, dict):
            raise contract.ProviderContractError(
                contract.PROVIDER_OUTPUT_INVALID,
                "Every provider prediction must be an object, null, or {'valid': false}.",
            )
        probabilities = prediction.get("probabilities")
        if not isinstance(probabilities, dict):
            raise contract.ProviderContractError(
                contract.PROVIDER_OUTPUT_INVALID,
                "Every SMAD prediction must carry a 'probabilities' object keyed by the pinned label names.",
            )
        normalized = {str(label): _probability(value, str(label)) for label, value in probabilities.items()}
        _validate_label_set(normalized)
        total = sum(normalized[label] for label in LABELS)
        if abs(total - 1.0) > PROBABILITY_SUM_TOLERANCE:
            raise contract.ProviderContractError(
                contract.PROVIDER_OUTPUT_INVALID,
                f"The class probabilities sum to {round(total, 6)}, which is not a temperature-scaled softmax "
                f"distribution (tolerance {PROBABILITY_SUM_TOLERANCE}). Apply the published temperature before "
                "reporting probabilities; the Builder never rescales provider output.",
            )
        top = label_for_probabilities(normalized)
        record_window["voice"] = {
            "valid": True,
            "label": top["label"],
            "mode": top["mode"],
            "probability": top["probability"],
            "margin": top["margin"],
            "probabilities": {label: normalized[label] for label in LABELS},
        }
        result.append(record_window)
    return result


def _decode_json(source_path: str) -> str:
    return json.dumps(decode_command(source_path), ensure_ascii=True, separators=(",", ":"))


def run_voice_analysis(
    source_path: str,
    duration_us: int,
    *,
    output_dir: Optional[str] = None,
    manifest_path: Optional[str] = None,
    artifacts_root: Optional[str] = None,
    cue_ranges: Optional[Sequence[Dict[str, int]]] = None,
) -> Dict[str, Any]:
    """Validate the pinned environment, run the isolated runner, and map its predictions.

    A missing/invalid environment raises its exact actionable error before any decode or model work.
    Inference happens only in the pinned interpreter; this adapter never synthesizes a label.
    """
    import shutil
    import tempfile

    validated = validated_manifest(manifest_path, artifacts_root)
    probe = contract.probe_runtime(validated["execution"], cache=False)
    if not probe.get("ready"):
        raise contract.ProviderContractError(
            contract.PROVIDER_UNAVAILABLE,
            str(probe.get("reason") or "The pinned SMAD runtime is not ready."),
            provider_id=PROVIDER_ID,
        )
    windows = plan(int(duration_us))
    if not windows:
        raise contract.ProviderContractError(
            contract.PROVIDER_OUTPUT_INVALID,
            f"The audio is shorter than one {WINDOW_US // 1_000_000} s window, so there is nothing SMAD can "
            "classify. Extend the main audio or skip vocal mode analysis.",
            provider_id=PROVIDER_ID,
        )
    workdir = tempfile.mkdtemp(prefix="smad-", dir=output_dir or None)
    output_path = os.path.join(workdir, "predictions.json")
    try:
        payload = contract.run_pinned_provider(
            validated,
            source_path=source_path,
            duration_us=int(duration_us),
            output_path=output_path,
            extra_args=["--decode-json", _decode_json(source_path), "--cue-ranges-json",
                        json.dumps(list(cue_ranges or []), separators=(",", ":"))],
        )
        voice_windows = voice_windows_from_predictions(payload["predictions"], windows)
        expected = list(cue_ranges or [])
        raw_cues = payload.get("cue_predictions") or []
        if len(raw_cues) != len(expected):
            raise contract.ProviderContractError(contract.PROVIDER_OUTPUT_INVALID, "SMAD returned the wrong number of padded cue predictions.")
        padded_cues = []
        for requested, result in zip(expected, raw_cues):
            start, end = int(requested["start_us"]), int(requested["end_us"])
            if not isinstance(result, dict) or result.get("start_us") != start or result.get("end_us") != end:
                raise contract.ProviderContractError(contract.PROVIDER_OUTPUT_INVALID, "SMAD returned mismatched padded cue bounds.")
            synthetic = {"index": 0, "start_us": start, "end_us": end,
                         "support_start_us": start, "support_end_us": end, "pad_us": 0}
            voice = voice_windows_from_predictions([result.get("prediction")], [synthetic])[0]["voice"]
            padded_cues.append({"start_us": start, "end_us": end, "voice": voice,
                                "padding_us": WINDOW_US - (end - start)})
        return {
            "provider": _descriptor_from_validated(validated),
            "voice_windows": voice_windows,
            "padded_cues": padded_cues,
            "window_plan": windows,
            "predictions": payload["predictions"],
            "warnings": [str(item) for item in (payload.get("warnings") or [])],
            "errors": [str(item) for item in (payload.get("errors") or [])],
        }
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def _seal(path: str) -> int:
    try:
        with open(path, "r", encoding="utf-8") as handle:
            manifest = json.load(handle)
    except (OSError, ValueError) as exc:
        print(f"Could not read manifest {path!r}: {exc}", file=sys.stderr)
        return EXIT_ARTIFACT_INVALID
    sealed = contract.seal_manifest(manifest)
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as handle:
        json.dump(sealed, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(tmp_path, path)
    print(sealed["manifest_sha256"])
    return EXIT_OK


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="SMAD speech/singing provider (contract/entrypoint).")
    parser.add_argument("--source", default="")
    parser.add_argument("--duration-us", type=int, default=0)
    parser.add_argument("--output", default="")
    parser.add_argument("--manifest", default="")
    parser.add_argument("--artifacts-root", default="")
    parser.add_argument("--print-windows", action="store_true")
    parser.add_argument("--seal-manifest", default="")
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.seal_manifest:
        return _seal(str(args.seal_manifest))
    try:
        if args.print_windows:
            if args.duration_us <= 0:
                parser.error("--print-windows requires a positive --duration-us")
            windows = plan(int(args.duration_us))
            print(json.dumps({"provider": PROVIDER_ID, "window_us": WINDOW_US, "hop_us": HOP_US,
                              "windows": windows}, indent=2, sort_keys=True))
            return EXIT_OK
        if not args.source or int(args.duration_us) <= 0 or not args.output:
            parser.error("--source, a positive --duration-us and --output are required")
        result = run_voice_analysis(
            str(args.source),
            int(args.duration_us),
            output_dir=os.path.dirname(os.path.abspath(args.output)) or None,
            manifest_path=str(args.manifest) if args.manifest else None,
            artifacts_root=str(args.artifacts_root) if args.artifacts_root else None,
        )
        with open(args.output, "w", encoding="utf-8") as handle:
            json.dump({"voice_windows": result["voice_windows"],
                       "provider": result["provider"],
                       "warnings": result["warnings"],
                       "errors": result["errors"]}, handle, indent=2, sort_keys=True)
            handle.write("\n")
        print(args.output)
        return EXIT_OK
    except contract.ProviderContractError as exc:
        print(json.dumps({"ok": False, "code": exc.code, "error": exc.message, "details": exc.details},
                         sort_keys=True), file=sys.stderr)
        return _EXIT_BY_CODE.get(exc.code, EXIT_UNAVAILABLE)


if __name__ == "__main__":  # pragma: no cover - exercised as a subprocess in tests
    raise SystemExit(main())
