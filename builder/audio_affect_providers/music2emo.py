"""Music2Emotion (unified MER) Audio Affect provider adapter.

This adapter pins the provider environment, manifest, artifacts, label taxonomy, licenses, decode
settings and window plan, and exposes an isolated subprocess entrypoint. It does not import a model into
the Builder, does not fabricate predictions and never silently falls back to the local signal provider.

Environment
-----------
``VRGDG_AUDIO_AFFECT_MUSIC2EMO_MANIFEST``
    Absolute path to the sealed manifest created by the isolated environment setup.
``VRGDG_AUDIO_AFFECT_MUSIC2EMO_ROOT``
    Absolute path to the artifact root containing the hashed MERT/chord/key/classifier weights.

The manifest format is documented in ``docs/AUDIO_AFFECT.md``. A bundled example lives at
``builder/audio_affect_providers/manifests/music2emo.manifest.example.json`` and is intentionally not
usable until it is copied, populated and sealed.

Execution contract
-------------------
The pinned interpreter runs ``execution.runner_module`` with the arguments described in
:func:`builder.audio_affect_providers.contract.run_pinned_provider`. That runner is the only place that
imports Torch/model code. It must read the decode argv supplied in ``--decode-json`` (built by
:func:`decode_command`) and write ``{"predictions": [...]}`` as JSON. The Builder's ComfyUI/Torch/ROCm
environment is never modified or imported.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional, Sequence

from . import contract

PROVIDER_ID = "music2emo"
PROVIDER_LABEL = "Music2Emotion"
PROVIDER_VERSION = "1.0"
PROVIDER_KIND = "model"
DIMENSIONAL_LABEL_SCOPE = contract.DIMENSIONAL_LABEL_SCOPE

#: MERT consumes 24 kHz mono audio; the adapter decodes directly to this rate with no lossy intermediate.
INPUT_SAMPLE_RATE = 24_000
#: 30 s context windows with a 5 s hop. The head is never shifted or padded.
WINDOW_US = 30_000_000
HOP_US = 5_000_000
#: A final partial window needs at least 5 s of real audio; shorter tails merge into the previous window.
MIN_SUPPORT_US = 5_000_000
#: Execution still requires the complete dynamic manifest/artifact/license/runtime validation below.
EXECUTION_ENABLED = True

MANIFEST_ENV = "VRGDG_AUDIO_AFFECT_MUSIC2EMO_MANIFEST"
ARTIFACTS_ROOT_ENV = "VRGDG_AUDIO_AFFECT_MUSIC2EMO_ROOT"
_PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MANIFEST_PATH = os.path.join(_PACKAGE_DIR, "manifests", "music2emo.manifest.json")
DEFAULT_ARTIFACTS_ROOT = os.path.join(_PACKAGE_DIR, "artifacts", "music2emo")
_RUNNER_SOURCE_PATH = os.path.join(_PACKAGE_DIR, "runner", "vrgdg_audio_affect_runner", "music2emo.py")


def _descriptor_from_validated(validated: Dict[str, Any]) -> Dict[str, Any]:
    return contract.with_source_identity(
        contract.build_provider_descriptor(validated),
        (("adapter", __file__), ("runner", _RUNNER_SOURCE_PATH)),
    )

#: Mood taxonomy keys are not hard-coded here. They must come from the pinned taxonomy file so the UI
#: and evaluation never depend on undocumented model-card key names.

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
    return entry


def catalog_entry() -> Dict[str, Any]:
    """Catalog row for the provider picker. ``available`` is false unless the full chain is runnable."""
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
    }


def validated_manifest(manifest_path: Optional[str] = None, artifacts_root: Optional[str] = None) -> Dict[str, Any]:
    """Load and fully validate the pinned manifest. Raises an actionable contract error."""
    path = _manifest_path(manifest_path)
    manifest = contract.load_manifest(path)
    return contract.validate_manifest(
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


def descriptor(manifest_path: Optional[str] = None, artifacts_root: Optional[str] = None) -> Dict[str, Any]:
    """Provider identity block for the analysis record. Never guesses a revision or hash."""
    return _descriptor_from_validated(validated_manifest(manifest_path, artifacts_root))


def decode_command(source_path: str, *, ffmpeg_bin: str = "ffmpeg") -> List[str]:
    """Deterministic FFmpeg argv at the model-required 24 kHz mono rate."""
    return contract.decode_command(source_path, sample_rate=INPUT_SAMPLE_RATE, ffmpeg_bin=ffmpeg_bin)


def plan(duration_us: int) -> List[Dict[str, Any]]:
    """30 s / 5 s window plan with support bounds and zero-padding metadata."""
    return contract.plan_windows(duration_us, window_us=WINDOW_US, hop_us=HOP_US, min_support_us=MIN_SUPPORT_US)


def build_context_windows(
    predictions: Sequence[Any],
    windows: Sequence[Dict[str, Any]],
    *,
    taxonomy_labels: Sequence[str],
) -> List[Dict[str, Any]]:
    """Map native 1-9 VA + mood scores to record-compatible ``context_windows``."""
    return contract.context_windows_from_predictions(predictions, windows, taxonomy_labels=taxonomy_labels)


def _decode_json(source_path: str) -> str:
    return json.dumps(decode_command(source_path), ensure_ascii=True, separators=(",", ":"))


def run_context_analysis(
    source_path: str,
    duration_us: int,
    *,
    output_dir: Optional[str] = None,
    manifest_path: Optional[str] = None,
    artifacts_root: Optional[str] = None,
) -> Dict[str, Any]:
    """Validate the pinned environment, run the isolated runner, and map its predictions.

    A missing/invalid environment raises its exact actionable error before any decode or model work.
    The runner performs inference in the isolated interpreter; this adapter never fakes a prediction.
    Temporary prediction JSON is removed on both success and failure.
    """
    import tempfile

    validated = validated_manifest(manifest_path, artifacts_root)
    probe = contract.probe_runtime(validated["execution"])
    if not probe.get("ready"):
        raise contract.ProviderContractError(
            contract.PROVIDER_UNAVAILABLE,
            str(probe.get("reason") or "The pinned Music2Emotion runtime is not ready."),
            provider_id=PROVIDER_ID,
        )
    windows = plan(int(duration_us))
    workdir = tempfile.mkdtemp(prefix="music2emo-", dir=output_dir or None)
    output_path = os.path.join(workdir, "predictions.json")
    try:
        payload = contract.run_pinned_provider(
            validated,
            source_path=source_path,
            duration_us=int(duration_us),
            output_path=output_path,
            extra_args=["--decode-json", _decode_json(source_path)],
        )
        context_windows = build_context_windows(
            payload["predictions"],
            windows,
            taxonomy_labels=validated["taxonomy"]["labels"],
        )
        return {
            "provider": _descriptor_from_validated(validated),
            "context_windows": context_windows,
            "window_plan": windows,
            "predictions": payload["predictions"],
            "warnings": [str(item) for item in (payload.get("warnings") or [])],
            "errors": [str(item) for item in (payload.get("errors") or [])],
        }
    finally:
        import shutil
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
    parser = argparse.ArgumentParser(description="Music2Emotion Audio Affect provider (contract/entrypoint).")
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
        result = run_context_analysis(
            str(args.source),
            int(args.duration_us),
            output_dir=os.path.dirname(os.path.abspath(args.output)) or None,
            manifest_path=str(args.manifest) if args.manifest else None,
            artifacts_root=str(args.artifacts_root) if args.artifacts_root else None,
        )
        with open(args.output, "w", encoding="utf-8") as handle:
            json.dump({"context_windows": result["context_windows"],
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
