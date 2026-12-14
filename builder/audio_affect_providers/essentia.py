"""Essentia (DEAM / emoMusic / MuSe) Audio Affect provider adapter.

Pinned manifest, artifacts, label taxonomy, whole-chain license audit, deterministic decode and
windowing, and an isolated subprocess entrypoint. It does not import Essentia into the Builder and never
falls back to another provider.

Essentia's native 1-9 valence/arousal models are used for an independent comparison. The window length
is provider-native and comes from the manifest; the hop is pinned at 5 seconds. Mood labels are optional
for this provider, so the taxonomy may declare an empty label list, but it is still hashed and licensed.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional, Sequence

from . import contract

PROVIDER_ID = "essentia"
PROVIDER_LABEL = "Essentia (DEAM / emoMusic / MuSe)"
PROVIDER_VERSION = "2.1"
PROVIDER_KIND = "model"
DIMENSIONAL_LABEL_SCOPE = contract.DIMENSIONAL_LABEL_SCOPE

#: Essentia's MusiCNN mood models take 16 kHz mono audio.
INPUT_SAMPLE_RATE = 16_000
#: Essentia's window length is provider-native and must be declared by the manifest.
HOP_US = 5_000_000
MIN_SUPPORT_US = 5_000_000
# Execution still requires the complete dynamic manifest/artifact/license/runtime validation below.
EXECUTION_ENABLED = True

MANIFEST_ENV = "VRGDG_AUDIO_AFFECT_ESSENTIA_MANIFEST"
ARTIFACTS_ROOT_ENV = "VRGDG_AUDIO_AFFECT_ESSENTIA_ROOT"
_PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MANIFEST_PATH = os.path.join(_PACKAGE_DIR, "manifests", "essentia.manifest.json")
DEFAULT_ARTIFACTS_ROOT = os.path.join(_PACKAGE_DIR, "artifacts", "essentia")
_RUNNER_SOURCE_PATH = os.path.join(_PACKAGE_DIR, "runner", "vrgdg_audio_affect_runner", "essentia.py")


def _descriptor_from_validated(validated: Dict[str, Any]) -> Dict[str, Any]:
    return contract.with_source_identity(
        contract.build_provider_descriptor(validated),
        (("adapter", __file__), ("runner", _RUNNER_SOURCE_PATH)),
    )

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
        expected_window_us=None,
        expected_hop_us=HOP_US,
        expected_min_support_us=MIN_SUPPORT_US,
        allow_empty_labels=True,
        execution_enabled=EXECUTION_ENABLED,
    )
    entry["label"] = PROVIDER_LABEL
    entry["kind"] = PROVIDER_KIND
    return entry


def catalog_entry() -> Dict[str, Any]:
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
        "window_us": int(entry.get("window_us") or 0),
        "hop_us": int(entry.get("hop_us") or HOP_US),
        "input_sample_rate": int(entry.get("input_sample_rate") or INPUT_SAMPLE_RATE),
    }


def validated_manifest(manifest_path: Optional[str] = None, artifacts_root: Optional[str] = None) -> Dict[str, Any]:
    path = _manifest_path(manifest_path)
    manifest = contract.load_manifest(path)
    return contract.validate_manifest(
        manifest,
        manifest_path=path,
        artifacts_root=_artifacts_root(artifacts_root),
        provider_id=PROVIDER_ID,
        provider_version=PROVIDER_VERSION,
        expected_sample_rate=INPUT_SAMPLE_RATE,
        expected_window_us=None,
        expected_hop_us=HOP_US,
        expected_min_support_us=MIN_SUPPORT_US,
        allow_empty_labels=True,
    )


def descriptor(manifest_path: Optional[str] = None, artifacts_root: Optional[str] = None) -> Dict[str, Any]:
    return _descriptor_from_validated(validated_manifest(manifest_path, artifacts_root))


def decode_command(source_path: str, *, ffmpeg_bin: str = "ffmpeg") -> List[str]:
    """Deterministic FFmpeg argv at Essentia's 16 kHz mono rate."""
    return contract.decode_command(source_path, sample_rate=INPUT_SAMPLE_RATE, ffmpeg_bin=ffmpeg_bin)


def plan(
    duration_us: int,
    *,
    window_us: int,
    hop_us: int = HOP_US,
    min_support_us: int = MIN_SUPPORT_US,
) -> List[Dict[str, Any]]:
    """Window plan using the manifest-declared provider-native window and the pinned 5 s hop."""
    return contract.plan_windows(
        duration_us,
        window_us=int(window_us),
        hop_us=int(hop_us),
        min_support_us=int(min_support_us),
    )


def plan_from_manifest(
    duration_us: int,
    *,
    manifest_path: Optional[str] = None,
    artifacts_root: Optional[str] = None,
) -> List[Dict[str, Any]]:
    validated = validated_manifest(manifest_path, artifacts_root)
    audio = validated["audio"]
    return plan(
        duration_us,
        window_us=int(audio["window_us"]),
        hop_us=int(audio["hop_us"]),
        min_support_us=int(audio["min_support_us"]),
    )


def build_context_windows(
    predictions: Sequence[Any],
    windows: Sequence[Dict[str, Any]],
    *,
    taxonomy_labels: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    """Map native 1-9 VA and retain the individual DEAM/emoMusic/MuSe window estimates."""
    records = contract.context_windows_from_predictions(
        predictions, windows, taxonomy_labels=list(taxonomy_labels or [])
    )
    for record, prediction in zip(records, predictions):
        if not isinstance(prediction, dict) or prediction.get("model_variants") is None:
            continue
        variants = prediction["model_variants"]
        contract._require(isinstance(variants, dict), contract.PROVIDER_OUTPUT_INVALID,
                          "model_variants must be an object when supplied.")
        contract._require(set(variants) == {"deam", "emomusic", "muse"}, contract.PROVIDER_OUTPUT_INVALID,
                          "model_variants must contain exactly deam, emomusic and muse.")
        normalized: Dict[str, Any] = {}
        for model_id in ("deam", "emomusic", "muse"):
            value = variants[model_id]
            contract._require(isinstance(value, dict), contract.PROVIDER_OUTPUT_INVALID,
                              f"Model variant {model_id!r} must be an object.")
            patch_count = value.get("patch_count")
            contract._require(isinstance(patch_count, int) and not isinstance(patch_count, bool) and patch_count > 0,
                              contract.PROVIDER_OUTPUT_INVALID,
                              f"Model variant {model_id!r} needs a positive patch_count.")
            normalized[model_id] = {
                "valence_native": contract._native_value(value.get("valence_native"), f"{model_id}.valence_native"),
                "arousal_native": contract._native_value(value.get("arousal_native"), f"{model_id}.arousal_native"),
                "patch_count": patch_count,
            }
        record["model_variants"] = normalized
    return records


def run_context_analysis(
    source_path: str,
    duration_us: int,
    *,
    output_dir: Optional[str] = None,
    manifest_path: Optional[str] = None,
    artifacts_root: Optional[str] = None,
) -> Dict[str, Any]:
    """Validate the pinned environment, run the isolated runner, and map predictions.

    A missing/invalid environment raises its exact actionable error before any decode or model work.
    No synthetic valence/arousal is ever produced, and temporary prediction JSON is always cleaned up.
    """
    import tempfile

    validated = validated_manifest(manifest_path, artifacts_root)
    probe = contract.probe_runtime(validated["execution"])
    if not probe.get("ready"):
        raise contract.ProviderContractError(
            contract.PROVIDER_UNAVAILABLE,
            str(probe.get("reason") or "The pinned Essentia runtime is not ready."),
            provider_id=PROVIDER_ID,
        )
    audio = validated["audio"]
    windows = plan(
        int(duration_us),
        window_us=int(audio["window_us"]),
        hop_us=int(audio["hop_us"]),
        min_support_us=int(audio["min_support_us"]),
    )
    workdir = tempfile.mkdtemp(prefix="essentia-", dir=output_dir or None)
    output_path = os.path.join(workdir, "predictions.json")
    decode_json = json.dumps(decode_command(source_path), ensure_ascii=True, separators=(",", ":"))
    try:
        payload = contract.run_pinned_provider(
            validated,
            source_path=source_path,
            duration_us=int(duration_us),
            output_path=output_path,
            extra_args=["--decode-json", decode_json],
        )
        return {
            "provider": _descriptor_from_validated(validated),
            "context_windows": build_context_windows(
                payload["predictions"], windows, taxonomy_labels=validated["taxonomy"]["labels"]
            ),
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
    parser = argparse.ArgumentParser(description="Essentia Audio Affect provider (contract/entrypoint).")
    parser.add_argument("--source", default="")
    parser.add_argument("--duration-us", type=int, default=0)
    parser.add_argument("--output", default="")
    parser.add_argument("--manifest", default="")
    parser.add_argument("--artifacts-root", default="")
    parser.add_argument("--window-us", type=int, default=0)
    parser.add_argument("--print-windows", action="store_true")
    parser.add_argument("--seal-manifest", default="")
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.seal_manifest:
        return _seal(str(args.seal_manifest))
    try:
        if args.print_windows:
            if args.duration_us <= 0 or args.window_us <= 0:
                parser.error("--print-windows requires a positive --duration-us and --window-us")
            windows = plan(int(args.duration_us), window_us=int(args.window_us))
            print(json.dumps({"provider": PROVIDER_ID, "window_us": int(args.window_us), "hop_us": HOP_US,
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
