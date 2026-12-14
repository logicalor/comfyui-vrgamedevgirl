"""Offline, hash-pinned Essentia MusiCNN valence/arousal inference.

The Builder adapter invokes this module in a separate CPU environment. Manifest/artifact validation is
standard-library-only; Essentia and NumPy are imported only after every artifact has been verified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Dict, List, Sequence, Tuple


class RunnerError(RuntimeError):
    pass


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _manifest_hash(manifest: Dict[str, Any]) -> str:
    body = dict(manifest)
    body.pop("manifest_sha256", None)
    return hashlib.sha256(_canonical_json(body).encode("utf-8")).hexdigest()


def _safe_child(root: Path, relative: Any, label: str) -> Path:
    text = str(relative or "").strip()
    if not text or "\x00" in text or "://" in text or os.path.isabs(text):
        raise RunnerError(f"{label} must be a local relative path.")
    normalized = os.path.normpath(text)
    if normalized == ".." or normalized.startswith(".." + os.sep):
        raise RunnerError(f"{label} escapes its configured root.")
    root_real = root.resolve()
    candidate = (root_real / normalized).resolve()
    try:
        candidate.relative_to(root_real)
    except ValueError as exc:
        raise RunnerError(f"{label} escapes its configured root.") from exc
    return candidate


def _load_and_validate(args: argparse.Namespace) -> Tuple[Dict[str, Any], Dict[str, Path], Dict[str, Any]]:
    manifest_path = Path(args.manifest).resolve()
    with manifest_path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    if not isinstance(manifest, dict):
        raise RunnerError("The provider manifest must be a JSON object.")
    actual_hash = _manifest_hash(manifest)
    if str(manifest.get("manifest_sha256") or "") != actual_hash:
        raise RunnerError("The provider manifest hash is invalid; reseal it after any edit.")
    if args.manifest_sha256 != actual_hash:
        raise RunnerError("The provider manifest changed between adapter validation and runner startup.")
    provider = manifest.get("provider") or {}
    if provider.get("id") != "essentia" or provider.get("version") != "2.1":
        raise RunnerError("The sealed manifest is not for Essentia 2.1.")
    audio = manifest.get("audio") or {}
    expected = {
        "input_sample_rate": int(args.input_sample_rate),
        "channels": 1,
        "window_us": int(args.window_us),
        "hop_us": int(args.hop_us),
        "min_support_us": int(args.min_support_us),
    }
    for key, value in expected.items():
        if int(audio.get(key) or 0) != value:
            raise RunnerError(f"Manifest audio.{key} does not match the adapter request.")

    runner_config = manifest.get("runner") or {}
    root_value = str(args.artifacts_root or runner_config.get("artifacts_root") or "").strip()
    if not root_value:
        raise RunnerError("The manifest runner.artifacts_root is missing.")
    root = Path(root_value)
    if not root.is_absolute():
        root = manifest_path.parent / root
    root = root.resolve()
    if not root.is_dir():
        raise RunnerError(f"The pinned artifact root does not exist: {root}")
    paths: Dict[str, Path] = {}
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, list) or not artifacts:
        raise RunnerError("The sealed manifest lists no artifacts.")
    for entry in artifacts:
        identifier = str((entry or {}).get("id") or "")
        if not identifier or identifier in paths:
            raise RunnerError("Artifact ids must be non-empty and unique.")
        path = _safe_child(root, entry.get("path"), f"Artifact {identifier!r}")
        if not path.is_file():
            raise RunnerError(f"Required artifact {identifier!r} is missing: {path}")
        if int(entry.get("size_bytes") or 0) != path.stat().st_size:
            raise RunnerError(f"Artifact {identifier!r} has an unexpected file size.")
        if _sha256_file(path) != str(entry.get("sha256") or "").lower():
            raise RunnerError(f"Artifact {identifier!r} failed its SHA-256 check.")
        paths[identifier] = path

    taxonomy_block = manifest.get("taxonomy") or {}
    taxonomy_path = _safe_child(manifest_path.parent, taxonomy_block.get("path"), "taxonomy.path")
    if not taxonomy_path.is_file() or _sha256_file(taxonomy_path) != str(taxonomy_block.get("sha256") or ""):
        raise RunnerError("The pinned taxonomy is missing or failed its SHA-256 check.")
    with taxonomy_path.open("r", encoding="utf-8") as handle:
        taxonomy = json.load(handle)
    if taxonomy.get("provider_id") != "essentia" or taxonomy.get("provider_version") != "2.1":
        raise RunnerError("The pinned taxonomy belongs to a different provider.")
    if taxonomy.get("dimensional_scope") != "static-model-estimate" or taxonomy.get("labels") != []:
        raise RunnerError("Essentia taxonomy must declare static estimates and an empty mood-label list.")
    return manifest, paths, taxonomy


def _plan_windows(duration_us: int, window_us: int, hop_us: int, min_support_us: int) -> List[Dict[str, int]]:
    if duration_us <= 0:
        raise RunnerError("The source duration must be positive.")
    windows: List[Dict[str, int]] = []
    starts = list(range(0, duration_us, hop_us))
    for position, start in enumerate(starts):
        support_end = min(start + window_us, duration_us)
        remaining = duration_us - start
        if position == len(starts) - 1 and windows and remaining < min_support_us:
            previous = windows[-1]
            previous["support_end_us"] = max(previous["support_end_us"], duration_us)
            previous["end_us"] = max(previous["end_us"], previous["support_end_us"])
            previous["pad_us"] = previous["end_us"] - previous["support_end_us"]
            break
        windows.append({
            "index": len(windows),
            "start_us": start,
            "end_us": start + window_us,
            "support_start_us": start,
            "support_end_us": support_end,
            "pad_us": start + window_us - support_end,
        })
    if not windows:
        raise RunnerError("The source produced no inference windows.")
    return windows


def _decode(argv: Sequence[str], timeout: int) -> Any:
    if not isinstance(argv, list) or not argv or any(not isinstance(item, str) or not item for item in argv):
        raise RunnerError("The adapter supplied an invalid decode argv.")
    import numpy as np
    try:
        result = subprocess.run(
            list(argv), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            check=False, shell=False, timeout=timeout,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise RunnerError(f"Deterministic FFmpeg decode failed: {exc}") from exc
    if result.returncode != 0:
        detail = (result.stderr or b"").decode("utf-8", "replace").strip().splitlines()
        raise RunnerError(f"Deterministic FFmpeg decode failed: {detail[-1] if detail else result.returncode}")
    if len(result.stdout) % 4:
        raise RunnerError("FFmpeg returned a truncated float32 PCM stream.")
    samples = np.frombuffer(result.stdout, dtype="<f4")
    if samples.size == 0 or not np.isfinite(samples).all():
        raise RunnerError("Decoded audio is empty or contains non-finite samples.")
    return samples


def _metadata(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise RunnerError(f"Model metadata is not a JSON object: {path}")
    return value


def _native_pair(values: Any, label: str) -> Tuple[float, float]:
    try:
        valence, arousal = float(values[0]), float(values[1])
    except (TypeError, ValueError, IndexError) as exc:
        raise RunnerError(f"{label} did not return a (valence, arousal) pair.") from exc
    if not math.isfinite(valence) or not math.isfinite(arousal):
        raise RunnerError(f"{label} returned non-finite valence/arousal.")
    if not 1.0 <= valence <= 9.0 or not 1.0 <= arousal <= 9.0:
        raise RunnerError(f"{label} returned VA outside the native 1-9 scale: {valence}, {arousal}.")
    return valence, arousal


def _native_pair_or_error(values: Any, label: str) -> Tuple[Any, str]:
    try:
        return _native_pair(values, label), ""
    except RunnerError as exc:
        return None, str(exc)


def _validate_installed_runtime(manifest: Dict[str, Any], artifacts: Dict[str, Path]) -> None:
    """Verify distribution metadata and every installed wheel payload file before Essentia import."""
    import importlib.metadata
    import zipfile

    expected_package = str((manifest.get("runner") or {}).get("essentia_package_version") or "")
    installed_package = importlib.metadata.version("essentia-tensorflow")
    if not expected_package or installed_package != expected_package:
        raise RunnerError(
            f"Essentia runtime version {installed_package!r} does not match the sealed {expected_package!r}."
        )
    distribution = importlib.metadata.distribution("essentia-tensorflow")
    base = Path(distribution.locate_file("")).resolve()
    compared = 0
    with zipfile.ZipFile(artifacts["provider-code"]) as wheel:
        for info in wheel.infolist():
            if info.is_dir() or ".dist-info/" in info.filename:
                continue
            relative = Path(info.filename)
            if relative.is_absolute() or ".." in relative.parts:
                raise RunnerError("The pinned Essentia wheel contains an unsafe path.")
            installed = (base / relative).resolve()
            try:
                installed.relative_to(base)
            except ValueError as exc:
                raise RunnerError("An installed Essentia file escapes the distribution root.") from exc
            if not installed.is_file():
                raise RunnerError(f"Installed Essentia payload is missing: {relative}")
            wheel_digest = hashlib.sha256()
            with wheel.open(info, "r") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    wheel_digest.update(chunk)
            if _sha256_file(installed) != wheel_digest.hexdigest():
                raise RunnerError(f"Installed Essentia payload differs from the pinned wheel: {relative}")
            compared += 1
    if compared == 0:
        raise RunnerError("No installed Essentia payload files could be validated against the wheel.")


def _support_segment(samples: Any, window: Dict[str, int], sample_rate: int) -> Any:
    """Return only real support; nominal padding is metadata, never model input."""
    start = int(window["support_start_us"] * sample_rate // 1_000_000)
    stop = min(int(window["support_end_us"] * sample_rate // 1_000_000), int(samples.size))
    return samples[start:stop]


def _predict(args: argparse.Namespace, manifest: Dict[str, Any], artifacts: Dict[str, Path]) -> Dict[str, Any]:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["ROCR_VISIBLE_DEVICES"] = ""
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    _validate_installed_runtime(manifest, artifacts)
    import numpy as np
    from essentia.standard import TensorflowPredict2D, TensorflowPredictMusiCNN

    shared_metadata = _metadata(artifacts["musicnn-config"])
    if shared_metadata.get("inference", {}).get("sample_rate") != int(args.input_sample_rate):
        raise RunnerError("MusiCNN metadata sample rate does not match the adapter.")
    if shared_metadata.get("inference", {}).get("algorithm") != "TensorflowPredictMusiCNN":
        raise RunnerError("MusiCNN metadata names an unsupported inference algorithm.")
    embedding_outputs = shared_metadata.get("schema", {}).get("outputs") or []
    if not any(item.get("name") == "model/dense/BiasAdd" and item.get("shape") == [1, 200] for item in embedding_outputs):
        raise RunnerError("MusiCNN metadata does not declare the pinned 200-dimensional embedding output.")

    model_ids = ("deam", "emomusic", "muse")
    heads: Dict[str, Any] = {}
    for model_id in model_ids:
        metadata = _metadata(artifacts[f"{model_id}-config"])
        if metadata.get("classes") != ["valence", "arousal"]:
            raise RunnerError(f"{model_id} metadata has an unexpected class taxonomy.")
        outputs = metadata.get("schema", {}).get("outputs") or []
        if not any(item.get("name") == "model/Identity" and item.get("shape") == [2] for item in outputs):
            raise RunnerError(f"{model_id} metadata does not declare model/Identity with two outputs.")
        inference = metadata.get("inference") or {}
        if inference.get("sample_rate") != int(args.input_sample_rate) or inference.get("algorithm") != "TensorflowPredict2D":
            raise RunnerError(f"{model_id} metadata has incompatible inference settings.")
        embedding = inference.get("embedding_model") or {}
        if embedding.get("model_name") != "msd-musicnn-1" or embedding.get("algorithm") != "TensorflowPredictMusiCNN":
            raise RunnerError(f"{model_id} does not reference the pinned MusiCNN embedding model.")

    embedding_model = TensorflowPredictMusiCNN(
        graphFilename=str(artifacts["musicnn-model"]),
        output="model/dense/BiasAdd",
        batchSize=1,
    )
    for model_id in model_ids:
        heads[model_id] = TensorflowPredict2D(
            graphFilename=str(artifacts[f"{model_id}-model"]),
            output="model/Identity",
            batchSize=1,
        )

    decode_argv = json.loads(args.decode_json)
    timeout = int((manifest.get("execution") or {}).get("timeout_seconds") or 900)
    samples = _decode(decode_argv, timeout)
    rate = int(args.input_sample_rate)
    windows = _plan_windows(int(args.duration_us), int(args.window_us), int(args.hop_us), int(args.min_support_us))
    predictions: List[Dict[str, Any]] = []
    warnings: List[str] = []
    for window in windows:
        segment = _support_segment(samples, window, rate)
        if segment.size == 0:
            predictions.append({"valid": False})
            warnings.append(f"Window {window['index']} has no real audio support and was not inferred.")
            continue
        embeddings = np.asarray(embedding_model(segment), dtype=np.float32)
        if embeddings.size == 0:
            predictions.append({"valid": False})
            warnings.append(
                f"Window {window['index']} has too little real audio for one MusiCNN patch and was not inferred."
            )
            continue
        if embeddings.ndim != 2 or embeddings.shape[1] != 200:
            raise RunnerError(f"Window {window['index']} produced invalid MusiCNN embeddings: {embeddings.shape}.")
        if not np.isfinite(embeddings).all():
            raise RunnerError(f"Window {window['index']} produced non-finite embeddings.")
        variants: Dict[str, Any] = {}
        pairs: List[Tuple[float, float]] = []
        invalid_reason = ""
        for model_id in model_ids:
            raw = np.asarray(heads[model_id](embeddings), dtype=np.float32)
            if raw.size != embeddings.shape[0] * 2:
                raise RunnerError(
                    f"Window {window['index']} {model_id} output shape {raw.shape} does not match "
                    f"{embeddings.shape[0]} embedding patches."
                )
            patch_values = raw.reshape(-1, 2)
            if not np.isfinite(patch_values).all():
                invalid_reason = f"Window {window['index']} {model_id} returned non-finite patch predictions."
                break
            pair, pair_error = _native_pair_or_error(
                patch_values.mean(axis=0), f"Window {window['index']} {model_id}"
            )
            if pair_error:
                invalid_reason = pair_error
                break
            variants[model_id] = {
                "valence_native": pair[0],
                "arousal_native": pair[1],
                "patch_count": int(embeddings.shape[0]),
            }
            pairs.append(pair)
        if not invalid_reason:
            ensemble, ensemble_error = _native_pair_or_error(
                np.asarray(pairs, dtype=np.float64).mean(axis=0), f"Window {window['index']} ensemble"
            )
            invalid_reason = ensemble_error
        if invalid_reason:
            warnings.append(f"{invalid_reason} The window was left uncovered; no values were clamped or replaced.")
            predictions.append({"valid": False})
            continue
        predictions.append({
            "valence_native": ensemble[0],
            "arousal_native": ensemble[1],
            "mood_scores": {},
            "model_variants": variants,
        })
    return {
        "predictions": predictions,
        "warnings": [
            "Essentia VA is the arithmetic mean of the DEAM, emoMusic and MuSe static model estimates; "
            "per-head values are retained, no mood labels are inferred, and padded samples are never analyzed."
        ] + warnings,
        "errors": [],
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Offline hash-pinned Essentia VA inference.")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--artifacts-root", default="")
    parser.add_argument("--source", required=True)
    parser.add_argument("--duration-us", required=True, type=int)
    parser.add_argument("--output", required=True)
    parser.add_argument("--window-us", required=True, type=int)
    parser.add_argument("--hop-us", required=True, type=int)
    parser.add_argument("--min-support-us", required=True, type=int)
    parser.add_argument("--input-sample-rate", required=True, type=int)
    parser.add_argument("--decode-json", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(list(argv) if argv is not None else None)
    output = Path(args.output).resolve()
    try:
        manifest, artifacts, _taxonomy = _load_and_validate(args)
        decode_argv = json.loads(args.decode_json)
        if not isinstance(decode_argv, list) or len(decode_argv) < 7 or decode_argv[5] != "-i":
            raise RunnerError("The adapter supplied an invalid decode argv.")
        if Path(args.source).resolve() != Path(decode_argv[6]).resolve():
            raise RunnerError("The decode argv source does not match the runner source.")
        payload = _predict(args, manifest, artifacts)
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_name(output.name + ".tmp")
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
        os.replace(temporary, output)
        print(json.dumps({"ok": True, "windows": len(payload["predictions"])}, sort_keys=True))
        return 0
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc) or type(exc).__name__}, sort_keys=True), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
