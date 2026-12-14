"""Hash-pinned, offline Music2Emotion inference runner.

The Builder adapter invokes this module in an isolated interpreter. Validation uses only the standard
library. Torch, Transformers and the pinned upstream source are imported only after the sealed manifest,
all artifacts and the taxonomy have been verified. No runtime download or provider fallback is allowed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tarfile
import tempfile
from typing import Any, Dict, List, Sequence, Tuple


class RunnerError(RuntimeError):
    """A concise user-facing inference or artifact error."""


def _native_pair_or_error(valence: Any, arousal: Any) -> Tuple[Any, str]:
    try:
        valence = float(valence)
        arousal = float(arousal)
    except (TypeError, ValueError) as exc:
        return None, "valence/arousal is not numeric"
    if not math.isfinite(valence) or not math.isfinite(arousal):
        return None, f"non-finite valence/arousal ({valence}, {arousal})"
    if not 1.0 <= valence <= 9.0 or not 1.0 <= arousal <= 9.0:
        return None, f"VA outside the native 1-9 scale ({valence:.6f}, {arousal:.6f})"
    return (valence, arousal), ""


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


def _load_and_validate(args: argparse.Namespace) -> Tuple[Dict[str, Any], Path, Dict[str, Path], Dict[str, Any]]:
    manifest_path = Path(args.manifest).resolve()
    with manifest_path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    if not isinstance(manifest, dict):
        raise RunnerError("The provider manifest must be a JSON object.")
    actual_hash = _manifest_hash(manifest)
    if str(manifest.get("manifest_sha256") or "") != actual_hash:
        raise RunnerError("The provider manifest hash is invalid; reseal the manifest after any edit.")
    if args.manifest_sha256 != actual_hash:
        raise RunnerError("The provider manifest changed between adapter validation and runner startup.")

    provider = manifest.get("provider") or {}
    if provider.get("id") != "music2emo" or provider.get("version") != "1.0":
        raise RunnerError("The sealed manifest is not for Music2Emotion 1.0.")
    audio = manifest.get("audio") or {}
    expected_audio = {
        "input_sample_rate": int(args.input_sample_rate),
        "channels": 1,
        "window_us": int(args.window_us),
        "hop_us": int(args.hop_us),
        "min_support_us": int(args.min_support_us),
    }
    for key, expected in expected_audio.items():
        if int(audio.get(key) or 0) != expected:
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
        if not isinstance(entry, dict):
            raise RunnerError("Every artifact entry must be an object.")
        identifier = str(entry.get("id") or "")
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
    labels = taxonomy.get("labels") if isinstance(taxonomy, dict) else None
    if not isinstance(labels, list) or not labels or any(not isinstance(item, str) or not item for item in labels):
        raise RunnerError("The pinned taxonomy has no valid labels.")
    if taxonomy.get("provider_id") != "music2emo" or taxonomy.get("provider_version") != "1.0":
        raise RunnerError("The pinned taxonomy belongs to a different provider.")
    if taxonomy.get("dimensional_scope") != "static-model-estimate":
        raise RunnerError("The taxonomy has an invalid dimensional scope.")
    return manifest, root, paths, taxonomy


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
    try:
        import numpy as np
        result = subprocess.run(
            list(argv),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
            shell=False,
            timeout=timeout,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise RunnerError(f"Deterministic FFmpeg decode failed: {exc}") from exc
    if result.returncode != 0:
        detail = (result.stderr or b"").decode("utf-8", "replace").strip().splitlines()
        raise RunnerError(f"Deterministic FFmpeg decode failed: {detail[-1] if detail else result.returncode}")
    if len(result.stdout) % 4:
        raise RunnerError("FFmpeg returned a truncated float32 PCM stream.")
    samples = np.frombuffer(result.stdout, dtype="<f4")
    if samples.size == 0:
        raise RunnerError("FFmpeg returned no audio samples.")
    if not np.isfinite(samples).all():
        raise RunnerError("Decoded audio contains non-finite samples.")
    return samples


def _extract_source(archive: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as bundle:
        members = bundle.getmembers()
        for member in members:
            path = PurePosixPath(member.name)
            if path.is_absolute() or ".." in path.parts or not (member.isfile() or member.isdir()):
                raise RunnerError("The pinned provider source archive contains an unsafe entry.")
        bundle.extractall(destination, members=members, filter="data")


def _link_inference_data(workdir: Path, artifacts: Dict[str, Path]) -> None:
    data = workdir / "inference" / "data"
    data.mkdir(parents=True, exist_ok=True)
    names = {
        "chord-key-model": "btc_model_large_voca.pt",
        "chord-run-config": "run_config.yaml",
        "chord-vocabulary": "chord.json",
        "chord-inverse-vocabulary": "chord_inv.json",
        "chord-root-vocabulary": "chord_root.json",
        "chord-attribute-vocabulary": "chord_attr.json",
        "mood-tag-source": "tag_list.npy",
    }
    for identifier, filename in names.items():
        os.symlink(str(artifacts[identifier]), str(data / filename))


def _predict(args: argparse.Namespace, manifest: Dict[str, Any], artifacts: Dict[str, Path], taxonomy: Dict[str, Any]) -> Dict[str, Any]:
    # These must be set before Torch/Transformers are imported. CPU is the pinned smoke/default profile;
    # no model process may unexpectedly contend with a render for GPU memory.
    device = str((manifest.get("execution") or {}).get("device") or "cpu").lower()
    if device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        os.environ["ROCR_VISIBLE_DEVICES"] = ""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    import numpy as np
    import torch
    from scipy.io import wavfile
    from transformers import AutoModel, Wav2Vec2FeatureExtractor

    decode_argv = json.loads(args.decode_json)
    samples = _decode(decode_argv, int((manifest.get("execution") or {}).get("timeout_seconds") or 900))
    rate = int(args.input_sample_rate)
    windows = _plan_windows(int(args.duration_us), int(args.window_us), int(args.hop_us), int(args.min_support_us))

    labels = [str(item) for item in taxonomy["labels"]]
    native_labels = [
        str(item).replace("mood/theme---", "")
        for item in np.load(artifacts["mood-tag-source"], allow_pickle=False)[127:].tolist()
    ]
    if native_labels != labels:
        raise RunnerError("The sealed taxonomy labels do not match the pinned Music2Emotion tag_list.npy order.")

    mert_dir = artifacts["mert-encoder"].parent
    expected_mert = {
        "mert-config": "config.json",
        "mert-modeling-code": "modeling_MERT.py",
        "mert-configuration-code": "configuration_MERT.py",
        "mert-preprocessor-config": "preprocessor_config.json",
    }
    for identifier, filename in expected_mert.items():
        if artifacts[identifier].parent != mert_dir or artifacts[identifier].name != filename:
            raise RunnerError("MERT artifacts must share one pinned local model directory.")

    predictions: List[Dict[str, Any]] = []
    warnings: List[str] = []
    # The adapter owns the output workdir and removes it after normal errors/timeouts. Nesting model
    # scratch space here also keeps cancelled worker runs inside affect/tmp for the existing janitor,
    # rather than leaking music2emo-inference-* directories into the system temp root.
    scratch_parent = Path(args.output).resolve().parent
    scratch_parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="music2emo-inference-", dir=str(scratch_parent)) as temporary:
        workdir = Path(temporary)
        source_dir = workdir / "source"
        _extract_source(artifacts["provider-code"], source_dir)
        _link_inference_data(workdir, artifacts)
        input_dir = workdir / "inputs"
        input_dir.mkdir(parents=True, exist_ok=True)
        sys.path.insert(0, str(source_dir))
        previous_cwd = Path.cwd()
        try:
            os.chdir(workdir)
            import music2emo as upstream
            from utils.mert import FeatureExtractorMERT as UpstreamMERT

            def read_waveform(path: str) -> Tuple[Any, int]:
                # Torchaudio 2.11 may route even PCM WAV through an optional TorchCodec image library.
                # The runner owns these local float32 WAVs, so SciPy is a deterministic lossless reader.
                sample_rate, data = wavfile.read(path)
                array = np.asarray(data)
                if np.issubdtype(array.dtype, np.integer):
                    scale = float(max(abs(np.iinfo(array.dtype).min), np.iinfo(array.dtype).max))
                    array = array.astype(np.float32) / scale
                else:
                    array = array.astype(np.float32, copy=False)
                waveform = torch.from_numpy(array)
                if waveform.ndim == 1:
                    waveform = waveform.unsqueeze(0)
                else:
                    waveform = waveform.transpose(0, 1)
                return waveform, int(sample_rate)

            upstream.torchaudio.load = read_waveform
            original_torch_load = torch.load
            trusted_pickle_checkpoints = {
                artifacts["classifier-weights"].resolve(),
                artifacts["chord-key-model"].resolve(),
            }

            def load_trusted_checkpoint(path: Any, *load_args: Any, **load_kwargs: Any) -> Any:
                # Both upstream checkpoints require legacy NumPy/Python pickle types. They reach this
                # branch only after their exact local paths, sizes and SHA-256 values have been verified.
                if Path(path).resolve() in trusted_pickle_checkpoints:
                    load_kwargs["weights_only"] = False
                return original_torch_load(path, *load_args, **load_kwargs)

            torch.load = load_trusted_checkpoint

            class LocalMERT(UpstreamMERT):
                def __init__(self, model_name: str, device: Any, sr: int = 24000) -> None:
                    del model_name  # The remote model id is deliberately never resolved.
                    self.device = device
                    self.sr = sr
                    self.model = AutoModel.from_pretrained(
                        str(mert_dir),
                        trust_remote_code=True,
                        local_files_only=True,
                    ).to(device)
                    self.processor = Wav2Vec2FeatureExtractor.from_pretrained(
                        str(mert_dir),
                        local_files_only=True,
                    )
                    self.model.eval()

            upstream.FeatureExtractorMERT = LocalMERT
            torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
            model = upstream.Music2emo(model_weights=str(artifacts["classifier-weights"]))
            captured: List[Any] = []

            def capture_head(_module: Any, _inputs: Any, output: Any) -> None:
                captured.append(output)

            hook = model.music2emo_model.register_forward_hook(capture_head)
            try:
                window_samples = int(args.window_us * rate // 1_000_000)
                for window in windows:
                    start = int(window["start_us"] * rate // 1_000_000)
                    stop = min(start + window_samples, int(samples.size))
                    segment = np.zeros(window_samples, dtype=np.float32)
                    if stop > start:
                        segment[: stop - start] = samples[start:stop]
                    audio_path = input_dir / f"window_{window['index']:05d}.wav"
                    wavfile.write(audio_path, rate, segment)
                    captured.clear()
                    with torch.inference_mode():
                        upstream_result = model.predict(str(audio_path))
                    if not captured:
                        raise RunnerError(f"Window {window['index']} produced no classifier output.")
                    classification, regression = captured[-1]
                    probabilities = torch.sigmoid(classification).detach().cpu().numpy().reshape(-1)
                    va = regression.detach().cpu().numpy().reshape(-1)
                    if probabilities.size != len(labels) or va.size != 2:
                        raise RunnerError(f"Window {window['index']} returned unexpected model output shapes.")
                    native_pair, native_error = _native_pair_or_error(va[0], va[1])
                    if native_error:
                        warnings.append(
                            f"Window {window['index']} was not inferred: {native_error}. "
                            "The raw value was not clamped or replaced."
                        )
                        predictions.append({"valid": False})
                        continue
                    valence, arousal = native_pair
                    mood_scores = {label: float(probabilities[index]) for index, label in enumerate(labels)}
                    if not all(math.isfinite(value) for value in mood_scores.values()):
                        warnings.append(
                            f"Window {window['index']} was not inferred: a non-finite mood score was returned."
                        )
                        predictions.append({"valid": False})
                        continue
                    predictions.append({
                        "valence_native": valence,
                        "arousal_native": arousal,
                        "mood_scores": mood_scores,
                        "predicted_moods": list(upstream_result.get("predicted_moods") or []),
                    })
            finally:
                hook.remove()
        finally:
            os.chdir(previous_cwd)
            sys.path.pop(0)

    if len(predictions) != len(windows):
        raise RunnerError("The model did not return one prediction per planned window.")
    return {
        "predictions": predictions,
        "warnings": ["Music2Emotion outputs are static model estimates, not calibrated dynamic ground truth."] + warnings,
        "errors": [],
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Offline hash-pinned Music2Emotion window inference.")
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
        manifest, _root, artifacts, taxonomy = _load_and_validate(args)
        decode_argv = json.loads(args.decode_json)
        if not isinstance(decode_argv, list) or len(decode_argv) < 7 or decode_argv[5] != "-i":
            raise RunnerError("The adapter supplied an invalid decode argv.")
        if Path(args.source).resolve() != Path(decode_argv[6]).resolve():
            raise RunnerError("The decode argv source does not match the runner source.")
        payload = _predict(args, manifest, artifacts, taxonomy)
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_name(output.name + ".tmp")
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
        os.replace(temporary, output)
        print(json.dumps({"ok": True, "windows": len(payload["predictions"])}, sort_keys=True))
        return 0
    except Exception as exc:  # The adapter receives the final stderr line as its actionable error.
        print(json.dumps({"ok": False, "error": str(exc) or type(exc).__name__}, sort_keys=True), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
