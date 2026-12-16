"""Hash-pinned, offline SMAD inference runner (speech vs. singing).

The Builder adapter invokes this module in an isolated interpreter. Everything up to the model import uses
only the standard library: the sealed manifest, every artifact (weights, config **and** the pinned model
code) and the class taxonomy are verified before any third-party import happens. No runtime download, no
remote code, no provider fallback.

Compatibility with the published code (verified against the model repository)
----------------------------------------------------------------------------
* ``config.json`` publishes ``temperature = 0.709507268312107`` (not the rounded ``0.7095``), so the
  temperature check uses a tolerance and the softmax divides by the **published** value.
* ``modeling_smad.py`` uses a **relative import** (``from .configuration_smad import SmadConfig``), so the
  pinned code is imported as a package whose ``__path__`` is the verified code directory. Only files whose
  SHA-256 the manifest declares are importable from it; an unpinned ``.py`` file or a subdirectory in that
  folder is refused before any import.
* ``SmadForAudioClassification`` holds the input-scale buffers on its inner CRNN (``model.smad.feat_mean`` /
  ``model.smad.feat_std``) and normalises **inside** ``forward``. This runner therefore feeds raw log-mel
  features and never applies that normalisation itself.
* ``SmadFeatureExtractor.waveform_to_mel`` computes ``librosa.power_to_db(mel).T``: **default reference**
  (not ``ref=np.max``) and **time-major** (frames × mels). The runner reproduces exactly that.
* ``forward`` takes ``input_features`` and returns ``SequenceClassifierOutput``.

Output
------
``{"predictions": [...], "warnings": [...], "errors": [...]}`` with one entry per planned full-support
window: ``{"probabilities": {label: p}}`` after ``softmax(logits / temperature)``, or ``null`` when the
window produced no usable prediction. The Builder maps and validates those values.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.machinery
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import types
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

PROVIDER_ID = "smad"
PROVIDER_VERSION = "1.0"
PINNED_LABELS = ("speech_noise", "speech_music", "singing_music", "none")
#: Published in config.json. The value is used verbatim in the softmax; the check below is tolerant of
#: float printing so the real checkpoint is accepted.
PINNED_TEMPERATURE = 0.709507268312107
TEMPERATURE_TOLERANCE = 1e-6
EXPECTED_SAMPLE_RATE = 16_000
EXPECTED_WINDOW_US = 4_000_000
EXPECTED_HOP_US = 1_000_000
EXPECTED_MIN_SUPPORT_US = 4_000_000
EXPECTED_SEGMENT_SECONDS = 4.0

#: Fixed feature recipe from the published extractor. Any change invalidates every cached analysis.
N_MELS = 80
N_FFT = 400
HOP_LENGTH = 160
POWER = 2.0

PACKAGE_NAME = "_vrgdg_smad_pinned"
_MODULE_CLASS_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_]*$")


class RunnerError(RuntimeError):
    """A concise user-facing inference or artifact error."""


# ----------------------------------------------------------------------------------------------------------------------
# Standard-library helpers
# ----------------------------------------------------------------------------------------------------------------------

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


def _plan_windows(duration_us: int, window_us: int, hop_us: int, min_support_us: int) -> List[Dict[str, int]]:
    """The adapter's plan, then the same full-support filter the adapter applies.

    Must stay identical to ``contract.plan_windows`` plus the ``pad_us == 0`` filter in
    ``builder.audio_affect_providers.smad.plan``: a zero-padded window is never classified.
    """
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
        raise RunnerError("The source is shorter than one inference window.")
    full = [window for window in windows if window["pad_us"] == 0]
    if not full:
        raise RunnerError(
            "The source holds no full inference window of real audio, so nothing can be classified. A "
            "zero-padded window is never labelled."
        )
    return full


# ----------------------------------------------------------------------------------------------------------------------
# Pinned config and model code
# ----------------------------------------------------------------------------------------------------------------------

def _temperature_from_config(config_data: Dict[str, Any], *, expected: float = PINNED_TEMPERATURE) -> float:
    """The published calibrated temperature, checked with a tolerance and returned for the softmax.

    The checkpoint publishes ``0.709507268312107``. A rounded expectation must not reject it, and a
    different calibration must not be silently accepted: both would change every probability.
    """
    try:
        temperature = float(config_data.get("temperature"))
    except (TypeError, ValueError):
        raise RunnerError("The pinned config.json has no usable temperature.") from None
    if not math.isfinite(temperature) or temperature <= 0:
        raise RunnerError(f"The pinned config.json temperature {temperature} is not a positive number.")
    if abs(temperature - float(expected)) > TEMPERATURE_TOLERANCE:
        raise RunnerError(
            f"The checkpoint temperature {temperature} does not match the pinned {expected}. Calibrated "
            "probabilities would be wrong; refusing to run."
        )
    return temperature


def _label_order_from_config(config_data: Dict[str, Any]) -> Tuple[str, ...]:
    """The checkpoint's ``id2label`` order, which must equal the pinned logit order."""
    id2label = config_data.get("id2label")
    if not isinstance(id2label, dict):
        raise RunnerError("The pinned config.json has no id2label map.")
    try:
        ordered = tuple(str(id2label[str(index)]) for index in range(len(PINNED_LABELS)))
    except KeyError:
        raise RunnerError("The pinned config.json id2label map is missing an index.") from None
    if ordered != PINNED_LABELS:
        raise RunnerError(
            f"The checkpoint id2label order {ordered} does not match the pinned order {PINNED_LABELS}. "
            "A label order is never guessed."
        )
    return ordered


def _audio_contract_from_config(config_data: Dict[str, Any],
                                preprocessor_data: Optional[Dict[str, Any]] = None) -> None:
    """The checkpoint's own audio contract must agree with this adapter's pinned request.

    The published split is: ``config.json`` carries ``sample_rate``, ``segment_seconds``, ``num_mels`` and
    ``n_fft``; ``preprocessor_config.json`` carries ``sampling_rate``, ``segment_seconds``, ``feature_size``,
    ``n_fft`` and ``hop_length``. Both files are pinned artifacts, so both are checked and values are read
    from either file rather than guessed.
    """
    pre = preprocessor_data if isinstance(preprocessor_data, dict) else {}
    merged: Dict[str, Any] = {}
    sources = {
        # adapter expectation -> (candidate keys in config.json, candidate keys in preprocessor_config.json)
        "sample_rate": ("sample_rate", "sampling_rate"),
        "segment_seconds": ("segment_seconds", "segment_seconds"),
        "num_mels": ("num_mels", "feature_size"),
        "n_fft": ("n_fft", "n_fft"),
        "hop_length": ("hop_length", "hop_length"),
    }
    for key, (config_key, pre_key) in sources.items():
        if config_data.get(config_key) is not None:
            merged[key] = config_data.get(config_key)
        elif pre.get(pre_key) is not None:
            merged[key] = pre.get(pre_key)
        else:
            raise RunnerError(
                f"The pinned checkpoint declares no {key} in config.json or preprocessor_config.json. The "
                "feature recipe would be a guess; refusing to run."
            )
    expectations = {
        "sample_rate": EXPECTED_SAMPLE_RATE,
        "segment_seconds": EXPECTED_SEGMENT_SECONDS,
        "num_mels": N_MELS,
        "n_fft": N_FFT,
        "hop_length": HOP_LENGTH,
    }
    for key, expected in expectations.items():
        value = merged[key]
        try:
            matches = abs(float(value) - float(expected)) <= 1e-9
        except (TypeError, ValueError):
            matches = False
        if not matches:
            raise RunnerError(
                f"The checkpoint {key}={value} does not match the pinned {expected}. The window plan or the "
                "features would not be the trained ones; refusing to run."
            )


def _module_class_ref(config_data: Dict[str, Any]) -> Tuple[str, str]:
    """``module.Class`` from the checkpoint's ``auto_map`` for audio classification."""
    auto_map = config_data.get("auto_map")
    reference = ""
    if isinstance(auto_map, dict):
        reference = str(auto_map.get("AutoModelForAudioClassification") or "").strip()
    if not reference:
        architectures = config_data.get("architectures") or []
        if architectures and isinstance(architectures[0], str):
            reference = f"modeling_smad.{architectures[0]}"
    if not _MODULE_CLASS_RE.match(reference):
        raise RunnerError(
            "The pinned config.json does not name the model class as 'module.Class'. The pinned code cannot "
            "be loaded deterministically."
        )
    module_name, class_name = reference.split(".", 1)
    return module_name, class_name


def _pinned_package(code_dir: Path, code_files: Sequence[Path], *, package_name: str = PACKAGE_NAME) -> types.ModuleType:
    """Register an importable package whose ``__path__`` is the verified code directory.

    ``modeling_smad.py`` imports its configuration with a relative import, so the pinned files must be
    imported as a package. The guarantee stays strong and now covers the import machinery itself:

    * every entry in that directory must be a **pinned ``.py`` file** — an unpinned ``.py``, a compiled
      extension (``.so``/``.pyd``/``.abi3.so``), a data file or a subdirectory (including ``__pycache__``) is
      refused, so nothing unpinned or native can be imported from it;
    * bytecode writing is disabled before the import, so the verified artifact directory is never mutated
      with ``.pyc`` files that a later run would then have to trust;
    * any previously registered module under this package name is dropped, so a stale import from another
      directory cannot be reused.
    """
    code_dir = code_dir.resolve()
    if not code_dir.is_dir():
        raise RunnerError(f"The pinned code directory does not exist: {code_dir}")
    pinned_names = sorted(path.name for path in code_files)
    if not pinned_names:
        raise RunnerError("No pinned code files were supplied.")
    nested = sorted(entry.name for entry in code_dir.iterdir() if entry.is_dir())
    if nested:
        detail = ""
        if any(name == "__pycache__" for name in nested):
            detail = " A __pycache__ directory is refused: bytecode is never trusted over verified source."
        raise RunnerError(
            f"The pinned code directory holds subdirectories {nested}. Only flat, hash-verified modules are "
            f"importable; refusing to register the package.{detail}"
        )
    unpinned = sorted(
        entry.name for entry in code_dir.iterdir()
        if entry.is_file() and entry.name not in pinned_names
    )
    if unpinned:
        extension = [name for name in unpinned if not name.endswith(".py")]
        if extension:
            raise RunnerError(
                f"The pinned code directory holds non-source or extension files the manifest does not pin: "
                f"{extension}. A compiled extension module is never imported from the pinned code directory; "
                "refusing to register the package."
            )
        raise RunnerError(
            f"The pinned code directory holds files the manifest does not pin: {unpinned}. Refusing to import "
            "unverified model code."
        )
    missing = [name for name in pinned_names if not (code_dir / name).is_file()]
    if missing:
        raise RunnerError(f"Pinned code files are missing from {code_dir}: {missing}.")
    # Bytecode is never written next to verified artifacts, and never read in preference to them.
    sys.dont_write_bytecode = True
    for name in [key for key in list(sys.modules) if key == package_name or key.startswith(package_name + ".")]:
        sys.modules.pop(name, None)
    package = types.ModuleType(package_name)
    package.__path__ = [str(code_dir)]
    package.__package__ = package_name
    package.__file__ = str(code_dir / "__init__.py")
    package.__spec__ = importlib.machinery.ModuleSpec(package_name, loader=None, is_package=True)
    package.__spec__.submodule_search_locations = [str(code_dir)]
    sys.modules[package_name] = package
    return package


def _load_model_class(code_dir: Path, code_files: Sequence[Path], config_data: Dict[str, Any]) -> type:
    """Import the pinned model class from the verified package (never ``trust_remote_code``)."""
    module_name, class_name = _module_class_ref(config_data)
    _pinned_package(code_dir, code_files)
    try:
        module = importlib.import_module(f"{PACKAGE_NAME}.{module_name}")
    except Exception as exc:  # noqa: BLE001 - import failure must name the pinned file
        raise RunnerError(f"The pinned module {module_name!r} could not be imported: {exc}") from exc
    model_class = getattr(module, class_name, None)
    if model_class is None:
        raise RunnerError(f"The pinned module {module_name!r} has no class {class_name!r}.")
    return model_class


# ----------------------------------------------------------------------------------------------------------------------
# Features and probabilities
# ----------------------------------------------------------------------------------------------------------------------

def _log_mel_time_major(wave: Any) -> Any:
    """The published feature recipe: 80-bin power mel, ``power_to_db`` default ref, then transpose.

    ``SmadFeatureExtractor.waveform_to_mel`` is exactly ``librosa.power_to_db(melspectrogram(...)).T``.
    There is no ``ref=np.max`` and no standardisation here: the checkpoint normalises inside ``forward``.
    """
    import librosa
    import numpy as np

    samples = np.asarray(wave, dtype=np.float32)
    if samples.ndim != 1:
        raise RunnerError("Expected a mono waveform of shape (samples,).")
    mel = librosa.feature.melspectrogram(
        y=samples,
        sr=EXPECTED_SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        power=POWER,
    )
    return librosa.power_to_db(mel).T.astype(np.float32)


def expected_feature_frames(window_samples: int) -> int:
    """Centre-padded frame count for one window: ``1 + samples // hop``."""
    return int(window_samples) // HOP_LENGTH + 1


def _softmax(logits: Sequence[float], temperature: float) -> List[float]:
    """Temperature-scaled softmax in plain Python, so this exact arithmetic is unit-tested."""
    if not logits:
        raise RunnerError("The model returned no logits.")
    if not math.isfinite(temperature) or temperature <= 0:
        raise RunnerError(f"The temperature {temperature} is not a positive number.")
    scaled = [float(value) / float(temperature) for value in logits]
    if any(not math.isfinite(value) for value in scaled):
        raise RunnerError("The model returned non-finite logits.")
    largest = max(scaled)
    exponentials = [math.exp(value - largest) for value in scaled]
    total = sum(exponentials)
    if not math.isfinite(total) or total <= 0:
        raise RunnerError("The scaled logits did not produce a usable distribution.")
    return [value / total for value in exponentials]


def probabilities_from_logits(logits: Sequence[float], temperature: float) -> Dict[str, float]:
    """Map four logits onto the pinned label order, or refuse a different arity."""
    values = [float(value) for value in logits]
    if len(values) != len(PINNED_LABELS):
        raise RunnerError(
            f"The model returned {len(values)} logits for {len(PINNED_LABELS)} pinned classes. A label order is "
            "never guessed."
        )
    probabilities = _softmax(values, temperature)
    if any(not math.isfinite(value) for value in probabilities):
        raise RunnerError("The model produced a non-finite class probability.")
    return {label: round(probabilities[index], 6) for index, label in enumerate(PINNED_LABELS)}


# ----------------------------------------------------------------------------------------------------------------------
# Manifest, artifacts and decode
# ----------------------------------------------------------------------------------------------------------------------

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
    if provider.get("id") != PROVIDER_ID or provider.get("version") != PROVIDER_VERSION:
        raise RunnerError(f"The sealed manifest is not for SMAD {PROVIDER_VERSION}.")
    custom_code = provider.get("custom_code") or {}
    if custom_code.get("pinned") is not True or custom_code.get("reviewed") is not True:
        raise RunnerError("The pinned model code is not recorded as reviewed. Refusing to import unreviewed code.")
    execution = manifest.get("execution") or {}
    if execution.get("trust_remote_code"):
        raise RunnerError("The manifest asks for trust_remote_code; this runner never executes remote code.")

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
    if expected_audio["input_sample_rate"] != EXPECTED_SAMPLE_RATE:
        raise RunnerError(f"SMAD requires {EXPECTED_SAMPLE_RATE} Hz input.")
    if expected_audio["window_us"] != EXPECTED_WINDOW_US:
        raise RunnerError(f"SMAD requires a {EXPECTED_WINDOW_US} us window.")

    root_value = str(args.artifacts_root or "").strip()
    if not root_value:
        raise RunnerError("The adapter supplied no artifact root.")
    root = Path(root_value).resolve()
    if not root.is_dir():
        raise RunnerError(f"The pinned artifact root does not exist: {root}")

    paths: Dict[str, Path] = {}
    roles: Dict[str, str] = {}
    for entry in manifest.get("artifacts") or []:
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
        roles[identifier] = str(entry.get("role") or "").lower()
    if not any(role == "weights" for role in roles.values()):
        raise RunnerError("The sealed manifest lists no weights artifact.")
    if not any(role == "code" for role in roles.values()):
        raise RunnerError("The sealed manifest lists no pinned code artifact; refusing to load the checkpoint.")

    taxonomy_block = manifest.get("taxonomy") or {}
    taxonomy_path = _safe_child(manifest_path.parent, taxonomy_block.get("path"), "taxonomy.path")
    if not taxonomy_path.is_file() or _sha256_file(taxonomy_path) != str(taxonomy_block.get("sha256") or ""):
        raise RunnerError("The pinned taxonomy is missing or failed its SHA-256 check.")
    with taxonomy_path.open("r", encoding="utf-8") as handle:
        taxonomy = json.load(handle)
    labels = taxonomy.get("labels") if isinstance(taxonomy, dict) else None
    if labels != list(PINNED_LABELS):
        raise RunnerError(
            f"The pinned taxonomy labels {labels} do not match the model's logit order {list(PINNED_LABELS)}. "
            "A label order is never guessed."
        )
    if taxonomy.get("provider_id") != PROVIDER_ID or taxonomy.get("provider_version") != PROVIDER_VERSION:
        raise RunnerError("The pinned taxonomy belongs to a different provider.")
    return manifest, root, paths, {"labels": labels, "roles": roles}


def _decode(argv: Sequence[str], timeout: int) -> Any:
    if not isinstance(argv, list) or not argv or any(not isinstance(item, str) or not item for item in argv):
        raise RunnerError("The adapter supplied an invalid decode argv.")
    try:
        import numpy as np
    except Exception as exc:  # noqa: BLE001 - the isolated environment is incomplete
        raise RunnerError(f"NumPy is not importable in the pinned runner environment ({exc}).") from exc
    try:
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
        detail = (result.stderr or b"").decode("utf-8", "replace").strip()[:400]
        raise RunnerError(f"FFmpeg could not decode the source (exit {result.returncode}): {detail}")
    samples = np.frombuffer(result.stdout or b"", dtype="<f4")
    if samples.size == 0:
        raise RunnerError("The deterministic decode produced no samples.")
    return samples


def _load_model(
    paths: Dict[str, Path],
    roles: Dict[str, str],
    config_data: Dict[str, Any],
    *,
    model_class_loader: Optional[Callable[[Path, Sequence[Path], Dict[str, Any]], type]] = None,
) -> Any:
    """Load the pinned architecture and its checkpoint, verifying the contract first."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

    weights = [path for identifier, path in paths.items() if roles.get(identifier) == "weights"]
    code_files = [path for identifier, path in paths.items() if roles.get(identifier) == "code"]
    safetensors_files = [path for path in weights if path.suffix.lower() == ".safetensors"]
    if len(safetensors_files) != 1:
        raise RunnerError("Exactly one .safetensors weights artifact is required.")
    code_dirs = {path.parent.resolve() for path in code_files}
    if len(code_dirs) != 1:
        raise RunnerError("Every pinned code artifact must live in one directory.")

    loader = model_class_loader or _load_model_class
    model_class = loader(code_dirs.pop(), code_files, config_data)

    try:
        import torch  # noqa: F401 - imported for its presence and its state-dict loader
    except Exception as exc:  # noqa: BLE001
        raise RunnerError(f"Torch is not importable in the pinned runner environment ({exc}).") from exc

    config_class = getattr(model_class, "config_class", None)
    if config_class is None:
        raise RunnerError("The pinned model class declares no config_class.")
    config = config_class(**{key: value for key, value in config_data.items() if key != "model_type"})
    model = model_class(config)

    from safetensors.torch import load_file

    state = load_file(str(safetensors_files[0]), device="cpu")
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected:
        raise RunnerError(f"The checkpoint has unexpected tensors: {sorted(unexpected)[:5]}")
    if missing:
        raise RunnerError(f"The checkpoint is missing tensors: {sorted(missing)[:5]}")
    model.eval()
    return model


# ----------------------------------------------------------------------------------------------------------------------
# Inference
# ----------------------------------------------------------------------------------------------------------------------

def collect_predictions(
    windows: Sequence[Dict[str, int]],
    samples: Any,
    model: Any,
    temperature: float,
    *,
    feature_fn: Optional[Callable[[Any], Any]] = None,
    tensor_factory: Optional[Callable[[Any], Any]] = None,
    matmul: Optional[Callable[[Any, Any], Any]] = None,
) -> Tuple[List[Optional[Dict[str, Any]]], List[str]]:
    """One prediction per planned window, or ``None`` with a warning for that window.

    ``feature_fn`` produces the time-major log-mel for one window. The tensor handed to the model is
    ``(1, frames, mels)`` and is **not** normalised here: the pinned ``forward`` does that. ``tensor_factory``
    and ``matmul`` are injectable so the wiring is testable without Torch.
    """
    feature = feature_fn or _log_mel_time_major
    window_samples = int(EXPECTED_WINDOW_US * EXPECTED_SAMPLE_RATE / 1_000_000)
    frame_count = expected_feature_frames(window_samples)
    predictions: List[Optional[Dict[str, Any]]] = []
    warnings: List[str] = []
    builder = tensor_factory or _torch_tensor
    run = matmul or _torch_logits
    for window in windows:
        start = int(round(window["support_start_us"] * EXPECTED_SAMPLE_RATE / 1_000_000))
        chunk = samples[start:start + window_samples]
        try:
            size = int(chunk.shape[0])
        except AttributeError as exc:
            raise RunnerError(f"The decoded samples do not support slicing ({exc}).") from exc
        if size < window_samples:
            predictions.append(None)
            warnings.append(
                f"Window {window['index']} at {window['start_us']} us has no full {EXPECTED_WINDOW_US} us of audio."
            )
            continue
        try:
            mel = feature(chunk)
        except RunnerError:
            raise
        except Exception as exc:  # noqa: BLE001 - a feature failure is per window, not fatal
            predictions.append(None)
            warnings.append(f"Window {window['index']} features failed: {exc}")
            continue
        shape = getattr(mel, "shape", ())
        if len(shape) != 2 or int(shape[1]) != N_MELS:
            predictions.append(None)
            warnings.append(
                f"Window {window['index']} produced features of shape {tuple(shape)}, not (frames, {N_MELS})."
            )
            continue
        if abs(int(shape[0]) - frame_count) > 1:
            predictions.append(None)
            warnings.append(
                f"Window {window['index']} produced {int(shape[0])} frames, not the pinned {frame_count}."
            )
            continue
        try:
            tensor = builder(mel)
            logits = run(model, tensor)
            values = [float(value) for value in _plain_list(logits)]
            predictions.append({"probabilities": probabilities_from_logits(values, temperature)})
        except RunnerError:
            raise
        except Exception as exc:  # noqa: BLE001
            predictions.append(None)
            warnings.append(f"Window {window['index']} inference failed: {exc}")
    return predictions, warnings


def collect_padded_cues(ranges, samples, model, temperature):
    """Classify each exact short interval, padded on the right with silence to four seconds."""
    import numpy as np

    results, warnings = [], []
    size = int(EXPECTED_WINDOW_US * EXPECTED_SAMPLE_RATE / 1_000_000)
    for index, item in enumerate(ranges):
        start_us, end_us = int(item["start_us"]), int(item["end_us"])
        start = round(start_us * EXPECTED_SAMPLE_RATE / 1_000_000)
        end = round(end_us * EXPECTED_SAMPLE_RATE / 1_000_000)
        if start_us < 0 or end_us <= start_us or end_us - start_us >= EXPECTED_WINDOW_US or end > len(samples) or end <= start:
            raise RunnerError(f"Invalid short cue range {start_us}–{end_us}.")
        chunk = np.zeros(size, dtype=np.float32)
        chunk[:end - start] = samples[start:end]
        window = {"index": index, "start_us": 0, "support_start_us": 0}
        predictions, issues = collect_predictions([window], chunk, model, temperature)
        results.append({"start_us": start_us, "end_us": end_us, "prediction": predictions[0]})
        warnings.extend(f"Cue {start_us}–{end_us}: {issue}" for issue in issues)
    return results, warnings


def _plain_list(values: Any) -> List[Any]:
    if hasattr(values, "tolist"):
        return list(values.tolist())
    return list(values)


def _torch_tensor(mel: Any) -> Any:
    import torch

    return torch.from_numpy(mel).unsqueeze(0)


def _torch_logits(model: Any, tensor: Any) -> Any:
    import torch

    with torch.no_grad():
        output = model(input_features=tensor)
    logits = getattr(output, "logits", None)
    if logits is None:
        raise RunnerError("The pinned model returned no logits.")
    return logits[0]


def run(args: argparse.Namespace) -> Dict[str, Any]:
    manifest, root, paths, meta = _load_and_validate(args)
    windows = _plan_windows(int(args.duration_us), int(args.window_us), int(args.hop_us),
                            int(args.min_support_us))
    decode_json = str(args.decode_json or "").strip()
    if not decode_json:
        raise RunnerError("The adapter supplied no deterministic decode argv.")
    try:
        argv = json.loads(decode_json)
    except ValueError as exc:
        raise RunnerError(f"The decode argv is not valid JSON: {exc}") from exc

    config_files = [path for identifier, path in paths.items() if path.name == "config.json"]
    if len(config_files) != 1:
        raise RunnerError("Exactly one config.json artifact is required.")
    with config_files[0].open("r", encoding="utf-8") as handle:
        config_data = json.load(handle)
    if not isinstance(config_data, dict):
        raise RunnerError("The pinned config.json is not an object.")
    pre_files = [path for identifier, path in paths.items() if path.name == "preprocessor_config.json"]
    preprocessor_data: Dict[str, Any] = {}
    if len(pre_files) > 1:
        raise RunnerError("At most one preprocessor_config.json artifact is allowed.")
    if pre_files:
        with pre_files[0].open("r", encoding="utf-8") as handle:
            loaded = json.load(handle)
        if not isinstance(loaded, dict):
            raise RunnerError("The pinned preprocessor_config.json is not an object.")
        preprocessor_data = loaded
    _audio_contract_from_config(config_data, preprocessor_data)
    _label_order_from_config(config_data)
    temperature = _temperature_from_config(config_data)

    execution = manifest.get("execution") or {}
    samples = _decode(argv, int(execution.get("timeout_seconds") or 900))
    model = _load_model(paths, meta["roles"], config_data)

    window_samples = int(EXPECTED_WINDOW_US * EXPECTED_SAMPLE_RATE / 1_000_000)
    if int(samples.shape[0]) < window_samples:
        raise RunnerError("The decoded audio is shorter than one window; the decode and the probe disagree.")
    predictions, warnings = collect_predictions(windows, samples, model, temperature)
    try:
        cue_ranges = json.loads(getattr(args, "cue_ranges_json", "[]") or "[]")
        if not isinstance(cue_ranges, list):
            raise ValueError("expected a list")
        cues, cue_warnings = collect_padded_cues(cue_ranges, samples, model, temperature)
    except (ValueError, TypeError, KeyError) as exc:
        raise RunnerError(f"Invalid cue ranges: {exc}") from exc
    return {"predictions": predictions, "cue_predictions": cues, "warnings": warnings + cue_warnings, "errors": []}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Pinned SMAD speech/singing inference runner.")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--artifacts-root", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--duration-us", type=int, required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--window-us", type=int, required=True)
    parser.add_argument("--hop-us", type=int, required=True)
    parser.add_argument("--min-support-us", type=int, required=True)
    parser.add_argument("--input-sample-rate", type=int, required=True)
    parser.add_argument("--decode-json", required=True)
    parser.add_argument("--cue-ranges-json", default="[]")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    try:
        payload = run(args)
    except RunnerError as exc:
        print(f"[VRGDG SMAD] {exc}", file=sys.stderr)
        return 3
    tmp_path = str(args.output) + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(tmp_path, args.output)
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised only in the isolated provider environment
    raise SystemExit(main())
