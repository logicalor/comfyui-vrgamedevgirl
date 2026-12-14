"""Optional WhisperX (wav2vec2) forced alignment for one prepared reference lyric line.

WhisperX is **not** a dependency of this pack and is never imported at module import time: the
``whisperx`` module is imported inside :func:`align_reference_line`, so importing this module (or the
Builder) never imports torch, torchaudio or whisperx. The host unit tests therefore run without that
optional stack installed.

Install it **without dependencies** so pip cannot replace the working ROCm torch/torchaudio stack::

    pip install --no-deps whisperx==3.8.6 nltk

WhisperX's own requirements pin older torch/torchaudio builds. ``--no-deps`` keeps the existing
``torch``/``torchaudio``/``transformers``/``numpy``/``pandas`` in place; ``nltk`` is installed normally
because WhisperX's alignment uses it (its Punkt data downloads on first use).

Only alignment is used here: no Whisper transcription and no diarization. The alignment model is the
default English phoneme model, ``WAV2VEC2_ASR_BASE_960H``, on CPU by default. The first call downloads
the wav2vec2 model from torchaudio/Hugging Face into the model directory (``VRGDG_WHISPERX_MODEL_DIR``,
else torchaudio's default cache) and may need network access.

The returned word timings are **candidates**: this module never writes an SRT, a manifest or an
approval. The caller reports them for review and the existing refinement writer stays the only way a
candidate becomes timing.
"""

import importlib
import importlib.metadata
import importlib.util
import math
import os
import threading
from typing import Any, Dict, List, Optional

ENGINE = "whisperx"
ALIGNMENT_LANGUAGE = "en"
ALIGNMENT_MODEL = "WAV2VEC2_ASR_BASE_960H"
DEFAULT_DEVICE = "cpu"
MODEL_DIR_ENV = "VRGDG_WHISPERX_MODEL_DIR"
DEVICE_ENV = "VRGDG_WHISPERX_DEVICE"
INSTALL_HINT = "pip install --no-deps whisperx==3.8.6 nltk"
INSTALL_NOTE = (
    "WhisperX is optional and was not installed with this pack. Install it without dependencies so the "
    f"existing torch/torchaudio stack is kept: {INSTALL_HINT}"
)
SAMPLE_RATE = 16000

# One torch model per (language, device, model, model dir). Loading is expensive; the lock makes a
# concurrent first use load once rather than once per request.
_MODEL_CACHE: Dict[tuple, Any] = {}
_MODEL_LOCK = threading.Lock()
# Alignment runs the model; a single run lock keeps two CPU alignments from sharing one model at once.
_RUN_LOCK = threading.Lock()


def whisperx_model_dir() -> Optional[str]:
    """The optional model directory from ``VRGDG_WHISPERX_MODEL_DIR`` (blank/absent means default)."""
    value = str(os.environ.get(MODEL_DIR_ENV) or "").strip().strip('"')
    return value or None


def whisperx_device() -> str:
    """The alignment device from ``VRGDG_WHISPERX_DEVICE`` (``cpu`` by default)."""
    value = str(os.environ.get(DEVICE_ENV) or "").strip()
    return value or DEFAULT_DEVICE


def whisperx_availability() -> Dict[str, Any]:
    """Whether the optional package is importable, without importing it (or torch).

    ``importlib.util.find_spec`` only locates the package on disk; nothing is imported here, so this is
    safe to call while the Builder starts.
    """
    try:
        spec = importlib.util.find_spec("whisperx")
    except (ImportError, ValueError):
        spec = None
    installed = spec is not None
    version = ""
    if installed:
        try:
            version = str(importlib.metadata.version("whisperx"))
        except Exception:
            version = ""
    return {
        "engine": ENGINE,
        "available": installed,
        "installed": installed,
        "version": version,
        "alignment_model": ALIGNMENT_MODEL,
        "language": ALIGNMENT_LANGUAGE,
        "device": whisperx_device(),
        "model_dir": whisperx_model_dir() or "",
        "model_dir_env": MODEL_DIR_ENV,
        "device_env": DEVICE_ENV,
        "install_hint": INSTALL_HINT,
    }


def clear_align_model_cache() -> None:
    """Drop cached models. Used by tests and after changing device/model settings."""
    with _MODEL_LOCK:
        _MODEL_CACHE.clear()


def _import_whisperx():
    try:
        return importlib.import_module("whisperx")
    except Exception as exc:  # ImportError, OSError from a broken native dependency, ...
        raise RuntimeError(
            f"WhisperX alignment is unavailable ({type(exc).__name__}: {exc}). {INSTALL_NOTE}"
        ) from exc


def _load_align_model(whisperx, language_code: str, device: str, model_name: str, model_dir: Optional[str]):
    """Load (or reuse) the phoneme alignment model, under the model lock."""
    key = (language_code, device, model_name, model_dir or "")
    with _MODEL_LOCK:
        cached = _MODEL_CACHE.get(key)
        if cached is not None:
            return cached
        try:
            model, metadata = whisperx.load_align_model(
                language_code=language_code,
                device=device,
                model_name=model_name,
                model_dir=model_dir,
            )
        except TypeError:
            if not model_dir:
                raise
            # Older WhisperX releases do not accept model_dir; retry with the documented arguments only.
            model, metadata = whisperx.load_align_model(
                language_code=language_code,
                device=device,
                model_name=model_name,
            )
        _MODEL_CACHE[key] = (model, metadata)
        return model, metadata


def _model_metadata(metadata: Any, model_name: str, device: str, language_code: str) -> Dict[str, Any]:
    """The small part of WhisperX's model metadata worth returning (never the full dictionary)."""
    data = metadata if isinstance(metadata, dict) else {}
    return {
        "engine": ENGINE,
        "alignment_model": model_name,
        "device": device,
        "language": str(data.get("language") or language_code),
        "type": str(data.get("type") or ""),
        "dictionary_size": len(data.get("dictionary") or {}) if isinstance(data.get("dictionary"), dict) else 0,
    }


def _to_seconds(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _to_score(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return round(number, 3) if math.isfinite(number) else None


def align_reference_line(
    audio_path: Any,
    reference_text: Any,
    *,
    crop_duration: Any = None,
    language_code: str = ALIGNMENT_LANGUAGE,
    device: Optional[str] = None,
    model_name: Optional[str] = None,
    model_dir: Optional[str] = None,
    alignment_start: Any = None,
    alignment_end: Any = None,
) -> Dict[str, Any]:
    """Force-align ``reference_text`` on one audio crop and return its local word timings.

    Only the supplied lyric line is aligned; nothing is transcribed. Returned word times are relative to
    the crop (the caller maps them onto the full song with the crop start). A word WhisperX could not
    time is counted in ``dropped_words`` instead of being guessed.

    ``alignment_start``/``alignment_end`` optionally restrict the transcript window inside the *same*
    audio file, as seconds from the original crop's start. The audio handed to WhisperX is still the full
    crop and WhisperX adds the window start back to every word time, so the returned word times stay
    relative to the original crop even when only a sub-range was aligned. Both default to the whole crop,
    which is exactly the previous behaviour.

    Raises ``ValueError`` for missing input and ``RuntimeError`` when the optional package is missing,
    with the no-deps install command in the message.
    """
    text = str(reference_text or "").strip()
    if not text:
        raise ValueError("Choose a lyric line to align with WhisperX.")
    path = str(audio_path or "").strip().strip('"')
    if not path or not os.path.isfile(path):
        raise ValueError(f"The prepared crop for WhisperX alignment was not found: {path or '(empty)'}")

    chosen_language = str(language_code or ALIGNMENT_LANGUAGE).strip() or ALIGNMENT_LANGUAGE
    chosen_model = str(model_name or ALIGNMENT_MODEL).strip() or ALIGNMENT_MODEL
    chosen_device = str(device or whisperx_device()).strip() or DEFAULT_DEVICE
    chosen_dir = model_dir if model_dir is not None else whisperx_model_dir()

    whisperx = _import_whisperx()
    model, metadata = _load_align_model(whisperx, chosen_language, chosen_device, chosen_model, chosen_dir)
    audio = whisperx.load_audio(path)
    audio_seconds = _to_seconds(crop_duration)
    if audio_seconds is None or audio_seconds <= 0:
        try:
            audio_seconds = len(audio) / float(SAMPLE_RATE)
        except TypeError:
            audio_seconds = 0.0
    window_start = 0.0 if alignment_start is None else (_to_seconds(alignment_start) or 0.0)
    window_end = audio_seconds if alignment_end is None else _to_seconds(alignment_end)
    if window_end is None:
        window_end = audio_seconds
    window_start = max(0.0, window_start)
    if audio_seconds and audio_seconds > 0:
        window_start = min(window_start, audio_seconds)
        window_end = min(window_end, audio_seconds)
    window_end = max(window_start, window_end)
    if window_end <= window_start + 1e-3:
        raise ValueError(
            "The requested WhisperX alignment window is empty "
            f"({window_start:.3f}-{window_end:.3f}s of {audio_seconds:.3f}s)."
        )
    transcript = [{"start": round(float(window_start), 3), "end": round(float(window_end), 3), "text": text}]
    with _RUN_LOCK:
        result = whisperx.align(transcript, model, metadata, audio, chosen_device)

    segments = result.get("segments") if isinstance(result, dict) else None
    words: List[Dict[str, Any]] = []
    dropped = 0
    sentence_count = 0
    for segment in segments or []:
        if not isinstance(segment, dict):
            continue
        sentence_count += 1
        for word in segment.get("words") or []:
            if not isinstance(word, dict):
                dropped += 1
                continue
            word_text = str(word.get("word", word.get("text")) or "").strip()
            if not word_text:
                dropped += 1
                continue
            start = _to_seconds(word.get("start"))
            end = _to_seconds(word.get("end"))
            if start is None and end is None:
                dropped += 1
                continue
            if start is None:
                start = end
            if end is None:
                end = start
            if end < start:
                start, end = end, start
            words.append({
                "text": word_text,
                "start": round(start, 3),
                "end": round(end, 3),
                "score": _to_score(word.get("score")),
            })
    words.sort(key=lambda item: (item["start"], item["end"]))
    if not words:
        raise ValueError(
            "WhisperX aligned no words for this line. The candidate cannot be reviewed; try a narrower "
            "padding or a cleaner crop."
        )
    return {
        "engine": ENGINE,
        "alignment_model": chosen_model,
        "device": chosen_device,
        "language": chosen_language,
        "model_metadata": _model_metadata(metadata, chosen_model, chosen_device, chosen_language),
        "duration_seconds": round(float(audio_seconds), 3),
        "alignment_start": round(float(window_start), 3),
        "alignment_end": round(float(window_end), 3),
        "sentence_count": sentence_count,
        "words": words,
        "dropped_words": dropped,
    }
