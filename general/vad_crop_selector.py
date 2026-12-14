"""Opt-in Silero VAD / energy guidance for which part of a prepared crop WhisperX should align.

The prepared crop itself never changes. This module only looks at the crop's audio and recommends the
most likely vocal region for the exact saved lyric line, so a full-crop alignment cannot lock onto an
overlapping backing vocal, a bleed from the next line or a loud instrument.

Silero VAD (``silero_vad``) and torch are **not** imported at module import time: both are imported
inside the functions that need them, so importing this module (or the Builder) never imports torch.
The Silero model is small, CPU-only and cached behind a lock. Audio is decoded to 16 kHz mono with
``ffmpeg`` into a plain Python list, so no torchaudio is needed for decoding.

The recommendation is deliberately conservative:

* exactly one plausible speech region, or one region that clearly dominates the old cue's overlap, may
  be *confident*;
* several similarly overlapping regions, no regions, weak detection or no clear nearest region are
  *uncertain*, and the caller then aligns the full original crop for manual review;
* an energy/RMS fallback may suggest a region when VAD finds nothing, but it is never confident.

This module writes nothing and returns no audio. It is opt-in and off by default in the panel.
"""

import array
import importlib
import math
import os
import shutil
import subprocess
import sys
import threading
from typing import Any, Dict, List, Optional, Sequence

SAMPLE_RATE = 16000
METHOD_SILERO = "silero"
METHOD_ENERGY = "energy"
METHOD_NONE = "none"

# Silero's documented defaults, except a shorter minimum speech span so short lyric syllables are not
# discarded. ``return_seconds`` keeps the result in seconds instead of sample indices.
VAD_THRESHOLD = 0.5
VAD_MIN_SPEECH_MS = 80
VAD_MIN_SILENCE_MS = 100
VAD_SPEECH_PAD_MS = 30
VAD_RETURN_SECONDS = True

# A small context pad around the selected region, always inside the original crop.
CONTEXT_PAD_SECONDS = 0.06
# A region shorter than this is not plausible on its own; two or more short regions are weak detection.
MIN_PLAUSIBLE_SECTION_SECONDS = 0.08
# Two regions whose overlap with the old cue is within this margin are treated as similarly overlapping.
OVERLAP_TIE_SECONDS = 0.1
# A dominant overlap needs this much absolute overlap, this share of all overlap, and this lead over
# the next best region.
MIN_CONFIDENT_OVERLAP_SECONDS = 0.1
# A lone region also needs meaningful cue overlap, or at least a small overlap very near the cue centre.
# A lone bleed elsewhere in the crop must never become a confident crop merely because it is alone.
MIN_CLOSE_OVERLAP_SECONDS = 0.02
MAX_CLOSE_CENTRE_DISTANCE_SECONDS = 0.25
DOMINANCE_RATIO = 0.6
DOMINANCE_MARGIN_SECONDS = 0.1
# When overlap is tied, a nearest centre must be this much closer than the next to be even reported as
# the preferred region; it still stays uncertain.
CENTRE_CLEAR_SECONDS = 0.1
# A selected boundary must differ from the old cue by more than this to count as "changed".
CHANGE_TOLERANCE_SECONDS = 0.03
# Energy fallback: windows and the silence floor relative to the loudest window.
ENERGY_WINDOW_SECONDS = 0.05
ENERGY_SILENCE_RATIO = 0.15
ENERGY_MIN_PEAK_RMS = 1e-5
MAX_SECTIONS_REPORTED = 12
INSTALL_HINT = "pip install --no-deps silero-vad"
INSTALL_NOTE = (
    "Silero VAD is optional and is not installed with this pack. Install it without dependencies so "
    f"the existing torch stack is kept: {INSTALL_HINT}"
)

# One cached model. Loading is expensive; the lock makes a concurrent first use load once.
_MODEL_CACHE: Dict[str, Any] = {}
_MODEL_LOCK = threading.Lock()
# Silero keeps recurrent state inside the model, so only one inference may use it at a time.
_RUN_LOCK = threading.Lock()


def clear_model_cache() -> None:
    """Drop the cached Silero model. Used by tests and after changing runtime settings."""
    with _MODEL_LOCK:
        _MODEL_CACHE.clear()


def _import_silero_vad():
    try:
        module = importlib.import_module("silero_vad")
    except Exception as exc:  # ImportError, OSError from a broken native dependency, ...
        raise RuntimeError(
            f"Silero VAD is unavailable ({type(exc).__name__}: {exc}). {INSTALL_NOTE}"
        ) from exc
    if not hasattr(module, "load_silero_vad") or not hasattr(module, "get_speech_timestamps"):
        raise RuntimeError(
            "The installed silero_vad module does not expose load_silero_vad/get_speech_timestamps. "
            + INSTALL_NOTE
        )
    return module


def _load_model(silero):
    """Load (or reuse) the Silero model, under the lock."""
    with _MODEL_LOCK:
        cached = _MODEL_CACHE.get("cpu")
        if cached is not None:
            return cached
        try:
            model = silero.load_silero_vad()
        except TypeError:
            # Older releases need the explicit non-ONNX form.
            model = silero.load_silero_vad(onnx=False)
        _MODEL_CACHE["cpu"] = model
        return model


def _to_model_audio(samples: Sequence[float]):
    """Wrap decoded samples in a torch tensor without importing torch until this point."""
    try:
        import torch  # noqa: F401 - deliberately lazy
    except Exception as exc:
        raise RuntimeError(
            f"Silero VAD needs torch, which could not be imported ({type(exc).__name__}: {exc})."
        ) from exc
    return torch.tensor(list(samples), dtype=torch.float32)


def _ffmpeg_executable() -> str:
    executable = shutil.which("ffmpeg")
    if executable:
        return executable
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:
        raise RuntimeError("ffmpeg was not found, so the crop audio cannot be decoded for VAD.") from exc


def decode_audio_16k_mono(path: Any) -> List[float]:
    """Decode ``path`` to 16 kHz mono floats with ffmpeg. The source audio is only read."""
    source = str(path or "").strip().strip('"')
    if not source or not os.path.isfile(source):
        raise ValueError(f"The prepared crop for VAD guidance was not found: {source or '(empty)'}")
    command = [
        _ffmpeg_executable(), "-nostdin", "-v", "error", "-i", source,
        "-f", "s16le", "-acodec", "pcm_s16le", "-ac", "1", "-ar", str(SAMPLE_RATE), "pipe:1",
    ]
    completed = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if completed.returncode != 0:
        detail = completed.stderr.decode("utf-8", "replace").strip()
        raise RuntimeError(f"ffmpeg could not decode the crop for VAD guidance: {detail or 'unknown error'}")
    raw = completed.stdout or b""
    if len(raw) < 2:
        raise RuntimeError("ffmpeg decoded no audio samples from the crop for VAD guidance.")
    pcm = array.array("h")
    pcm.frombytes(raw[: len(raw) - (len(raw) % 2)])
    if sys.byteorder == "big":
        pcm.byteswap()
    return [value / 32768.0 for value in pcm]


def _to_seconds(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def normalize_sections(raw: Any, crop_duration: float) -> List[Dict[str, float]]:
    """Silero's regions as sorted, clamped ``{start, end}`` seconds inside the crop.

    ``return_seconds=True`` is requested, but a release that still returns sample indices is detected
    and converted rather than producing regions far outside the crop.
    """
    items = raw if isinstance(raw, (list, tuple)) else []
    numbers: List[Dict[str, float]] = []
    largest = 0.0
    for item in items:
        if not isinstance(item, dict):
            continue
        start = _to_seconds(item.get("start"))
        end = _to_seconds(item.get("end"))
        if start is None or end is None:
            continue
        if end < start:
            start, end = end, start
        numbers.append({"start": start, "end": end})
        largest = max(largest, end)
    duration = max(0.0, float(crop_duration or 0.0))
    if duration > 0 and largest > duration + 2.0:
        # Sample indices, not seconds.
        for item in numbers:
            item["start"] /= SAMPLE_RATE
            item["end"] /= SAMPLE_RATE
    sections: List[Dict[str, float]] = []
    for item in numbers:
        start = max(0.0, item["start"])
        end = min(duration, item["end"]) if duration > 0 else item["end"]
        if end <= start + 1e-6:
            continue
        sections.append({"start": round(start, 3), "end": round(end, 3)})
    sections.sort(key=lambda item: (item["start"], item["end"]))
    return sections


def _pad_region(start: float, end: float, duration: float) -> Dict[str, float]:
    padded_start = max(0.0, start - CONTEXT_PAD_SECONDS)
    padded_end = min(duration, end + CONTEXT_PAD_SECONDS) if duration > 0 else end + CONTEXT_PAD_SECONDS
    return {"start": round(padded_start, 3), "end": round(padded_end, 3)}


def _overlap(section: Dict[str, float], cue_start: float, cue_end: float) -> float:
    return max(0.0, min(section["end"], cue_end) - max(section["start"], cue_start))


def _centre(section: Dict[str, float]) -> float:
    return (section["start"] + section["end"]) / 2.0


def _changed(selected: Dict[str, float], cue_start: float, cue_end: float) -> bool:
    return (
        abs(selected["start"] - cue_start) > CHANGE_TOLERANCE_SECONDS
        or abs(selected["end"] - cue_end) > CHANGE_TOLERANCE_SECONDS
    )


def _result(
    *,
    method: str,
    confident: bool,
    selected: Dict[str, float],
    cue_start: float,
    cue_end: float,
    sections: List[Dict[str, Any]],
    reasons: List[str],
    warnings: List[str],
) -> Dict[str, Any]:
    return {
        "method": method,
        "confident": bool(confident),
        "changed": _changed(selected, cue_start, cue_end),
        "local": selected,
        "detected_sections": sections[:MAX_SECTIONS_REPORTED],
        "reasons": [reason for reason in reasons if reason],
        "warnings": [warning for warning in warnings if warning],
    }


def select_region(
    sections: Sequence[Dict[str, float]],
    cue_local_start: Any,
    cue_local_end: Any,
    crop_duration: Any,
    *,
    energies: Optional[Sequence[Optional[float]]] = None,
    fallback_region: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Choose the crop region most likely to hold the old cue's vocal, conservatively.

    The old cue's crop-local interval is the anchor. Overlap decides first, then nearest centre, then
    energy. A single plausible region or a clearly dominant overlap is confident; everything else is
    uncertain and reports ``reasons`` that the caller must treat as a hold for manual review.
    """
    duration = max(0.0, _to_seconds(crop_duration) or 0.0)
    cue_start = _to_seconds(cue_local_start) or 0.0
    cue_end = _to_seconds(cue_local_end) or 0.0
    cue_start = max(0.0, min(duration or cue_start, cue_start))
    cue_end = max(cue_start, min(duration or cue_end, cue_end))
    full = {"start": round(cue_start, 3), "end": round(cue_end, 3)}

    annotated: List[Dict[str, Any]] = []
    for index, section in enumerate(sections or []):
        if not isinstance(section, dict):
            continue
        start = _to_seconds(section.get("start"))
        end = _to_seconds(section.get("end"))
        if start is None or end is None or end <= start:
            continue
        entry = {
            "start": round(start, 3),
            "end": round(end, 3),
            "duration": round(end - start, 3),
            "overlap_seconds": round(_overlap({"start": start, "end": end}, cue_start, cue_end), 3),
            "centre_distance_seconds": round(abs((start + end) / 2.0 - (cue_start + cue_end) / 2.0), 3),
        }
        if energies is not None and index < len(energies) and energies[index] is not None:
            entry["energy"] = round(float(energies[index]), 6)
        annotated.append(entry)

    plausible = [item for item in annotated if item["duration"] >= MIN_PLAUSIBLE_SECTION_SECONDS]

    if len(plausible) == 1:
        only = plausible[0]
        enough_overlap = only["overlap_seconds"] >= MIN_CONFIDENT_OVERLAP_SECONDS
        close_overlap = (
            only["overlap_seconds"] >= MIN_CLOSE_OVERLAP_SECONDS
            and only["centre_distance_seconds"] <= MAX_CLOSE_CENTRE_DISTANCE_SECONDS
        )
        if enough_overlap or close_overlap:
            selected = _pad_region(only["start"], only["end"], duration)
            return _result(
                method=METHOD_SILERO,
                confident=True,
                selected=selected,
                cue_start=cue_start,
                cue_end=cue_end,
                sections=plausible,
                reasons=[],
                warnings=[
                    f"Silero VAD found one speech region at {only['start']:.3f}-{only['end']:.3f}s of the crop; "
                    "WhisperX aligns only that region plus a small context pad."
                ],
            )
        return _result(
            method=METHOD_SILERO,
            confident=False,
            selected=full,
            cue_start=cue_start,
            cue_end=cue_end,
            sections=plausible,
            reasons=[
                f"The only detected speech region ({only['start']:.3f}-{only['end']:.3f}s of the crop) "
                "does not overlap the old cue enough to select it confidently; it may be bleed from another line. "
                "The full original crop was aligned for manual review."
            ],
            warnings=["VAD-guided crop selection found no cue-related region; the prepared crop and cue are unchanged."],
        )

    if len(plausible) > 1:
        ordered = sorted(plausible, key=lambda item: (-item["overlap_seconds"], -item["duration"]))
        best = ordered[0]
        second = ordered[1]
        total_overlap = sum(item["overlap_seconds"] for item in ordered)
        dominant = (
            best["overlap_seconds"] >= MIN_CONFIDENT_OVERLAP_SECONDS
            and total_overlap > 0
            and best["overlap_seconds"] >= DOMINANCE_RATIO * total_overlap
            and (best["overlap_seconds"] - second["overlap_seconds"]) >= DOMINANCE_MARGIN_SECONDS
        )
        if dominant:
            selected = _pad_region(best["start"], best["end"], duration)
            return _result(
                method=METHOD_SILERO,
                confident=True,
                selected=selected,
                cue_start=cue_start,
                cue_end=cue_end,
                sections=ordered,
                reasons=[],
                warnings=[
                    f"Silero VAD found {len(ordered)} speech region(s); one at "
                    f"{best['start']:.3f}-{best['end']:.3f}s clearly dominates the old cue."
                ],
            )

        # Several similarly overlapping regions: choose a region to report, but never as confident.
        tie_limit = best["overlap_seconds"] - OVERLAP_TIE_SECONDS
        tied = [item for item in ordered if item["overlap_seconds"] >= tie_limit]
        tied.sort(key=lambda item: (
            item["centre_distance_seconds"],
            -(item.get("energy") or 0.0),
            -item["overlap_seconds"],
        ))
        chosen = tied[0]
        if len(tied) > 1:
            nearest, next_nearest = tied[0], tied[1]
            energies_known = nearest.get("energy") is not None and next_nearest.get("energy") is not None
            if (
                abs(nearest["centre_distance_seconds"] - next_nearest["centre_distance_seconds"])
                <= CENTRE_CLEAR_SECONDS
                and energies_known
                and (next_nearest.get("energy") or 0.0) > 0
                and nearest["energy"] >= 1.25 * next_nearest["energy"]
            ):
                chosen = max(tied, key=lambda item: item.get("energy") or 0.0)
        selected = _pad_region(chosen["start"], chosen["end"], duration)
        reasons = [
            f"Silero VAD found {len(ordered)} speech region(s) and at least two overlap the old cue "
            "similarly, so one vocal region cannot be chosen confidently."
        ]
        if best["overlap_seconds"] <= 0:
            reasons.append("No detected speech region overlaps the old cue at all.")
        reasons.append(
            f"The nearest region ({chosen['start']:.3f}-{chosen['end']:.3f}s of the crop) is shown for context "
            "only; the full original crop was aligned and this candidate must be reviewed manually."
        )
        return _result(
            method=METHOD_SILERO,
            confident=False,
            selected=selected,
            cue_start=cue_start,
            cue_end=cue_end,
            sections=ordered,
            reasons=reasons,
            warnings=[
                "VAD-guided crop selection was uncertain; the prepared crop and cue are unchanged."
            ],
        )

    # No plausible region. Weak detection (short blips) is treated like no speech.
    if annotated:
        reason = (
            "Silero VAD found only very short speech-like blips, which is weak detection for a sung line."
        )
        method = METHOD_SILERO
    else:
        reason = "Silero VAD found no speech in this crop."
        method = METHOD_NONE
    if fallback_region and fallback_region.get("end", 0) > fallback_region.get("start", 0):
        selected = _pad_region(fallback_region["start"], fallback_region["end"], duration)
        reason += (
            " An energy/RMS fallback suggests "
            f"{selected['start']:.3f}-{selected['end']:.3f}s of the crop, but a fallback is never treated as "
            "a confident vocal selection."
        )
        method = METHOD_ENERGY
        warnings = ["An energy/RMS fallback was used only to describe the likely region; review the candidate manually."]
    else:
        selected = full
        reason += " The energy/RMS fallback found no clear vocal region either."
        warnings = ["VAD-guided crop selection found no usable region; the full original crop was aligned."]
    reason += " The full original crop was aligned for manual review."
    return _result(
        method=method,
        confident=False,
        selected=selected,
        cue_start=cue_start,
        cue_end=cue_end,
        sections=annotated,
        reasons=[reason],
        warnings=warnings,
    )


def _window_rms(samples: Sequence[float], start: float, end: float) -> float:
    first = max(0, int(round(start * SAMPLE_RATE)))
    last = min(len(samples), int(round(end * SAMPLE_RATE)))
    if last <= first:
        return 0.0
    total = 0.0
    for value in samples[first:last]:
        total += value * value
    return math.sqrt(total / (last - first))


def energy_guided_region(
    samples: Sequence[float],
    cue_local_start: Any,
    cue_local_end: Any,
    crop_duration: Any,
) -> Optional[Dict[str, float]]:
    """A rough loud-region guess used only as a non-confident fallback when VAD is silent."""
    if not samples:
        return None
    duration = max(0.0, _to_seconds(crop_duration) or len(samples) / float(SAMPLE_RATE))
    cue_start = max(0.0, _to_seconds(cue_local_start) or 0.0)
    cue_end = max(cue_start, _to_seconds(cue_local_end) or cue_start)
    cue_centre = (cue_start + cue_end) / 2.0
    window = ENERGY_WINDOW_SECONDS
    count = max(1, int(math.ceil(duration / window)))
    levels: List[float] = [
        _window_rms(samples, index * window, min(duration, (index + 1) * window)) for index in range(count)
    ]
    peak = max(levels) if levels else 0.0
    if peak <= ENERGY_MIN_PEAK_RMS:
        return None
    threshold = max(peak * ENERGY_SILENCE_RATIO, ENERGY_MIN_PEAK_RMS)
    runs: List[tuple] = []
    run_start: Optional[int] = None
    for index, level in enumerate(levels):
        if level >= threshold:
            if run_start is None:
                run_start = index
        elif run_start is not None:
            runs.append((run_start, index))
            run_start = None
    if run_start is not None:
        runs.append((run_start, len(levels)))
    if not runs:
        return None
    # The run whose midpoint is nearest the old cue wins; ties use the longer (louder) run.
    best = min(
        runs,
        key=lambda run: (
            abs(((run[0] + run[1]) / 2.0 * window) - cue_centre),
            -(run[1] - run[0]),
        ),
    )
    return {"start": round(best[0] * window, 3), "end": round(min(duration, best[1] * window), 3)}


def select_crop_region(
    audio_path: Any,
    *,
    cue_local_start: Any,
    cue_local_end: Any,
    crop_duration: Any,
) -> Dict[str, Any]:
    """Analyse one prepared crop and return a conservative region selection.

    Raises ``RuntimeError`` when Silero VAD (or its torch/ffmpeg support) is unavailable, so an explicit
    opt-in never silently degrades into a guess. A VAD run that simply finds no speech returns an
    uncertain selection instead.
    """
    silero = _import_silero_vad()
    samples = decode_audio_16k_mono(audio_path)
    duration = _to_seconds(crop_duration)
    if duration is None or duration <= 0:
        duration = len(samples) / float(SAMPLE_RATE)
    audio = _to_model_audio(samples)
    model = _load_model(silero)
    with _RUN_LOCK:
        try:
            raw = silero.get_speech_timestamps(
                audio,
                model,
                threshold=VAD_THRESHOLD,
                sampling_rate=SAMPLE_RATE,
                min_speech_duration_ms=VAD_MIN_SPEECH_MS,
                min_silence_duration_ms=VAD_MIN_SILENCE_MS,
                speech_pad_ms=VAD_SPEECH_PAD_MS,
                return_seconds=VAD_RETURN_SECONDS,
            )
        except TypeError:
            # A release without ``return_seconds`` still returns sample indices; normalize converts them.
            raw = silero.get_speech_timestamps(
                audio,
                model,
                threshold=VAD_THRESHOLD,
                sampling_rate=SAMPLE_RATE,
                min_speech_duration_ms=VAD_MIN_SPEECH_MS,
                min_silence_duration_ms=VAD_MIN_SILENCE_MS,
                speech_pad_ms=VAD_SPEECH_PAD_MS,
            )
    sections = normalize_sections(raw, duration)
    energies = [_window_rms(samples, item["start"], item["end"]) for item in sections]
    fallback = energy_guided_region(samples, cue_local_start, cue_local_end, duration)
    return select_region(
        sections,
        cue_local_start,
        cue_local_end,
        duration,
        energies=energies,
        fallback_region=fallback,
    )
