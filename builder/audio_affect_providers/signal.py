"""Deterministic local signal features for the optional Audio Affect Map.

This module is deliberately small and dependency-light: it reads PCM WAV data, measures transparent
dynamics with a fixed 1 s window / 0.5 s hop, and returns integer-microsecond windows. It does not
run an emotion model, download weights, import Torch/ComfyUI, write files or infer valence.

The measurements are *intensity* features, not emotion labels:

* ``rms`` - full-mix (or stem) root-mean-square amplitude;
* ``onset_density`` - positive energy-flux onsets per second;
* ``attack`` - mean positive energy-flux in the window, normalised by the track's maximum flux;
* optional ``vocal_rms``, ``vocal_activity`` and ``vocal_to_mix_energy_ratio`` when a vocal stem is
  analysed against the authoritative mix.

Every value is rounded to six decimals so a repeated analysis of the same bytes is byte-identical.
"""

from __future__ import annotations

import math
import os
import wave
from typing import Any, Dict, List, Optional, Tuple

SIGNAL_VERSION = "signal-v1"
WINDOW_US = 1_000_000
HOP_US = 500_000
ONSET_FRAME_US = 20_000
ONSET_ABS_THRESHOLD = 0.01
ONSET_REL_THRESHOLD = 0.08
VOCAL_ABS_RMS = 0.005
VOCAL_REL_RMS = 0.05
_EPS = 1e-12


class SignalError(ValueError):
    """The signal analyzer cannot read or measure the supplied audio."""


def signal_settings() -> Dict[str, Any]:
    """The identity-relevant settings recorded with an analysis."""
    return {
        "version": SIGNAL_VERSION,
        "window_us": WINDOW_US,
        "hop_us": HOP_US,
        "onset_frame_us": ONSET_FRAME_US,
        "onset_abs_threshold": ONSET_ABS_THRESHOLD,
        "onset_rel_threshold": ONSET_REL_THRESHOLD,
        "vocal_abs_rms": VOCAL_ABS_RMS,
        "vocal_rel_rms": VOCAL_REL_RMS,
    }


def _round(value: float) -> float:
    return round(float(value), 6)


def _percentile(values: List[float], percentile: float) -> float:
    """Linear-interpolated percentile, independent of NumPy's version-specific default."""
    if not values:
        return 0.0
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * (max(0.0, min(100.0, percentile)) / 100.0)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def _decode_pcm(raw: bytes, sample_width: int) -> List[float]:
    """Decode signed/unsigned little-endian PCM bytes to floats in roughly [-1, 1]."""
    if sample_width == 1:
        return [(byte - 128) / 128.0 for byte in raw]
    if sample_width == 2:
        import array

        samples = array.array("h")
        samples.frombytes(raw)
        if samples.itemsize != 2:  # pragma: no cover - defensive
            raise SignalError("The host's 16-bit sample size is not 2 bytes.")
        return [value / 32768.0 for value in samples]
    if sample_width == 3:
        values: List[float] = []
        for index in range(0, len(raw) - 2, 3):
            value = int.from_bytes(raw[index : index + 3], "little", signed=True)
            values.append(value / 8388608.0)
        return values
    if sample_width == 4:
        import array

        samples = array.array("i")
        samples.frombytes(raw)
        if samples.itemsize != 4:  # pragma: no cover - defensive
            raise SignalError("The host's 32-bit sample size is not 4 bytes.")
        return [value / 2147483648.0 for value in samples]
    raise SignalError(f"Unsupported PCM sample width: {sample_width} bytes.")


def read_wav_mono(path: str) -> Dict[str, Any]:
    """Read a PCM WAV file as mono float samples plus sample-rate/duration metadata.

    Only PCM WAV is accepted in this slice. Compressed formats need a decoder in a later slice; the
    caller receives an actionable error instead of a silent fallback.
    """
    if not path or not os.path.isfile(path):
        raise SignalError(f"Audio file is missing: {path!r}")
    try:
        with wave.open(path, "rb") as handle:
            channels = int(handle.getnchannels() or 0)
            sample_width = int(handle.getsampwidth() or 0)
            rate = int(handle.getframerate() or 0)
            frames = int(handle.getnframes() or 0)
            raw = handle.readframes(frames)
    except (wave.Error, OSError, EOFError) as exc:
        raise SignalError(
            f"Could not read '{os.path.basename(path)}' as PCM WAV ({exc}). "
            "Convert the source to PCM WAV for local signal analysis."
        ) from exc
    if channels <= 0 or rate <= 0 or frames <= 0:
        raise SignalError(f"'{os.path.basename(path)}' has no readable audio frames.")
    samples = _decode_pcm(raw, sample_width)
    if channels > 1:
        samples = [
            sum(samples[index : index + channels]) / float(channels)
            for index in range(0, len(samples) - channels + 1, channels)
        ]
    usable_frames = len(samples)
    duration_us = int(round(usable_frames * 1_000_000.0 / rate))
    return {
        "samples": samples,
        "sample_rate": rate,
        "channels": channels,
        "sample_width": sample_width,
        "frames": usable_frames,
        "duration_us": duration_us,
    }


def _envelope(samples: List[float], rate: int, frame_us: int) -> Tuple[List[float], List[int]]:
    """Non-overlapping short-frame RMS envelope and each frame's centre in microseconds."""
    frame_length = max(1, int(round(rate * frame_us / 1_000_000.0)))
    values: List[float] = []
    centers: List[int] = []
    for start in range(0, len(samples), frame_length):
        chunk = samples[start : start + frame_length]
        if not chunk:
            break
        energy = math.fsum(value * value for value in chunk) / len(chunk)
        values.append(math.sqrt(max(0.0, energy)))
        centers.append(int(round((start + len(chunk) / 2.0) * 1_000_000.0 / rate)))
    return values, centers


def _flux(envelope: List[float]) -> List[float]:
    """Positive first difference of the envelope; negative changes become zero."""
    result: List[float] = [0.0]
    for index in range(1, len(envelope)):
        result.append(max(0.0, envelope[index] - envelope[index - 1]))
    return result


def _window_rms(samples: List[float], rate: int, start_us: int, end_us: int) -> float:
    start = max(0, int(round(start_us * rate / 1_000_000.0)))
    end = min(len(samples), int(round(end_us * rate / 1_000_000.0)))
    if end <= start:
        return 0.0
    chunk = samples[start:end]
    energy = math.fsum(value * value for value in chunk) / len(chunk)
    return math.sqrt(max(0.0, energy))


def analyze_signal(
    path: str,
    *,
    window_us: int = WINDOW_US,
    hop_us: int = HOP_US,
    reference_path: Optional[str] = None,
    role: str = "main",
) -> Dict[str, Any]:
    """Measure fixed-window local signal features.

    ``reference_path`` is the authoritative mix used for the optional vocal-to-mix ratio. Passing it
    makes the returned ``local`` objects carry ``vocal_rms``, ``vocal_activity`` and
    ``vocal_to_mix_energy_ratio``. The function never writes a file.
    """
    if window_us <= 0 or hop_us <= 0:
        raise SignalError("Signal window and hop must be positive integer microseconds.")
    decoded = read_wav_mono(path)
    samples = decoded["samples"]
    rate = decoded["sample_rate"]
    duration_us = decoded["duration_us"]
    if duration_us <= 0:
        raise SignalError(f"'{os.path.basename(path)}' has zero duration.")

    envelope, envelope_centers = _envelope(samples, rate, ONSET_FRAME_US)
    flux = _flux(envelope)
    max_flux = max(flux) if flux else 0.0
    onset_threshold = max(ONSET_ABS_THRESHOLD, ONSET_REL_THRESHOLD * _percentile(envelope, 95.0))
    onset_centers = [center for center, value in zip(envelope_centers, flux) if value > onset_threshold]

    reference_samples: List[float] = []
    reference_rate = rate
    vocal_p95 = _percentile(envelope, 95.0)
    if reference_path:
        reference = read_wav_mono(reference_path)
        reference_samples = reference["samples"]
        reference_rate = reference["sample_rate"]

    windows: List[Dict[str, Any]] = []
    start_us = 0
    while start_us < duration_us:
        end_us = min(start_us + int(window_us), duration_us)
        if end_us <= start_us:
            break
        span_seconds = max(_EPS, (end_us - start_us) / 1_000_000.0)
        rms = _window_rms(samples, rate, start_us, end_us)
        onsets = sum(1 for center in onset_centers if start_us <= center < end_us)
        fluxes = [
            value
            for center, value in zip(envelope_centers, flux)
            if start_us <= center < end_us
        ]
        attack = (math.fsum(fluxes) / len(fluxes) / max_flux) if fluxes and max_flux > 0 else 0.0
        local: Dict[str, Any] = {
            "rms": _round(rms),
            "onset_density": _round(onsets / span_seconds),
            "attack": _round(min(1.0, max(0.0, attack))),
        }
        if reference_path:
            reference_start = int(round(start_us * reference_rate / 1_000_000.0))
            reference_end = int(round(end_us * reference_rate / 1_000_000.0))
            reference_end = min(len(reference_samples), reference_end)
            if reference_end > reference_start:
                reference_chunk = reference_samples[reference_start:reference_end]
                reference_energy = math.fsum(value * value for value in reference_chunk) / len(reference_chunk)
            else:
                reference_energy = 0.0
            ratio = (rms * rms) / (reference_energy + _EPS)
            threshold = max(VOCAL_ABS_RMS, VOCAL_REL_RMS * vocal_p95)
            local["vocal_rms"] = _round(rms)
            local["vocal_activity"] = 1.0 if rms > threshold else 0.0
            local["vocal_to_mix_energy_ratio"] = _round(ratio)
        windows.append(
            {
                "start_us": int(start_us),
                "end_us": int(end_us),
                "local": local,
                "coverage": {"valid_signal_frames": 1},
            }
        )
        start_us += int(hop_us)

    return {
        "signal_analysis": {
            "version": SIGNAL_VERSION,
            "window_us": int(window_us),
            "hop_us": int(hop_us),
        },
        "signal_windows": windows,
        "warnings": [],
        "errors": [],
    }
