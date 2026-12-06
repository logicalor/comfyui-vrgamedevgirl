"""Optional stable-ts gap adjustment, kept free of torch so it can be tested on its own.

Stable-ts can replace segment timestamps with the timestamps of overlapping detected nonspeech
sections (``WhisperResult.adjust_gaps``). The result is still an estimate: it depends on the detected
nonspeech intervals, and it is only useful when the audio has clean gaps. The helper here is called
with the extraction result when the person opts in; when it is disabled nothing is called and the
payload is unchanged.
"""

from typing import Any, Dict, Tuple

DEFAULT_DURATION_THRESHOLD = 0.75


def _normalize_threshold(value: Any) -> float:
    """stable-ts rejects a ``duration_threshold`` above 1.0; clamp to its documented range."""
    try:
        threshold = float(value)
    except (TypeError, ValueError):
        return DEFAULT_DURATION_THRESHOLD
    if threshold != threshold:  # NaN
        return DEFAULT_DURATION_THRESHOLD
    return min(1.0, max(0.0, threshold))


def apply_gap_adjustment(
    result: Any,
    adjust_gaps: bool = False,
    duration_threshold: Any = DEFAULT_DURATION_THRESHOLD,
    one_section: bool = False,
) -> Tuple[Any, Dict[str, Any]]:
    """Optionally run ``result.adjust_gaps`` and return the result plus what happened.

    ``adjust_gaps`` is opt-in. When it is disabled the result is returned untouched and the metadata
    only says so. When it is enabled but the result has no usable ``adjust_gaps`` method, or the call
    raises, the extraction continues with the unadjusted result and the metadata records a warning:
    the optional post-processing must never turn a working transcription into a failure.
    """
    enabled = bool(adjust_gaps)
    metadata: Dict[str, Any] = {"enabled": enabled, "applied": False}
    if not enabled:
        return result, metadata

    threshold = _normalize_threshold(duration_threshold)
    metadata["duration_threshold"] = threshold
    metadata["one_section"] = bool(one_section)

    adjust = getattr(result, "adjust_gaps", None)
    if not callable(adjust):
        metadata["warning"] = (
            "The Stable-ts result has no adjust_gaps method, so segment timestamps were not adjusted."
        )
        return result, metadata

    try:
        adjusted = adjust(duration_threshold=threshold, one_section=bool(one_section))
    except Exception as exc:  # optional post-processing never fails the transcription
        metadata["warning"] = f"Stable-ts gap adjustment failed and was skipped: {exc}"
        return result, metadata

    metadata["applied"] = True
    return (adjusted if adjusted is not None else result), metadata
