"""Pure contracts for the LLM SRT Scene Planner: canonical time, hashing and the approved word snapshot.

This module is deliberately free of ComfyUI, aiohttp, torch, network and file access. It owns:

* the canonical integer-microsecond timebase (:func:`seconds_to_us`, :func:`srt_time_to_us`,
  :func:`us_to_display_seconds`, :func:`us_to_srt_time`);
* canonical JSON and SHA-256 hashing (:func:`canonical_json`, :func:`sha256_canonical`);
* construction of the approval-bound per-cue word snapshot (:func:`build_approved_word_snapshot`);
* the content-derived ``approval_revision`` (:func:`compute_approval_revision`);
* structural validation of an approved word snapshot and its cue/word accountability
  (:func:`validate_approved_word_snapshot`);
* the planner ``SourceSnapshot`` shape and its content hash (:func:`build_source_snapshot`,
  :func:`source_snapshot_hash`).

Canonical rules (Architecture §4):

* Authoritative times are integer microseconds since the start of the main audio.
* Seconds are converted with ``Decimal(str(value)) * 1_000_000`` and ``ROUND_HALF_UP``.
* Canonical JSON is sorted, compact, UTF-8, ``allow_nan=False``; a float in a canonical payload is
  an error, never silently serialized.
* Display seconds are derived: six decimals for API/UI, three (milliseconds) for SRT.
"""

import hashlib
import json
import math
import re
from decimal import Decimal, ROUND_HALF_UP
from typing import Any, Dict, Iterable, List, Optional, Tuple

SCHEMA_VERSION = 1
MICROSECONDS_PER_SECOND = 1_000_000
APPROVED_SRT_HASH_FIELD = "approval_srt_hash"
WORD_SNAPSHOT_HASH_FIELDS = ("sha256", "snapshot_sha256", "word_snapshot_sha256")

_SRT_TIME_RE = re.compile(r"^\s*(\d+):(\d{1,2}):(\d{1,2})[,.](\d{1,3})\s*$")
_LYRIC_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


# ----------------------------------------------------------------------------------------------------------------------
# Errors. The planner reports stable codes (Architecture §14) instead of parsing message text.
# ----------------------------------------------------------------------------------------------------------------------

class ScenePlanError(ValueError):
    """A planner contract failure with a stable ``code`` and machine-readable ``details``."""

    def __init__(self, code: str, message: str, **details: Any) -> None:
        super().__init__(message)
        self.code = str(code)
        self.details = details

    def to_dict(self) -> Dict[str, Any]:
        return {"ok": False, "code": self.code, "error": str(self), "details": dict(self.details)}


class CanonicalJsonError(ValueError):
    """A value that cannot be part of a canonical planner payload (for example a float)."""


# ----------------------------------------------------------------------------------------------------------------------
# Canonical timebase
# ----------------------------------------------------------------------------------------------------------------------

def _require_finite(value: Any, label: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{label} is not a number: {value!r}")
    if not math.isfinite(number):
        raise ValueError(f"{label} is not finite: {value!r}")
    return number


def seconds_to_us(value: Any) -> int:
    """Convert seconds to integer microseconds with ``Decimal(str(value))`` and ``ROUND_HALF_UP``.

    ``str()`` is the canonical conversion: it is the shortest round-tripping decimal for a float, so
    ``0.1`` becomes ``Decimal("0.1")`` rather than the binary approximation. A float never enters a
    canonical payload; only this integer result does.
    """
    if value is None:
        raise ValueError("A time value is required.")
    if isinstance(value, bool):
        raise ValueError(f"A boolean is not a time value: {value!r}")
    if isinstance(value, Decimal):
        decimal_value = value
    elif isinstance(value, int):
        decimal_value = Decimal(value)
    elif isinstance(value, float):
        _require_finite(value, "Time value")
        decimal_value = Decimal(str(value))
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValueError("A time value is required.")
        try:
            decimal_value = Decimal(text)
        except Exception:
            raise ValueError(f"Time value is not a decimal number: {value!r}")
    else:
        raise ValueError(f"Unsupported time value type: {type(value).__name__}")
    if not decimal_value.is_finite():
        raise ValueError(f"Time value is not finite: {value!r}")
    return int((decimal_value * MICROSECONDS_PER_SECOND).quantize(Decimal(1), rounding=ROUND_HALF_UP))


def optional_seconds_to_us(value: Any) -> Optional[int]:
    """``seconds_to_us`` for a value that may be absent (``None`` stays ``None``)."""
    return None if value is None or value == "" else seconds_to_us(value)


def srt_time_to_us(text: Any) -> int:
    """Parse one SRT timestamp exactly: ``hh:mm:ss,mmm`` -> milliseconds * 1000 microseconds."""
    match = _SRT_TIME_RE.match(str(text or ""))
    if not match:
        raise ValueError(f"Invalid SRT time: {text}")
    hours, minutes, seconds, millis = [int(part) for part in match.groups()]
    return ((hours * 3600 + minutes * 60 + seconds) * 1000 + millis) * 1000


def us_to_milliseconds(us: Any) -> int:
    """Round a microsecond time to whole milliseconds (``ROUND_HALF_UP``), clamped at zero."""
    value = int(us)
    if value <= 0:
        return 0
    return (value + 500) // 1000


def us_to_display_seconds(us: Any, decimals: int = 6) -> str:
    """A derived display string for API/UI (six decimals) or SRT (three); never authoritative."""
    if int(decimals) < 0:
        raise ValueError("decimals must be zero or greater.")
    value = Decimal(int(us)) / Decimal(MICROSECONDS_PER_SECOND)
    quantum = Decimal(1).scaleb(-int(decimals))
    return format(value.quantize(quantum, rounding=ROUND_HALF_UP), f".{int(decimals)}f")


def us_to_srt_time(us: Any) -> str:
    """``hh:mm:ss,mmm`` for one microsecond time. Millisecond rounding is presentation only."""
    total_ms = us_to_milliseconds(us)
    hours = total_ms // 3600000
    total_ms %= 3600000
    minutes = total_ms // 60000
    total_ms %= 60000
    seconds = total_ms // 1000
    millis = total_ms % 1000
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"


def parse_srt_cues_canonical(srt_text: Any) -> List[Dict[str, Any]]:
    """Parse an SRT into ordered cues with exact microsecond times and joined text.

    Unlike ``builder.timing_stems.parse_srt_cues`` this does not sort: the source order is part of the
    contract and an out-of-order SRT is rejected downstream instead of silently repaired.
    """
    blocks = re.split(r"\n\s*\n", str(srt_text or "").strip(), flags=re.MULTILINE)
    cues: List[Dict[str, Any]] = []
    for block in blocks:
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        if not lines:
            continue
        timing_index = next((idx for idx, line in enumerate(lines) if "-->" in line), -1)
        if timing_index < 0:
            continue
        left, right = [part.strip() for part in lines[timing_index].split("-->", 1)]
        cues.append({
            "index": len(cues) + 1,
            "start_us": srt_time_to_us(left),
            "end_us": srt_time_to_us(right),
            "text": " ".join(lines[timing_index + 1:]).strip(),
        })
    return cues


# ----------------------------------------------------------------------------------------------------------------------
# Canonical JSON and hashing
# ----------------------------------------------------------------------------------------------------------------------

def _assert_canonical(value: Any, path: str = "$") -> None:
    if value is None or isinstance(value, bool) or isinstance(value, str):
        return
    if isinstance(value, int):
        return
    if isinstance(value, float):
        raise CanonicalJsonError(f"A float is not allowed in a canonical planner payload (at {path}).")
    if isinstance(value, Decimal):
        raise CanonicalJsonError(f"A Decimal is not allowed in a canonical planner payload (at {path}).")
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise CanonicalJsonError(f"Canonical object keys must be strings (at {path}).")
            _assert_canonical(item, f"{path}.{key}")
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _assert_canonical(item, f"{path}[{index}]")
        return
    raise CanonicalJsonError(f"Unsupported canonical value type {type(value).__name__} at {path}.")


def canonical_json(value: Any) -> str:
    """Sorted, compact, UTF-8 JSON with no floats. The only serialization allowed in a planner hash."""
    _assert_canonical(value)
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def sha256_canonical(value: Any) -> str:
    """Lowercase SHA-256 hex digest of :func:`canonical_json` encoded as UTF-8."""
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def sha256_text(text: Any) -> str:
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()


# ----------------------------------------------------------------------------------------------------------------------
# Lyric text normalization (comparison only; never a repair)
# ----------------------------------------------------------------------------------------------------------------------

def normalize_lyric_text(text: Any) -> str:
    """Casefold, drop punctuation and collapse whitespace, so text comparison is documented and stable."""
    return " ".join(_LYRIC_TOKEN_RE.findall(str(text or "").casefold()))


# ----------------------------------------------------------------------------------------------------------------------
# Source-cue identity helpers
# ----------------------------------------------------------------------------------------------------------------------

def source_cue_id(index: int) -> str:
    """``c0001`` for the zero-based approval cue index."""
    return f"c{int(index) + 1:04d}"


def source_word_id(cue_id: str, ordinal: int) -> str:
    """``c0001:w0001`` for the one-based ordinal within one cue."""
    return f"{cue_id}:w{int(ordinal):04d}"


def _ordered_line_sources(line_sources: Any) -> Dict[str, str]:
    items: List[Tuple[int, str]] = []
    for key, value in (line_sources.items() if isinstance(line_sources, dict) else []):
        try:
            index = int(key)
        except (TypeError, ValueError):
            raise ValueError(f"Line source keys must be line numbers, got {key!r}.")
        items.append((index, str(value or "")))
    return {str(index): stem_id for index, stem_id in sorted(items)}


def _stem_hash_entries(stem_sources: Any) -> List[Dict[str, Any]]:
    entries: List[Dict[str, Any]] = []
    for entry in stem_sources if isinstance(stem_sources, list) else []:
        if not isinstance(entry, dict):
            raise ValueError("stem_sources entries must be objects.")
        stem_id = str(entry.get("stem_id") or "").strip()
        if not stem_id:
            raise ValueError("Every stem source needs a stem_id.")
        entries.append({
            "stem_id": stem_id,
            "audio_source_hash": str(entry.get("audio_source_hash") or ""),
            "words_file_sha256": entry.get("words_file_sha256") if entry.get("words_file_sha256") else None,
        })
    entries.sort(key=lambda item: item["stem_id"])
    return entries


def compute_approval_revision(
    *,
    srt_hash: str,
    cue_count: int,
    default_stem_id: Any,
    line_sources: Any,
    approved_at_ms: int,
    stem_sources: Any,
    word_snapshot_sha256: str,
) -> str:
    """Content-derived approval identity.

    The approval time is included on purpose: re-approving identical data later is a new revision, so
    a plan generated against an older approval cannot be mistaken for a plan against the new one. The
    mutable ``manifest["updated"]`` token is never used here.
    """
    payload = {
        "schema_version": SCHEMA_VERSION,
        "srt_hash": str(srt_hash or ""),
        "cue_count": int(cue_count),
        "default_stem_id": str(default_stem_id) if default_stem_id else None,
        "line_sources": _ordered_line_sources(line_sources),
        "approved_at_ms": int(approved_at_ms),
        "stems": _stem_hash_entries(stem_sources),
        "word_snapshot_sha256": str(word_snapshot_sha256 or ""),
    }
    return sha256_canonical(payload)


# ----------------------------------------------------------------------------------------------------------------------
# Approved word snapshot construction
# ----------------------------------------------------------------------------------------------------------------------

def _cue_start_us(cue: Dict[str, Any]) -> int:
    if "start_us" in cue and cue.get("start_us") is not None:
        return _require_int_us(cue.get("start_us"), "Cue start_us")
    return seconds_to_us(cue.get("start"))


def _cue_end_us(cue: Dict[str, Any]) -> int:
    if "end_us" in cue and cue.get("end_us") is not None:
        return _require_int_us(cue.get("end_us"), "Cue end_us")
    return seconds_to_us(cue.get("end"))


def _require_int_us(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} must be an integer number of microseconds, got {value!r}.")
    return value


def _word_start_us(word: Dict[str, Any]) -> int:
    if "start_us" in word and word.get("start_us") is not None:
        return _require_int_us(word.get("start_us"), "Word start_us")
    return seconds_to_us(word.get("start"))


def _word_end_us(word: Dict[str, Any]) -> int:
    if "end_us" in word and word.get("end_us") is not None:
        return _require_int_us(word.get("end_us"), "Word end_us")
    return seconds_to_us(word.get("end"))


def _normalized_word(word: Dict[str, Any]) -> Dict[str, Any]:
    start_us = _word_start_us(word)
    end_us = _word_end_us(word)
    if start_us < 0:
        raise ValueError(f"A word starts before 0 ({start_us} us).")
    if end_us < start_us:
        raise ValueError(f"A word ends before it starts ({start_us}..{end_us} us).")
    return {"start_us": start_us, "end_us": end_us, "text": str(word.get("text") or "").strip()}


def _stem_bundle(value: Any) -> Dict[str, Any]:
    """Normalize one stem's word payload: a bare list, or a bundle with a hash and file basename."""
    if isinstance(value, dict):
        raw_words = value.get("words") or []
        basename = str(value.get("words_path_basename") or "")
        file_hash = value.get("words_file_sha256")
    elif isinstance(value, (list, tuple)):
        raw_words = list(value)
        basename = ""
        file_hash = None
    else:
        raise ValueError(f"A stem word payload must be a list or an object, got {type(value).__name__}.")
    if file_hash is not None and not isinstance(file_hash, str):
        raise ValueError("words_file_sha256 must be a string or null.")
    words = [_normalized_word(word) for word in raw_words if isinstance(word, dict)]
    words.sort(key=lambda item: (item["start_us"], item["end_us"]))
    return {
        "words": words,
        "words_path_basename": basename,
        "words_file_sha256": file_hash,
        "word_count": len(words),
    }


def _words_sha256(words: List[Dict[str, Any]]) -> Optional[str]:
    if not words:
        return None
    return sha256_canonical({"schema_version": SCHEMA_VERSION, "words": words})


def _cue_words_status(words: List[Dict[str, Any]], boundary_conflict: bool, text_agreement: bool) -> str:
    if not words:
        return "none"
    if boundary_conflict or not text_agreement:
        return "ambiguous"
    return "complete"


def build_approved_word_snapshot(
    cues: Iterable[Dict[str, Any]],
    stem_words_by_id: Dict[str, Any],
    srt_hash: str,
    created_at_ms: int,
) -> Dict[str, Any]:
    """Build the immutable, approval-bound per-cue word snapshot (Architecture §5.1).

    Assignment rule: each word belongs to the cue of its own stem whose half-open interval
    ``[cue.start_us, cue.end_us)`` contains the word midpoint ``(start+end)//2``. The last cue of a
    stem uses a closed end so a word ending exactly at the stem's final cue end is assigned. Words
    whose midpoint matches no cue of their stem are counted in ``unassigned_word_count``, never
    dropped and never reassigned to another stem or by text equality.

    ``boundary_conflict`` is true when a word starts strictly before its cue start or ends strictly
    after its cue end. ``text_agreement`` compares the cue text with the joined word text after
    :func:`normalize_lyric_text`; it reports a mismatch and never repairs text.
    """
    if not isinstance(created_at_ms, int) or isinstance(created_at_ms, bool):
        raise ValueError("created_at_ms must be an integer number of milliseconds.")

    bundles: Dict[str, Dict[str, Any]] = {}
    for stem_id, value in (stem_words_by_id or {}).items():
        key = str(stem_id or "").strip()
        if not key:
            raise ValueError("Every stem word payload needs a stem id.")
        if key in bundles:
            raise ValueError(f"Duplicate stem word payload: {key}")
        bundles[key] = _stem_bundle(value)

    normalized_cues: List[Dict[str, Any]] = []
    previous_end: Optional[int] = None
    previous_start: Optional[int] = None
    for position, cue in enumerate(cues or []):
        if not isinstance(cue, dict):
            raise ValueError("Every approved cue must be an object.")
        stem_id = str(cue.get("stem_id") or "").strip()
        if not stem_id:
            raise ValueError(f"Cue {position + 1} has no stem id.")
        if stem_id not in bundles:
            raise ValueError(f"Cue {position + 1} names stem '{stem_id}' with no word payload.")
        start_us = _cue_start_us(cue)
        end_us = _cue_end_us(cue)
        if start_us < 0:
            raise ValueError(f"Cue {position + 1} starts before 0 ({start_us} us).")
        if end_us <= start_us:
            raise ValueError(f"Cue {position + 1} does not have a positive duration ({start_us}..{end_us} us).")
        if previous_start is not None and start_us < previous_start:
            raise ValueError("Approved cues must be in increasing start order.")
        if previous_end is not None and start_us < previous_end:
            raise ValueError(
                f"Cue {position + 1} overlaps the previous cue ({start_us} us < {previous_end} us)."
            )
        previous_start = start_us
        previous_end = end_us
        normalized_cues.append({
            "position": position,
            "source_cue_id": source_cue_id(position),
            "index": position + 1,
            "start_us": start_us,
            "end_us": end_us,
            "text": str(cue.get("text") or "").strip(),
            "stem_id": stem_id,
        })
    if not normalized_cues:
        raise ValueError("An approval needs at least one cue.")

    cues_by_stem: Dict[str, List[Dict[str, Any]]] = {}
    for cue in normalized_cues:
        cues_by_stem.setdefault(cue["stem_id"], []).append(cue)

    assigned: Dict[int, List[Dict[str, Any]]] = {cue["position"]: [] for cue in normalized_cues}
    unassigned_word_count = 0
    for stem_id in sorted(bundles):
        stems_cues = cues_by_stem.get(stem_id, [])
        last_cue = stems_cues[-1] if stems_cues else None
        for word in bundles[stem_id]["words"]:
            midpoint = (word["start_us"] + word["end_us"]) // 2
            target: Optional[Dict[str, Any]] = None
            for cue in stems_cues:
                if cue["start_us"] <= midpoint < cue["end_us"]:
                    target = cue
                    break
                if cue is last_cue and cue["start_us"] <= midpoint <= cue["end_us"]:
                    target = cue
                    break
            if target is None:
                unassigned_word_count += 1
                continue
            assigned[target["position"]].append(word)

    snapshot_cues: List[Dict[str, Any]] = []
    for cue in normalized_cues:
        words = sorted(assigned[cue["position"]], key=lambda item: (item["start_us"], item["end_us"]))
        word_entries: List[Dict[str, Any]] = []
        for ordinal, word in enumerate(words, start=1):
            word_entries.append({
                "source_word_id": source_word_id(cue["source_cue_id"], ordinal),
                "start_us": word["start_us"],
                "end_us": word["end_us"],
                "text": word["text"],
            })
        boundary_conflict = any(
            word["start_us"] < cue["start_us"] or word["end_us"] > cue["end_us"] for word in word_entries
        )
        joined = " ".join(word["text"] for word in word_entries)
        text_agreement = normalize_lyric_text(cue["text"]) == normalize_lyric_text(joined)
        words_status = _cue_words_status(word_entries, boundary_conflict, text_agreement)
        snapshot_cues.append({
            "source_cue_id": cue["source_cue_id"],
            "index": cue["index"],
            "start_us": cue["start_us"],
            "end_us": cue["end_us"],
            "text": cue["text"],
            "stem_id": cue["stem_id"],
            "words_status": words_status,
            "words_sha256": _words_sha256(word_entries),
            "text_agreement": bool(text_agreement),
            "boundary_conflict": bool(boundary_conflict),
            "words": word_entries,
        })

    stem_word_files = [
        {
            "stem_id": stem_id,
            "words_path_basename": bundles[stem_id]["words_path_basename"],
            "words_file_sha256": bundles[stem_id]["words_file_sha256"],
            "word_count": bundles[stem_id]["word_count"],
        }
        for stem_id in sorted(bundles)
    ]
    return {
        "schema_version": SCHEMA_VERSION,
        APPROVED_SRT_HASH_FIELD: str(srt_hash or ""),
        "created_at_ms": int(created_at_ms),
        "cues": snapshot_cues,
        "stem_word_files": stem_word_files,
        "unassigned_word_count": unassigned_word_count,
    }


def approved_word_snapshot_sha256(snapshot: Dict[str, Any]) -> str:
    """Hash the snapshot content, excluding any embedded hash field."""
    payload = dict(snapshot)
    for field in WORD_SNAPSHOT_HASH_FIELDS:
        payload.pop(field, None)
    return sha256_canonical(payload)


# ----------------------------------------------------------------------------------------------------------------------
# Source validation
# ----------------------------------------------------------------------------------------------------------------------

def _cue_int(cue: Dict[str, Any], key: str, label: str) -> int:
    value = cue.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ScenePlanError(
            "WORDS_INCONSISTENT",
            f"{label} has a non-integer {key}: {value!r}.",
            cue=label,
            field=key,
        )
    return value


def validate_cue_sequence(cues: List[Dict[str, Any]], duration_us: Optional[int] = None) -> None:
    """Reject unsorted, non-positive, overlapping or out-of-audio cues.

    The overlap rule is strict: any positive overlap (``next.start_us < previous.end_us``) is
    rejected, including sub-millisecond overlap. Nothing is clamped, sorted or repaired.
    """
    previous_start: Optional[int] = None
    previous_end: Optional[int] = None
    previous_index: Optional[int] = None
    for position, cue in enumerate(cues or []):
        label = f"Cue {position + 1}"
        if not isinstance(cue, dict):
            raise ScenePlanError("SOURCE_CHANGED", f"{label} is not an object.", field="cues")
        start_us = cue.get("start_us")
        end_us = cue.get("end_us")
        if isinstance(start_us, bool) or not isinstance(start_us, int) or isinstance(end_us, bool) or not isinstance(end_us, int):
            raise ScenePlanError(
                "SOURCE_CHANGED",
                f"{label} has non-integer source times.",
                field="cue_times",
                cue=position + 1,
            )
        if end_us <= start_us:
            raise ScenePlanError(
                "SOURCE_CHANGED",
                f"{label} does not have a positive duration ({us_to_display_seconds(start_us)}s to "
                f"{us_to_display_seconds(end_us)}s).",
                field="cue_duration_invalid",
                cue=position + 1,
                start_us=start_us,
                end_us=end_us,
            )
        if previous_start is not None and start_us < previous_start:
            raise ScenePlanError(
                "SOURCE_CHANGED",
                f"{label} starts before cue {previous_index} ({us_to_display_seconds(start_us)}s < "
                f"{us_to_display_seconds(previous_start)}s); the approved cues are not sorted.",
                field="cues_unsorted",
                cue=position + 1,
                previous_cue=previous_index,
            )
        if previous_end is not None and start_us < previous_end:
            raise ScenePlanError(
                "CUE_OVERLAP",
                f"{label} starts at {us_to_display_seconds(start_us)}s, before cue {previous_index} ends at "
                f"{us_to_display_seconds(previous_end)}s ({previous_end - start_us} us of overlap). "
                "Any positive source-cue overlap is rejected.",
                cue=position + 1,
                previous_cue=previous_index,
                start_us=start_us,
                previous_end_us=previous_end,
                overlap_us=previous_end - start_us,
            )
        if duration_us is not None and (start_us < 0 or end_us > int(duration_us)):
            raise ScenePlanError(
                "CUE_BEYOND_AUDIO",
                f"{label} spans {us_to_display_seconds(start_us)}s to {us_to_display_seconds(end_us)}s, outside the "
                f"main audio duration of {us_to_display_seconds(duration_us)}s.",
                cue=position + 1,
                start_us=start_us,
                end_us=end_us,
                duration_us=int(duration_us),
            )
        previous_start = start_us
        previous_end = end_us
        previous_index = position + 1


def _cue_for_midpoint(stem_cues: List[Dict[str, Any]], midpoint: int) -> Optional[Dict[str, Any]]:
    last = stem_cues[-1] if stem_cues else None
    for cue in stem_cues:
        if cue["start_us"] <= midpoint < cue["end_us"]:
            return cue
        if cue is last and cue["start_us"] <= midpoint <= cue["end_us"]:
            return cue
    return None


def validate_approved_word_snapshot(snapshot: Dict[str, Any], duration_us: Optional[int] = None) -> None:
    """Validate snapshot structure, hashes, flags and cue/word accountability.

    A failure raises :class:`ScenePlanError`; there is no repair path. Every recorded word must be
    assigned to the one cue of its own stem that contains its midpoint, or counted as unassigned.
    """
    if not isinstance(snapshot, dict):
        raise ScenePlanError("APPROVAL_SNAPSHOT_MISSING", "The approved word snapshot is not an object.")
    if snapshot.get("schema_version") != SCHEMA_VERSION:
        raise ScenePlanError(
            "APPROVAL_SNAPSHOT_MISSING",
            "The approved word snapshot uses an unsupported schema version; re-approve the timing.",
            schema_version=snapshot.get("schema_version"),
        )
    if not isinstance(snapshot.get("approval_srt_hash"), str) or not snapshot.get("approval_srt_hash"):
        raise ScenePlanError("WORDS_INCONSISTENT", "The approved word snapshot has no approved SRT hash.")
    created_at_ms = snapshot.get("created_at_ms")
    if isinstance(created_at_ms, bool) or not isinstance(created_at_ms, int):
        raise ScenePlanError("WORDS_INCONSISTENT", "The approved word snapshot has no integer created_at_ms.")

    raw_cues = snapshot.get("cues")
    if not isinstance(raw_cues, list) or not raw_cues:
        raise ScenePlanError("WORDS_INCONSISTENT", "The approved word snapshot has no cues.")
    validate_cue_sequence(raw_cues, duration_us)

    stem_word_files = snapshot.get("stem_word_files")
    if not isinstance(stem_word_files, list):
        raise ScenePlanError("WORDS_INCONSISTENT", "The approved word snapshot has no stem_word_files list.")
    stems: Dict[str, Dict[str, Any]] = {}
    for entry in stem_word_files:
        if not isinstance(entry, dict):
            raise ScenePlanError("WORDS_INCONSISTENT", "A stem_word_files entry is not an object.")
        stem_id = str(entry.get("stem_id") or "").strip()
        if not stem_id or stem_id in stems:
            raise ScenePlanError("WORDS_INCONSISTENT", "A stem_word_files entry has an empty or duplicate stem id.")
        word_count = entry.get("word_count")
        if isinstance(word_count, bool) or not isinstance(word_count, int) or word_count < 0:
            raise ScenePlanError(
                "WORDS_INCONSISTENT",
                f"Stem '{stem_id}' has a non-integer word_count.",
                stem_id=stem_id,
            )
        file_hash = entry.get("words_file_sha256")
        if file_hash is not None and not isinstance(file_hash, str):
            raise ScenePlanError(
                "WORDS_INCONSISTENT",
                f"Stem '{stem_id}' has a non-string words_file_sha256.",
                stem_id=stem_id,
            )
        stems[stem_id] = entry

    cues_by_stem: Dict[str, List[Dict[str, Any]]] = {}
    for cue in raw_cues:
        cues_by_stem.setdefault(str(cue.get("stem_id") or ""), []).append(cue)

    seen_word_ids: Dict[str, int] = {}
    assigned_count = 0
    for position, cue in enumerate(raw_cues):
        label = f"Cue {position + 1}"
        expected_cue_id = source_cue_id(position)
        if cue.get("source_cue_id") != expected_cue_id:
            raise ScenePlanError(
                "WORDS_INCONSISTENT",
                f"{label} has source_cue_id {cue.get('source_cue_id')!r}; expected {expected_cue_id!r}.",
                cue=position + 1,
            )
        if cue.get("index") != position + 1:
            raise ScenePlanError(
                "WORDS_INCONSISTENT",
                f"{label} has index {cue.get('index')!r}; expected {position + 1}.",
                cue=position + 1,
            )
        stem_id = str(cue.get("stem_id") or "")
        if stem_id not in stems:
            raise ScenePlanError(
                "WORDS_INCONSISTENT",
                f"{label} names stem '{stem_id}' that is not in stem_word_files.",
                cue=position + 1,
                stem_id=stem_id,
            )
        if not isinstance(cue.get("text"), str):
            raise ScenePlanError("WORDS_INCONSISTENT", f"{label} has no text.", cue=position + 1)
        start_us = _cue_int(cue, "start_us", label)
        end_us = _cue_int(cue, "end_us", label)

        raw_words = cue.get("words")
        if not isinstance(raw_words, list):
            raise ScenePlanError("WORDS_INCONSISTENT", f"{label} has no words list.", cue=position + 1)
        previous_word_start: Optional[int] = None
        word_entries: List[Dict[str, Any]] = []
        for ordinal, word in enumerate(raw_words, start=1):
            if not isinstance(word, dict):
                raise ScenePlanError("WORDS_INCONSISTENT", f"{label} has a word that is not an object.", cue=position + 1)
            word_id = str(word.get("source_word_id") or "")
            expected_word_id = source_word_id(expected_cue_id, ordinal)
            if word_id != expected_word_id:
                raise ScenePlanError(
                    "WORDS_INCONSISTENT",
                    f"{label} word {ordinal} has source_word_id {word_id!r}; expected {expected_word_id!r}.",
                    cue=position + 1,
                    word=ordinal,
                )
            if word_id in seen_word_ids:
                raise ScenePlanError(
                    "WORDS_INCONSISTENT",
                    f"Duplicate source_word_id {word_id!r}.",
                    cue=position + 1,
                    word=ordinal,
                )
            seen_word_ids[word_id] = position + 1
            word_start = _cue_int(word, "start_us", f"{label} word {ordinal}")
            word_end = _cue_int(word, "end_us", f"{label} word {ordinal}")
            if word_end < word_start:
                raise ScenePlanError(
                    "WORDS_INCONSISTENT",
                    f"{label} word {ordinal} ends before it starts ({word_start}..{word_end} us).",
                    cue=position + 1,
                    word=ordinal,
                )
            if duration_us is not None and (word_start < 0 or word_end > int(duration_us)):
                raise ScenePlanError(
                    "WORD_BEYOND_AUDIO",
                    f"{label} word {ordinal} spans {us_to_display_seconds(word_start)}s to "
                    f"{us_to_display_seconds(word_end)}s, outside the main audio duration of "
                    f"{us_to_display_seconds(duration_us)}s.",
                    cue=position + 1,
                    word=ordinal,
                    start_us=word_start,
                    end_us=word_end,
                    duration_us=int(duration_us),
                )
            if previous_word_start is not None and word_start < previous_word_start:
                raise ScenePlanError(
                    "WORDS_INCONSISTENT",
                    f"{label} words are not in order at word {ordinal}.",
                    cue=position + 1,
                    word=ordinal,
                )
            if not isinstance(word.get("text"), str):
                raise ScenePlanError(
                    "WORDS_INCONSISTENT",
                    f"{label} word {ordinal} has no text.",
                    cue=position + 1,
                    word=ordinal,
                )
            previous_word_start = word_start
            word_entries.append({
                "source_word_id": word_id,
                "start_us": word_start,
                "end_us": word_end,
                "text": word["text"],
            })
            expected_cue = _cue_for_midpoint(cues_by_stem.get(stem_id, []), (word_start + word_end) // 2)
            if not expected_cue or expected_cue.get("source_cue_id") != expected_cue_id:
                raise ScenePlanError(
                    "WORDS_INCONSISTENT",
                    f"{label} word {ordinal} ({word_id}) is not assigned to the cue that contains its midpoint.",
                    cue=position + 1,
                    word=ordinal,
                )
        assigned_count += len(word_entries)

        if cue.get("words_sha256") != _words_sha256(word_entries):
            raise ScenePlanError(
                "WORDS_INCONSISTENT",
                f"{label} words_sha256 does not match its word list.",
                cue=position + 1,
            )
        boundary_conflict = any(
            word["start_us"] < start_us or word["end_us"] > end_us for word in word_entries
        )
        if bool(cue.get("boundary_conflict")) is not bool(boundary_conflict):
            raise ScenePlanError(
                "WORDS_INCONSISTENT",
                f"{label} boundary_conflict does not match its word list.",
                cue=position + 1,
            )
        joined = " ".join(word["text"] for word in word_entries)
        text_agreement = normalize_lyric_text(cue.get("text")) == normalize_lyric_text(joined)
        if bool(cue.get("text_agreement")) is not bool(text_agreement):
            raise ScenePlanError(
                "WORDS_INCONSISTENT",
                f"{label} text_agreement does not match its text and word list.",
                cue=position + 1,
            )
        expected_status = _cue_words_status(word_entries, boundary_conflict, text_agreement)
        if cue.get("words_status") != expected_status:
            raise ScenePlanError(
                "WORDS_INCONSISTENT",
                f"{label} words_status is {cue.get('words_status')!r}; expected {expected_status!r}.",
                cue=position + 1,
            )

    unassigned = snapshot.get("unassigned_word_count")
    if isinstance(unassigned, bool) or not isinstance(unassigned, int) or unassigned < 0:
        raise ScenePlanError("WORDS_INCONSISTENT", "unassigned_word_count must be a non-negative integer.")
    total_words = sum(int(entry["word_count"]) for entry in stems.values())
    if assigned_count + unassigned != total_words:
        raise ScenePlanError(
            "WORDS_INCONSISTENT",
            f"{assigned_count} assigned words plus {unassigned} unassigned do not account for the "
            f"{total_words} recorded words.",
            assigned_word_count=assigned_count,
            unassigned_word_count=unassigned,
            total_word_count=total_words,
        )


# ----------------------------------------------------------------------------------------------------------------------
# Planner source snapshot
# ----------------------------------------------------------------------------------------------------------------------

def _approval_duration_seconds(approval: Dict[str, Any]) -> Optional[float]:
    """The mix duration recorded at approval time, or ``None`` when the approval predates it.

    Carried into the snapshot so a reader can prove the timing belongs to *other* audio (a duration mismatch)
    without ever treating a duration match as proof of the bytes.
    """
    value = approval.get("main_audio_duration_seconds") if isinstance(approval, dict) else None
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number) or number <= 0:
        return None
    return round(number, 4)


def build_source_snapshot(
    approval: Dict[str, Any],
    word_snapshot: Dict[str, Any],
    audio: Dict[str, Any],
) -> Dict[str, Any]:
    """Assemble the planner ``SourceSnapshot`` (Architecture §5.2) from verified parts.

    The caller is responsible for having validated every hash and the word accountability first;
    the ``validation`` flags are therefore true by construction on a successful build.
    """
    stem_sources: List[Dict[str, Any]] = []
    labels: Dict[str, str] = {}
    for entry in approval.get("stem_sources") or []:
        if not isinstance(entry, dict):
            continue
        stem_id = str(entry.get("stem_id") or "")
        stem_sources.append({
            "stem_id": stem_id,
            "label": str(entry.get("label") or ""),
            "role": str(entry.get("role") or ""),
            "audio_source_hash": str(entry.get("audio_source_hash") or ""),
            "words_file_sha256": entry.get("words_file_sha256") if entry.get("words_file_sha256") else None,
            "cue_ids": [str(cue_id) for cue_id in entry.get("cue_ids") or []],
        })
        labels[stem_id] = str(entry.get("label") or "")
    stem_sources.sort(key=lambda item: item["stem_id"])

    cues: List[Dict[str, Any]] = []
    for cue in word_snapshot.get("cues") or []:
        entry = dict(cue)
        entry["stem_label"] = labels.get(str(cue.get("stem_id") or ""), "")
        cues.append(entry)

    duration_us = audio.get("duration_us")
    if isinstance(duration_us, bool) or not isinstance(duration_us, int):
        raise ValueError("audio.duration_us must be an integer number of microseconds.")
    return {
        "schema_version": SCHEMA_VERSION,
        "approval": {
            "revision": str(approval.get("approval_revision") or ""),
            "approved_at_ms": int(approval.get("approved_at_ms") or 0),
            "srt_hash": str(approval.get("srt_hash") or ""),
            "cue_count": int(approval.get("cue_count") or 0),
            "default_stem_id": str(approval.get("default_stem_id")) if approval.get("default_stem_id") else None,
            "line_sources": _ordered_line_sources(approval.get("line_sources")),
            "stem_sources": stem_sources,
            "word_snapshot_sha256": str(approval.get("word_snapshot_sha256") or ""),
            # Provenance recorded at approval time ("" / None on approvals written before it existed). Carried
            # here so a consumer can tell whether this approval still describes the current mix; the audio
            # block below is hashed at load time and can never prove that. Neither field is in
            # ``source_snapshot_hash``: that hash is cue/audio content identity, and including provenance
            # would change the identity of an otherwise unchanged plan.
            "main_audio_sha256": str(approval.get("main_audio_sha256") or ""),
            "main_audio_duration_seconds": _approval_duration_seconds(approval),
        },
        "audio": {
            "content_sha256": str(audio.get("content_sha256") or ""),
            "duration_us": duration_us,
            "sample_rate": audio.get("sample_rate"),
        },
        "cues": cues,
        "validation": {
            "cues_sorted": True,
            "cues_within_audio": True,
            "cues_non_overlapping": True,
            "word_payloads_consistent": True,
        },
    }


def source_snapshot_hash(snapshot: Dict[str, Any]) -> str:
    """Hash only content identity: approval identity, audio content/duration, cues and words.

    Display-only fields (audio path/name, stem labels, roles, validation flags) are excluded so
    renaming a file or label does not make an otherwise unchanged plan stale.
    """
    approval = snapshot.get("approval") if isinstance(snapshot.get("approval"), dict) else {}
    audio = snapshot.get("audio") if isinstance(snapshot.get("audio"), dict) else {}
    cues: List[Dict[str, Any]] = []
    for cue in snapshot.get("cues") or []:
        cues.append({key: value for key, value in cue.items() if key != "stem_label"})
    payload = {
        "schema_version": SCHEMA_VERSION,
        "approval": {
            "revision": str(approval.get("revision") or ""),
            "srt_hash": str(approval.get("srt_hash") or ""),
            "cue_count": int(approval.get("cue_count") or 0),
            "default_stem_id": str(approval.get("default_stem_id")) if approval.get("default_stem_id") else None,
            "line_sources": _ordered_line_sources(approval.get("line_sources")),
            "word_snapshot_sha256": str(approval.get("word_snapshot_sha256") or ""),
        },
        "audio": {
            "content_sha256": str(audio.get("content_sha256") or ""),
            "duration_us": int(audio.get("duration_us") or 0),
        },
        "cues": cues,
        "validation": dict(snapshot.get("validation") or {}),
    }
    return sha256_canonical(payload)
