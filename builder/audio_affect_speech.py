"""Vocal mode evidence: measured singing vs. speaking per scene, from the SMAD provider.

This is the speech-vs-singing slice of the Audio Affect family. It answers one narrow, measured question
per timeline scene: **is the voice in this section sung or spoken, and how sure is that** — so the Story
Scene Plan's ``story_slice`` (what happens) and its ``performance`` choice can start from measurement
instead of a default guess.

What this module deliberately does not do
-----------------------------------------
* It never touches the original audio. The authoritative full mix is read, decoded to 16 kHz mono float
  PCM in memory and never rewritten, moved or replaced.
* It never invents a lyric, a timing or a mode. Approved Timing Stems cues are the only lyric authority
  and are read through the existing read-only alignment; missing approval means no lyric evidence.
* It never forces a performance choice. A scene whose evidence is mixed, uncertain, too short for one
  4 s window, or in conflict with the approved lyrics gets an empty hint, not a guess.
* It never writes the session, the story layer, an SRT, a scene view or a rendered prompt. Analysis
  writes only under ``<project>/project_audio/affect/vocal_mode/**``.

Storage
-------
``<project>/project_audio/affect/vocal_mode/records/<analysis-id>.json``
    Immutable, content-addressed records (newest 20 per main-audio identity kept).
``<project>/project_audio/affect/vocal_mode/current.json``
    A pointer only: ``{"analysis_id": "speech_..."}``.

The record identity covers the main-audio SHA-256, the exact decode, the validated provider descriptor
(manifest/artifacts/taxonomy/code revision) and the decision settings, so a threshold or adapter change
produces a new id instead of reusing a stale cache entry.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from . import audio_affect as aa
from .audio_affect_providers import contract as provider_contract
from .audio_affect_providers import smad

SPEECH_SCHEMA_VERSION = 1
SPEECH_ANALYSIS_VERSION = "vocal-mode-1"
VOCAL_MODE_DIR_NAME = "vocal_mode"
RECORDS_DIR_NAME = "records"
CURRENT_NAME = "current.json"
MAX_RECORDS_PER_SOURCE = 20

#: Decision thresholds. They are part of the record identity, so changing one invalidates the cache
#: rather than silently reinterpreting an old analysis.
MIN_SCENE_COVERAGE = 0.60
DOMINANT_SHARE = 0.60
MIXED_MIN_SHARE = 0.20
LOW_CONFIDENCE_MEAN = 0.45

#: Modes a scene can carry. ``mixed`` and ``unknown`` exist so nothing is forced into a guess.
MODES = ("sung", "spoken", "instrumental", "mixed", "unknown")
PERFORMANCE_BY_MODE = {"sung": "singing", "spoken": "speaking", "instrumental": "instrumental"}

_ALLOWED_STATUSES = ("complete", "partial", "error")
_ANALYSIS_ID_RE = re.compile(r"^speech_[0-9a-f]{64}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

AudioAffectError = aa.AudioAffectError


# ----------------------------------------------------------------------------------------------------------------------
# Identity
# ----------------------------------------------------------------------------------------------------------------------

def decision_settings() -> Dict[str, Any]:
    """Identity-relevant decision settings layered over the provider's own settings."""
    return {
        "version": SPEECH_ANALYSIS_VERSION,
        "min_scene_coverage": MIN_SCENE_COVERAGE,
        "dominant_share": DOMINANT_SHARE,
        "mixed_min_share": MIXED_MIN_SHARE,
        "low_confidence_mean": LOW_CONFIDENCE_MEAN,
        "provider_settings": smad.voice_settings(),
    }


def vocal_mode_identity(
    main_audio_sha256: str,
    provider: Dict[str, Any],
    decode: Optional[Dict[str, Any]] = None,
    *,
    recovery_of: str = "",
    cue_digest: str = "",
) -> Dict[str, Any]:
    """The canonical identity of an analysis.

    ``recovery_of`` is set only when this attempt supersedes an earlier **partial** record for the same
    inputs. It is part of the identity so the superseding record gets its own id and the partial record stays
    on disk; an empty value adds no key, so ordinary ids are unchanged.
    """
    identity: Dict[str, Any] = {
        "kind": "vocal_mode",
        "schema_version": SPEECH_SCHEMA_VERSION,
        "analysis_version": SPEECH_ANALYSIS_VERSION,
        "source": {"main_audio_sha256": str(main_audio_sha256)},
        "decode": dict(decode or aa.default_audio_input_identity()),
        "provider": dict(provider),
        "settings": decision_settings(),
    }
    if str(recovery_of or "").strip():
        identity["recovery_of"] = str(recovery_of)
    if cue_digest:
        identity["padded_cue_digest"] = str(cue_digest)
    return identity


def vocal_mode_analysis_id(
    main_audio_sha256: str,
    provider: Dict[str, Any],
    decode: Optional[Dict[str, Any]] = None,
    *,
    recovery_of: str = "",
    cue_digest: str = "",
) -> str:
    return "speech_" + aa._sha256_canonical(
        vocal_mode_identity(main_audio_sha256, provider, decode, recovery_of=recovery_of, cue_digest=cue_digest)
    )


# ----------------------------------------------------------------------------------------------------------------------
# Store
# ----------------------------------------------------------------------------------------------------------------------

def vocal_mode_folder(project_folder: Any, *, create: bool = False) -> str:
    """``<project>/project_audio/affect/vocal_mode``, contained and created only on request.

    Creating it requires the saved Builder session, exactly like the Audio Affect folder, so an arbitrary
    existing directory can never receive writes.
    """
    base = aa.affect_folder(project_folder, create=create)
    path = os.path.realpath(os.path.join(base, VOCAL_MODE_DIR_NAME))
    try:
        contained = os.path.commonpath([base, path]) == base
    except ValueError:
        contained = False
    if not contained:
        raise AudioAffectError("PROJECT_UNSAFE", "The vocal mode path escaped the Audio Affect folder.")
    if create:
        os.makedirs(path, exist_ok=True)
    return path


def record_path(project_folder: Any, analysis_id: str, *, create: bool = False) -> str:
    identifier = str(analysis_id or "")
    if not _ANALYSIS_ID_RE.match(identifier):
        raise AudioAffectError("INVALID_ANALYSIS_ID", "The vocal mode analysis id is malformed.")
    parts = [VOCAL_MODE_DIR_NAME, RECORDS_DIR_NAME]
    base = aa.affect_folder(project_folder, create=create)
    path = os.path.realpath(os.path.join(base, *parts))
    try:
        contained = os.path.commonpath([base, path]) == base
    except ValueError:
        contained = False
    if not contained:
        raise AudioAffectError("PROJECT_UNSAFE", "The vocal mode record path escaped the Audio Affect folder.")
    if create:
        os.makedirs(path, exist_ok=True)
    return os.path.join(path, identifier + ".json")


def _current_path(project_folder: Any) -> str:
    return os.path.join(vocal_mode_folder(project_folder), CURRENT_NAME)


def load_current(project_folder: Any) -> Dict[str, Any]:
    """The pointer record only. A malformed or missing file is an empty pointer, never a crash."""
    path = _current_path(project_folder)
    data = aa._read_json_file(path, {})
    if not isinstance(data, dict):
        return {"analysis_id": ""}
    identifier = str(data.get("analysis_id") or "")
    return {"analysis_id": identifier if _ANALYSIS_ID_RE.match(identifier) else ""}


def save_current(project_folder: Any, analysis_id: str) -> Dict[str, Any]:
    """Point at an analysis that exists in this project. Never invents an id."""
    identifier = str(analysis_id or "")
    if not _ANALYSIS_ID_RE.match(identifier):
        raise AudioAffectError("INVALID_ANALYSIS_ID", "The vocal mode analysis id is malformed.")
    path = record_path(project_folder, identifier)
    if not os.path.isfile(path):
        raise AudioAffectError("ANALYSIS_NOT_FOUND", "That vocal mode analysis does not exist in this project.")
    with aa.BUILDER_SAVE_LOCK:
        payload = {"analysis_id": identifier}
        aa._write_json(_current_path(project_folder), payload)
    return payload


def _validate_record(record: Any) -> Dict[str, Any]:
    if not isinstance(record, dict):
        raise AudioAffectError("INVALID_RECORD", "A vocal mode record must be a JSON object.")
    identifier = str(record.get("analysis_id") or "")
    if not _ANALYSIS_ID_RE.match(identifier):
        raise AudioAffectError("INVALID_ANALYSIS_ID", "The vocal mode record has an invalid analysis_id.")
    try:
        schema_version = int(record.get("schema_version") or 0)
    except (TypeError, ValueError):
        raise AudioAffectError("INVALID_RECORD", "The vocal mode record has a non-numeric schema_version.")
    if schema_version != SPEECH_SCHEMA_VERSION:
        raise AudioAffectError("INVALID_RECORD", "Unsupported vocal mode record schema_version.")
    if str(record.get("status") or "") not in _ALLOWED_STATUSES:
        raise AudioAffectError("INVALID_RECORD", "The vocal mode record has an unsupported status.")
    source = record.get("source")
    if not isinstance(source, dict) or not _SHA256_RE.match(str(source.get("main_audio_sha256") or "")):
        raise AudioAffectError("INVALID_RECORD", "The vocal mode record lacks the main audio hash.")
    if not isinstance(record.get("provider"), dict):
        raise AudioAffectError("INVALID_RECORD", "The vocal mode record lacks the provider identity.")
    if not isinstance(record.get("voice_windows"), list):
        raise AudioAffectError("INVALID_RECORD", "The vocal mode record must keep voice_windows as a list.")
    if not isinstance(record.get("warnings"), list) or not isinstance(record.get("errors"), list):
        raise AudioAffectError("INVALID_RECORD", "The vocal mode record must keep warnings/errors as lists.")
    return record


def _record_identity(record: Dict[str, Any]) -> Dict[str, Any]:
    source = record.get("source") if isinstance(record.get("source"), dict) else {}
    return {
        "kind": "vocal_mode",
        "main_audio_sha256": source.get("main_audio_sha256"),
        "decode": record.get("decode"),
        "provider": record.get("provider"),
        "settings": record.get("settings"),
        "padded_cue_digest": str(record.get("padded_cue_digest") or ""),
        "recovery_of": str(record.get("recovery_of") or ""),
    }


def _verify_analysis_id(record: Dict[str, Any]) -> None:
    source = record.get("source") if isinstance(record.get("source"), dict) else {}
    expected = vocal_mode_analysis_id(
        str(source.get("main_audio_sha256") or ""),
        record.get("provider") if isinstance(record.get("provider"), dict) else {},
        record.get("decode") if isinstance(record.get("decode"), dict) else None,
        recovery_of=str(record.get("recovery_of") or ""),
        cue_digest=str(record.get("padded_cue_digest") or ""),
    )
    if expected != record.get("analysis_id"):
        raise AudioAffectError(
            "INVALID_ANALYSIS_ID",
            "The vocal mode analysis_id is not the SHA-256 of its canonical identity.",
        )


def load_record(project_folder: Any, analysis_id: str) -> Optional[Dict[str, Any]]:
    try:
        path = record_path(project_folder, analysis_id)
    except AudioAffectError:
        return None
    data = aa._read_json_file(path, None)
    if data is None:
        return None
    try:
        return _validate_record(data)
    except AudioAffectError:
        return None


def list_records(project_folder: Any) -> List[Dict[str, Any]]:
    """Every readable vocal mode record, newest first by ``created_at`` then id."""
    folder = os.path.dirname(record_path(project_folder, "speech_" + "0" * 64))
    if not os.path.isdir(folder):
        return []
    records: List[Dict[str, Any]] = []
    for name in sorted(os.listdir(folder)):
        if not name.endswith(".json"):
            continue
        identifier = name[:-5]
        if not _ANALYSIS_ID_RE.match(identifier):
            continue
        record = load_record(project_folder, identifier)
        if record is not None:
            records.append(record)
    records.sort(key=lambda item: (str(item.get("created_at") or ""), str(item.get("analysis_id") or "")), reverse=True)
    return records


def _record_sort_key(project_folder: Any, record: Dict[str, Any]) -> Tuple[str, int, str]:
    """Chronological order for a record: its timestamp, then the file's own mtime, then its id.

    ``created_at`` has one-second resolution (it is shared with the Audio Affect record format), so several
    records written in the same second compare equal on it. The file's nanosecond mtime breaks that tie and
    makes "newest" true chronological order instead of an id-hash accident. The id is the final, stable
    tiebreaker so the order never depends on directory listing order.
    """
    try:
        mtime_ns = os.stat(record_path(project_folder, str(record.get("analysis_id") or ""))).st_mtime_ns
    except (OSError, AudioAffectError):
        mtime_ns = 0
    return (str(record.get("created_at") or ""), int(mtime_ns), str(record.get("analysis_id") or ""))


def _prune_records(project_folder: Any, *, preserve: Optional[Iterable[str]] = None) -> List[str]:
    """Keep the newest ``MAX_RECORDS_PER_SOURCE`` records per main-audio hash, and the current pointer.

    The current pointer is never deleted, even when it is older than the newest retained records, so a
    project that re-points ``current.json`` at an old analysis can hold one record more than the cap. Every
    other record beyond the cap is removed, oldest first.
    """
    protected = set(preserve or set())
    current = load_current(project_folder)
    if current.get("analysis_id"):
        protected.add(str(current["analysis_id"]))
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for record in list_records(project_folder):
        key = str((record.get("source") or {}).get("main_audio_sha256") or "")
        groups.setdefault(key, []).append(record)
    removed: List[str] = []
    for records in groups.values():
        records.sort(key=lambda item: _record_sort_key(project_folder, item), reverse=True)
        for index, record in enumerate(records):
            identifier = str(record.get("analysis_id") or "")
            if index < MAX_RECORDS_PER_SOURCE or identifier in protected:
                continue
            try:
                os.unlink(record_path(project_folder, identifier))
                removed.append(identifier)
            except OSError:
                continue
    return removed


def write_record(project_folder: Any, record: Dict[str, Any]) -> Dict[str, Any]:
    """Promote a record atomically, or return the identical existing one.

    An identical identity is a cache hit and is never rewritten; a different record with the same id is
    refused because promoted records are immutable.
    """
    aa.require_session(project_folder)
    _validate_record(record)
    final_path = record_path(project_folder, record["analysis_id"], create=True)
    with aa.BUILDER_SAVE_LOCK:
        if os.path.isfile(final_path):
            existing = load_record(project_folder, record["analysis_id"])
            if existing is None:
                raise AudioAffectError("ANALYSIS_CORRUPT", "The existing vocal mode record could not be read.")
            if aa._canonical_json(_record_identity(existing)) != aa._canonical_json(_record_identity(record)):
                raise AudioAffectError(
                    "IMMUTABLE_RECORD",
                    "A different record already exists for this vocal mode identity; records are immutable.",
                )
            return {"record": existing, "created": False}
        _verify_analysis_id(record)
        tmp_dir = os.path.join(vocal_mode_folder(project_folder, create=True), "tmp", record["analysis_id"])
        os.makedirs(tmp_dir, exist_ok=True)
        tmp_path = os.path.join(tmp_dir, "record.json")
        aa._write_json(tmp_path, record)
        os.makedirs(os.path.dirname(final_path), exist_ok=True)
        os.replace(tmp_path, final_path)
        try:
            os.rmdir(tmp_dir)
        except OSError:
            pass
        removed = _prune_records(project_folder, preserve={record["analysis_id"]})
        return {"record": record, "created": True, "pruned": removed}


def build_record(
    source: Dict[str, Any],
    *,
    voice_windows: Sequence[Dict[str, Any]],
    provider: Dict[str, Any],
    status: str = "complete",
    warnings: Optional[Sequence[str]] = None,
    errors: Optional[Sequence[str]] = None,
    created_at: Optional[str] = None,
    recovery_of: str = "",
    padded_cues: Optional[Sequence[Dict[str, Any]]] = None,
    cue_digest: str = "",
) -> Dict[str, Any]:
    """Build (but do not write) an immutable vocal mode record."""
    decode = dict(source.get("audio_input") or aa.default_audio_input_identity())
    return {
        "schema_version": SPEECH_SCHEMA_VERSION,
        "analysis_version": SPEECH_ANALYSIS_VERSION,
        "analysis_id": vocal_mode_analysis_id(source["content_sha256"], provider, decode,
                                              recovery_of=recovery_of, cue_digest=cue_digest),
        "recovery_of": str(recovery_of or ""),
        "created_at": created_at or aa._utc_now(),
        "status": status,
        "source": {
            "main_audio_path": source["path"],
            "main_audio_sha256": source["content_sha256"],
            "main_audio_duration_us": int(source["duration_us"]),
            "main_audio_sample_rate": source.get("sample_rate"),
        },
        "decode": decode,
        "provider": dict(provider),
        "settings": decision_settings(),
        "voice_windows": [dict(window) for window in voice_windows],
        "padded_cues": [dict(cue) for cue in (padded_cues or [])],
        "padded_cue_digest": cue_digest,
        "warnings": [str(item) for item in (warnings or [])],
        "errors": [str(item) for item in (errors or [])],
    }


# ----------------------------------------------------------------------------------------------------------------------
# Availability and analysis
# ----------------------------------------------------------------------------------------------------------------------

def provider_catalog() -> Dict[str, Any]:
    """The SMAD catalog row with its exact, actionable unavailability reason. Never raises."""
    return smad.catalog_entry()


def analyzer_available() -> Dict[str, Any]:
    """``{"available": bool, "reason": str}`` for the measuring provider."""
    entry = smad.availability()
    return {
        "available": bool(entry.get("available")),
        "reason": str(entry.get("reason") or ""),
        "code": str(entry.get("code") or ""),
        "artifacts_valid": bool(entry.get("artifacts_valid")),
        "runtime_ready": bool(entry.get("runtime_ready")),
        "execution_enabled": bool(entry.get("execution_enabled")),
    }


def _provider_descriptor() -> Dict[str, Any]:
    try:
        return smad.descriptor()
    except provider_contract.ProviderContractError as exc:
        raise AudioAffectError(exc.code, exc.message, **exc.details) from exc


def _guarded_runner(classifier, cue_ranges=None):
    """Wrap the classifier so a late provider failure becomes a stable ``AudioAffectError``."""

    def run(path: str, duration_us: int):
        try:
            if classifier is not None:
                return classifier(path, duration_us)
            return smad.run_voice_analysis(path, duration_us, cue_ranges=cue_ranges)
        except provider_contract.ProviderContractError as exc:
            raise AudioAffectError(exc.code, exc.message, **exc.details) from exc

    return run


def _short_cue_ranges(project, duration_us):
    """Current usable short intervals, deduplicated. Stale timing supplies no intervals."""
    timing = approved_cues(project)
    ranges = set()
    for cue in timing.get("cues") or []:
        start, end = cue.get("start_us"), cue.get("end_us")
        if isinstance(start, int) and isinstance(end, int) and 0 <= start < end <= duration_us and end - start < smad.WINDOW_US:
            ranges.add((start, end))
    return [{"start_us": start, "end_us": end} for start, end in sorted(ranges)]


def analyze(
    project_folder: Any,
    *,
    expected_main_audio_sha256: Optional[str] = None,
    classifier=None,
) -> Dict[str, Any]:
    """Analyse the authoritative full mix for per-window vocal mode and promote an immutable record.

    ``classifier`` is an injectable seam with the signature ``(source_path, duration_us) -> dict``
    returning ``{"voice_windows": [...], "warnings": [...], "errors": [...]}``. Production always uses the
    pinned SMAD runner; the default is never a stub. An unavailable provider is refused with its exact
    reason before any decode or model work.
    """
    project = aa.require_session(aa._project_folder(project_folder))
    source = aa.resolve_source(project, force_hash=True)
    expected = str(expected_main_audio_sha256 or "").strip().lower()
    if expected and expected != source["content_sha256"]:
        raise AudioAffectError(
            "SOURCE_CHANGED",
            "The main audio no longer matches the requested hash. Re-read state and try again.",
            expected=expected,
            actual=source["content_sha256"],
        )
    provider = _provider_descriptor()
    # The provider is re-validated inside the runner call, so it can turn unavailable between the descriptor
    # and the inference (a removed manifest, a broken runtime). Translate that into this app's stable error
    # instead of leaking a raw contract error to the route boundary.
    duration_us = int(source["duration_us"])
    if duration_us < smad.WINDOW_US:
        raise AudioAffectError(
            "AUDIO_TOO_SHORT",
            f"The main audio is shorter than one {smad.WINDOW_US // 1_000_000} s SMAD window, so no section can "
            "be classified. Nothing was recorded.",
        )
    # The existing two-argument test seam remains valid; production makes cue-specific predictions.
    cue_ranges = _short_cue_ranges(project, duration_us) if classifier is None else []
    cue_digest = aa._sha256_canonical(cue_ranges) if cue_ranges else ""
    runner = _guarded_runner(classifier, cue_ranges)
    result = runner(source["path"], duration_us)
    voice_windows = [dict(window) for window in (result or {}).get("voice_windows") or []]
    if not voice_windows:
        raise AudioAffectError(
            "PROVIDER_OUTPUT_INVALID",
            "The vocal mode analysis produced no windows. Nothing was recorded.",
            provider_id=smad.PROVIDER_ID,
        )
    # The source is rechecked after inference: a rewrite in between means the windows describe other bytes.
    rechecked = aa.resolve_source(project, force_hash=True)
    if rechecked["content_sha256"] != source["content_sha256"]:
        raise AudioAffectError(
            "SOURCE_CHANGED",
            "The main audio changed while it was being analysed. Nothing was recorded; run analyze again.",
            expected=source["content_sha256"],
            actual=rechecked["content_sha256"],
        )
    if classifier is None and _short_cue_ranges(project, duration_us) != cue_ranges:
        raise AudioAffectError("SOURCE_CHANGED", "Vocal cue timings changed during analysis; run it again.")
    uncovered = [window for window in voice_windows if not _window_valid(window)]
    valid_count = len(voice_windows) - len(uncovered)
    if valid_count <= 0:
        # A wholly failed run must never be promoted: its identity is content-addressed, so a promoted record
        # would be an immutable cache hit for ever and the next (working) run could never take its place.
        # Nothing is written and any existing record is left exactly as it was.
        raise AudioAffectError(
            "PROVIDER_OUTPUT_INVALID",
            f"Every one of the {len(voice_windows)} windows failed to classify, so nothing was recorded. "
            "The provider may be misconfigured or the audio unreadable; an earlier analysis (if any) is kept. "
            "Run analyze again once it is fixed.",
            window_count=len(voice_windows),
            uncovered_window_count=len(uncovered),
        )
    padded_cues = (result or {}).get("padded_cues") or []
    failed_cues = [cue for cue in padded_cues if not _window_valid(cue)]
    status = "partial" if uncovered or failed_cues else "complete"
    warnings = [str(item) for item in (result or {}).get("warnings") or []]
    if uncovered:
        warnings.append(
            f"{len(uncovered)} of {len(voice_windows)} windows had no full 4 s of audio or no prediction; "
            "they carry no label and are excluded from scene shares."
        )
    if failed_cues:
        warnings.append(f"{len(failed_cues)} padded vocal cue(s) could not be classified.")
    # A partial record is recoverable: a later attempt that measures more windows supersedes it. The
    # superseding record gets its own id (``recovery_of``), so the partial one is kept for inspection and
    # nothing is deleted to make room.
    superseded = ""
    base = load_record(project, vocal_mode_analysis_id(source["content_sha256"], provider,
                                                       source.get("audio_input"), recovery_of="", cue_digest=cue_digest))
    if base is not None and str(base.get("status") or "") == "partial":
        base_valid = len([window for window in base.get("voice_windows") or [] if _window_valid(window)])
        base_total_valid = base_valid + len([cue for cue in base.get("padded_cues") or [] if _window_valid(cue)])
        if valid_count + len(padded_cues) - len(failed_cues) > base_total_valid:
            superseded = str(base.get("analysis_id") or "")
        else:
            # Not better than what is already stored: keep the stored partial and report the cache hit.
            return {
                "record": base,
                "created": False,
                "provider": provider,
                "window_count": len(base.get("voice_windows") or []),
                "uncovered_window_count": len(base.get("voice_windows") or []) - base_valid,
                "recovered_from": "",
                "reason": (
                    f"The stored analysis already measured {base_valid} of {len(base.get('voice_windows') or [])} "
                    f"windows; this attempt measured {valid_count}. The stored record is kept."
                ),
                "pruned": [],
            }
    record = build_record(
        source,
        voice_windows=voice_windows,
        provider=provider,
        status=status,
        warnings=warnings,
        errors=[str(item) for item in (result or {}).get("errors") or []],
        recovery_of=superseded,
        padded_cues=padded_cues,
        cue_digest=cue_digest,
    )
    written = write_record(project, record)
    save_current(project, record["analysis_id"])
    return {
        "record": written["record"],
        "created": bool(written.get("created")),
        "provider": provider,
        "window_count": len(voice_windows),
        "uncovered_window_count": len(uncovered),
        "recovered_from": superseded,
        "pruned": written.get("pruned") or [],
    }


# ----------------------------------------------------------------------------------------------------------------------
# Scene aggregation
# ----------------------------------------------------------------------------------------------------------------------

def _window_valid(window: Dict[str, Any]) -> bool:
    voice = window.get("voice") if isinstance(window.get("voice"), dict) else {}
    return voice.get("valid") is True and str(voice.get("mode") or "") in smad.MODES


def _window_bounds(window: Dict[str, Any]) -> Tuple[int, int]:
    try:
        start = int(window.get("support_start_us", window.get("start_us")))
        end = int(window.get("support_end_us", window.get("end_us")))
    except (TypeError, ValueError):
        return (0, 0)
    return (start, end)


def _overlap(start_a: int, end_a: int, start_b: int, end_b: int) -> int:
    return max(0, min(end_a, end_b) - max(start_a, start_b))


def _union_covered_us(intervals: Sequence[Tuple[int, int]]) -> int:
    """Total real audio covered once, so overlapping windows never inflate coverage."""
    ordered = sorted((start, end) for start, end in intervals if end > start)
    total = 0
    current_start: Optional[int] = None
    current_end = 0
    for start, end in ordered:
        if current_start is None:
            current_start, current_end = start, end
            continue
        if start > current_end:
            total += current_end - current_start
            current_start, current_end = start, end
        else:
            current_end = max(current_end, end)
    if current_start is not None:
        total += current_end - current_start
    return total


def _group_probability(voice: Dict[str, Any], mode: str) -> float:
    probabilities = voice.get("probabilities") if isinstance(voice.get("probabilities"), dict) else {}
    total = 0.0
    for label, value in probabilities.items():
        if smad.LABEL_MODES.get(str(label)) != mode:
            continue
        try:
            total += float(value)
        except (TypeError, ValueError):
            continue
    return total


def decide_mode(shares: Dict[str, float], mean_confidence: float) -> Dict[str, Any]:
    """Turn time-weighted mode shares into one mode plus an explicit status.

    Returns ``mode: "unknown"`` whenever the evidence does not support a single mode — no coverage, a
    near-tie, or two real modes present at once. Nothing is rounded towards a guess.
    """
    if not shares:
        return {"mode": "unknown", "status": "insufficient_coverage", "reason": "No labelled window overlaps this section."}
    ordered = sorted(shares.items(), key=lambda item: (-item[1], item[0]))
    top_mode, top_share = ordered[0]
    active = [mode for mode, share in ordered if share >= MIXED_MIN_SHARE]
    if len(active) >= 2 and top_share < DOMINANT_SHARE:
        return {
            "mode": "mixed",
            "status": "mixed",
            "reason": (
                "More than one voice mode is present across this section "
                f"({', '.join(f'{mode} {round(shares[mode] * 100)}%' for mode in active)}); "
                "the section is not one performance."
            ),
        }
    if top_share < DOMINANT_SHARE:
        return {
            "mode": "unknown",
            "status": "uncertain",
            "reason": (
                f"No mode owns at least {round(DOMINANT_SHARE * 100)}% of the covered time "
                f"(highest is {top_mode} at {round(top_share * 100)}%)."
            ),
        }
    if mean_confidence < LOW_CONFIDENCE_MEAN:
        return {
            "mode": top_mode,
            "status": "low_confidence",
            "reason": (
                f"{top_mode} owns {round(top_share * 100)}% of the covered time, but the mean top-class "
                f"probability is {round(mean_confidence, 3)} (below {LOW_CONFIDENCE_MEAN})."
            ),
        }
    return {"mode": top_mode, "status": "ok", "reason": ""}


def scene_shares(record: Dict[str, Any], scene: Dict[str, Any]) -> Dict[str, Any]:
    """Time-weighted mode shares for one scene, with union coverage and mean confidence."""
    start = int(scene["start_us"])
    end = int(scene["end_us"])
    duration = max(0, end - start)
    weights: List[Tuple[Dict[str, Any], int]] = []
    intervals: List[Tuple[int, int]] = []
    for window in record.get("voice_windows") or []:
        if not isinstance(window, dict) or not _window_valid(window):
            continue
        window_start, window_end = _window_bounds(window)
        overlap = _overlap(window_start, window_end, start, end)
        if overlap <= 0:
            continue
        weights.append((window, overlap))
        intervals.append((max(window_start, start), min(window_end, end)))
    covered_us = _union_covered_us(intervals)
    coverage = (covered_us / duration) if duration > 0 else 0.0
    total_weight = sum(weight for _, weight in weights)
    mode_weights = {mode: 0.0 for mode in smad.MODES}
    confidence_weighted = 0.0
    for window, weight in weights:
        voice = window.get("voice") or {}
        for mode in smad.MODES:
            mode_weights[mode] += weight * _group_probability(voice, mode)
        try:
            confidence_weighted += weight * float(voice.get("probability") or 0.0)
        except (TypeError, ValueError):
            continue
    shares = {mode: (value / total_weight) for mode, value in mode_weights.items()} if total_weight else {}
    mean_confidence = (confidence_weighted / total_weight) if total_weight else 0.0
    return {
        "window_count": len(weights),
        "covered_us": covered_us,
        "coverage": round(min(1.0, max(0.0, coverage)), 6),
        "shares": {mode: round(value, 6) for mode, value in shares.items()},
        "mean_confidence": round(mean_confidence, 6),
    }


def measure_range(record: Dict[str, Any], start_us: int, end_us: int) -> Dict[str, Any]:
    """The shared measurement for any time range (a scene, or one approved vocal cue).

    Overlapping 4 s windows are weighted by their real overlap and coverage is the **union** of their
    support, so a cue inside two overlapping windows is not counted twice. Short ranges use only an exact
    cue-specific prediction computed with right-hand silence padding; old records require reanalysis.
    """
    start = max(0, int(start_us))
    end = max(start, int(end_us))
    duration = end - start
    measured = scene_shares(record, {"scene_id": "", "start_us": start, "end_us": end})
    result: Dict[str, Any] = {
        "start_us": start,
        "end_us": end,
        "duration_us": duration,
        "mode": "unknown",
        "status": "insufficient_coverage",
        "reason": "",
        "confidence": None,
        "shares": {},
        "coverage": measured["coverage"],
        "window_count": measured["window_count"],
        "performance_hint": "",
    }
    if duration <= 0:
        result["reason"] = "The range has no duration to measure."
        return result
    if duration < smad.WINDOW_US:
        cue = next((c for c in record.get("padded_cues") or [] if c.get("start_us") == start and c.get("end_us") == end), None)
        if not cue or not _window_valid(cue):
            result["status"] = "short_section"
            result["reason"] = "This cue is shorter than one window and has no valid padded prediction. Save its timings and run vocal mode analysis again."
            return result
        voice = cue["voice"]
        shares = {mode: _group_probability(voice, mode) for mode in smad.MODES}
        confidence = float(voice.get("probability") or 0)
        decision = decide_mode(shares, confidence)
        result.update(decision, confidence=confidence, shares=shares, coverage=1.0, window_count=1,
                      padding_us=int(cue.get("padding_us") or 0), method="cue_silence_padding")
        caution = "The exact cue was padded with silence to 4 seconds."
        result["reason"] = " ".join(filter(None, [decision.get("reason"), caution]))
        result["performance_hint"] = PERFORMANCE_BY_MODE.get(result["mode"], "") if result["status"] in ("ok", "low_confidence") else ""
        return result
    if measured["coverage"] < MIN_SCENE_COVERAGE:
        result["status"] = "insufficient_coverage"
        result["reason"] = (
            f"Only {round(measured['coverage'] * 100)}% of the range is covered by labelled windows "
            f"(minimum {round(MIN_SCENE_COVERAGE * 100)}%)."
        )
        result["shares"] = measured["shares"]
        result["confidence"] = measured["mean_confidence"]
        return result
    decision = decide_mode(measured["shares"], measured["mean_confidence"])
    result.update(
        {
            "mode": str(decision["mode"]),
            "status": str(decision["status"]),
            "reason": str(decision.get("reason") or ""),
            "confidence": measured["mean_confidence"],
            "shares": measured["shares"],
        }
    )
    result["performance_hint"] = PERFORMANCE_BY_MODE.get(result["mode"], "")
    return result


def cue_entry(record: Dict[str, Any], cue: Dict[str, Any], *, scene_id: str = "") -> Dict[str, Any]:
    """One approved timed vocal cue's own measurement, with its text and times.

    The cue is the unit the user asked about: its own range is measured, so two cues in one scene can carry
    different evidence. ``performance_hint`` is empty unless that cue's measurement supports one.
    """
    if cue.get("incomplete") or cue.get("start_us") is None or cue.get("end_us") is None:
        # The saved cue carries no usable vocal window. It is reported as untimed evidence so the scene can
        # never claim a complete cue-level account over it, and nothing is measured from the shot bounds.
        return {
            "cue_id": str(cue.get("cue_id") or ""),
            "text": str(cue.get("text") or ""),
            "scene_id": str(scene_id or cue.get("scene_id") or ""),
            "start_us": None,
            "end_us": None,
            "duration_us": 0,
            "mode": "unknown",
            "status": "incomplete",
            "reason": str(cue.get("reason") or "This vocal cue has no usable vocal window."),
            "confidence": None,
            "shares": {},
            "coverage": 0.0,
            "window_count": 0,
            "performance_hint": "",
            "analysis_id": str(record.get("analysis_id") or ""),
            "provider_id": str((record.get("provider") or {}).get("id") or ""),
            "precision_us": smad.WINDOW_US,
            "limitations": _measurement_limitations(),
        }
    measured = measure_range(record, int(cue.get("start_us") or 0), int(cue.get("end_us") or 0))
    measured.update(
        {
            "cue_id": str(cue.get("cue_id") or ""),
            "text": str(cue.get("text") or ""),
            "scene_id": str(scene_id or cue.get("scene_id") or ""),
            "analysis_id": str(record.get("analysis_id") or ""),
            "provider_id": str((record.get("provider") or {}).get("id") or ""),
            # The decision context is a 4 s window; a cue is never claimed to be measured to its own
            # boundaries. Callers show this beside the mode instead of implying cue-accurate timing.
            "precision_us": smad.WINDOW_US,
            "limitations": _measurement_limitations(),
        }
    )
    if (measured["mode"] == "instrumental" and measured["status"] in ("ok", "low_confidence")
            and measured["text"].strip()):
        # Keep both pieces of evidence: the model's no-voice result and the lyric text disagree.
        measured["status"] = "lyric_conflict"
        measured["reason"] = (
            "The model found no voice while this cue has lyric text. Both the model result and the lyric "
            "are supplied to the scene planner."
        )
    return measured


def cue_entries(record: Dict[str, Any], cues: Sequence[Dict[str, Any]], *, scene_id: str = "") -> List[Dict[str, Any]]:
    """Every approved cue in a range, ordered by time. No cue is dropped or capped here."""
    entries = [cue_entry(record, cue, scene_id=scene_id) for cue in cues if isinstance(cue, dict)]
    entries.sort(key=lambda item: (item.get("start_us") is None, item.get("start_us") or 0,
                                   item.get("end_us") or 0, str(item.get("cue_id") or "")))
    return entries


def scene_entry_from_cues(scene: Dict[str, Any], cues: Sequence[Dict[str, Any]],
                          *, binding: str = "verified") -> Dict[str, Any]:
    """A scene summary derived **only** from its timed vocal cues, with an explicit completeness verdict.

    ``complete`` describes whether every cue has a usable measurement; unverified timing provenance is
    reported separately and does not discard the result. Unmeasured cues still make the account partial.

    Each usable cue gets one vote. If any vocal cue is sung or spoken, no-voice cues do not vote. A strict
    majority wins and an exact tie remains mixed. Individual cue evidence is retained for the planner.
    """
    start = int(scene["start_us"])
    end = int(scene["end_us"])
    entries = list(cues)
    usable = [entry for entry in entries if str(entry.get("status") or "") in ("ok", "low_confidence", "lyric_conflict")]
    summary: Dict[str, Any] = {
        "scene_id": str(scene["scene_id"]),
        "start_us": start,
        "end_us": end,
        "duration_us": max(0, end - start),
        "basis": "approved_cues",
        "mode": "unknown",
        "status": "uncertain",
        "reason": "",
        "confidence": None,
        "shares": {},
        "coverage": 0.0,
        "window_count": sum(int(entry.get("window_count") or 0) for entry in entries),
        "performance_hint": "",
        "cue_count": len(entries),
        "complete": False,
        "partial": True,
        "bound": binding == "verified",
        "binding": binding,
        "cues": entries,
    }
    if not entries:
        summary["basis"] = "none"
        summary["status"] = "insufficient_coverage"
        summary["reason"] = "No approved timed vocal cue falls in this scene."
        return summary
    covered_us = sum(max(0, int(entry.get("end_us") or 0) - int(entry.get("start_us") or 0)) for entry in entries)
    duration = summary["duration_us"]
    summary["coverage"] = round(min(1.0, covered_us / duration), 6) if duration > 0 else 0.0
    if not usable:
        statuses = [str(entry.get("status") or "") for entry in entries]
        for candidate in ("incomplete", "lyric_conflict", "mixed", "uncertain", "short_section",
                          "insufficient_coverage"):
            if candidate in statuses:
                summary["status"] = candidate
                break
        first_reason = next((str(entry.get("reason") or "") for entry in entries if entry.get("reason")), "")
        summary["reason"] = first_reason or "No approved cue in this scene holds a usable measurement."
        return summary

    vocal = [entry for entry in usable if entry.get("mode") in ("sung", "spoken")]
    votes = vocal or usable
    counts = {mode: sum(entry.get("mode") == mode for entry in votes) for mode in smad.MODES}
    shares = {mode: counts[mode] / len(votes) for mode in smad.MODES}
    confidence = 0.0
    for entry in votes:
        try:
            value = float(entry.get("confidence") or 0.0)
        except (TypeError, ValueError):
            value = 0.0
        confidence += value
    summary["shares"] = {mode: round(value, 6) for mode, value in shares.items()}
    summary["confidence"] = round(confidence / len(votes), 6)
    summary["discarded_no_voice_count"] = len(usable) - len(votes)
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    if len(ranked) > 1 and ranked[0][1] == ranked[1][1]:
        decision = {"mode": "mixed", "status": "mixed", "reason": "Sung and spoken cues are tied; no single consensus."}
    else:
        decision = {"mode": ranked[0][0], "status": "low_confidence" if summary["confidence"] < LOW_CONFIDENCE_MEAN else "ok",
                    "reason": f"Cue consensus: {ranked[0][1]} of {len(votes)} counted cue(s)."}
    if summary["discarded_no_voice_count"]:
        decision["reason"] += f" Excluded {summary['discarded_no_voice_count']} no-voice cue(s) from the vote."
    unused = len(entries) - len(usable)
    summary["mode"] = str(decision["mode"])
    summary["status"] = str(decision["status"])
    summary["reason"] = str(decision.get("reason") or "")
    if binding != "verified":
        summary["reason"] = ("Cue timing provenance is unverified. " + summary["reason"]).strip()
    if unused:
        summary["status"] = "partial"
        summary["performance_hint"] = PERFORMANCE_BY_MODE.get(summary["mode"], "") if decision["status"] in ("ok", "low_confidence") else ""
        summary["reason"] = (
            f"{unused} of {len(entries)} vocal cue(s) in this scene hold no usable measurement "
            "(untimed, missing a padded result, uncovered or uncertain); the consensus uses measured cues only. "
            + summary["reason"]
        ).strip()
        return summary
    summary["complete"] = True
    summary["partial"] = False
    summary["performance_hint"] = PERFORMANCE_BY_MODE.get(summary["mode"], "") if summary["status"] in ("ok", "low_confidence") else ""
    return summary


def scene_entry(record: Dict[str, Any], scene: Dict[str, Any],
                cues: Optional[Sequence[Dict[str, Any]]] = None,
                *, binding: str = "verified") -> Dict[str, Any]:
    """One scene's vocal mode evidence.

    With approved timed cues the scene is summarised from them (``basis: "approved_cues"``). Without any,
    the whole scene's windows are measured (``basis: "scene_windows"``) and the basis is stated, so a
    reviewer can tell the two apart. Never returns a performance hint it cannot support.
    """
    if cues:
        return scene_entry_from_cues(scene, cue_entries(record, cues, scene_id=str(scene["scene_id"])),
                                     binding=binding)
    measured = measure_range(record, int(scene["start_us"]), int(scene["end_us"]))
    entry = {
        "scene_id": str(scene["scene_id"]),
        "basis": "scene_windows",
        "analysis_id": str(record.get("analysis_id") or ""),
        "provider_id": str((record.get("provider") or {}).get("id") or ""),
        "cue_count": 0,
        "cues": [],
        # No cue account exists here, so completeness is the whole-scene measurement's own usability. This
        # never implies cue precision: `basis` says the scene was measured as a whole.
        "complete": str(measured.get("status") or "") in ("ok", "low_confidence"),
        "partial": str(measured.get("status") or "") not in ("ok", "low_confidence"),
        "binding": binding,
        **measured,
    }
    return entry


def aggregate(record: Dict[str, Any], scenes: Sequence[Dict[str, Any]],
              cues_by_scene: Optional[Dict[str, List[Dict[str, Any]]]] = None,
              *, binding: str = "verified") -> List[Dict[str, Any]]:
    """Per-scene evidence for every supplied scene, in order.

    A scene with approved timed cues is summarised from those cues; a scene without any is measured over its
    own windows and says so through ``basis``.
    """
    grouped = cues_by_scene or {}
    return [scene_entry(record, scene, grouped.get(str(scene["scene_id"])), binding=binding)
            for scene in scenes]


def _snapshot_cue(cue: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """One approved Timing Stems cue, whose times are absolute timeline microseconds."""
    try:
        start_us = int(cue["start_us"])
        end_us = int(cue["end_us"])
    except (KeyError, TypeError, ValueError):
        return None
    if end_us <= start_us:
        return None
    position = cue.get("position", cue.get("index"))
    return {
        "cue_id": str(cue.get("source_cue_id") or f"cue_{position}"),
        "text": str(cue.get("text") or ""),
        "start_us": start_us,
        "end_us": end_us,
        "incomplete": False,
    }


def _relative_vocal_us(cue: Dict[str, Any]) -> Optional[Tuple[int, int]]:
    """A saved cue's own vocal window, **relative to its scene**, in microseconds.

    The Builder's cue map stores both times relative to the scene's start: ``start``/``end`` are the shot
    bounds and ``vocal_start``/``vocal_end`` are the sung/spoken part inside that shot. The compiled rows
    carry the same frame in ``vocal_start_us``/``vocal_end_us``. Only the vocal fields describe where a voice
    is; using the shot bounds would smear a cue across the whole shot. Returns ``None`` when the vocal window
    is missing or unusable, so the caller can report the cue as untimed instead of guessing.
    """
    pairs: List[Tuple[Optional[int], Optional[int], str]] = []
    us_start, us_end = cue.get("vocal_start_us"), cue.get("vocal_end_us")
    if isinstance(us_start, int) and not isinstance(us_start, bool) and isinstance(us_end, int) \
            and not isinstance(us_end, bool):
        pairs.append((us_start, us_end, "vocal_*_us"))
    seconds_start, seconds_end = cue.get("vocal_start"), cue.get("vocal_end")
    if seconds_start is not None and seconds_end is not None:
        try:
            pairs.append((int(round(float(seconds_start) * 1_000_000.0)),
                          int(round(float(seconds_end) * 1_000_000.0)), "vocal_start/vocal_end"))
        except (TypeError, ValueError):
            pass
    for start, end, _label in pairs:
        if start is None or end is None:
            continue
        if start < 0 or end <= start:
            continue
        return int(start), int(end)
    return None


def _builder_cue(cue: Dict[str, Any], scene: Dict[str, Any], index: int) -> Optional[Dict[str, Any]]:
    """One saved ``lyric_cue_map`` row, in **absolute** timeline microseconds.

    An ``instrumental`` row states that nobody sings in that shot, so it is not a vocal cue. A vocal row whose
    own vocal window is missing or unusable is returned **untimed** (``incomplete``) rather than dropped or
    timed from its shot bounds: the scene must know that one of its vocal cues holds no measurable range.
    """
    if str(cue.get("type") or "").strip().lower() == "instrumental":
        return None
    text = str(cue.get("text") or "").strip()
    if not text:
        return None
    scene_id = str(scene.get("scene_id") or "")
    scene_start_us = int(scene.get("start_us") or 0)
    cue_id = f"map_{scene_id}_{index}"
    window = _relative_vocal_us(cue)
    if window is None:
        return {
            "cue_id": cue_id,
            "text": text,
            "scene_id": scene_id,
            "scene_start_us": scene_start_us,
            "start_us": None,
            "end_us": None,
            "incomplete": True,
            "reason": (
                "This saved vocal cue has no usable vocal_start/vocal_end, so its own vocal window is "
                "unknown. It is not timed from the shot bounds."
            ),
        }
    start_rel, end_rel = window
    return {
        "cue_id": cue_id,
        "text": text,
        "scene_id": scene_id,
        "scene_start_us": scene_start_us,
        "start_us": scene_start_us + start_rel,
        "end_us": scene_start_us + end_rel,
        "incomplete": False,
    }


def _session_segments(project_folder: Any) -> List[Dict[str, Any]]:
    data = aa._read_json_file(os.path.join(aa._project_folder(project_folder), aa.SESSION_NAME), {})
    segments = data.get("segments") if isinstance(data, dict) and isinstance(data.get("segments"), list) else []
    return [segment for segment in segments if isinstance(segment, dict)]


def _segment_seconds_us(segment: Dict[str, Any], key: str) -> int:
    try:
        return int(round(float(segment.get(key)) * 1_000_000.0))
    except (TypeError, ValueError):
        return 0


def _builder_cues(project_folder: Any) -> List[Dict[str, Any]]:
    """Every vocal row of the saved cue map, in absolute microseconds (or explicitly untimed)."""
    cues: List[Dict[str, Any]] = []
    for segment in _session_segments(project_folder):
        scene_id = str(segment.get("id") or "")
        rows = segment.get("lyric_cue_map")
        if not scene_id or not isinstance(rows, list):
            continue
        scene = {"scene_id": scene_id, "start_us": _segment_seconds_us(segment, "start")}
        for index, row in enumerate(rows):
            if not isinstance(row, dict):
                continue
            entry = _builder_cue(row, scene, index)
            if entry:
                cues.append(entry)
    cues.sort(key=lambda item: (item["start_us"] is None, item["start_us"] or 0,
                                item["end_us"] or 0, item["cue_id"]))
    return cues


#: A persisted approval-time mix hash, if a future approval schema records one. Today's approvals record
#: only the stem hashes and the mix duration, so this list is usually empty and `verified` is unreachable.
APPROVAL_MIX_HASH_KEYS = ("main_audio_sha256", "audio_sha256", "main_audio_content_sha256")
#: Duration is the only audio fact an approval persists. A difference proves the timing is for other audio;
#: equality proves nothing about the bytes, so it never makes a binding `verified`.
DURATION_BINDING_TOLERANCE_US = 50_000


def _persisted_mix_hash(approval: Dict[str, Any]) -> str:
    """A main-mix SHA-256 recorded **at approval time**, or ``""`` when the approval has none.

    The snapshot's own ``audio.content_sha256`` is computed from the current file when the snapshot is
    loaded, so comparing it to the current file proves nothing. Only a hash stored inside the persisted
    approval is historic evidence.
    """
    for key in APPROVAL_MIX_HASH_KEYS:
        value = str(approval.get(key) or "").strip().lower()
        if _SHA256_RE.match(value):
            return value
    return ""


def approved_cues(project_folder: Any) -> Dict[str, Any]:
    """Approved timed lyric cues, with an explicit source and a **provable** binding verdict.

    Two approved sources are used, in this order, and **neither depends on an Audio Affect analysis**:

    1. the Timing Stems ``SourceSnapshot`` (``scene_plan_store.load_planned_source``), whose cue times are
       absolute timeline microseconds and which validates the approval, its word snapshot, every stem hash
       and the approved SRT;
    2. the saved Builder ``lyric_cue_map`` rows, whose times are **scene-relative** (see :func:`_builder_cue`).

    ``binding`` never claims more than the persisted record can prove:

    * ``verified`` — the **persisted approval** carries a main-audio SHA-256 and it equals the current audio's.
      Today's approvals do not store one, so in practice this stays unreachable rather than being assumed;
    * ``stale`` — the approval proves the audio changed: a persisted mix hash differs, or its recorded mix
      duration differs from the current duration. Its cues are withheld;
    * ``unverified`` — cues exist but nothing ties their timing to the current bytes (the snapshot's audio
      hash is derived at load time, the session records no hash, and duration equality is not proof). The
      the provenance is reported but measured results remain available to the planner;
    * ``none`` — no approved timing of either kind.

    The Audio Affect analysis is not involved, and nothing is written, re-estimated or retimed here.
    """
    project = aa.require_session(aa._project_folder(project_folder))
    result: Dict[str, Any] = {
        "available": False,
        "stale": False,
        "binding": "none",
        "source": "",
        "reason": "",
        "cues": [],
    }
    try:
        from . import scene_plan_store

        snapshot = scene_plan_store.load_planned_source(project, force_audio_hash=False)
    except Exception as exc:  # noqa: BLE001 - no approval, stale approval or unreadable stems
        snapshot = None
        snapshot_reason = str(exc) or "No approved timing is available."
    else:
        snapshot_reason = ""

    if isinstance(snapshot, dict):
        cues = [entry for entry in (_snapshot_cue(cue) for cue in snapshot.get("cues") or []) if entry]
        approval = snapshot.get("approval") if isinstance(snapshot.get("approval"), dict) else {}
        result["source"] = "timing_stems_snapshot"
        if not cues:
            result["reason"] = "The approved timing snapshot holds no cues."
        else:
            try:
                current = aa.resolve_source(project, force_hash=False)
            except AudioAffectError as exc:
                result["reason"] = exc.message
            else:
                persisted = _persisted_mix_hash(approval)
                if persisted:
                    if persisted != current["content_sha256"]:
                        result["stale"] = True
                        result["binding"] = "stale"
                        result["available"] = False
                        result["cues"] = []
                        result["reason"] = (
                            "The approved timing records a main-audio hash that no longer matches the saved "
                            "audio, so no cue evidence is used — not the approval's cues and not the saved "
                            "lyric cue map either. Re-approve the timing for the current song to restore it."
                        )
                        return result
                    else:
                        result["available"] = True
                        result["binding"] = "verified"
                        result["cues"] = cues
                        return result
                else:
                    recorded_seconds = approval.get("main_audio_duration_seconds")
                    duration_mismatch = False
                    try:
                        recorded_us = int(round(float(recorded_seconds) * 1_000_000.0))
                        duration_mismatch = (recorded_seconds is not None
                                             and abs(recorded_us - int(current["duration_us"]))
                                             > DURATION_BINDING_TOLERANCE_US)
                    except (TypeError, ValueError):
                        duration_mismatch = False
                    if duration_mismatch:
                        result["stale"] = True
                        result["binding"] = "stale"
                        result["available"] = False
                        result["cues"] = []
                        result["reason"] = (
                            f"The approved timing was made for audio of {recorded_seconds} s, but the saved "
                            f"audio is {round(int(current['duration_us']) / 1_000_000, 3)} s, so no cue "
                            "evidence is used — not the approval's cues and not the saved lyric cue map "
                            "either. Re-approve the timing for the current song to restore it."
                        )
                        return result
                    else:
                        result["available"] = True
                        result["binding"] = "unverified"
                        result["cues"] = cues
                        result["reason"] = (
                            "This approval was made without an audio fingerprint (approvals may predate it), so "
                            "its cues cannot be proven to belong to the current song. Measurements remain available. "
                            "To confirm the binding, re-approve the "
                            "timing with the song loaded: Timing Stems → Approve records the audio's SHA-256. "
                            "Existing approvals are never upgraded silently."
                        )
                        return result

    # The Builder's own reviewed cue map. Its scene ranges are the saved timeline, but nothing proves which
    # audio bytes it was timed against, so the binding is explicitly unverified. A proven-stale approval has
    # already returned above: while the timing authority is stale no cue content reaches a planner.
    builder_cues = _builder_cues(project)
    if builder_cues:
        result["available"] = True
        result["source"] = "builder_lyric_cue_map"
        result["binding"] = "unverified"
        result["cues"] = builder_cues
        prior = result["reason"]
        result["reason"] = (
            "The saved lyric cue map is used, but the project records no audio hash for it, so it cannot be "
            "proven to belong to the current audio. Its cue times are provisional."
            + (f" {prior}" if prior else "")
        )
        return result
    if not result["reason"]:
        result["reason"] = snapshot_reason or "No approved timed lyric cues are available for this project."
    return result


def cues_for_scenes(cues: Sequence[Dict[str, Any]], scenes: Sequence[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    """Group approved cues by the **request's own** scene ranges.

    A cue belongs to the scene that contains its midpoint; failing that, the scene it overlaps most. A saved
    cue without a usable vocal window (``incomplete``) is placed by the scene it was authored in — its id when
    that scene still exists, else the scene containing that scene's saved start — so it stays visible as
    untimed evidence instead of disappearing. The saved session's stored scene grouping is never reused for
    timed cues, so an unsaved realignment cannot inherit a cue from other boundaries.
    """
    grouped: Dict[str, List[Dict[str, Any]]] = {str(scene["scene_id"]): [] for scene in scenes}
    by_id = {str(scene["scene_id"]): scene for scene in scenes}
    ordered = sorted(cues, key=lambda cue: (cue.get("start_us") is None, cue.get("start_us") or 0,
                                            cue.get("end_us") or 0, str(cue.get("cue_id") or "")))
    for cue in ordered:
        if cue.get("start_us") is None or cue.get("end_us") is None:
            target = ""
            authored_id = str(cue.get("scene_id") or "")
            if authored_id in by_id:
                target = authored_id
            elif cue.get("scene_start_us") is not None:
                authored_start = int(cue["scene_start_us"])
                for scene in scenes:
                    if int(scene["start_us"]) <= authored_start < int(scene["end_us"]):
                        target = str(scene["scene_id"])
                        break
            if target:
                grouped[target].append(dict(cue, scene_id=target))
            continue
        start = int(cue["start_us"])
        end = int(cue["end_us"])
        midpoint = (start + end) // 2
        target = ""
        for scene in scenes:
            if int(scene["start_us"]) <= midpoint < int(scene["end_us"]):
                target = str(scene["scene_id"])
                break
        if not target:
            best_overlap = 0
            for scene in scenes:
                overlap = _overlap(start, end, int(scene["start_us"]), int(scene["end_us"]))
                if overlap > best_overlap:
                    best_overlap = overlap
                    target = str(scene["scene_id"])
        if not target:
            continue
        grouped[target].append(dict(cue, scene_id=target))
    return {scene_id: entries for scene_id, entries in grouped.items() if entries}


def lyric_cues_by_scene(project_folder: Any,
                        scenes: Optional[Sequence[Dict[str, Any]]] = None) -> Dict[str, List[Dict[str, Any]]]:
    """Approved cues grouped by scene id, read-only, for the request's scene ranges.

    Missing approval, a stale snapshot or any read failure yields ``{}``: lyric evidence is optional and is
    never re-estimated here. The Audio Affect analysis is not involved.
    """
    approved = approved_cues(project_folder)
    if not approved.get("available"):
        return {}
    try:
        normalized = (aa.normalize_scenes(list(scenes)) if scenes is not None
                      else aa.scenes_from_session(project_folder))
    except AudioAffectError:
        return {}
    return cues_for_scenes(approved.get("cues") or [], normalized)


MEASUREMENT_LIMITATIONS = (
    "SMAD classifies whole 4 s windows, so a cue's mode is an estimate for that window context, not a "
    "frame-accurate reading of the cue's own onset or offset.",
    "A cue boundary is only accurate to within one window; a cue that straddles a mode change commonly "
    "reads mixed or uncertain.",
    "Shares are time-weighted over the windows that overlap the cue, and coverage is their union, so "
    "overlapping windows are not double counted.",
    "Short cues are classified separately using silence padding to 4 s; their accuracy has not been established. Cues extending beyond the source are not classified.",
)


def _measurement_limitations() -> List[str]:
    return list(MEASUREMENT_LIMITATIONS)


# ----------------------------------------------------------------------------------------------------------------------
# Consumption
# ----------------------------------------------------------------------------------------------------------------------

def vocal_mode_enabled(project_folder: Any) -> bool:
    """The project's explicit Story Build opt-in for this evidence. Default is off."""
    try:
        preferences = aa.load_preferences(project_folder)
    except AudioAffectError:
        return False
    return bool(preferences.get("use_vocal_mode_in_story_build"))


def current_record(project_folder: Any, *, source: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The current record with an explicit freshness verdict against the saved main audio.

    A replaced or missing main audio means the record no longer describes the song, so no evidence is
    returned. The record itself is kept for inspection.
    """
    project = aa.require_session(aa._project_folder(project_folder))
    pointer = load_current(project)
    result: Dict[str, Any] = {
        "analysis_id": pointer.get("analysis_id") or "",
        "record": None,
        "source_fresh": False,
        "reanalyze_reason": "",
        "provider": provider_catalog(),
    }
    if not pointer.get("analysis_id"):
        result["reanalyze_reason"] = "No vocal mode analysis exists yet. Run analyze explicitly."
        return result
    record = load_record(project, pointer["analysis_id"])
    if record is None:
        result["reanalyze_reason"] = "The current vocal mode record could not be read. Run analyze again."
        return result
    result["record"] = record
    try:
        resolved = source if source is not None else aa.resolve_source(project, force_hash=False)
    except AudioAffectError as exc:
        result["reanalyze_reason"] = exc.message
        return result
    recorded = str((record.get("source") or {}).get("main_audio_sha256") or "")
    if resolved["content_sha256"] != recorded:
        result["reanalyze_reason"] = (
            "The main audio has changed since this vocal mode analysis, so it no longer describes the song."
        )
        return result
    result["source_fresh"] = True
    return result


def state(project_folder: Any) -> Dict[str, Any]:
    """Read-only state for the review surface: pointer, record summary, screens and availability."""
    project = aa.require_session(aa._project_folder(project_folder))
    current = current_record(project)
    availability = analyzer_available()
    record = current.get("record") or {}
    return {
        "enabled": vocal_mode_enabled(project),
        "provider": provider_catalog(),
        "provider_available": bool(availability.get("available")),
        "provider_reason": str(availability.get("reason") or ""),
        "analysis_id": current.get("analysis_id") or "",
        "source_fresh": bool(current.get("source_fresh")),
        "reanalyze_reason": str(current.get("reanalyze_reason") or ""),
        "record_summary": (
            {
                "analysis_id": str(record.get("analysis_id") or ""),
                "created_at": str(record.get("created_at") or ""),
                "status": str(record.get("status") or ""),
                "window_count": len(record.get("voice_windows") or []),
                "window_us": smad.WINDOW_US,
                "hop_us": smad.HOP_US,
                "input_sample_rate": smad.INPUT_SAMPLE_RATE,
                "labels": list(smad.LABELS),
                "main_audio_sha256": str((record.get("source") or {}).get("main_audio_sha256") or ""),
                "warnings": [str(item) for item in record.get("warnings") or []],
            }
            if record
            else None
        ),
        "history": [
            {
                "analysis_id": str(item.get("analysis_id") or ""),
                "created_at": str(item.get("created_at") or ""),
                "status": str(item.get("status") or ""),
            }
            for item in list_records(project)[:10]
        ],
    }


def scenes_evidence(
    project_folder: Any,
    *,
    scenes: Optional[Sequence[Dict[str, Any]]] = None,
    include_lyrics: bool = True,
) -> Dict[str, Any]:
    """Per-scene measured vocal mode for the saved segments, with explicit unavailable states."""
    project = aa.require_session(aa._project_folder(project_folder))
    current = current_record(project)
    record = current.get("record")
    normalized = aa.normalize_scenes(list(scenes)) if scenes is not None else aa.scenes_from_session(project)
    if not record:
        return {
            "enabled": vocal_mode_enabled(project),
            "available": False,
            "reason": str(current.get("reanalyze_reason") or "No vocal mode analysis is available."),
            "source_fresh": False,
            "scenes": [],
        }
    if not current.get("source_fresh"):
        return {
            "enabled": vocal_mode_enabled(project),
            "available": False,
            "reason": str(current.get("reanalyze_reason") or "The analysis is stale."),
            "source_fresh": False,
            "scenes": [],
        }
    if not normalized:
        return {
            "enabled": vocal_mode_enabled(project),
            "available": True,
            "reason": "No saved scene segments are available to aggregate.",
            "source_fresh": True,
            "scenes": [],
        }
    approved = (approved_cues(project) if include_lyrics
                else {"available": False, "source": "", "reason": "", "stale": False, "binding": "none"})
    binding = str(approved.get("binding") or "none")
    grouped_cues = lyric_cues_by_scene(project, normalized) if include_lyrics else {}
    entries = aggregate(record, normalized, grouped_cues, binding=binding)
    return {
        "enabled": vocal_mode_enabled(project),
        "available": True,
        "reason": "",
        "source_fresh": True,
        "analysis_id": str(record.get("analysis_id") or ""),
        "window_us": smad.WINDOW_US,
        # Where the cue timings came from (or why there are none), and the measurement's own precision, so a
        # 4 s window estimate is never presented as frame-accurate cue timing.
        "lyric_source": str(approved.get("source") or ""),
        "lyric_binding": binding,
        "lyric_available": bool(approved.get("available")),
        "lyric_stale": bool(approved.get("stale")),
        "lyric_reason": str(approved.get("reason") or ""),
        "precision_us": smad.WINDOW_US,
        "limitations": list(MEASUREMENT_LIMITATIONS),
        "scenes": entries,
    }


def evidence_for_ranges(project_folder: Any, ranges: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Story-build evidence per scene id, or ``{}`` when the project did not opt in.

    ``ranges`` carry ``scene_id``/``start``/``end`` in seconds (the request payload's own scene ranges), so
    an unsaved realignment never reuses an observation from different boundaries.
    """
    if not vocal_mode_enabled(project_folder):
        return {}
    try:
        scenes = aa.normalize_scenes(list(ranges))
    except AudioAffectError:
        return {}
    result = scenes_evidence(project_folder, scenes=scenes)
    if not result.get("available"):
        return {}
    return {str(entry["scene_id"]): entry for entry in result.get("scenes") or []}


def performance_hint(entry: Dict[str, Any]) -> str:
    """The performance a scene's measurement supports, or ``""`` when it does not support one.

    ``""`` is the answer for mixed, uncertain, short, or uncovered sections. Callers
    must treat it as "no measurement", never as "instrumental".
    """
    if not isinstance(entry, dict):
        return ""
    if str(entry.get("status") or "") == "partial":
        hint = str(entry.get("performance_hint") or "")
        return hint if hint in PERFORMANCE_BY_MODE.values() else ""
    if str(entry.get("status") or "") not in ("ok", "low_confidence", "lyric_conflict"):
        return ""
    return PERFORMANCE_BY_MODE.get(str(entry.get("mode") or ""), "")


def _measured_fragment(entry: Dict[str, Any]) -> str:
    """``sung voice (100% of the section covered, mean class confidence 0.92)`` — no sentence punctuation."""
    mode = str(entry.get("mode") or "unknown")
    coverage = entry.get("coverage")
    try:
        coverage_text = f"{round(float(coverage) * 100)}% of the section covered"
    except (TypeError, ValueError):
        coverage_text = "coverage unknown"
    confidence = entry.get("confidence")
    try:
        confidence_text = f"mean class confidence {round(float(confidence), 2)}"
    except (TypeError, ValueError):
        confidence_text = "class confidence unknown"
    label = {"sung": "sung voice", "spoken": "spoken voice", "instrumental": "no voice"}.get(mode, mode)
    return f"{label} ({coverage_text}, {confidence_text})"


def observation_text(entry: Dict[str, Any]) -> str:
    """One sentence of measured evidence, with coverage and confidence stated rather than implied."""
    if not isinstance(entry, dict):
        return ""
    mode = str(entry.get("mode") or "unknown")
    status = str(entry.get("status") or "")
    coverage = entry.get("coverage")
    try:
        coverage_text = f"{round(float(coverage) * 100)}% of the section covered"
    except (TypeError, ValueError):
        coverage_text = "coverage unknown"
    cues = [cue for cue in (entry.get("cues") or []) if isinstance(cue, dict)]
    if cues:
        measured = [cue for cue in cues if str(cue.get("status") or "") in ("ok", "low_confidence")]
        modes = sorted({str(cue.get("mode") or "unknown") for cue in measured})
        if len(modes) > 1:
            return (
                f"Approved cues disagree within this scene ({', '.join(modes)}); "
                f"{len(measured)} of {len(cues)} cue(s) measured."
            )
        return f"{len(measured)} of {len(cues)} approved cue(s) measured: {', '.join(modes) or 'none usable'}."
    if status == "short_section":
        return "Vocal mode not measured: rerun analysis after saving this short cue's timings."
    if status == "lyric_conflict":
        return "Vocal mode not applied: the audio measurement and the approved timed lyrics disagree."
    if mode == "mixed":
        return f"Vocal mode mixed across this section; no single performance is measured ({coverage_text})."
    if mode == "unknown":
        return f"Vocal mode not established ({coverage_text})."
    return f"Measured {_measured_fragment(entry)}."


#: Cues listed with their lyric text and confidence.
MAX_PLAN_CUES = 6
#: Hard safety budget for cue lines in one prompt fragment. A normal scene (4 s cues, ~2 min) fits well
#: inside it, so every cue is listed; past it the fragment says so and the scene makes no complete claim.
MAX_PROMPT_CUES = 60
PRECISION_NOTE = "4 s windows, so a cue boundary is only accurate to within one window"


def scene_mode_word(cue: Dict[str, Any]) -> str:
    """A short word for one cue's mode, for the compact part of a plan line."""
    return {"sung": "sung voice", "spoken": "spoken voice", "instrumental": "no voice"}.get(
        str(cue.get("mode") or ""), "no single performance"
    )


def _cue_plan_line(cue: Dict[str, Any]) -> str:
    """One approved cue's line: its own times, its own measured mode, and its fixed lyric text."""
    start = _clock(int(cue.get("start_us") or 0))
    end = _clock(int(cue.get("end_us") or 0))
    status = str(cue.get("status") or "")
    mode = str(cue.get("mode") or "unknown")
    text = str(cue.get("text") or "").strip()
    quoted = f': “{text}”' if text else ""
    padded = " (silence-padded short cue)" if cue.get("method") == "cue_silence_padding" else ""
    try:
        confidence = f", mean class confidence {round(float(cue.get('confidence')), 2)}"
    except (TypeError, ValueError):
        confidence = ""
    if status == "ok" and mode in ("sung", "spoken", "instrumental"):
        label = {"sung": "sung voice", "spoken": "spoken voice", "instrumental": "no voice"}[mode]
        return f"cue {start}-{end}: {label}{padded}{confidence}{quoted}"
    if status == "low_confidence" and mode in ("sung", "spoken", "instrumental"):
        label = {"sung": "sung voice", "spoken": "spoken voice", "instrumental": "no voice"}[mode]
        return f"cue {start}-{end}: {label} but low confidence{padded}{confidence}{quoted}"
    if status == "lyric_conflict":
        return f"cue {start}-{end}: model measured no voice, conflicting with lyric text{padded}{confidence}{quoted}"
    if status == "short_section":
        return f"cue {start}-{end}: shorter than one window; padded prediction unavailable; rerun analysis{quoted}"
    if status == "insufficient_coverage":
        return f"cue {start}-{end}: not enough covered audio to classify{quoted}"
    return f"cue {start}-{end}: {mode}, no single performance measured{quoted}"


def plan_line(entry: Dict[str, Any]) -> str:
    """The scene-line fragment added to the Story Scene Plan prompt. Empty when nothing is measured.

    Every vocal cue in the scene appears: the first ``MAX_PLAN_CUES`` with their lyric text and confidence,
    then the rest compactly (own times and mode). Past ``MAX_PROMPT_CUES`` the fragment states exactly how
    many cues were left out and says the cue-level account is incomplete, so the model is never handed a
    partial list dressed up as the whole scene. Untimed cues appear as untimed; a scene that is not complete
    is labelled incomplete and makes no single-performance claim.
    """
    if not isinstance(entry, dict):
        return ""
    cues = [cue for cue in (entry.get("cues") or []) if isinstance(cue, dict)]
    if not cues:
        status = str(entry.get("status") or "")
        if status not in ("ok", "low_confidence", "mixed"):
            return ""
        return f"measured vocal mode (whole scene, no timed lyrics): {_measured_fragment(entry)}"

    measured = [cue for cue in cues if cue.get("start_us") is not None and cue.get("end_us") is not None
                 and str(cue.get("status") or "") in ("ok", "low_confidence", "lyric_conflict")]
    untimed = [cue for cue in cues if cue.get("start_us") is None or cue.get("end_us") is None]
    # Timed cues that still could not be classified (too short, uncovered, mixed, conflicting). They must be
    # named too: a scene whose only cue is a 3 s line otherwise reaches the prompt as if it had no cues at all.
    unclassified = [cue for cue in cues
                    if cue not in untimed and cue not in measured]
    complete = bool(entry.get("complete")) and not untimed and not unclassified
    binding = str(entry.get("binding") or "")
    if complete:
        modes = sorted({str(cue.get("mode") or "unknown") for cue in measured})
        header = (
            f"measured vocal mode per approved cue: {len(measured)} of {len(cues)} cue(s) measured"
            f", scene reads {entry.get('mode') or 'unknown'} ({', '.join(modes)}); {PRECISION_NOTE}"
        )
    else:
        reasons = []
        if untimed:
            reasons.append(f"{len(untimed)} cue(s) have no usable vocal window")
        if unclassified:
            reasons.append(f"{len(unclassified)} cue(s) could not be classified")
        header = (
            f"measured vocal mode per approved cue: INCOMPLETE cue-level account "
            f"({len(measured)} of {len(cues)} cue(s) measured; {'; '.join(reasons) or 'not all cues measurable'}). "
            + (f"Measured cue consensus: {entry.get('mode')}. " if entry.get("performance_hint")
               else "No single performance was established. ")
            + f"{PRECISION_NOTE}."
        )

    if binding and binding != "verified":
        header += " Timing provenance is unverified; use the measured results while retaining this context."
    ordered = measured + unclassified + untimed
    listed = ordered[:MAX_PROMPT_CUES]
    lines = [header]
    for index, cue in enumerate(listed):
        if cue.get("start_us") is None or cue.get("end_us") is None:
            lines.append(
                f"cue untimed: “{str(cue.get('text') or '')}” "
                f"({cue.get('reason') or 'no usable vocal window'})"
            )
            continue
        if index < MAX_PLAN_CUES:
            lines.append(_cue_plan_line(cue))
        else:
            # Compact but present: the cue's own timings and mode, without lyric text or confidence.
            lines.append(
                f"cue {_clock(int(cue.get('start_us') or 0))}-{_clock(int(cue.get('end_us') or 0))}: "
                f"{scene_mode_word(cue)}" + (" (silence-padded)" if cue.get("method") == "cue_silence_padding" else "")
            )
    omitted = len(ordered) - len(listed)
    if omitted > 0:
        lines.append(
            f"cue list truncated: {len(listed)} of {len(cues)} cue(s) listed, {omitted} omitted from this "
            "prompt; the cue-level account is incomplete and the review panel holds all of them"
        )
    return "\n".join(lines)


def _clock(microseconds: int) -> str:
    total = max(0, int(microseconds)) / 1_000_000.0
    minutes = int(total // 60)
    seconds = total - minutes * 60
    return f"{minutes}:{seconds:05.2f}"
