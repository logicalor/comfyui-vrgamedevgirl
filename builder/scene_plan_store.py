"""Planner project-side store: source snapshot, plan index, beat cache, freshness and apply tokens.

This module owns the planner's project files under ``project_audio/timing_stems/scene_plans``:

* the approval-bound ``SourceSnapshot`` loader (Epic 1, unchanged behaviour);
* the atomic, revisioned ``CompiledPlan`` store and its index commit marker (Architecture §5.9);
* the planner-owned beat cache keyed by main-audio SHA-256 + duration (ADR-009);
* the hard/soft freshness evaluator (Architecture §10);
* short-lived, single-use apply tokens and scene/session fingerprints (Architecture §12);
* the apply-time catalog rebuild/compare hook that closes the Epic 2 "plan has only catalog_hash"
  limitation.

It never writes to the approved SRT, the approved words, the stem files, the session, the scene SRT,
prompts, media or main audio. Only files under ``scene_plans`` are written. All reads/writes are
contained under the project folder and use atomic replace.

Error codes are the planner's stable codes (Architecture §14). Three source-shape problems that §14
does not name separately (unsorted cues, a non-positive cue duration, and an approval record whose
content-derived revision no longer recomputes) are reported as ``SOURCE_CHANGED`` with a specific
``details.field`` value, because every one of them means the approved source no longer matches a
valid approval. This is a reporting choice only: all three still block planning.
"""

import copy
import hashlib
import json
import math
import os
import re
import secrets
import threading
import time
from contextlib import contextmanager
from collections import OrderedDict
from typing import Any, Dict, Iterable, List, Optional, Tuple

from . import scene_plan_compiler as compiler
from . import scene_plan_snapshot as contracts
from . import timing_stems

SOURCE_SNAPSHOT_SCHEMA_VERSION = contracts.SCHEMA_VERSION
_AUDIO_HASH_CACHE: "OrderedDict[Tuple[Any, ...], str]" = OrderedDict()
_AUDIO_HASH_CACHE_LOCK = threading.Lock()
_AUDIO_HASH_CACHE_LIMIT = 32

SCENE_PLANS_DIR_PARTS = ("project_audio", "timing_stems", "scene_plans")
PLAN_INDEX_NAME = "index.json"
PLANS_DIR_NAME = "plans"
APPLY_TOKENS_DIR_NAME = "apply_tokens"
BEATS_NAME = "beats.json"
PLAN_STORE_SCHEMA_VERSION = 1
PLAN_RETENTION_COUNT = 20
APPLY_TOKEN_TTL_SECONDS = 300
SESSION_NAME = "vrgdg_builder_session.json"
_PLAN_ID_RE = re.compile(r"^plan_[A-Za-z0-9_-]{1,96}$")
_TOKEN_RE = re.compile(r"^[A-Za-z0-9_-]{8,96}$")
_PLAN_STATUSES = ("fresh", "stale", "applied")
_PLANNING_ACTIVE = set()
_PLANNING_GUARD_LOCK = threading.Lock()


# ----------------------------------------------------------------------------------------------------------------------
# Audio identity
# ----------------------------------------------------------------------------------------------------------------------

def clear_audio_hash_cache() -> None:
    """Drop the audio content-hash metadata cache (tests and long-lived processes)."""
    with _AUDIO_HASH_CACHE_LOCK:
        _AUDIO_HASH_CACHE.clear()


def _hash_file_bytes(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audio_content_sha256(path: str, *, force: bool = False) -> str:
    """SHA-256 of the audio bytes, reusing the cache only while every file metadata field matches.

    ``force=True`` re-hashes unconditionally and is used by the apply/commit correctness gates. A
    same-size rewrite that preserves mtime can otherwise keep a stale metadata-cache entry; the state
    route may use the cache, but a correctness gate may not.
    """
    real = os.path.realpath(path)
    stat = os.stat(path)
    key = (real, int(stat.st_size), int(stat.st_mtime_ns), int(getattr(stat, "st_ino", 0) or 0))
    if not force:
        with _AUDIO_HASH_CACHE_LOCK:
            cached = _AUDIO_HASH_CACHE.get(key)
            if cached is not None:
                _AUDIO_HASH_CACHE.move_to_end(key)
                return cached
    digest = _hash_file_bytes(path)
    with _AUDIO_HASH_CACHE_LOCK:
        _AUDIO_HASH_CACHE[key] = digest
        _AUDIO_HASH_CACHE.move_to_end(key)
        while len(_AUDIO_HASH_CACHE) > _AUDIO_HASH_CACHE_LIMIT:
            _AUDIO_HASH_CACHE.popitem(last=False)
    return digest


# ----------------------------------------------------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------------------------------------------------

def _short(value: Any) -> str:
    text = str(value or "")
    return text[:12] if text else "(none)"


def _resolve_project_path(project: str, value: Any) -> str:
    text = str(value or "").strip().strip('"')
    if not text:
        return ""
    return text if os.path.isabs(text) else os.path.abspath(os.path.join(project, text))


def _approval_or_error(manifest: Dict[str, Any]) -> Dict[str, Any]:
    approval = manifest.get("approval") if isinstance(manifest.get("approval"), dict) else None
    if not approval:
        raise contracts.ScenePlanError("NO_APPROVAL", "Approve a stem's timing first.")
    if approval.get("stale"):
        reason = str(approval.get("stale_reason") or "a named stem changed after approval.")
        raise contracts.ScenePlanError(
            "APPROVAL_STALE",
            f"The approved timing is stale: {reason} Review and approve the timing again.",
            reason=reason,
        )
    return approval


def _load_word_snapshot(project: str, approval: Dict[str, Any]) -> Tuple[Dict[str, Any], str]:
    path = _resolve_project_path(project, approval.get("word_snapshot_path"))
    recorded_hash = str(approval.get("word_snapshot_sha256") or "")
    if not path or not recorded_hash:
        raise contracts.ScenePlanError(
            "APPROVAL_SNAPSHOT_MISSING",
            "This approval has no approved word snapshot. Re-approve the timing to create it.",
        )
    if not os.path.isfile(path):
        raise contracts.ScenePlanError(
            "APPROVAL_SNAPSHOT_MISSING",
            "The approved word snapshot file is missing. Re-approve the timing to create it.",
            path=os.path.basename(path),
        )
    try:
        with open(path, "r", encoding="utf-8-sig") as handle:
            snapshot = json.load(handle)
    except (OSError, ValueError) as exc:
        raise contracts.ScenePlanError(
            "APPROVAL_SNAPSHOT_MISSING",
            f"The approved word snapshot is unreadable ({exc}). Re-approve the timing.",
            path=os.path.basename(path),
        )
    if not isinstance(snapshot, dict):
        raise contracts.ScenePlanError(
            "APPROVAL_SNAPSHOT_MISSING",
            "The approved word snapshot is not a JSON object. Re-approve the timing.",
        )
    actual_hash = contracts.approved_word_snapshot_sha256(snapshot)
    if actual_hash != recorded_hash:
        raise contracts.ScenePlanError(
            "SOURCE_CHANGED",
            "The approved word snapshot changed after approval (expected "
            f"{_short(recorded_hash)}, found {_short(actual_hash)}). Re-approve the timing.",
            field="word_snapshot_sha256",
            expected=recorded_hash,
            actual=actual_hash,
        )
    if str(snapshot.get("approval_srt_hash") or "") != str(approval.get("srt_hash") or ""):
        raise contracts.ScenePlanError(
            "SOURCE_CHANGED",
            "The approved word snapshot belongs to a different approved SRT. Re-approve the timing.",
            field="word_snapshot_approval_srt_hash",
        )
    return snapshot, recorded_hash


def _verify_stems(manifest: Dict[str, Any], approval: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    stem_ids = timing_stems._approval_stem_ids(approval)
    if not stem_ids:
        raise contracts.ScenePlanError(
            "SOURCE_CHANGED",
            "The approval does not name any timing stem. Re-approve the timing.",
            field="approval_stem_ids",
        )
    stems: Dict[str, Dict[str, Any]] = {}
    for stem_id in stem_ids:
        try:
            stem = timing_stems._find_stem(manifest, stem_id)
        except ValueError as exc:
            raise contracts.ScenePlanError(
                "APPROVAL_STALE",
                f"The approved timing names a stem that no longer exists ({stem_id}): {exc}",
                stem_id=stem_id,
            )
        try:
            timing_stems._assert_stem_approvable(stem)
        except ValueError as exc:
            raise contracts.ScenePlanError(
                "APPROVAL_STALE",
                f"The approved timing is stale: {exc}",
                stem_id=stem_id,
                reason=str(exc),
            )
        stems[stem_id] = stem
    return stems


def _verify_stem_source_agreement(approval: Dict[str, Any], word_snapshot: Dict[str, Any]) -> None:
    """The approval record and the word snapshot must bind the same stems and the same word hashes."""
    approval_entries = {
        str(entry.get("stem_id") or ""): entry
        for entry in approval.get("stem_sources") or []
        if isinstance(entry, dict)
    }
    snapshot_entries = {
        str(entry.get("stem_id") or ""): entry
        for entry in word_snapshot.get("stem_word_files") or []
        if isinstance(entry, dict)
    }
    if set(approval_entries) != set(snapshot_entries):
        raise contracts.ScenePlanError(
            "SOURCE_CHANGED",
            "The approval stem list does not match its word snapshot. Re-approve the timing.",
            field="stem_sources",
        )
    for stem_id, snapshot_entry in snapshot_entries.items():
        approval_hash = approval_entries[stem_id].get("words_file_sha256")
        snapshot_hash = snapshot_entry.get("words_file_sha256")
        if approval_hash != snapshot_hash:
            raise contracts.ScenePlanError(
                "WORDS_INCONSISTENT",
                f"The approval words hash for stem '{stem_id}' does not match its word snapshot.",
                stem_id=stem_id,
            )


def _verify_stem_word_files(
    stems: Dict[str, Dict[str, Any]],
    word_snapshot: Dict[str, Any],
) -> None:
    for entry in word_snapshot.get("stem_word_files") or []:
        if not isinstance(entry, dict):
            raise contracts.ScenePlanError("WORDS_INCONSISTENT", "A stem_word_files entry is not an object.")
        stem_id = str(entry.get("stem_id") or "")
        stem = stems.get(stem_id)
        if stem is None:
            raise contracts.ScenePlanError(
                "APPROVAL_STALE",
                f"The approved word snapshot names stem '{stem_id}', which the approval does not use.",
                stem_id=stem_id,
            )
        timing = stem.get("timing") if isinstance(stem.get("timing"), dict) else {}
        words_path = str(timing.get("words_path") or "")
        current_hash = (
            timing_stems._hash_file(words_path) if words_path and os.path.isfile(words_path) else None
        )
        expected_hash = entry.get("words_file_sha256")
        if current_hash != expected_hash:
            raise contracts.ScenePlanError(
                "WORDS_CHANGED",
                f"The approved words for '{stem.get('label') or stem_id}' changed after approval (expected "
                f"{_short(expected_hash)}, found {_short(current_hash)}). Re-approve the timing.",
                stem_id=stem_id,
                expected_sha256=expected_hash,
                actual_sha256=current_hash,
            )


def _verify_approval_revision(
    approval: Dict[str, Any],
    word_snapshot_sha256: str,
) -> None:
    approved_at_ms = approval.get("approved_at_ms")
    if isinstance(approved_at_ms, bool) or not isinstance(approved_at_ms, int):
        raise contracts.ScenePlanError(
            "SOURCE_CHANGED",
            "The approval has no integer approved_at_ms. Re-approve the timing.",
            field="approved_at_ms",
        )
    try:
        recomputed = contracts.compute_approval_revision(
            srt_hash=str(approval.get("srt_hash") or ""),
            cue_count=int(approval.get("cue_count") or 0),
            default_stem_id=approval.get("default_stem_id"),
            line_sources=approval.get("line_sources"),
            approved_at_ms=approved_at_ms,
            stem_sources=approval.get("stem_sources"),
            word_snapshot_sha256=word_snapshot_sha256,
        )
    except (TypeError, ValueError) as exc:
        raise contracts.ScenePlanError(
            "SOURCE_CHANGED",
            f"The approval record is not valid: {exc} Re-approve the timing.",
            field="approval_revision",
        )
    recorded = str(approval.get("approval_revision") or "")
    if not recorded or recomputed != recorded:
        raise contracts.ScenePlanError(
            "SOURCE_CHANGED",
            "The approval revision does not match its content (expected "
            f"{_short(recomputed)}, found {_short(recorded)}). Re-approve the timing.",
            field="approval_revision",
            expected=recomputed,
            actual=recorded,
        )


def _verify_approved_srt(
    project: str,
    approval: Dict[str, Any],
    word_snapshot: Dict[str, Any],
) -> List[Dict[str, Any]]:
    path = _resolve_project_path(project, approval.get("srt_path"))
    if not path or not os.path.isfile(path):
        raise contracts.ScenePlanError(
            "APPROVAL_STALE",
            "The approved timing SRT is missing. Re-approve the timing.",
            field="approved_srt",
        )
    try:
        with open(path, "r", encoding="utf-8-sig") as handle:
            srt_text = handle.read()
    except OSError as exc:
        raise contracts.ScenePlanError(
            "APPROVAL_STALE",
            f"The approved timing SRT is unreadable ({exc}). Re-approve the timing.",
            field="approved_srt",
        )
    actual_hash = contracts.sha256_text(srt_text)
    if actual_hash != str(approval.get("srt_hash") or ""):
        raise contracts.ScenePlanError(
            "SOURCE_CHANGED",
            "The approved timing SRT changed after approval (expected "
            f"{_short(approval.get('srt_hash'))}, found {_short(actual_hash)}). Re-approve the timing.",
            field="srt_hash",
            expected=str(approval.get("srt_hash") or ""),
            actual=actual_hash,
        )
    cues = contracts.parse_srt_cues_canonical(srt_text)
    if len(cues) != int(approval.get("cue_count") or 0) or len(cues) != len(word_snapshot.get("cues") or []):
        raise contracts.ScenePlanError(
            "SOURCE_CHANGED",
            "The approved SRT cue count no longer matches its approval record. Re-approve the timing.",
            field="cue_count",
            srt_cue_count=len(cues),
            approval_cue_count=approval.get("cue_count"),
            snapshot_cue_count=len(word_snapshot.get("cues") or []),
        )
    for position, (srt_cue, snapshot_cue) in enumerate(zip(cues, word_snapshot.get("cues") or [])):
        if (
            int(srt_cue["start_us"]) != snapshot_cue.get("start_us")
            or int(srt_cue["end_us"]) != snapshot_cue.get("end_us")
            or str(srt_cue["text"]) != str(snapshot_cue.get("text") or "")
        ):
            raise contracts.ScenePlanError(
                "SOURCE_CHANGED",
                f"The approved word snapshot does not match the approved SRT at cue {position + 1}.",
                field="approved_srt_cues",
                cue=position + 1,
            )
    return cues


def _load_audio(project: str, *, force_hash: bool = False) -> Dict[str, Any]:
    audio_path = timing_stems._active_audio_path(project, {})
    if not audio_path:
        raise contracts.ScenePlanError(
            "AUDIO_MISSING",
            "The active main audio is missing. Load the main audio before planning scenes.",
        )
    name = os.path.basename(audio_path)
    probe = timing_stems._probe_audio(audio_path) or {}
    duration = probe.get("duration_seconds")
    try:
        duration_value = float(duration) if duration is not None else 0.0
    except (TypeError, ValueError):
        duration_value = 0.0
    if not duration_value or duration_value <= 0 or not math.isfinite(duration_value):
        raise contracts.ScenePlanError(
            "AUDIO_DURATION_UNKNOWN",
            f"The main audio duration is unknown for '{name}'. Load a complete audio file.",
            audio=name,
        )
    try:
        content_hash = audio_content_sha256(audio_path, force=force_hash)
    except OSError as exc:
        raise contracts.ScenePlanError(
            "AUDIO_MISSING",
            f"The main audio could not be read ({exc}). Load the main audio before planning scenes.",
            audio=name,
        )
    sample_rate = probe.get("sample_rate")
    try:
        sample_rate = int(sample_rate) if sample_rate else None
    except (TypeError, ValueError):
        sample_rate = None
    return {
        "path": audio_path,
        "basename": name,
        "content_sha256": content_hash,
        "duration_us": contracts.seconds_to_us(duration_value),
        "sample_rate": sample_rate,
    }


# ----------------------------------------------------------------------------------------------------------------------
# Public loader
# ----------------------------------------------------------------------------------------------------------------------

def load_planned_source(project_folder: Any, *, force_audio_hash: bool = False) -> Dict[str, Any]:
    """Load and fully validate the planner ``SourceSnapshot``, or raise :class:`ScenePlanError`.

    Checks, in order: an approval exists and is not stale; the approval-bound word snapshot exists
    and hashes to the recorded value; every named stem is approvable and its current words file
    hashes to the recorded value; the content-derived approval revision recomputes; the approved SRT
    hashes and matches the snapshot's cues; the active main audio exists with a positive probed
    duration and a content hash; and the cues/words pass the accountability validation. No file is
    ever written.
    """
    project = timing_stems._project_folder(project_folder)
    manifest = timing_stems.load_manifest(project)
    approval = _approval_or_error(manifest)
    word_snapshot, word_snapshot_sha256 = _load_word_snapshot(project, approval)
    stems = _verify_stems(manifest, approval)
    _verify_stem_source_agreement(approval, word_snapshot)
    _verify_stem_word_files(stems, word_snapshot)
    _verify_approval_revision(approval, word_snapshot_sha256)
    _verify_approved_srt(project, approval, word_snapshot)
    audio = _load_audio(project, force_hash=force_audio_hash)

    duration_us = int(audio["duration_us"])
    contracts.validate_approved_word_snapshot(word_snapshot, duration_us)

    snapshot = contracts.build_source_snapshot(approval, word_snapshot, audio)
    snapshot["audio"]["path_basename"] = audio["basename"]
    return snapshot


@contextmanager
def planning_guard(project_folder: Any):
    """One in-process planner operation per project; a duplicate request raises PLANNING_IN_PROGRESS."""
    project = _project_root(project_folder)
    key = os.path.normcase(os.path.realpath(project))
    with _PLANNING_GUARD_LOCK:
        if key in _PLANNING_ACTIVE:
            raise contracts.ScenePlanError(
                "PLANNING_IN_PROGRESS",
                "A scene planning request is already running for this project.",
            )
        _PLANNING_ACTIVE.add(key)
    try:
        yield key
    finally:
        with _PLANNING_GUARD_LOCK:
            _PLANNING_ACTIVE.discard(key)


# ----------------------------------------------------------------------------------------------------------------------
# Contained project paths and atomic JSON writes
# ----------------------------------------------------------------------------------------------------------------------

def _project_root(project_folder: Any) -> str:
    return timing_stems._project_folder(project_folder)


def _contained_child(parent: str, *parts: Any) -> str:
    path = os.path.abspath(os.path.join(parent, *[str(part) for part in parts]))
    if os.path.commonpath([os.path.abspath(parent), path]) != os.path.abspath(parent):
        raise contracts.ScenePlanError("PLAN_NOT_FOUND", "The planner path escapes its project folder.", field="path")
    return path


def scene_plans_folder(project_folder: Any, create: bool = False) -> str:
    project = _project_root(project_folder)
    folder = os.path.abspath(os.path.join(project, *SCENE_PLANS_DIR_PARTS))
    if os.path.commonpath([project, folder]) != project:
        raise contracts.ScenePlanError("PLAN_NOT_FOUND", "The scene plan folder escapes the project folder.", field="path")
    if create:
        os.makedirs(folder, exist_ok=True)
    return folder


def _plans_folder(project: str, create: bool = False) -> str:
    folder = _contained_child(scene_plans_folder(project), PLANS_DIR_NAME)
    if create:
        os.makedirs(folder, exist_ok=True)
    return folder


def _tokens_folder(project: str, create: bool = False) -> str:
    folder = _contained_child(scene_plans_folder(project), APPLY_TOKENS_DIR_NAME)
    if create:
        os.makedirs(folder, exist_ok=True)
    return folder


def plan_index_path(project_folder: Any) -> str:
    return _contained_child(scene_plans_folder(project_folder), PLAN_INDEX_NAME)


def beat_cache_path(project_folder: Any) -> str:
    return _contained_child(scene_plans_folder(project_folder), BEATS_NAME)


def _assert_plan_id(plan_id: Any) -> str:
    text = str(plan_id or "")
    if not _PLAN_ID_RE.match(text):
        raise contracts.ScenePlanError(
            "PLAN_NOT_FOUND",
            f"Invalid plan id {plan_id!r}.",
            field="plan_id",
        )
    return text


def _plan_file_path(project: str, plan_id: Any) -> str:
    safe = _assert_plan_id(plan_id)
    return _contained_child(_plans_folder(project), f"{safe}.json")


def _token_file_path(project: str, nonce: Any) -> str:
    text = str(nonce or "")
    if not _TOKEN_RE.match(text):
        raise contracts.ScenePlanError(
            "APPLY_TOKEN_INVALID",
            "The apply token is malformed.",
            field="apply_token",
        )
    return _contained_child(_tokens_folder(project), f"{text}.json")


def _write_json(path: str, value: Any) -> None:
    """Atomic project-file write. Tests patch this to inject failures."""
    timing_stems._atomic_write_json(path, value)


def _read_json_file(path: str, default: Any = None) -> Any:
    return timing_stems._read_json(path, default)


# ----------------------------------------------------------------------------------------------------------------------
# Builder session helpers (session is only read; the planner never saves it)
# ----------------------------------------------------------------------------------------------------------------------

def session_path(project_folder: Any) -> str:
    return os.path.join(_project_root(project_folder), SESSION_NAME)


def read_builder_session(project_folder: Any) -> Dict[str, Any]:
    """The saved Builder session, or an empty dict when it is absent/corrupt. Read-only."""
    try:
        path = session_path(project_folder)
    except (ValueError, TypeError):
        return {}
    if not os.path.isfile(path):
        return {}
    try:
        data = _read_json_file(path, {})
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def session_save_revision(session: Dict[str, Any]) -> int:
    try:
        return int((session or {}).get("builder_save_revision") or 0)
    except (TypeError, ValueError):
        return 0


def session_timing_settings(session: Dict[str, Any]) -> Dict[str, Any]:
    settings = (session or {}).get("timing_stem_settings")
    return settings if isinstance(settings, dict) else {}


def session_timeline_markers(session: Dict[str, Any]) -> Any:
    markers = (session or {}).get("timeline_markers")
    return markers if isinstance(markers, (list, dict)) else []


def _hashable_notes(value: Any) -> Any:
    """A JSON-safe, deterministic view of Timeline Notes (floats become their decimal text)."""
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _hashable_notes(item) for key, item in sorted(value.items(), key=lambda item: str(item[0]))}
    if isinstance(value, (list, tuple)):
        return [_hashable_notes(item) for item in value]
    return str(value)


def timeline_notes_sha256(session: Dict[str, Any]) -> str:
    markers = session_timeline_markers(session)
    if not markers:
        return ""
    return contracts.sha256_canonical({
        "schema_version": contracts.SCHEMA_VERSION,
        "timeline_markers": _hashable_notes(markers),
    })


def build_session_context(guidance: Any, session: Dict[str, Any]) -> Dict[str, Any]:
    """The planner context (guidance + saved Timeline Notes) for one request."""
    return compiler.build_plan_context(guidance, timeline_notes_sha256(session))


# ----------------------------------------------------------------------------------------------------------------------
# Plan index and store
# ----------------------------------------------------------------------------------------------------------------------

def _empty_index() -> Dict[str, Any]:
    return {
        "schema_version": PLAN_STORE_SCHEMA_VERSION,
        "current_plan_id": None,
        "revision": 0,
        "plans": [],
    }


def _hex_hash(value: Any, label: str) -> str:
    text = str(value or "").lower()
    if not re.fullmatch(r"[0-9a-f]{64}", text):
        raise contracts.ScenePlanError(
            "PLAN_NOT_FOUND",
            f"The plan index is corrupt: {label} is not a SHA-256 hash.",
            field="index",
        )
    return text


def _normalize_index_entry(entry: Any) -> Dict[str, Any]:
    if not isinstance(entry, dict):
        raise contracts.ScenePlanError("PLAN_NOT_FOUND", "The plan index is corrupt: an entry is not an object.", field="index")
    try:
        plan_id = _assert_plan_id(entry.get("plan_id"))
        revision = int(entry.get("revision"))
    except (TypeError, ValueError):
        raise contracts.ScenePlanError("PLAN_NOT_FOUND", "The plan index is corrupt: a revision is not an integer.", field="index")
    if revision <= 0:
        raise contracts.ScenePlanError("PLAN_NOT_FOUND", "The plan index is corrupt: revisions must be positive.", field="index")
    status = str(entry.get("status") or "fresh")
    if status not in _PLAN_STATUSES:
        raise contracts.ScenePlanError("PLAN_NOT_FOUND", "The plan index is corrupt: unknown plan status.", field="index")
    created_at_ms = entry.get("created_at_ms")
    if created_at_ms is not None and (isinstance(created_at_ms, bool) or not isinstance(created_at_ms, int)):
        raise contracts.ScenePlanError("PLAN_NOT_FOUND", "The plan index is corrupt: created_at_ms is not an integer.", field="index")
    normalized = {
        "plan_id": plan_id,
        "revision": revision,
        "created_at_ms": created_at_ms,
        "plan_hash": _hex_hash(entry.get("plan_hash"), "plan_hash"),
        "source_snapshot_hash": _hex_hash(entry.get("source_snapshot_hash"), "source_snapshot_hash"),
        "planning_input_hash": _hex_hash(entry.get("planning_input_hash"), "planning_input_hash"),
        "status": status,
        "applied_at_ms": entry.get("applied_at_ms"),
        "applied_session_revision": entry.get("applied_session_revision"),
    }
    return normalized


def load_plan_index(project_folder: Any) -> Dict[str, Any]:
    """Read and validate ``index.json``. A missing index is empty; a corrupt one is rejected."""
    project = _project_root(project_folder)
    path = plan_index_path(project)
    if not os.path.isfile(path):
        return _empty_index()
    try:
        raw = _read_json_file(path, None)
    except (OSError, ValueError) as exc:
        raise contracts.ScenePlanError(
            "PLAN_NOT_FOUND",
            f"The plan index is unreadable ({exc}).",
            field="index",
        )
    if not isinstance(raw, dict) or raw.get("schema_version") != PLAN_STORE_SCHEMA_VERSION:
        raise contracts.ScenePlanError("PLAN_NOT_FOUND", "The plan index has an unsupported schema.", field="index")
    try:
        revision = int(raw.get("revision") or 0)
    except (TypeError, ValueError):
        raise contracts.ScenePlanError("PLAN_NOT_FOUND", "The plan index revision is not an integer.", field="index")
    if revision < 0:
        raise contracts.ScenePlanError("PLAN_NOT_FOUND", "The plan index revision is negative.", field="index")
    plans_raw = raw.get("plans")
    if not isinstance(plans_raw, list):
        raise contracts.ScenePlanError("PLAN_NOT_FOUND", "The plan index has no plans list.", field="index")
    plans = [_normalize_index_entry(entry) for entry in plans_raw]
    ids = [entry["plan_id"] for entry in plans]
    if len(ids) != len(set(ids)):
        raise contracts.ScenePlanError("PLAN_NOT_FOUND", "The plan index has duplicate plan ids.", field="index")
    revisions = [entry["revision"] for entry in plans]
    if len(revisions) != len(set(revisions)):
        raise contracts.ScenePlanError("PLAN_NOT_FOUND", "The plan index has duplicate revisions.", field="index")
    current = raw.get("current_plan_id")
    if current is not None:
        current = _assert_plan_id(current)
        if current not in ids:
            raise contracts.ScenePlanError("PLAN_NOT_FOUND", "The plan index current_plan_id is not listed.", field="index")
    plans.sort(key=lambda entry: entry["revision"])
    if revision < (plans[-1]["revision"] if plans else 0):
        raise contracts.ScenePlanError("PLAN_NOT_FOUND", "The plan index revision is behind its entries.", field="index")
    return {
        "schema_version": PLAN_STORE_SCHEMA_VERSION,
        "current_plan_id": current,
        "revision": revision,
        "plans": plans,
    }


def _plan_entry(plan: Dict[str, Any], revision: int, created_at_ms: Optional[int]) -> Dict[str, Any]:
    generation = plan.get("generation") if isinstance(plan.get("generation"), dict) else {}
    created = created_at_ms
    if created is None:
        created = generation.get("created_at_ms")
    if isinstance(created, bool) or not isinstance(created, int):
        created = int(time.time() * 1000)
    return {
        "plan_id": str(plan["plan_id"]),
        "revision": int(revision),
        "created_at_ms": int(created),
        "plan_hash": str(plan["hashes"]["plan_hash"]),
        "source_snapshot_hash": str(plan["hashes"]["source_snapshot_hash"]),
        "planning_input_hash": str(plan["hashes"]["planning_input_hash"]),
        "status": str(plan.get("status") or "fresh"),
        "applied_at_ms": plan.get("applied_at_ms"),
        "applied_session_revision": plan.get("applied_session_revision"),
    }


def _read_plan_file(project: str, plan_id: str) -> Dict[str, Any]:
    path = _plan_file_path(project, plan_id)
    if not os.path.isfile(path):
        raise contracts.ScenePlanError("PLAN_NOT_FOUND", f"The plan file for {plan_id} is missing.", plan_id=plan_id)
    try:
        plan = _read_json_file(path, None)
    except (OSError, ValueError) as exc:
        raise contracts.ScenePlanError(
            "PLAN_NOT_FOUND",
            f"The plan file for {plan_id} is unreadable ({exc}).",
            plan_id=plan_id,
        )
    if not isinstance(plan, dict):
        raise contracts.ScenePlanError("PLAN_NOT_FOUND", f"The plan file for {plan_id} is not an object.", plan_id=plan_id)
    return plan


def _verify_plan_against_entry(plan: Dict[str, Any], entry: Dict[str, Any]) -> None:
    plan_id = entry["plan_id"]
    if str(plan.get("plan_id")) != plan_id:
        raise contracts.ScenePlanError(
            "PLAN_HASH_MISMATCH",
            f"The stored plan {plan_id} names a different plan id.",
            plan_id=plan_id,
            field="plan_id",
        )
    hashes = plan.get("hashes") if isinstance(plan.get("hashes"), dict) else {}
    if str(hashes.get("plan_hash")) != entry["plan_hash"]:
        raise contracts.ScenePlanError(
            "PLAN_HASH_MISMATCH",
            f"The stored plan {plan_id} does not match the plan hash recorded in the index.",
            plan_id=plan_id,
            field="plan_hash",
        )
    if str(hashes.get("source_snapshot_hash")) != entry["source_snapshot_hash"]:
        raise contracts.ScenePlanError(
            "PLAN_HASH_MISMATCH",
            f"The stored plan {plan_id} has a different source snapshot hash than the index.",
            plan_id=plan_id,
            field="source_snapshot_hash",
        )
    if str(hashes.get("planning_input_hash")) != entry["planning_input_hash"]:
        raise contracts.ScenePlanError(
            "PLAN_HASH_MISMATCH",
            f"The stored plan {plan_id} has a different planning input hash than the index.",
            plan_id=plan_id,
            field="planning_input_hash",
        )
    if str(plan.get("status") or "fresh") != entry["status"]:
        raise contracts.ScenePlanError(
            "PLAN_HASH_MISMATCH",
            f"The stored plan {plan_id} status does not match the index.",
            plan_id=plan_id,
            field="status",
        )
    try:
        compiler.validate_compiled_plan(plan)
    except contracts.ScenePlanError as exc:
        raise contracts.ScenePlanError(
            "PLAN_HASH_MISMATCH",
            f"The stored plan {plan_id} failed validation: {exc}",
            plan_id=plan_id,
            field="plan",
            reason=exc.code,
        )


def load_plan(project_folder: Any, plan_id: Any) -> Dict[str, Any]:
    """Load a plan only when it has an index entry and its hashes validate."""
    project = _project_root(project_folder)
    safe_id = _assert_plan_id(plan_id)
    index = load_plan_index(project)
    entry = next((item for item in index["plans"] if item["plan_id"] == safe_id), None)
    if entry is None:
        raise contracts.ScenePlanError("PLAN_NOT_FOUND", f"No plan named {safe_id} is stored.", plan_id=safe_id)
    plan = _read_plan_file(project, safe_id)
    _verify_plan_against_entry(plan, entry)
    try:
        plan_revision = int(plan.get("revision"))
    except (TypeError, ValueError):
        raise contracts.ScenePlanError(
            "PLAN_HASH_MISMATCH",
            f"The stored plan {safe_id} has no integer revision.",
            plan_id=safe_id,
            field="revision",
        )
    if plan_revision != int(entry["revision"]):
        raise contracts.ScenePlanError(
            "PLAN_HASH_MISMATCH",
            f"The stored plan {safe_id} revision does not match the index.",
            plan_id=safe_id,
            field="revision",
        )
    return plan


def list_plan_summaries(project_folder: Any) -> List[Dict[str, Any]]:
    return list(load_plan_index(project_folder)["plans"])


def current_plan(project_folder: Any) -> Optional[Dict[str, Any]]:
    index = load_plan_index(project_folder)
    if not index["current_plan_id"]:
        return None
    return load_plan(project_folder, index["current_plan_id"])


def _retained_plan_entries(entries: List[Dict[str, Any]], current_plan_id: Optional[str]) -> List[Dict[str, Any]]:
    ordered = sorted(entries, key=lambda entry: entry["revision"], reverse=True)
    if not ordered:
        return []
    keep_ids = set()
    if current_plan_id:
        keep_ids.add(current_plan_id)
    elif ordered:
        keep_ids.add(ordered[0]["plan_id"])
    non_current = [entry for entry in ordered if entry["plan_id"] not in keep_ids]
    keep_ids.update(entry["plan_id"] for entry in non_current[:PLAN_RETENTION_COUNT])
    # Applied plans are never discarded by retention; they are the audit trail of an apply.
    keep_ids.update(entry["plan_id"] for entry in ordered if entry["status"] == "applied")
    return [entry for entry in ordered if entry["plan_id"] in keep_ids]


def _cleanup_pruned_plans(project: str, pruned: List[Dict[str, Any]], now_ms: int) -> None:
    for entry in pruned:
        try:
            path = _plan_file_path(project, entry["plan_id"])
            if os.path.isfile(path):
                os.unlink(path)
        except OSError:
            pass
    try:
        remaining = {entry["plan_id"] for entry in load_plan_index(project)["plans"]}
    except contracts.ScenePlanError:
        remaining = set()
    cleanup_apply_tokens(project, now_ms=now_ms, keep_plan_ids=remaining)


def next_plan_identity(
    project_folder: Any,
    *,
    now_ms: Optional[int] = None,
    token: Optional[str] = None,
) -> Dict[str, Any]:
    """Allocate a plan id and advisory next revision before compiling.

    The wall-clock/random plan id is generation metadata: it is not part of any canonical hash. The
    store assigns the final monotonic revision when the plan is actually committed.
    """
    project = _project_root(project_folder)
    index = load_plan_index(project)
    suffix = str(token or secrets.token_hex(4))
    if not re.fullmatch(r"[A-Za-z0-9]{4,32}", suffix):
        raise contracts.ScenePlanError("COMPILE_INVALID", "The plan id token is malformed.", field="token")
    created = int(now_ms if now_ms is not None else time.time() * 1000)
    return {
        "plan_id": f"plan_{created}_{suffix}",
        "revision": int(index["revision"]) + 1,
        "created_at_ms": created,
    }


def store_plan(
    project_folder: Any,
    plan: Any,
    *,
    created_at_ms: Optional[int] = None,
    now_ms: Optional[int] = None,
) -> Dict[str, Any]:
    """Atomically store one compiled plan and commit a new monotonic index revision.

    The plan file is written first; ``index.json`` is the commit marker and is written last. A failed
    index write leaves an orphan plan file that is ignored by every reader. The stored revision is
    assigned by the store; the plan hash never depends on it.
    """
    project = _project_root(project_folder)
    if not isinstance(plan, dict):
        raise contracts.ScenePlanError("COMPILE_INVALID", "Only a compiled plan object can be stored.")
    plan_copy = copy.deepcopy(plan)
    plan_id = _assert_plan_id(plan_copy.get("plan_id"))
    try:
        compiler.validate_compiled_plan(plan_copy)
    except contracts.ScenePlanError as exc:
        raise contracts.ScenePlanError(
            "COMPILE_INVALID",
            f"The plan cannot be stored because it is invalid: {exc}",
            reason=exc.code,
        )
    now = int(now_ms if now_ms is not None else time.time() * 1000)
    with timing_stems._project_lock(project):
        index = load_plan_index(project)
        existing_entry = next((entry for entry in index["plans"] if entry["plan_id"] == plan_id), None)
        if existing_entry is not None:
            existing_plan = _read_plan_file(project, plan_id)
            _verify_plan_against_entry(existing_plan, existing_entry)
            if str(existing_plan["hashes"]["plan_hash"]) != str(plan_copy["hashes"]["plan_hash"]):
                raise contracts.ScenePlanError(
                    "PLAN_HASH_MISMATCH",
                    f"A different plan already uses plan id {plan_id}.",
                    plan_id=plan_id,
                    field="plan_hash",
                )
            return {
                "ok": True,
                "stored": False,
                "plan_id": plan_id,
                "revision": int(existing_entry["revision"]),
                "plan_hash": existing_entry["plan_hash"],
                "entry": existing_entry,
            }
        next_revision = max(
            int(index["revision"]),
            max((int(entry["revision"]) for entry in index["plans"]), default=0),
        ) + 1
        plan_copy["revision"] = next_revision
        # Orphan adoption: the same plan file may exist without an index entry after a failed commit.
        plan_path = _plan_file_path(project, plan_id)
        if os.path.isfile(plan_path):
            orphan = _read_plan_file(project, plan_id)
            if str((orphan.get("hashes") or {}).get("plan_hash")) != str(plan_copy["hashes"]["plan_hash"]):
                raise contracts.ScenePlanError(
                    "PLAN_HASH_MISMATCH",
                    f"An orphan plan file already uses plan id {plan_id} with different content.",
                    plan_id=plan_id,
                    field="plan_hash",
                )
        generation = plan_copy.get("generation") if isinstance(plan_copy.get("generation"), dict) else {}
        entry_created = created_at_ms
        if entry_created is None and isinstance(generation.get("created_at_ms"), int):
            entry_created = int(generation["created_at_ms"])
        entry = _plan_entry(plan_copy, next_revision, entry_created if entry_created is not None else now)
        if entry["status"] not in _PLAN_STATUSES:
            raise contracts.ScenePlanError("COMPILE_INVALID", "The plan status is not fresh, stale or applied.")
        _plans_folder(project, create=True)
        _write_json(plan_path, plan_copy)
        index["plans"].append(entry)
        index["revision"] = next_revision
        index["current_plan_id"] = plan_id
        keep = _retained_plan_entries(index["plans"], plan_id)
        keep_ids = {item["plan_id"] for item in keep}
        pruned = [item for item in index["plans"] if item["plan_id"] not in keep_ids]
        index["plans"] = sorted(keep, key=lambda item: item["revision"])
        _write_json(plan_index_path(project), index)
        _cleanup_pruned_plans(project, pruned, now)
    return {
        "ok": True,
        "stored": True,
        "plan_id": plan_id,
        "revision": next_revision,
        "plan_hash": entry["plan_hash"],
        "entry": entry,
        "pruned_plan_ids": [item["plan_id"] for item in pruned],
    }


def mark_plan_status(
    project_folder: Any,
    plan_id: Any,
    status: str,
    *,
    applied_at_ms: Optional[int] = None,
    applied_session_revision: Optional[int] = None,
) -> Dict[str, Any]:
    """Update one stored plan's status and its index summary atomically (plan file first)."""
    if status not in _PLAN_STATUSES:
        raise contracts.ScenePlanError("COMPILE_INVALID", "Unknown plan status.")
    project = _project_root(project_folder)
    safe_id = _assert_plan_id(plan_id)
    with timing_stems._project_lock(project):
        index = load_plan_index(project)
        entry = next((item for item in index["plans"] if item["plan_id"] == safe_id), None)
        if entry is None:
            raise contracts.ScenePlanError("PLAN_NOT_FOUND", f"No plan named {safe_id} is stored.", plan_id=safe_id)
        plan = _read_plan_file(project, safe_id)
        _verify_plan_against_entry(plan, entry)
        previous_plan = copy.deepcopy(plan)
        previous_index = copy.deepcopy(index)
        plan["status"] = status
        plan["applied_at_ms"] = applied_at_ms
        plan["applied_session_revision"] = applied_session_revision
        entry["status"] = status
        entry["applied_at_ms"] = applied_at_ms
        entry["applied_session_revision"] = applied_session_revision
        plan_path = _plan_file_path(project, safe_id)
        index_path = plan_index_path(project)
        try:
            _write_json(plan_path, plan)
            _write_json(index_path, index)
        except Exception:
            # Plan file and index are two files but one logical status. If the second write fails,
            # restore both so a later load never sees a plan/index status mismatch.
            for path, value in ((plan_path, previous_plan), (index_path, previous_index)):
                try:
                    _write_json(path, value)
                except Exception as restore_exc:
                    print(f"[VRGDG Scene Planner] plan status rollback failed for {os.path.basename(path)}: {restore_exc}")
            raise
    return {"ok": True, "plan_id": safe_id, "status": status, "entry": entry}


# ----------------------------------------------------------------------------------------------------------------------
# Planner-owned beat cache (identity = main-audio SHA-256 + probed duration)
# ----------------------------------------------------------------------------------------------------------------------

def load_beat_cache(project_folder: Any) -> Optional[Dict[str, Any]]:
    """The stored beat cache, or ``None`` when absent/corrupt/wrong schema. Read-only."""
    path = beat_cache_path(project_folder)
    if not os.path.isfile(path):
        return None
    try:
        entry = _read_json_file(path, None)
    except (OSError, ValueError):
        return None
    if not isinstance(entry, dict) or entry.get("schema_version") != PLAN_STORE_SCHEMA_VERSION:
        return None
    if not isinstance(entry.get("audio_sha256"), str) or not entry.get("audio_sha256"):
        return None
    if isinstance(entry.get("duration_us"), bool) or not isinstance(entry.get("duration_us"), int):
        return None
    beats = entry.get("beats_us")
    if not isinstance(beats, list) or any(isinstance(value, bool) or not isinstance(value, int) for value in beats):
        return None
    if not beats:
        return None
    if any(value < 0 or value > int(entry["duration_us"]) for value in beats):
        return None
    return entry


def save_beat_cache(project_folder: Any, entry: Dict[str, Any]) -> Dict[str, Any]:
    path = beat_cache_path(project_folder)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    _write_json(path, entry)
    return entry


def clear_beat_cache(project_folder: Any) -> None:
    try:
        path = beat_cache_path(project_folder)
        if os.path.isfile(path):
            os.unlink(path)
    except (OSError, ValueError):
        pass


def _resolve_audio_identity(
    project: str,
    audio_path: Optional[str] = None,
    audio_sha256: Optional[str] = None,
    duration_us: Optional[int] = None,
) -> Dict[str, Any]:
    path = str(audio_path or "").strip() or timing_stems._active_audio_path(project, {})
    if not path or not os.path.isfile(path):
        raise contracts.ScenePlanError(
            "AUDIO_MISSING",
            "The active main audio is missing. Load the main audio before planning scenes.",
        )
    probe = timing_stems._probe_audio(path) or {}
    seconds = probe.get("duration_seconds")
    try:
        seconds = float(seconds) if seconds is not None else 0.0
    except (TypeError, ValueError):
        seconds = 0.0
    if not seconds or seconds <= 0 or not math.isfinite(seconds):
        raise contracts.ScenePlanError(
            "AUDIO_DURATION_UNKNOWN",
            "The main audio duration is unknown. Load a complete audio file.",
            audio=os.path.basename(path),
        )
    resolved_duration_us = int(duration_us) if duration_us is not None else contracts.seconds_to_us(seconds)
    resolved_hash = str(audio_sha256 or "").strip() or audio_content_sha256(path)
    return {
        "path": path,
        "basename": os.path.basename(path),
        "duration_seconds": seconds,
        "duration_us": resolved_duration_us,
        "audio_sha256": resolved_hash,
    }


def _analyze_beats(audio_path: str, duration_seconds: float) -> Dict[str, Any]:
    """Adapter to the existing audio analysis. Tests mock this function; no real analysis runs here."""
    from .audio import _estimate_beats_from_audio, _read_audio_peaks

    peaks = _read_audio_peaks(audio_path, 1600) or {}
    beats, tempo_bpm = _estimate_beats_from_audio(
        audio_path,
        peaks.get("peaks", []),
        peaks.get("duration", duration_seconds),
        include_tempo=True,
    )
    return {"beats": beats or [], "tempo_bpm": tempo_bpm, "source": "audio_analysis"}


def _coerce_tempo(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return round(number, 6) if math.isfinite(number) else None


def load_planning_beats(
    project_folder: Any,
    *,
    use_beats: bool = True,
    audio_path: Optional[str] = None,
    audio_sha256: Optional[str] = None,
    duration_us: Optional[int] = None,
    analyze: bool = True,
    now_ms: Optional[int] = None,
) -> Dict[str, Any]:
    """Return identity-bound beats for planning, reusing the cache only on exact identity match.

    ``analyze=False`` never runs audio analysis (the state route). A cache miss then returns
    ``beat_status: "unknown"`` so the caller can treat the beat input as unverified. Analysis
    failure/empty results are non-blocking: ``beat_status: "unavailable"`` with a warning and no
    beats. ``use_beats=False`` skips both cache and analysis.
    """
    project = _project_root(project_folder)
    if not use_beats:
        return {
            "use_beats": False,
            "beat_status": "disabled",
            "beats_us": [],
            "tempo_bpm": None,
            "source": "",
            "warning": "",
            "audio_sha256": None,
            "duration_us": None,
            "cached": False,
        }
    identity = _resolve_audio_identity(project, audio_path, audio_sha256, duration_us)
    cache = load_beat_cache(project)
    if (
        cache
        and cache.get("audio_sha256") == identity["audio_sha256"]
        and int(cache.get("duration_us") or -1) == int(identity["duration_us"])
    ):
        return {
            "use_beats": True,
            "beat_status": "cached",
            "beats_us": sorted(int(value) for value in cache["beats_us"]),
            "tempo_bpm": _coerce_tempo(cache.get("tempo_bpm")),
            "source": str(cache.get("source") or "cache"),
            "warning": "",
            "audio_sha256": identity["audio_sha256"],
            "duration_us": identity["duration_us"],
            "cached": True,
        }
    if not analyze:
        return {
            "use_beats": True,
            "beat_status": "unknown",
            "beats_us": [],
            "tempo_bpm": None,
            "source": "",
            "warning": "No identity-bound beat analysis is cached for the current main audio.",
            "audio_sha256": identity["audio_sha256"],
            "duration_us": identity["duration_us"],
            "cached": False,
        }
    try:
        result = _analyze_beats(identity["path"], identity["duration_seconds"]) or {}
    except Exception as exc:
        return {
            "use_beats": True,
            "beat_status": "unavailable",
            "beats_us": [],
            "tempo_bpm": None,
            "source": "",
            "warning": f"Beat analysis failed ({exc}); planning continues with SRT/word cuts only.",
            "audio_sha256": identity["audio_sha256"],
            "duration_us": identity["duration_us"],
            "cached": False,
        }
    raw_beats = result.get("beats") if isinstance(result, dict) else result
    beats_us: List[int] = []
    try:
        for value in raw_beats or []:
            if value is None:
                continue
            time_us = contracts.seconds_to_us(value)
            if 0 <= time_us <= identity["duration_us"]:
                beats_us.append(time_us)
    except (TypeError, ValueError) as exc:
        return {
            "use_beats": True,
            "beat_status": "unavailable",
            "beats_us": [],
            "tempo_bpm": None,
            "source": "",
            "warning": f"Beat analysis returned unusable times ({exc}); planning continues with SRT/word cuts only.",
            "audio_sha256": identity["audio_sha256"],
            "duration_us": identity["duration_us"],
            "cached": False,
        }
    beats_us = sorted(set(beats_us))
    if not beats_us:
        return {
            "use_beats": True,
            "beat_status": "unavailable",
            "beats_us": [],
            "tempo_bpm": _coerce_tempo(result.get("tempo_bpm") if isinstance(result, dict) else None),
            "source": "",
            "warning": "Beat analysis returned no beats; planning continues with SRT/word cuts only.",
            "audio_sha256": identity["audio_sha256"],
            "duration_us": identity["duration_us"],
            "cached": False,
        }
    tempo = _coerce_tempo(result.get("tempo_bpm") if isinstance(result, dict) else None)
    entry = {
        "schema_version": PLAN_STORE_SCHEMA_VERSION,
        "audio_sha256": identity["audio_sha256"],
        "duration_us": identity["duration_us"],
        "beats_us": beats_us,
        "tempo_bpm": tempo,
        "source": str((result.get("source") if isinstance(result, dict) else "") or "audio_analysis"),
        "created_at_ms": int(now_ms if now_ms is not None else time.time() * 1000),
    }
    warning = ""
    try:
        save_beat_cache(project, entry)
    except OSError as exc:
        warning = f"The beat analysis was used but could not be cached ({exc})."
    return {
        "use_beats": True,
        "beat_status": "used",
        "beats_us": beats_us,
        "tempo_bpm": tempo,
        "source": entry["source"],
        "warning": warning,
        "audio_sha256": identity["audio_sha256"],
        "duration_us": identity["duration_us"],
        "cached": False,
    }


# ----------------------------------------------------------------------------------------------------------------------
# Apply-time catalog rebuild / comparison hook (closes the Epic 2 catalog_hash-only limitation)
# ----------------------------------------------------------------------------------------------------------------------

def rebuild_catalog_for_plan(
    plan: Dict[str, Any],
    snapshot: Dict[str, Any],
    *,
    beats_us: Optional[Iterable[int]] = None,
    use_beats: Optional[bool] = None,
) -> Dict[str, Any]:
    """Rebuild the legal-cut catalog from the current inputs and require the plan's catalog hash.

    Epic 2 stores only ``catalog_hash`` in the plan, so the compiler alone cannot prove the selected
    boundaries came from the original catalog. Apply/commit should call this hook with the current
    source snapshot and beat inputs: a rebuilt catalog whose hash differs marks the plan stale.
    """
    planning_input = plan.get("planning_input") if isinstance(plan.get("planning_input"), dict) else {}
    settings = planning_input.get("settings")
    if not isinstance(settings, dict):
        raise contracts.ScenePlanError("PLAN_STALE", "The stored plan has no duration settings.", field="settings")
    toggle = bool(planning_input.get("use_beats")) if use_beats is None else bool(use_beats)
    beats = [] if not toggle else list(beats_us or [])
    if toggle and beats_us is None:
        raise contracts.ScenePlanError(
            "PLAN_STALE",
            "The plan used beats, but the current beat inputs were not supplied for the catalog rebuild.",
            field="beats",
        )
    catalog = compiler.build_legal_catalog(snapshot, settings, beats, use_beats=toggle)
    expected = str(planning_input.get("catalog_hash") or "")
    if str(catalog.get("catalog_hash")) != expected:
        raise contracts.ScenePlanError(
            "PLAN_STALE",
            "The rebuilt legal-cut catalog no longer matches the plan's catalog hash.",
            field="catalog_hash",
            plan=_short(expected),
            current=_short(catalog.get("catalog_hash")),
        )
    return catalog


def load_and_rebuild_catalog(
    project_folder: Any,
    plan: Dict[str, Any],
    *,
    beats_us: Optional[Iterable[int]] = None,
    analyze_beats: bool = True,
    guidance: Any = None,
    force_audio_hash: bool = False,
) -> Dict[str, Any]:
    """Load the current source, obtain current beats (cache/analysis), rebuild and compare the catalog."""
    project = _project_root(project_folder)
    snapshot = load_planned_source(project, force_audio_hash=force_audio_hash)
    planning_input = plan.get("planning_input") if isinstance(plan.get("planning_input"), dict) else {}
    toggle = bool(planning_input.get("use_beats"))
    current_beats: List[int] = []
    beat_result: Dict[str, Any] = {"use_beats": toggle, "beat_status": "disabled", "beats_us": [], "warning": ""}
    if toggle:
        if beats_us is None:
            beat_result = load_planning_beats(
                project,
                use_beats=True,
                audio_sha256=str((snapshot.get("audio") or {}).get("content_sha256") or ""),
                duration_us=int((snapshot.get("audio") or {}).get("duration_us") or 0),
                analyze=analyze_beats,
            )
            if beat_result.get("beat_status") not in ("cached", "used"):
                plan_beats_hash = str(planning_input.get("beats_sha256") or "")
                if plan_beats_hash != compiler.beats_sha256([]):
                    raise contracts.ScenePlanError(
                        "PLAN_STALE",
                        "The plan's beat inputs cannot be confirmed for the current audio.",
                        field="beats",
                        reason=beat_result.get("beat_status"),
                    )
                current_beats = []
            else:
                current_beats = list(beat_result.get("beats_us") or [])
        else:
            current_beats = sorted(set(int(value) for value in beats_us))
    catalog = rebuild_catalog_for_plan(plan, snapshot, beats_us=current_beats, use_beats=toggle)
    return {
        "catalog": catalog,
        "source_snapshot": snapshot,
        "beats_us": current_beats,
        "beat_result": beat_result,
        "context": build_session_context(guidance if guidance is not None else _plan_guidance(plan), read_builder_session(project)),
    }


# ----------------------------------------------------------------------------------------------------------------------
# Hard/soft freshness
# ----------------------------------------------------------------------------------------------------------------------

def _plan_guidance(plan: Dict[str, Any]) -> str:
    context = plan.get("context") if isinstance(plan.get("context"), dict) else {}
    return str(context.get("guidance") or "")


def _plan_context_value(plan: Dict[str, Any], key: str) -> str:
    context = plan.get("context") if isinstance(plan.get("context"), dict) else {}
    return str(context.get(key) or "")


def _hard_change(field: str, message: str, plan_value: Any = None, current_value: Any = None) -> Dict[str, Any]:
    change = {"field": field, "message": message}
    if plan_value is not None:
        change["plan"] = _short(plan_value)
    if current_value is not None:
        change["current"] = _short(current_value)
    return change


def _soft_change(field: str, message: str, plan_value: Any = None, current_value: Any = None) -> Dict[str, Any]:
    change = {"field": field, "message": message}
    if plan_value is not None:
        change["plan"] = _short(plan_value)
    if current_value is not None:
        change["current"] = _short(current_value)
    return change


def evaluate_freshness(
    project_folder: Any,
    plan: Any,
    *,
    guidance: Any = None,
    use_beats: Optional[bool] = None,
    beats_us: Optional[Iterable[int]] = None,
    force_audio_hash: bool = False,
) -> Dict[str, Any]:
    """Evaluate every hard-stale input and the visible soft-context drift for one stored plan.

    Hard changes disable apply. Guidance/Timeline Notes drift is returned as ``soft_changes`` and does
    not change ``status``. The current source snapshot is fully revalidated; the catalog is rebuilt
    and the plan is recompiled with the current compiler version so a stale catalog/compiler output
    cannot be applied. No file is written and no audio analysis runs unless the caller supplied beats;
    a missing identity-bound beat cache is a hard ``beats`` change.
    """
    project = _project_root(project_folder)
    if isinstance(plan, str):
        plan = load_plan(project, plan)
    if not isinstance(plan, dict):
        raise contracts.ScenePlanError("PLAN_NOT_FOUND", "A stored plan is required for freshness evaluation.")
    try:
        compiler.validate_compiled_plan(plan)
    except contracts.ScenePlanError as exc:
        raise contracts.ScenePlanError("PLAN_HASH_MISMATCH", f"The stored plan is invalid: {exc}", reason=exc.code)

    session = read_builder_session(project)
    hard: List[Dict[str, Any]] = []
    soft: List[Dict[str, Any]] = []
    seen_hard = set()

    def add_hard(change: Dict[str, Any]) -> None:
        if change["field"] not in seen_hard:
            seen_hard.add(change["field"])
            hard.append(change)

    if str(plan.get("status") or "fresh") == "stale":
        add_hard(_hard_change("status", "The stored plan is marked stale.", "stale", "stale"))

    source_snapshot: Optional[Dict[str, Any]] = None
    source_error: Optional[contracts.ScenePlanError] = None
    try:
        source_snapshot = load_planned_source(project, force_audio_hash=force_audio_hash)
    except contracts.ScenePlanError as exc:
        source_error = exc
        add_hard(_hard_change("source", f"The approved source is no longer usable: {exc}", None, exc.code))

    plan_approval = (plan.get("source_snapshot") or {}).get("approval") if isinstance(plan.get("source_snapshot"), dict) else {}
    plan_audio = (plan.get("source_snapshot") or {}).get("audio") if isinstance(plan.get("source_snapshot"), dict) else {}
    source_hash = str((plan.get("hashes") or {}).get("source_snapshot_hash") or "")
    if source_snapshot is not None:
        current_source_hash = contracts.source_snapshot_hash(source_snapshot)
        if current_source_hash != source_hash:
            add_hard(_hard_change("source_snapshot_hash", "The source snapshot changed since the plan was made.", source_hash, current_source_hash))
        current_approval = source_snapshot.get("approval") or {}
        current_audio = source_snapshot.get("audio") or {}
        for field in ("revision", "srt_hash", "cue_count", "word_snapshot_sha256"):
            if str((plan_approval or {}).get(field)) != str(current_approval.get(field)):
                add_hard(_hard_change(
                    f"approval.{field}",
                    f"The approval {field.replace('_', ' ')} changed since the plan was made.",
                    str((plan_approval or {}).get(field) or ""),
                    str(current_approval.get(field) or ""),
                ))
        for field in ("content_sha256", "duration_us"):
            if str((plan_audio or {}).get(field)) != str(current_audio.get(field)):
                add_hard(_hard_change(
                    f"audio.{field}",
                    f"The main audio {field.replace('_', ' ')} changed since the plan was made.",
                    str((plan_audio or {}).get(field) or ""),
                    str(current_audio.get(field) or ""),
                ))

    plan_settings = (plan.get("planning_input") or {}).get("settings") if isinstance(plan.get("planning_input"), dict) else None
    try:
        if (plan.get("generation") or {}).get("narrative_scenes") is True:
            current_settings = compiler.narrative_settings(source_snapshot) if source_snapshot else None
        else:
            current_settings = compiler.normalize_scene_settings(session_timing_settings(session))
    except contracts.ScenePlanError as exc:
        add_hard(_hard_change("settings", f"The saved duration settings are invalid: {exc}", None, exc.code))
        current_settings = None
    if isinstance(plan_settings, dict) and current_settings is not None and dict(plan_settings) != current_settings:
        add_hard(_hard_change(
            "settings",
            "The saved duration settings changed since the plan was made.",
            contracts.sha256_canonical(dict(plan_settings)),
            contracts.sha256_canonical(current_settings),
        ))

    plan_toggle = bool((plan.get("planning_input") or {}).get("use_beats"))
    current_toggle = plan_toggle if use_beats is None else bool(use_beats)
    if current_toggle != plan_toggle:
        add_hard(_hard_change("use_beats", "The musical beat toggle changed since the plan was made.", plan_toggle, current_toggle))

    current_beats: List[int] = []
    beats_known = False
    if not current_toggle:
        beats_known = True
    elif beats_us is not None:
        current_beats = sorted(set(int(value) for value in beats_us))
        beats_known = True
    else:
        try:
            beat_result = load_planning_beats(
                project,
                use_beats=True,
                audio_sha256=str((source_snapshot or {}).get("audio", {}).get("content_sha256") or "") or None,
                duration_us=int(((source_snapshot or {}).get("audio") or {}).get("duration_us") or 0) or None,
                analyze=False,
            )
        except Exception as exc:
            beat_result = {"beat_status": "unavailable", "warning": str(exc), "beats_us": []}
        if beat_result.get("beat_status") in ("cached", "used"):
            current_beats = list(beat_result.get("beats_us") or [])
            beats_known = True
        else:
            # A plan generated while analysis was unavailable is legitimately SRT-only. It stays
            # fresh until beats actually appear for this audio; a previously beat-bound plan does not.
            plan_beats_hash_for_empty = str((plan.get("planning_input") or {}).get("beats_sha256") or "")
            if plan_beats_hash_for_empty == compiler.beats_sha256([]):
                current_beats = []
                beats_known = True
            else:
                add_hard(_hard_change(
                    "beats",
                    "No identity-bound beat analysis is available for the current main audio.",
                    None,
                    beat_result.get("beat_status"),
                ))
    plan_beats_hash = str((plan.get("planning_input") or {}).get("beats_sha256") or "")
    current_beats_hash = compiler.beats_sha256(current_beats) if beats_known else None
    if beats_known and current_beats_hash != plan_beats_hash:
        add_hard(_hard_change("beats_sha256", "The beat input changed since the plan was made.", plan_beats_hash, current_beats_hash))

    rebuilt_catalog: Optional[Dict[str, Any]] = None
    recompiled: Optional[Dict[str, Any]] = None
    if source_snapshot is not None and current_settings is not None and beats_known:
        try:
            rebuilt_catalog = compiler.build_legal_catalog(source_snapshot, current_settings, current_beats, use_beats=current_toggle)
        except contracts.ScenePlanError as exc:
            add_hard(_hard_change("catalog", f"The legal-cut catalog cannot be rebuilt: {exc}", None, exc.code))
        if rebuilt_catalog is not None:
            plan_catalog_hash = str((plan.get("planning_input") or {}).get("catalog_hash") or "")
            if str(rebuilt_catalog.get("catalog_hash")) != plan_catalog_hash:
                add_hard(_hard_change(
                    "catalog_hash",
                    "The legal-cut catalog changed since the plan was made.",
                    plan_catalog_hash,
                    rebuilt_catalog.get("catalog_hash"),
                ))
            selection = plan.get("selection") if isinstance(plan.get("selection"), dict) else {}
            strict_selection = {"cut_ids": selection.get("cut_ids")}
            try:
                recompiled = compiler.compile_plan(
                    source_snapshot,
                    current_settings,
                    current_beats,
                    strict_selection,
                    compiler_version=compiler.COMPILER_VERSION,
                    catalog=rebuilt_catalog,
                    plan_id=plan.get("plan_id"),
                    revision=plan.get("revision"),
                    generation=plan.get("generation"),
                    context=plan.get("context"),
                    status=plan.get("status") or "fresh",
                )
            except contracts.ScenePlanError as exc:
                add_hard(_hard_change("compiler_output", f"The plan no longer compiles: {exc}", None, exc.code))
            if recompiled is not None:
                plan_hashes = plan.get("hashes") if isinstance(plan.get("hashes"), dict) else {}
                for field in ("planning_input_hash", "compiled_output_hash", "plan_hash"):
                    if str(plan_hashes.get(field)) != str((recompiled.get("hashes") or {}).get(field)):
                        add_hard(_hard_change(
                            field,
                            f"The recomputed {field.replace('_', ' ')} differs from the stored plan.",
                            str(plan_hashes.get(field) or ""),
                            str((recompiled.get("hashes") or {}).get(field) or ""),
                        ))

    plan_guidance = _plan_guidance(plan)
    current_guidance = plan_guidance if guidance is None else str(guidance or "")
    if contracts.sha256_text(current_guidance) != str(_plan_context_value(plan, "guidance_sha256")):
        soft.append(_soft_change(
            "guidance",
            "Guidance changed since this plan was generated; regenerate to use the new context.",
            _plan_context_value(plan, "guidance_sha256"),
            contracts.sha256_text(current_guidance),
        ))
    current_notes_hash = timeline_notes_sha256(session)
    if current_notes_hash != str(_plan_context_value(plan, "timeline_notes_sha256")):
        soft.append(_soft_change(
            "timeline_notes",
            "Saved Timeline Notes changed since this plan was generated; regenerate to use the new context.",
            _plan_context_value(plan, "timeline_notes_sha256"),
            current_notes_hash,
        ))
    current_context = compiler.build_plan_context(current_guidance, current_notes_hash)

    return {
        "status": "stale" if hard else "fresh",
        "hard_changes": hard,
        "soft_changes": soft,
        "plan_id": plan.get("plan_id"),
        "revision": plan.get("revision"),
        "source_snapshot_hash": (
            contracts.source_snapshot_hash(source_snapshot) if source_snapshot is not None else None
        ),
        "planning_input_hash": str((recompiled or {}).get("hashes", {}).get("planning_input_hash") or ""),
        "compiled_output_hash": str((recompiled or {}).get("hashes", {}).get("compiled_output_hash") or ""),
        "catalog_hash": str((rebuilt_catalog or {}).get("catalog_hash") or ""),
        "beats_sha256": current_beats_hash or "",
        "context_hash": current_context.get("context_hash"),
        "context": current_context,
    }


def assert_plan_applyable(
    project_folder: Any,
    plan: Any,
    *,
    guidance: Any = None,
    use_beats: Optional[bool] = None,
    beats_us: Optional[Iterable[int]] = None,
    force_audio_hash: bool = False,
) -> Dict[str, Any]:
    """Raise ``PLAN_STALE`` on any hard change or stored stale status; soft drift still passes."""
    if isinstance(plan, str):
        plan = load_plan(project_folder, plan)
    if str(plan.get("status") or "fresh") == "applied":
        raise contracts.ScenePlanError("PLAN_STALE", "The plan has already been applied.", plan_id=(plan or {}).get("plan_id"))
    evaluation = evaluate_freshness(
        project_folder,
        plan,
        guidance=guidance,
        use_beats=use_beats,
        beats_us=beats_us,
        force_audio_hash=force_audio_hash,
    )
    if evaluation["status"] != "fresh" or evaluation["hard_changes"]:
        raise contracts.ScenePlanError(
            "PLAN_STALE",
            "The plan cannot be applied because its source or planning input changed.",
            changes=evaluation["hard_changes"],
        )
    return evaluation


def refresh_plan_status(
    project_folder: Any,
    plan_id: Any,
    *,
    guidance: Any = None,
    use_beats: Optional[bool] = None,
    beats_us: Optional[Iterable[int]] = None,
    force_audio_hash: bool = False,
) -> Dict[str, Any]:
    """Evaluate a stored plan and persist a ``stale`` status when any hard input changed."""
    project = _project_root(project_folder)
    plan = load_plan(project, plan_id)
    evaluation = evaluate_freshness(
        project,
        plan,
        guidance=guidance,
        use_beats=use_beats,
        beats_us=beats_us,
        force_audio_hash=force_audio_hash,
    )
    if evaluation["status"] == "stale" and str(plan.get("status")) != "stale":
        mark_plan_status(project, plan["plan_id"], "stale")
    return evaluation


# ----------------------------------------------------------------------------------------------------------------------
# Scene/session fingerprints and one-time apply tokens
# ----------------------------------------------------------------------------------------------------------------------

def _cue_map_time_us(entry: Dict[str, Any], us_key: str, seconds_key: str) -> Optional[int]:
    value = entry.get(us_key)
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    seconds = entry.get(seconds_key)
    if seconds is None:
        return None
    try:
        return contracts.seconds_to_us(seconds)
    except (TypeError, ValueError):
        return None


def _canonical_overlay_list(value: Any) -> List[str]:
    items = value if isinstance(value, list) else []
    canonical = [
        json.dumps(item, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)
        for item in items
    ]
    return sorted(canonical)


def _overlay_track(value: Any) -> Dict[str, Any]:
    return dict(value) if isinstance(value, dict) else {}


def overlay_state(session: Dict[str, Any]) -> Dict[str, Any]:
    """The full reviewed overlay state: clips, track, layer track and layers."""
    session = session if isinstance(session, dict) else {}
    return {
        "overlay_segments": _canonical_overlay_list(session.get("overlay_segments")),
        "overlay_track": _overlay_track(session.get("overlay_track")),
        "overlay_layer_track": _overlay_track(session.get("overlay_layer_track")),
        "overlay_layers": _canonical_overlay_list(session.get("overlay_layers")),
    }


def overlay_fingerprint(session: Dict[str, Any]) -> str:
    """Order-independent identity for the full saved overlay state, not only clips."""
    payload = json.dumps(overlay_state(session), sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)
    return contracts.sha256_text(payload)


def cleared_overlay_state() -> Dict[str, Any]:
    """The expected state after the client/server clears reviewed overlays."""
    return {
        "overlay_segments": [],
        "overlay_track": {"enabled": False},
        "overlay_layer_track": {"enabled": False},
        "overlay_layers": [],
    }


def cleared_overlay_fingerprint() -> str:
    payload = json.dumps(cleared_overlay_state(), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return contracts.sha256_text(payload)


def _normalize_cue_map_for_fingerprint(cue_map: Any) -> List[Dict[str, Any]]:
    if not isinstance(cue_map, list):
        return []
    normalized: List[Dict[str, Any]] = []
    for entry in cue_map:
        if not isinstance(entry, dict):
            normalized.append({})
            continue
        words = []
        for word in entry.get("words") or []:
            if not isinstance(word, dict):
                continue
            words.append({
                "source_word_id": str(word.get("source_word_id") or ""),
                "text": str(word.get("text") or ""),
                "start_us": _cue_map_time_us(word, "start_us", "start"),
                "end_us": _cue_map_time_us(word, "end_us", "end"),
            })
        normalized.append({
            "type": str(entry.get("type") or ""),
            "text": str(entry.get("text") or ""),
            "action_note": str(entry.get("action_note") or ""),
            "singer_id": str(entry.get("singer_id") or ""),
            "singer_name": str(entry.get("singer_name") or ""),
            "start_us": _cue_map_time_us(entry, "start_us", "start"),
            "end_us": _cue_map_time_us(entry, "end_us", "end"),
            "vocal_start_us": _cue_map_time_us(entry, "vocal_start_us", "vocal_start"),
            "vocal_end_us": _cue_map_time_us(entry, "vocal_end_us", "vocal_end"),
            "source_cue_id": str(entry.get("source_cue_id") or ""),
            "source_fragment_id": str(entry.get("source_fragment_id") or ""),
            "source_word_ids": [str(value) for value in entry.get("source_word_ids") or []],
            "words": words,
        })
    return normalized


def _scene_fingerprint(scenes: List[Dict[str, Any]], *, plan_scenes: bool) -> str:
    normalized: List[Dict[str, Any]] = []
    for scene in scenes:
        if not isinstance(scene, dict):
            raise contracts.ScenePlanError("APPLY_TOKEN_INVALID", "A session scene is not an object.")
        start_key = "start_us" if plan_scenes else "start"
        end_key = "end_us" if plan_scenes else "end"
        try:
            start_us = int(scene.get(start_key)) if plan_scenes else contracts.seconds_to_us(scene.get(start_key))
            end_us = int(scene.get(end_key)) if plan_scenes else contracts.seconds_to_us(scene.get(end_key))
        except (TypeError, ValueError):
            raise contracts.ScenePlanError("APPLY_TOKEN_INVALID", "A scene has no usable start/end time.")
        normalized.append({
            "id": str(scene.get("id") or scene.get("scene_id") or ""),
            "start_us": start_us,
            "end_us": end_us,
            "lyric_cue_map": _normalize_cue_map_for_fingerprint(scene.get("lyric_cue_map")),
        })
    return contracts.sha256_canonical({"schema_version": PLAN_STORE_SCHEMA_VERSION, "scenes": normalized})


def scene_fingerprint_from_plan(plan: Dict[str, Any]) -> str:
    compiled = plan.get("compiled") if isinstance(plan.get("compiled"), dict) else {}
    scenes = compiled.get("scenes") if isinstance(compiled.get("scenes"), list) else []
    return _scene_fingerprint(scenes, plan_scenes=True)


def scene_fingerprint_from_session(session: Dict[str, Any]) -> str:
    segments = (session or {}).get("segments")
    segments = segments if isinstance(segments, list) else []
    return _scene_fingerprint(segments, plan_scenes=False)


def load_apply_token(project_folder: Any, nonce: Any) -> Dict[str, Any]:
    project = _project_root(project_folder)
    path = _token_file_path(project, nonce)
    if not os.path.isfile(path):
        raise contracts.ScenePlanError("APPLY_TOKEN_INVALID", "The apply token is missing or already used.", field="apply_token")
    try:
        entry = _read_json_file(path, None)
    except (OSError, ValueError) as exc:
        raise contracts.ScenePlanError("APPLY_TOKEN_INVALID", f"The apply token is unreadable ({exc}).", field="apply_token")
    if not isinstance(entry, dict):
        raise contracts.ScenePlanError("APPLY_TOKEN_INVALID", "The apply token is malformed.", field="apply_token")
    for key in ("plan_id", "plan_hash", "scene_fingerprint"):
        if not isinstance(entry.get(key), str) or not entry.get(key):
            raise contracts.ScenePlanError("APPLY_TOKEN_INVALID", f"The apply token has no {key}.", field="apply_token")
    for key in ("base_save_revision", "expires_at_ms"):
        if isinstance(entry.get(key), bool) or not isinstance(entry.get(key), int):
            raise contracts.ScenePlanError("APPLY_TOKEN_INVALID", f"The apply token has no integer {key}.", field="apply_token")
    if int(entry["base_save_revision"]) < 0:
        raise contracts.ScenePlanError("APPLY_TOKEN_INVALID", "The apply token base revision is invalid.", field="apply_token")
    return entry


def create_apply_token(
    project_folder: Any,
    plan: Any,
    *,
    base_save_revision: Any,
    expected_save_revision: Any = None,
    expected_source_snapshot_hash: Any = None,
    expected_planning_input_hash: Any = None,
    confirm: Any = False,
    acknowledge_replace: Any = False,
    acknowledge_overlays: Any = False,
    ttl_seconds: int = APPLY_TOKEN_TTL_SECONDS,
    now_ms: Optional[int] = None,
    nonce: Optional[str] = None,
    guidance: Any = None,
    use_beats: Optional[bool] = None,
    beats_us: Optional[Iterable[int]] = None,
    require_fresh: bool = True,
) -> Dict[str, Any]:
    """Write a short-lived, single-use apply token only after every apply precondition passes."""
    project = _project_root(project_folder)
    if isinstance(plan, str):
        plan = load_plan(project, plan)
    if not isinstance(plan, dict):
        raise contracts.ScenePlanError("PLAN_NOT_FOUND", "A stored plan is required to create an apply token.")
    plan_id = _assert_plan_id(plan.get("plan_id"))
    compiler.validate_compiled_plan(plan)
    if str(plan.get("status") or "fresh") == "stale":
        raise contracts.ScenePlanError("PLAN_STALE", "A stale plan cannot create an apply token.", plan_id=plan_id)
    if str(plan.get("status") or "fresh") == "applied":
        raise contracts.ScenePlanError("PLAN_STALE", "An applied plan cannot create another apply token.", plan_id=plan_id)
    if require_fresh:
        assert_plan_applyable(
            project,
            plan,
            guidance=guidance,
            use_beats=use_beats,
            beats_us=beats_us,
            force_audio_hash=True,
        )
    hashes = plan.get("hashes") if isinstance(plan.get("hashes"), dict) else {}
    if expected_source_snapshot_hash is not None and str(expected_source_snapshot_hash) != str(hashes.get("source_snapshot_hash")):
        raise contracts.ScenePlanError("PLAN_STALE", "The source snapshot hash no longer matches the plan.", field="source_snapshot_hash")
    if expected_planning_input_hash is not None and str(expected_planning_input_hash) != str(hashes.get("planning_input_hash")):
        raise contracts.ScenePlanError("PLAN_STALE", "The planning input hash no longer matches the plan.", field="planning_input_hash")
    if confirm is not True:
        raise contracts.ScenePlanError(
            "APPLY_CONFIRMATION_REQUIRED",
            "Apply requires confirm: true.",
            required=["confirm"],
        )
    session = read_builder_session(project)
    segments = session.get("segments") if isinstance(session.get("segments"), list) else []
    if segments and acknowledge_replace is not True:
        raise contracts.ScenePlanError(
            "APPLY_CONFIRMATION_REQUIRED",
            "Replacing the existing base timeline requires acknowledge_replace: true.",
            required=["acknowledge_replace"],
        )
    overlays = session.get("overlay_segments") if isinstance(session.get("overlay_segments"), list) else []
    if overlays and acknowledge_overlays is not True:
        raise contracts.ScenePlanError(
            "APPLY_CONFIRMATION_REQUIRED",
            "Replacing the base timeline clears overlay clips and requires acknowledge_overlays: true.",
            required=["acknowledge_overlays"],
        )
    current_revision = session_save_revision(session)
    if expected_save_revision is not None:
        try:
            expected_revision = int(expected_save_revision)
        except (TypeError, ValueError):
            raise contracts.ScenePlanError("SESSION_NOT_SAVED", "expected_save_revision is not an integer.")
        if current_revision != expected_revision:
            raise contracts.ScenePlanError(
                "SESSION_NOT_SAVED",
                "Save the project, then apply again.",
                current_revision=current_revision,
                expected_revision=expected_revision,
            )
    try:
        base_revision = int(base_save_revision)
    except (TypeError, ValueError):
        raise contracts.ScenePlanError("SESSION_NOT_SAVED", "base_save_revision is not an integer.")
    if current_revision != base_revision:
        raise contracts.ScenePlanError(
            "SESSION_NOT_SAVED",
            "The base session revision changed before the apply token was written.",
            current_revision=current_revision,
            base_save_revision=base_revision,
        )
    if nonce is None:
        nonce = secrets.token_hex(16)
    token_path = _token_file_path(project, nonce)
    if os.path.exists(token_path):
        raise contracts.ScenePlanError("APPLY_TOKEN_INVALID", "The apply token nonce is already in use.", field="apply_token")
    now = int(now_ms if now_ms is not None else time.time() * 1000)
    if int(ttl_seconds) <= 0:
        raise contracts.ScenePlanError("APPLY_TOKEN_INVALID", "The apply token lifetime must be positive.")
    entry = {
        "schema_version": PLAN_STORE_SCHEMA_VERSION,
        "plan_id": plan_id,
        "plan_hash": str(hashes.get("plan_hash") or ""),
        "base_save_revision": base_revision,
        "expires_at_ms": now + int(ttl_seconds) * 1000,
        "scene_fingerprint": scene_fingerprint_from_plan(plan),
        "overlay_fingerprint": overlay_fingerprint(session),
        "acknowledge_overlays": bool(acknowledge_overlays),
        "overlay_count": len(overlays),
        "created_at_ms": now,
    }
    _tokens_folder(project, create=True)
    _write_json(token_path, entry)
    return {
        "ok": True,
        "apply_token": str(nonce),
        "token": entry,
        "plan_id": plan_id,
        "plan_hash": entry["plan_hash"],
        "scene_fingerprint": entry["scene_fingerprint"],
        "overlay_fingerprint": entry["overlay_fingerprint"],
        "acknowledge_overlays": entry["acknowledge_overlays"],
        "overlay_count": entry["overlay_count"],
        "expires_at_ms": entry["expires_at_ms"],
        "base_save_revision": entry["base_save_revision"],
    }


def validate_apply_token(
    project_folder: Any,
    nonce: Any,
    *,
    plan_hash: Any = None,
    expected_scene_count: Any = None,
    expected_save_revision: Any = None,
    session: Optional[Dict[str, Any]] = None,
    now_ms: Optional[int] = None,
) -> Dict[str, Any]:
    """Validate a token against the current saved session without consuming it."""
    project = _project_root(project_folder)
    token = load_apply_token(project, nonce)
    now = int(now_ms if now_ms is not None else time.time() * 1000)
    if now >= int(token["expires_at_ms"]):
        raise contracts.ScenePlanError("APPLY_TOKEN_INVALID", "The apply token has expired.", field="apply_token")
    if plan_hash is not None and str(plan_hash) != token["plan_hash"]:
        raise contracts.ScenePlanError("APPLY_TOKEN_INVALID", "The apply token belongs to a different plan hash.", field="plan_hash")
    plan = load_plan(project, token["plan_id"])
    if str(plan.get("status") or "fresh") == "stale":
        raise contracts.ScenePlanError("PLAN_STALE", "The plan was marked stale after the apply token was written.", plan_id=token["plan_id"])
    if str((plan.get("hashes") or {}).get("plan_hash")) != token["plan_hash"]:
        raise contracts.ScenePlanError("APPLY_TOKEN_INVALID", "The stored plan changed after the token was written.", field="plan_hash")
    plan_fingerprint = scene_fingerprint_from_plan(plan)
    if plan_fingerprint != token["scene_fingerprint"]:
        raise contracts.ScenePlanError(
            "APPLY_TOKEN_INVALID",
            "The apply token's scene fingerprint does not match the stored plan.",
            field="scene_fingerprint",
        )
    session = read_builder_session(project) if session is None else session
    current_revision = session_save_revision(session)
    if current_revision <= int(token["base_save_revision"]):
        raise contracts.ScenePlanError(
            "APPLY_TOKEN_INVALID",
            "The saved session has not advanced past the token's base revision.",
            field="save_revision",
            current_revision=current_revision,
        )
    if expected_save_revision is not None:
        try:
            expected_revision = int(expected_save_revision)
        except (TypeError, ValueError):
            raise contracts.ScenePlanError("SESSION_NOT_SAVED", "expected_save_revision is not an integer.")
        if current_revision < expected_revision:
            raise contracts.ScenePlanError(
                "SESSION_NOT_SAVED",
                "The saved session is behind the expected revision.",
                current_revision=current_revision,
                expected_revision=expected_revision,
            )
    current_fingerprint = scene_fingerprint_from_session(session)
    if current_fingerprint != token["scene_fingerprint"]:
        raise contracts.ScenePlanError(
            "APPLY_TOKEN_INVALID",
            "The saved session's scenes do not match the compiled plan.",
            field="scene_fingerprint",
            expected=token["scene_fingerprint"],
            actual=current_fingerprint,
        )
    scenes = (plan.get("compiled") or {}).get("scenes") or []
    if expected_scene_count is not None:
        try:
            expected_count = int(expected_scene_count)
        except (TypeError, ValueError):
            raise contracts.ScenePlanError("APPLY_TOKEN_INVALID", "expected_scene_count is not an integer.", field="expected_scene_count")
        if expected_count != len(scenes):
            raise contracts.ScenePlanError(
                "APPLY_TOKEN_INVALID",
                "The expected scene count does not match the compiled plan.",
                field="expected_scene_count",
                expected=expected_count,
                actual=len(scenes),
            )
    return {
        "ok": True,
        "token": token,
        "plan": plan,
        "session_revision": current_revision,
        "scene_fingerprint": current_fingerprint,
        "scene_count": len(scenes),
    }


def delete_apply_token(project_folder: Any, nonce: Any) -> bool:
    project = _project_root(project_folder)
    path = _token_file_path(project, nonce)
    try:
        os.unlink(path)
        return True
    except FileNotFoundError:
        return False
    except OSError:
        return False


def consume_apply_token(
    project_folder: Any,
    nonce: Any,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Validate and consume a token. Call this only after the authoritative SRT write succeeded."""
    project = _project_root(project_folder)
    with timing_stems._project_lock(project):
        result = validate_apply_token(project, nonce, **kwargs)
        if not delete_apply_token(project, nonce):
            raise contracts.ScenePlanError("APPLY_TOKEN_INVALID", "The apply token could not be consumed.", field="apply_token")
    result["consumed"] = True
    return result


def cleanup_apply_tokens(
    project_folder: Any,
    *,
    now_ms: Optional[int] = None,
    keep_plan_ids: Optional[Iterable[str]] = None,
) -> int:
    """Delete expired tokens, tokens for pruned plans, and malformed token files."""
    project = _project_root(project_folder)
    removed = 0
    now = int(now_ms if now_ms is not None else time.time() * 1000)
    keep = {str(value) for value in keep_plan_ids} if keep_plan_ids is not None else None
    try:
        folder = _tokens_folder(project)
    except contracts.ScenePlanError:
        return 0
    if not os.path.isdir(folder):
        return 0
    for name in os.listdir(folder):
        if not name.endswith(".json"):
            continue
        path = os.path.join(folder, name)
        delete = False
        try:
            entry = _read_json_file(path, None)
            if not isinstance(entry, dict):
                delete = True
            else:
                plan_id = str(entry.get("plan_id") or "")
                expires = entry.get("expires_at_ms")
                if not isinstance(expires, int) or now >= int(expires):
                    delete = True
                elif keep is not None and plan_id not in keep:
                    delete = True
        except (OSError, ValueError):
            delete = True
        if delete:
            try:
                os.unlink(path)
                removed += 1
            except OSError:
                pass
    return removed
