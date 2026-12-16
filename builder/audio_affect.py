"""Optional Audio Affect Map: source identity, immutable records and read-only scene aggregation.

This is the provider-neutral foundation slice. It does not import Torch or ComfyUI, download a model,
run an emotion classifier, start a server route, touch the Builder session/storyboard, or change any
render/audio path. The only file tree it writes is ``<project>/project_audio/affect/**``.

Implemented here
----------------
* authoritative main-audio resolution through the Builder's saved session
  (``_active_audio_path(project, {})``), duration probe and forced content hash;
* optional vocal-stem selection from the Timing Stems manifest;
* immutable, content-addressed main/vocal analysis records with atomic promotion;
* ``preferences.json`` and pointer-only ``current.json``;
* job records carrying process identity/start-time verification data;
* deterministic local signal measurements (see ``audio_affect_providers.signal``);
* pure, overlap-weighted scene aggregation over saved/request scene ranges;
* explicit payload-range matching so unsaved scene realignment cannot reuse stale evidence.

Deliberately absent (later slices)
-----------------------------------
Model providers, API routes, job cancellation, the review UI, Story Scene Plan evidence and mood
suggestions. See ``docs/AUDIO_AFFECT.md``.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

try:  # imported as part of the ComfyUI extension package
    from ..core.atomic_write import atomic_write_json
except ImportError:  # imported as a top-level package by unit tests
    from core.atomic_write import atomic_write_json

from .audio_affect_providers import contract as provider_contract
from .audio_affect_providers import registry as provider_registry
from .audio_affect_providers import signal as signal_provider
from .save_lock import BUILDER_SAVE_LOCK

try:  # Timing Stems is pure Python at import time; heavy helpers stay lazy inside functions.
    from . import timing_stems
except ImportError:  # pragma: no cover - top-level test import fallback
    import timing_stems  # type: ignore


AFFECT_SCHEMA_VERSION = 1
ANALYSIS_VERSION = "audio-affect-1"
AUDIO_AFFECT_DIR_PARTS = ("project_audio", "affect")
PREFERENCES_NAME = "preferences.json"
CURRENT_NAME = "current.json"
ANALYSES_DIR_NAME = "analyses"
SCENES_DIR_NAME = "scenes"
JOBS_DIR_NAME = "jobs"
TMP_DIR_NAME = "tmp"
QUARANTINE_DIR_NAME = "quarantine"
SESSION_NAME = "vrgdg_builder_session.json"
MAX_ANALYSES_PER_SOURCE = 20
MAX_SCENE_VIEWS = 20
MAX_SCENE_VIEWS_PER_ANALYSIS = 5
MAX_JOB_RECORDS = 50
MAX_QUARANTINE_MOVES_PER_RUN = 50
TMP_MAX_AGE_SECONDS = 24 * 60 * 60
DEFAULT_PROVIDER_ID = "local_signal"
SIGNAL_PROVIDER_VERSION = signal_provider.SIGNAL_VERSION
VOCAL_ROLES = ("lead_vocal", "backing_vocal")
# Deterministic decode of compressed/non-PCM sources before the local signal analyzer reads them. The
# decoded PCM is a temp measurement input only; the record's source identity always stays the SHA-256 of
# the original bytes. These settings are part of the analysis identity, so changing them makes a new id.
DECODER_VERSION = "ffmpeg-pcm-s16le-v1"
DECODER_SAMPLE_RATE_HZ = 48000
DECODER_CHANNELS = 1
WAV_INPUT_VERSION = "wave-pcm-native-v1"
TERMINAL_JOB_STATUSES = ("complete", "error", "cancelled", "orphaned")
TERMINAL_STATUSES = ("complete", "partial")
_ANALYSIS_ID_RE = re.compile(r"^(main|vocal)_[0-9a-f]{64}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_RUN_ID_RE = re.compile(r"^[0-9a-f]{32}$")
_ALLOWED_STATUSES = ("complete", "error", "partial")
_PREFERENCE_KEYS = (
    "preferences_revision",
    "provider_id",
    "include_vocal",
    "use_affect_in_story_build",
    "use_vocal_mode_in_story_build",
    "signal_version",
)
_DEFAULT_PREFERENCES = {
    "preferences_revision": 0,
    "provider_id": DEFAULT_PROVIDER_ID,
    "include_vocal": False,
    "use_affect_in_story_build": False,
    # Opt-in for measured singing-vs-speaking evidence in the Story Scene Plan. Off by default; the
    # analysis itself never enables it.
    "use_vocal_mode_in_story_build": False,
    "signal_version": SIGNAL_PROVIDER_VERSION,
}
_CODE_REVISION: Optional[str] = None


class AudioAffectError(RuntimeError):
    """A stable, user-facing Audio Affect error with a machine-readable code."""

    def __init__(self, code: str, message: str, **details: Any) -> None:
        super().__init__(message)
        self.code = str(code)
        self.message = str(message)
        self.details = details


# ----------------------------------------------------------------------------------------------------------------------
# Canonical identity helpers
# ----------------------------------------------------------------------------------------------------------------------

def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_canonical(value: Any) -> str:
    return _sha256_text(_canonical_json(value))


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def new_run_id() -> str:
    """A unique id for one analysis run (one parent spawn), carried by its job record.

    One job file exists per analysis id, so a later run for the same analysis must be distinguishable
    from the previous run's terminal record. The parent generates the id, writes it with ``running``
    and passes it to the worker, which keeps it on its terminal write.
    """
    return uuid.uuid4().hex


def normalize_run_id(value: Any) -> str:
    text = str(value or "").strip().lower()
    return text if _RUN_ID_RE.match(text) else ""


def _code_revision() -> str:
    """The current git commit when available, else the analysis format version.

    The lookup is lazy and memoized so importing this module does no work and no commit is read when
    no record is built.
    """
    global _CODE_REVISION
    if _CODE_REVISION is not None:
        return _CODE_REVISION
    try:
        import subprocess

        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        result = subprocess.run(
            ["git", "-C", root, "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        revision = (result.stdout or "").strip()
        _CODE_REVISION = revision if re.fullmatch(r"[0-9a-f]{7,64}", revision) else ANALYSIS_VERSION
    except Exception:
        _CODE_REVISION = ANALYSIS_VERSION
    return _CODE_REVISION


def _signal_source_sha256() -> str:
    """SHA-256 of the signal provider source bytes, so non-git deployments cannot reuse stale code."""
    path = getattr(signal_provider, "__file__", None)
    try:
        with open(path, "rb") as handle:
            return hashlib.sha256(handle.read()).hexdigest()
    except (OSError, TypeError):
        return ""


def signal_artifact_sha256() -> str:
    """SHA-256 of the signal settings plus the signal provider source bytes."""
    return _sha256_canonical(
        {
            "settings": signal_provider.signal_settings(),
            "source_sha256": _signal_source_sha256(),
        }
    )


def label_taxonomy_sha256() -> str:
    """SHA-256 of the (empty) label taxonomy for the signal-only provider."""
    return _sha256_canonical({"labels": []})


SUPPORTED_ANALYSIS_PROVIDERS = tuple(provider_registry.known_provider_ids())


def _provider_descriptor(
    provider_id: str = DEFAULT_PROVIDER_ID,
    *,
    selected_provider_id: Optional[str] = None,
    signal_analysis: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Describe the provider that actually measured the audio, not merely the one selected in preferences.

    ``local_signal`` keeps its deterministic signal identity. A model provider delegates to its pinned
    manifest adapter and raises an actionable ``PROVIDER_UNAVAILABLE``/``ARTIFACT_INVALID``/
    ``LICENSE_INVALID`` error when it cannot run. It is never recorded as a silent substitute.
    """
    measuring = str(provider_id or DEFAULT_PROVIDER_ID)
    if measuring not in SUPPORTED_ANALYSIS_PROVIDERS:
        raise AudioAffectError(
            "UNSUPPORTED_PROVIDER",
            f"Provider '{measuring}' is not registered; only {', '.join(SUPPORTED_ANALYSIS_PROVIDERS)} are available.",
        )
    selected = str(selected_provider_id or measuring).strip() or measuring
    if measuring != DEFAULT_PROVIDER_ID:
        try:
            descriptor = provider_registry.descriptor(measuring)
        except provider_contract.ProviderContractError as exc:
            raise AudioAffectError(exc.code, exc.message, **exc.details) from exc
        # Model-backed records also contain deterministic local-signal windows. Bind those windows to
        # the analyzer source bytes so a signal implementation change cannot reuse a stale model cache.
        descriptor = {**descriptor, "signal_artifact_sha256": signal_artifact_sha256()}
        if selected != measuring:
            descriptor = {**descriptor, "selected_provider_id": selected}
        return descriptor
    signal_id = _signal_identity(signal_analysis)
    descriptor = {
        "id": measuring,
        "version": signal_provider.SIGNAL_VERSION,
        "code_revision": _code_revision(),
        "artifact_sha256": signal_artifact_sha256(),
        "label_taxonomy_sha256": label_taxonomy_sha256(),
        "execution": "cpu",
        "dimensional_label_scope": "none",
        "window_us": int(signal_id["window_us"]),
        "hop_us": int(signal_id["hop_us"]),
    }
    if selected != measuring:
        descriptor["selected_provider_id"] = selected
    return descriptor


def _signal_identity(signal_analysis: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    if isinstance(signal_analysis, dict):
        try:
            version = str(signal_analysis.get("version") or signal_provider.SIGNAL_VERSION)
            window_us = int(signal_analysis.get("window_us"))
            hop_us = int(signal_analysis.get("hop_us"))
        except (TypeError, ValueError):
            raise AudioAffectError("INVALID_RECORD", "signal_analysis has invalid window/hop values.")
        if window_us <= 0 or hop_us <= 0:
            raise AudioAffectError("INVALID_RECORD", "signal_analysis window/hop must be positive.")
        return {"version": version, "window_us": window_us, "hop_us": hop_us}
    return {
        "version": signal_provider.SIGNAL_VERSION,
        "window_us": int(signal_provider.WINDOW_US),
        "hop_us": int(signal_provider.HOP_US),
    }


def _main_identity(
    main_audio_sha256: str,
    provider: Dict[str, Any],
    signal_analysis: Optional[Dict[str, Any]] = None,
    decode: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return {
        "kind": "main",
        "schema_version": AFFECT_SCHEMA_VERSION,
        "analysis_version": ANALYSIS_VERSION,
        "source": {"main_audio_sha256": str(main_audio_sha256)},
        "decode": decode or default_audio_input_identity(),
        "provider": provider,
        "signal_analysis": _signal_identity(signal_analysis),
        "signal_settings": signal_provider.signal_settings(),
    }


def _vocal_identity(
    main_audio_sha256: str,
    vocal_stem_sha256: str,
    vocal_stem_id: str,
    vocal_stem_role: str,
    provider: Dict[str, Any],
    signal_analysis: Optional[Dict[str, Any]] = None,
    decode: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return {
        "kind": "vocal",
        "schema_version": AFFECT_SCHEMA_VERSION,
        "analysis_version": ANALYSIS_VERSION,
        "source": {
            "main_audio_sha256": str(main_audio_sha256),
            "vocal_stem_sha256": str(vocal_stem_sha256),
            "vocal_stem_id": str(vocal_stem_id),
            "vocal_stem_role": str(vocal_stem_role),
        },
        "decode": decode or {"source": default_audio_input_identity(), "reference": default_audio_input_identity()},
        "provider": provider,
        "signal_analysis": _signal_identity(signal_analysis),
        "signal_settings": signal_provider.signal_settings(),
    }


def default_audio_input_identity() -> Dict[str, Any]:
    """The WAV fast path identity, used when no source-specific decode is supplied."""
    return {"kind": "wav", "version": WAV_INPUT_VERSION}


def _wav_readable(path: str) -> bool:
    try:
        import wave

        with wave.open(path, "rb") as handle:
            return int(handle.getframerate() or 0) > 0 and int(handle.getnframes() or 0) > 0
    except Exception:  # noqa: BLE001 - any unreadable/odd WAV falls back to the FFmpeg decode
        return False


def audio_input_identity(path: str) -> Dict[str, Any]:
    """How the analyzer will read these bytes: the WAV fast path, or deterministic FFmpeg decode.

    Identity is about the method, not the file: the source SHA-256 already identifies the bytes. A WAV
    that the stdlib ``wave`` module cannot read (float/EXTENSIBLE) is decoded like a compressed source.
    """
    suffix = os.path.splitext(str(path or ""))[1].lower().lstrip(".")
    if suffix == "wav" and os.path.isfile(path) and _wav_readable(path):
        return default_audio_input_identity()
    return {
        "kind": "ffmpeg",
        "version": DECODER_VERSION,
        "codec": "pcm_s16le",
        "container": "wav",
        "sample_rate_hz": DECODER_SAMPLE_RATE_HZ,
        "channels": DECODER_CHANNELS,
        "source_suffix": suffix or "unknown",
    }


def main_analysis_id(
    main_audio_sha256: str,
    provider: Optional[Dict[str, Any]] = None,
    signal_analysis: Optional[Dict[str, Any]] = None,
    decode: Optional[Dict[str, Any]] = None,
) -> str:
    provider = provider or _provider_descriptor(signal_analysis=signal_analysis)
    return "main_" + _sha256_canonical(_main_identity(main_audio_sha256, provider, signal_analysis, decode))


def vocal_analysis_id(
    main_audio_sha256: str,
    vocal_stem_sha256: str,
    vocal_stem_id: str,
    vocal_stem_role: str,
    provider: Optional[Dict[str, Any]] = None,
    signal_analysis: Optional[Dict[str, Any]] = None,
    decode: Optional[Dict[str, Any]] = None,
) -> str:
    provider = provider or _provider_descriptor(signal_analysis=signal_analysis)
    return "vocal_" + _sha256_canonical(
        _vocal_identity(
            main_audio_sha256,
            vocal_stem_sha256,
            vocal_stem_id,
            vocal_stem_role,
            provider,
            signal_analysis,
            decode,
        )
    )



# ----------------------------------------------------------------------------------------------------------------------
# Filesystem containment and small JSON helpers
# ----------------------------------------------------------------------------------------------------------------------

def _project_folder(value: Any) -> str:
    text = str(value or "").strip().strip('"')
    folder = os.path.realpath(os.path.abspath(text)) if text else ""
    if not folder or not os.path.isdir(folder):
        raise AudioAffectError("PROJECT_MISSING", "Project folder is empty or does not exist.")
    return folder


def affect_folder(project_folder: Any, create: bool = False) -> str:
    """``<project>/project_audio/affect``, created only on request and always contained.

    Containment uses ``realpath`` so a symlinked ``project_audio`` cannot redirect writes outside the
    project. Creating the folder requires the saved Builder session, so an arbitrary existing directory
    can never receive Audio Affect writes just by existing.
    """
    project = _project_folder(project_folder)
    folder = os.path.realpath(os.path.join(project, *AUDIO_AFFECT_DIR_PARTS))
    try:
        contained = os.path.commonpath([project, folder]) == project
    except ValueError:
        contained = False
    if not contained:
        raise AudioAffectError("PROJECT_UNSAFE", "The Audio Affect folder escapes the project folder.")
    if create:
        require_session(project)
        os.makedirs(folder, exist_ok=True)
    return folder


def require_session(project_folder: Any) -> str:
    """The project folder, refusing a folder that is not a saved Builder project.

    Every Audio Affect write (and every route that can write) needs ``vrgdg_builder_session.json``: a
    directory that merely exists must never receive affect records, job records or session edits.
    """
    project = _project_folder(project_folder)
    session_path = os.path.join(project, SESSION_NAME)
    if not os.path.isfile(session_path):
        raise AudioAffectError(
            "SESSION_MISSING",
            "This folder is not a saved Builder project: vrgdg_builder_session.json was not found.",
        )
    return project


def _affect_path(project_folder: Any, *parts: str, create: bool = False) -> str:
    base = affect_folder(project_folder, create=create)
    path = os.path.realpath(os.path.join(base, *parts))
    try:
        contained = os.path.commonpath([base, path]) == base
    except ValueError:
        contained = False
    if not contained:
        raise AudioAffectError("PROJECT_UNSAFE", "An Audio Affect path escaped its folder.")
    if create:
        os.makedirs(os.path.dirname(path), exist_ok=True)
    return path


def _read_json_file(path: str, default: Any = None) -> Any:
    try:
        with open(path, "r", encoding="utf-8-sig") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return default


def _write_json(path: str, value: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    atomic_write_json(path, value)


# ----------------------------------------------------------------------------------------------------------------------
# Preferences and the pointer-only current record
# ----------------------------------------------------------------------------------------------------------------------

def _preferences_path(project_folder: Any) -> str:
    return _affect_path(project_folder, PREFERENCES_NAME)


def _coerce_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return bool(value)


def _normalize_preferences(value: Any) -> Dict[str, Any]:
    data = dict(_DEFAULT_PREFERENCES)
    if isinstance(value, dict):
        for key in _PREFERENCE_KEYS:
            if key in value:
                data[key] = value[key]
    try:
        data["preferences_revision"] = max(0, int(data.get("preferences_revision") or 0))
    except (TypeError, ValueError):
        data["preferences_revision"] = 0
    data["provider_id"] = str(data.get("provider_id") or DEFAULT_PROVIDER_ID).strip() or DEFAULT_PROVIDER_ID
    data["include_vocal"] = _coerce_bool(data.get("include_vocal"))
    data["use_affect_in_story_build"] = _coerce_bool(data.get("use_affect_in_story_build"))
    data["use_vocal_mode_in_story_build"] = _coerce_bool(data.get("use_vocal_mode_in_story_build"))
    data["signal_version"] = str(data.get("signal_version") or SIGNAL_PROVIDER_VERSION).strip() or SIGNAL_PROVIDER_VERSION
    return data


def load_preferences(project_folder: Any) -> Dict[str, Any]:
    """Project preferences, or the documented defaults when no file exists. Never writes."""
    path = _preferences_path(project_folder)
    return _normalize_preferences(_read_json_file(path, {}) if os.path.isfile(path) else {})


def save_preferences(project_folder: Any, updates: Dict[str, Any]) -> Dict[str, Any]:
    """Merge allowed keys and increment ``preferences_revision`` atomically.

    ``use_affect_in_story_build`` and ``use_vocal_mode_in_story_build`` default to ``false`` and are never
    enabled by analysis.
    """
    project = require_session(project_folder)
    if not isinstance(updates, dict):
        raise AudioAffectError("INVALID_PREFERENCES", "Preferences updates must be a JSON object.")
    unknown = sorted(set(updates) - set(_PREFERENCE_KEYS) - {"preferences_revision"})
    if unknown:
        raise AudioAffectError(
            "INVALID_PREFERENCES",
            f"Unknown preference key(s): {', '.join(unknown)}.",
        )
    with BUILDER_SAVE_LOCK:
        current = load_preferences(project)
        merged = dict(current)
        for key, value in updates.items():
            if key == "preferences_revision":
                continue
            merged[key] = value
        normalized = _normalize_preferences(merged)
        normalized["preferences_revision"] = int(current["preferences_revision"]) + 1
        _write_json(_preferences_path(project), normalized)
        return normalized


def _current_path(project_folder: Any) -> str:
    return _affect_path(project_folder, CURRENT_NAME)


def load_current(project_folder: Any) -> Dict[str, Any]:
    """The current pointer only; accepted history is never read from here."""
    data = _read_json_file(_current_path(project_folder), {})
    if not isinstance(data, dict):
        data = {}
    main_id = data.get("main_analysis_id")
    vocal_id = data.get("vocal_analysis_id")
    try:
        preferences_revision = max(0, int(data.get("preferences_revision") or 0))
    except (TypeError, ValueError):
        preferences_revision = 0
    main_text = str(main_id) if main_id else ""
    vocal_text = str(vocal_id) if vocal_id else ""
    return {
        "main_analysis_id": main_text if _ANALYSIS_ID_RE.match(main_text) and main_text.startswith("main_") else None,
        "vocal_analysis_id": vocal_text if _ANALYSIS_ID_RE.match(vocal_text) and vocal_text.startswith("vocal_") else None,
        "preferences_revision": preferences_revision,
    }


def save_current(
    project_folder: Any,
    *,
    main_analysis_id: Optional[str] = None,
    vocal_analysis_id: Optional[str] = None,
    preferences_revision: Optional[int] = None,
) -> Dict[str, Any]:
    """Write the pointer record. Nothing else is stored here."""
    project = require_session(project_folder)
    if main_analysis_id is not None and not (
        _ANALYSIS_ID_RE.match(str(main_analysis_id)) and str(main_analysis_id).startswith("main_")
    ):
        raise AudioAffectError("INVALID_ANALYSIS_ID", "main_analysis_id must be a main_ analysis id.")
    if vocal_analysis_id is not None and not (
        _ANALYSIS_ID_RE.match(str(vocal_analysis_id)) and str(vocal_analysis_id).startswith("vocal_")
    ):
        raise AudioAffectError("INVALID_ANALYSIS_ID", "vocal_analysis_id must be a vocal_ analysis id.")
    if main_analysis_id and not os.path.isfile(analysis_path(project_folder, str(main_analysis_id))):
        raise AudioAffectError("ANALYSIS_NOT_FOUND", "The main analysis record does not exist.")
    if vocal_analysis_id and not os.path.isfile(analysis_path(project_folder, str(vocal_analysis_id))):
        raise AudioAffectError("ANALYSIS_NOT_FOUND", "The vocal analysis record does not exist.")
    revision = load_preferences(project_folder)["preferences_revision"] if preferences_revision is None else preferences_revision
    pointer = {
        "main_analysis_id": main_analysis_id,
        "vocal_analysis_id": vocal_analysis_id,
        "preferences_revision": max(0, int(revision or 0)),
    }
    with BUILDER_SAVE_LOCK:
        _write_json(_current_path(project), pointer)
    return pointer


# ----------------------------------------------------------------------------------------------------------------------
# Authoritative source and optional vocal stem
# ----------------------------------------------------------------------------------------------------------------------

def resolve_source(project_folder: Any, *, force_hash: bool = True) -> Dict[str, Any]:
    """Resolve the main audio from the saved Builder session, never from a request path.

    Uses ``_active_audio_path(project, {})`` deliberately: the empty payload prevents a caller from
    supplying a different audio path, and the session helper never scans by filename or recency.
    """
    project = _project_folder(project_folder)
    audio_path = timing_stems._active_audio_path(project, {})
    if not audio_path:
        raise AudioAffectError(
            "AUDIO_MISSING",
            "The active main audio is missing. Load the main audio before analysing affect.",
        )
    probe = timing_stems._probe_audio(audio_path) or {}
    try:
        duration = float(probe.get("duration_seconds") or 0)
    except (TypeError, ValueError):
        duration = 0.0
    if not math.isfinite(duration) or duration <= 0:
        raise AudioAffectError(
            "AUDIO_DURATION_UNKNOWN",
            f"The main audio duration is unknown for '{os.path.basename(audio_path)}'.",
        )
    from .scene_plan_store import audio_content_sha256

    try:
        content_hash = audio_content_sha256(audio_path, force=force_hash)
    except OSError as exc:
        raise AudioAffectError(
            "AUDIO_MISSING",
            f"The main audio could not be read ({exc}).",
        ) from exc
    try:
        sample_rate = int(probe.get("sample_rate")) if probe.get("sample_rate") else None
    except (TypeError, ValueError):
        sample_rate = None
    return {
        "path": audio_path,
        "basename": os.path.basename(audio_path),
        "content_sha256": content_hash,
        "duration_us": int(round(duration * 1_000_000.0)),
        "sample_rate": sample_rate,
        "audio_input": audio_input_identity(audio_path),
    }


def resolve_vocal_stem(project_folder: Any) -> Dict[str, Any]:
    """Select and fresh-hash the optional vocal stem without any free-form override in V1.

    Order: the approved ``default_stem_id`` when it has a vocal role, else the first ``lead_vocal``
    stem, else no stem with a visible reason. The selected file is rehashed on every call; a manifest
    ``source_hash`` that no longer matches the bytes is stale, so the stem is not analysed.
    """
    project = _project_folder(project_folder)
    try:
        manifest = timing_stems.load_manifest(project)
    except (OSError, ValueError, TypeError) as exc:
        return {
            "available": False,
            "stem_id": None,
            "stem_sha256": None,
            "role": None,
            "path": None,
            "reason": f"The vocal timing stem manifest could not be read ({exc}); its affect cannot be analysed.",
            "warnings": [],
        }
    stems = [stem for stem in manifest.get("stems") or [] if isinstance(stem, dict)]
    approval = manifest.get("approval") if isinstance(manifest.get("approval"), dict) else {}
    chosen: Optional[Dict[str, Any]] = None
    reason = ""

    default_id = str(approval.get("default_stem_id") or "").strip() if approval else ""
    if default_id:
        candidate = next((stem for stem in stems if str(stem.get("id")) == default_id), None)
        if candidate is not None and str(candidate.get("role")) in VOCAL_ROLES:
            chosen = candidate
            reason = "approval.default_stem_id"
    if chosen is None:
        chosen = next((stem for stem in stems if str(stem.get("role")) == "lead_vocal"), None)
        if chosen is not None:
            reason = "first lead_vocal"
    if chosen is None:
        return {
            "available": False,
            "stem_id": None,
            "stem_sha256": None,
            "role": None,
            "path": None,
            "reason": "No vocal timing stem is available; its affect cannot be analysed.",
            "warnings": [],
        }

    stem_id = str(chosen.get("id") or "")
    role = str(chosen.get("role") or "")
    path = str(chosen.get("file_path") or "").strip()
    if not path or not os.path.isfile(path):
        return {
            "available": False,
            "stem_id": stem_id or None,
            "stem_sha256": None,
            "role": role or None,
            "path": path or None,
            "reason": "The selected vocal timing stem file is missing; replace it and try again.",
            "warnings": [],
        }
    try:
        actual_hash = timing_stems._hash_file(path)
    except OSError as exc:
        return {
            "available": False,
            "stem_id": stem_id or None,
            "stem_sha256": None,
            "role": role or None,
            "path": path,
            "reason": f"The selected vocal timing stem could not be read ({exc}); replace it and try again.",
            "warnings": [],
        }
    recorded_hash = str(chosen.get("source_hash") or "").strip().lower()
    if _SHA256_RE.match(recorded_hash) and recorded_hash != actual_hash:
        return {
            "available": False,
            "stem_id": stem_id or None,
            "stem_sha256": actual_hash,
            "recorded_source_hash": recorded_hash,
            "role": role or None,
            "path": path,
            "reason": (
                "The selected vocal timing stem changed after it was imported (source_hash mismatch). "
                "Re-import or replace the stem before analysing it."
            ),
            "source_hash_stale": True,
            "warnings": ["The vocal stem hash does not match its manifest record."],
        }
    warnings = []
    if not _SHA256_RE.match(recorded_hash):
        warnings.append("The vocal stem had no recorded source_hash; the current bytes were hashed.")
    return {
        "available": True,
        "stem_id": stem_id or None,
        "stem_sha256": actual_hash,
        "recorded_source_hash": recorded_hash if _SHA256_RE.match(recorded_hash) else "",
        "role": role or None,
        "path": path,
        "reason": reason,
        "source_hash_stale": False,
        "warnings": warnings,
    }


# ----------------------------------------------------------------------------------------------------------------------
# Record construction
# ----------------------------------------------------------------------------------------------------------------------

def _source_block(source: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "main_audio_path": source["path"],
        "main_audio_sha256": source["content_sha256"],
        "main_audio_duration_us": int(source["duration_us"]),
        "main_audio_sample_rate": source.get("sample_rate"),
    }


def build_main_record(
    source: Dict[str, Any],
    *,
    signal_windows: Sequence[Dict[str, Any]],
    context_windows: Optional[Sequence[Dict[str, Any]]] = None,
    status: str = "complete",
    warnings: Optional[Sequence[str]] = None,
    errors: Optional[Sequence[str]] = None,
    provider_id: str = DEFAULT_PROVIDER_ID,
    selected_provider_id: Optional[str] = None,
    signal_analysis: Optional[Dict[str, Any]] = None,
    provider_descriptor: Optional[Dict[str, Any]] = None,
    created_at: Optional[str] = None,
) -> Dict[str, Any]:
    """Build (but do not write) an immutable main analysis record.

    A model run passes the exact descriptor whose identity was checked against its executed manifest.
    This avoids resolving a changed manifest again between inference and record construction.
    """
    signal_identity = _signal_identity(signal_analysis)
    provider = dict(provider_descriptor) if provider_descriptor is not None else _provider_descriptor(
        provider_id,
        selected_provider_id=selected_provider_id,
        signal_analysis=signal_identity,
    )
    if str(provider.get("id") or "") != str(provider_id):
        raise AudioAffectError(
            "PROVIDER_IDENTITY_CHANGED",
            "The executed provider identity does not match the analysis record identity. Run analyze again.",
        )
    decode = dict(source.get("audio_input") or default_audio_input_identity())
    return {
        "schema_version": AFFECT_SCHEMA_VERSION,
        "analysis_version": ANALYSIS_VERSION,
        "analysis_id": main_analysis_id(source["content_sha256"], provider, signal_identity, decode),
        "created_at": created_at or _utc_now(),
        "status": status,
        "source": _source_block(source),
        "decode": decode,
        "provider": provider,
        "signal_analysis": signal_identity,
        "context_windows": [dict(window) for window in (context_windows or [])],
        "signal_windows": [dict(window) for window in signal_windows],
        "warnings": [str(item) for item in (warnings or [])],
        "errors": [str(item) for item in (errors or [])],
    }


def build_vocal_record(
    source: Dict[str, Any],
    vocal: Dict[str, Any],
    *,
    signal_windows: Sequence[Dict[str, Any]],
    status: str = "complete",
    warnings: Optional[Sequence[str]] = None,
    errors: Optional[Sequence[str]] = None,
    provider_id: str = DEFAULT_PROVIDER_ID,
    selected_provider_id: Optional[str] = None,
    signal_analysis: Optional[Dict[str, Any]] = None,
    created_at: Optional[str] = None,
) -> Dict[str, Any]:
    """Build (but do not write) an independent vocal analysis record."""
    signal_identity = _signal_identity(signal_analysis)
    provider = _provider_descriptor(
        provider_id,
        selected_provider_id=selected_provider_id,
        signal_analysis=signal_identity,
    )
    vocal_stem_id = str(vocal.get("stem_id") or "")
    vocal_stem_sha256 = str(vocal.get("stem_sha256") or "")
    vocal_stem_role = str(vocal.get("role") or "")
    decode = {
        "source": dict(vocal.get("audio_input") or audio_input_identity(str(vocal.get("path") or ""))),
        "reference": dict(source.get("audio_input") or default_audio_input_identity()),
    }
    record = {
        "schema_version": AFFECT_SCHEMA_VERSION,
        "analysis_version": ANALYSIS_VERSION,
        "analysis_id": vocal_analysis_id(
            source["content_sha256"],
            vocal_stem_sha256,
            vocal_stem_id,
            vocal_stem_role,
            provider,
            signal_identity,
            decode,
        ),
        "created_at": created_at or _utc_now(),
        "status": status,
        "main_audio_sha256": source["content_sha256"],
        "source": {
            **_source_block(source),
            "vocal_stem_id": vocal_stem_id,
            "vocal_stem_sha256": vocal_stem_sha256,
            "vocal_stem_role": vocal_stem_role,
            "vocal_stem_path": vocal.get("path"),
        },
        "decode": decode,
        "provider": provider,
        "signal_analysis": signal_identity,
        "context_windows": [],
        "signal_windows": [dict(window) for window in signal_windows],
        "warnings": [str(item) for item in (warnings or [])],
        "errors": [str(item) for item in (errors or [])],
    }
    return record


def _validate_record(record: Any) -> Dict[str, Any]:
    if not isinstance(record, dict):
        raise AudioAffectError("INVALID_RECORD", "An analysis record must be a JSON object.")
    analysis_id = str(record.get("analysis_id") or "")
    if not _ANALYSIS_ID_RE.match(analysis_id):
        raise AudioAffectError("INVALID_ANALYSIS_ID", "The analysis record has an invalid analysis_id.")
    try:
        schema_version = int(record.get("schema_version") or 0)
    except (TypeError, ValueError):
        raise AudioAffectError("INVALID_RECORD", "The analysis record has a non-numeric schema_version.")
    if schema_version != AFFECT_SCHEMA_VERSION:
        raise AudioAffectError("INVALID_RECORD", "Unsupported analysis record schema_version.")
    if str(record.get("status") or "") not in _ALLOWED_STATUSES:
        raise AudioAffectError("INVALID_RECORD", "The analysis record has an unsupported status.")
    if not isinstance(record.get("provider"), dict) or not isinstance(record.get("signal_analysis"), dict):
        raise AudioAffectError("INVALID_RECORD", "The analysis record lacks provider/signal identity.")
    _signal_identity(record.get("signal_analysis"))
    if not isinstance(record.get("signal_windows"), list) or not isinstance(record.get("context_windows"), list):
        raise AudioAffectError("INVALID_RECORD", "The analysis record must keep context_windows and signal_windows as lists.")
    if not isinstance(record.get("warnings"), list) or not isinstance(record.get("errors"), list):
        raise AudioAffectError("INVALID_RECORD", "The analysis record must keep warnings/errors as lists.")
    source = record.get("source")
    if not isinstance(source, dict) or not _SHA256_RE.match(str(source.get("main_audio_sha256") or "")):
        raise AudioAffectError("INVALID_RECORD", "The analysis record lacks the main audio hash.")
    if analysis_id.startswith("vocal_"):
        if not _SHA256_RE.match(str(record.get("main_audio_sha256") or "")):
            raise AudioAffectError("INVALID_RECORD", "A vocal record must record main_audio_sha256.")
        if not _SHA256_RE.match(str(source.get("vocal_stem_sha256") or "")):
            raise AudioAffectError("INVALID_RECORD", "A vocal record must record vocal_stem_sha256.")
    return record


def _record_identity(record: Dict[str, Any]) -> Dict[str, Any]:
    """The identity-bearing projection used to refuse overwriting an immutable record."""
    source = record.get("source") or {}
    if str(record.get("analysis_id", "")).startswith("main_"):
        return {
            "kind": "main",
            "main_audio_sha256": source.get("main_audio_sha256"),
            "decode": record.get("decode"),
            "provider": record.get("provider"),
            "signal_analysis": record.get("signal_analysis"),
        }
    return {
        "kind": "vocal",
        "main_audio_sha256": record.get("main_audio_sha256"),
        "vocal_stem_sha256": source.get("vocal_stem_sha256"),
        "vocal_stem_id": source.get("vocal_stem_id"),
        "vocal_stem_role": source.get("vocal_stem_role"),
        "decode": record.get("decode"),
        "provider": record.get("provider"),
        "signal_analysis": record.get("signal_analysis"),
    }


def _verify_analysis_id(record: Dict[str, Any]) -> None:
    """Refuse a fresh record whose id is not the hash of its own canonical identity."""
    source = record.get("source") or {}
    provider = record.get("provider") or {}
    signal_analysis = record.get("signal_analysis")
    decode = record.get("decode") if isinstance(record.get("decode"), dict) else None
    if str(record.get("analysis_id", "")).startswith("main_"):
        expected = main_analysis_id(source.get("main_audio_sha256"), provider, signal_analysis, decode)
    else:
        expected = vocal_analysis_id(
            str(record.get("main_audio_sha256") or ""),
            str(source.get("vocal_stem_sha256") or ""),
            str(source.get("vocal_stem_id") or ""),
            str(source.get("vocal_stem_role") or ""),
            provider,
            signal_analysis,
            decode,
        )
    if expected != record.get("analysis_id"):
        raise AudioAffectError(
            "INVALID_ANALYSIS_ID",
            "The record analysis_id is not the SHA-256 of its canonical identity.",
        )


# ----------------------------------------------------------------------------------------------------------------------
# Immutable record I/O, current pointer, history and pruning
# ----------------------------------------------------------------------------------------------------------------------

def analysis_path(project_folder: Any, analysis_id: str) -> str:
    analysis_id = str(analysis_id or "")
    if not _ANALYSIS_ID_RE.match(analysis_id):
        raise AudioAffectError("INVALID_ANALYSIS_ID", f"Invalid analysis id: {analysis_id!r}")
    return _affect_path(project_folder, ANALYSES_DIR_NAME, f"{analysis_id}.json")


def load_analysis_record(project_folder: Any, analysis_id: str) -> Optional[Dict[str, Any]]:
    path = analysis_path(project_folder, analysis_id)
    if not os.path.isfile(path):
        return None
    data = _read_json_file(path, None)
    if not isinstance(data, dict):
        raise AudioAffectError("ANALYSIS_CORRUPT", f"Analysis record {analysis_id} is not valid JSON.")
    return _validate_record(data)


def _promote_tmp_record(tmp_path: str, final_path: str) -> None:
    """Atomic promotion point; tests may monkeypatch this to simulate a failed write."""
    os.replace(tmp_path, final_path)


def write_analysis_record(project_folder: Any, record: Dict[str, Any]) -> Dict[str, Any]:
    """Promote a complete record atomically, or return the existing identical record.

    An identical identity is a deterministic cache hit and is never rewritten. A different record
    with the same id is refused because promoted records are immutable. A failed promotion leaves
    only files under ``tmp/`` and never exposes a partial record.
    """
    project = require_session(project_folder)
    _validate_record(record)
    measuring_provider = str((record.get("provider") or {}).get("id") or "")
    if measuring_provider not in SUPPORTED_ANALYSIS_PROVIDERS:
        raise AudioAffectError(
            "UNSUPPORTED_PROVIDER",
            f"Provider '{measuring_provider}' cannot be recorded as the measuring provider in this slice.",
        )
    kind = "main" if str(record["analysis_id"]).startswith("main_") else "vocal"
    final_path = analysis_path(project_folder, record["analysis_id"])
    with BUILDER_SAVE_LOCK:
        if os.path.isfile(final_path):
            existing = load_analysis_record(project_folder, record["analysis_id"])
            if existing is None:
                raise AudioAffectError("ANALYSIS_CORRUPT", "The existing analysis record could not be read.")
            if _canonical_json(_record_identity(existing)) != _canonical_json(_record_identity(record)):
                raise AudioAffectError(
                    "IMMUTABLE_RECORD",
                    "A different record already exists for this analysis identity; records are immutable.",
                )
            return {"record": existing, "created": False, "kind": kind}
        _verify_analysis_id(record)
        tmp_dir = _affect_path(project_folder, TMP_DIR_NAME, record["analysis_id"], create=True)
        tmp_path = os.path.join(tmp_dir, "record.json")
        _write_json(tmp_path, record)
        os.makedirs(os.path.dirname(final_path), exist_ok=True)
        _promote_tmp_record(tmp_path, final_path)
        shutil.rmtree(tmp_dir, ignore_errors=True)
        removed = _prune_analyses(project_folder, preserve={record["analysis_id"]})
        _prune_scene_views(project_folder)
        # Bounded housekeeping on a real write: stale temp folders and unreferenced corrupt records do not
        # accumulate forever, and active jobs/protected records are never touched.
        _cleanup_tmp(project_folder)
        quarantine_corrupt_records(project_folder)
        return {"record": record, "created": True, "kind": kind, "pruned": removed}


def list_analysis_records(project_folder: Any, kind: Optional[str] = None) -> List[Dict[str, Any]]:
    """All readable analysis records, newest first by ``created_at`` then analysis id.

    The file name is a content hash, so sorting by name would be an arbitrary order. History and
    "latest" consumers use the record's own timestamp instead.
    """
    folder = _affect_path(project_folder, ANALYSES_DIR_NAME)
    if not os.path.isdir(folder):
        return []
    records: List[Dict[str, Any]] = []
    for name in sorted(os.listdir(folder)):
        if not name.endswith(".json"):
            continue
        analysis_id = name[:-5]
        if not _ANALYSIS_ID_RE.match(analysis_id):
            continue
        if kind and not analysis_id.startswith(kind + "_"):
            continue
        data = _read_json_file(os.path.join(folder, name), None)
        if not isinstance(data, dict):
            continue
        try:
            records.append(_validate_record(data))
        except AudioAffectError:
            continue
    records.sort(key=lambda item: (str(item.get("created_at") or ""), str(item.get("analysis_id") or "")), reverse=True)
    return records


def _analysis_group_key(record: Dict[str, Any]) -> Tuple[Any, ...]:
    source = record.get("source") or {}
    provider = record.get("provider") if isinstance(record.get("provider"), dict) else {}
    provider_id = str(provider.get("id") or "")
    if str(record.get("analysis_id", "")).startswith("main_"):
        return ("main", str(source.get("main_audio_sha256") or ""), provider_id)
    return (
        "vocal",
        str(record.get("main_audio_sha256") or ""),
        str(source.get("vocal_stem_sha256") or ""),
        provider_id,
    )


def _collect_referenced_ids(value: Any, found: set) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            if key == "affect_analysis_id" and isinstance(item, str) and _ANALYSIS_ID_RE.match(item):
                found.add(item)
            elif key in ("affect_analysis_ids", "affect_analysis_history") and isinstance(item, list):
                for entry in item:
                    if isinstance(entry, str) and _ANALYSIS_ID_RE.match(entry):
                        found.add(entry)
            else:
                _collect_referenced_ids(item, found)
    elif isinstance(value, list):
        for item in value:
            _collect_referenced_ids(item, found)


def referenced_analysis_ids(project_folder: Any) -> set:
    """Read-only collection of ids referenced by the session or storyboard.

    The pruner may read these stores, but this module never writes either store.
    """
    project = _project_folder(project_folder)
    found: set = set()
    for path in (
        os.path.join(project, SESSION_NAME),
        os.path.join(project, "storyboard", "storyboard.json"),
    ):
        data = _read_json_file(path, None)
        if data is not None:
            _collect_referenced_ids(data, found)
    return found


def _prune_analyses(project_folder: Any, *, preserve: Optional[Iterable[str]] = None) -> List[str]:
    """Keep the newest 20 identities per source/provider, never pruning current or referenced ids."""
    current = load_current(project_folder)
    protected = set(preserve or set()) | referenced_analysis_ids(project_folder)
    for value in (current.get("main_analysis_id"), current.get("vocal_analysis_id")):
        if value:
            protected.add(value)
    groups: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = {}
    for record in list_analysis_records(project_folder):
        groups.setdefault(_analysis_group_key(record), []).append(record)
    removed: List[str] = []
    for records in groups.values():
        records.sort(key=lambda item: (str(item.get("created_at") or ""), str(item.get("analysis_id") or "")), reverse=True)
        kept: List[Dict[str, Any]] = []
        for record in records:
            if len(kept) < MAX_ANALYSES_PER_SOURCE or str(record["analysis_id"]) in protected:
                kept.append(record)
                continue
            try:
                os.unlink(analysis_path(project_folder, record["analysis_id"]))
                removed.append(str(record["analysis_id"]))
            except OSError:
                continue
    return removed


def _scene_view_identity(path: str) -> Tuple[str, Optional[str]]:
    data = _read_json_file(path, None)
    if not isinstance(data, dict):
        return "", None
    main_id = str(data.get("main_analysis_id") or "")
    vocal_id = data.get("vocal_analysis_id")
    return (
        main_id if _ANALYSIS_ID_RE.match(main_id) else "",
        str(vocal_id) if vocal_id and _ANALYSIS_ID_RE.match(str(vocal_id)) else None,
    )


def _prune_scene_views(project_folder: Any, *, preserve_paths: Optional[Iterable[str]] = None) -> List[str]:
    """Remove dangling/old derived scene views without deleting current or protected analysis views.

    A view whose main record was pruned is dangling. Views tied to current/referenced analyses are
    protected and capped per analysis. Unprotected views share the remaining ``MAX_SCENE_VIEWS`` budget
    (newest first), so the global retention cap is actually enforced rather than the budget being
    consumed by views that were already deleted.
    """
    folder = _affect_path(project_folder, SCENES_DIR_NAME)
    if not os.path.isdir(folder):
        return []
    preserve = {os.path.realpath(path) for path in (preserve_paths or [])}
    existing = {record["analysis_id"] for record in list_analysis_records(project_folder)}
    current = load_current(project_folder)
    protected = referenced_analysis_ids(project_folder)
    for value in (current.get("main_analysis_id"), current.get("vocal_analysis_id")):
        if value:
            protected.add(value)

    groups: Dict[Tuple[str, Optional[str]], List[str]] = {}
    removed: List[str] = []
    for name in sorted(os.listdir(folder)):
        if not name.endswith(".json"):
            continue
        path = os.path.join(folder, name)
        if not os.path.isfile(path):
            continue
        real_path = os.path.realpath(path)
        main_id, vocal_id = _scene_view_identity(path)
        dangling = not main_id or main_id not in existing or bool(vocal_id and vocal_id not in existing)
        if dangling and real_path not in preserve:
            try:
                os.unlink(path)
                removed.append(path)
            except OSError:
                pass
            continue
        groups.setdefault((main_id, vocal_id), []).append(real_path)

    protected_paths: set = set()
    unprotected: List[str] = []
    for (main_id, _vocal_id), paths in groups.items():
        paths.sort(key=lambda item: (os.path.getmtime(item), item), reverse=True)
        # Newest views per analysis are candidates. A current/protected analysis is never dropped by the
        # per-analysis cap; unprotected candidates then share the remaining global budget below.
        candidates = set(paths[:MAX_SCENE_VIEWS_PER_ANALYSIS]) | {path for path in paths if path in preserve}
        if main_id in protected:
            protected_paths |= candidates
        else:
            unprotected.extend(candidates)
        for path in paths:
            if path in candidates:
                continue
            try:
                os.unlink(path)
                removed.append(path)
            except OSError:
                continue

    unprotected = [path for path in unprotected if os.path.isfile(path)]
    unprotected.sort(key=lambda item: (os.path.getmtime(item), item), reverse=True)
    budget = max(0, MAX_SCENE_VIEWS - len(protected_paths))
    for path in unprotected[budget:]:
        if path in preserve:
            continue
        try:
            os.unlink(path)
            removed.append(path)
        except OSError:
            continue
    return removed



def _cleanup_tmp(project_folder: Any, *, now: Optional[float] = None) -> List[str]:
    """Remove stale temp working folders under ``affect/tmp``.

    A folder named by a verified active job's analysis id is never removed. Fresh folders are left
    alone so a write in progress is never disturbed.
    """
    folder = _affect_path(project_folder, TMP_DIR_NAME)
    if not os.path.isdir(folder):
        return []
    active = {
        str(job.get("analysis_id") or "")
        for job in _job_records_unsorted(project_folder)
        if job_is_active(job)
    }
    moment = time.time() if now is None else float(now)
    removed: List[str] = []
    folder_real = os.path.realpath(folder)
    for name in sorted(os.listdir(folder)):
        candidate = os.path.join(folder, name)
        if name in active:
            continue
        try:
            # Never follow a temp-root symlink during recursive deletion. A stale link itself may be
            # removed, but its target (including session/media directories) is always left untouched.
            if os.path.islink(candidate):
                age = moment - os.lstat(candidate).st_mtime
                if age >= TMP_MAX_AGE_SECONDS:
                    os.unlink(candidate)
                    removed.append(candidate)
                continue
            path = os.path.realpath(candidate)
            if os.path.commonpath([folder_real, path]) != folder_real or not os.path.isdir(candidate):
                continue
            age = moment - os.path.getmtime(candidate)
        except (OSError, ValueError):
            continue
        if age < TMP_MAX_AGE_SECONDS:
            continue
        shutil.rmtree(candidate, ignore_errors=True)
        if not os.path.exists(candidate):
            removed.append(candidate)
    return removed


def quarantine_corrupt_records(project_folder: Any, *, limit: int = MAX_QUARANTINE_MOVES_PER_RUN) -> List[str]:
    """Move unreferenced corrupt analysis records into ``affect/quarantine``.

    Corrupt files otherwise persist forever and are silently skipped by every reader. Only files whose
    analysis id is not the current pointer or referenced by the session/storyboard are moved, and the
    destination stays inside ``affect``. Valid records are never touched.
    """
    folder = _affect_path(project_folder, ANALYSES_DIR_NAME)
    if not os.path.isdir(folder):
        return []
    current = load_current(project_folder)
    protected = referenced_analysis_ids(project_folder)
    for value in (current.get("main_analysis_id"), current.get("vocal_analysis_id")):
        if value:
            protected.add(value)
    moved: List[str] = []
    for name in sorted(os.listdir(folder)):
        if len(moved) >= max(0, int(limit)):
            break
        if not name.endswith(".json"):
            continue
        analysis_id = name[:-5]
        if not _ANALYSIS_ID_RE.match(analysis_id) or analysis_id in protected:
            continue
        path = os.path.join(folder, name)
        data = _read_json_file(path, None)
        corrupt = not isinstance(data, dict)
        if not corrupt:
            try:
                _validate_record(data)
            except AudioAffectError:
                corrupt = True
        if not corrupt:
            continue
        quarantine = _affect_path(project_folder, QUARANTINE_DIR_NAME, create=True)
        os.makedirs(quarantine, exist_ok=True)
        destination = os.path.join(quarantine, f"{name}.{time.time_ns()}.quarantined")
        try:
            os.replace(path, destination)
            moved.append(destination)
        except OSError:
            continue
    return moved


def maintenance(project_folder: Any) -> Dict[str, List[str]]:
    """Bounded housekeeping: job history, stale temp folders, corrupt records, analyses and views.

    Active-process jobs, current/referenced analyses and protected scene views are preserved. This is
    the only cleanup entry point routes call, so a bounded scan never becomes an unbounded one.
    """
    project = _project_folder(project_folder)
    if not os.path.isdir(affect_folder(project)):
        return {"jobs": [], "tmp": [], "quarantined": [], "analyses": [], "scene_views": []}
    require_session(project)
    with BUILDER_SAVE_LOCK:
        return {
            "jobs": _prune_jobs(project),
            "tmp": _cleanup_tmp(project),
            "quarantined": quarantine_corrupt_records(project),
            "analyses": _prune_analyses(project),
            "scene_views": _prune_scene_views(project),
        }


def current_state(project_folder: Any, *, source: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Read-only current pointer plus freshness and vocal-join status. Never writes.

    A corrupt or future record in the pointer is reported, not allowed to break the whole state read.
    The saved main audio is resolved once with the metadata-cached hash (``force=False``); callers may
    pass that resolution in so one ``/state`` poll never hashes the whole file twice. ``vocal_fresh``
    says whether the current vocal record still matches the stem selected now: a replaced or missing
    stem invalidates only the vocal-derived evidence, never the main record.
    """
    preferences = load_preferences(project_folder)
    current = load_current(project_folder)
    main_record = None
    vocal_record = None
    main_error = ""
    vocal_error = ""
    if current.get("main_analysis_id"):
        try:
            main_record = load_analysis_record(project_folder, current["main_analysis_id"])
            if main_record is None:
                main_error = "The current main analysis record is missing."
        except AudioAffectError as exc:
            main_error = exc.message
    if current.get("vocal_analysis_id"):
        try:
            vocal_record = load_analysis_record(project_folder, current["vocal_analysis_id"])
            if vocal_record is None:
                vocal_error = "The current vocal analysis record is missing."
        except AudioAffectError as exc:
            vocal_error = exc.message
    if source is None:
        try:
            source = resolve_source(project_folder, force_hash=False)
        except AudioAffectError as exc:
            source = None
            if main_record:
                main_error = main_error or exc.message
    source_fresh: Optional[bool] = None
    source_reanalyze_reason = ""
    if main_record:
        record_hash = str((main_record.get("source") or {}).get("main_audio_sha256") or "")
        if source is None:
            source_fresh = False
            source_reanalyze_reason = "The saved main audio is missing or unreadable; re-analyze after loading it."
        else:
            source_fresh = str(source.get("content_sha256") or "") == record_hash
            if not source_fresh:
                source_reanalyze_reason = (
                    "The saved main audio changed after this analysis. Re-analyze the song before using its affect evidence."
                )
    vocal_stem = None
    vocal_fresh: Optional[bool] = None
    vocal_reanalyze_reason = ""
    if vocal_record:
        try:
            vocal_stem = resolve_vocal_stem(project_folder)
        except (AudioAffectError, OSError, ValueError, TypeError) as exc:
            vocal_stem = {"available": False, "reason": str(exc)}
        record_stem_hash = str((vocal_record.get("source") or {}).get("vocal_stem_sha256") or "")
        if not main_record or source_fresh is not True:
            vocal_fresh = False
            vocal_reanalyze_reason = "The main audio is stale, so the vocal analysis cannot be joined."
        elif not vocal_stem.get("available"):
            vocal_fresh = False
            vocal_reanalyze_reason = (
                str(vocal_stem.get("reason") or "").strip()
                or "The vocal timing stem is missing. Replace it and re-analyze to use vocal evidence."
            )
        elif str(vocal_stem.get("stem_sha256") or "") != record_stem_hash:
            vocal_fresh = False
            vocal_reanalyze_reason = (
                "The vocal timing stem changed after this analysis. Re-analyze to use its evidence."
            )
        else:
            vocal_fresh = True
    vocal_joined = bool(
        main_record
        and vocal_record
        and vocal_fresh is True
        and str(vocal_record.get("status") or "") in TERMINAL_STATUSES
        and str(vocal_record.get("main_audio_sha256") or "")
        == str((main_record.get("source") or {}).get("main_audio_sha256") or "")
    )
    effective_vocal = vocal_record if vocal_joined else None
    return {
        "preferences": preferences,
        "current": current,
        "main_record": main_record,
        "vocal_record": vocal_record,
        "effective_vocal_record": effective_vocal,
        "main_error": main_error,
        "vocal_error": vocal_error,
        "source": source,
        "source_fresh": source_fresh,
        "source_reanalyze_reason": source_reanalyze_reason,
        "vocal_stem": vocal_stem,
        "vocal_fresh": vocal_fresh,
        "vocal_reanalyze_reason": vocal_reanalyze_reason,
        "vocal_joined": vocal_joined,
        "history": list_analysis_records(project_folder),
    }


# ----------------------------------------------------------------------------------------------------------------------
# Job records (process identity for a later safe-cancel slice)
# ----------------------------------------------------------------------------------------------------------------------

def _process_start_time(pid: int) -> Optional[int]:
    """Linux ``/proc/<pid>/stat`` start time (clock ticks since boot), or ``None`` when unavailable."""
    try:
        with open(f"/proc/{int(pid)}/stat", "r", encoding="utf-8") as handle:
            text = handle.read()
        close = text.rfind(")")
        fields = text[close + 2 :].split()
        # Field 22 overall is starttime; after stripping pid/comm it is index 19.
        return int(fields[19])
    except (OSError, ValueError, IndexError):
        return None


def job_status(job: Dict[str, Any]) -> str:
    """The effective status of a job record, verifying a recorded running process.

    A ``running`` record whose pid, process group or ``/proc`` start time no longer matches is
    ``orphaned``: PID reuse and restarts are reported instead of being trusted.
    """
    status = str(job.get("status") or "")
    if status != "running":
        return status
    try:
        pid = int(job.get("pid"))
    except (TypeError, ValueError):
        return "orphaned"
    try:
        recorded_start = int(job.get("process_start_time"))
        recorded_group = int(job.get("process_group_id"))
    except (TypeError, ValueError):
        return "orphaned"
    actual_start = _process_start_time(pid)
    if actual_start is None or actual_start != recorded_start:
        return "orphaned"
    try:
        actual_group = int(os.getpgid(pid))
    except OSError:
        return "orphaned"
    if actual_group != recorded_group:
        return "orphaned"
    return "running"


def job_is_active(job: Dict[str, Any]) -> bool:
    """True while the recorded analysis process is verified alive (never delete such a job)."""
    return job_status(job) == "running"


def _process_identity_supported() -> bool:
    """Whether verified start-time identity is available (Linux ``/proc``)."""
    return os.path.isdir("/proc/self")


def job_is_finished(job: Dict[str, Any]) -> bool:
    """Whether a record may be superseded by a new run.

    A terminal status is finished. A stored ``running`` record is also finished when the platform can
    verify process identity (Linux) and that verification says the process is gone (``orphaned``), so a
    crashed run does not block a rerun. Where identity cannot be verified, ``running`` is treated as
    live/unknown and a new run must not clobber it.
    """
    status = str(job.get("status") or "")
    if status in TERMINAL_JOB_STATUSES:
        return True
    return status == "running" and _process_identity_supported() and job_status(job) == "orphaned"


def _jobs_folder(project_folder: Any) -> str:
    return _affect_path(project_folder, JOBS_DIR_NAME)


def _job_records_unsorted(project_folder: Any) -> List[Dict[str, Any]]:
    folder = _jobs_folder(project_folder)
    if not os.path.isdir(folder):
        return []
    records: List[Dict[str, Any]] = []
    for name in sorted(os.listdir(folder)):
        if not name.endswith(".json") or not _ANALYSIS_ID_RE.match(name[:-5]):
            continue
        data = _read_json_file(os.path.join(folder, name), None)
        if isinstance(data, dict):
            records.append(data)
    return records


def list_job_records(project_folder: Any) -> List[Dict[str, Any]]:
    """Job records, newest first by ``started_at`` (then ``finished_at``), never by file hash."""
    records = _job_records_unsorted(project_folder)

    def key(job: Dict[str, Any]) -> Tuple[str, str]:
        return (str(job.get("started_at") or job.get("finished_at") or ""), str(job.get("analysis_id") or ""))

    records.sort(key=key, reverse=True)
    return records


def _prune_jobs(project_folder: Any, *, preserve: Optional[Iterable[str]] = None) -> List[str]:
    """Keep a bounded job history. Active-process jobs and protected/referenced ids are never removed."""
    current = load_current(project_folder)
    protected = set(preserve or set()) | referenced_analysis_ids(project_folder)
    for value in (current.get("main_analysis_id"), current.get("vocal_analysis_id")):
        if value:
            protected.add(value)
    jobs = list_job_records(project_folder)
    keep_ids: set = set()
    for index, job in enumerate(jobs):
        analysis_id = str(job.get("analysis_id") or "")
        if index < MAX_JOB_RECORDS or job_is_active(job) or analysis_id in protected:
            keep_ids.add(analysis_id)
    removed: List[str] = []
    folder = _jobs_folder(project_folder)
    for job in jobs:
        analysis_id = str(job.get("analysis_id") or "")
        if analysis_id in keep_ids or not _ANALYSIS_ID_RE.match(analysis_id):
            continue
        try:
            os.unlink(os.path.join(folder, f"{analysis_id}.json"))
            removed.append(analysis_id)
        except OSError:
            continue
    return removed


def process_identity(pid: Optional[int] = None) -> Dict[str, Any]:
    """The pid, process group and verified start time recorded with a job."""
    pid_value = int(pid or os.getpid())
    try:
        process_group_id = int(os.getpgid(pid_value))
    except OSError:
        process_group_id = None
    return {
        "pid": pid_value,
        "process_group_id": process_group_id,
        "process_start_time": _process_start_time(pid_value),
    }


def write_job_record(
    project_folder: Any,
    *,
    analysis_id: str,
    status: str,
    provider: Optional[Dict[str, Any]] = None,
    source_hashes: Optional[Dict[str, Any]] = None,
    pid: Optional[int] = None,
    process_group_id: Optional[int] = None,
    process_start_time: Optional[int] = None,
    started_at: Optional[str] = None,
    finished_at: Optional[str] = None,
    error: str = "",
    result: Optional[Dict[str, Any]] = None,
    run_id: str = "",
) -> Dict[str, Any]:
    """Write a job record under ``jobs/`` with explicit per-run identity.

    One job file exists per analysis id, so the record must distinguish two runs of that analysis:

    * the parent generates a new ``run_id`` for every run, writes ``running`` with it and passes it to
      the worker;
    * a terminal record is never downgraded to a non-terminal status **of the same run** (a late parent
      write cannot erase its own worker's result);
    * a terminal record from a **different** run is superseded by the new run's ``running`` record, so
      a rerun (including a vocal-enable rerun) is visible, active and cancellable;
    * a run never overwrites another live run's record, and an old worker's terminal write cannot
      overwrite a newer run's record.

    A write without a ``run_id`` inherits the existing record's run id, which keeps the previous
    same-run behaviour for legacy callers and records without a run id. Job history is bounded here,
    while active-process and protected/referenced jobs are never removed.
    """
    project = require_session(project_folder)
    if not _ANALYSIS_ID_RE.match(str(analysis_id or "")):
        raise AudioAffectError("INVALID_ANALYSIS_ID", "The job has an invalid analysis id.")
    identity = process_identity(pid)
    record = {
        "analysis_id": analysis_id,
        "run_id": normalize_run_id(run_id),
        "status": str(status or "queued"),
        "pid": int(pid) if pid is not None else identity["pid"],
        "process_group_id": process_group_id if process_group_id is not None else identity["process_group_id"],
        "process_start_time": process_start_time if process_start_time is not None else identity["process_start_time"],
        "started_at": started_at or _utc_now(),
        "finished_at": finished_at,
        "provider": dict(provider or {}),
        "source_hashes": dict(source_hashes or {}),
        "error": str(error or ""),
        "result": dict(result or {}),
    }
    path = _affect_path(project, JOBS_DIR_NAME, f"{analysis_id}.json")
    with BUILDER_SAVE_LOCK:
        existing = _read_json_file(path, None)
        if isinstance(existing, dict):
            existing_run = normalize_run_id(existing.get("run_id"))
            if not record["run_id"]:
                # A record without a run id belongs to whatever run currently owns the file. This is the
                # legacy same-run behaviour for callers that predate run identity.
                record["run_id"] = existing_run
            same_run = existing_run == record["run_id"]
            existing_terminal = job_is_finished(existing)
            new_terminal = record["status"] in TERMINAL_JOB_STATUSES
            if same_run:
                # A late parent `running` write must never erase its own worker's terminal result.
                if existing_terminal and not new_terminal:
                    return existing
            else:
                # A different run may not overwrite a live run, and an old run may not overwrite the
                # newer run that superseded it. A new run supersedes an older terminal/orphaned record.
                if new_terminal or not existing_terminal:
                    return existing
        _write_json(path, record)
        if record["status"] in TERMINAL_JOB_STATUSES:
            _prune_jobs(project, preserve={record["analysis_id"]})
    return record



def read_job_record(project_folder: Any, analysis_id: str) -> Optional[Dict[str, Any]]:
    if not _ANALYSIS_ID_RE.match(str(analysis_id or "")):
        raise AudioAffectError("INVALID_ANALYSIS_ID", "The job has an invalid analysis id.")
    data = _read_json_file(_affect_path(project_folder, JOBS_DIR_NAME, f"{analysis_id}.json"), None)
    return data if isinstance(data, dict) else None


# ----------------------------------------------------------------------------------------------------------------------
# Analysis orchestration (local signal only)
# ----------------------------------------------------------------------------------------------------------------------

def _signal_measurement_error(exc: Exception) -> AudioAffectError:
    return AudioAffectError("AUDIO_SIGNAL_FAILED", f"Local signal analysis failed: {exc}")


def _ffmpeg_path() -> str:
    """The system FFmpeg, else imageio-ffmpeg's bundled binary. Never a shell string."""
    for candidate in ("ffmpeg",):
        try:
            result = subprocess.run([candidate, "-version"], capture_output=True, check=False, timeout=20)
            if result.returncode == 0:
                return candidate
        except (OSError, subprocess.SubprocessError):
            pass
    try:
        import imageio_ffmpeg  # type: ignore

        return str(imageio_ffmpeg.get_ffmpeg_exe())
    except Exception as exc:  # noqa: BLE001 - reported as an actionable analysis error
        raise AudioAffectError(
            "AUDIO_DECODE_FAILED",
            "FFmpeg was not found, so this compressed audio cannot be decoded for local analysis.",
        ) from exc


def _decode_audio_to_wav(source_path: str, target_path: str) -> None:
    """Deterministically decode any supported source to mono PCM WAV with a fixed FFmpeg argv.

    ``shell=False`` always. The argv and settings are recorded in ``audio_input_identity``; no lossy
    intermediate is written, and the caller removes the temp folder after measuring.
    """
    if not source_path or not os.path.isfile(source_path):
        raise AudioAffectError("AUDIO_MISSING", f"The audio file is missing: {os.path.basename(str(source_path))}.")
    os.makedirs(os.path.dirname(target_path), exist_ok=True)
    command = [
        _ffmpeg_path(),
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        source_path,
        "-map",
        "0:a:0",
        "-vn",
        "-sn",
        "-dn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        str(DECODER_SAMPLE_RATE_HZ),
        "-ac",
        str(DECODER_CHANNELS),
        "-f",
        "wav",
        target_path,
    ]
    try:
        result = subprocess.run(command, capture_output=True, shell=False, timeout=300, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        raise AudioAffectError("AUDIO_DECODE_FAILED", f"The audio could not be decoded ({exc}).") from exc
    if result.returncode != 0 or not os.path.isfile(target_path) or os.path.getsize(target_path) <= 0:
        detail = (result.stderr or b"").decode("utf-8", errors="replace").strip()[-400:]
        raise AudioAffectError(
            "AUDIO_DECODE_FAILED",
            f"The audio could not be decoded to PCM WAV{(': ' + detail) if detail else '.'}",
        )


def _prepare_analysis_input(project_folder: Any, source: Dict[str, Any], analysis_id: str, *, name: str = "decoded.wav"):
    """Return ``(wav_path, cleanup)`` for measuring ``source``; temp PCM lives under ``affect/tmp/<id>/``.

    A readable PCM WAV is used directly (fast path, no temp write). Anything else is decoded once into a
    contained temp folder. ``cleanup`` always removes that folder, so no decoded copy is left behind.
    ``name`` keeps a vocal stem and its reference mix in separate files inside the same temp folder.
    """
    identity = source.get("audio_input") if isinstance(source.get("audio_input"), dict) else {}
    if identity.get("kind") == "wav":
        return str(source["path"]), (lambda: None)
    tmp_dir = _affect_path(project_folder, TMP_DIR_NAME, str(analysis_id), create=True)
    target = os.path.join(tmp_dir, name)
    try:
        _decode_audio_to_wav(str(source["path"]), target)
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise

    def cleanup() -> None:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        try:
            os.rmdir(_affect_path(project_folder, TMP_DIR_NAME))
        except OSError:
            pass

    return target, cleanup


def _recheck_main_source(project_folder: Any, expected_sha256: str) -> Dict[str, Any]:
    live = resolve_source(project_folder, force_hash=True)
    if str(live.get("content_sha256") or "") != str(expected_sha256 or ""):
        raise AudioAffectError(
            "SOURCE_CHANGED",
            "The main audio changed while Audio Affect was running. Nothing was promoted; try again.",
        )
    return live


def _recheck_vocal_stem(vocal: Dict[str, Any]) -> None:
    path = str(vocal.get("path") or "")
    expected = str(vocal.get("stem_sha256") or "")
    if not path or not expected or not os.path.isfile(path):
        raise AudioAffectError("SOURCE_CHANGED", "The vocal stem disappeared or became unreadable during analysis.")
    try:
        actual = timing_stems._hash_file(path)
    except OSError as exc:
        raise AudioAffectError("SOURCE_CHANGED", f"The vocal stem could not be re-read ({exc}).") from exc
    if actual != expected:
        raise AudioAffectError(
            "SOURCE_CHANGED",
            "The vocal stem changed while Audio Affect was running. Nothing stale was promoted; try again.",
        )


def _require_runnable_provider(preferences: Dict[str, Any], provider_id: Optional[str] = None) -> Optional[Any]:
    """Return a validated model adapter, or ``None`` for the built-in signal provider.

    A selected model is never substituted with local-only evidence. Its manifest, hashes, license audit,
    isolated runtime and execution flag must all validate before any audio work begins.
    """
    requested = str(provider_id or preferences.get("provider_id") or DEFAULT_PROVIDER_ID)
    if requested == DEFAULT_PROVIDER_ID:
        return None
    entry = provider_registry.catalog_entry(requested)
    if entry.get("available"):
        return provider_registry.model_module(requested)
    raise AudioAffectError(
        "PROVIDER_UNAVAILABLE",
        str(entry.get("reason") or f"Provider '{requested}' cannot run in this build."),
        provider_id=requested,
        artifacts_valid=bool(entry.get("artifacts_valid")),
        runtime_ready=bool(entry.get("runtime_ready")),
        execution_enabled=bool(entry.get("execution_enabled")),
        provider_code=str(entry.get("code") or ""),
    )


def analyze_main(
    project_folder: Any,
    *,
    preferences: Optional[Dict[str, Any]] = None,
    provider_id: Optional[str] = None,
    write: bool = True,
) -> Dict[str, Any]:
    """Measure and (optionally) promote the independent main signal record."""
    preferences = _normalize_preferences(preferences) if preferences is not None else load_preferences(project_folder)
    model_provider = _require_runnable_provider(preferences, provider_id)
    selected_provider = preferences["provider_id"]
    measuring_provider = str(provider_id or selected_provider or DEFAULT_PROVIDER_ID)
    source = resolve_source(project_folder)
    provider = _provider_descriptor(
        measuring_provider,
        selected_provider_id=selected_provider,
        signal_analysis=None,
    )
    analysis_id = main_analysis_id(source["content_sha256"], provider, None, source.get("audio_input"))
    model_tmp_dir = None
    if model_provider is not None:
        model_tmp_dir = _affect_path(project_folder, TMP_DIR_NAME, str(analysis_id), create=True)
        os.makedirs(model_tmp_dir, exist_ok=True)
    wav_path, cleanup = _prepare_analysis_input(project_folder, source, analysis_id)
    modeled: Optional[Dict[str, Any]] = None
    try:
        measured = signal_provider.analyze_signal(wav_path)
        if model_provider is not None:
            modeled = model_provider.run_context_analysis(
                str(source["path"]),
                int(source["duration_us"]),
                output_dir=model_tmp_dir,
            )
            expected_model_identity = {
                key: value for key, value in provider.items()
                if key not in ("selected_provider_id", "signal_artifact_sha256")
            }
            if modeled.get("provider") != expected_model_identity:
                raise AudioAffectError(
                    "PROVIDER_IDENTITY_CHANGED",
                    "The model manifest or artifacts changed during analysis. "
                    "No predictions were promoted; run analyze again.",
                )
    except signal_provider.SignalError as exc:
        raise _signal_measurement_error(exc) from exc
    except provider_contract.ProviderContractError as exc:
        raise AudioAffectError(exc.code, exc.message, **exc.details) from exc
    finally:
        cleanup()
        if model_tmp_dir:
            shutil.rmtree(model_tmp_dir, ignore_errors=True)
            try:
                os.rmdir(_affect_path(project_folder, TMP_DIR_NAME))
            except OSError:
                pass
    context_windows = (modeled or {}).get("context_windows") or []
    record_status = "complete"
    if model_provider is not None and any(
        int((window.get("coverage") or {}).get("valid_model_frames") or 0) == 0
        for window in context_windows
    ):
        record_status = "partial"
    record = build_main_record(
        source,
        signal_windows=measured["signal_windows"],
        context_windows=context_windows,
        status=record_status,
        warnings=list(measured.get("warnings") or []) + list((modeled or {}).get("warnings") or []),
        errors=list(measured.get("errors") or []) + list((modeled or {}).get("errors") or []),
        provider_id=measuring_provider,
        selected_provider_id=selected_provider,
        signal_analysis=measured["signal_analysis"],
        provider_descriptor=provider,
    )
    if write:
        _recheck_main_source(project_folder, source["content_sha256"])
        result = write_analysis_record(project_folder, record)
    else:
        result = {"record": record, "created": True, "kind": "main", "pruned": []}
    return {**result, "source": source, "signal_analysis": measured["signal_analysis"]}


def analyze_vocal(
    project_folder: Any,
    *,
    main_source: Optional[Dict[str, Any]] = None,
    preferences: Optional[Dict[str, Any]] = None,
    provider_id: Optional[str] = None,
    write: bool = True,
) -> Dict[str, Any]:
    """Measure and (optionally) promote the independent vocal signal record.

    A missing file/hash or a stale manifest hash returns a visible reason instead of building an
    invalid record. Measurement failures also return a reason; error-status records are never
    promoted or pointed at.
    """
    preferences = _normalize_preferences(preferences) if preferences is not None else load_preferences(project_folder)
    _require_runnable_provider(preferences, provider_id)
    selected_provider = preferences["provider_id"]
    # Vocal records are intentionally signal-only even when the main mix uses a model. Record the actual
    # measuring provider and retain the model selection separately instead of claiming model inference.
    measuring_provider = DEFAULT_PROVIDER_ID
    source = main_source or resolve_source(project_folder)
    vocal = resolve_vocal_stem(project_folder)
    if not vocal.get("available") or not vocal.get("stem_sha256") or not vocal.get("path"):
        return {
            "record": None,
            "created": False,
            "kind": "vocal",
            "reason": vocal.get("reason") or "The vocal stem is not available for analysis.",
            "error": "",
            "available": False,
            "vocal": vocal,
        }
    vocal_input = audio_input_identity(str(vocal.get("path") or ""))
    vocal["audio_input"] = vocal_input
    main_input = source.get("audio_input") or audio_input_identity(str(source.get("path") or ""))
    source = {**source, "audio_input": main_input}
    provider = _provider_descriptor(measuring_provider, selected_provider_id=selected_provider, signal_analysis=None)
    analysis_id = vocal_analysis_id(
        source["content_sha256"],
        str(vocal.get("stem_sha256") or ""),
        str(vocal.get("stem_id") or ""),
        str(vocal.get("role") or ""),
        provider,
        None,
        {"source": vocal_input, "reference": main_input},
    )
    vocal_cleanup = lambda: None
    main_cleanup = lambda: None
    try:
        vocal_path, vocal_cleanup = _prepare_analysis_input(
            project_folder, {**vocal, "audio_input": vocal_input}, analysis_id, name="vocal.wav"
        )
        main_path, main_cleanup = _prepare_analysis_input(
            project_folder, source, analysis_id, name="reference.wav"
        )
        measured = signal_provider.analyze_signal(vocal_path, reference_path=main_path, role="vocal")
    except signal_provider.SignalError as exc:
        return {
            "record": None,
            "created": False,
            "kind": "vocal",
            "reason": f"Vocal signal analysis failed: {exc}",
            "error": str(exc),
            "available": True,
            "vocal": vocal,
        }
    finally:
        vocal_cleanup()
        main_cleanup()
    record = build_vocal_record(
        source,
        vocal,
        signal_windows=measured["signal_windows"],
        warnings=list(measured.get("warnings") or []) + list(vocal.get("warnings") or []),
        errors=measured.get("errors"),
        provider_id=measuring_provider,
        selected_provider_id=selected_provider,
        signal_analysis=measured["signal_analysis"],
    )
    if write:
        _recheck_main_source(project_folder, source["content_sha256"])
        _recheck_vocal_stem(vocal)
        result = write_analysis_record(project_folder, record)
    else:
        result = {"record": record, "created": True, "kind": "vocal", "pruned": []}
    return {**result, "reason": vocal.get("reason"), "error": "", "available": True, "vocal": vocal}


def analyze_project_audio(
    project_folder: Any,
    *,
    include_vocal: Optional[bool] = None,
    preferences: Optional[Dict[str, Any]] = None,
    write: bool = True,
    expected_analysis_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Run the selected signal/model analysis and (optionally) update the pointer.

    Measurement and source rechecks happen before any promotion. A validated model adds main-mix context
    through its isolated runner; local signal windows are retained. If the main audio changed mid-run,
    nothing is promoted. If the vocal stem is unavailable or changed, the main record is promoted and
    the pointer remains main-only with a visible reason. This never starts a server or touches a session,
    storyboard or media file; writes stay under ``project_audio/affect/**``.
    """
    prefs = _normalize_preferences(preferences) if preferences is not None else load_preferences(project_folder)
    want_vocal = bool(prefs["include_vocal"]) if include_vocal is None else bool(include_vocal)
    main_result = analyze_main(project_folder, preferences=prefs, write=False)
    _recheck_main_source(project_folder, main_result["source"]["content_sha256"])
    vocal_result: Dict[str, Any]
    if want_vocal:
        vocal_result = analyze_vocal(
            project_folder,
            main_source=main_result["source"],
            preferences=prefs,
            write=False,
        )
        if vocal_result.get("record"):
            # A main-audio change is a whole-run abort. Only a stem-only change degrades to main-only.
            _recheck_main_source(project_folder, main_result["source"]["content_sha256"])
            try:
                _recheck_vocal_stem(vocal_result.get("vocal") or {})
            except AudioAffectError as exc:
                vocal_result = {
                    "record": None,
                    "created": False,
                    "kind": "vocal",
                    "reason": exc.message,
                    "error": exc.message,
                    "available": False,
                }
    else:
        vocal_result = {
            "record": None,
            "created": False,
            "kind": "vocal",
            "reason": "Vocal analysis is disabled in preferences.",
            "error": "",
            "available": False,
        }

    actual_analysis_id = str((main_result.get("record") or {}).get("analysis_id") or "")
    if expected_analysis_id and actual_analysis_id != str(expected_analysis_id):
        # This check must precede the first record/pointer write. A route/job identity is a commitment
        # to one exact provider+source configuration, not a label to apply to a later configuration.
        raise AudioAffectError(
            "ANALYSIS_ID_CHANGED",
            "The analysis identity changed while the job was starting. Nothing was promoted; run analyze again.",
            expected_analysis_id=str(expected_analysis_id),
            actual_analysis_id=actual_analysis_id,
        )

    if not write:
        return {
            "preferences": prefs,
            "include_vocal": want_vocal,
            "source": main_result["source"],
            "main": main_result,
            "vocal": vocal_result,
        }

    # Final main gate before the first promotion. A main change here aborts before any record or
    # current-pointer write. After this point only stem-only failures may degrade to main-only.
    _recheck_main_source(project_folder, main_result["source"]["content_sha256"])
    main_written = write_analysis_record(project_folder, main_result["record"])
    vocal_written = None
    if vocal_result.get("record"):
        try:
            _recheck_vocal_stem(vocal_result.get("vocal") or {})
            vocal_written = write_analysis_record(project_folder, vocal_result["record"])
            vocal_result = {**vocal_result, **vocal_written}
        except AudioAffectError as exc:
            vocal_result = {
                "record": None,
                "created": False,
                "kind": "vocal",
                "reason": exc.message,
                "error": exc.message,
                "available": False,
            }
    save_current(
        project_folder,
        main_analysis_id=main_written["record"]["analysis_id"],
        vocal_analysis_id=(
            vocal_written["record"]["analysis_id"]
            if vocal_written and str(vocal_written["record"].get("status")) in ("complete", "partial")
            else None
        ),
        preferences_revision=prefs["preferences_revision"],
    )
    return {
        "preferences": prefs,
        "include_vocal": want_vocal,
        "source": main_result["source"],
        "main": main_written,
        "vocal": vocal_result,
    }


# ----------------------------------------------------------------------------------------------------------------------
# Scene ranges and pure aggregation
# ----------------------------------------------------------------------------------------------------------------------

def _scene_seconds_to_us(value: Any) -> int:
    """Convert seconds to integer microseconds with ``int(round(seconds * 1_000_000))``."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise AudioAffectError("INVALID_SCENES", f"A scene time is not a number: {value!r}")
    if not math.isfinite(number) or number < 0:
        raise AudioAffectError("INVALID_SCENES", f"A scene time is not a finite non-negative number: {value!r}")
    return int(round(number * 1_000_000.0))


def normalize_scenes(scenes: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Normalise saved/request scenes to ``{scene_id, start_us, end_us}`` integer tuples."""
    if not isinstance(scenes, (list, tuple)):
        raise AudioAffectError("INVALID_SCENES", "Scenes must be a list.")
    normalized: List[Dict[str, Any]] = []
    seen_ids: set = set()
    for index, scene in enumerate(scenes):
        if not isinstance(scene, dict):
            raise AudioAffectError("INVALID_SCENES", f"Scene {index + 1} must be an object.")
        scene_id = str(scene.get("scene_id") or scene.get("id") or "").strip()
        if not scene_id:
            raise AudioAffectError("INVALID_SCENES", f"Scene {index + 1} has no scene_id.")
        if scene_id in seen_ids:
            raise AudioAffectError("INVALID_SCENES", f"Duplicate scene_id: {scene_id}.")
        seen_ids.add(scene_id)
        if "start_us" in scene or "end_us" in scene:
            try:
                start_us = int(scene.get("start_us"))
                end_us = int(scene.get("end_us"))
            except (TypeError, ValueError):
                raise AudioAffectError("INVALID_SCENES", f"Scene {scene_id} has non-integer microseconds.")
        else:
            start_us = _scene_seconds_to_us(scene.get("start"))
            end_us = _scene_seconds_to_us(scene.get("end"))
        if start_us < 0 or end_us < 0:
            raise AudioAffectError("INVALID_SCENES", f"Scene {scene_id} has a negative time.")
        if end_us < start_us:
            raise AudioAffectError("INVALID_SCENES", f"Scene {scene_id} ends before it starts.")
        normalized.append({"scene_id": scene_id, "start_us": start_us, "end_us": end_us})
    return normalized


def scenes_from_session(project_folder: Any) -> List[Dict[str, Any]]:
    """Saved session segments as integer-microsecond scene ranges. Reads only."""
    project = _project_folder(project_folder)
    data = _read_json_file(os.path.join(project, SESSION_NAME), {})
    segments = data.get("segments") if isinstance(data, dict) and isinstance(data.get("segments"), list) else []
    scenes: List[Dict[str, Any]] = []
    for segment in segments:
        if not isinstance(segment, dict):
            continue
        scene_id = str(segment.get("id") or "").strip()
        if not scene_id:
            continue
        try:
            start_us = _scene_seconds_to_us(segment.get("start"))
            end_us = _scene_seconds_to_us(segment.get("end"))
        except AudioAffectError:
            continue
        if end_us < start_us:
            continue
        scenes.append({"scene_id": scene_id, "start_us": start_us, "end_us": end_us})
    return scenes


def session_scene_revision(project_folder: Any) -> int:
    project = _project_folder(project_folder)
    data = _read_json_file(os.path.join(project, SESSION_NAME), {})
    if not isinstance(data, dict):
        return 0
    try:
        return max(0, int(data.get("builder_save_revision") or 0))
    except (TypeError, ValueError):
        return 0


def scene_ranges_sha256(scenes: Sequence[Dict[str, Any]]) -> str:
    normalized = normalize_scenes(scenes)
    tuples = sorted((scene["scene_id"], scene["start_us"], scene["end_us"]) for scene in normalized)
    return _sha256_canonical([[scene_id, start_us, end_us] for scene_id, start_us, end_us in tuples])


def _finite(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _percentile(values: Sequence[float], percentile: float) -> float:
    if not values:
        raise ValueError("A percentile needs at least one value.")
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


def _median(values: Sequence[float]) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2.0


def _effective_bounds(window: Dict[str, Any]) -> Tuple[int, int]:
    """Real-audio bounds inside a window, falling back to the raw window when support is absent.

    Model providers may zero-pad a window to a fixed length. ``support_start_us``/``support_end_us``
    record only real audio, so overlap and coverage must use those bounds. Raw ``start_us``/``end_us``
    remain in the record for provenance.
    """
    raw_start = int(window.get("start_us", 0))
    raw_end = int(window.get("end_us", raw_start))
    if raw_end < raw_start:
        raw_start, raw_end = raw_end, raw_start
    try:
        start = int(window.get("support_start_us")) if window.get("support_start_us") is not None else raw_start
        end = int(window.get("support_end_us")) if window.get("support_end_us") is not None else raw_end
    except (TypeError, ValueError):
        return raw_start, raw_end
    start = max(raw_start, min(start, raw_end))
    end = max(start, min(end, raw_end))
    return start, end


def _positive_overlap(window: Dict[str, Any], scene: Dict[str, Any]) -> int:
    start, end = _effective_bounds(window)
    start = max(start, int(scene["start_us"]))
    end = min(end, int(scene["end_us"]))
    return max(0, end - start)


def _window_center(window: Dict[str, Any]) -> int:
    start, end = _effective_bounds(window)
    return (start + end) // 2


def _center_inside(window: Dict[str, Any], scene: Dict[str, Any]) -> bool:
    center = _window_center(window)
    return int(scene["start_us"]) <= center < int(scene["end_us"])


def _valid_window(window: Dict[str, Any], key: str) -> bool:
    coverage = window.get("coverage") if isinstance(window.get("coverage"), dict) else {}
    try:
        return int(coverage.get(key) or 0) > 0
    except (TypeError, ValueError):
        return False


def _union_ratio(windows: Sequence[Dict[str, Any]], scene: Dict[str, Any], valid_key: str) -> float:
    duration = int(scene["end_us"]) - int(scene["start_us"])
    if duration <= 0:
        return 0.0
    intervals: List[Tuple[int, int]] = []
    for window in windows:
        if not _valid_window(window, valid_key):
            continue
        window_start, window_end = _effective_bounds(window)
        start = max(window_start, int(scene["start_us"]))
        end = min(window_end, int(scene["end_us"]))
        if end > start:
            intervals.append((start, end))
    if not intervals:
        return 0.0
    intervals.sort()
    merged: List[List[int]] = []
    for start, end in intervals:
        if not merged or start > merged[-1][1]:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    covered = sum(end - start for start, end in merged)
    return round(min(1.0, covered / duration), 6)


def _weighted_mean(pairs: Sequence[Tuple[float, int]]) -> Optional[float]:
    total_weight = sum(weight for _, weight in pairs)
    if total_weight <= 0:
        return None
    return math.fsum(value * weight for value, weight in pairs) / total_weight


def _sign(value: Optional[float]) -> int:
    if value is None or value == 0:
        return 0
    return 1 if value > 0 else -1


def _theil_sen_slope(values: Sequence[float]) -> Optional[float]:
    if len(values) < 2:
        return None
    slopes: List[float] = []
    for left in range(len(values) - 1):
        for right in range(left + 1, len(values)):
            denominator = right - left
            if denominator:
                slopes.append((float(values[right]) - float(values[left])) / denominator)
    return _median(slopes)


def _trend(
    values: Sequence[float],
    ratio: float,
    *,
    min_centers: int = 3,
    ratio_min: float = 0.8,
    delta_threshold: float = 0.15,
    mixed_range: float = 0.25,
) -> Tuple[str, Optional[float]]:
    """Versioned initial trend rule used for both modeled context and local intensity.

    ``mixed`` needs both a wide range (``mixed_range``) and a slope whose sign disagrees with the
    endpoint delta. A series that merely has a small endpoint delta is not mixed: a single early jump
    followed by a flat hold is ``stable``, not evidence of uneven movement.
    """
    clean = [float(value) for value in values if _finite(value) is not None]
    if len(clean) < min_centers or ratio < ratio_min:
        return "insufficient_context", None
    third = max(1, len(clean) // 3)
    endpoint_delta = (_median(clean[-third:]) or 0.0) - (_median(clean[:third]) or 0.0)
    slope = _theil_sen_slope(clean)
    span = max(clean) - min(clean)
    agrees = slope is not None and _sign(slope) != 0 and _sign(slope) == _sign(endpoint_delta)
    if abs(endpoint_delta) >= delta_threshold and agrees:
        return ("rising" if endpoint_delta > 0 else "falling"), round(endpoint_delta, 6)
    if span >= mixed_range and not agrees:
        return "mixed", round(endpoint_delta, 6)
    return "stable", round(endpoint_delta, 6)


def _normalize_native(value: float) -> float:
    """Native 1-9 valence/arousal -> display-only -1..1. Native values stay in the record."""
    return (float(value) - 5.0) / 4.0


def _context_block(scene: Dict[str, Any], windows: Sequence[Dict[str, Any]], context_ratio: float) -> Dict[str, Any]:
    overlapping = [(window, _positive_overlap(window, scene)) for window in windows]
    overlapping = [(window, weight) for window, weight in overlapping if weight > 0]
    valid = [(window, weight) for window, weight in overlapping if _valid_window(window, "valid_model_frames")]
    block: Dict[str, Any] = {
        "status": "insufficient_coverage" if not valid else "ok",
        "valence_native_mean": None,
        "valence_native_range": None,
        "arousal_native_mean": None,
        "arousal_native_range": None,
        "valence_trend": "insufficient_context",
        "arousal_trend": "insufficient_context",
        "valence_endpoint_delta": None,
        "arousal_endpoint_delta": None,
        "mood_scores_weighted": {},
        "mood_top": [],
        "overlap_window_count": len(overlapping),
        "trend_window_count": sum(1 for window, _ in overlapping if _center_inside(window, scene)),
    }
    if not valid:
        return block

    valence_pairs: List[Tuple[float, int]] = []
    arousal_pairs: List[Tuple[float, int]] = []
    mood_totals: Dict[str, float] = {}
    mood_weights: Dict[str, float] = {}
    for window, weight in valid:
        context = window.get("context") if isinstance(window.get("context"), dict) else {}
        valence = _finite(context.get("valence_native"))
        arousal = _finite(context.get("arousal_native"))
        if valence is not None:
            valence_pairs.append((valence, weight))
        if arousal is not None:
            arousal_pairs.append((arousal, weight))
        scores = context.get("mood_scores") if isinstance(context.get("mood_scores"), dict) else {}
        for label, score in scores.items():
            numeric = _finite(score)
            if numeric is None:
                continue
            mood_totals[label] = mood_totals.get(label, 0.0) + numeric * weight
            mood_weights[label] = mood_weights.get(label, 0.0) + weight

    valence_mean = _weighted_mean(valence_pairs)
    arousal_mean = _weighted_mean(arousal_pairs)
    if valence_mean is not None:
        block["valence_native_mean"] = round(valence_mean, 6)
        block["valence_native_range"] = [
            round(min(value for value, _ in valence_pairs), 6),
            round(max(value for value, _ in valence_pairs), 6),
        ]
    if arousal_mean is not None:
        block["arousal_native_mean"] = round(arousal_mean, 6)
        block["arousal_native_range"] = [
            round(min(value for value, _ in arousal_pairs), 6),
            round(max(value for value, _ in arousal_pairs), 6),
        ]

    weighted_moods = {
        str(label): round(total / mood_weights[label], 6)
        for label, total in mood_totals.items()
        if mood_weights.get(label, 0.0) > 0
    }
    block["mood_scores_weighted"] = {label: weighted_moods[label] for label in sorted(weighted_moods)}
    block["mood_top"] = [
        {"label": label, "score": score}
        for label, score in sorted(weighted_moods.items(), key=lambda item: (-item[1], item[0]))[:3]
    ]

    center_windows = [window for window, _ in overlapping if _center_inside(window, scene)]
    center_windows.sort(key=_window_center)
    valence_series = [
        _normalize_native(value)
        for value in (
            _finite((window.get("context") or {}).get("valence_native"))
            for window in center_windows
            if _valid_window(window, "valid_model_frames")
        )
        if value is not None
    ]
    arousal_series = [
        _normalize_native(value)
        for value in (
            _finite((window.get("context") or {}).get("arousal_native"))
            for window in center_windows
            if _valid_window(window, "valid_model_frames")
        )
        if value is not None
    ]
    valence_trend, valence_delta = _trend(valence_series, context_ratio)
    arousal_trend, arousal_delta = _trend(arousal_series, context_ratio)
    block["valence_trend"] = valence_trend
    block["arousal_trend"] = arousal_trend
    block["valence_endpoint_delta"] = valence_delta
    block["arousal_endpoint_delta"] = arousal_delta
    return block


def _track_normalizer(windows: Sequence[Dict[str, Any]]):
    values = []
    for window in windows:
        if not _valid_window(window, "valid_signal_frames"):
            continue
        local = window.get("local") if isinstance(window.get("local"), dict) else {}
        rms = _finite(local.get("rms"))
        if rms is not None:
            values.append(rms)
    if not values:
        return lambda value: 0.0
    low = _percentile(values, 5.0)
    high = _percentile(values, 95.0)
    if high <= low:
        return lambda value: 0.0
    span = high - low
    return lambda value: max(0.0, min(1.0, (float(value) - low) / span))


def _local_block(scene: Dict[str, Any], windows: Sequence[Dict[str, Any]], signal_ratio: float, normalizer) -> Dict[str, Any]:
    centers = [
        window
        for window in windows
        if _valid_window(window, "valid_signal_frames") and _center_inside(window, scene)
    ]
    centers.sort(key=_window_center)
    intensities: List[float] = []
    for window in centers:
        local = window.get("local") if isinstance(window.get("local"), dict) else {}
        rms = _finite(local.get("rms"))
        if rms is not None:
            intensities.append(normalizer(rms))
    trend, delta = _trend(intensities, signal_ratio)
    block: Dict[str, Any] = {
        "mean": None,
        "p05": None,
        "p95": None,
        "first_third_median": None,
        "last_third_median": None,
        "endpoint_delta": delta,
        "trend": trend,
        "vocal_activity_mean": None,
        "vocal_to_mix_energy_ratio_mean": None,
        "trend_window_count": len(centers),
    }
    if intensities:
        block["mean"] = round(math.fsum(intensities) / len(intensities), 6)
        block["p05"] = round(_percentile(intensities, 5.0), 6)
        block["p95"] = round(_percentile(intensities, 95.0), 6)
        third = max(1, len(intensities) // 3)
        block["first_third_median"] = round(_median(intensities[:third]) or 0.0, 6)
        block["last_third_median"] = round(_median(intensities[-third:]) or 0.0, 6)
    return block


def _vocal_evidence(scene: Dict[str, Any], vocal_windows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    centers = [
        window
        for window in vocal_windows
        if _valid_window(window, "valid_signal_frames") and _center_inside(window, scene)
    ]
    activities: List[float] = []
    ratios: List[float] = []
    for window in centers:
        local = window.get("local") if isinstance(window.get("local"), dict) else {}
        activity = _finite(local.get("vocal_activity"))
        ratio = _finite(local.get("vocal_to_mix_energy_ratio"))
        if activity is not None:
            activities.append(activity)
        if ratio is not None:
            ratios.append(ratio)
    return {
        "vocal_activity_mean": round(math.fsum(activities) / len(activities), 6) if activities else None,
        "vocal_to_mix_energy_ratio_mean": round(math.fsum(ratios) / len(ratios), 6) if ratios else None,
    }


def _coverage_quality(context_ratio: float, signal_ratio: float) -> str:
    if context_ratio <= 0 and signal_ratio <= 0:
        return "insufficient_coverage"
    if context_ratio < 1.0 or signal_ratio < 1.0:
        return "partial"
    return "uncalibrated"


def _observation_text(context: Dict[str, Any], local: Dict[str, Any]) -> str:
    parts: List[str] = []
    if context.get("status") == "ok":
        valence_value = context.get("valence_native_mean")
        arousal_value = context.get("arousal_native_mean")
        valence = _normalize_native(valence_value) if valence_value is not None else None
        arousal = _normalize_native(arousal_value) if arousal_value is not None else None
        valence_word = (
            "low-valence" if valence is not None and valence <= -0.25
            else "high-valence" if valence is not None and valence >= 0.25
            else "mid-valence" if valence is not None else ""
        )
        activity_word = (
            "high-activity" if arousal is not None and arousal >= 0.25
            else "low-activity" if arousal is not None and arousal <= -0.25
            else "mid-activity" if arousal is not None else ""
        )
        if valence_word and activity_word:
            parts.append(f"{valence_word}, {activity_word} surrounding context")
        elif valence_word:
            parts.append(f"{valence_word} surrounding context; arousal activity unavailable")
        elif activity_word:
            parts.append(f"{activity_word} surrounding context; valence unavailable")
        else:
            parts.append("modeled context has no usable valence or arousal")
    else:
        parts.append("no modeled context coverage")
    trend_words = {
        "rising": "local intensity rises",
        "falling": "local intensity falls",
        "stable": "local intensity is stable",
        "mixed": "local intensity moves unevenly",
    }
    if local.get("trend") in trend_words:
        parts.append(trend_words[local["trend"]])
    else:
        parts.append("local intensity has insufficient coverage for a within-scene trend")
    sentence = "Observed audio affect (estimated, non-binding): " + "; ".join(parts) + "."
    if context.get("status") == "ok" and (
        int(context.get("trend_window_count") or 0) < 3
        or str(context.get("valence_trend")) == "insufficient_context"
    ):
        sentence += " No modeled within-scene trend is available for this short scene."
    sentence += " It is uncertain evidence about the music, not a claim about anyone's felt emotion."
    return sentence


def aggregate_scenes(
    main_record: Dict[str, Any],
    scenes: Sequence[Dict[str, Any]],
    *,
    vocal_record: Optional[Dict[str, Any]] = None,
    scene_revision: int = 0,
) -> Dict[str, Any]:
    """Purely aggregate an existing analysis over scene ranges. No provider and no inference."""
    _validate_record(main_record)
    normalized = normalize_scenes(scenes)
    context_windows = [window for window in main_record.get("context_windows") or [] if isinstance(window, dict)]
    signal_windows = [window for window in main_record.get("signal_windows") or [] if isinstance(window, dict)]
    normalizer = _track_normalizer(signal_windows)

    main_sha256 = str((main_record.get("source") or {}).get("main_audio_sha256") or "")
    if vocal_record is not None:
        try:
            _validate_record(vocal_record)
        except AudioAffectError:
            vocal_record = None
    vocal_joined = bool(
        vocal_record
        and str(vocal_record.get("status") or "") in ("complete", "partial")
        and str(vocal_record.get("main_audio_sha256") or "") == main_sha256
    )
    vocal_id = str(vocal_record.get("analysis_id")) if vocal_joined and vocal_record else None
    vocal_windows = [window for window in (vocal_record or {}).get("signal_windows") or [] if isinstance(window, dict)] if vocal_joined else []

    aggregated: List[Dict[str, Any]] = []
    for scene in normalized:
        context_ratio = _union_ratio(context_windows, scene, "valid_model_frames")
        signal_ratio = _union_ratio(signal_windows, scene, "valid_signal_frames")
        context = _context_block(scene, context_windows, context_ratio)
        local = _local_block(scene, signal_windows, signal_ratio, normalizer)
        if vocal_joined:
            local.update(_vocal_evidence(scene, vocal_windows))
        aggregated.append(
            {
                "scene_id": scene["scene_id"],
                "start_us": scene["start_us"],
                "end_us": scene["end_us"],
                "context": context,
                "local_intensity": local,
                "coverage": {
                    "context_ratio": context_ratio,
                    "signal_ratio": signal_ratio,
                    "quality": _coverage_quality(context_ratio, signal_ratio),
                },
                "observation_text": _observation_text(context, local),
            }
        )

    return {
        "schema_version": AFFECT_SCHEMA_VERSION,
        "main_analysis_id": main_record["analysis_id"],
        "vocal_analysis_id": vocal_id,
        "scene_revision": max(0, int(scene_revision or 0)),
        "scene_ranges_sha256": scene_ranges_sha256(normalized),
        "scenes": aggregated,
    }


def scene_affect_path(project_folder: Any, scene_record: Dict[str, Any]) -> str:
    main_id = str(scene_record.get("main_analysis_id") or "")
    vocal_id = str(scene_record.get("vocal_analysis_id") or "none")
    ranges_hash = str(scene_record.get("scene_ranges_sha256") or "")
    if not (_ANALYSIS_ID_RE.match(main_id) and main_id.startswith("main_")) or not _SHA256_RE.match(ranges_hash):
        raise AudioAffectError("INVALID_SCENE_RECORD", "The scene record has no valid main id or scene_ranges_sha256.")
    if vocal_id != "none" and not (_ANALYSIS_ID_RE.match(vocal_id) and vocal_id.startswith("vocal_")):
        raise AudioAffectError("INVALID_SCENE_RECORD", "The scene record has an invalid vocal id.")
    name = f"{main_id}__{vocal_id}__{ranges_hash}.json"
    return _affect_path(project_folder, SCENES_DIR_NAME, name)


def save_scene_affect(project_folder: Any, scene_record: Dict[str, Any]) -> Dict[str, Any]:
    """Write a disposable derived scene view atomically. No inference and no provider call."""
    project = require_session(project_folder)
    if not isinstance(scene_record, dict):
        raise AudioAffectError("INVALID_SCENE_RECORD", "A scene record must be an object.")
    path = scene_affect_path(project, scene_record)
    with BUILDER_SAVE_LOCK:
        _write_json(path, scene_record)
        _prune_scene_views(project, preserve_paths={path})
    return {"path": path, "scene_record": scene_record}


def build_scene_affect(
    project_folder: Any,
    *,
    main_record: Optional[Dict[str, Any]] = None,
    vocal_record: Optional[Dict[str, Any]] = None,
    scenes: Optional[Sequence[Dict[str, Any]]] = None,
    scene_revision: Optional[int] = None,
) -> Dict[str, Any]:
    """Aggregate the current (or supplied) records over saved/request scenes and save the view."""
    project = require_session(project_folder)
    current = load_current(project)
    main = main_record or (load_analysis_record(project, current["main_analysis_id"]) if current.get("main_analysis_id") else None)
    if not main:
        raise AudioAffectError("ANALYSIS_NOT_FOUND", "No current main analysis is available to aggregate.")
    if vocal_record is None and current.get("vocal_analysis_id"):
        vocal_record = load_analysis_record(project, current["vocal_analysis_id"])
    scene_list = scenes if scenes is not None else scenes_from_session(project)
    revision = session_scene_revision(project) if scene_revision is None else scene_revision
    record = aggregate_scenes(main, scene_list, vocal_record=vocal_record, scene_revision=revision)
    save_scene_affect(project, record)
    return record


def scene_affect_consumption(
    project_folder: Any,
    *,
    require_enabled: bool = True,
) -> Dict[str, Any]:
    """Resolve the current records for a consumption read, checking that they are still fresh.

    The saved main audio is resolved once with the metadata-cached hash (``force=False``). A replaced
    or missing main audio means no affect evidence at all: the record describes bytes that are no
    longer the song. A replaced or missing vocal stem invalidates only the vocal-derived fields; the
    main evidence stays usable and ``vocal_analysis_id`` is reported as ``None``.
    """
    try:
        project = _project_folder(project_folder)
        affect_folder(project, create=False)
        if require_enabled and not load_preferences(project).get("use_affect_in_story_build"):
            return {
                "available": False,
                "enabled": False,
                "reason": "Use affect in Story Build is disabled.",
                "source_fresh": None,
                "vocal_fresh": None,
                "vocal_reanalyze_reason": "",
                "main_record": None,
                "vocal_record": None,
            }
    except AudioAffectError as exc:
        return {
            "available": False,
            "enabled": False,
            "reason": exc.message,
            "source_fresh": None,
            "vocal_fresh": None,
            "vocal_reanalyze_reason": "",
            "main_record": None,
            "vocal_record": None,
        }
    state = current_state(project)
    main_record = state.get("main_record")
    base = {
        "enabled": True,
        "source_fresh": state.get("source_fresh"),
        "vocal_fresh": state.get("vocal_fresh"),
        "vocal_reanalyze_reason": str(state.get("vocal_reanalyze_reason") or ""),
        "source_reanalyze_reason": str(state.get("source_reanalyze_reason") or ""),
        "main_record": main_record,
        "vocal_record": state.get("effective_vocal_record"),
        "current": state.get("current"),
        "source": state.get("source"),
    }
    if not main_record:
        return {**base, "available": False, "reason": "No current main analysis is available."}
    if str(main_record.get("status") or "") not in TERMINAL_STATUSES:
        return {**base, "available": False, "reason": "The current main analysis is incomplete."}
    if state.get("source_fresh") is not True:
        return {
            **base,
            "available": False,
            "reason": base["source_reanalyze_reason"]
            or "The saved main audio changed after this analysis. Re-analyze before using its affect evidence.",
        }
    return {**base, "available": True, "reason": ""}


def build_scene_affect_current(
    project_folder: Any,
    *,
    scenes: Optional[Sequence[Dict[str, Any]]] = None,
    scene_revision: Optional[int] = None,
) -> Dict[str, Any]:
    """Aggregate over saved/request scenes only when the current records are still fresh.

    Returns ``available=False`` with a reason instead of consuming a record whose source was replaced.
    When available, the derived view is saved (bounded by the scene-view retention) as before.
    """
    project = require_session(project_folder)
    consumption = scene_affect_consumption(project)
    base = {
        "available": bool(consumption["available"]),
        "enabled": bool(consumption["enabled"]),
        "reason": str(consumption.get("reason") or ""),
        "source_fresh": consumption.get("source_fresh"),
        "vocal_fresh": consumption.get("vocal_fresh"),
        "vocal_reanalyze_reason": consumption.get("vocal_reanalyze_reason") or "",
    }
    if not consumption["available"]:
        return {**base, "record": None}
    scene_list = scenes if scenes is not None else scenes_from_session(project)
    revision = session_scene_revision(project) if scene_revision is None else scene_revision
    record = aggregate_scenes(
        consumption["main_record"],
        scene_list,
        vocal_record=consumption.get("vocal_record"),
        scene_revision=revision,
    )
    save_scene_affect(project, record)
    return {**base, "record": record}



def filter_scene_affect(
    scene_record: Dict[str, Any],
    scenes: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Keep only evidence whose ``scene_id`` and payload start/end still match exactly.

    An unsaved realignment therefore drops or reaggregates stale evidence instead of silently reusing
    an observation from different boundaries.
    """
    if not isinstance(scene_record, dict):
        raise AudioAffectError("INVALID_SCENE_RECORD", "A scene record must be an object.")
    payload = {scene["scene_id"]: (scene["start_us"], scene["end_us"]) for scene in normalize_scenes(scenes)}
    kept: List[Dict[str, Any]] = []
    dropped: List[str] = []
    for entry in scene_record.get("scenes") or []:
        if not isinstance(entry, dict):
            continue
        scene_id = str(entry.get("scene_id") or "")
        expected = payload.get(scene_id)
        if expected and (int(entry.get("start_us", -1)), int(entry.get("end_us", -1))) == expected:
            kept.append(entry)
        else:
            dropped.append(scene_id)
    return {
        "scenes": kept,
        "dropped_scene_ids": dropped,
        "complete": not dropped and len(kept) == len(payload),
        "scene_ranges_sha256": scene_ranges_sha256(scenes),
    }


def audio_affect_enabled(project_folder: Any) -> bool:
    """True only when the project opted in. A missing/invalid folder is not an error here."""
    try:
        return bool(load_preferences(project_folder).get("use_affect_in_story_build"))
    except AudioAffectError:
        return False


def scene_affect_evidence(
    project_folder: Any,
    scenes: Sequence[Dict[str, Any]],
    *,
    require_enabled: bool = True,
) -> Dict[str, Dict[str, Any]]:
    """Read-only Story Build evidence for ``scenes``, keyed by ``scene_id``.

    The scenes are the consumption ranges, so evidence is always aggregated in memory over those exact
    ranges rather than reused from a saved scene view: an unsaved realignment therefore cannot reuse an
    observation made for different boundaries. A disabled preference, a missing/unsafe project folder,
    no current analysis, corrupt records or a scene with insufficient coverage returns no evidence for
    that scene (``{}`` for the whole call) instead of raising or inventing a neutral result.

    The current records are resolved with the metadata-cached hash at consumption time. A replaced main
    audio returns no evidence at all; a replaced/missing vocal stem drops only the vocal-derived fields
    (``vocal_analysis_id`` is ``None``) and keeps the main evidence. Each entry carries ``vocal_fresh``
    and ``vocal_reanalyze_reason`` so a consumer can say why vocal evidence is absent.
    """
    try:
        normalized = normalize_scenes(scenes)
    except AudioAffectError:
        return {}
    if not normalized:
        return {}
    consumption = scene_affect_consumption(project_folder, require_enabled=require_enabled)
    if not consumption.get("available"):
        return {}
    try:
        record = aggregate_scenes(
            consumption["main_record"],
            normalized,
            vocal_record=consumption.get("vocal_record"),
            scene_revision=session_scene_revision(_project_folder(project_folder)),
        )
    except AudioAffectError:
        return {}
    filtered = filter_scene_affect(record, normalized)
    evidence: Dict[str, Dict[str, Any]] = {}
    for entry in filtered["scenes"]:
        coverage = entry.get("coverage") if isinstance(entry.get("coverage"), dict) else {}
        if str(coverage.get("quality") or "") == "insufficient_coverage":
            continue
        if not str(entry.get("observation_text") or "").strip():
            continue
        scene_id = str(entry.get("scene_id") or "")
        if not scene_id:
            continue
        evidence[scene_id] = {
            "scene_id": scene_id,
            "start_us": entry.get("start_us"),
            "end_us": entry.get("end_us"),
            "observation_text": str(entry["observation_text"]),
            "analysis_id": str(record.get("main_analysis_id") or ""),
            "vocal_analysis_id": record.get("vocal_analysis_id"),
            "vocal_fresh": consumption.get("vocal_fresh"),
            "vocal_reanalyze_reason": str(consumption.get("vocal_reanalyze_reason") or ""),
            "context": entry.get("context"),
            "local_intensity": entry.get("local_intensity"),
            "coverage": coverage,
        }
    return evidence
