"""HTTP routes for measured vocal mode (singing vs. speaking) evidence.

``GET /vocal_mode`` is a read-only review view: provider availability with its exact reason, the current
record's summary, and one measured entry per saved scene (mode, status, coverage, confidence, the
performance the measurement supports, and up to two approved timed lyric cues). It never writes.

``POST /vocal_mode/analyze`` is the explicit analysis action. It runs the pinned SMAD provider on the
authoritative full mix in an isolated CPU subprocess, then promotes one immutable record. It refuses with
an actionable reason when the provider is unavailable, and it never enables the Story Build opt-in, never
writes the session or story layer, and never changes the original audio.

Routes
------
GET  /vrgdg/music_builder/audio_affect/vocal_mode?project_folder=...
POST /vrgdg/music_builder/audio_affect/vocal_mode/analyze
"""

from __future__ import annotations

import asyncio
import re
from typing import Any, Dict, List, Optional

from aiohttp import web

from . import audio_affect as aa
from . import audio_affect_speech as vm

ROUTE_PREFIX = "/vrgdg/music_builder/audio_affect/vocal_mode"
ROUTES = ("", "/analyze")

_HTTP_STATUS = {
    "PROJECT_MISSING": 400,
    "PROJECT_UNSAFE": 400,
    "AUDIO_MISSING": 400,
    "AUDIO_DURATION_UNKNOWN": 400,
    "AUDIO_DECODE_FAILED": 400,
    "AUDIO_TOO_SHORT": 400,
    "SOURCE_CHANGED": 409,
    "INVALID_REQUEST": 400,
    "INVALID_SCENES": 400,
    "INVALID_ANALYSIS_ID": 400,
    "INVALID_RECORD": 409,
    "UNSUPPORTED_PROVIDER": 400,
    "PROVIDER_UNAVAILABLE": 409,
    "ARTIFACT_INVALID": 409,
    "LICENSE_INVALID": 409,
    "PROVIDER_OUTPUT_INVALID": 502,
    "ANALYSIS_CORRUPT": 409,
    "ANALYSIS_NOT_FOUND": 404,
    "IMMUTABLE_RECORD": 409,
    "SESSION_MISSING": 409,
}


# ----------------------------------------------------------------------------------------------------------------------
# Validation and response helpers (kept local so this module never imports the affect route module)
# ----------------------------------------------------------------------------------------------------------------------

def _project(payload: Any) -> str:
    """Non-creating project validation plus Audio Affect containment and a saved session."""
    value = payload.get("project_folder") if isinstance(payload, dict) else None
    project = aa._project_folder(value)
    aa.affect_folder(project, create=False)
    return aa.require_session(project)


def _error_response(exc: BaseException) -> web.Response:
    if isinstance(exc, aa.AudioAffectError):
        body = {"ok": False, "error": exc.message, "code": exc.code, "details": dict(exc.details)}
        return web.json_response(body, status=_HTTP_STATUS.get(exc.code, 400))
    if isinstance(exc, (ValueError, TypeError, KeyError)):
        return web.json_response(
            {"ok": False, "error": "Invalid vocal mode request.", "code": "INVALID_REQUEST", "details": {}},
            status=400,
        )
    print(f"[VRGDG Vocal Mode] unexpected route failure: {type(exc).__name__}: {exc}")
    return web.json_response(
        {"ok": False, "error": "Unexpected vocal mode failure.", "code": "INTERNAL_ERROR", "details": {}},
        status=500,
    )


async def _handle_get(request: web.Request, operation) -> web.Response:
    payload: Dict[str, Any] = {key: request.query.get(key) for key in request.query}
    try:
        result = await asyncio.to_thread(operation, payload)
    except Exception as exc:  # noqa: BLE001 - route boundary converts to a stable error body
        return _error_response(exc)
    return web.json_response({"ok": True, **(result or {})})


async def _handle_post(request: web.Request, operation) -> web.Response:
    try:
        payload = await request.json()
        if not isinstance(payload, dict):
            raise aa.AudioAffectError("INVALID_REQUEST", "The request must be a JSON object.")
        result = await asyncio.to_thread(operation, payload)
    except Exception as exc:  # noqa: BLE001
        return _error_response(exc)
    return web.json_response({"ok": True, **(result or {})})


# ----------------------------------------------------------------------------------------------------------------------
# Operations
# ----------------------------------------------------------------------------------------------------------------------

def _scenes_block(project: str, scenes: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    evidence = vm.scenes_evidence(project, scenes=scenes)
    entries = []
    for entry in evidence.get("scenes") or []:
        item = dict(entry)
        item["performance_hint"] = vm.performance_hint(entry)
        item["observation_text"] = vm.observation_text(entry)
        entries.append(item)
    return {
        "available": bool(evidence.get("available")),
        "reason": str(evidence.get("reason") or ""),
        "source_fresh": bool(evidence.get("source_fresh")),
        "analysis_id": str(evidence.get("analysis_id") or ""),
        "window_us": int(evidence.get("window_us") or 0),
        # Cue provenance and the measurement's precision travel with the evidence, so no caller has to assume
        # the 4 s window is cue-accurate or that approved cues existed.
        "lyric_source": str(evidence.get("lyric_source") or ""),
        "lyric_binding": str(evidence.get("lyric_binding") or ""),
        "lyric_available": bool(evidence.get("lyric_available")),
        "lyric_stale": bool(evidence.get("lyric_stale")),
        "lyric_reason": str(evidence.get("lyric_reason") or ""),
        "precision_us": int(evidence.get("precision_us") or 0),
        "limitations": [str(item) for item in evidence.get("limitations") or []],
        "scenes": entries,
    }


def state_operation(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Read-only: availability, current record summary and per-scene measured evidence."""
    project = _project(payload)
    result = vm.state(project)
    block = _scenes_block(project)
    # The record identity and its freshness stay from ``state``; the scene block only contributes the
    # per-scene view and its own availability verdict, so an unavailable view never blanks the record id.
    result.update({
        "available": block["available"],
        "reason": block["reason"],
        "scenes": block["scenes"],
        "window_us": block["window_us"],
        "lyric_source": block["lyric_source"],
        "lyric_binding": block["lyric_binding"],
        "lyric_available": block["lyric_available"],
        "lyric_stale": block["lyric_stale"],
        "lyric_reason": block["lyric_reason"],
        "precision_us": block["precision_us"],
        "limitations": block["limitations"],
    })
    return result


def analyze_operation(payload: Dict[str, Any], *, classifier=None) -> Dict[str, Any]:
    """Explicit analysis of the authoritative full mix. Writes one record and the pointer only."""
    project = _project(payload)
    expected = str(payload.get("main_audio_sha256") or payload.get("expected_main_audio_sha256") or "").strip().lower()
    if expected and not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise aa.AudioAffectError(
            "INVALID_REQUEST",
            "main_audio_sha256 must be the current 64-hex main-audio hash when it is supplied.",
        )
    analysis = vm.analyze(
        project,
        expected_main_audio_sha256=expected or None,
        classifier=classifier,
    )
    record = analysis["record"]
    return {
        "analysis_id": str(record.get("analysis_id") or ""),
        "created": bool(analysis.get("created")),
        "status": str(record.get("status") or ""),
        "window_count": int(analysis.get("window_count") or 0),
        "uncovered_window_count": int(analysis.get("uncovered_window_count") or 0),
        # A partial record can be superseded by a better attempt; both records stay on disk.
        "recovered_from": str(analysis.get("recovered_from") or ""),
        "reason": str(analysis.get("reason") or ""),
        "warnings": [str(item) for item in record.get("warnings") or []],
        "scenes": _scenes_block(project),
    }


# ----------------------------------------------------------------------------------------------------------------------
# Registration
# ----------------------------------------------------------------------------------------------------------------------

def register_vocal_mode_routes(server_instance) -> None:
    """Register the vocal mode routes once on the active PromptServer instance."""
    if getattr(server_instance, "_vrgdg_vocal_mode_routes_registered", False):
        return
    try:
        setattr(server_instance, "_vrgdg_vocal_mode_routes_registered", True)
    except Exception:
        pass

    @server_instance.routes.get(ROUTE_PREFIX)
    async def vrgdg_vocal_mode_state(request: web.Request) -> web.Response:
        return await _handle_get(request, state_operation)

    @server_instance.routes.post(ROUTE_PREFIX + "/analyze")
    async def vrgdg_vocal_mode_analyze(request: web.Request) -> web.Response:
        return await _handle_post(request, analyze_operation)
