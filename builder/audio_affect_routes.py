"""HTTP routes for the optional Audio Affect Map (backend slices 2–3).

The selected local-signal or validated model provider can run. The Story Build routes are explicit:
``/suggest`` produces optional mood suggestions for one act without writing anything, and ``/apply`` writes
accepted suggestions through the server-side Agent API save path. All other writes remain under
``project_audio/affect/**``. ``/lyric_alignment`` is a read-only approved-cue evidence view.

Routes
------
GET  /vrgdg/music_builder/audio_affect/state?project_folder=...
POST /vrgdg/music_builder/audio_affect/preferences
POST /vrgdg/music_builder/audio_affect/analyze
GET  /vrgdg/music_builder/audio_affect/scenes?project_folder=...
GET  /vrgdg/music_builder/audio_affect/lyric_alignment?project_folder=...
POST /vrgdg/music_builder/audio_affect/suggest
POST /vrgdg/music_builder/audio_affect/apply
POST /vrgdg/music_builder/audio_affect/cancel

The local analysis runs in a small separate process group (``builder.audio_affect_worker``) so
cancellation can verify the recorded PID and process start time before signalling it. Queue checks
are injectable for tests and never take a network target from a request.
"""

from __future__ import annotations

import asyncio
import os
import re
import signal
import subprocess
import sys
from typing import Any, Dict, List, Optional, Tuple

from aiohttp import web

from . import audio_affect as aa
from . import audio_affect_lyrics
from .audio_affect_providers import registry as provider_registry
from .save_lock import BUILDER_SAVE_LOCK

ROUTE_PREFIX = "/vrgdg/music_builder/audio_affect"
ROUTES = ("/state", "/preferences", "/analyze", "/scenes", "/lyric_alignment", "/suggest", "/apply", "/cancel")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

KNOWN_PROVIDER_IDS = set(provider_registry.known_provider_ids())

_HTTP_STATUS = {
    "PROJECT_MISSING": 400,
    "PROJECT_UNSAFE": 400,
    "AUDIO_MISSING": 400,
    "AUDIO_DURATION_UNKNOWN": 400,
    "AUDIO_SIGNAL_FAILED": 400,
    "AUDIO_DECODE_FAILED": 400,
    "SOURCE_CHANGED": 409,
    "QUEUE_BUSY": 409,
    "JOB_ACTIVE": 409,
    "JOB_NOT_FOUND": 404,
    "ANALYSIS_NOT_FOUND": 404,
    "INVALID_REQUEST": 400,
    "INVALID_PREFERENCES": 400,
    "INVALID_SCENES": 400,
    "INVALID_SCENE_RECORD": 400,
    "INVALID_ANALYSIS_ID": 400,
    "UNSUPPORTED_PROVIDER": 400,
    "PROVIDER_UNAVAILABLE": 409,
    "ARTIFACT_INVALID": 409,
    "LICENSE_INVALID": 409,
    "PROVIDER_OUTPUT_INVALID": 502,
    "ANALYSIS_CORRUPT": 409,
    "IMMUTABLE_RECORD": 409,
    "JOB_START_FAILED": 500,
    "AFFECT_DISABLED": 400,
    "SESSION_MISSING": 409,
    "NO_STORY_PLAN": 409,
    "STALE_REVISION": 409,
    "MOOD_LOCKED": 409,
    "SUGGESTION_MISSING": 409,
}


# ----------------------------------------------------------------------------------------------------------------------
# Route-facing validation and response helpers
# ----------------------------------------------------------------------------------------------------------------------

def _project(payload: Any) -> str:
    """Non-creating project validation plus affect-folder containment and a saved session.

    A directory that merely exists is never enough: every route here reads or writes a Builder project,
    so ``vrgdg_builder_session.json`` is required before any read or write.
    """
    value = payload.get("project_folder") if isinstance(payload, dict) else None
    project = aa._project_folder(value)
    aa.affect_folder(project, create=False)
    return aa.require_session(project)


def _validate_project(project: str) -> str:
    """Repeat the non-creating containment and session checks immediately before reading evidence."""
    repeated = aa._project_folder(project)
    aa.affect_folder(repeated, create=False)
    return aa.require_session(repeated)


def _provider_catalog() -> List[Dict[str, Any]]:
    """Dynamic catalog from pinned manifests; never a static availability claim."""
    return provider_registry.provider_catalog()


def _error_payload(exc: BaseException) -> Tuple[Dict[str, Any], int]:
    if isinstance(exc, aa.AudioAffectError):
        return (
            {
                "ok": False,
                "error": exc.message,
                "code": exc.code,
                "details": dict(exc.details),
            },
            _HTTP_STATUS.get(exc.code, 400),
        )
    if isinstance(exc, (ValueError, TypeError, KeyError)):
        return (
            {"ok": False, "error": "Invalid Audio Affect request.", "code": "INVALID_REQUEST", "details": {}},
            400,
        )
    if isinstance(exc, web.HTTPException):
        return (
            {"ok": False, "error": "Invalid Audio Affect request body.", "code": "INVALID_REQUEST", "details": {}},
            400,
        )
    print(f"[VRGDG Audio Affect] unexpected route failure: {type(exc).__name__}: {exc}")
    return (
        {"ok": False, "error": "Unexpected Audio Affect failure.", "code": "INTERNAL_ERROR", "details": {}},
        500,
    )


def _error_response(exc: BaseException) -> web.Response:
    body, status = _error_payload(exc)
    return web.json_response(body, status=status)


async def _handle_post(request: web.Request, operation) -> web.Response:
    payload: Any = {}
    try:
        payload = await request.json()
        if not isinstance(payload, dict):
            raise aa.AudioAffectError("INVALID_REQUEST", "The request must be a JSON object.")
        result = await asyncio.to_thread(operation, payload)
    except Exception as exc:  # noqa: BLE001 - route boundary converts to a stable error body
        return _error_response(exc)
    return web.json_response({"ok": True, **(result or {})})


async def _handle_get(request: web.Request, operation) -> web.Response:
    payload: Any = {key: request.query.get(key) for key in request.query}
    try:
        result = await asyncio.to_thread(operation, payload)
    except Exception as exc:  # noqa: BLE001
        return _error_response(exc)
    return web.json_response({"ok": True, **(result or {})})


# ----------------------------------------------------------------------------------------------------------------------
# Jobs, queue checks and cancellation
# ----------------------------------------------------------------------------------------------------------------------

def _read_job_records(project: str) -> List[Dict[str, Any]]:
    """Job records newest first by ``started_at``; never ordered by the analysis-id file name."""
    return aa.list_job_records(project)


def _effective_job_status(job: Dict[str, Any]) -> str:
    return aa.job_status(job)


def _job_summary(job: Dict[str, Any]) -> Dict[str, Any]:
    status = _effective_job_status(job)
    error = str(job.get("error") or "")
    if status == "orphaned" and not error:
        error = "The recorded process is no longer alive or no longer matches its start time."
    return {
        "analysis_id": str(job.get("analysis_id") or ""),
        "run_id": str(job.get("run_id") or ""),
        "status": status,
        "pid": job.get("pid"),
        "process_group_id": job.get("process_group_id"),
        "process_start_time": job.get("process_start_time"),
        "started_at": job.get("started_at"),
        "finished_at": job.get("finished_at"),
        "error": error,
        "result": job.get("result") if isinstance(job.get("result"), dict) else {},
        "provider": job.get("provider") if isinstance(job.get("provider"), dict) else {},
        "source_hashes": job.get("source_hashes") if isinstance(job.get("source_hashes"), dict) else {},
    }


def _active_jobs(project: str) -> List[Dict[str, Any]]:
    return [job for job in _read_job_records(project) if _effective_job_status(job) == "running"]


def _queue_activity() -> Dict[str, Any]:
    """Read the Builder/ComfyUI, Agent GPU and isolated H3 queue depths.

    Tests patch this function. No request value is used as a host, port or URL.
    """
    activity: Dict[str, Any] = {
        "active": False,
        "reasons": [],
        "comfy_queue_depth": 0,
        "agent_gpu_running": 0,
        "agent_gpu_queued": 0,
        "h3_queue_running": 0,
        "h3_queue_pending": 0,
        "warnings": [],
    }
    try:
        from server import PromptServer  # type: ignore

        queue = getattr(PromptServer, "instance", None)
        depth = int(queue.prompt_queue.get_tasks_remaining()) if queue is not None else 0
        activity["comfy_queue_depth"] = max(0, depth)
        if depth > 0:
            activity["reasons"].append("The Builder/ComfyUI queue is not empty.")
    except Exception as exc:  # noqa: BLE001 - queue availability is reported, not fatal
        activity["warnings"].append(f"Builder queue could not be read: {exc}")
    try:
        from ..agent_api.jobs.manager import get_job_manager

        summary = get_job_manager().get_queue_summary()
        running = int(summary.get("gpu_running") or 0)
        queued = int(summary.get("gpu_queued") or 0)
        activity["agent_gpu_running"] = running
        activity["agent_gpu_queued"] = queued
        if running or queued:
            activity["reasons"].append("The Agent API GPU job queue is not empty.")
    except Exception as exc:  # noqa: BLE001
        activity["warnings"].append(f"Agent GPU queue could not be read: {exc}")
    try:
        from ..runner import h3_moe_proxy

        queue = h3_moe_proxy.queue_state()
        running = len(queue.get("queue_running") or [])
        pending = len(queue.get("queue_pending") or [])
        activity["h3_queue_running"] = running
        activity["h3_queue_pending"] = pending
        if running or pending:
            activity["reasons"].append("The isolated H3 queue is not empty.")
    except Exception as exc:  # noqa: BLE001
        activity["warnings"].append(f"Isolated H3 queue could not be read: {exc}")
    activity["active"] = bool(activity["reasons"])
    return activity


def _analysis_id(
    project: str,
    preferences: Dict[str, Any],
    source_hash: str,
    decode: Optional[Dict[str, Any]] = None,
) -> str:
    requested = str(preferences.get("provider_id") or aa.DEFAULT_PROVIDER_ID)
    provider = aa._provider_descriptor(
        requested,
        selected_provider_id=requested,
    )
    return aa.main_analysis_id(source_hash, provider, None, decode)


def _spawn_worker(
    project: str,
    analysis_id: str,
    include_vocal: bool,
    preferences: Dict[str, Any],
    source: Dict[str, Any],
    *,
    run_id: str = "",
) -> Dict[str, Any]:
    run_id = run_id or aa.new_run_id()
    command = [
        sys.executable,
        "-m",
        "builder.audio_affect_worker",
        "--project",
        project,
        "--analysis-id",
        analysis_id,
        "--run-id",
        run_id,
        "--include-vocal",
        "1" if include_vocal else "0",
        "--provider-id",
        str(preferences.get("provider_id") or aa.DEFAULT_PROVIDER_ID),
        "--preferences-revision",
        str(int(preferences.get("preferences_revision") or 0)),
        "--use-affect-in-story-build",
        "1" if preferences.get("use_affect_in_story_build") else "0",
        "--signal-version",
        str(preferences.get("signal_version") or aa.SIGNAL_PROVIDER_VERSION),
    ]
    requested = str(preferences.get("provider_id") or aa.DEFAULT_PROVIDER_ID)
    provider = aa._provider_descriptor(
        requested,
        selected_provider_id=requested,
    )
    process = subprocess.Popen(
        command,
        cwd=ROOT,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    identity = aa.process_identity(process.pid)

    def stop_process() -> None:
        try:
            if identity.get("process_group_id"):
                os.killpg(int(identity["process_group_id"]), signal.SIGTERM)
            else:
                process.terminate()
        except OSError:
            pass

    try:
        record = aa.write_job_record(
            project,
            analysis_id=analysis_id,
            status="running",
            run_id=run_id,
            provider=provider,
            source_hashes={"main_audio_sha256": source["content_sha256"]},
            pid=process.pid,
            process_group_id=identity.get("process_group_id"),
            process_start_time=identity.get("process_start_time"),
            started_at=aa._utc_now(),
            result={"include_vocal": bool(include_vocal), "phase": "starting"},
        )
    except Exception:
        stop_process()
        raise
    if str(record.get("run_id") or "") != run_id:
        # Another run owns the job file (a concurrent analyze won, or an orphaned-but-unverified record
        # was kept). Do not leave a second worker running or claim this run started.
        stop_process()
        raise aa.AudioAffectError(
            "JOB_ACTIVE",
            "An Audio Affect analysis is already running for this project. Wait for it or cancel it.",
            analysis_id=analysis_id,
            run_id=record.get("run_id"),
        )
    return record



def _rewrite_job(project: str, job: Dict[str, Any], *, status: str, error: str) -> Dict[str, Any]:
    return aa.write_job_record(
        project,
        analysis_id=str(job.get("analysis_id") or ""),
        run_id=str(job.get("run_id") or ""),
        status=status,
        provider=job.get("provider") if isinstance(job.get("provider"), dict) else {},
        source_hashes=job.get("source_hashes") if isinstance(job.get("source_hashes"), dict) else {},
        pid=job.get("pid"),
        process_group_id=job.get("process_group_id"),
        process_start_time=job.get("process_start_time"),
        started_at=job.get("started_at"),
        finished_at=aa._utc_now(),
        error=error,
        result=job.get("result") if isinstance(job.get("result"), dict) else {},
    )


def _cancel_process(job: Dict[str, Any]) -> str:
    """Return ``cancelled`` only after verified PID/group/start matching; else ``orphaned``."""
    try:
        pid = int(job.get("pid"))
        group = int(job.get("process_group_id"))
        recorded_start = int(job.get("process_start_time"))
    except (TypeError, ValueError):
        return "orphaned"
    if pid == os.getpid() or group == os.getpgrp():
        return "orphaned"
    actual_start = aa._process_start_time(pid)
    if actual_start is None or actual_start != recorded_start:
        return "orphaned"
    try:
        actual_group = int(os.getpgid(pid))
    except OSError:
        return "orphaned"
    if actual_group != group:
        return "orphaned"
    try:
        os.killpg(group, signal.SIGTERM)
    except (OSError, ProcessLookupError):
        return "orphaned"
    return "cancelled"


# ----------------------------------------------------------------------------------------------------------------------
# Operations (directly testable without an HTTP client)
# ----------------------------------------------------------------------------------------------------------------------

def state_operation(payload: Dict[str, Any]) -> Dict[str, Any]:
    project = _project(payload)
    _validate_project(project)
    # Resolve the saved main audio once with the metadata-cached hash (force=False). The poll never
    # re-hashes the whole file twice; a correctness gate (analyze/apply) forces its own re-hash.
    try:
        source = aa.resolve_source(project, force_hash=False)
    except aa.AudioAffectError as exc:
        source = None
        source_error = exc
    state = aa.current_state(project, source=source)
    if source is None:
        source_info = {"available": False, "code": source_error.code, "error": source_error.message}
    else:
        source_info = {
            "available": True,
            "basename": source["basename"],
            "content_sha256": source["content_sha256"],
            "duration_us": source["duration_us"],
            "sample_rate": source.get("sample_rate"),
            "decode": source.get("audio_input"),
        }
    return {
        "project_folder": project,
        "preferences": state["preferences"],
        "current": state["current"],
        "main_record": state["main_record"],
        "vocal_record": state["vocal_record"],
        "main_error": state["main_error"],
        "vocal_error": state["vocal_error"],
        "source": source_info,
        "source_fresh": state["source_fresh"],
        "source_reanalyze_reason": state["source_reanalyze_reason"],
        "vocal_stem": state["vocal_stem"],
        "vocal_fresh": state["vocal_fresh"],
        "vocal_reanalyze_reason": state["vocal_reanalyze_reason"],
        "vocal_joined": state["vocal_joined"],
        "history": [
            {
                "analysis_id": record.get("analysis_id"),
                "created_at": record.get("created_at"),
                "status": record.get("status"),
                "kind": "vocal" if str(record.get("analysis_id") or "").startswith("vocal_") else "main",
                "main_audio_sha256": (record.get("source") or {}).get("main_audio_sha256"),
            }
            for record in state["history"]
        ],
        "jobs": [_job_summary(job) for job in _read_job_records(project)],
        "providers": _provider_catalog(),
    }


def preferences_operation(payload: Dict[str, Any]) -> Dict[str, Any]:
    project = _project(payload)
    allowed = {"project_folder", "provider_id", "include_vocal", "use_affect_in_story_build",
               "use_vocal_mode_in_story_build"}
    unknown = sorted(set(payload) - allowed)
    if unknown:
        raise aa.AudioAffectError("INVALID_PREFERENCES", f"Unknown preference key(s): {', '.join(unknown)}.")
    updates: Dict[str, Any] = {}
    if "provider_id" in payload:
        provider_id = str(payload.get("provider_id") or "").strip()
        if provider_id not in KNOWN_PROVIDER_IDS:
            raise aa.AudioAffectError(
                "UNSUPPORTED_PROVIDER",
                f"Unknown provider '{provider_id}'. Use one of: {', '.join(sorted(KNOWN_PROVIDER_IDS))}.",
            )
        updates["provider_id"] = provider_id
    if "include_vocal" in payload:
        updates["include_vocal"] = payload.get("include_vocal")
    if "use_affect_in_story_build" in payload:
        updates["use_affect_in_story_build"] = payload.get("use_affect_in_story_build")
    if "use_vocal_mode_in_story_build" in payload:
        updates["use_vocal_mode_in_story_build"] = payload.get("use_vocal_mode_in_story_build")
    preferences = aa.save_preferences(project, updates)
    return {"preferences": preferences, "providers": _provider_catalog()}


def analyze_operation(
    payload: Dict[str, Any],
    *,
    spawner=None,
    queue_check=None,
) -> Dict[str, Any]:
    project = _project(payload)
    _validate_project(project)
    expected = str(payload.get("main_audio_sha256") or payload.get("expected_main_audio_sha256") or "").strip().lower()
    if not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise aa.AudioAffectError(
            "INVALID_REQUEST",
            "main_audio_sha256 is required and must be the current 64-hex main-audio hash.",
        )
    source = aa.resolve_source(project, force_hash=True)
    if source["content_sha256"] != expected:
        raise aa.AudioAffectError(
            "SOURCE_CHANGED",
            "The main audio no longer matches the requested hash. Re-read state and try again.",
            expected=expected,
            actual=source["content_sha256"],
        )
    preferences = aa.load_preferences(project)
    requested_provider = str(payload.get("provider_id") or preferences.get("provider_id") or aa.DEFAULT_PROVIDER_ID)
    if requested_provider not in KNOWN_PROVIDER_IDS:
        raise aa.AudioAffectError(
            "UNSUPPORTED_PROVIDER",
            f"Provider '{requested_provider}' is not registered; use one of: {', '.join(sorted(KNOWN_PROVIDER_IDS))}.",
        )
    if requested_provider != aa.DEFAULT_PROVIDER_ID:
        # A model runs only after its complete dynamic catalog validation. Otherwise report the exact
        # manifest/hash/license/runtime reason; never substitute local-only evidence under a model label.
        entry = provider_registry.catalog_entry(requested_provider)
        if not entry.get("available"):
            reason = str(entry.get("reason") or "").strip()
            if not reason:
                reason = (
                    f"Provider '{requested_provider}' is not runnable. Complete the isolated environment "
                    "setup and enable the provider runner first."
                )
            raise aa.AudioAffectError(
                "PROVIDER_UNAVAILABLE",
                reason,
                provider_id=requested_provider,
                artifacts_valid=bool(entry.get("artifacts_valid")),
                runtime_ready=bool(entry.get("runtime_ready")),
                execution_enabled=bool(entry.get("execution_enabled")),
                provider_code=str(entry.get("code") or ""),
            )
    analysis_preferences = dict(preferences)
    analysis_preferences["provider_id"] = requested_provider
    include_vocal = aa._coerce_bool(payload.get("include_vocal")) if "include_vocal" in payload else bool(preferences.get("include_vocal"))
    queue = (queue_check or _queue_activity)()
    if queue.get("active"):
        reasons = [str(reason) for reason in queue.get("reasons") or [] if str(reason).strip()]
        message = "Audio Affect paused because a render queue is active." + (" " + " ".join(reasons) if reasons else "")
        raise aa.AudioAffectError("QUEUE_BUSY", message, queue=queue)
    active = _active_jobs(project)
    if active:
        raise aa.AudioAffectError(
            "JOB_ACTIVE",
            "An Audio Affect analysis is already running for this project. Wait for it or cancel it.",
            analysis_id=active[0].get("analysis_id"),
            run_id=active[0].get("run_id"),
        )
    analysis_id = _analysis_id(project, analysis_preferences, source["content_sha256"], source.get("audio_input"))
    run_id = aa.new_run_id()
    worker = spawner or _spawn_worker
    try:
        job = worker(project, analysis_id, include_vocal, analysis_preferences, source, run_id=run_id)
    except aa.AudioAffectError:
        raise
    except Exception as exc:  # noqa: BLE001 - route boundary reports a start failure, not a traceback
        raise aa.AudioAffectError("JOB_START_FAILED", f"Could not start the Audio Affect worker: {exc}") from exc
    return {
        "job": _job_summary(job),
        "analysis_id": analysis_id,
        "run_id": str(job.get("run_id") or run_id),
        "include_vocal": include_vocal,
        "source": {
            "basename": source["basename"],
            "content_sha256": source["content_sha256"],
            "duration_us": source["duration_us"],
        },
        "providers": _provider_catalog(),
    }


def scenes_operation(payload: Dict[str, Any]) -> Dict[str, Any]:
    project = _project(payload)
    _validate_project(project)
    preferences = aa.load_preferences(project)
    if not preferences.get("use_affect_in_story_build"):
        return {
            "enabled": False,
            "scenes": [],
            "reason": "Use affect in Story Build is disabled. Raw current/history state remains available at /state.",
        }
    scenes = aa.scenes_from_session(project)
    if not scenes:
        return {
            "enabled": True,
            "scenes": [],
            "reason": "No saved scene segments are available to aggregate.",
        }
    result = aa.build_scene_affect_current(
        project,
        scenes=scenes,
        scene_revision=aa.session_scene_revision(project),
    )
    if not result["available"] or result["record"] is None:
        return {
            "enabled": True,
            "scenes": [],
            "source_fresh": result.get("source_fresh"),
            "vocal_fresh": result.get("vocal_fresh"),
            "vocal_reanalyze_reason": result.get("vocal_reanalyze_reason") or "",
            "reason": result.get("reason") or "No current main analysis is available to aggregate. Raw state remains available at /state.",
        }
    record = result["record"]
    response = {"enabled": True, **record}
    response["source_fresh"] = result.get("source_fresh")
    response["vocal_fresh"] = result.get("vocal_fresh")
    if result.get("vocal_reanalyze_reason"):
        response["reason"] = "The vocal evidence is stale: " + str(result["vocal_reanalyze_reason"]) + " Main evidence is shown without it."
        response["vocal_reanalyze_reason"] = str(result["vocal_reanalyze_reason"])
    try:
        aa.maintenance(project)
    except aa.AudioAffectError:
        pass
    return response


def lyric_alignment_operation(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Read-only approved lyric/affect alignment; never writes a scene view or session."""
    project = _project(payload)
    _validate_project(project)
    result = audio_affect_lyrics.build_lyric_alignment(project)
    result["musical_brief"] = audio_affect_lyrics.build_musical_brief(project, alignment=result)
    return result


def _session_snapshot(project: str) -> Dict[str, Any]:
    """The saved Builder session, read-only. A missing/unreadable file is an empty mapping."""
    data = aa._read_json_file(os.path.join(project, aa.SESSION_NAME), {})
    return data if isinstance(data, dict) else {}


def _story_layer_of(session: Dict[str, Any]) -> Dict[str, Any]:
    layer = session.get("builder_story_layer") or session.get("builderStoryLayer")
    return layer if isinstance(layer, dict) else {}


def suggest_operation(payload: Dict[str, Any], *, runner=None, suggestion_builder=None) -> Dict[str, Any]:
    """One act's optional mood suggestions from observed audio affect. Never writes anything.

    Returns only ``scene_id``, ``affect_suggestion`` and ``affect_analysis_id`` per scene of the act; the client
    merges them into the plan and saves through its own ``saveLayer()`` path. Accepted ``mood``,
    ``mood_source`` and ``mood_locked`` are never read or changed here.

    ``suggestion_builder`` is injectable for tests; the default is ``storyboard.story_plan.build_affect_suggestions``.
    """
    project = _project(payload)
    _validate_project(project)
    preferences = aa.load_preferences(project)
    if not preferences.get("use_affect_in_story_build"):
        raise aa.AudioAffectError(
            "AFFECT_DISABLED",
            "Use affect in Story Build is disabled. Enable it before suggesting moods; analysis is kept.",
        )
    act_id = str(payload.get("act_id") or "").strip()
    if not act_id:
        raise aa.AudioAffectError("INVALID_REQUEST", "act_id is required: suggestions are made one act at a time.")
    session = _session_snapshot(project)
    layer = payload.get("story_layer") if isinstance(payload.get("story_layer"), dict) else _story_layer_of(session)
    scenes = payload.get("scenes") if isinstance(payload.get("scenes"), list) else session.get("segments")
    if not layer:
        raise aa.AudioAffectError("NO_STORY_PLAN", "This project has no story layer to suggest moods for.")
    if not isinstance(scenes, list) or not scenes:
        raise aa.AudioAffectError("NO_STORY_PLAN", "This project has no timeline scenes to suggest moods for.")
    request = {
        **payload,
        "story_layer": layer,
        "scenes": [scene for scene in scenes if isinstance(scene, dict)],
        "reference_builder": payload.get("reference_builder") if isinstance(payload.get("reference_builder"), dict)
        else (session.get("flux_reference_builder") or {}),
        "timeline_markers": payload.get("timeline_markers") if isinstance(payload.get("timeline_markers"), list)
        else (session.get("timeline_markers") or []),
        "project_folder": project,
        "act_id": act_id,
    }
    builder = suggestion_builder
    if builder is None:
        from ..storyboard import story_plan as plan_funcs  # lazy: keep this route module light
        builder = plan_funcs.build_affect_suggestions
    try:
        result = builder(request, runner=runner)
    except ValueError as exc:
        raise aa.AudioAffectError("INVALID_REQUEST", str(exc)) from exc
    return {
        "act_id": act_id,
        "entries": result.get("entries") or [],
        "suggestions": result.get("suggestions") or [],
        "scene_affect": result.get("scene_affect") or {},
        "called": bool(result.get("called")),
        "reason": result.get("reason") or "",
        "runner": result.get("runner") or "",
        "model": result.get("used_model") or "",
        "suggestion_schema": "affect_suggestion_1",
    }


def apply_operation(payload: Dict[str, Any], *, persist=None) -> Dict[str, Any]:
    """Apply accepted affect suggestions to explicit scenes through the server-side story save path.

    Requires the current main-audio hash, ``expected_save_revision`` and explicit ``scene_ids``. Sets
    ``mood`` to ``affect_suggestion`` and ``mood_source`` to ``affect`` while keeping ``affect_analysis_id``.
    Stale sources/revisions, missing/empty suggestions and locked scenes are rejected before any write.
    """
    project = _project(payload)
    _validate_project(project)
    raw_ids = payload.get("scene_ids")
    if not isinstance(raw_ids, list) or not raw_ids:
        raise aa.AudioAffectError(
            "INVALID_REQUEST",
            "scene_ids is required: an apply names the scenes whose suggestions it accepts.",
        )
    scene_ids: List[str] = []
    for item in raw_ids:
        scene_id = str(item or "").strip()
        if not scene_id:
            raise aa.AudioAffectError("INVALID_REQUEST", "scene_ids must contain non-empty scene ids.")
        if scene_id not in scene_ids:
            scene_ids.append(scene_id)
    try:
        expected_revision = int(payload.get("expected_save_revision"))
    except (TypeError, ValueError):
        raise aa.AudioAffectError(
            "INVALID_REQUEST",
            "expected_save_revision is required; re-read the scene plan before applying.",
        )
    expected_hash = str(
        payload.get("main_audio_sha256") or payload.get("expected_main_audio_sha256") or ""
    ).strip().lower()
    if not re.fullmatch(r"[0-9a-f]{64}", expected_hash):
        raise aa.AudioAffectError(
            "INVALID_REQUEST",
            "main_audio_sha256 is required and must be the current 64-hex main-audio hash.",
        )
    writer = persist
    recover = None
    loader = None
    if writer is None:
        # The same server-side path the Agent API uses: recover any pending journal, load the session the same
        # way, then save with both counters and the external-change event.
        from ..agent_api.mutations import _persist_session as writer  # noqa: F811 - default save path
        from ..agent_api.mutations import _load_builder_session as loader
        from ..agent_api.mutations import recover_pending_journal as recover
    # Hash before the lock: a full-file hash is not held across the save, but the value is established
    # before any session read. The lock then re-checks both the revision and (with the metadata cache)
    # the source, so a concurrent save or an audio replacement between the pre-check and the write is
    # caught instead of overwriting a newer snapshot.
    pre_source = aa.resolve_source(project, force_hash=True)
    if pre_source["content_sha256"] != expected_hash:
        raise aa.AudioAffectError(
            "SOURCE_CHANGED",
            "The main audio no longer matches the requested hash. Re-read state and try again.",
            expected=expected_hash,
            actual=pre_source["content_sha256"],
        )
    with BUILDER_SAVE_LOCK:
        if recover is not None:
            recover(project)
        if loader is not None:
            try:
                loaded = loader(project)
            except FileNotFoundError as exc:
                raise aa.AudioAffectError("SESSION_MISSING", "The saved Builder session was not found.") from exc
            session = loaded.get("session") if isinstance(loaded, dict) and isinstance(loaded.get("session"), dict) else {}
        else:
            session = _session_snapshot(project)
        if not session:
            raise aa.AudioAffectError("SESSION_MISSING", "The saved Builder session was not found for this project.")
        current_revision = int(session.get("builder_save_revision") or session.get("revision") or 0)
        if expected_revision != current_revision:
            raise aa.AudioAffectError(
                "STALE_REVISION",
                "The scene plan changed since it was read. Re-read it and try again.",
                expected_revision=expected_revision,
                current_revision=current_revision,
            )
        # Re-check under the lock. The metadata-cached hash avoids a second full-file read in the common
        # case while still detecting a file replaced after the pre-lock hash.
        source = aa.resolve_source(project, force_hash=False)
        if source["content_sha256"] != expected_hash:
            raise aa.AudioAffectError(
                "SOURCE_CHANGED",
                "The main audio changed while the suggestion was applied. Nothing was written; try again.",
                expected=expected_hash,
                actual=source["content_sha256"],
            )
        layer = _story_layer_of(session)
        plan = layer.get("story_scene_plan")
        if not isinstance(plan, list) or not plan:
            raise aa.AudioAffectError("NO_STORY_PLAN", "This project has no story scene plan to apply suggestions to.")
        by_scene = {str(entry.get("scene_id") or ""): entry for entry in plan if isinstance(entry, dict)}
        missing: List[str] = []
        locked: List[str] = []
        applied: List[str] = []
        for scene_id in scene_ids:
            entry = by_scene.get(scene_id)
            if entry is None:
                raise aa.AudioAffectError(
                    "INVALID_REQUEST",
                    f"Scene {scene_id} is not in the story scene plan.",
                )
            if entry.get("mood_locked") is True:
                locked.append(scene_id)
                continue
            suggestion = str(entry.get("affect_suggestion") or "").strip()
            if not suggestion:
                missing.append(scene_id)
                continue
            entry["mood"] = suggestion
            entry["mood_source"] = "affect"
            entry["mood_locked"] = False
            entry["affect_suggestion"] = suggestion
            entry["affect_analysis_id"] = str(entry.get("affect_analysis_id") or "")
            applied.append(scene_id)
        if locked:
            raise aa.AudioAffectError(
                "MOOD_LOCKED",
                "Locked scenes keep their mood. Unlock them before applying a suggestion: " + ", ".join(locked),
                scene_ids=locked,
            )
        if missing:
            raise aa.AudioAffectError(
                "SUGGESTION_MISSING",
                "No affect suggestion exists for: " + ", ".join(missing) + ". Suggest moods first.",
                scene_ids=missing,
            )
        if not applied:
            raise aa.AudioAffectError("SUGGESTION_MISSING", "No scene suggestions were applied.")
        try:
            result = writer(project, session, {"kind": "project"})
        except Exception as exc:  # a save race is reported as a stale revision, not an internal error
            if hasattr(exc, "current_revision"):
                raise aa.AudioAffectError(
                    "STALE_REVISION",
                    "The scene plan changed while the suggestion was applied. Re-read it and try again.",
                    current_revision=getattr(exc, "current_revision", None),
                ) from exc
            raise
    saved = result.get("session") if isinstance(result, dict) and isinstance(result.get("session"), dict) else session
    saved_layer = _story_layer_of(saved)
    return {
        "revision": saved.get("revision", result.get("revision") if isinstance(result, dict) else None),
        "builder_save_revision": saved.get("builder_save_revision"),
        "applied_scene_ids": applied,
        "story_scene_plan": saved_layer.get("story_scene_plan") or plan,
    }


def cancel_operation(payload: Dict[str, Any]) -> Dict[str, Any]:
    project = _project(payload)
    _validate_project(project)
    analysis_id = str(payload.get("analysis_id") or "").strip()
    if not aa._ANALYSIS_ID_RE.match(analysis_id):
        raise aa.AudioAffectError("INVALID_ANALYSIS_ID", "analysis_id is required and must be valid.")
    job = aa.read_job_record(project, analysis_id)
    if job is None:
        raise aa.AudioAffectError("JOB_NOT_FOUND", "No Audio Affect job exists for that analysis id.")
    effective = _effective_job_status(job)
    if effective != "running":
        if effective == "orphaned" and str(job.get("status") or "") == "running":
            message = (
                "The recorded process could not be verified (PID reuse, restart or exit). "
                "It was marked orphaned and was not signalled."
            )
            _rewrite_job(project, job, status="orphaned", error=message)
        return {
            "analysis_id": analysis_id,
            "status": effective,
            "signalled": False,
            "reason": "The job is not running, so nothing was signalled.",
        }
    outcome = _cancel_process(job)
    latest = aa.read_job_record(project, analysis_id) or job
    latest_status = str(latest.get("status") or "")
    if latest_status != "running":
        return {
            "analysis_id": analysis_id,
            "status": _effective_job_status(latest),
            "signalled": False,
            "reason": "The job finished before the cancellation completed; its recorded status was kept.",
        }
    # The worker may have promoted the complete analysis record and then been signalled before it could
    # write its own terminal job record. A promoted record is a finished analysis: report (and record)
    # complete instead of claiming a cancelled run with no record.
    promoted = False
    try:
        promoted = os.path.isfile(aa.analysis_path(project, analysis_id))
    except aa.AudioAffectError:
        promoted = False
    if promoted:
        _rewrite_job(project, job, status="complete", error="")
        return {
            "analysis_id": analysis_id,
            "status": "complete",
            "signalled": outcome == "cancelled",
            "reason": (
                "The analysis record was already promoted before the cancellation was processed, "
                "so the job is complete; the promoted record was kept."
            ),
        }
    if outcome == "cancelled":
        _rewrite_job(project, job, status="cancelled", error="")
        return {
            "analysis_id": analysis_id,
            "status": "cancelled",
            "signalled": True,
            "reason": "The verified analysis process group was signalled to stop.",
        }
    message = (
        "The recorded process could not be verified (PID reuse, restart or exit). "
        "It was marked orphaned and was not signalled."
    )
    _rewrite_job(project, job, status="orphaned", error=message)
    return {
        "analysis_id": analysis_id,
        "status": "orphaned",
        "signalled": False,
        "reason": message,
    }


# ----------------------------------------------------------------------------------------------------------------------
# Registration
# ----------------------------------------------------------------------------------------------------------------------

def register_audio_affect_routes(server_instance) -> None:
    """Register the Audio Affect routes once on the active PromptServer instance."""
    if getattr(server_instance, "_vrgdg_audio_affect_routes_registered", False):
        return
    try:
        setattr(server_instance, "_vrgdg_audio_affect_routes_registered", True)
    except Exception:
        pass

    @server_instance.routes.get(ROUTE_PREFIX + "/state")
    async def vrgdg_audio_affect_state(request: web.Request) -> web.Response:
        return await _handle_get(request, state_operation)

    @server_instance.routes.post(ROUTE_PREFIX + "/preferences")
    async def vrgdg_audio_affect_preferences(request: web.Request) -> web.Response:
        return await _handle_post(request, preferences_operation)

    @server_instance.routes.post(ROUTE_PREFIX + "/analyze")
    async def vrgdg_audio_affect_analyze(request: web.Request) -> web.Response:
        return await _handle_post(request, analyze_operation)

    @server_instance.routes.get(ROUTE_PREFIX + "/scenes")
    async def vrgdg_audio_affect_scenes(request: web.Request) -> web.Response:
        return await _handle_get(request, scenes_operation)

    @server_instance.routes.get(ROUTE_PREFIX + "/lyric_alignment")
    async def vrgdg_audio_affect_lyric_alignment(request: web.Request) -> web.Response:
        return await _handle_get(request, lyric_alignment_operation)

    @server_instance.routes.post(ROUTE_PREFIX + "/suggest")
    async def vrgdg_audio_affect_suggest(request: web.Request) -> web.Response:
        return await _handle_post(request, suggest_operation)

    @server_instance.routes.post(ROUTE_PREFIX + "/apply")
    async def vrgdg_audio_affect_apply(request: web.Request) -> web.Response:
        return await _handle_post(request, apply_operation)

    @server_instance.routes.post(ROUTE_PREFIX + "/cancel")
    async def vrgdg_audio_affect_cancel(request: web.Request) -> web.Response:
        return await _handle_post(request, cancel_operation)
