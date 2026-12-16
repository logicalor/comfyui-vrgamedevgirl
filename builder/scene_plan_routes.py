"""HTTP routes for the LLM SRT Scene Planner under the existing Timing Stems namespace.

All work is offloaded with ``asyncio.to_thread``. The routes are preview/transaction entry points:
planning only stores a server-side plan, alternatives only replace a plan revision, and apply returns
compiled scene objects plus a one-time token for the existing client save boundary. No route mutates
the approved SRT/words/stems, session, scene SRT, prompts, media or main audio.
"""

import asyncio
from bisect import bisect_left
import copy
import os
import time
from typing import Any, Dict, Iterable, List, Optional

from aiohttp import web

try:
    from ..core.atomic_write import atomic_write_bytes
except ImportError:  # imported as a top-level package by unit tests
    from core.atomic_write import atomic_write_bytes

from . import scene_plan_compiler as compiler
from . import scene_plan_llm as planner_llm
from . import scene_plan_snapshot as contracts
from . import scene_plan_store as store
from . import timing_stems
from .save_lock import BUILDER_SAVE_LOCK

ROUTE_PREFIX = "/vrgdg/music_builder/timing_stems/planner"
ROUTES = ("/state", "/plan", "/alternatives", "/alternative", "/apply_preview", "/apply", "/apply_commit")

_HTTP_STATUS = {
    "NO_APPROVAL": 400,
    "APPROVAL_STALE": 409,
    "APPROVAL_SNAPSHOT_MISSING": 409,
    "WORDS_CHANGED": 409,
    "AUDIO_MISSING": 400,
    "AUDIO_DURATION_UNKNOWN": 400,
    "SOURCE_CHANGED": 409,
    "SOURCE_CHANGED_DURING_PLANNING": 409,
    "CUE_OVERLAP": 400,
    "CUE_BEYOND_AUDIO": 400,
    "WORDS_INCONSISTENT": 400,
    "UNSUPPORTED_SPLIT": 400,
    "CONTEXT_OVERFLOW": 400,
    "LLM_FAILED": 502,
    "LLM_INVALID": 400,
    "COMPILE_INVALID": 400,
    "EMPTY_INTERIOR_SCENE": 400,
    "HARD_MAX_EXCEEDED": 400,
    "SCENE_TOO_SHORT": 400,
    "PLAN_NOT_FOUND": 404,
    "PLAN_HASH_MISMATCH": 409,
    "PLAN_STALE": 409,
    "SESSION_NOT_SAVED": 409,
    "PLANNING_IN_PROGRESS": 409,
    "APPLY_CONFIRMATION_REQUIRED": 400,
    "APPLY_TOKEN_INVALID": 409,
    "COMMIT_FAILED": 500,
    "WORD_BEYOND_AUDIO": 400,
    "INVALID_REQUEST": 400,
}


# ----------------------------------------------------------------------------------------------------------------------
# Route-facing helpers (patchable in tests)
# ----------------------------------------------------------------------------------------------------------------------

def _project(payload: Dict[str, Any]) -> str:
    return timing_stems._project_folder(payload.get("project_folder"))


def _session(project: str) -> Dict[str, Any]:
    return store.read_builder_session(project)


def _require_saved_revision(payload: Dict[str, Any], session: Dict[str, Any]) -> int:
    if "expected_save_revision" not in payload:
        raise contracts.ScenePlanError(
            "SESSION_NOT_SAVED",
            "Save the project, then plan again.",
            current_revision=store.session_save_revision(session),
        )
    try:
        expected = int(payload.get("expected_save_revision"))
    except (TypeError, ValueError):
        raise contracts.ScenePlanError("SESSION_NOT_SAVED", "expected_save_revision is not an integer.")
    current = store.session_save_revision(session)
    if expected != current:
        raise contracts.ScenePlanError(
            "SESSION_NOT_SAVED",
            "Save the project, then plan again.",
            current_revision=current,
            expected_revision=expected,
        )
    return current


def _settings(session: Dict[str, Any]) -> Dict[str, int]:
    return compiler.normalize_scene_settings(store.session_timing_settings(session))


def _payload_guidance(payload: Dict[str, Any]) -> Optional[str]:
    """Current guidance when supplied; None means use the stored plan's guidance."""
    return str(payload.get("guidance") or "") if "guidance" in payload else None


def _payload_use_beats(payload: Dict[str, Any]) -> Optional[bool]:
    return bool(payload.get("use_beats")) if "use_beats" in payload else None


def _load_beats(
    project: str,
    *,
    use_beats: bool,
    audio_sha256: Optional[str] = None,
    duration_us: Optional[int] = None,
    analyze: bool = True,
) -> Dict[str, Any]:
    return store.load_planning_beats(
        project,
        use_beats=use_beats,
        audio_sha256=audio_sha256,
        duration_us=duration_us,
        analyze=analyze,
    )


def _build_runner_payload(project: str) -> Dict[str, Any]:
    """Resolve the user's already-selected Builder LLM Runner from the saved session."""
    from ..agent_api.llm_runtime import llm_payload_from_session, prepare_llm_payload

    session = _session(project)
    return prepare_llm_payload(llm_payload_from_session(session))


def _request_plan(runner_payload: Dict[str, Any], prompt: Dict[str, Any], required: int, catalog: Dict[str, Any]) -> Dict[str, Any]:
    return planner_llm.request_plan(
        runner_payload,
        prompt,
        required,
        catalog=catalog,
        json_schema=planner_llm.RESPONSE_SCHEMA,
    )


def _short(value: Any) -> str:
    text = str(value or "")
    return text[:12] if text else ""


def _compiled_scene_objects(plan: Dict[str, Any]) -> List[Dict[str, Any]]:
    scenes = []
    for scene in (plan.get("compiled") or {}).get("scenes") or []:
        cue_map = copy.deepcopy(scene.get("lyric_cue_map") or [])
        instrumental = not cue_map
        entry = {
            "id": scene.get("scene_id"),
            "start": round(int(scene.get("start_us") or 0) / 1_000_000, 6),
            "end": round(int(scene.get("end_us") or 0) / 1_000_000, 6),
            "label": scene.get("label") or f"Scene {scene.get('ordinal') or 1}",
            "notes": "",
            "lyric_text": scene.get("lyric_text") or "",
            "lyric_performance_mode": "cue_map",
            "lyric_shot_word_timing_enabled": False,
            "lyric_cue_map": cue_map,
            "lyric_no_lip_sync": instrumental,
            "lyric_instrumental": instrumental,
            "lyric_singers": [],
            "source": "scene_plan",
            "scene_plan": {
                "schema_version": 1,
                "plan_id": plan.get("plan_id"),
                "plan_revision": plan.get("revision"),
                "plan_hash": (plan.get("hashes") or {}).get("plan_hash"),
                "source_snapshot_hash": (plan.get("hashes") or {}).get("source_snapshot_hash"),
                "scene_kind": str(scene.get("scene_kind") or "lyric"),
                "source_fragments": copy.deepcopy(scene.get("source_fragments") or []),
                "duration_notices": copy.deepcopy(scene.get("notices") or []),
                "beat_alignment": copy.deepcopy(scene.get("beat_alignment") or {}),
            },
        }
        if instrumental:
            entry["performance_mode"] = "no_lip_sync"
        scenes.append(entry)
    return scenes


_CONTENT_KEYS = (
    "image_path", "image_data", "video_path", "video_source_path", "video_history",
    "i2v_prompt", "t2v_prompt", "video_prompt", "image_prompt", "minimax_h3_prompt",
    "custom_audio_path", "reference_image_path", "reference_image_paths", "refmod", "refmods",
    "first_last_frame_end_image_path", "first_last_frame_end_image_data", "minimax_h3_video_references",
)


def _scene_is_populated(scene: Dict[str, Any]) -> bool:
    for key in _CONTENT_KEYS:
        value = scene.get(key)
        if isinstance(value, str) and value.strip():
            return True
        if isinstance(value, (list, dict)) and value:
            return True
    return False


def _replacement_summary(plan: Dict[str, Any], session: Dict[str, Any]) -> Dict[str, Any]:
    segments = [item for item in (session.get("segments") if isinstance(session.get("segments"), list) else []) if isinstance(item, dict)]
    overlays = [item for item in (session.get("overlay_segments") if isinstance(session.get("overlay_segments"), list) else []) if isinstance(item, dict)]
    populated = [item for item in segments if _scene_is_populated(item)]
    videos = [item for item in segments if timing_stems._scene_has_video(item)]
    drafts = [item for item in segments if timing_stems._scene_has_active_draft(item)]
    retained = [item for item in segments if _scene_is_populated(item)]
    replacement_count = len((plan.get("compiled") or {}).get("scenes") or [])
    return {
        "existing_scene_count": len(segments),
        "replacement_scene_count": replacement_count,
        "populated_scene_count": len(populated),
        "populated_scene_ids": [item.get("id") for item in populated],
        "rendered_video_count": len(videos),
        "rendered_video_ids": [item.get("id") for item in videos],
        "active_draft_count": len(drafts),
        "active_draft_ids": [item.get("id") for item in drafts],
        "overlay_count": len(overlays),
        "overlay_ids": [item.get("id") for item in overlays],
        "removed_from_timeline_count": len(segments),
        "retained_on_disk_scene_count": len(retained),
        "retained_on_disk_scene_ids": [item.get("id") for item in retained],
        "requires_confirmation": bool(segments),
        "requires_acknowledge_replace": bool(segments),
        "requires_overlay_acknowledgement": bool(overlays),
        "summary": (
            f"Replace {len(segments)} existing base scene(s) with {replacement_count} compiled scene(s); "
            f"{len(populated)} populated scene record(s) are removed from the timeline. "
            f"{len(overlays)} overlay clip(s) are cleared from the base timeline. "
            "Rendered media, prompts and scene audio files stay on disk."
        ),
    }


def _approval_summary(approval: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "exists": True,
        "status": approval.get("status"),
        "stale": bool(approval.get("stale")),
        "stale_reason": str(approval.get("stale_reason") or ""),
        "approval_revision": str(approval.get("approval_revision") or ""),
        "srt_hash": str(approval.get("srt_hash") or ""),
        "cue_count": approval.get("cue_count"),
        "approved_at_ms": approval.get("approved_at_ms"),
        "has_word_snapshot": bool(approval.get("word_snapshot_path") and approval.get("word_snapshot_sha256")),
        "word_snapshot_sha256": str(approval.get("word_snapshot_sha256") or ""),
    }


def _blocking_from_error(exc: contracts.ScenePlanError) -> Dict[str, Any]:
    return {"code": exc.code, "error": str(exc), "details": dict(exc.details)}


# ----------------------------------------------------------------------------------------------------------------------
# Operations
# ----------------------------------------------------------------------------------------------------------------------

def state_operation(payload: Dict[str, Any]) -> Dict[str, Any]:
    project = _project(payload)
    session = _session(project)
    try:
        settings = _settings(session)
        settings_error = None
    except contracts.ScenePlanError as exc:
        settings = None
        settings_error = _blocking_from_error(exc)

    manifest = timing_stems.load_manifest(project)
    approval_raw = manifest.get("approval") if isinstance(manifest.get("approval"), dict) else None
    approval = _approval_summary(approval_raw) if approval_raw else {"exists": False}

    source = None
    blocking = None
    try:
        source = store.load_planned_source(project)
    except contracts.ScenePlanError as exc:
        blocking = _blocking_from_error(exc)

    plan = None
    plan_error = None
    try:
        plan = store.current_plan(project)
    except contracts.ScenePlanError as exc:
        plan_error = _blocking_from_error(exc)

    if "use_beats" in payload:
        use_beats = bool(payload.get("use_beats"))
    elif plan is not None:
        use_beats = bool((plan.get("planning_input") or {}).get("use_beats"))
    else:
        use_beats = True

    audio_identity = (source.get("audio") if isinstance(source, dict) else None) or {}
    try:
        beats = _load_beats(
            project,
            use_beats=use_beats,
            audio_sha256=str(audio_identity.get("content_sha256") or "") or None,
            duration_us=int(audio_identity.get("duration_us") or 0) or None,
            analyze=False,
        )
    except contracts.ScenePlanError as exc:
        beats = {
            "use_beats": use_beats,
            "beat_status": "unavailable",
            "beats_us": [],
            "warning": str(exc),
            "audio_sha256": None,
            "duration_us": None,
        }

    plan_summary = None
    if plan:
        plan_summary = {
            "plan_id": plan.get("plan_id"),
            "revision": plan.get("revision"),
            "plan_hash": (plan.get("hashes") or {}).get("plan_hash"),
            "status": plan.get("status") or "fresh",
            "scene_count": len((plan.get("compiled") or {}).get("scenes") or []),
            "created_at_ms": (plan.get("generation") or {}).get("created_at_ms"),
        }
        if source is not None:
            try:
                plan_summary["freshness"] = store.evaluate_freshness(
                    project,
                    plan,
                    guidance=_payload_guidance(payload),
                    use_beats=use_beats,
                )
            except contracts.ScenePlanError as exc:
                plan_summary["freshness"] = {"status": "stale", "hard_changes": [_blocking_from_error(exc)], "soft_changes": []}
        else:
            plan_summary["freshness"] = {"status": "stale", "hard_changes": [blocking] if blocking else [], "soft_changes": []}

    try:
        index = store.load_plan_index(project)
        plan_index = {
            "revision": index["revision"],
            "plan_count": len(index["plans"]),
            "current_plan_id": index["current_plan_id"],
        }
    except contracts.ScenePlanError as exc:
        plan_index = {"error": _blocking_from_error(exc)}

    return {
        "project_folder": project,
        "approval": approval,
        "snapshot_ready": source is not None,
        "source_snapshot_hash": contracts.source_snapshot_hash(source) if source is not None else None,
        # Auto-time can request the same fully validated, approval-bound words without a second
        # timing store. The ordinary planner poll stays small and never includes word payloads.
        **({"source": source} if payload.get("include_source") and source is not None else {}),
        "settings": settings,
        "settings_error": settings_error,
        "audio": {
            "duration_us": audio_identity.get("duration_us"),
            "content_sha256": audio_identity.get("content_sha256"),
            "sample_rate": audio_identity.get("sample_rate"),
        } if audio_identity else None,
        "beats": {
            "use_beats": bool(beats.get("use_beats")),
            "beat_status": beats.get("beat_status"),
            "beat_count": len(beats.get("beats_us") or []),
            "warning": str(beats.get("warning") or ""),
            "cached": bool(beats.get("cached")),
            "audio_sha256": beats.get("audio_sha256"),
            "duration_us": beats.get("duration_us"),
        },
        "current_plan": plan_summary,
        "plan_error": plan_error,
        "plan_index": plan_index,
        "blocking_reason": blocking,
        "planner_ready": source is not None,
    }


def _whole_cue_choices(source, catalog):
    """Restrict the LLM choices without changing the reproducible compiler catalog."""
    cues = source.get("cues") or []
    choices = [cut for cut in catalog["cuts"] if not any(
        cue["start_us"] < cut["time_us"] < cue["end_us"] for cue in cues)]
    edges = [0, *(c["time_us"] for c in choices), catalog["duration_us"]]
    longest = max(b - a for a, b in zip(edges, edges[1:]))
    if longest > catalog["settings"]["hard_max_us"]:
        raise contracts.ScenePlanError("COMPILE_INVALID",
            f"Keeping SRT cues whole requires a maximum scene duration of at least {longest / 1e6:.3f}s.")
    return {**catalog, "cuts": choices, "whole_cues": True}


def _fewest_whole_scenes(catalog):
    """With a soft minimum, the furthest reachable edge leaves the shortest suffix."""
    limit = catalog["settings"]["hard_max_us"]
    end = catalog["duration_us"]
    position = index = 0
    chosen = []
    cuts = catalog["cuts"]
    while end - position > limit:
        best = None
        while index < len(cuts) and cuts[index]["time_us"] <= position + limit:
            cut = cuts[index]
            index += 1
            if min(cut["time_us"] - position, end - cut["time_us"]) >= compiler.MIN_SCENE_PRESENTATION_US:
                best = cut
        if best is None:
            raise contracts.ScenePlanError("COMPILE_INVALID", "No whole-cue grouping fits this maximum.")
        position = best["time_us"]
        chosen.append(best["cut_id"])
    return {"cut_ids": chosen}


def _paced_scenes(catalog, target):
    """Pick the legal boundary nearest each target, folding a short tail into the last scene."""
    end = catalog["duration_us"]
    if type(target) is not int or not 100_000 <= target <= end:
        raise contracts.ScenePlanError("COMPILE_INVALID", "Choose a preferred length within the track.")
    minimum = compiler.MIN_SCENE_PRESENTATION_US
    cuts = [c for c in catalog["cuts"] if end - c["time_us"] >= minimum]
    times = [c["time_us"] for c in cuts]
    position = 0
    selected = []
    while end - position > target * 1.5:
        first = bisect_left(times, position + minimum)
        if first == len(times):
            break
        desired = position + target
        right = bisect_left(times, desired, lo=first)
        nearest = min(range(max(first, right - 1), min(len(times), right + 1)),
                      key=lambda i: abs(times[i] - desired))
        position = times[nearest]
        selected.append(cuts[nearest]["cut_id"])
    return {"cut_ids": selected}


def plan_operation(payload: Dict[str, Any]) -> Dict[str, Any]:
    project = _project(payload)
    with store.planning_guard(project):
        session = _session(project)
        expected_revision = _require_saved_revision(payload, session)
        narrative = payload.get("narrative_scenes") is True
        guidance = str(payload.get("guidance") or "")
        use_beats = bool(payload.get("use_beats", True))
        source = store.load_planned_source(project)
        settings = compiler.narrative_settings(source) if narrative else _settings(session)
        source_hash = contracts.source_snapshot_hash(source)
        audio = source.get("audio") if isinstance(source.get("audio"), dict) else {}
        beats = _load_beats(
            project,
            use_beats=use_beats,
            audio_sha256=str(audio.get("content_sha256") or "") or None,
            duration_us=int(audio.get("duration_us") or 0) or None,
            analyze=True,
        )
        catalog = compiler.build_legal_catalog(source, settings, beats.get("beats_us") or [], use_beats=use_beats)
        notes = store.session_timeline_markers(session)
        choices = _whole_cue_choices(source, catalog) if narrative or payload.get("whole_cues") is True else catalog
        if narrative:
            choices["narrative_scenes"] = True
        prompt = planner_llm.build_planner_prompt(
            source,
            choices,
            guidance=guidance,
            timeline_notes=notes,
            beat_metadata=beats,
        )
        context = store.build_session_context(guidance, session)
        started = time.time()
        prompt_json_tokens = prompt.get("response_json_tokens")
        exact_json_tokens = int(prompt["required_output_tokens"] if prompt_json_tokens is None else prompt_json_tokens)
        paced = narrative and "pacing_target_us" in payload
        if paced or (not narrative and choices.get("whole_cues") and payload.get("fewest_scenes") is True):
            selection = _paced_scenes(choices, payload["pacing_target_us"]) if paced else _fewest_whole_scenes(choices)
            response = {"selection": selection, "runner": {"runner": "whole_cue_grouping"},
                        "response_sha256": contracts.sha256_canonical(selection)}
            exact_json_tokens = 0
        else:
            response = _request_plan(_build_runner_payload(project), prompt, exact_json_tokens, choices)
        elapsed_ms = max(0, int((time.time() - started) * 1000))
        selection = compiler.validate_selection(response["selection"], choices)
        runner_info = response.get("runner") if isinstance(response.get("runner"), dict) else {}
        measurement = response.get("measurement") if isinstance(response.get("measurement"), dict) else {}
        measured_json_tokens = measurement.get("response_json_tokens")
        measured_total_tokens = measurement.get("required_output_tokens")
        response_json_tokens = exact_json_tokens if measured_json_tokens is None else int(measured_json_tokens)
        reasoning_reserve_tokens = int(measurement.get("reasoning_reserve_tokens") or 0)
        total_output_tokens = response_json_tokens if measured_total_tokens is None else int(measured_total_tokens)

        with timing_stems._project_lock(project):
            current_session = _session(project)
            current_settings = settings if narrative else _settings(current_session)
            if current_settings != settings:
                raise contracts.ScenePlanError(
                    "SOURCE_CHANGED_DURING_PLANNING",
                    "The saved duration settings changed while the plan was being generated; nothing was stored.",
                    field="settings",
                )
            try:
                current_source = store.load_planned_source(project)
            except contracts.ScenePlanError as exc:
                raise contracts.ScenePlanError(
                    "SOURCE_CHANGED_DURING_PLANNING",
                    "The approved source changed while the plan was being generated; nothing was stored.",
                    field="source",
                    reason=exc.code,
                ) from exc
            if contracts.source_snapshot_hash(current_source) != source_hash:
                raise contracts.ScenePlanError(
                    "SOURCE_CHANGED_DURING_PLANNING",
                    "The approved source changed while the plan was being generated; nothing was stored.",
                    field="source_snapshot_hash",
                )
            current_audio = current_source.get("audio") if isinstance(current_source.get("audio"), dict) else {}
            current_beats = _load_beats(
                project,
                use_beats=use_beats,
                audio_sha256=str(current_audio.get("content_sha256") or "") or None,
                duration_us=int(current_audio.get("duration_us") or 0) or None,
                analyze=False,
            ) if use_beats else {"beats_us": []}
            if use_beats and current_beats.get("beat_status") not in ("cached", "used"):
                if compiler.beats_sha256(beats.get("beats_us") or []) != compiler.beats_sha256([]):
                    raise contracts.ScenePlanError(
                        "SOURCE_CHANGED_DURING_PLANNING",
                        "The beat analysis for the main audio changed while the plan was being generated; nothing was stored.",
                        field="beats",
                    )
                current_beats = {"beats_us": []}
            if compiler.beats_sha256(current_beats.get("beats_us") or []) != compiler.beats_sha256(beats.get("beats_us") or []):
                raise contracts.ScenePlanError(
                    "SOURCE_CHANGED_DURING_PLANNING",
                    "The beat input changed while the plan was being generated; nothing was stored.",
                    field="beats",
                )
            current_catalog = compiler.build_legal_catalog(
                current_source,
                current_settings,
                current_beats.get("beats_us") or [],
                use_beats=use_beats,
            )
            if current_catalog.get("catalog_hash") != catalog.get("catalog_hash"):
                raise contracts.ScenePlanError(
                    "SOURCE_CHANGED_DURING_PLANNING",
                    "The legal-cut catalog changed while the plan was being generated; nothing was stored.",
                    field="catalog_hash",
                )
            identity = store.next_plan_identity(project)
            generation = {
                "runner": runner_info.get("runner") or "",
                "used_model": runner_info.get("used_model") or "",
                "created_at_ms": identity["created_at_ms"],
                "duration_ms": elapsed_ms,
                "prompt_sha256": prompt["prompt_sha256"],
                "response_sha256": response.get("response_sha256") or "",
                "use_beats": use_beats,
                "beat_status": beats.get("beat_status") or "",
                "beat_warning": beats.get("warning") or "",
                # Generation metadata: the exact cut-ID JSON budget, the own_server reasoning
                # reserve and the total that preflight measured and sent as max_tokens.
                "response_json_tokens": response_json_tokens,
                "reasoning_reserve_tokens": reasoning_reserve_tokens,
                "required_output_tokens": total_output_tokens,
            }
            if narrative:
                generation["narrative_scenes"] = True
            plan = compiler.compile_plan(
                current_source,
                current_settings,
                current_beats.get("beats_us") or [],
                selection,
                compiler_version=compiler.COMPILER_VERSION,
                catalog=current_catalog,
                plan_id=identity["plan_id"],
                revision=identity["revision"],
                generation=generation,
                context=context,
            )
            stored = store.store_plan(project, plan, created_at_ms=identity["created_at_ms"])
        return {
            "project_folder": project,
            "plan": plan,
            "plan_id": plan["plan_id"],
            "revision": plan["revision"],
            "plan_hash": plan["hashes"]["plan_hash"],
            "source_snapshot_hash": plan["hashes"]["source_snapshot_hash"],
            "planning_input_hash": plan["hashes"]["planning_input_hash"],
            "catalog_hash": current_catalog["catalog_hash"],
            "scene_count": len(plan["compiled"]["scenes"]),
            "warnings": plan["compiled"].get("warnings") or [],
            "response_json_tokens": response_json_tokens,
            "reasoning_reserve_tokens": reasoning_reserve_tokens,
            "required_output_tokens": total_output_tokens,
            "prompt_sha256": prompt["prompt_sha256"],
            "response_sha256": response.get("response_sha256"),
            "measurement": response.get("measurement"),
            "beat": {
                "status": beats.get("beat_status"),
                "warning": beats.get("warning") or "",
                "count": len(beats.get("beats_us") or []),
                "use_beats": use_beats,
            },
            "expected_save_revision": expected_revision,
            "stored_revision": stored["revision"],
        }


def _fresh_plan_and_catalog(
    project: str,
    plan_id: Any,
    *,
    guidance: Optional[str] = None,
    use_beats: Optional[bool] = None,
) -> tuple:
    plan = store.load_plan(project, plan_id)
    if str(plan.get("status") or "fresh") == "stale":
        raise contracts.ScenePlanError("PLAN_STALE", "The stored plan is marked stale.", plan_id=plan.get("plan_id"))
    store.assert_plan_applyable(
        project,
        plan,
        guidance=guidance,
        use_beats=use_beats,
        force_audio_hash=True,
    )
    rebuilt = store.load_and_rebuild_catalog(
        project,
        plan,
        analyze_beats=False,
        guidance=guidance,
        force_audio_hash=True,
    )
    return plan, rebuilt


def alternatives_operation(payload: Dict[str, Any]) -> Dict[str, Any]:
    project = _project(payload)
    plan, rebuilt = _fresh_plan_and_catalog(project, payload.get("plan_id"))
    planning_input = plan.get("planning_input") if isinstance(plan.get("planning_input"), dict) else {}
    result = compiler.list_alternatives(
        rebuilt["source_snapshot"],
        planning_input.get("settings"),
        rebuilt["beats_us"],
        plan.get("selection"),
        payload.get("boundary_index"),
        catalog=rebuilt["catalog"],
    )
    result.update({
        "plan_id": plan.get("plan_id"),
        "revision": plan.get("revision"),
        "plan_hash": (plan.get("hashes") or {}).get("plan_hash"),
        "source_snapshot_hash": (plan.get("hashes") or {}).get("source_snapshot_hash"),
        "planning_input_hash": (plan.get("hashes") or {}).get("planning_input_hash"),
        "catalog_hash": rebuilt["catalog"].get("catalog_hash"),
    })
    return result


def alternative_operation(payload: Dict[str, Any]) -> Dict[str, Any]:
    project = _project(payload)
    plan, rebuilt = _fresh_plan_and_catalog(project, payload.get("plan_id"))
    planning_input = plan.get("planning_input") if isinstance(plan.get("planning_input"), dict) else {}
    identity = store.next_plan_identity(project)
    generation = copy.deepcopy(plan.get("generation") or {})
    generation["alternative_of"] = plan.get("plan_id")
    new_plan = compiler.compile_with_alternative(
        rebuilt["source_snapshot"],
        planning_input.get("settings"),
        rebuilt["beats_us"],
        plan.get("selection"),
        payload.get("boundary_index"),
        payload.get("cut_id"),
        compiler_version=compiler.COMPILER_VERSION,
        catalog=rebuilt["catalog"],
        plan_id=identity["plan_id"],
        revision=identity["revision"],
        generation=generation,
        context=plan.get("context"),
    )
    stored = store.store_plan(project, new_plan, created_at_ms=identity["created_at_ms"])
    return {
        "project_folder": project,
        "plan": new_plan,
        "plan_id": new_plan["plan_id"],
        "revision": new_plan["revision"],
        "plan_hash": new_plan["hashes"]["plan_hash"],
        "previous_plan_id": plan.get("plan_id"),
        "previous_plan_hash": (plan.get("hashes") or {}).get("plan_hash"),
        "changed": new_plan["hashes"]["plan_hash"] != (plan.get("hashes") or {}).get("plan_hash"),
        "scene_count": len(new_plan["compiled"]["scenes"]),
        "catalog_hash": rebuilt["catalog"].get("catalog_hash"),
        "stored_revision": stored["revision"],
    }


def apply_preview_operation(payload: Dict[str, Any]) -> Dict[str, Any]:
    project = _project(payload)
    session = _session(project)
    expected_revision = _require_saved_revision(payload, session)
    plan, rebuilt = _fresh_plan_and_catalog(
        project,
        payload.get("plan_id"),
        guidance=_payload_guidance(payload),
        use_beats=_payload_use_beats(payload),
    )
    replacement = _replacement_summary(plan, session)
    return {
        "project_folder": project,
        "plan_id": plan.get("plan_id"),
        "revision": plan.get("revision"),
        "plan_hash": (plan.get("hashes") or {}).get("plan_hash"),
        "source_snapshot_hash": (plan.get("hashes") or {}).get("source_snapshot_hash"),
        "planning_input_hash": (plan.get("hashes") or {}).get("planning_input_hash"),
        "catalog_hash": rebuilt["catalog"].get("catalog_hash"),
        "scene_count": len((plan.get("compiled") or {}).get("scenes") or []),
        "replacement": replacement,
        "confirmation": {
            "required": bool(replacement["requires_confirmation"]),
            "confirm": True,
            "acknowledge_replace": bool(replacement["requires_acknowledge_replace"]),
            "acknowledge_overlays": bool(replacement["requires_overlay_acknowledgement"]),
        },
        "warnings": (plan.get("compiled") or {}).get("warnings") or [],
        "expected_save_revision": expected_revision,
    }


def apply_operation(payload: Dict[str, Any]) -> Dict[str, Any]:
    project = _project(payload)
    session = _session(project)
    expected_revision = _require_saved_revision(payload, session)
    for field in ("plan_hash", "source_snapshot_hash", "planning_input_hash"):
        if not str(payload.get(field) or "").strip():
            raise contracts.ScenePlanError("PLAN_STALE", f"Apply requires {field}.", field=field)
    plan, rebuilt = _fresh_plan_and_catalog(
        project,
        payload.get("plan_id"),
        guidance=_payload_guidance(payload),
        use_beats=_payload_use_beats(payload),
    )
    hashes = plan.get("hashes") if isinstance(plan.get("hashes"), dict) else {}
    for field in ("plan_hash", "source_snapshot_hash", "planning_input_hash"):
        if str(payload.get(field)) != str(hashes.get(field)):
            code = "PLAN_HASH_MISMATCH" if field == "plan_hash" else "PLAN_STALE"
            raise contracts.ScenePlanError(
                code,
                f"The apply {field.replace('_', ' ')} no longer matches the stored plan.",
                field=field,
            )
    summary = _replacement_summary(plan, session)
    token = store.create_apply_token(
        project,
        plan,
        base_save_revision=expected_revision,
        expected_save_revision=expected_revision,
        expected_source_snapshot_hash=payload.get("source_snapshot_hash"),
        expected_planning_input_hash=payload.get("planning_input_hash"),
        confirm=payload.get("confirm") is True,
        acknowledge_replace=payload.get("acknowledge_replace") is True,
        acknowledge_overlays=payload.get("acknowledge_overlays") is True,
        guidance=_payload_guidance(payload),
        use_beats=_payload_use_beats(payload),
        beats_us=rebuilt["beats_us"],
    )
    scenes = _compiled_scene_objects(plan)
    return {
        "project_folder": project,
        "plan_id": plan.get("plan_id"),
        "revision": plan.get("revision"),
        "plan_hash": hashes.get("plan_hash"),
        "source_snapshot_hash": hashes.get("source_snapshot_hash"),
        "planning_input_hash": hashes.get("planning_input_hash"),
        "catalog_hash": rebuilt["catalog"].get("catalog_hash"),
        "scene_count": len(scenes),
        "scenes": scenes,
        "apply_token": token["apply_token"],
        "scene_fingerprint": token["scene_fingerprint"],
        "expires_at_ms": token["expires_at_ms"],
        "base_save_revision": token["base_save_revision"],
        "replacement": summary,
        "overlays_to_clear": summary["overlay_count"],
        "warnings": (plan.get("compiled") or {}).get("warnings") or [],
        "expected_save_revision": expected_revision,
    }


# ----------------------------------------------------------------------------------------------------------------------
# Authoritative compiled-scene SRT commit
# ----------------------------------------------------------------------------------------------------------------------

def _scene_srt_text(scenes: List[Dict[str, Any]]) -> str:
    """One SRT block per compiled scene, using the scene's lyric text, not a narrative label.

    Times are exact microseconds from the plan rounded to the SRT millisecond presentation. A blank lyric
    becomes ``[instrumental]`` so every scene still has a block. Blank interior lines are dropped so one
    scene cannot accidentally split into two SRT blocks.
    """
    lines: List[str] = []
    for index, scene in enumerate(scenes, start=1):
        start_us = int(scene.get("start_us") or 0)
        end_us = int(scene.get("end_us") or 0)
        text_lines = [line for line in str(scene.get("lyric_text") or "").splitlines() if line.strip()]
        text = "\n".join(text_lines) or "[instrumental]"
        lines.extend([
            str(index),
            f"{contracts.us_to_srt_time(start_us)} --> {contracts.us_to_srt_time(end_us)}",
            text,
            "",
        ])
    if not lines:
        raise contracts.ScenePlanError("COMMIT_FAILED", "The compiled plan produced no scene SRT blocks.")
    return "\n".join(lines).strip() + "\n"


def _write_scene_srt(project: str, srt_text: str) -> Dict[str, Any]:
    """Write the compiled scene SRT through the Builder's existing atomic SRT writer."""
    from .audio import _save_project_srt

    return _save_project_srt({"project_folder": project, "srt_text": srt_text})


def _scene_srt_path(project: str) -> str:
    from .audio import _srt_path

    return _srt_path(project)


def _restore_scene_srt(path: str, previous: Optional[bytes]) -> str:
    """Restore the scene SRT byte-for-byte, or remove it when it did not exist before. Returns an error."""
    try:
        if previous is None:
            if os.path.isfile(path):
                os.unlink(path)
        else:
            atomic_write_bytes(path, previous)
        return ""
    except OSError as exc:
        print(f"[VRGDG Scene Planner] scene SRT rollback failed: {type(exc).__name__}: {exc}")
        return f"{type(exc).__name__}: {exc}"


def _rollback_json(path: str, previous: Optional[bytes]) -> str:
    try:
        if previous is None:
            if os.path.isfile(path):
                os.unlink(path)
        else:
            atomic_write_bytes(path, previous)
        return ""
    except OSError as exc:
        return f"{type(exc).__name__}: {exc}"


def _apply_commit_locked(project: str, payload: Dict[str, Any], *, nonce: str, plan_hash: str, expected_revision: int) -> Dict[str, Any]:
    # The lock is held before this function runs. Re-read the session here, not before the lock, so the
    # token is validated against exactly the session bytes this commit will act on.
    session = store.read_builder_session(project)
    token_entry = store.load_apply_token(project, nonce)
    payload_plan_id = str(payload.get("plan_id") or "")
    if payload_plan_id and payload_plan_id != token_entry["plan_id"]:
        raise contracts.ScenePlanError("APPLY_TOKEN_INVALID", "The apply token belongs to a different plan.", field="plan_id")
    plan = store.load_plan(project, token_entry["plan_id"])
    store.validate_apply_token(
        project,
        nonce,
        plan_hash=plan_hash,
        expected_scene_count=payload.get("scene_count"),
        expected_save_revision=expected_revision,
        session=session,
    )
    if str(plan.get("status") or "fresh") != "fresh":
        raise contracts.ScenePlanError(
            "APPLY_TOKEN_INVALID",
            "The plan is not fresh; it was already applied or marked stale.",
            plan_id=plan.get("plan_id"),
            status=str(plan.get("status") or ""),
        )
    # The token only proves the saved session still matches the stored plan. Rebuild the source,
    # catalog, beats and compiler output with an uncached audio hash before writing.
    store.assert_plan_applyable(
        project,
        plan,
        guidance=_payload_guidance(payload),
        use_beats=_payload_use_beats(payload),
        force_audio_hash=True,
    )

    scenes = (plan.get("compiled") or {}).get("scenes") or []
    if not scenes:
        raise contracts.ScenePlanError("COMMIT_FAILED", "The stored plan has no compiled scenes to commit.")
    overlays = session.get("overlay_segments") if isinstance(session.get("overlay_segments"), list) else []
    if overlays and token_entry.get("acknowledge_overlays") is not True:
        raise contracts.ScenePlanError(
            "APPLY_CONFIRMATION_REQUIRED",
            "Replacing the base timeline clears overlay clips and requires acknowledge_overlays: true.",
            required=["acknowledge_overlays"],
        )
    reviewed_overlay_fingerprint = str(token_entry.get("overlay_fingerprint") or "")
    current_overlay_fingerprint = store.overlay_fingerprint(session)
    cleared_overlay_fingerprint = store.cleared_overlay_fingerprint()
    if (
        current_overlay_fingerprint != reviewed_overlay_fingerprint
        and current_overlay_fingerprint != cleared_overlay_fingerprint
    ):
        raise contracts.ScenePlanError(
            "APPLY_TOKEN_INVALID",
            "The saved overlay state changed after the reviewed apply preview. Run preview and apply again.",
            field="overlay_fingerprint",
            expected=reviewed_overlay_fingerprint,
            actual=current_overlay_fingerprint,
        )
    # The full reviewed state, or the expected fully cleared state produced by the client, is accepted.
    # Any other clip/track/layer state is unreviewed content and is rejected before any write.
    srt_text = _scene_srt_text(scenes)
    srt_path = _scene_srt_path(project)
    previous_srt: Optional[bytes] = None
    if os.path.isfile(srt_path):
        try:
            with open(srt_path, "rb") as handle:
                previous_srt = handle.read()
        except OSError as exc:
            raise contracts.ScenePlanError("COMMIT_FAILED", f"The current scene SRT cannot be read: {exc}") from exc

    session_path = store.session_path(project)
    previous_session: Optional[bytes] = None
    session_exists = os.path.isfile(session_path)
    if session_exists:
        try:
            with open(session_path, "rb") as handle:
                previous_session = handle.read()
        except OSError as exc:
            raise contracts.ScenePlanError("COMMIT_FAILED", f"The saved session cannot be read: {exc}") from exc

    previous_status = str(plan.get("status") or "fresh")
    overlays_cleared = 0
    session_changed = False
    applied_marked = False
    try:
        saved = _write_scene_srt(project, srt_text)
        written_segments = saved.get("segments") if isinstance(saved.get("segments"), list) else []
        if len(written_segments) != len(scenes):
            raise contracts.ScenePlanError(
                "COMMIT_FAILED",
                "The compiled scene SRT did not parse back into one block per scene.",
                expected_scene_count=len(scenes),
                actual_scene_count=len(written_segments),
            )

        # Overlay replacement is part of the plan, not a silent side effect. The client must have
        # acknowledged it when overlays existed at apply time; the saved session is cleared here too so
        # a client that did not clear them cannot leave old overlays attached to the new base timeline.
        if overlays:
            cleaned = dict(session)
            cleaned["overlay_segments"] = []
            # Overlay layers/tracks are only meaningful with clips; clear their saved state too so a
            # reload cannot resurrect detached clip state. These match the client's normalized
            # empty overlay state (track disabled, layer track disabled, no layers).
            cleaned["overlay_track"] = {"enabled": False}
            cleaned["overlay_layer_track"] = {"enabled": False}
            cleaned["overlay_layers"] = []
            timing_stems._atomic_write_json(session_path, cleaned)
            session_changed = True
            overlays_cleared = len(overlays)

        applied_at_ms = int(time.time() * 1000)
        store.mark_plan_status(
            project,
            plan["plan_id"],
            "applied",
            applied_at_ms=applied_at_ms,
            applied_session_revision=int(expected_revision),
        )
        applied_marked = True
        consumed = store.consume_apply_token(
            project,
            nonce,
            plan_hash=plan_hash,
            expected_save_revision=expected_revision,
            session=session,
            expected_scene_count=len(scenes),
        )
    except Exception as exc:
        rollback_errors: List[str] = []
        srt_error = _restore_scene_srt(srt_path, previous_srt)
        if srt_error:
            rollback_errors.append(f"scene SRT: {srt_error}")
        if session_changed:
            session_error = _rollback_json(session_path, previous_session if session_exists else None)
            if session_error:
                rollback_errors.append(f"session overlays: {session_error}")
        if applied_marked:
            try:
                store.mark_plan_status(project, plan["plan_id"], previous_status)
            except Exception as status_exc:
                rollback_errors.append(f"plan status: {status_exc}")
        if rollback_errors:
            raise contracts.ScenePlanError(
                "COMMIT_FAILED",
                "The apply failed and rollback was incomplete: " + "; ".join(rollback_errors),
                reason=str(exc),
            ) from exc
        raise

    warnings = list((plan.get("compiled") or {}).get("warnings") or [])
    if overlays_cleared:
        warnings.append(f"{overlays_cleared} overlay clip(s) were cleared from the replaced base timeline.")
    return {
        "project_folder": project,
        "applied": True,
        "plan_id": plan.get("plan_id"),
        "plan_hash": (plan.get("hashes") or {}).get("plan_hash"),
        "scene_count": len(scenes),
        "scene_ids": [scene.get("scene_id") for scene in scenes],
        "srt_path": str(saved.get("srt_path") or srt_path),
        "session_revision": int(consumed.get("session_revision") or expected_revision),
        "applied_revision": int(consumed.get("session_revision") or expected_revision),
        "scene_fingerprint": consumed.get("scene_fingerprint"),
        "applied_at_ms": applied_at_ms,
        "overlays_cleared": overlays_cleared,
        "warnings": warnings,
        "token_consumed": True,
    }


def apply_commit_operation(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Write the compiled scene SRT only after the client session commit, then consume the token.

    The whole read/validate/write/status/consume transaction is single-flight per project and takes the
    shared Builder save lock, so a normal session save cannot interleave and roll back a successful
    commit. The token, plan hash, current session fingerprint, catalog and compiler output are all
    revalidated with an uncached audio hash. The one authoritative write is the compiled scene SRT;
    overlay clearing and the plan status are rolled back with it on any later failure.
    """
    project = _project(payload)
    nonce = str(payload.get("apply_token") or "").strip()
    if not nonce:
        raise contracts.ScenePlanError("APPLY_TOKEN_INVALID", "Apply commit requires apply_token.", field="apply_token")
    if "expected_save_revision" not in payload:
        raise contracts.ScenePlanError("SESSION_NOT_SAVED", "Apply commit requires expected_save_revision.")
    try:
        expected_revision = int(payload.get("expected_save_revision"))
    except (TypeError, ValueError):
        raise contracts.ScenePlanError("SESSION_NOT_SAVED", "expected_save_revision is not an integer.")
    plan_hash = str(payload.get("plan_hash") or "").strip()
    if not plan_hash:
        raise contracts.ScenePlanError("APPLY_TOKEN_INVALID", "Apply commit requires plan_hash.", field="plan_hash")
    with BUILDER_SAVE_LOCK:
        with timing_stems._project_lock(project):
            return _apply_commit_locked(
                project,
                payload,
                nonce=nonce,
                plan_hash=plan_hash,
                expected_revision=expected_revision,
            )


# ----------------------------------------------------------------------------------------------------------------------
# Error envelopes and route registration
# ----------------------------------------------------------------------------------------------------------------------

def _error_response(exc: BaseException, payload: Any) -> web.Response:
    if isinstance(exc, contracts.ScenePlanError):
        message = planner_llm._safe_message(exc, payload)
        body = {
            "ok": False,
            "error": message,
            "code": exc.code,
            "details": dict(exc.details),
        }
        return web.json_response(body, status=_HTTP_STATUS.get(exc.code, 400))
    if isinstance(exc, (ValueError, TypeError, KeyError)):
        return web.json_response({
            "ok": False,
            "error": "Invalid planner request.",
            "code": "INVALID_REQUEST",
            "details": {},
        }, status=400)
    print(f"[VRGDG Scene Planner] unexpected route failure: {type(exc).__name__}: {planner_llm._safe_message(exc, payload)}")
    return web.json_response({
        "ok": False,
        "error": "Unexpected planner failure.",
        "code": "INTERNAL_ERROR",
        "details": {},
    }, status=500)


async def _handle(request: web.Request, operation) -> web.Response:
    payload: Any = {}
    try:
        payload = await request.json()
        if not isinstance(payload, dict):
            raise contracts.ScenePlanError("INVALID_REQUEST", "The planner request must be a JSON object.")
        result = await asyncio.to_thread(operation, payload)
    except Exception as exc:
        return _error_response(exc, payload)
    return web.json_response({"ok": True, **(result or {})})


def register_scene_plan_routes(server_instance) -> None:
    """Register the planner routes once on the active PromptServer instance."""
    if getattr(server_instance, "_vrgdg_scene_plan_routes_registered", False):
        return
    try:
        setattr(server_instance, "_vrgdg_scene_plan_routes_registered", True)
    except Exception:
        pass

    @server_instance.routes.post(ROUTE_PREFIX + "/state")
    async def vrgdg_scene_planner_state(request: web.Request) -> web.Response:
        return await _handle(request, state_operation)

    @server_instance.routes.post(ROUTE_PREFIX + "/plan")
    async def vrgdg_scene_planner_plan(request: web.Request) -> web.Response:
        return await _handle(request, plan_operation)

    @server_instance.routes.post(ROUTE_PREFIX + "/alternatives")
    async def vrgdg_scene_planner_alternatives(request: web.Request) -> web.Response:
        return await _handle(request, alternatives_operation)

    @server_instance.routes.post(ROUTE_PREFIX + "/alternative")
    async def vrgdg_scene_planner_alternative(request: web.Request) -> web.Response:
        return await _handle(request, alternative_operation)

    @server_instance.routes.post(ROUTE_PREFIX + "/apply_preview")
    async def vrgdg_scene_planner_apply_preview(request: web.Request) -> web.Response:
        return await _handle(request, apply_preview_operation)

    @server_instance.routes.post(ROUTE_PREFIX + "/apply")
    async def vrgdg_scene_planner_apply(request: web.Request) -> web.Response:
        return await _handle(request, apply_operation)

    @server_instance.routes.post(ROUTE_PREFIX + "/apply_commit")
    async def vrgdg_scene_planner_apply_commit(request: web.Request) -> web.Response:
        return await _handle(request, apply_commit_operation)
