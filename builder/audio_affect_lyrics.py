"""Read-only alignment of approved lyric cues with current Audio Affect evidence.

The approved Timing Stems ``SourceSnapshot`` is the only lyric-timing authority. This module never writes
SRT, words, sessions, scene views or analysis records. Affect is aggregated in memory over the approved
cue ranges, with explicit unavailable/insufficient states instead of neutral values.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from . import audio_affect as aa
from . import scene_plan_snapshot
from . import scene_plan_store


def _word(word: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "start_us": int(word["start_us"]),
        "end_us": int(word["end_us"]),
        "text": str(word.get("text") or ""),
    }


def _cue(cue: Dict[str, Any]) -> Dict[str, Any]:
    position = int(cue.get("position") or cue.get("index"))
    return {
        "cue_id": str(cue.get("source_cue_id") or f"cue_{position}"),
        "position": position,
        "stem_id": str(cue.get("stem_id") or ""),
        "stem_label": str(cue.get("stem_label") or ""),
        "start_us": int(cue["start_us"]),
        "end_us": int(cue["end_us"]),
        "text": str(cue.get("text") or ""),
        "words_status": str(cue.get("words_status") or ""),
        "words": [_word(word) for word in cue.get("words") or [] if isinstance(word, dict)],
    }


def _cue_range(cue: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "scene_id": cue["cue_id"],
        "start_us": int(cue["start_us"]),
        "end_us": int(cue["end_us"]),
    }


def _evidence(entry: Dict[str, Any]) -> Dict[str, Any]:
    coverage = entry.get("coverage") if isinstance(entry.get("coverage"), dict) else {}
    quality = str(coverage.get("quality") or "insufficient_coverage")
    return {
        "status": quality,
        "observation_text": str(entry.get("observation_text") or ""),
        "context": entry.get("context") if isinstance(entry.get("context"), dict) else {},
        "local_intensity": entry.get("local_intensity") if isinstance(entry.get("local_intensity"), dict) else {},
        "coverage": coverage,
    }


def _empty_evidence(status: str, reason: str) -> Dict[str, Any]:
    return {
        "status": status,
        "observation_text": "",
        "context": {},
        "local_intensity": {},
        "coverage": {"quality": status, "reason": reason},
    }


def _cue_ids_for_scene(cues: List[Dict[str, Any]], scene: Dict[str, Any], *, is_last: bool) -> List[str]:
    start = int(scene["start_us"])
    end = int(scene["end_us"])
    result = []
    for cue in cues:
        midpoint = (int(cue["start_us"]) + int(cue["end_us"])) // 2
        if start <= midpoint < end or (is_last and midpoint == end):
            result.append(cue["cue_id"])
    return result


def _scene_shells(project: str, cues: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    ranges = aa.scenes_from_session(project)
    shells = []
    for index, scene in enumerate(ranges):
        shells.append({
            "scene_id": str(scene["scene_id"]),
            "start_us": int(scene["start_us"]),
            "end_us": int(scene["end_us"]),
            "cue_ids": _cue_ids_for_scene(cues, scene, is_last=index == len(ranges) - 1),
        })
    return ranges, shells


def _base_response(project: str) -> Dict[str, Any]:
    return {
        "approved": False,
        "available": False,
        "reason": "",
        "story_build_enabled": aa.audio_affect_enabled(project),
        "approval": {},
        "audio": {},
        "analysis_id": "",
        "source_fresh": None,
        "vocal_fresh": None,
        "vocal_reanalyze_reason": "",
        "cues": [],
        "scenes": [],
    }


def build_lyric_alignment(project_folder: Any) -> Dict[str, Any]:
    """Return approved cues, per-cue evidence and scene-grouped summaries without writing anything."""
    project = aa.require_session(project_folder)
    response = _base_response(project)
    try:
        snapshot = scene_plan_store.load_planned_source(project, force_audio_hash=False)
    except scene_plan_snapshot.ScenePlanError as exc:
        response["reason"] = str(exc)
        response["approval"] = {"code": exc.code}
        return response

    cues = [_cue(cue) for cue in snapshot.get("cues") or []]
    response["approved"] = True
    response["approval"] = dict(snapshot.get("approval") or {})
    response["audio"] = dict(snapshot.get("audio") or {})
    response["cues"] = cues
    scene_ranges, scene_shells = _scene_shells(project, cues)
    response["scenes"] = scene_shells

    consumption = aa.scene_affect_consumption(project, require_enabled=False)
    response["source_fresh"] = consumption.get("source_fresh")
    response["vocal_fresh"] = consumption.get("vocal_fresh")
    response["vocal_reanalyze_reason"] = str(consumption.get("vocal_reanalyze_reason") or "")
    response["story_build_enabled"] = aa.audio_affect_enabled(project)
    if not consumption.get("available"):
        response["reason"] = str(consumption.get("reason") or "No current fresh analysis is available.")
        status = "stale_source" if consumption.get("source_fresh") is False else "no_analysis"
        for cue in cues:
            cue["evidence"] = _empty_evidence(status, response["reason"])
        return response

    main_record = consumption["main_record"]
    source = main_record.get("source") if isinstance(main_record.get("source"), dict) else {}
    snapshot_audio = snapshot.get("audio") or {}
    if (
        str(snapshot_audio.get("content_sha256") or "") != str(source.get("main_audio_sha256") or "")
        or int(snapshot_audio.get("duration_us") or 0) != int(source.get("main_audio_duration_us") or 0)
    ):
        response["available"] = False
        response["source_fresh"] = False
        response["reason"] = "The approved lyric timing and current affect analysis no longer describe the same audio."
        for cue in cues:
            cue["evidence"] = _empty_evidence("stale_source", response["reason"])
        return response

    cue_record = aa.aggregate_scenes(
        main_record,
        [_cue_range(cue) for cue in cues],
        vocal_record=consumption.get("vocal_record"),
    )
    cue_evidence = {str(entry.get("scene_id") or ""): _evidence(entry) for entry in cue_record.get("scenes") or []}
    for cue in cues:
        cue["evidence"] = cue_evidence.get(cue["cue_id"]) or _empty_evidence(
            "insufficient_coverage", "No measured evidence overlaps this approved cue."
        )

    if scene_ranges:
        scene_record = aa.aggregate_scenes(
            main_record,
            scene_ranges,
            vocal_record=consumption.get("vocal_record"),
        )
        by_id = {str(entry.get("scene_id") or ""): _evidence(entry) for entry in scene_record.get("scenes") or []}
        for shell in scene_shells:
            shell["evidence"] = by_id.get(shell["scene_id"]) or _empty_evidence(
                "insufficient_coverage", "No measured evidence overlaps this scene."
            )

    response["available"] = True
    response["reason"] = ""
    response["analysis_id"] = str(main_record.get("analysis_id") or "")
    return response


# ----------------------------------------------------------------------------------------------------------------------
# Track-level musical brief for Draft Story
# ----------------------------------------------------------------------------------------------------------------------

def build_musical_brief(project_folder: Any, *, alignment: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Build the richer narrative brief lazily so Story Mode imports stay lightweight."""
    from . import audio_affect_brief
    return audio_affect_brief.build_musical_brief(project_folder, alignment=alignment)
