"""Deterministic, substantive musical narrative briefs for Draft Story.

The brief separates measured evidence from creative options. It includes native means/ranges and deltas,
timed peaks/transitions, approved lyric–affect moments and arc rationale without inventing plot, cast,
location or timing decisions. No LLM, SRT, session, scene-view or analysis writes happen here.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from . import audio_affect as aa
from . import audio_affect_lyrics as alignment_helpers
from . import scene_plan_snapshot
from . import scene_plan_store


def _finite(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number == number and abs(number) != float("inf") else None


def _fmt(value: Any, *, signed: bool = False) -> str:
    number = _finite(value)
    if number is None:
        return "not reported"
    return f"{number:+.2f}" if signed else f"{number:.2f}"


def _clock(value_us: Any) -> str:
    value = _finite(value_us)
    if value is None:
        return "unknown time"
    seconds = max(0.0, value / 1_000_000)
    return f"{int(seconds // 60)}:{seconds % 60:04.1f}"


def _coverage(value: Any) -> str:
    number = _finite(value)
    if number is None:
        return "not reported"
    return f"{round(max(0.0, min(1.0, number)) * 100)}%"


def _range(values: Any) -> str:
    if not isinstance(values, (list, tuple)) or len(values) != 2:
        return "not reported"
    return f"{_fmt(values[0])}–{_fmt(values[1])}"


def _third_ranges(duration_us: int) -> List[Dict[str, Any]]:
    first_end = int(duration_us // 3)
    second_end = int((2 * duration_us) // 3)
    return [
        {"scene_id": "opening", "label": "Opening", "start_us": 0, "end_us": first_end},
        {"scene_id": "middle", "label": "Middle", "start_us": first_end, "end_us": second_end},
        {"scene_id": "ending", "label": "Ending", "start_us": second_end, "end_us": int(duration_us)},
    ]


def _section_summary(section: Dict[str, Any]) -> str:
    evidence = section["evidence"]
    context = evidence.get("context") or {}
    local = evidence.get("local_intensity") or {}
    parts = [f"{section['label']} {_clock(section['start_us'])}–{_clock(section['end_us'])}"]
    if context.get("status") == "ok":
        parts.append(
            f"valence {_fmt(context.get('valence_native_mean'))} [{_range(context.get('valence_native_range'))}], "
            f"arousal {_fmt(context.get('arousal_native_mean'))} [{_range(context.get('arousal_native_range'))}]"
        )
        trends = []
        for key, label in (("valence", "V"), ("arousal", "A")):
            trend = str(context.get(f"{key}_trend") or "insufficient_context")
            if trend != "insufficient_context":
                trends.append(f"{label} {trend} ({_fmt(context.get(f'{key}_endpoint_delta'), signed=True)})")
        if trends:
            parts.append("; ".join(trends))
        moods = [str(item.get("label") or "") for item in context.get("mood_top") or [] if item.get("label")]
        if moods:
            parts.append("mood " + "/".join(moods[:2]))
    else:
        parts.append("no modeled VA coverage")
    if local.get("mean") is not None:
        trend = str(local.get("trend") or "insufficient_context").replace("_", " ")
        parts.append(
            f"intensity {_fmt(local.get('first_third_median'))}→{_fmt(local.get('last_third_median'))} "
            f"({trend}; mean {_fmt(local.get('mean'))})"
        )
    else:
        parts.append("insufficient local-intensity evidence")
    return "; ".join(parts) + "."


def _context_points(record: Dict[str, Any]) -> List[Dict[str, Any]]:
    points = []
    for window in record.get("context_windows") or []:
        if not isinstance(window, dict) or int((window.get("coverage") or {}).get("valid_model_frames") or 0) <= 0:
            continue
        context = window.get("context") if isinstance(window.get("context"), dict) else {}
        start = int(window.get("support_start_us", window.get("start_us", 0)) or 0)
        end = int(window.get("support_end_us", window.get("end_us", start)) or start)
        points.append({
            "center": (start + end) // 2,
            "valence": _finite(context.get("valence_native")),
            "arousal": _finite(context.get("arousal_native")),
        })
    return sorted(points, key=lambda item: item["center"])


def _signal_points(record: Dict[str, Any]) -> List[Dict[str, Any]]:
    normalizer = aa._track_normalizer(record.get("signal_windows") or [])
    points = []
    for window in record.get("signal_windows") or []:
        if not isinstance(window, dict) or int((window.get("coverage") or {}).get("valid_signal_frames") or 0) <= 0:
            continue
        local = window.get("local") if isinstance(window.get("local"), dict) else {}
        rms = _finite(local.get("rms"))
        if rms is None:
            continue
        start = int(window.get("start_us") or 0)
        end = int(window.get("end_us") or start)
        points.append({"center": (start + end) // 2, "intensity": float(normalizer(rms))})
    return sorted(points, key=lambda item: item["center"])


def _moment(kind: str, center: int, text: str) -> Dict[str, Any]:
    return {"kind": kind, "start_us": int(center), "text": text}


def _notable_model_moments(record: Dict[str, Any]) -> List[Dict[str, Any]]:
    points = _context_points(record)
    moments = []
    arousal = [point for point in points if point["arousal"] is not None]
    if arousal:
        peak = max(arousal, key=lambda item: (item["arousal"], -item["center"]))
        moments.append(_moment(
            "arousal_peak", peak["center"],
            f"{_clock(peak['center'])} — modeled arousal peaks at {_fmt(peak['arousal'])} on the native 1–9 scale."
        ))
    valence = [point for point in points if point["valence"] is not None]
    largest_shift = None
    for previous, current in zip(valence, valence[1:]):
        delta = current["valence"] - previous["valence"]
        if largest_shift is None or abs(delta) > abs(largest_shift[0]):
            largest_shift = (delta, previous, current)
    if largest_shift and abs(largest_shift[0]) >= 0.5:
        delta, previous, current = largest_shift
        moments.append(_moment(
            "valence_shift", current["center"],
            f"{_clock(current['center'])} — valence moves {_fmt(previous['valence'])}→{_fmt(current['valence'])} "
            f"({_fmt(delta, signed=True)})."
        ))
    return moments


def _notable_signal_moments(record: Dict[str, Any]) -> List[Dict[str, Any]]:
    points = _signal_points(record)
    rise = None
    drop = None
    for previous, current in zip(points, points[1:]):
        delta = current["intensity"] - previous["intensity"]
        if rise is None or delta > rise[0]:
            rise = (delta, previous, current)
        if drop is None or delta < drop[0]:
            drop = (delta, previous, current)
    moments = []
    if rise and rise[0] >= 0.10:
        delta, previous, current = rise
        moments.append(_moment(
            "intensity_rise", current["center"],
            f"{_clock(current['center'])} — local intensity jumps {_fmt(previous['intensity'])}→"
            f"{_fmt(current['intensity'])} ({_fmt(delta, signed=True)})."
        ))
    if drop and drop[0] <= -0.10:
        delta, previous, current = drop
        moments.append(_moment(
            "intensity_drop", current["center"],
            f"{_clock(current['center'])} — local intensity drops {_fmt(previous['intensity'])}→"
            f"{_fmt(current['intensity'])} ({_fmt(delta, signed=True)})."
        ))
    return moments


def _lyric_moments(alignment: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not alignment or not alignment.get("available"):
        return []
    candidates = []
    for cue in alignment.get("cues") or []:
        text = str(cue.get("text") or "").strip()
        if not text:
            continue
        evidence = cue.get("evidence") or {}
        context = evidence.get("context") or {}
        local = evidence.get("local_intensity") or {}
        delta = abs(_finite(local.get("endpoint_delta")) or 0.0)
        arousal = _finite(context.get("arousal_native_mean"))
        salience = delta + (abs(arousal - 5.0) / 4.0 if arousal is not None else 0.0)
        candidates.append((salience, int(cue.get("start_us") or 0), cue, context, local))
    candidates.sort(key=lambda item: (-item[0], item[1]))
    moments = []
    for _score, start, cue, context, local in candidates[:2]:
        pieces = [f"{_clock(start)} “{str(cue.get('text') or '').strip()}”"]
        if context.get("status") == "ok":
            pieces.append(
                f"valence {_fmt(context.get('valence_native_mean'))}, "
                f"arousal {_fmt(context.get('arousal_native_mean'))}"
            )
        if local.get("trend"):
            pieces.append(f"intensity {str(local.get('trend')).replace('_', ' ')}")
        moments.append(_moment("lyric_cue", start, "; ".join(pieces) + "."))
    return moments


def _arc_profile(sections: List[Dict[str, Any]], full_context: Dict[str, Any]) -> Dict[str, str]:
    means = []
    for section in sections:
        value = _finite((section["evidence"].get("local_intensity") or {}).get("mean"))
        means.append(value)
    if any(value is None for value in means):
        return {
            "key": "insufficient",
            "hint": "insufficient local-intensity evidence for a track-level arc",
            "rationale": "At least one section has no normalized intensity mean, so no broad arc is inferred.",
        }
    first, last = means[0], means[-1]
    spread = max(means) - min(means)
    values = "/".join(_fmt(value) for value in means)
    arousal_range = _range(full_context.get("arousal_native_range"))
    if len(means) == 1 or spread < 0.15:
        return {
            "key": "consistent",
            "hint": "a broadly consistent energy level, with small contrasts rather than a large dynamic turn",
            "rationale": f"Section-mean intensity values {values} span {_fmt(spread)}, below 0.15; modeled arousal ranges {arousal_range}.",
        }
    peak_index = means.index(max(means))
    if 0 < peak_index < len(means) - 1 and means[peak_index] > first + 0.15 and means[peak_index] > last + 0.15:
        return {
            "key": "central_peak",
            "hint": "a central lift with quieter space before and after it",
            "rationale": f"Section {peak_index + 1} intensity {_fmt(means[peak_index])} exceeds first {_fmt(first)} and last {_fmt(last)} by at least 0.15.",
        }
    if last > first + 0.15:
        return {
            "key": "rising",
            "hint": "restraint building toward release",
            "rationale": f"Section-mean intensity moves {values}, with final {_fmt(last)} above first {_fmt(first)} by {_fmt(last - first)}.",
        }
    if first > last + 0.15:
        return {
            "key": "falling",
            "hint": "urgency gradually resolving into reflection",
            "rationale": f"Section-mean intensity moves {values}, with first {_fmt(first)} above final {_fmt(last)} by {_fmt(first - last)}.",
        }
    if peak_index < len(means) - 1:
        return {
            "key": "early_lift",
            "hint": "an early lift followed by a gradual release",
            "rationale": f"Section-mean intensity moves {values}; the strongest section precedes the final section, but the first-to-last change is below 0.15.",
        }
    return {
        "key": "late_lift",
        "hint": "a late lift after a restrained opening",
        "rationale": f"Section-mean intensity moves {values}; the final section is strongest, but the first-to-last change is below 0.15.",
    }


def _creative_options(profile: Dict[str, str], moments: List[Dict[str, Any]]) -> List[str]:
    peak = next((item for item in moments if item["kind"] == "arousal_peak"), None)
    peak_time = _clock(peak["start_us"]) if peak else "the main energy peak"
    key = profile["key"]
    if key == "consistent":
        return [
            "Use small shifts in performance and lyric–music contrast rather than a quiet-to-loud turn.",
            "A narrative resolution can happen without requiring a musical drop.",
        ]
    if key == "central_peak":
        return [
            f"Place the main turn near {peak_time}; keep the opening and ending more restrained to make the contrast audible.",
            "Use the quieter outer sections for setup and reflection rather than adding another climax.",
        ]
    if key == "rising":
        return [
            f"Let pressure accumulate toward {peak_time}; avoid spending the biggest narrative turn too early.",
            "Use the final section for release, or deliberately contrast the musical lift with emotional restraint.",
        ]
    if key == "falling":
        return [
            "Open with urgency and let reflection grow as intensity recedes.",
            "Use the quieter ending for resolution rather than introducing another large turn.",
        ]
    if key == "early_lift":
        return [
            "Use the opening lift as the inciting disruption, then let the story absorb its consequences.",
            "Keep the ending comparatively reflective rather than escalating again.",
        ]
    if key == "late_lift":
        return [
            f"Hold the largest turn for {peak_time}; use the restrained opening to establish tension and intent.",
            "Let the final lift provide release without requiring a quiet coda.",
        ]
    return [
        "Keep the arc open and use individual scene observations rather than a track-wide emotional turn.",
        "Treat any contrast as a creative option, not a rule supplied by the model.",
    ]


def _unavailable(project: str, reason: str) -> Dict[str, Any]:
    return {
        "available": False,
        "reason": reason,
        "story_build_enabled": aa.audio_affect_enabled(project),
        "analysis_id": "",
        "brief_text": "",
        "prompt_text": "",
        "track_summary": "",
        "arc_hint": "",
        "arc_rationale": "",
        "creative_implications": [],
        "notable_moments": [],
        "structure": {"source": "unavailable", "reason": reason, "sections": []},
        "mood_top": [],
        "sections": [],
        "track": {},
        "coverage": {},
        "lyric_approval": {},
    }


def build_musical_brief(
    project_folder: Any,
    *,
    alignment: Optional[Dict[str, Any]] = None,
    structure: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build the richer narrative brief without writing anything or calling an LLM."""
    project = aa.require_session(project_folder)
    consumption = aa.scene_affect_consumption(project)
    if not consumption.get("available"):
        return _unavailable(project, str(consumption.get("reason") or "No current fresh affect analysis is available."))
    main_record = consumption["main_record"]
    source = main_record.get("source") if isinstance(main_record.get("source"), dict) else {}
    duration_us = int(source.get("main_audio_duration_us") or 0)
    if duration_us <= 0:
        return _unavailable(project, "The analyzed audio has no measurable duration for a musical brief.")

    full_record = aa.aggregate_scenes(
        main_record,
        [{"scene_id": "track", "start_us": 0, "end_us": duration_us}],
        vocal_record=consumption.get("vocal_record"),
    )
    full_entry = (full_record.get("scenes") or [{}])[0]
    full_evidence = alignment_helpers._evidence(full_entry)
    full_context = full_evidence.get("context") or {}
    full_local = full_evidence.get("local_intensity") or {}
    coverage = full_evidence.get("coverage") or {}

    structure_source = str((structure or {}).get("source") or "fallback_time_thirds")
    structure_reason = str((structure or {}).get("reason") or "")
    if structure and structure.get("sections"):
        ranges = [
            {
                "scene_id": f"structure_{index + 1}",
                "label": str(section.get("label") or f"Section {index + 1}"),
                "start_us": int(section["start_us"]),
                "end_us": int(section["end_us"]),
                "rationale": str(section.get("rationale") or ""),
            }
            for index, section in enumerate(structure["sections"])
        ]
    else:
        ranges = _third_ranges(duration_us)
        structure_source = "fallback_time_thirds"
    third_record = aa.aggregate_scenes(main_record, ranges, vocal_record=consumption.get("vocal_record"))
    third_entries = {str(entry.get("scene_id") or ""): entry for entry in third_record.get("scenes") or []}
    sections = []
    for scene in ranges:
        entry = third_entries.get(scene["scene_id"])
        if entry is None:
            continue
        section = {
            "label": scene["label"],
            "start_us": int(scene["start_us"]),
            "end_us": int(scene["end_us"]),
            "rationale": str(scene.get("rationale") or ""),
            "evidence": alignment_helpers._evidence(entry),
        }
        section["summary"] = _section_summary(section)
        sections.append(section)
    if not sections:
        return _unavailable(project, "The track could not be divided into musical sections.")

    track_parts = [
        f"valence {_fmt(full_context.get('valence_native_mean'))} [{_range(full_context.get('valence_native_range'))}]",
        f"arousal {_fmt(full_context.get('arousal_native_mean'))} [{_range(full_context.get('arousal_native_range'))}]",
    ]
    if full_local.get("mean") is not None:
        track_parts.append(
            f"intensity {_fmt(full_local.get('first_third_median'))}→{_fmt(full_local.get('last_third_median'))} "
            f"({str(full_local.get('trend') or 'insufficient_context').replace('_', ' ')}; mean {_fmt(full_local.get('mean'))})"
        )
    mood_top = full_context.get("mood_top") or []
    if mood_top:
        track_parts.append(
            "mood themes " + ", ".join(
                f"{item.get('label')} ({_fmt(item.get('score'))})" for item in mood_top
            )
        )
    track_summary = "; ".join(track_parts) + "."
    moments = _notable_model_moments(main_record) + _notable_signal_moments(main_record)
    moments += _lyric_moments(alignment)
    moments.sort(key=lambda item: (item["start_us"], item["kind"]))
    profile = _arc_profile(sections, full_context)
    implications = _creative_options(profile, moments)

    lines = ["Track overview", track_summary]
    lines.extend(section["summary"] for section in sections)
    if moments:
        lines.append("Notable moments")
        lines.extend(f"• {moment['text']}" for moment in moments)
    lines.append(f"Arc reading: {profile['hint']}. {profile['rationale']}")
    lines.append("Creative options (not rules)")
    lines.extend(f"• {item}" for item in implications)
    lines.append(
        f"Model estimates only · context coverage {_coverage(coverage.get('context_ratio'))}, "
        f"signal coverage {_coverage(coverage.get('signal_ratio'))}."
    )
    brief_text = "\n\n".join(lines)
    prompt_text = (
        brief_text
        + "\n\nUse this evidence only for tone and pacing. The user's premise, cast, locations, lyrics and "
        "direction outrank it. Do not turn it into plot, location, cast, performer or timing decisions."
    )

    lyric_approval = dict((alignment or {}).get("approval") or {})
    if alignment is None:
        try:
            snapshot = scene_plan_store.load_planned_source(project, force_audio_hash=False)
            lyric_approval = {
                "approved": True,
                "revision": str((snapshot.get("approval") or {}).get("revision") or ""),
                "cue_count": len(snapshot.get("cues") or []),
            }
        except scene_plan_snapshot.ScenePlanError as exc:
            lyric_approval = {"approved": False, "code": exc.code}
    return {
        "available": True,
        "reason": "",
        "story_build_enabled": True,
        "analysis_id": str(main_record.get("analysis_id") or ""),
        "brief_text": brief_text,
        "prompt_text": prompt_text,
        "track_summary": track_summary,
        "arc_hint": profile["hint"],
        "arc_rationale": profile["rationale"],
        "creative_implications": implications,
        "notable_moments": moments,
        "structure": {
            "source": structure_source,
            "reason": structure_reason,
            "sections": ranges,
        },
        "mood_top": mood_top,
        "sections": sections,
        "track": {"context": full_context, "local_intensity": full_local},
        "coverage": coverage,
        "lyric_approval": lyric_approval,
        "source_fresh": consumption.get("source_fresh"),
        "vocal_fresh": consumption.get("vocal_fresh"),
        "vocal_reanalyze_reason": str(consumption.get("vocal_reanalyze_reason") or ""),
    }
