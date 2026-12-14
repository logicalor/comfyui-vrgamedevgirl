"""LLM-inferred song structure constrained to the existing scene timeline.

The model may label and explain musical form, but it cannot move boundaries or alter approved SRT/scene
ranges. Invalid or unavailable inference falls back to deterministic time thirds in the brief builder.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from ..builder import audio_affect as aa
from ..llm.output_checks import _extract_json_object_from_text
from ..llm.prompts.song_structure import SONG_STRUCTURE_SCHEMA, song_structure_instruction
from .scene_helpers import _clean_scene_text


def _run(payload, instruction, *, label="Story Mode Song Structure"):
    from ..llm.builder_runner import _run_builder_text_llm

    return _run_builder_text_llm(
        payload,
        instruction,
        temperature=0.2,
        top_p=0.9,
        max_new_tokens=1800,
        label=label,
        preserve_paragraphs=True,
        json_schema=SONG_STRUCTURE_SCHEMA,
    )


def _seconds(scene, *keys):
    for key in keys:
        try:
            return float(scene.get(key))
        except (TypeError, ValueError):
            continue
    return 0.0


def _scene_id(scene, index):
    return str(scene.get("id") or f"scene_{index + 1}")


def _timeline_evidence(project, scenes):
    ranges = [
        {
            "scene_id": _scene_id(scene, index),
            "start": _seconds(scene, "timeline_start", "start"),
            "end": _seconds(scene, "timeline_end", "end"),
        }
        for index, scene in enumerate(scenes)
    ]
    evidence = aa.scene_affect_evidence(project, ranges) if project else {}
    lines = []
    for index, (scene, scene_range) in enumerate(zip(scenes, ranges)):
        scene_id = scene_range["scene_id"]
        lyric = _clean_scene_text(scene.get("lyrics") or scene.get("lyric_text") or "[instrumental]", 600)
        section = _clean_scene_text(scene.get("lyric_section") or "", 100)
        line = f"Scene {index + 1} ({scene_range['start']:.1f}-{scene_range['end']:.1f}s"
        if section:
            line += f", {section}"
        line += f"): {lyric}"
        item = evidence.get(scene_id) or {}
        observation = str(item.get("observation_text") or "").strip()
        if observation:
            line += "\n" + observation
            context = item.get("context") or {}
            local = item.get("local_intensity") or {}
            line += (
                f"\nVA means: valence {context.get('valence_native_mean')}, arousal {context.get('arousal_native_mean')}; "
                f"intensity {local.get('mean')} ({local.get('trend')})."
            )
        else:
            line += "\nNo current affect evidence for this scene."
        lines.append(line)
    return "\n\n".join(lines)


def _partition(reply, scenes):
    raw_sections = reply.get("sections") if isinstance(reply, dict) else None
    if not isinstance(raw_sections, list) or not raw_sections or len(raw_sections) > 6:
        raise ValueError("The structure must contain 1-6 sections.")
    count = len(scenes)
    result = []
    expected_first = 1
    for item in raw_sections:
        if not isinstance(item, dict):
            raise ValueError("Every inferred section must be an object.")
        first = item.get("first_scene")
        last = item.get("last_scene")
        if isinstance(first, bool) or isinstance(last, bool) or not isinstance(first, int) or not isinstance(last, int):
            raise ValueError("Section scene numbers must be integers.")
        if first != expected_first or last < first or last > count:
            raise ValueError("Sections must be contiguous and cover the full timeline in order.")
        label = _clean_scene_text(item.get("label") or "", 80)
        rationale = _clean_scene_text(item.get("rationale") or "", 600)
        if not label or not rationale:
            raise ValueError("Every inferred section needs a label and rationale.")
        first_scene = scenes[first - 1]
        last_scene = scenes[last - 1]
        result.append({
            "label": label,
            "rationale": rationale,
            "first_scene": first,
            "last_scene": last,
            "start_us": int(round(_seconds(first_scene, "timeline_start", "start") * 1_000_000)),
            "end_us": int(round(_seconds(last_scene, "timeline_end", "end") * 1_000_000)),
        })
        expected_first = last + 1
    if expected_first != count + 1:
        raise ValueError("The inferred sections do not cover the final scene.")
    if any(section["end_us"] <= section["start_us"] for section in result):
        raise ValueError("Every inferred section needs a positive duration.")
    for previous, current in zip(result, result[1:]):
        if current["start_us"] != previous["end_us"]:
            raise ValueError("The inferred section boundaries are not contiguous.")
    return result


def infer_song_structure(payload, scenes, song_map_text, *, lyric_guidance, runner=None):
    """Infer 1-6 contiguous sections, or return an explicit fallback reason without raising."""
    if not scenes:
        return {"source": "fallback_time_thirds", "reason": "No timeline scenes were supplied.", "sections": []}
    project = str(payload.get("project_folder") or payload.get("projectFolder") or "").strip()
    instruction = song_structure_instruction(
        song_map_text=song_map_text,
        timeline_evidence=_timeline_evidence(project, scenes),
        lyric_guidance=lyric_guidance,
    )
    try:
        call = runner or _run
        raw, run_info = call(payload, instruction, label="Story Mode Song Structure")
        reply = _extract_json_object_from_text(raw) if isinstance(raw, str) else raw
        sections = _partition(reply, scenes)
        return {
            "source": "llm_inferred",
            "reason": "",
            "sections": sections,
            "used_model": str((run_info or {}).get("used_model") or ""),
        }
    except Exception as error:  # structure is optional enrichment; the ordinary brief remains available
        return {
            "source": "fallback_time_thirds",
            "reason": f"Song-structure inference was unavailable or invalid: {error}",
            "sections": [],
        }
