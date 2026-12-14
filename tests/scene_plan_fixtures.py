"""Synthetic fixtures for the LLM SRT Scene Planner compiler tests.

No project files, audio decode, LLM or browser. Cues are given in seconds; the helper converts them to
the canonical SourceSnapshot through the real Epic 1 builders so word statuses and ids are realistic.
"""

import copy
import json
import os
import sys
import wave
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from builder import scene_plan_compiler as compiler  # noqa: E402
from builder import scene_plan_snapshot as contracts  # noqa: E402
from builder import scene_plan_store as store  # noqa: E402
from builder import timing_stems  # noqa: E402


def word(start: float, end: float, text: str) -> Dict[str, Any]:
    return {"start": start, "end": end, "text": text}


def cue(
    start: float,
    end: float,
    text: str,
    words: Optional[Iterable[Dict[str, Any]]] = None,
    stem: str = "lead",
) -> Dict[str, Any]:
    return {
        "start": start,
        "end": end,
        "text": text,
        "stem_id": stem,
        "words": list(words or []),
    }


def make_source_snapshot(
    cues: List[Dict[str, Any]],
    duration_seconds: Any = None,
    duration_us: Optional[int] = None,
) -> Dict[str, Any]:
    stem_words: Dict[str, List[Dict[str, Any]]] = {}
    approval_cues: List[Dict[str, Any]] = []
    for item in cues:
        stem_id = str(item.get("stem_id") or "lead")
        stem_words.setdefault(stem_id, []).extend(item.get("words") or [])
        approval_cues.append({
            "start": item["start"],
            "end": item["end"],
            "text": item["text"],
            "stem_id": stem_id,
        })
    word_snapshot = contracts.build_approved_word_snapshot(
        approval_cues,
        {
            stem_id: {
                "words": words,
                "words_path_basename": f"{stem_id}.words.json",
                "words_file_sha256": "w" * 64,
            }
            for stem_id, words in stem_words.items()
        },
        "s" * 64,
        1760000000000,
    )
    stem_sources = [
        {
            "stem_id": stem_id,
            "label": stem_id.title(),
            "role": "lead_vocal",
            "audio_source_hash": "a" * 64,
            "words_file_sha256": "w" * 64,
            "cue_ids": [
                contracts.source_cue_id(position)
                for position, cue_item in enumerate(approval_cues)
                if cue_item["stem_id"] == stem_id
            ],
        }
        for stem_id in sorted(stem_words)
    ]
    revision = contracts.compute_approval_revision(
        srt_hash="s" * 64,
        cue_count=len(approval_cues),
        default_stem_id=stem_sources[0]["stem_id"] if stem_sources else "lead",
        line_sources={str(index): item["stem_id"] for index, item in enumerate(approval_cues)},
        approved_at_ms=1760000000000,
        stem_sources=stem_sources,
        word_snapshot_sha256=contracts.approved_word_snapshot_sha256(word_snapshot),
    )
    approval = {
        "approval_revision": revision,
        "approved_at_ms": 1760000000000,
        "srt_hash": "s" * 64,
        "cue_count": len(approval_cues),
        "default_stem_id": stem_sources[0]["stem_id"] if stem_sources else "lead",
        "line_sources": {str(index): item["stem_id"] for index, item in enumerate(approval_cues)},
        "stem_sources": stem_sources,
        "word_snapshot_sha256": contracts.approved_word_snapshot_sha256(word_snapshot),
    }
    if duration_us is None:
        duration_us = contracts.seconds_to_us(duration_seconds if duration_seconds is not None else cues[-1]["end"])
    audio = {
        "content_sha256": "c" * 64,
        "duration_us": int(duration_us),
        "sample_rate": 44100,
    }
    return contracts.build_source_snapshot(approval, word_snapshot, audio)


def settings(min_seconds: float = 1.0, target_seconds: float = 8.0, variance_seconds: float = 2.0) -> Dict[str, Any]:
    return {
        "minSeconds": min_seconds,
        "targetSeconds": target_seconds,
        "varianceSeconds": variance_seconds,
    }


def selection(cut_ids: List[str]) -> Dict[str, Any]:
    return {"cut_ids": list(cut_ids)}


def cut_id_at_seconds(catalog: Dict[str, Any], seconds: Any) -> str:
    wanted = contracts.seconds_to_us(seconds)
    for cut in catalog["cuts"]:
        if int(cut["time_us"]) == wanted:
            return str(cut["cut_id"])
    raise AssertionError(f"No legal cut at {seconds}s; available times: {[cut['time_us'] for cut in catalog['cuts']][:40]}")


def cut_ids_at_seconds(catalog: Dict[str, Any], seconds: Iterable[Any]) -> List[str]:
    return [cut_id_at_seconds(catalog, value) for value in seconds]


def compile_fixture(
    cues: List[Dict[str, Any]],
    cut_seconds: Iterable[Any] = (),
    duration_seconds: Any = None,
    duration_us: Optional[int] = None,
    scene_settings: Optional[Dict[str, Any]] = None,
    beats: Any = None,
    use_beats: Optional[bool] = None,
    plan_id: Any = None,
    catalog: Optional[Dict[str, Any]] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    snapshot = make_source_snapshot(cues, duration_seconds, duration_us)
    catalog_data = catalog or compiler.build_legal_catalog(snapshot, scene_settings, beats, use_beats)
    selected = cut_ids_at_seconds(catalog_data, cut_seconds)
    return compiler.compile_plan(
        snapshot,
        scene_settings,
        beats,
        selection(selected),
        plan_id=plan_id,
        catalog=catalog_data,
        **kwargs,
    )


def basic_song() -> List[Dict[str, Any]]:
    """Four cues with a lead-in, small gaps and a lead-out (20 s)."""
    return [
        cue(1.0, 3.0, "first line", [word(1.0, 1.8, "first"), word(2.0, 2.9, "line")]),
        cue(3.4, 5.6, "second line", [word(3.4, 4.3, "second"), word(4.5, 5.5, "line")]),
        cue(6.2, 8.4, "third line", [word(6.2, 7.1, "third"), word(7.3, 8.3, "line")]),
        cue(9.0, 11.2, "fourth line", [word(9.0, 9.9, "fourth"), word(10.1, 11.1, "line")]),
    ]


def long_split_cue() -> Dict[str, Any]:
    """One 24 s cue with complete words and generous approved word gaps; hard max 10 s."""
    words = [
        word(0.5, 2.0, "one"),
        word(3.0, 4.5, "two"),
        word(6.0, 7.5, "three"),
        word(9.0, 10.5, "four"),
        word(12.0, 13.5, "five"),
        word(15.0, 16.5, "six"),
        word(18.0, 19.5, "seven"),
        word(21.0, 24.0, "eight"),
    ]
    snapshot_cue = cue(0.5, 24.5, "one two three four five six seven eight", words)
    return {"cues": [snapshot_cue], "duration_seconds": 26.0}


# ----------------------------------------------------------------------------------------------------------------------
# Project fixtures for the plan store, beat cache, freshness and apply-token tests.
# ----------------------------------------------------------------------------------------------------------------------

SESSION_NAME = "vrgdg_builder_session.json"


def write_wav(path: str, seconds: float = 1.0, rate: int = 44100, value: bytes = b"\x01\x00\x02\x00") -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    frames = int(round(seconds * rate))
    with wave.open(path, "wb") as handle:
        handle.setnchannels(2)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(value * frames)
    return path


def timing_payload(cues: List[Dict[str, Any]]) -> Dict[str, Any]:
    segments = []
    for item in cues:
        segments.append({
            "type": "vocal",
            "start": item["start"],
            "end": item["end"],
            "text": item["text"],
            "words": [
                {"text": word["text"], "start": word["start"], "end": word["end"]}
                for word in item.get("words") or []
            ],
        })
    return {"segments": segments, "duration": max((item["end"] for item in cues), default=0)}


def make_approved_project(
    root: str,
    cues: List[Dict[str, Any]],
    duration_seconds: Optional[float] = None,
    name: str = "project",
) -> Dict[str, Any]:
    project = os.path.join(root, name)
    os.makedirs(os.path.join(project, "project_audio"), exist_ok=True)
    duration = float(duration_seconds if duration_seconds is not None else cues[-1]["end"] + 1.0)
    main_audio = write_wav(os.path.join(project, "project_audio", "project_audio.wav"), duration)
    session_path = os.path.join(project, SESSION_NAME)
    with open(session_path, "w", encoding="utf-8") as handle:
        json.dump({"audio_path": main_audio, "builder_save_revision": 1, "segments": []}, handle)
    stem_audio = write_wav(os.path.join(root, f"{name}_vocals.wav"), 1.0)
    stem = timing_stems.import_timing_stem({
        "project_folder": project,
        "label": "Lead vocal",
        "role": "lead_vocal",
        "source_path": stem_audio,
    })["stem"]
    timing_stems.save_timing_result({
        "project_folder": project,
        "stem_id": stem["id"],
        "payload": timing_payload(cues),
        "duration_seconds": duration,
        "settings": {"segment_mode": "exact_reference_lines", "language": "english"},
    })
    approved = timing_stems.approve_timing({"project_folder": project, "stem_id": stem["id"]})
    store.clear_audio_hash_cache()
    return {
        "project": project,
        "main_audio": main_audio,
        "stem": stem,
        "approval": approved["approval"],
        "session_path": session_path,
    }


def read_session(project: str) -> Dict[str, Any]:
    path = os.path.join(project, SESSION_NAME)
    if not os.path.isfile(path):
        return {}
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def update_session(project: str, **fields: Any) -> Dict[str, Any]:
    session = read_session(project)
    session.update(fields)
    with open(os.path.join(project, SESSION_NAME), "w", encoding="utf-8") as handle:
        json.dump(session, handle)
    return session


def scene_to_session_segment(scene: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": scene["scene_id"],
        "start": round(int(scene["start_us"]) / 1_000_000, 6),
        "end": round(int(scene["end_us"]) / 1_000_000, 6),
        "label": f"Scene {scene['ordinal']}",
        "lyric_cue_map": copy.deepcopy(scene["lyric_cue_map"]),
    }


def apply_plan_to_session(project: str, plan: Dict[str, Any], revision: Optional[int] = None) -> Dict[str, Any]:
    session = read_session(project)
    base = int(session.get("builder_save_revision") or 0)
    session["segments"] = [scene_to_session_segment(scene) for scene in plan["compiled"]["scenes"]]
    session["builder_save_revision"] = int(revision if revision is not None else base + 1)
    with open(os.path.join(project, SESSION_NAME), "w", encoding="utf-8") as handle:
        json.dump(session, handle)
    return session


def compile_project_plan(
    project: str,
    cut_seconds: Iterable[Any] = (),
    *,
    settings: Optional[Dict[str, Any]] = None,
    beats: Any = None,
    use_beats: Optional[bool] = None,
    plan_id: Any = None,
) -> Dict[str, Any]:
    snapshot = store.load_planned_source(project)
    catalog = compiler.build_legal_catalog(snapshot, settings, beats, use_beats)
    selected = cut_ids_at_seconds(catalog, cut_seconds)
    return compiler.compile_plan(
        snapshot,
        settings,
        beats,
        selection(selected),
        plan_id=plan_id,
        catalog=catalog,
    )
