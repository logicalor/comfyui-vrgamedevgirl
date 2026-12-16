"""Deterministic legal-cut catalog and scene plan compiler for the LLM SRT Scene Planner.

Pure Python: no file I/O, no ComfyUI/aiohttp/torch, no LLM, no random values and no wall-clock reads.
The compiler owns every timestamp, fragment, word assignment and ``lyric_cue_map`` value; the LLM
selection is untrusted input that only names ordered catalog cut IDs. Story Builder owns all narrative direction.

Architecture references: §5.3–§5.8 (schemas), §6 (catalog), §7.3 (strict response shape),
§8 (compilation), §8.1–§8.2 (alternatives), §9 (invariants).

Canonical hash rule: cue-map display seconds are derived floats for existing consumers, but the
compiled-output hash is computed over a projection that replaces every display float with its exact
integer microsecond value, so no float enters a canonical hash payload (Architecture §4.1/§4.3).
"""

import bisect
import copy
import hashlib
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from . import scene_plan_snapshot as contracts

SCHEMA_VERSION = 1
COMPILER_VERSION = "scene-plan-compiler/4"
MIN_SCENE_PRESENTATION_US = 1_000
INSTRUMENTAL_LYRIC_TEXT = "[instrumental]"

DEFAULT_MIN_US = 1_000_000
DEFAULT_TARGET_US = 8_000_000
DEFAULT_VARIANCE_US = 2_000_000

US_PER_SECOND = 1_000_000
GAP_LEAD_IN = "gap_lead_in"
GAP_LEAD_OUT = "gap_lead_out"
TERMINAL_START_ID = "cut_start"
TERMINAL_END_ID = "cut_end"
_TIMESTAMP_KEY_RE = re.compile(r"(time|start|end|timestamp|seconds|duration)", re.IGNORECASE)


# ----------------------------------------------------------------------------------------------------------------------
# Settings and beat normalization
# ----------------------------------------------------------------------------------------------------------------------

def _settings_int_us(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise contracts.ScenePlanError(
            "COMPILE_INVALID",
            f"{label} must be an integer number of microseconds, got {value!r}.",
            field=label,
        )
    return value


def _settings_from_seconds(value: Any, label: str) -> int:
    try:
        return contracts.seconds_to_us(value)
    except (TypeError, ValueError) as exc:
        raise contracts.ScenePlanError(
            "COMPILE_INVALID",
            f"{label} is not a valid number of seconds: {exc}",
            field=label,
        )


def normalize_scene_settings(settings: Any = None) -> Dict[str, int]:
    """Normalize duration settings to integer microseconds.

    Accepts the persisted Builder shape ``{minSeconds, targetSeconds, varianceSeconds}``, the
    canonical ``{min_us, target_us, variance_us}``, and the short ``{min, target, variance}``
    seconds form. Defaults are 1.0/8.0/2.0 seconds. The hard maximum is always
    ``target_us + variance_us``; a supplied ``hard_max_us`` that disagrees is rejected, never
    silently overridden.
    """
    data = settings if isinstance(settings, dict) else {}
    if isinstance(data.get("sceneLengthSettings"), dict):
        data = {**data, **data["sceneLengthSettings"]}
    min_us = _resolve_setting(data, "min", DEFAULT_MIN_US, ("minSeconds", "min_seconds", "min"))
    target_us = _resolve_setting(data, "target", DEFAULT_TARGET_US, ("targetSeconds", "target_seconds", "target"))
    variance_us = _resolve_setting(data, "variance", DEFAULT_VARIANCE_US, ("varianceSeconds", "variance_seconds", "variance"))
    if min_us <= 0:
        raise contracts.ScenePlanError("COMPILE_INVALID", "The preferred minimum must be positive.", field="min_us")
    if target_us <= 0:
        raise contracts.ScenePlanError("COMPILE_INVALID", "The target must be positive.", field="target_us")
    if variance_us < 0:
        raise contracts.ScenePlanError("COMPILE_INVALID", "The scene variance cannot be negative.", field="variance_us")
    hard_max_us = target_us + variance_us
    if "hard_max_us" in data and data.get("hard_max_us") is not None:
        supplied = _settings_int_us(data.get("hard_max_us"), "hard_max_us")
        if supplied != hard_max_us:
            raise contracts.ScenePlanError(
                "COMPILE_INVALID",
                f"hard_max_us ({supplied}) must equal target_us + variance_us ({hard_max_us}).",
                field="hard_max_us",
            )
    return {
        "min_us": min_us,
        "target_us": target_us,
        "variance_us": variance_us,
        "hard_max_us": hard_max_us,
    }


def _resolve_setting(data: Dict[str, Any], us_key: str, default_us: int, second_keys: Sequence[str]) -> int:
    full_key = f"{us_key}_us"
    if full_key in data and data.get(full_key) is not None:
        return _settings_int_us(data.get(full_key), full_key)
    for key in second_keys:
        if key in data and data.get(key) is not None:
            return _settings_from_seconds(data.get(key), key)
    return int(default_us)


def normalize_beats(
    beats: Any = None,
    use_beats: Optional[bool] = None,
    duration_us: Optional[int] = None,
) -> Tuple[bool, List[int]]:
    """Return ``(use_beats, sorted unique beat times in microseconds)``.

    ``beats`` may be a list of integers, a list of objects with ``time_us``, or an object with
    ``beats_us`` and an optional ``use_beats``. Supplying ``use_beats=False`` ignores any beats and
    records the toggle. Beats outside ``[0, duration_us]`` are discarded; they can never be legal
    cuts.
    """
    toggle = True
    raw: Any = beats
    if isinstance(beats, dict):
        toggle = bool(beats.get("use_beats", True))
        raw = beats.get("beats_us")
        if raw is None:
            raw = beats.get("beats")
    if raw is None:
        raw = []
    if use_beats is not None:
        toggle = bool(use_beats)
    if not toggle:
        return False, []
    if not isinstance(raw, (list, tuple)):
        raise contracts.ScenePlanError("COMPILE_INVALID", "Beats must be a list of microsecond times.", field="beats")
    times: List[int] = []
    for item in raw:
        value = item.get("time_us") if isinstance(item, dict) else item
        if isinstance(value, bool) or not isinstance(value, int):
            raise contracts.ScenePlanError(
                "COMPILE_INVALID",
                f"Beat times must be integer microseconds, got {item!r}.",
                field="beats",
            )
        if value < 0:
            raise contracts.ScenePlanError("COMPILE_INVALID", "Beat times cannot be negative.", field="beats")
        if duration_us is not None and value > int(duration_us):
            continue
        times.append(value)
    return True, sorted(set(times))


def beats_sha256(beats_us: Iterable[int]) -> str:
    return contracts.sha256_canonical({"schema_version": SCHEMA_VERSION, "beats_us": sorted(set(int(t) for t in beats_us))})


# ----------------------------------------------------------------------------------------------------------------------
# Source snapshot access
# ----------------------------------------------------------------------------------------------------------------------

def _snapshot_duration_us(snapshot: Dict[str, Any]) -> int:
    if not isinstance(snapshot, dict):
        raise contracts.ScenePlanError("SOURCE_CHANGED", "The source snapshot is not an object.")
    if snapshot.get("schema_version") != SCHEMA_VERSION:
        raise contracts.ScenePlanError(
            "SOURCE_CHANGED",
            "The source snapshot uses an unsupported schema version.",
            field="source_snapshot_schema_version",
        )
    audio = snapshot.get("audio") if isinstance(snapshot.get("audio"), dict) else {}
    duration_us = audio.get("duration_us")
    if isinstance(duration_us, bool) or not isinstance(duration_us, int) or duration_us <= 0:
        raise contracts.ScenePlanError(
            "SOURCE_CHANGED",
            "The source snapshot has no positive integer audio duration.",
            field="audio.duration_us",
        )
    return duration_us


def _cue_words(cue: Dict[str, Any]) -> List[Dict[str, Any]]:
    words = cue.get("words")
    if not isinstance(words, list):
        raise contracts.ScenePlanError(
            "WORDS_INCONSISTENT",
            f"Cue {cue.get('source_cue_id')!r} has no words list.",
            cue=cue.get("source_cue_id"),
        )
    result: List[Dict[str, Any]] = []
    previous_start: Optional[int] = None
    for word in words:
        if not isinstance(word, dict):
            raise contracts.ScenePlanError("WORDS_INCONSISTENT", "A cue word is not an object.", cue=cue.get("source_cue_id"))
        word_id = str(word.get("source_word_id") or "")
        start_us = word.get("start_us")
        end_us = word.get("end_us")
        if not word_id:
            raise contracts.ScenePlanError("WORDS_INCONSISTENT", "A cue word has no source_word_id.", cue=cue.get("source_cue_id"))
        if (
            isinstance(start_us, bool) or not isinstance(start_us, int)
            or isinstance(end_us, bool) or not isinstance(end_us, int)
        ):
            raise contracts.ScenePlanError(
                "WORDS_INCONSISTENT",
                f"Word {word_id} has non-integer times.",
                cue=cue.get("source_cue_id"),
                word=word_id,
            )
        if end_us < start_us:
            raise contracts.ScenePlanError(
                "WORDS_INCONSISTENT",
                f"Word {word_id} ends before it starts.",
                cue=cue.get("source_cue_id"),
                word=word_id,
            )
        if previous_start is not None and start_us < previous_start:
            raise contracts.ScenePlanError(
                "WORDS_INCONSISTENT",
                f"Cue {cue.get('source_cue_id')} words are not ordered at {word_id}.",
                cue=cue.get("source_cue_id"),
                word=word_id,
            )
        previous_start = start_us
        result.append({
            "source_word_id": word_id,
            "start_us": start_us,
            "end_us": end_us,
            "text": str(word.get("text") or ""),
        })
    return result


def _source_cues(snapshot: Dict[str, Any]) -> List[Dict[str, Any]]:
    duration_us = _snapshot_duration_us(snapshot)
    cues = snapshot.get("cues")
    if not isinstance(cues, list) or not cues:
        raise contracts.ScenePlanError("SOURCE_CHANGED", "The source snapshot has no cues.", field="cues")
    contracts.validate_cue_sequence(cues, duration_us)
    seen_cue_ids = set()
    seen_word_ids = set()
    for cue in cues:
        cue_id = str(cue.get("source_cue_id") or "")
        if not cue_id or cue_id in seen_cue_ids:
            raise contracts.ScenePlanError("WORDS_INCONSISTENT", "A cue has an empty or duplicate source_cue_id.", cue=cue_id)
        seen_cue_ids.add(cue_id)
        if not isinstance(cue.get("text"), str):
            raise contracts.ScenePlanError("WORDS_INCONSISTENT", f"Cue {cue_id} has no text.", cue=cue_id)
        if cue.get("words_status") not in ("complete", "none", "ambiguous"):
            raise contracts.ScenePlanError(
                "WORDS_INCONSISTENT",
                f"Cue {cue_id} has an invalid words_status.",
                cue=cue_id,
            )
        for word in _cue_words(cue):
            if word["source_word_id"] in seen_word_ids:
                raise contracts.ScenePlanError(
                    "WORDS_INCONSISTENT",
                    f"Duplicate source_word_id {word['source_word_id']}.",
                    word=word["source_word_id"],
                )
            seen_word_ids.add(word["source_word_id"])
    return cues


def _merged_word_spans(cues: List[Dict[str, Any]]) -> List[Tuple[int, int]]:
    spans = sorted(
        (word["start_us"], word["end_us"])
        for cue in cues
        for word in _cue_words(cue)
        if word["end_us"] > word["start_us"]
    )
    merged: List[List[int]] = []
    for start, end in spans:
        if merged and start < merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(start, end) for start, end in merged]


def _inside_word(time_us: int, spans: List[Tuple[int, int]], starts: List[int]) -> bool:
    if not spans:
        return False
    index = bisect.bisect_right(starts, time_us) - 1
    return index >= 0 and spans[index][0] < time_us < spans[index][1]


# ----------------------------------------------------------------------------------------------------------------------
# Catalog
# ----------------------------------------------------------------------------------------------------------------------

def _new_provenance() -> Dict[str, Any]:
    return {
        "cue_ids": [],
        "edges": [],
        "gap_id": None,
        "before_word_id": None,
        "after_word_id": None,
        "beat_indexes": [],
    }


def _merge_provenance(target: Dict[str, Any], source: Dict[str, Any]) -> None:
    for key in ("cue_ids", "edges"):
        for value in source.get(key) or []:
            if value not in target[key]:
                target[key].append(value)
    for key in ("gap_id", "before_word_id", "after_word_id"):
        value = source.get(key)
        if value and not target.get(key):
            target[key] = value
    for value in source.get("beat_indexes") or []:
        if value not in target["beat_indexes"]:
            target["beat_indexes"].append(value)


def _add_candidate(
    registry: Dict[int, Dict[str, Any]],
    time_us: Any,
    kind: str,
    provenance: Dict[str, Any],
    duration_us: int,
    word_spans: List[Tuple[int, int]],
    word_starts: List[int],
) -> None:
    if isinstance(time_us, bool) or not isinstance(time_us, int):
        return
    if time_us <= 0 or time_us >= duration_us:
        return
    if _inside_word(time_us, word_spans, word_starts):
        return
    entry = registry.get(time_us)
    if entry is None:
        entry = {
            "cut_id": f"cut_{time_us:012d}",
            "time_us": time_us,
            "kinds": [],
            "terminal": False,
            "provenance": _new_provenance(),
        }
        registry[time_us] = entry
    if kind not in entry["kinds"]:
        entry["kinds"].append(kind)
    _merge_provenance(entry["provenance"], provenance)


def _gap_regions(cues: List[Dict[str, Any]], duration_us: int) -> List[Tuple[int, int, str, int]]:
    """``(start_us, end_us, gap_id, left_cue_index)``; -1 for a lead-in and the last cue for a lead-out."""
    regions: List[Tuple[int, int, str, int]] = []
    first_start = int(cues[0]["start_us"])
    if first_start > 0:
        regions.append((0, first_start, GAP_LEAD_IN, -1))
    for index in range(len(cues) - 1):
        gap_start = int(cues[index]["end_us"])
        gap_end = int(cues[index + 1]["start_us"])
        if gap_start < gap_end:
            regions.append((gap_start, gap_end, f"gap_{cues[index + 1]['source_cue_id']}", index))
    last_end = int(cues[-1]["end_us"])
    if last_end < duration_us:
        regions.append((last_end, duration_us, GAP_LEAD_OUT, len(cues) - 1))
    return regions


def narrative_settings(source):
    """The song itself bounds narrative scenes. Render limits belong to shots."""
    duration = int(source["audio"]["duration_us"])
    return normalize_scene_settings({"min_us": min(duration, DEFAULT_MIN_US),
                                     "target_us": duration, "variance_us": 0})


def _gap_anchor_positions(
    start: int,
    end: int,
    gap_id: str,
    settings: Dict[str, int],
    *,
    left_anchor_us: Optional[int] = None,
    right_anchor_us: Optional[int] = None,
) -> List[int]:
    minimum = settings["min_us"]
    target = settings["target_us"]
    hard_max = settings["hard_max_us"]
    middle = (start + end) // 2
    if gap_id == GAP_LEAD_IN:
        candidates = [end - hard_max, end - target, end - minimum, middle]
    elif gap_id == GAP_LEAD_OUT:
        candidates = [start + hard_max, start + target, start + minimum, middle]
    else:
        candidates = [start + minimum, start + target, middle, end - target, end - minimum]
    if left_anchor_us is not None:
        candidates.append(int(left_anchor_us) + hard_max)
    if right_anchor_us is not None:
        candidates.append(int(right_anchor_us) - hard_max)
    return [position for position in candidates if start < position < end]


def _word_gaps(cue: Dict[str, Any], words: List[Dict[str, Any]]) -> List[Tuple[int, int, str, str]]:
    gaps: List[Tuple[int, int, str, str]] = []
    for index in range(len(words) - 1):
        left = words[index]
        right = words[index + 1]
        if int(left["end_us"]) < int(right["start_us"]):
            gaps.append((int(left["end_us"]), int(right["start_us"]), left["source_word_id"], right["source_word_id"]))
    return gaps


def _midpoint_in_interval(word: Dict[str, Any], start_us: int, end_us: int, closed_end: bool) -> bool:
    midpoint = (int(word.get("start_us") or 0) + int(word.get("end_us") or 0)) // 2
    if start_us <= midpoint < end_us:
        return True
    return closed_end and midpoint == end_us


def _span_has_word(words: List[Dict[str, Any]], start_us: int, end_us: int, closed_end: bool) -> bool:
    return any(_midpoint_in_interval(word, start_us, end_us, closed_end) for word in words)


def _word_gap_cut(
    gaps: List[Tuple[int, int, str, str]],
    used_gaps: set,
    words: List[Dict[str, Any]],
    position: int,
    limit: int,
    word_spans: Optional[List[Tuple[int, int]]],
    word_starts: Optional[List[int]],
) -> Tuple[Optional[int], Optional[int]]:
    """Latest legal cut in an unused approved word-gap interval whose left fragment has a word."""
    best: Optional[int] = None
    best_index: Optional[int] = None
    for index, (gap_start, gap_end, _before, _after) in enumerate(gaps):
        if index in used_gaps:
            continue
        low = max(int(gap_start), int(position) + 1)
        high = min(int(gap_end), int(limit))
        if low > high:
            continue
        candidate = high
        if word_spans is not None and word_starts is not None and _inside_word(candidate, word_spans, word_starts):
            candidate -= 1
        if candidate < low or (word_spans is not None and word_starts is not None and _inside_word(candidate, word_spans, word_starts)):
            continue
        if not _span_has_word(words, int(position), candidate, closed_end=False):
            continue
        if best is None or candidate > best:
            best = candidate
            best_index = index
    return best, best_index


def _greedy_word_cut_positions(
    cue: Dict[str, Any],
    words: List[Dict[str, Any]],
    settings: Dict[str, int],
    word_spans: Optional[List[Tuple[int, int]]] = None,
    word_starts: Optional[List[int]] = None,
) -> List[int]:
    hard_max = settings["hard_max_us"]
    cue_start = int(cue["start_us"])
    cue_end = int(cue["end_us"])
    if cue_end - cue_start <= hard_max:
        return []
    if cue.get("words_status") != "complete":
        raise contracts.ScenePlanError(
            "UNSUPPORTED_SPLIT",
            f"Cue {cue.get('source_cue_id')} is {contracts.us_to_display_seconds(cue_end - cue_start)}s long "
            f"(hard maximum {contracts.us_to_display_seconds(hard_max)}s) but its words are "
            f"{cue.get('words_status')!r}, so it cannot be split safely.",
            cue=cue.get("source_cue_id"),
            duration_us=cue_end - cue_start,
            hard_max_us=hard_max,
            words_status=cue.get("words_status"),
        )
    gaps = _word_gaps(cue, words)
    positions: List[int] = []
    used_gaps: set = set()
    position = cue_start
    while cue_end - position > hard_max:
        limit = position + hard_max
        cut, gap_index = _word_gap_cut(gaps, used_gaps, words, position, limit, word_spans, word_starts)
        if cut is None:
            raise contracts.ScenePlanError(
                "UNSUPPORTED_SPLIT",
                f"Cue {cue.get('source_cue_id')} cannot be split into pieces of at most "
                f"{contracts.us_to_display_seconds(hard_max)}s at unused approved word gaps with a word in "
                f"every piece; the constraining interval is "
                f"{contracts.us_to_display_seconds(position)}s to "
                f"{contracts.us_to_display_seconds(min(cue_end, limit))}s.",
                cue=cue.get("source_cue_id"),
                duration_us=cue_end - cue_start,
                hard_max_us=hard_max,
                words_status=cue.get("words_status"),
                constraining_start_us=position,
                constraining_end_us=min(cue_end, limit),
            )
        used_gaps.add(gap_index)
        positions.append(cut)
        position = cut
    if not _span_has_word(words, position, cue_end, closed_end=True):
        raise contracts.ScenePlanError(
            "UNSUPPORTED_SPLIT",
            f"Cue {cue.get('source_cue_id')} would end with a gap-only piece containing no approved word.",
            cue=cue.get("source_cue_id"),
            duration_us=cue_end - cue_start,
            hard_max_us=hard_max,
            words_status=cue.get("words_status"),
            constraining_start_us=position,
            constraining_end_us=cue_end,
        )
    return positions


def _assert_splittable(
    cue: Dict[str, Any],
    words: List[Dict[str, Any]],
    settings: Dict[str, int],
    word_spans: Optional[List[Tuple[int, int]]] = None,
    word_starts: Optional[List[int]] = None,
) -> None:
    _greedy_word_cut_positions(cue, words, settings, word_spans, word_starts)


def _finalize_cut(entry: Dict[str, Any]) -> Dict[str, Any]:
    entry["kinds"] = sorted(set(entry["kinds"]))
    entry["provenance"]["cue_ids"] = sorted(set(entry["provenance"]["cue_ids"]))
    entry["provenance"]["edges"] = [edge for edge in ("start", "end") if edge in set(entry["provenance"]["edges"])]
    entry["provenance"]["beat_indexes"] = sorted(set(entry["provenance"]["beat_indexes"]))
    return entry


def catalog_hash(catalog: Dict[str, Any]) -> str:
    payload = {
        "schema_version": SCHEMA_VERSION,
        "duration_us": int(catalog["duration_us"]),
        "settings": dict(catalog["settings"]),
        "use_beats": bool(catalog["use_beats"]),
        "terminal_cuts": catalog["terminal_cuts"],
        "cuts": catalog["cuts"],
    }
    return contracts.sha256_canonical(payload)


def build_legal_catalog(
    snapshot: Dict[str, Any],
    settings: Any = None,
    beats: Any = None,
    use_beats: Optional[bool] = None,
) -> Dict[str, Any]:
    """Build the finite deterministic catalog of legal cut candidates (Architecture §6).

    Cue edges, five arithmetic anchors per gap, approved inter-word gap midpoints only for oversized
    complete-word cues, and supplied beats that land at a cue edge, inside a gap or inside an approved
    word gap. A candidate strictly inside any recorded word is never emitted. Candidates that land on
    the same microsecond merge into one cut with merged provenance.
    """
    duration_us = _snapshot_duration_us(snapshot)
    cues = _source_cues(snapshot)
    settings_cfg = normalize_scene_settings(settings)
    use, beat_times = normalize_beats(beats, use_beats, duration_us)
    word_spans = _merged_word_spans(cues)
    word_starts = [start for start, _ in word_spans]
    registry: Dict[int, Dict[str, Any]] = {}

    for cue in cues:
        cue_id = str(cue["source_cue_id"])
        _add_candidate(registry, int(cue["start_us"]), "cue_edge", {"cue_ids": [cue_id], "edges": ["start"]}, duration_us, word_spans, word_starts)
        _add_candidate(registry, int(cue["end_us"]), "cue_edge", {"cue_ids": [cue_id], "edges": ["end"]}, duration_us, word_spans, word_starts)

    gap_regions = _gap_regions(cues, duration_us)
    for gap_start, gap_end, gap_id, cue_index in gap_regions:
        if cue_index < 0:
            left_anchor = 0
            right_anchor = int(cues[0]["end_us"])
        elif cue_index >= len(cues) - 1:
            left_anchor = int(cues[-1]["start_us"])
            right_anchor = duration_us
        else:
            left_anchor = int(cues[cue_index]["start_us"])
            right_anchor = int(cues[cue_index + 1]["end_us"])
        for position in _gap_anchor_positions(
            gap_start,
            gap_end,
            gap_id,
            settings_cfg,
            left_anchor_us=left_anchor,
            right_anchor_us=right_anchor,
        ):
            _add_candidate(registry, position, "gap", {"gap_id": gap_id}, duration_us, word_spans, word_starts)

    word_gap_regions: List[Tuple[int, int, str, str, str]] = []
    for cue in cues:
        cue_id = str(cue["source_cue_id"])
        cue_words = _cue_words(cue)
        if int(cue["end_us"]) - int(cue["start_us"]) <= settings_cfg["hard_max_us"]:
            continue
        feasible_cuts = _greedy_word_cut_positions(cue, cue_words, settings_cfg, word_spans, word_starts)
        word_gaps = _word_gaps(cue, cue_words)
        for gap_start, gap_end, before_word, after_word in word_gaps:
            word_gap_regions.append((gap_start, gap_end, cue_id, before_word, after_word))
            _add_candidate(
                registry,
                (gap_start + gap_end) // 2,
                "word_gap",
                {"cue_ids": [cue_id], "before_word_id": before_word, "after_word_id": after_word},
                duration_us,
                word_spans,
                word_starts,
            )
        for position in feasible_cuts:
            gap = next(
                ((before_word, after_word) for gap_start, gap_end, before_word, after_word in word_gaps
                 if gap_start <= position <= gap_end),
                (None, None),
            )
            _add_candidate(
                registry,
                position,
                "word_gap",
                {"cue_ids": [cue_id], "before_word_id": gap[0], "after_word_id": gap[1]},
                duration_us,
                word_spans,
                word_starts,
            )

    for beat_index, beat_time in enumerate(beat_times):
        if beat_time <= 0 or beat_time >= duration_us:
            continue
        if beat_time in registry:
            _add_candidate(
                registry,
                beat_time,
                "beat",
                {"beat_indexes": [beat_index]},
                duration_us,
                word_spans,
                word_starts,
            )
            continue
        matched = False
        for gap_start, gap_end, gap_id, _cue_index in gap_regions:
            if gap_start < beat_time < gap_end:
                _add_candidate(
                    registry,
                    beat_time,
                    "beat",
                    {"gap_id": gap_id, "beat_indexes": [beat_index]},
                    duration_us,
                    word_spans,
                    word_starts,
                )
                matched = True
                break
        if matched:
            continue
        for gap_start, gap_end, cue_id, before_word, after_word in word_gap_regions:
            if gap_start < beat_time < gap_end:
                _add_candidate(
                    registry,
                    beat_time,
                    "beat",
                    {
                        "cue_ids": [cue_id],
                        "before_word_id": before_word,
                        "after_word_id": after_word,
                        "beat_indexes": [beat_index],
                    },
                    duration_us,
                    word_spans,
                    word_starts,
                )
                break

    internal = [_finalize_cut(registry[time_us]) for time_us in sorted(registry)]
    terminal_cuts = [
        {
            "cut_id": TERMINAL_START_ID,
            "time_us": 0,
            "kinds": ["terminal_start"],
            "terminal": True,
            "provenance": _new_provenance(),
        },
        {
            "cut_id": TERMINAL_END_ID,
            "time_us": duration_us,
            "kinds": ["terminal_end"],
            "terminal": True,
            "provenance": _new_provenance(),
        },
    ]
    catalog = {
        "schema_version": SCHEMA_VERSION,
        "duration_us": duration_us,
        "settings": settings_cfg,
        "use_beats": use,
        "beats_us": beat_times,
        "terminal_cuts": terminal_cuts,
        "cuts": internal,
    }
    catalog["catalog_hash"] = catalog_hash(catalog)
    return catalog


def _catalog_lookup(catalog: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    lookup: Dict[str, Dict[str, Any]] = {}
    for cut in catalog.get("terminal_cuts") or []:
        lookup[str(cut.get("cut_id"))] = cut
    for cut in catalog.get("cuts") or []:
        lookup[str(cut.get("cut_id"))] = cut
    return lookup


def catalog_cut(catalog: Dict[str, Any], cut_id: Any) -> Dict[str, Any]:
    cut = _catalog_lookup(catalog).get(str(cut_id or ""))
    if cut is None:
        raise contracts.ScenePlanError(
            "LLM_INVALID",
            f"Unknown cut id {cut_id!r}.",
            cut_id=str(cut_id or ""),
        )
    return cut


# ----------------------------------------------------------------------------------------------------------------------
# Strict LLM selection validation
# ----------------------------------------------------------------------------------------------------------------------

def _assert_no_timestamp_keys(value: Any, path: str = "$") -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise contracts.ScenePlanError("LLM_INVALID", f"Selection keys must be strings at {path}.")
            if _TIMESTAMP_KEY_RE.search(key):
                raise contracts.ScenePlanError(
                    "LLM_INVALID",
                    f"The selection contains an authoritative timestamp-like key {key!r} at {path}. "
                    "The compiler owns all times.",
                    field=key,
                    path=path,
                )
            _assert_no_timestamp_keys(item, f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _assert_no_timestamp_keys(item, f"{path}[{index}]")


def selection_hash(selection: Dict[str, Any]) -> str:
    return contracts.sha256_canonical({
        "schema_version": SCHEMA_VERSION,
        "cut_ids": list(selection.get("cut_ids") or []),
    })


def validate_selection(selection: Any, catalog: Dict[str, Any]) -> Dict[str, Any]:
    """Validate the strict LLM response shape and return a clean cut-id-only selection.

    Only ``cut_ids`` are accepted. A ``scenes`` array, intent, rationale, narrative purpose,
    timestamp-like keys, unknown/terminal/duplicate/unordered IDs reject the whole selection.
    Nothing is sorted, deduplicated, coerced, filled in or truncated.
    """
    if not isinstance(selection, dict):
        raise contracts.ScenePlanError("LLM_INVALID", "The selection must be a JSON object.")
    _assert_no_timestamp_keys(selection)
    if set(selection) != {"cut_ids"}:
        raise contracts.ScenePlanError(
            "LLM_INVALID",
            f"The selection must contain exactly cut_ids; found {sorted(selection)}. "
            "Intent, rationale, narrative purpose and a scenes array belong to Story Builder, not the planner.",
            fields=sorted(set(selection)),
        )
    cut_ids = selection.get("cut_ids")
    if not isinstance(cut_ids, list):
        raise contracts.ScenePlanError("LLM_INVALID", "cut_ids must be a list.", field="cut_ids")
    lookup = _catalog_lookup(catalog)
    terminal_ids = {str(cut["cut_id"]) for cut in catalog.get("terminal_cuts") or []}
    clean_cut_ids: List[str] = []
    seen: set = set()
    previous_time: Optional[int] = None
    for index, cut_id in enumerate(cut_ids):
        if not isinstance(cut_id, str) or not cut_id:
            raise contracts.ScenePlanError("LLM_INVALID", f"cut_ids[{index}] must be a non-empty string.", field="cut_ids", index=index)
        if cut_id in terminal_ids:
            raise contracts.ScenePlanError("LLM_INVALID", f"cut_ids[{index}] names terminal cut {cut_id!r}; terminal cuts are not selectable.", field="cut_ids", index=index, cut_id=cut_id)
        cut = lookup.get(cut_id)
        if cut is None:
            raise contracts.ScenePlanError("LLM_INVALID", f"cut_ids[{index}] names unknown cut {cut_id!r}.", field="cut_ids", index=index, cut_id=cut_id)
        if cut_id in seen:
            raise contracts.ScenePlanError("LLM_INVALID", f"cut_ids[{index}] repeats cut {cut_id!r}.", field="cut_ids", index=index, cut_id=cut_id)
        seen.add(cut_id)
        time_us = int(cut["time_us"])
        if previous_time is not None and time_us <= previous_time:
            raise contracts.ScenePlanError("LLM_INVALID", f"cut_ids[{index}] ({cut_id}) is not strictly after the previous cut in time.", field="cut_ids", index=index, cut_id=cut_id)
        previous_time = time_us
        clean_cut_ids.append(cut_id)
    return {"cut_ids": clean_cut_ids}


def _seconds_relative(absolute_us: int, scene_start_us: int) -> Tuple[int, float]:
    relative_us = int(absolute_us) - int(scene_start_us)
    return relative_us, round(relative_us / US_PER_SECOND, 6)


def _midpoint_in_span(word: Dict[str, Any], start_us: int, end_us: int, closed_end: bool) -> bool:
    midpoint = (int(word["start_us"]) + int(word["end_us"])) // 2
    if start_us <= midpoint < end_us:
        return True
    return closed_end and midpoint == end_us


def _fragment_text(whole: bool, cue_text: str, words: List[Dict[str, Any]]) -> str:
    if whole:
        return cue_text
    return " ".join(word["text"] for word in words)


def _build_notices(duration_us: int, settings: Dict[str, int]) -> List[Dict[str, str]]:
    notices: List[Dict[str, str]] = []
    if duration_us < settings["min_us"]:
        notices.append({
            "code": "below_min",
            "message": (
                f"{contracts.us_to_display_seconds(duration_us, 3)}s is below the "
                f"{contracts.us_to_display_seconds(settings['min_us'], 3)}s preferred minimum."
            ),
        })
    if duration_us > settings["target_us"] and duration_us <= settings["hard_max_us"]:
        notices.append({
            "code": "above_target",
            "message": (
                f"{contracts.us_to_display_seconds(duration_us, 3)}s is above the "
                f"{contracts.us_to_display_seconds(settings['target_us'], 3)}s target but within the "
                f"{contracts.us_to_display_seconds(settings['hard_max_us'], 3)}s hard maximum."
            ),
        })
    return notices


def _cue_map_entry(
    fragment: Dict[str, Any],
    scene_start_us: int,
    words_by_id: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    start_us, start = _seconds_relative(fragment["start_us"], scene_start_us)
    end_us, end = _seconds_relative(fragment["end_us"], scene_start_us)
    word_entries: List[Dict[str, Any]] = []
    for word_id in fragment["source_word_ids"]:
        word = words_by_id[word_id]
        word_start_us, word_start = _seconds_relative(word["start_us"], scene_start_us)
        word_end_us, word_end = _seconds_relative(word["end_us"], scene_start_us)
        word_entries.append({
            "source_word_id": word_id,
            "text": word["text"],
            "start": word_start,
            "end": word_end,
            "start_us": word_start_us,
            "end_us": word_end_us,
        })
    vocal_start_us = word_entries[0]["start_us"] if word_entries else None
    vocal_end_us = word_entries[-1]["end_us"] if word_entries else None
    return {
        "type": "vocal",
        "text": fragment["text"],
        "action_note": "",
        "singer_id": "",
        "singer_name": "",
        "start": start,
        "end": end,
        "vocal_start": word_entries[0]["start"] if word_entries else None,
        "vocal_end": word_entries[-1]["end"] if word_entries else None,
        "start_us": start_us,
        "end_us": end_us,
        "vocal_start_us": vocal_start_us,
        "vocal_end_us": vocal_end_us,
        "source_cue_id": fragment["source_cue_id"],
        "source_fragment_id": fragment["fragment_id"],
        "source_word_ids": list(fragment["source_word_ids"]),
        "words": word_entries,
    }


def _build_plan_context(context: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if context is not None:
        if not isinstance(context, dict):
            raise contracts.ScenePlanError("COMPILE_INVALID", "context must be an object.", field="context")
        result = dict(context)
        if "context_hash" not in result:
            result["context_hash"] = contracts.sha256_canonical({
                "guidance_sha256": str(result.get("guidance_sha256") or ""),
                "timeline_notes_sha256": str(result.get("timeline_notes_sha256") or ""),
            })
        return result
    return build_plan_context()


def build_plan_context(guidance: Any = "", timeline_notes_sha256: Any = "") -> Dict[str, Any]:
    guidance_text = str(guidance or "")
    notes_hash = str(timeline_notes_sha256 or "")
    payload = {
        "guidance_sha256": contracts.sha256_text(guidance_text),
        "timeline_notes_sha256": notes_hash,
    }
    return {
        "guidance": guidance_text,
        "guidance_sha256": payload["guidance_sha256"],
        "timeline_notes_sha256": notes_hash,
        "context_hash": contracts.sha256_canonical(payload),
    }


def _planning_input_payload(
    source_snapshot_hash: str,
    settings: Dict[str, int],
    use_beats: bool,
    beats_hash: str,
    catalog_hash_value: str,
    compiler_version: str,
) -> Dict[str, Any]:
    return {
        "source_snapshot_hash": source_snapshot_hash,
        "settings": dict(settings),
        "use_beats": bool(use_beats),
        "beats_sha256": beats_hash,
        "catalog_hash": catalog_hash_value,
        "compiler_version": compiler_version,
    }


def _planning_input_hash(payload: Dict[str, Any]) -> str:
    return contracts.sha256_canonical(payload)


def _compiled_hash_payload(compiled: Dict[str, Any], compiler_version: str) -> Dict[str, Any]:
    scenes: List[Dict[str, Any]] = []
    for scene in compiled.get("scenes") or []:
        view = copy.deepcopy(scene)
        view.pop("scene_id", None)
        for entry in view.get("lyric_cue_map") or []:
            for key in ("start", "end", "vocal_start", "vocal_end"):
                entry.pop(key, None)
            for word in entry.get("words") or []:
                word.pop("start", None)
                word.pop("end", None)
        scenes.append(view)
    return {
        "schema_version": SCHEMA_VERSION,
        "compiler_version": compiler_version,
        "duration_us": int(compiled.get("duration_us") or 0),
        "terminal_cuts": compiled.get("terminal_cuts") or [],
        "boundaries": compiled.get("boundaries") or [],
        "scenes": scenes,
        "warnings": compiled.get("warnings") or [],
    }


def compiled_output_hash(plan: Dict[str, Any]) -> str:
    return contracts.sha256_canonical(
        _compiled_hash_payload(plan.get("compiled") or {}, str(plan.get("compiler_version") or COMPILER_VERSION))
    )


def _plan_hash(planning_input_hash_value: str, selection_hash_value: str, compiled_hash_value: str) -> str:
    material = f"plan-v1|{planning_input_hash_value}|{selection_hash_value}|{compiled_hash_value}"
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def _plan_short(plan_id: Any, fallback: str) -> str:
    if plan_id:
        tail = str(plan_id).rsplit("_", 1)[-1]
        token = re.sub(r"[^0-9a-z]", "", tail.lower())
        if token:
            return token[:8]
    return fallback[:8]


def _beat_alignment(start_cut: Dict[str, Any], end_cut: Dict[str, Any]) -> Dict[str, Any]:
    beat_ids = sorted(set(
        list((start_cut.get("provenance") or {}).get("beat_indexes") or [])
        + list((end_cut.get("provenance") or {}).get("beat_indexes") or [])
    ))
    return {
        "start": "beat" in (start_cut.get("kinds") or []),
        "end": "beat" in (end_cut.get("kinds") or []),
        "beat_ids": beat_ids,
    }


def compile_plan(
    snapshot: Dict[str, Any],
    settings: Any = None,
    beats: Any = None,
    selection: Any = None,
    compiler_version: str = COMPILER_VERSION,
    *,
    catalog: Optional[Dict[str, Any]] = None,
    plan_id: Any = None,
    revision: Any = None,
    generation: Optional[Dict[str, Any]] = None,
    context: Optional[Dict[str, Any]] = None,
    status: str = "fresh",
) -> Dict[str, Any]:
    """Compile a validated selection into a contiguous, accountable, deterministic plan.

    The compiler is the only authority for time, fragments, lyric text, cue maps and hashes. It does
    not sort, deduplicate, clamp, gap-fill, equal-split or repair the selection: any violation rejects
    the whole plan.
    """
    catalog_data = catalog if catalog is not None else build_legal_catalog(snapshot, settings, beats)
    duration_us = int(catalog_data["duration_us"])
    cues = _source_cues(snapshot)
    if int(catalog_data.get("duration_us") or 0) != duration_us:
        raise contracts.ScenePlanError("COMPILE_INVALID", "The catalog belongs to different audio.", field="duration_us")
    clean_selection = validate_selection(selection, catalog_data)
    lookup = _catalog_lookup(catalog_data)
    selected_cuts = [lookup[cut_id] for cut_id in clean_selection["cut_ids"]]

    boundaries: List[Dict[str, Any]] = [lookup[TERMINAL_START_ID]] + selected_cuts + [lookup[TERMINAL_END_ID]]
    short = _plan_short(plan_id, contracts.sha256_canonical({
        "source_snapshot_hash": contracts.source_snapshot_hash(snapshot),
        "selection_hash": selection_hash(clean_selection),
        "duration_us": duration_us,
    }))
    resolved_plan_id = str(plan_id) if plan_id else f"plan_{short}"
    resolved_revision = int(revision) if revision is not None else 1
    settings_cfg = dict(catalog_data["settings"])
    words_by_id: Dict[str, Dict[str, Any]] = {}
    for cue in cues:
        for word in _cue_words(cue):
            words_by_id[word["source_word_id"]] = word

    # Scene shells and shared boundaries.
    scenes: List[Dict[str, Any]] = []
    for index in range(len(boundaries) - 1):
        start_cut = boundaries[index]
        end_cut = boundaries[index + 1]
        start_us = int(start_cut["time_us"])
        end_us = int(end_cut["time_us"])
        if end_us <= start_us:
            raise contracts.ScenePlanError(
                "COMPILE_INVALID",
                f"Scene {index + 1} has no positive duration.",
                ordinal=index + 1,
                start_cut_id=start_cut["cut_id"],
                end_cut_id=end_cut["cut_id"],
            )
        if end_us - start_us < MIN_SCENE_PRESENTATION_US:
            raise contracts.ScenePlanError(
                "SCENE_TOO_SHORT",
                f"Scene {index + 1} lasts {end_us - start_us} us, below the {MIN_SCENE_PRESENTATION_US} us minimum the millisecond scene SRT can present without collapsing.",
                ordinal=index + 1,
                duration_us=end_us - start_us,
                minimum_us=MIN_SCENE_PRESENTATION_US,
                start_cut_id=start_cut["cut_id"],
                end_cut_id=end_cut["cut_id"],
            )
        scenes.append({
            "scene_id": f"seg_p_{short}_{index + 1:03d}",
            "ordinal": index + 1,
            "label": f"Scene {index + 1}",
            "start_us": start_us,
            "end_us": end_us,
            "duration_us": end_us - start_us,
            "start_cut_id": str(start_cut["cut_id"]),
            "end_cut_id": str(end_cut["cut_id"]),
            "lyric_text": "",
            "notices": [],
            "beat_alignment": _beat_alignment(start_cut, end_cut),
            "source_fragments": [],
            "lyric_cue_map": [],
        })

    # Cue intersections -> whole cues or legal fragments.
    cue_fragments: Dict[str, List[Tuple[int, Dict[str, Any]]]] = {str(cue["source_cue_id"]): [] for cue in cues}
    for cue in cues:
        cue_id = str(cue["source_cue_id"])
        cue_start = int(cue["start_us"])
        cue_end = int(cue["end_us"])
        cue_words = _cue_words(cue)
        for scene_index, scene in enumerate(scenes):
            lo = max(cue_start, int(scene["start_us"]))
            hi = min(cue_end, int(scene["end_us"]))
            if lo >= hi:
                continue
            whole = lo == cue_start and hi == cue_end
            if whole:
                fragment_words = list(cue_words)
            else:
                fragment_words = [
                    word for word in cue_words
                    if _midpoint_in_span(word, lo, hi, closed_end=hi == cue_end)
                ]
                if not fragment_words:
                    raise contracts.ScenePlanError(
                        "COMPILE_INVALID",
                        f"Cue {cue_id} would be split into a fragment with no words.",
                        cue=cue_id,
                        start_us=lo,
                        end_us=hi,
                    )
            fragment = {
                "fragment_id": "",
                "source_cue_id": cue_id,
                "kind": "whole" if whole else "fragment",
                "start_us": lo,
                "end_us": hi,
                "text": _fragment_text(whole, str(cue["text"]), fragment_words),
                "source_word_ids": [word["source_word_id"] for word in fragment_words],
                "original_cue_start_us": cue_start,
                "original_cue_end_us": cue_end,
            }
            scene["source_fragments"].append(fragment)
            cue_fragments[cue_id].append((scene_index, fragment))

    for cue in cues:
        cue_id = str(cue["source_cue_id"])
        entries = cue_fragments[cue_id]
        if not entries:
            raise contracts.ScenePlanError(
                "COMPILE_INVALID",
                f"Cue {cue_id} is not covered by any scene.",
                cue=cue_id,
            )
        for ordinal, (_, fragment) in enumerate(entries, start=1):
            fragment["fragment_id"] = (
                f"f_{cue_id}_whole" if fragment["kind"] == "whole" else f"f_{cue_id}_p{ordinal}"
            )

    # Per-scene lyric text, notices, cue maps. A scene with no source fragment is an intentional
    # instrumental scene: it carries no fabricated lyric and no planner narrative fields.
    for index, scene in enumerate(scenes):
        fragments = scene["source_fragments"]
        if fragments:
            scene["lyric_text"] = "\n".join(fragment["text"] for fragment in fragments)
        else:
            scene["lyric_text"] = INSTRUMENTAL_LYRIC_TEXT
            scene["scene_kind"] = "instrumental"
        scene["notices"] = _build_notices(int(scene["duration_us"]), settings_cfg)
        if not fragments:
            scene["notices"].append({
                "code": "instrumental_scene",
                "message": "Intentional instrumental scene: no lyrics or singing; creative direction is determined later in Story Builder.",
            })
        scene["lyric_cue_map"] = [
            _cue_map_entry(fragment, int(scene["start_us"]), words_by_id)
            for fragment in fragments
        ]

    warnings: List[Dict[str, Any]] = []
    for scene in scenes:
        for notice in scene["notices"]:
            warnings.append({
                "code": notice["code"],
                "message": notice["message"],
                "scene_ordinal": int(scene["ordinal"]),
            })

    compiled = {
        "duration_us": duration_us,
        "terminal_cuts": catalog_data["terminal_cuts"],
        "boundaries": selected_cuts,
        "scenes": scenes,
        "warnings": warnings,
    }
    source_hash = contracts.source_snapshot_hash(snapshot)
    selection_hash_value = selection_hash(clean_selection)
    beats_hash = beats_sha256(catalog_data.get("beats_us") or [])
    planning_input = _planning_input_payload(
        source_hash,
        settings_cfg,
        bool(catalog_data["use_beats"]),
        beats_hash,
        str(catalog_data["catalog_hash"]),
        str(compiler_version),
    )
    planning_input_hash_value = _planning_input_hash(planning_input)
    compiled_hash_value = contracts.sha256_canonical(
        _compiled_hash_payload(compiled, str(compiler_version))
    )
    plan = {
        "schema_version": SCHEMA_VERSION,
        "plan_id": resolved_plan_id,
        "revision": resolved_revision,
        "compiler_version": str(compiler_version),
        "generation": copy.deepcopy(generation) if isinstance(generation, dict) else {},
        "context": _build_plan_context(context),
        "source_snapshot": copy.deepcopy(snapshot),
        "planning_input": planning_input,
        "hashes": {
            "source_snapshot_hash": source_hash,
            "planning_input_hash": planning_input_hash_value,
            "selection_hash": selection_hash_value,
            "compiled_output_hash": compiled_hash_value,
            "plan_hash": _plan_hash(planning_input_hash_value, selection_hash_value, compiled_hash_value),
        },
        "selection": copy.deepcopy(clean_selection),
        "compiled": compiled,
        "status": str(status),
        "applied_at_ms": None,
        "applied_session_revision": None,
    }
    validate_compiled_plan(plan)
    return plan


# ----------------------------------------------------------------------------------------------------------------------
# Alternatives
# ----------------------------------------------------------------------------------------------------------------------

def _replacement_index(boundary_index: Any, selection: Dict[str, Any]) -> int:
    if isinstance(boundary_index, bool) or not isinstance(boundary_index, int):
        raise contracts.ScenePlanError("COMPILE_INVALID", "boundary_index must be an integer.", field="boundary_index")
    if boundary_index < 0 or boundary_index >= len(selection["cut_ids"]):
        raise contracts.ScenePlanError(
            "COMPILE_INVALID",
            f"boundary_index {boundary_index} is outside the {len(selection['cut_ids'])} internal boundaries.",
            field="boundary_index",
            boundary_index=boundary_index,
        )
    return boundary_index


def compile_with_alternative(
    snapshot: Dict[str, Any],
    settings: Any = None,
    beats: Any = None,
    selection: Any = None,
    boundary_index: Any = None,
    replacement_cut_id: Any = None,
    compiler_version: str = COMPILER_VERSION,
    *,
    catalog: Optional[Dict[str, Any]] = None,
    plan_id: Any = None,
    revision: Any = None,
    generation: Optional[Dict[str, Any]] = None,
    context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Replace one boundary and recompile the whole plan; zero LLM work, full revalidation."""
    catalog_data = catalog if catalog is not None else build_legal_catalog(snapshot, settings, beats)
    clean_selection = validate_selection(selection, catalog_data)
    index = _replacement_index(boundary_index, clean_selection)
    replacement = str(replacement_cut_id or "")
    lookup = _catalog_lookup(catalog_data)
    cut = lookup.get(replacement)
    if cut is None:
        raise contracts.ScenePlanError(
            "COMPILE_INVALID",
            f"Unknown alternative cut id {replacement!r}.",
            field="replacement_cut_id",
            cut_id=replacement,
        )
    if cut.get("terminal"):
        raise contracts.ScenePlanError(
            "COMPILE_INVALID",
            f"Alternative cut {replacement!r} is terminal and cannot be selected.",
            field="replacement_cut_id",
            cut_id=replacement,
        )
    alternative_selection = {"cut_ids": list(clean_selection["cut_ids"])}
    alternative_selection["cut_ids"][index] = replacement
    return compile_plan(
        snapshot,
        settings,
        beats,
        alternative_selection,
        compiler_version,
        catalog=catalog_data,
        plan_id=plan_id,
        revision=revision,
        generation=generation,
        context=context,
    )


def list_alternatives(
    snapshot: Dict[str, Any],
    settings: Any = None,
    beats: Any = None,
    selection: Any = None,
    boundary_index: Any = None,
    compiler_version: str = COMPILER_VERSION,
    *,
    catalog: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """List legal catalog cuts strictly between a boundary's neighbours with full recompile validity.

    No LLM call and no mutation of the supplied selection or any stored plan. Each invalid candidate
    carries the exact compiler reason.
    """
    catalog_data = catalog if catalog is not None else build_legal_catalog(snapshot, settings, beats)
    clean_selection = validate_selection(selection, catalog_data)
    index = _replacement_index(boundary_index, clean_selection)
    selected_ids = clean_selection["cut_ids"]
    lookup = _catalog_lookup(catalog_data)
    current_cut = lookup[selected_ids[index]]
    previous_cut = lookup[TERMINAL_START_ID] if index == 0 else lookup[selected_ids[index - 1]]
    next_cut = lookup[TERMINAL_END_ID] if index == len(selected_ids) - 1 else lookup[selected_ids[index + 1]]
    previous_time = int(previous_cut["time_us"])
    next_time = int(next_cut["time_us"])
    alternatives: List[Dict[str, Any]] = []
    for cut in catalog_data.get("cuts") or []:
        time_us = int(cut["time_us"])
        if not (previous_time < time_us < next_time):
            continue
        if cut["cut_id"] == current_cut["cut_id"]:
            continue
        try:
            plan = compile_with_alternative(
                snapshot,
                settings,
                beats,
                clean_selection,
                index,
                cut["cut_id"],
                compiler_version,
                catalog=catalog_data,
            )
        except contracts.ScenePlanError as exc:
            alternatives.append({
                "cut_id": cut["cut_id"],
                "time_us": time_us,
                "kinds": list(cut.get("kinds") or []),
                "valid": False,
                "reason": str(exc),
                "code": exc.code,
                "details": dict(exc.details),
            })
            continue
        alternatives.append({
            "cut_id": cut["cut_id"],
            "time_us": time_us,
            "kinds": list(cut.get("kinds") or []),
            "valid": True,
            "reason": "",
            "code": "",
            "details": {},
            "plan_hash": plan["hashes"]["plan_hash"],
        })
    return {
        "boundary_index": index,
        "current_cut_id": current_cut["cut_id"],
        "previous_cut_id": previous_cut["cut_id"],
        "next_cut_id": next_cut["cut_id"],
        "alternatives": alternatives,
    }


# ----------------------------------------------------------------------------------------------------------------------
# Invariant validation
# ----------------------------------------------------------------------------------------------------------------------

def _expected_notice_codes(duration_us: int, settings: Dict[str, int], *, instrumental: bool = False) -> List[str]:
    codes: List[str] = []
    if duration_us < settings["min_us"]:
        codes.append("below_min")
    if duration_us > settings["target_us"] and duration_us <= settings["hard_max_us"]:
        codes.append("above_target")
    if instrumental:
        codes.append("instrumental_scene")
    return codes


def _plan_error(message: str, **details: Any) -> contracts.ScenePlanError:
    return contracts.ScenePlanError("COMPILE_INVALID", message, **details)


def validate_compiled_plan(
    plan: Dict[str, Any],
    expected_source_snapshot_hash: Optional[str] = None,
) -> bool:
    """Run the deterministic invariants over a compiled plan; raise on the first failure.

    Covers Architecture §9 invariants 2–7 and 9, plus hash self-consistency and an optional source
    freshness comparison. Invariant 8 (determinism) is a repeat-compilation property, and invariant
    10 (explicit apply gate) is enforced by the caller that stores/applies the plan; this validator
    never mutates the plan.
    """
    if not isinstance(plan, dict):
        raise _plan_error("The compiled plan is not an object.")
    snapshot = plan.get("source_snapshot")
    if not isinstance(snapshot, dict):
        raise _plan_error("The compiled plan has no source snapshot.")
    duration_us = _snapshot_duration_us(snapshot)
    compiled = plan.get("compiled")
    if not isinstance(compiled, dict):
        raise _plan_error("The compiled plan has no compiled section.")
    if int(compiled.get("duration_us") or 0) != duration_us:
        raise _plan_error("The compiled duration does not match the source snapshot.", field="compiled.duration_us")
    settings = plan.get("planning_input", {}).get("settings")
    if not isinstance(settings, dict) or not all(isinstance(settings.get(key), int) for key in ("min_us", "target_us", "hard_max_us")):
        raise _plan_error("The compiled plan has no canonical duration settings.", field="planning_input.settings")
    scenes = compiled.get("scenes")
    if not isinstance(scenes, list) or not scenes:
        raise _plan_error("The compiled plan has no scenes.", field="compiled.scenes")
    boundaries = compiled.get("boundaries")
    if not isinstance(boundaries, list):
        raise _plan_error("The compiled plan has no boundaries list.", field="compiled.boundaries")
    terminal_cuts = compiled.get("terminal_cuts")
    if not isinstance(terminal_cuts, list) or len(terminal_cuts) != 2:
        raise _plan_error("The compiled plan has no terminal cuts.", field="compiled.terminal_cuts")
    terminal_by_id = {str(cut.get("cut_id")): cut for cut in terminal_cuts}
    if terminal_by_id.get(TERMINAL_START_ID, {}).get("time_us") != 0:
        raise _plan_error("The terminal start cut is not at 0.", field="terminal_cuts")
    if int(terminal_by_id.get(TERMINAL_END_ID, {}).get("time_us") or -1) != duration_us:
        raise _plan_error("The terminal end cut is not at the audio duration.", field="terminal_cuts")
    selection = plan.get("selection")
    if not isinstance(selection, dict) or not isinstance(selection.get("cut_ids"), list):
        raise _plan_error("The compiled plan has no selection.", field="selection")
    clean_selection = validate_selection(
        {"cut_ids": selection.get("cut_ids")},
        {"cuts": [dict(cut) for cut in boundaries], "terminal_cuts": terminal_cuts},
    )
    if [str(cut.get("cut_id")) for cut in boundaries] != clean_selection["cut_ids"]:
        raise _plan_error("The selection cut_ids do not match the compiled boundaries.", field="selection.cut_ids")

    # Shared, positive, contiguous scene intervals.
    previous_end: Optional[int] = None
    for position, scene in enumerate(scenes):
        ordinal = position + 1
        if scene.get("ordinal") != ordinal:
            raise _plan_error("Scene ordinals are not contiguous.", ordinal=ordinal)
        start_us = scene.get("start_us")
        end_us = scene.get("end_us")
        if isinstance(start_us, bool) or not isinstance(start_us, int) or isinstance(end_us, bool) or not isinstance(end_us, int):
            raise _plan_error("A scene has non-integer times.", ordinal=ordinal)
        if end_us <= start_us:
            raise _plan_error("A scene has no positive duration.", ordinal=ordinal)
        if end_us - start_us < MIN_SCENE_PRESENTATION_US:
            raise contracts.ScenePlanError(
                "SCENE_TOO_SHORT",
                f"Scene {ordinal} lasts {end_us - start_us} us, below the {MIN_SCENE_PRESENTATION_US} us minimum the millisecond scene SRT can present without collapsing.",
                ordinal=ordinal,
                duration_us=end_us - start_us,
                minimum_us=MIN_SCENE_PRESENTATION_US,
            )
        if int(scene.get("duration_us") or -1) != end_us - start_us:
            raise _plan_error("A scene duration does not equal end - start.", ordinal=ordinal)
        narrative = sorted(key for key in ("intent", "rationale", "narrative", "purpose") if key in scene)
        if narrative:
            raise _plan_error(
                "A compiled scene contains planner narrative fields; Story Builder owns that text.",
                ordinal=ordinal,
                fields=narrative,
            )
        if scene.get("label") != f"Scene {ordinal}":
            raise _plan_error("A scene label is not the neutral deterministic label.", ordinal=ordinal)
        if previous_end is not None and start_us != previous_end:
            raise _plan_error(
                "Adjacent scenes do not share the identical boundary.",
                ordinal=ordinal,
                previous_end_us=previous_end,
                start_us=start_us,
            )
        previous_end = end_us
    if int(scenes[0]["start_us"]) != 0:
        raise _plan_error("The first scene does not start at 0.")
    if int(scenes[-1]["end_us"]) != duration_us:
        raise _plan_error("The last scene does not end at the audio duration.")

    # Boundary chain and ordered cuts.
    previous_time = 0
    for position, cut in enumerate(boundaries):
        time_us = cut.get("time_us")
        if isinstance(time_us, bool) or not isinstance(time_us, int):
            raise _plan_error("A compiled boundary has no integer time.", boundary=position)
        if not (0 < time_us < duration_us):
            raise _plan_error("A compiled boundary is not a legal internal cut.", boundary=position)
        if time_us <= previous_time:
            raise _plan_error("Compiled boundaries are not strictly increasing.", boundary=position)
        previous_time = time_us
    if scenes[0].get("start_cut_id") != TERMINAL_START_ID:
        raise _plan_error("The first scene does not start at the terminal start cut.")
    if scenes[-1].get("end_cut_id") != TERMINAL_END_ID:
        raise _plan_error("The last scene does not end at the terminal end cut.")
    for position, scene in enumerate(scenes[:-1]):
        if scene.get("end_cut_id") != boundaries[position].get("cut_id"):
            raise _plan_error("A scene end cut does not match the compiled boundary.", ordinal=position + 1)
    for position, scene in enumerate(scenes[1:], start=1):
        if scene.get("start_cut_id") != boundaries[position - 1].get("cut_id"):
            raise _plan_error("A scene start cut does not match the compiled boundary.", ordinal=position + 1)

    cues = _source_cues(snapshot)
    cue_by_id = {str(cue["source_cue_id"]): cue for cue in cues}
    word_by_id: Dict[str, Dict[str, Any]] = {}
    for cue in cues:
        for word in _cue_words(cue):
            if int(word["start_us"]) < 0 or int(word["end_us"]) > duration_us:
                raise _plan_error(
                    "A source word extends outside the audio duration.",
                    cue=cue.get("source_cue_id"),
                    word=word.get("source_word_id"),
                )
            word_by_id[word["source_word_id"]] = word

    # No boundary strictly inside a recorded word.
    for cut in boundaries:
        for word in word_by_id.values():
            if int(word["start_us"]) < int(cut["time_us"]) < int(word["end_us"]):
                raise _plan_error(
                    "A compiled boundary lies strictly inside a recorded word.",
                    cut_id=cut.get("cut_id"),
                    word_id=word["source_word_id"],
                )

    seen_word_ids: Dict[str, str] = {}
    cue_fragments: Dict[str, List[Tuple[int, Dict[str, Any]]]] = {cue_id: [] for cue_id in cue_by_id}
    for scene_index, scene in enumerate(scenes):
        ordinal = scene_index + 1
        fragments = scene.get("source_fragments")
        cue_map = scene.get("lyric_cue_map")
        if not isinstance(fragments, list) or not isinstance(cue_map, list):
            raise _plan_error("A scene has no source fragments or cue map.", ordinal=ordinal)
        instrumental = not fragments
        if len(cue_map) != len(fragments):
            raise _plan_error("A scene's cue map does not match its fragments.", ordinal=ordinal)
        if instrumental:
            if scene.get("scene_kind") != "instrumental":
                raise _plan_error("An instrumental scene is missing its instrumental kind.", ordinal=ordinal)
            if scene.get("lyric_text") != INSTRUMENTAL_LYRIC_TEXT:
                raise _plan_error("An instrumental scene must use the canonical instrumental marker.", ordinal=ordinal)
        else:
            if scene.get("scene_kind") == "instrumental":
                raise _plan_error("A scene with fragments is marked instrumental.", ordinal=ordinal)
            if scene.get("lyric_text") != "\n".join(str(fragment.get("text") or "") for fragment in fragments):
                raise _plan_error("A scene's lyric text does not match its fragments.", ordinal=ordinal)
        for fragment_index, fragment in enumerate(fragments):
            cue_id = str(fragment.get("source_cue_id") or "")
            cue = cue_by_id.get(cue_id)
            if cue is None:
                raise _plan_error("A fragment names an unknown source cue.", ordinal=ordinal, cue=cue_id)
            kind = fragment.get("kind")
            if kind not in ("whole", "fragment"):
                raise _plan_error("A fragment has an invalid kind.", ordinal=ordinal, cue=cue_id)
            fragment_start = fragment.get("start_us")
            fragment_end = fragment.get("end_us")
            if (
                isinstance(fragment_start, bool) or not isinstance(fragment_start, int)
                or isinstance(fragment_end, bool) or not isinstance(fragment_end, int)
                or fragment_end <= fragment_start
            ):
                raise _plan_error("A fragment has invalid times.", ordinal=ordinal, cue=cue_id)
            cue_start = int(cue["start_us"])
            cue_end = int(cue["end_us"])
            if fragment_start < cue_start or fragment_end > cue_end:
                raise _plan_error("A fragment extends outside its source cue.", ordinal=ordinal, cue=cue_id)
            if fragment.get("original_cue_start_us") != cue_start or fragment.get("original_cue_end_us") != cue_end:
                raise _plan_error("A fragment does not record its original cue range.", ordinal=ordinal, cue=cue_id)
            cue_words = _cue_words(cue)
            if kind == "whole":
                if fragment_start != cue_start or fragment_end != cue_end:
                    raise _plan_error("A whole fragment does not cover its cue.", ordinal=ordinal, cue=cue_id)
                expected_words = [word["source_word_id"] for word in cue_words]
                expected_text = str(cue["text"])
            else:
                if fragment_start == cue_start and fragment_end == cue_end:
                    raise _plan_error("A fragment kind does not cover a whole cue.", ordinal=ordinal, cue=cue_id)
                expected_words = [
                    word["source_word_id"] for word in cue_words
                    if _midpoint_in_span(word, fragment_start, fragment_end, closed_end=fragment_end == cue_end)
                ]
                expected_text = " ".join(
                    word_by_id[word_id]["text"] for word_id in expected_words
                )
            source_word_ids = fragment.get("source_word_ids")
            if not isinstance(source_word_ids, list) or source_word_ids != expected_words:
                raise _plan_error("A fragment's word ids do not match its source interval.", ordinal=ordinal, cue=cue_id)
            if fragment.get("text") != expected_text:
                raise _plan_error("A fragment's text does not derive from the approved source.", ordinal=ordinal, cue=cue_id)
            for word_id in source_word_ids:
                if word_id in seen_word_ids:
                    raise _plan_error(
                        "A word appears in more than one fragment.",
                        ordinal=ordinal,
                        cue=cue_id,
                        word=word_id,
                    )
                if word_id not in word_by_id:
                    raise _plan_error("A fragment names an unknown word.", ordinal=ordinal, word=word_id)
                word = word_by_id[word_id]
                if int(word["start_us"]) < int(scene["start_us"]) or int(word["end_us"]) > int(scene["end_us"]):
                    raise _plan_error("A fragment word extends outside its compiled scene.", ordinal=ordinal, word=word_id)
                seen_word_ids[word_id] = cue_id
            cue_fragments[cue_id].append((scene_index, fragment))
            _validate_cue_map_entry(cue_map[fragment_index], fragment, scene, word_by_id, ordinal)

    for cue_id, entries in cue_fragments.items():
        cue = cue_by_id[cue_id]
        cue_word_ids = [word["source_word_id"] for word in _cue_words(cue)]
        if not entries:
            raise _plan_error("A source cue is not represented by any fragment.", cue=cue_id)
        ordered = [fragment for _, fragment in sorted(entries, key=lambda item: item[0])]
        if len(ordered) == 1 and ordered[0].get("kind") == "whole":
            if ordered[0].get("source_word_ids") != cue_word_ids:
                raise _plan_error("A whole fragment does not include every cue word.", cue=cue_id)
            continue
        if any(fragment.get("kind") == "whole" for fragment in ordered):
            raise _plan_error("A split cue also has a whole fragment.", cue=cue_id)
        if ordered[0].get("start_us") != int(cue["start_us"]) or ordered[-1].get("end_us") != int(cue["end_us"]):
            raise _plan_error("Split fragments do not cover the whole cue.", cue=cue_id)
        for left, right in zip(ordered, ordered[1:]):
            if left.get("end_us") != right.get("start_us"):
                raise _plan_error("Split fragments are not contiguous.", cue=cue_id)
        combined: List[str] = []
        for fragment in ordered:
            combined.extend(fragment.get("source_word_ids") or [])
        if combined != cue_word_ids:
            raise _plan_error("Split fragments do not partition the cue words in order.", cue=cue_id)

    # Beat alignment, notices, hard maximum.
    for scene_index, scene in enumerate(scenes):
        start_cut = terminal_by_id[TERMINAL_START_ID] if scene_index == 0 else boundaries[scene_index - 1]
        end_cut = terminal_by_id[TERMINAL_END_ID] if scene_index == len(scenes) - 1 else boundaries[scene_index]
        if scene.get("beat_alignment") != _beat_alignment(start_cut, end_cut):
            raise _plan_error("A scene's beat alignment does not match its boundary cuts.", ordinal=scene_index + 1)
        duration = int(scene["duration_us"])
        if duration > int(settings["hard_max_us"]):
            raise contracts.ScenePlanError(
                "HARD_MAX_EXCEEDED",
                f"Scene {scene_index + 1} lasts {contracts.us_to_display_seconds(duration, 3)}s, above the "
                f"{contracts.us_to_display_seconds(settings['hard_max_us'], 3)}s hard maximum.",
                scene_ordinal=scene_index + 1,
                duration_us=duration,
                hard_max_us=int(settings["hard_max_us"]),
                start_cut_id=scene.get("start_cut_id"),
                end_cut_id=scene.get("end_cut_id"),
            )
        notices = scene.get("notices")
        if not isinstance(notices, list):
            raise _plan_error("A scene has no notices list.", ordinal=scene_index + 1)
        actual_codes = [str(notice.get("code")) for notice in notices if isinstance(notice, dict)]
        if actual_codes != _expected_notice_codes(duration, settings, instrumental=not scene.get("source_fragments")):
            raise _plan_error("A scene's notices are not honest.", ordinal=scene_index + 1)

    # Hash self-consistency.
    hashes = plan.get("hashes")
    if not isinstance(hashes, dict):
        raise _plan_error("The plan has no hashes object.", field="hashes")
    source_hash = contracts.source_snapshot_hash(snapshot)
    if expected_source_snapshot_hash is not None and str(expected_source_snapshot_hash) != source_hash:
        raise contracts.ScenePlanError(
            "SOURCE_CHANGED",
            "The plan's source snapshot no longer matches the current approved source.",
            field="source_snapshot_hash",
        )
    if hashes.get("source_snapshot_hash") != source_hash:
        raise _plan_error("The plan's source snapshot hash is wrong.", field="hashes.source_snapshot_hash")
    expected_selection_hash = selection_hash(clean_selection)
    if hashes.get("selection_hash") != expected_selection_hash:
        raise _plan_error("The plan's selection hash is wrong.", field="hashes.selection_hash")
    planning_input = plan.get("planning_input")
    if not isinstance(planning_input, dict):
        raise _plan_error("The plan has no planning input.", field="planning_input")
    expected_planning_input_hash = _planning_input_hash({
        "source_snapshot_hash": source_hash,
        "settings": planning_input.get("settings"),
        "use_beats": bool(planning_input.get("use_beats")),
        "beats_sha256": str(planning_input.get("beats_sha256") or ""),
        "catalog_hash": str(planning_input.get("catalog_hash") or ""),
        "compiler_version": str(planning_input.get("compiler_version") or ""),
    })
    if hashes.get("planning_input_hash") != expected_planning_input_hash:
        raise _plan_error("The plan's planning input hash is wrong.", field="hashes.planning_input_hash")
    expected_compiled_hash = contracts.sha256_canonical(
        _compiled_hash_payload(compiled, str(plan.get("compiler_version") or COMPILER_VERSION))
    )
    if hashes.get("compiled_output_hash") != expected_compiled_hash:
        raise _plan_error("The plan's compiled output hash is wrong.", field="hashes.compiled_output_hash")
    expected_plan_hash = _plan_hash(
        expected_planning_input_hash,
        expected_selection_hash,
        expected_compiled_hash,
    )
    if hashes.get("plan_hash") != expected_plan_hash:
        raise _plan_error("The plan hash is wrong.", field="hashes.plan_hash")
    return True


def _validate_cue_map_entry(
    entry: Any,
    fragment: Dict[str, Any],
    scene: Dict[str, Any],
    word_by_id: Dict[str, Dict[str, Any]],
    ordinal: int,
) -> None:
    if not isinstance(entry, dict):
        raise _plan_error("A cue map entry is not an object.", ordinal=ordinal)
    if entry.get("type") != "vocal":
        raise _plan_error("A compiled cue map entry is not a vocal row.", ordinal=ordinal)
    if entry.get("text") != fragment.get("text"):
        raise _plan_error("A cue map entry's text does not match its fragment.", ordinal=ordinal)
    if entry.get("source_cue_id") != fragment.get("source_cue_id"):
        raise _plan_error("A cue map entry's source cue does not match its fragment.", ordinal=ordinal)
    if entry.get("source_fragment_id") != fragment.get("fragment_id"):
        raise _plan_error("A cue map entry's fragment id does not match.", ordinal=ordinal)
    if entry.get("source_word_ids") != fragment.get("source_word_ids"):
        raise _plan_error("A cue map entry's word ids do not match its fragment.", ordinal=ordinal)
    if entry.get("singer_id") != "" or entry.get("singer_name") != "":
        raise _plan_error("A compiled cue map entry has a singer assignment.", ordinal=ordinal)
    scene_start = int(scene["start_us"])
    expected_start_us = int(fragment["start_us"]) - scene_start
    expected_end_us = int(fragment["end_us"]) - scene_start
    if entry.get("start_us") != expected_start_us or entry.get("end_us") != expected_end_us:
        raise _plan_error("A cue map entry's relative microsecond range is wrong.", ordinal=ordinal)
    if expected_start_us < 0 or expected_end_us > int(scene["end_us"]) - int(scene["start_us"]):
        raise _plan_error("A cue map entry extends outside its compiled scene.", ordinal=ordinal)
    expected_start = round(expected_start_us / US_PER_SECOND, 6)
    expected_end = round(expected_end_us / US_PER_SECOND, 6)
    if entry.get("start") != expected_start or entry.get("end") != expected_end:
        raise _plan_error("A cue map entry's relative seconds are wrong.", ordinal=ordinal)
    word_entries = entry.get("words")
    if not isinstance(word_entries, list) or len(word_entries) != len(fragment.get("source_word_ids") or []):
        raise _plan_error("A cue map entry's word list does not match its fragment.", ordinal=ordinal)
    for index, word_id in enumerate(fragment.get("source_word_ids") or []):
        word = word_by_id[word_id]
        word_entry = word_entries[index]
        expected_word_start_us = int(word["start_us"]) - scene_start
        expected_word_end_us = int(word["end_us"]) - scene_start
        if (
            word_entry.get("source_word_id") != word_id
            or word_entry.get("text") != word["text"]
            or word_entry.get("start_us") != expected_word_start_us
            or word_entry.get("end_us") != expected_word_end_us
            or word_entry.get("start") != round(expected_word_start_us / US_PER_SECOND, 6)
            or word_entry.get("end") != round(expected_word_end_us / US_PER_SECOND, 6)
        ):
            raise _plan_error("A cue map word entry is not derived from its source word.", ordinal=ordinal, word=word_id)
        if expected_word_start_us < 0 or expected_word_end_us > int(scene["end_us"]) - int(scene["start_us"]):
            raise _plan_error("A cue map word entry extends outside its compiled scene.", ordinal=ordinal, word=word_id)
    expected_vocal_start_us = word_entries[0]["start_us"] if word_entries else None
    expected_vocal_end_us = word_entries[-1]["end_us"] if word_entries else None
    if entry.get("vocal_start_us") != expected_vocal_start_us or entry.get("vocal_end_us") != expected_vocal_end_us:
        raise _plan_error("A cue map entry's vocal span is wrong.", ordinal=ordinal)
    expected_vocal_start = word_entries[0]["start"] if word_entries else None
    expected_vocal_end = word_entries[-1]["end"] if word_entries else None
    if entry.get("vocal_start") != expected_vocal_start or entry.get("vocal_end") != expected_vocal_end:
        raise _plan_error("A cue map entry's vocal display span is wrong.", ordinal=ordinal)
