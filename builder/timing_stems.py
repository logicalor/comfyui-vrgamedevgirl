"""Vocal timing stems: extra vocal/instrumental stems that only supply lyric timing.

The main project audio stays the render and final-mux source. A timing stem is a separate upload
(usually the vocal stem of the same song). Each stem is transcribed with the existing timestamped
Stable-ts workflow and large-v3 against the same reference lyrics, and produces an SRT plus the
word-timing JSON. The timing is always labelled estimated; the person reviews and approves it, and
may take one line from one stem and the next line from another.

Files live in ``<project>/project_audio/timing_stems/``. The manifest is
``timing_stems.json``; one folder per stem holds the uploaded audio, its generated SRT and the
word-timing JSON. Approval writes ``approved_timing.srt`` / ``approved_timing.json`` plus the
approval-bound ``approved_words.json`` sidecar: the exact per-cue word snapshot, its SHA-256 and a
content-derived ``approval_revision`` recorded in the manifest approval. The SRT, the readable JSON,
the word snapshot and the manifest are replaced together; a failed write restores the previous bytes.

Generation, the unified line editor and refinement write only their own stem files; the planner's
``load_planned_source`` reads the approval and word snapshot without ever mutating them.

One saved lyric line can also be refined locally: a padded crop of that stem is transcribed with the
same reference line, mapped back onto the full-song timeline, and only that cue and word segment are
replaced. The original and refined times are reported, and the result stays estimated; a difference
over 0.15 s is a review conflict.

The unified line editor saves the complete edited lyric list at once (:func:`save_timing_lines`): the
SRT revision it opened is re-checked, the cue count and 1-based indices must still match, and the SRT,
word payload and manifest are written together. Word segments are touched only through their recorded
line index; a changed text keeps the old word times and warns instead of pretending alignment, and a
start move or a changed duration shifts or scales those times as ``manual_shift`` / ``manual_scaled``.

Applying an approved SRT is explicit: it either creates scenes through the Builder's existing SRT
import (``builder.audio._save_project_srt`` / ``_parse_srt_segments``), or moves existing scene
boundaries onto the approved cues. Existing scene content, prompts, references and the main audio
are never changed by this module.

Pure Python: no ComfyUI, torch or aiohttp imports. ``builder.audio`` is imported only inside
:func:`apply_approved_timing`, so tests and tools can read the manifest without ComfyUI running. The
optional WhisperX alignment helper (``general/whisperx_alignment.py``) is imported only inside
:func:`whisperx_refine_candidate`, so a host without torch/whisperx still loads this module. The opt-in
Silero VAD crop selector (``general/vad_crop_selector.py``) is imported only when a candidate request sets
``vad_guided``, so no torch or Silero import happens at Builder import time.
"""

import base64
import functools
import hashlib
import json
import math
import os
import re
import secrets
import shutil
import subprocess
import tempfile
import threading
import time
import wave
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Tuple

from . import scene_plan_snapshot

FOLDER_PARTS = ("project_audio", "timing_stems")
MANIFEST_NAME = "timing_stems.json"
APPROVED_SRT_NAME = "approved_timing.srt"
APPROVED_JSON_NAME = "approved_timing.json"
APPROVED_WORDS_NAME = "approved_words.json"
ROLES = ("lead_vocal", "backing_vocal", "instrumental", "other")
DEFAULT_ROLE = "lead_vocal"
REVIEW_STATUSES = ("no_timing", "needs_review", "approved", "error")
MODEL_NAME = "large-v3"
MODEL_OPTIONS = ("large-v3", "large-v2", "medium", "small", "base", "tiny")
ENGINE = "stable-ts"
ESTIMATED_NOTE = "Estimated from Stable-ts word timings. Review and approve before applying."
REFINEMENT_ENGINES = ("stable-ts", "whisperx")
WHISPERX_ENGINE = "whisperx"
WHISPERX_ALIGNMENT_MODEL = "WAV2VEC2_ASR_BASE_960H"
WHISPERX_ALIGNMENT_LANGUAGE = "en"
WHISPERX_ESTIMATED_NOTE = (
    "Estimated from WhisperX wav2vec2 phoneme alignment of the exact saved lyric line. "
    "Manual candidates are the default: each one is accepted or rejected line by line. The optional "
    "auto-accept path applies a candidate only when it passes the backend quality gate and holds the rest for "
    "review; neither path approves timing, applies scenes or renders."
)
# Score thresholds only produce warnings. The calibration run on a singing stem produced good words near
# 0.50-0.67, so a single low word is a review hint, not a rejection; an overall low mean is the stronger
# signal that the aligner locked onto the wrong phrase.
WHISPERX_LOW_WORD_SCORE = 0.5
WHISPERX_LOW_MEAN_WORD_SCORE = 0.6
WHISPERX_MIN_WORD_SCORE = 0.3
WHISPERX_MAX_SCORE_WORDS = 8
# Automatic acceptance is stricter than the review warnings: every word must carry a score, the mean
# must reach 0.60 and no word may fall below 0.30. A single word in the 0.30-0.49 range stays a warning
# as long as the mean is at least 0.60 (a mean 0.624 / lowest 0.484 candidate may be accepted), and a
# long internal gap is never a hard failure on its own because a sung line may legitimately pause.
WHISPERX_AUTO_MIN_MEAN_WORD_SCORE = 0.6
WHISPERX_AUTO_MIN_WORD_SCORE = 0.3
WORD_BOUNDARY_TOLERANCE_SECONDS = 0.15
CUE_EPSILON = 0.001
MAIN_AUDIO_DURATION_TOLERANCE_SECONDS = 0.001
REFINE_DEFAULT_PADDING_SECONDS = 0.5
REFINE_MIN_PADDING_SECONDS = 0.25
REFINE_MAX_PADDING_SECONDS = 1.0
REFINE_CROP_TOLERANCE_SECONDS = 0.02
MAX_STEM_BYTES = 512 * 1024 * 1024
AUDIO_EXTENSIONS = (".wav", ".mp3", ".flac", ".m4a", ".ogg")
APPLY_MODES = ("create", "realign")


# ----------------------------------------------------------------------------------------------------------------------
# Small file helpers. The module stays free of the ComfyUI package so a plain Python test can load it.
# ----------------------------------------------------------------------------------------------------------------------

def _atomic_write_text(path: str, text: str) -> None:
    """Replace one file atomically, leaving the previous file intact on error."""
    target = os.path.abspath(path)
    os.makedirs(os.path.dirname(target), exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{os.path.basename(target)}.", suffix=".tmp", dir=os.path.dirname(target))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def _atomic_write_json(path: str, value: Any) -> None:
    _atomic_write_text(path, json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def _read_json(path: str, default: Any) -> Any:
    if not os.path.isfile(path):
        return default
    with open(path, "r", encoding="utf-8-sig") as handle:
        return json.load(handle)


# ----------------------------------------------------------------------------------------------------------------------
# Per-project serialization. Refinement and approval both mutate the manifest and the stem SRT, so a shared
# re-entrant lock keeps their read-compute-write cycles from interleaving. The lock is process-local; a
# revision check inside approval also refuses to commit if another process changed the sources meanwhile.
# ----------------------------------------------------------------------------------------------------------------------

_PROJECT_LOCKS: Dict[str, threading.RLock] = {}
_PROJECT_LOCKS_GUARD = threading.Lock()


def _project_lock(project: str) -> threading.RLock:
    key = os.path.normcase(os.path.realpath(project))
    with _PROJECT_LOCKS_GUARD:
        lock = _PROJECT_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _PROJECT_LOCKS[key] = lock
        return lock


def _locked_timing_operation(operation):
    """Serialize one manifest/SRT mutation on its project lock."""

    @functools.wraps(operation)
    def wrapper(payload=None, *args, **kwargs):
        data = payload if isinstance(payload, dict) else {}
        project = _project_folder(data.get("project_folder"))
        with _project_lock(project):
            return operation(payload, *args, **kwargs)

    return wrapper


# ----------------------------------------------------------------------------------------------------------------------
# SRT parsing, formatting and validation
# ----------------------------------------------------------------------------------------------------------------------

def format_srt_time(seconds: Any) -> str:
    """``hh:mm:ss,mmm`` for one time in seconds (mirrors builder.audio._format_srt_time)."""
    total_ms = max(0, int(round(float(seconds or 0) * 1000)))
    hours = total_ms // 3600000
    total_ms %= 3600000
    minutes = total_ms // 60000
    total_ms %= 60000
    secs = total_ms // 1000
    millis = total_ms % 1000
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def parse_srt_time(text: Any) -> float:
    match = re.match(r"^\s*(\d+):(\d+):(\d+)[,.](\d+)\s*$", str(text or ""))
    if not match:
        raise ValueError(f"Invalid SRT time: {text}")
    hours, minutes, seconds, millis = [int(part) for part in match.groups()]
    return hours * 3600 + minutes * 60 + seconds + millis / 1000.0


def normalize_reference_lyrics(text: Any) -> str:
    """The reference lyrics with blank lines and trailing spaces removed, so the same lyrics hash the same."""
    return "\n".join(line.strip() for line in str(text or "").replace("\r\n", "\n").replace("\r", "\n").split("\n") if line.strip())


def reference_lyrics_hash(text: Any) -> str:
    normalized = normalize_reference_lyrics(text)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest() if normalized else ""


def normalize_cue_text(text: Any) -> str:
    """Word-only form of one lyric line, for comparing two stems' timing of the same reference line."""
    return " ".join(re.findall(r"\w+", str(text or "").casefold(), flags=re.UNICODE))


def parse_srt_cues(srt_text: Any) -> List[Dict[str, Any]]:
    """Every timing block as ``{index, start, end, text}``. Text is the cue's own lines, joined."""
    blocks = re.split(r"\n\s*\n", str(srt_text or "").strip(), flags=re.MULTILINE)
    cues: List[Dict[str, Any]] = []
    for block in blocks:
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        if not lines:
            continue
        timing_index = next((idx for idx, line in enumerate(lines) if "-->" in line), -1)
        if timing_index < 0:
            continue
        left, right = [part.strip() for part in lines[timing_index].split("-->", 1)]
        text = " ".join(lines[timing_index + 1:]).strip()
        cues.append({
            "index": len(cues) + 1,
            "start": parse_srt_time(left),
            "end": parse_srt_time(right),
            "text": text,
        })
    cues.sort(key=lambda cue: (cue["start"], cue["end"]))
    for position, cue in enumerate(cues, start=1):
        cue["index"] = position
    return cues


def format_srt_cues(cues: List[Dict[str, Any]]) -> str:
    lines: List[str] = []
    for position, cue in enumerate(cues, start=1):
        start = float(cue.get("start") or 0)
        end = float(cue.get("end") or 0)
        text = str(cue.get("text") or "").strip() or f"Line {position}"
        lines.extend([str(position), f"{format_srt_time(start)} --> {format_srt_time(end)}", text, ""])
    return "\n".join(lines).strip() + "\n"


def validate_cues(cues: List[Dict[str, Any]], duration: Optional[float] = None) -> Dict[str, Any]:
    """Problems that make cues unusable, and warnings that do not.

    A usable cue has finite times, ends after it starts, and does not overlap the previous cue.
    Cues must also be supplied in increasing time order. Nothing is repaired or reordered.
    """
    problems: List[str] = []
    warnings: List[str] = []
    previous_end: Optional[float] = None
    if not isinstance(cues, list) or not cues:
        return {"ok": False, "problems": ["The SRT has no timing cues."], "warnings": warnings}
    for position, cue in enumerate(cues, start=1):
        label = f"Cue {position}"
        try:
            start = float(cue.get("start"))
            end = float(cue.get("end"))
        except (TypeError, ValueError):
            problems.append(f"{label} has a missing or non-numeric time.")
            continue
        if not (math.isfinite(start) and math.isfinite(end)):
            problems.append(f"{label} has a non-finite time ({start}, {end}).")
            continue
        if start < 0 or end < 0:
            problems.append(f"{label} starts before 0s ({start:.3f}).")
            continue
        if end <= start + CUE_EPSILON:
            problems.append(f"{label} ends at or before it starts ({start:.3f} to {end:.3f}).")
            continue
        if previous_end is not None and start < previous_end - CUE_EPSILON:
            problems.append(
                f"{label} overlaps the previous cue: starts at {start:.3f}s, previous cue ends at {previous_end:.3f}s."
            )
        if previous_end is not None and start < previous_end:
            warnings.append(f"{label} starts {abs(start - previous_end) * 1000:.0f}ms before the previous cue ends.")
        if duration is not None and math.isfinite(duration) and duration > 0 and end > duration + MAIN_AUDIO_DURATION_TOLERANCE_SECONDS:
            warnings.append(f"{label} ends after the audio ({end:.3f}s of {duration:.3f}s).")
        previous_end = end if previous_end is None else max(previous_end, end)
    return {"ok": not problems, "problems": problems, "warnings": warnings}


def _payload_words(payload: Any) -> List[Dict[str, Any]]:
    """All word timings of a timestamped transcription payload, in time order."""
    data = payload
    if isinstance(data, str):
        try:
            data = json.loads(data)
        except ValueError:
            return []
    words: List[Dict[str, Any]] = []
    for segment in (data.get("segments") if isinstance(data, dict) else None) or []:
        if not isinstance(segment, dict):
            continue
        for word in segment.get("words") or []:
            if not isinstance(word, dict):
                continue
            try:
                start = float(word.get("start"))
                end = float(word.get("end", start))
            except (TypeError, ValueError):
                continue
            if math.isfinite(start) and math.isfinite(end) and end >= start:
                words.append({"start": start, "end": end, "text": str(word.get("text") or "").strip()})
    words.sort(key=lambda word: (word["start"], word["end"]))
    return words


def _word_score(value: Any) -> Optional[float]:
    """A finite word confidence rounded to 3 decimals, or ``None`` when the engine gave none."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return round(number, 3) if math.isfinite(number) else None


def _unique_strings(values: Any) -> List[str]:
    """Non-empty strings from ``values``, in order, without exact duplicates."""
    result: List[str] = []
    seen = set()
    for value in values if isinstance(values, list) else []:
        text = str(value or "").strip()
        if text and text not in seen:
            seen.add(text)
            result.append(text)
    return result


def _word_acoustic_summary(
    words: List[Dict[str, Any]],
    reference_line: str = "",
) -> Dict[str, Any]:
    """One shared acoustic read of an aligned line: scores, durations, word order and text agreement.

    The review warnings, the automatic quality gate (:func:`assess_alignment_quality`) and the
    refinement score aggregation all describe the same words, so they read them here once. This
    helper only measures: each caller keeps its own thresholds, warning text and decision. Scores
    are normalized through :func:`_word_score`, so a missing, non-numeric or non-finite score is
    reported as missing instead of skewing a mean.

    Both the rounded values the API publishes (``mean_score``/``min_score``) and the unrounded
    values the warning thresholds compare (``mean_score_raw``/``min_score_raw``) are returned, so a
    caller keeps its established comparison and formatting exactly.
    """
    scores: List[float] = []
    scored_words: List[Tuple[Dict[str, Any], float]] = []
    missing_scores = 0
    non_positive: List[str] = []
    for word in words or []:
        if not isinstance(word, dict):
            missing_scores += 1
            continue
        score = _word_score(word.get("score"))
        if score is None:
            missing_scores += 1
        else:
            scores.append(score)
            scored_words.append((word, score))
        try:
            start = float(word.get("start"))
            end = float(word.get("end", start))
        except (TypeError, ValueError):
            non_positive.append(str(word.get("text") or ""))
            continue
        if not (math.isfinite(start) and math.isfinite(end)) or end <= start + CUE_EPSILON:
            non_positive.append(str(word.get("text") or ""))
    aligned_text = " ".join(
        str(word.get("text") or "") for word in (words or []) if isinstance(word, dict)
    )
    reference_tokens = normalize_cue_text(reference_line).split()
    mean_raw = sum(scores) / len(scores) if scores else None
    min_raw = min(scores) if scores else None
    return {
        "word_count": len(words or []),
        "reference_tokens": reference_tokens,
        "reference_word_count": len(reference_tokens),
        "scores": scores,
        "scored_words": scored_words,
        "missing_scores": missing_scores,
        "non_positive": non_positive,
        "aligned_text": aligned_text,
        "text_matches": normalize_cue_text(aligned_text) == normalize_cue_text(reference_line),
        "mean_score": round(mean_raw, 3) if mean_raw is not None else None,
        "mean_score_raw": mean_raw,
        "min_score": round(min_raw, 3) if min_raw is not None else None,
        "min_score_raw": min_raw,
    }


def assess_alignment_quality(
    words: List[Dict[str, Any]],
    reference_line: str,
    dropped_words: int = 0,
    selection_reasons: Any = None,
) -> Dict[str, Any]:
    """One central quality gate for automatically accepting an aligned WhisperX candidate.

    The candidate is only auto-acceptable when every word has a usable score, the mean word score is at
    least :data:`WHISPERX_AUTO_MIN_MEAN_WORD_SCORE`, no word scores below
    :data:`WHISPERX_AUTO_MIN_WORD_SCORE`, every word has a positive duration, the word count and text
    match the saved line, and WhisperX dropped no words. A single score in the 0.30-0.49 range is only a
    warning when the mean is at least 0.60, and a long internal gap between words is not a reason at all:
    a sung line may legitimately pause mid-phrase.

    ``selection_reasons`` are the VAD crop-selection uncertainties. They are merged in front of the
    acoustic reasons and always make the candidate non-auto-acceptable, so a confident alignment of the
    wrong region is still held for review. ``selection_quality_reasons`` is returned separately so the
    candidate and the Accept payload can carry them without parsing the merged list.

    ``quality_reasons`` is empty when the candidate may be auto-accepted. It is also the same helper
    :func:`apply_refine_result` uses behind ``require_quality``, so the backend never relies on the
    frontend's ``auto_acceptable`` flag.
    """
    selection = _unique_strings(selection_reasons)
    reasons: List[str] = list(selection)
    summary = _word_acoustic_summary(words, reference_line)
    word_count = summary["word_count"]
    if not word_count:
        reasons.append("WhisperX returned no aligned words for this line.")
    if summary["missing_scores"]:
        reasons.append(
            f"{summary['missing_scores']} aligned word(s) have no usable confidence score, so the alignment "
            "cannot be verified automatically."
        )
    mean_score: Optional[float] = summary["mean_score"]
    min_score: Optional[float] = summary["min_score"]
    if mean_score is not None:
        if mean_score < WHISPERX_AUTO_MIN_MEAN_WORD_SCORE:
            reasons.append(
                f"The mean word score {mean_score:.3f} is below {WHISPERX_AUTO_MIN_MEAN_WORD_SCORE:.2f}, so the "
                "aligner may have locked onto a nearby phrase."
            )
        if min_score is not None and min_score < WHISPERX_AUTO_MIN_WORD_SCORE:
            reasons.append(
                f"The lowest word score {min_score:.3f} is below {WHISPERX_AUTO_MIN_WORD_SCORE:.2f}; those word "
                "times are unreliable."
            )
    non_positive = summary["non_positive"]
    if non_positive:
        names = ", ".join(f"\"{text}\"" for text in non_positive[:WHISPERX_MAX_SCORE_WORDS])
        reasons.append(f"{len(non_positive)} aligned word(s) have no positive duration: {names}.")
    if word_count != summary["reference_word_count"]:
        reasons.append(
            f"WhisperX aligned {word_count} word(s) but the saved line has {summary['reference_word_count']}; "
            "a dropped or extra word cannot be auto-accepted."
        )
    if not summary["text_matches"]:
        reasons.append("The aligned words do not spell the saved line exactly.")
    try:
        dropped = int(dropped_words or 0)
    except (TypeError, ValueError):
        dropped = 0
    if dropped > 0:
        reasons.append(
            f"WhisperX dropped {dropped} word(s) whose times could not be mapped, so the line is incomplete."
        )
    return {
        "auto_acceptable": not reasons,
        "quality_reasons": reasons,
        "selection_quality_reasons": selection,
        "mean_word_score": mean_score,
        "min_word_score": min_score,
        "aligned_word_count": word_count,
        "reference_word_count": summary["reference_word_count"],
    }


def cues_from_payload(payload: Any) -> Dict[str, Any]:
    """SRT cues from a timestamped lyrics payload, plus the segments that had no usable timing.

    A transcription payload is ``{"segments": [{start, end, text, words}]}``. Segments whose times are
    not finite or that have no positive length cannot become a cue; they are reported (never guessed or
    stretched).
    """
    data = payload
    if isinstance(data, str):
        data = json.loads(data)
    if not isinstance(data, dict) or not isinstance(data.get("segments"), list):
        raise ValueError("The transcription result has no timestamped segments.")
    cues: List[Dict[str, Any]] = []
    dropped: List[Dict[str, Any]] = []
    for segment in data.get("segments") or []:
        if not isinstance(segment, dict):
            continue
        text = str(segment.get("text") or "").strip()
        try:
            start = float(segment.get("start"))
            end = float(segment.get("end"))
        except (TypeError, ValueError):
            dropped.append({"text": text, "reason": "missing time"})
            continue
        if not (math.isfinite(start) and math.isfinite(end)) or end <= start + CUE_EPSILON:
            dropped.append({"text": text, "reason": "no positive duration"})
            continue
        cues.append({
            "index": len(cues) + 1,
            "start": round(max(0.0, start), 3),
            "end": round(max(start, end), 3),
            "text": text or f"Line {len(cues) + 1}",
            "kind": str(segment.get("type") or "vocal"),
        })
    cues.sort(key=lambda cue: (cue["start"], cue["end"]))
    for position, cue in enumerate(cues, start=1):
        cue["index"] = position
    dropped = dropped[:40]
    return {"cues": cues, "dropped": dropped, "words": _payload_words(data)}


def word_boundary_conflicts(
    cues: List[Dict[str, Any]],
    words: List[Dict[str, Any]],
    tolerance: float = WORD_BOUNDARY_TOLERANCE_SECONDS,
) -> List[Dict[str, Any]]:
    """Cue boundaries that cut through a timed word, beyond ``tolerance`` seconds.

    Reported, never repaired: the caller decides whether to keep the boundary.
    """
    conflicts: List[Dict[str, Any]] = []
    seen = set()
    for position, cue in enumerate(cues, start=1):
        for edge in ("start", "end"):
            try:
                boundary = float(cue.get(edge))
            except (TypeError, ValueError):
                continue
            for word in words:
                try:
                    word_start = float(word.get("start"))
                    word_end = float(word.get("end"))
                except (TypeError, ValueError):
                    continue
                if not (math.isfinite(word_start) and math.isfinite(word_end)):
                    continue
                if word_end - word_start <= 0:
                    continue
                if not (word_start + tolerance < boundary < word_end - tolerance):
                    continue
                key = (position, edge, round(word_start, 3), round(word_end, 3), word.get("text"))
                if key in seen:
                    continue
                seen.add(key)
                conflicts.append({
                    "cue_index": position,
                    "edge": edge,
                    "boundary_seconds": round(boundary, 3),
                    "word": str(word.get("text") or ""),
                    "word_start": round(word_start, 3),
                    "word_end": round(word_end, 3),
                    "tolerance_seconds": tolerance,
                })
    return conflicts


# ----------------------------------------------------------------------------------------------------------------------
# Project folder, manifest and stems
# ----------------------------------------------------------------------------------------------------------------------

def _project_folder(value: Any) -> str:
    text = str(value or "").strip().strip('"')
    folder = os.path.abspath(text) if text else ""
    if not folder or not os.path.isdir(folder):
        raise ValueError("Project folder is empty or does not exist.")
    return folder


def timing_stems_folder(project_folder: Any, create: bool = False) -> str:
    """``<project>/project_audio/timing_stems``; created only when asked."""
    project = _project_folder(project_folder)
    folder = os.path.abspath(os.path.join(project, *FOLDER_PARTS))
    if os.path.commonpath([project, folder]) != project:
        raise ValueError("The timing stem folder escapes the project folder.")
    if create:
        os.makedirs(folder, exist_ok=True)
    return folder


def _manifest_path(project_folder: str) -> str:
    return os.path.join(timing_stems_folder(project_folder), MANIFEST_NAME)


def load_manifest(project_folder: Any) -> Dict[str, Any]:
    """The saved manifest, or an empty one. Reading never creates the folder."""
    if not str(project_folder or "").strip():
        return {"version": 1, "stems": [], "approval": None, "updated": None}
    project = _project_folder(project_folder)
    path = _manifest_path(project)
    try:
        data = _read_json(path, {"version": 1, "stems": [], "approval": None, "updated": None})
    except ValueError as exc:
        raise ValueError(f"{MANIFEST_NAME} is not valid JSON: {exc}")
    if not isinstance(data, dict):
        raise ValueError(f"{MANIFEST_NAME} is not a JSON object.")
    stems = data.get("stems")
    data["stems"] = [stem for stem in stems if isinstance(stem, dict)] if isinstance(stems, list) else []
    data.setdefault("version", 1)
    data.setdefault("approval", None)
    return data


def _save_manifest(project_folder: str, manifest: Dict[str, Any]) -> Dict[str, Any]:
    manifest["updated"] = time.time()
    manifest["version"] = int(manifest.get("version") or 1)
    _atomic_write_json(_manifest_path(project_folder), manifest)
    return manifest


def _slug(text: str) -> str:
    value = re.sub(r"[^A-Za-z0-9_.-]+", "-", str(text or "")).strip("-._").lower()
    return value[:60] or "stem"


def _unique_stem_id(manifest: Dict[str, Any], base: str) -> str:
    used = {stem.get("id") for stem in manifest.get("stems", [])}
    candidate = base
    suffix = 2
    while candidate in used:
        candidate = f"{base}-{suffix}"
        suffix += 1
    return candidate


def _find_stem(manifest: Dict[str, Any], stem_id: Any) -> Dict[str, Any]:
    wanted = str(stem_id or "").strip()
    for stem in manifest.get("stems", []):
        if str(stem.get("id")) == wanted:
            return stem
    raise ValueError(f"Timing stem not found: {wanted or '(empty)'}")


def _mark_approval_stale(manifest: Dict[str, Any], stem_id: Any, reason: str) -> None:
    """An approved snapshot that used this stem is kept, but marked stale so nobody applies it blindly."""
    approval = manifest.get("approval")
    if not isinstance(approval, dict):
        return
    used = str(approval.get("default_stem_id") or "") == str(stem_id)
    if not used:
        used = any(
            isinstance(entry, dict) and str(entry.get("stem_id")) == str(stem_id)
            for entry in (approval.get("cue_sources") or [])
        )
    if used and not approval.get("stale"):
        approval["stale"] = True
        approval["stale_reason"] = reason


def _hash_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _probe_audio(path: str) -> Dict[str, Any]:
    """Sample rate and duration from a WAV header, else ffprobe/ffmpeg. Missing values stay ``None``."""
    try:
        with wave.open(path, "rb") as handle:
            rate = int(handle.getframerate() or 0)
            frames = int(handle.getnframes() or 0)
            return {"sample_rate": rate or None, "duration_seconds": round(frames / float(rate), 4) if rate else None}
    except (wave.Error, OSError, EOFError):
        pass
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration:stream=sample_rate", "-of", "json", path],
            capture_output=True, text=True, errors="replace", timeout=60, check=False,
        )
        if result.returncode != 0:
            return _probe_audio_with_ffmpeg(path)
        data = json.loads(result.stdout or "{}")
        duration = float((data.get("format") or {}).get("duration") or 0) or None
        rates = [stream.get("sample_rate") for stream in data.get("streams") or [] if isinstance(stream, dict)]
        rate = int(rates[0]) if rates and str(rates[0]).isdigit() else None
        return {"sample_rate": rate, "duration_seconds": round(duration, 4) if duration else None}
    except Exception:
        return _probe_audio_with_ffmpeg(path)


def _probe_audio_with_ffmpeg(path: str) -> Dict[str, Any]:
    """ffprobe is not always installed; ffmpeg is (the Builder needs it), so read its header report."""
    executable = shutil.which("ffmpeg")
    if not executable:
        try:
            import imageio_ffmpeg

            executable = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            return {"sample_rate": None, "duration_seconds": None}
    try:
        result = subprocess.run(
            [executable, "-hide_banner", "-i", path],
            capture_output=True, text=True, errors="replace", timeout=60, check=False,
        )
        text = result.stderr or ""
        duration_match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", text)
        rate_match = re.search(r"Audio:[^\n]*?(\d+)\s*Hz", text)
        duration = None
        if duration_match:
            hours, minutes, seconds = duration_match.groups()
            duration = round(int(hours) * 3600 + int(minutes) * 60 + float(seconds), 4)
        rate = int(rate_match.group(1)) if rate_match else None
        return {"sample_rate": rate, "duration_seconds": duration}
    except Exception:
        return {"sample_rate": None, "duration_seconds": None}


def _session_audio_path(project: str) -> str:
    """The active audio path saved in the Builder session, without importing builder.project."""
    session_path = os.path.join(project, "vrgdg_builder_session.json")
    if not os.path.isfile(session_path):
        return ""
    try:
        data = _read_json(session_path, {})
    except (OSError, ValueError):
        return ""
    return str(data.get("audio_path") or "").strip().strip('"') if isinstance(data, dict) else ""


def _active_audio_path(project: str, payload: Dict[str, Any]) -> str:
    """The exact main audio the Builder is using: the request's path, else the saved session path."""
    candidates = [payload.get("audio_path"), _session_audio_path(project)]
    for raw in candidates:
        text = str(raw or "").strip().strip('"')
        if not text:
            continue
        path = text if os.path.isabs(text) else os.path.join(project, text)
        path = os.path.abspath(path)
        if os.path.isfile(path) and os.path.splitext(path)[1].lower() in AUDIO_EXTENSIONS:
            return path
    return ""


def _main_audio_duration(project: str, payload: Dict[str, Any]) -> Optional[float]:
    """Duration of the exact active main audio; the caller's current duration is only a fallback.

    Never pick a file by scanning ``project_audio``: a decoy or an older copy would make cue validation
    disagree with the audio the Builder actually renders.
    """
    path = _active_audio_path(project, payload)
    if path:
        duration = _probe_audio(path).get("duration_seconds")
        if duration:
            return float(duration)
    for key in ("main_audio_duration_seconds", "duration_seconds"):
        try:
            value = float(payload.get(key))
        except (TypeError, ValueError):
            continue
        if math.isfinite(value) and value > 0:
            return value
    return None


def _assert_stem_approvable(stem: Dict[str, Any]) -> Dict[str, Any]:
    """A stem may only be approved when its timing exists, is not stale and belongs to its current audio file."""
    label = str(stem.get("label") or stem.get("id") or "stem")
    timing = stem.get("timing") if isinstance(stem.get("timing"), dict) else None
    if not timing or not str(timing.get("srt_path") or ""):
        raise ValueError(f"Generate timing for '{label}' before approving it.")
    if timing.get("stale"):
        raise ValueError(
            f"The timing for '{label}' is stale because its audio changed after it was generated. "
            "Generate the timing again before approving it."
        )
    path = str(stem.get("file_path") or "")
    if not path or not os.path.isfile(path):
        raise ValueError(f"The audio file for '{label}' is missing. Add the stem again.")
    current_hash = _hash_file(path)
    recorded_hash = str(stem.get("source_hash") or "")
    timing_hash = str(timing.get("source_hash") or "")
    if recorded_hash and current_hash != recorded_hash:
        raise ValueError(
            f"The audio file for '{label}' changed on disk after it was imported. Add the stem again or replace it."
        )
    if timing_hash and timing_hash != current_hash:
        raise ValueError(
            f"The timing for '{label}' was generated from different audio than the file now in the project. "
            "Generate it again before approving it."
        )
    return timing


def _extension(name: Any, fallback: str = ".wav") -> str:
    ext = os.path.splitext(str(name or ""))[1].lower()
    return ext if ext in AUDIO_EXTENSIONS else fallback


def _audio_bytes(payload: Dict[str, Any]) -> Tuple[bytes, str]:
    raw = str(payload.get("audio_data") or "").strip()
    if not raw:
        raise ValueError("Upload the stem audio or give the path of an existing file.")
    if raw.lower().startswith("data:") and "," in raw:
        raw = raw.split(",", 1)[1]
    try:
        data = base64.b64decode(raw, validate=True)
    except Exception as exc:
        raise ValueError(f"The uploaded stem audio is not valid base64: {exc}")
    if not data:
        raise ValueError("The uploaded stem audio is empty.")
    if len(data) > MAX_STEM_BYTES:
        raise ValueError("The uploaded stem is larger than 512 MB.")
    return data, _extension(payload.get("audio_name") or payload.get("file_name"))


def _write_stem_audio(project_folder: str, stem_id: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    """Copy or write the stem audio into the project and describe where it came from."""
    folder = os.path.join(timing_stems_folder(project_folder, create=True), stem_id)
    os.makedirs(folder, exist_ok=True)
    source_path = str(payload.get("source_path") or "").strip().strip('"')
    if source_path:
        source = os.path.abspath(source_path)
        if not os.path.isfile(source):
            raise ValueError(f"Timing stem audio was not found: {source}")
        if os.path.getsize(source) > MAX_STEM_BYTES:
            raise ValueError("The stem audio is larger than 512 MB.")
        ext = _extension(source)
        target = os.path.join(folder, f"source{ext}")
        if os.path.abspath(source) != os.path.abspath(target):
            temporary = f"{target}.tmp"
            shutil.copyfile(source, temporary)
            os.replace(temporary, target)
        return {"file_path": target, "file_name": f"source{ext}", "source_name": os.path.basename(source)}
    data, ext = _audio_bytes(payload)
    target = os.path.join(folder, f"source{ext}")
    _atomic_write_bytes(target, data)
    return {"file_path": target, "file_name": f"source{ext}", "source_name": str(payload.get("audio_name") or payload.get("file_name") or f"stem{ext}")}


def _atomic_write_bytes(path: str, data: bytes) -> None:
    target = os.path.abspath(path)
    os.makedirs(os.path.dirname(target), exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{os.path.basename(target)}.", suffix=".tmp", dir=os.path.dirname(target))
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def _existing_bytes(path: str) -> Optional[bytes]:
    """The file's bytes, or ``None`` when it does not exist yet (so a rollback can restore absence)."""
    if not path or not os.path.isfile(path):
        return None
    with open(path, "rb") as handle:
        return handle.read()


def _restore_file_bytes(path: str, data: Optional[bytes]) -> None:
    """Put a file back exactly, or remove it when it did not exist before the failed write."""
    if data is None:
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass
        return
    _atomic_write_bytes(path, data)


def _clean_stem(stem: Dict[str, Any], include_srt: bool = True) -> Dict[str, Any]:
    """A copy of a stem record for a response, with the SRT text and whether the file still exists."""
    out = dict(stem)
    timing = out.get("timing") if isinstance(out.get("timing"), dict) else None
    out["estimated"] = True
    out["estimated_note"] = ESTIMATED_NOTE
    out["file_exists"] = bool(out.get("file_path")) and os.path.isfile(str(out.get("file_path")))
    if timing:
        timing = dict(timing)
        timing["srt_exists"] = bool(timing.get("srt_path")) and os.path.isfile(str(timing.get("srt_path")))
        if include_srt and timing["srt_exists"]:
            try:
                with open(str(timing["srt_path"]), "r", encoding="utf-8-sig") as handle:
                    timing["srt_text"] = handle.read()
            except OSError:
                timing["srt_text"] = ""
        out["timing"] = timing
    return out


@_locked_timing_operation
def clear_timing_stems(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Move all active timing-stem data to a unique backup and return the empty state.

    Only ``<project>/project_audio/timing_stems`` is moved. Main audio, ``builder_segments.srt``, the
    Builder session, scene boundaries/content and rendered media are deliberately outside this operation.
    """
    if payload.get("confirm") is not True:
        raise ValueError("Confirm clearing Timing Stems before moving its data to a backup.")
    project = _project_folder(payload.get("project_folder"))
    active = timing_stems_folder(project)
    manifest = load_manifest(project)
    if not os.path.isdir(active):
        result = timing_stems_state({"project_folder": project})
        result.update({
            "ok": True,
            "cleared": False,
            "already_empty": True,
            "cleared_stem_count": 0,
            "approval_cleared": False,
            "backup_path": "",
            "main_audio_unchanged": True,
            "project_srt_unchanged": True,
            "scenes_unchanged": True,
        })
        return result

    backup_root = os.path.abspath(os.path.join(project, "project_audio", "timing_stems_backups"))
    if os.path.commonpath([project, backup_root]) != project:
        raise ValueError("The timing-stem backup folder escapes the project folder.")
    os.makedirs(backup_root, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    base = os.path.join(backup_root, f"timing_stems_{stamp}")
    backup = base
    suffix = 2
    while os.path.exists(backup):
        backup = f"{base}_{suffix}"
        suffix += 1
    # An atomic rename on the same filesystem leaves the active tree intact if the move fails.
    os.replace(active, backup)
    result = timing_stems_state({"project_folder": project})
    result.update({
        "ok": True,
        "cleared": True,
        "already_empty": False,
        "cleared_stem_count": len(manifest.get("stems") or []),
        "approval_cleared": isinstance(manifest.get("approval"), dict),
        "backup_path": backup,
        "backup_retained": True,
        "main_audio_unchanged": True,
        "project_srt_unchanged": True,
        "scenes_unchanged": True,
    })
    return result


@_locked_timing_operation
def import_timing_stem(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Add one timing stem: copy the audio into the project and record its metadata.

    The same label and role may already exist; that returns an error unless ``replace`` is true, so an
    existing stem's audio and timing are never overwritten by accident.
    """
    project = _project_folder(payload.get("project_folder"))
    label = str(payload.get("label") or "").strip()
    role = str(payload.get("role") or DEFAULT_ROLE).strip().lower()
    if role not in ROLES:
        raise ValueError(f"Unknown timing stem role: {role}. Use one of: {', '.join(ROLES)}.")
    source_name = os.path.basename(str(payload.get("source_path") or payload.get("audio_name") or payload.get("file_name") or "").strip())
    if not label:
        label = os.path.splitext(source_name)[0].replace("_", " ").strip() or role.replace("_", " ").title()
    base_id = _slug(f"{role}-{label}")
    manifest = load_manifest(project)
    replace = bool(payload.get("replace"))
    existing = next((stem for stem in manifest.get("stems", []) if str(stem.get("id")) == base_id), None)
    if existing is not None and not replace:
        raise ValueError(
            f"A timing stem '{label}' ({role}) already exists. Choose another label, or confirm replacing it."
        )
    warnings: List[str] = []
    if existing is not None:
        stem_id = base_id
        previous_hash = str(existing.get("source_hash") or "")
        record = dict(existing)
    else:
        stem_id = _unique_stem_id(manifest, base_id)
        previous_hash = ""
        record = {}
    written = _write_stem_audio(project, stem_id, payload)
    source_hash = _hash_file(written["file_path"])
    probe = _probe_audio(written["file_path"])
    now = time.time()
    timing = record.get("timing") if isinstance(record.get("timing"), dict) else None
    stale = bool(timing) and bool(previous_hash) and previous_hash != source_hash
    if stale:
        timing = dict(timing)
        timing["stale"] = True
        timing["stale_reason"] = "The stem audio was replaced after this timing was generated."
        warnings.append("The stem audio changed, so its generated timing is stale. Generate it again before approving.")
        _mark_approval_stale(manifest, stem_id, "The approved timing is stale: this stem's audio was replaced after approval.")
    record.update({
        "id": stem_id,
        "label": label,
        "role": role,
        "file_path": written["file_path"],
        "file_name": written["file_name"],
        "source_name": written["source_name"],
        "source_hash": source_hash,
        "size_bytes": os.path.getsize(written["file_path"]),
        "duration_seconds": probe.get("duration_seconds"),
        "sample_rate": probe.get("sample_rate"),
        "imported_at": record.get("imported_at") or now,
        "updated_at": now,
        "estimated": True,
        "review_status": "needs_review" if stale else str(record.get("review_status") or "no_timing"),
        "last_error": "" if stale else str(record.get("last_error") or ""),
    })
    if timing:
        record["timing"] = timing
    if existing is None:
        manifest.setdefault("stems", []).append(record)
    else:
        manifest["stems"] = [record if str(stem.get("id")) == stem_id else stem for stem in manifest.get("stems", [])]
    _save_manifest(project, manifest)
    return {
        "ok": True,
        "stem": _clean_stem(record),
        "replaced": bool(existing is not None),
        "warnings": warnings,
        "estimated": True,
        "estimated_note": ESTIMATED_NOTE,
    }


def list_available_sources(project_folder: Any) -> List[Dict[str, Any]]:
    """Audio already in the project that can be added as a timing stem without uploading again."""
    try:
        project = _project_folder(project_folder)
    except ValueError:
        return []
    sources: List[Dict[str, Any]] = []
    stems_folder = os.path.join(project, "project_audio", "stems")
    if os.path.isdir(stems_folder):
        for name in sorted(os.listdir(stems_folder)):
            path = os.path.join(stems_folder, name)
            if os.path.isfile(path) and os.path.splitext(name)[1].lower() in AUDIO_EXTENSIONS:
                sources.append({"name": os.path.splitext(name)[0], "path": path, "kind": "project_stem"})
    audio_folder = os.path.join(project, "project_audio")
    if os.path.isdir(audio_folder):
        for name in sorted(os.listdir(audio_folder)):
            path = os.path.join(audio_folder, name)
            if os.path.isfile(path) and os.path.splitext(name)[1].lower() in AUDIO_EXTENSIONS:
                sources.append({"name": os.path.splitext(name)[0], "path": path, "kind": "project_audio"})
    return sources


def _whisperx_state() -> Dict[str, Any]:
    """Availability for the panel, checked without importing whisperx or torch."""
    try:
        availability = _whisperx_alignment_module().whisperx_availability()
    except Exception as exc:
        return {
            "engine": WHISPERX_ENGINE,
            "available": False,
            "installed": False,
            "alignment_model": WHISPERX_ALIGNMENT_MODEL,
            "language": WHISPERX_ALIGNMENT_LANGUAGE,
            "device": "cpu",
            "error": str(exc),
        }
    if not isinstance(availability, dict):
        return {"engine": WHISPERX_ENGINE, "available": False, "installed": False}
    availability.setdefault("engine", WHISPERX_ENGINE)
    availability.setdefault("alignment_model", WHISPERX_ALIGNMENT_MODEL)
    availability.setdefault("language", WHISPERX_ALIGNMENT_LANGUAGE)
    return availability


def timing_stems_state(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Everything the panel shows: stems, their timing, the approval, and project audio to reuse.

    Reading a project with no timing stems returns an empty state and does not create the folder.
    """
    project = str(payload.get("project_folder") or "").strip().strip('"')
    if not project or not os.path.isdir(os.path.abspath(project)):
        return {
            "ok": True,
            "project_folder": project,
            "exists": False,
            "stems": [],
            "approval": None,
            "available_sources": [],
            "roles": list(ROLES),
            "estimated": True,
            "estimated_note": ESTIMATED_NOTE,
        }
    project = os.path.abspath(project)
    manifest = load_manifest(project)
    stems = [_clean_stem(stem) for stem in manifest.get("stems", [])]
    approval = manifest.get("approval") if isinstance(manifest.get("approval"), dict) else None
    if approval:
        approval = dict(approval)
        approved_path = str(approval.get("srt_path") or "")
        approval["srt_exists"] = bool(approved_path) and os.path.isfile(approved_path)
        approval["estimated"] = True
        approval["estimated_note"] = ESTIMATED_NOTE
    return {
        "ok": True,
        "project_folder": project,
        "exists": bool(stems),
        "folder": timing_stems_folder(project),
        "stems": stems,
        "approval": approval,
        "available_sources": list_available_sources(project),
        "roles": list(ROLES),
        "model_name": MODEL_NAME,
        "model_options": list(MODEL_OPTIONS),
        "engine": ENGINE,
        "refinement_engines": list(REFINEMENT_ENGINES),
        "whisperx": _whisperx_state(),
        "estimated": True,
        "estimated_note": ESTIMATED_NOTE,
    }


def _stored_srt(stem: Dict[str, Any]) -> str:
    timing = stem.get("timing") if isinstance(stem.get("timing"), dict) else None
    if not timing:
        raise ValueError(f"Generate timing for '{stem.get('label') or stem.get('id')}' first.")
    path = str(timing.get("srt_path") or "")
    if not path or not os.path.isfile(path):
        raise ValueError(f"The saved SRT for '{stem.get('label') or stem.get('id')}' is missing.")
    with open(path, "r", encoding="utf-8-sig") as handle:
        return handle.read()


def _stored_words(stem: Dict[str, Any]) -> List[Dict[str, Any]]:
    timing = stem.get("timing") if isinstance(stem.get("timing"), dict) else {}
    path = str(timing.get("words_path") or "")
    if not path or not os.path.isfile(path):
        return []
    try:
        data = _read_json(path, {})
    except ValueError:
        return []
    return _payload_words(data)


def _stem_words_bundle(stem: Dict[str, Any]) -> Dict[str, Any]:
    """The stem's flat words plus the exact file identity the approval binds.

    A corrupt word payload is an error here, not an empty list: approving timing that silently lost
    its words would make the planner treat readable lyrics as wordless cues.
    """
    label = str(stem.get("label") or stem.get("id") or "stem")
    timing = stem.get("timing") if isinstance(stem.get("timing"), dict) else {}
    path = str(timing.get("words_path") or "")
    if not path or not os.path.isfile(path):
        return {
            "words_path": path,
            "words": [],
            "words_path_basename": os.path.basename(path) if path else "",
            "words_file_sha256": None,
            "word_count": 0,
        }
    with open(path, "rb") as handle:
        raw = handle.read()
    digest = hashlib.sha256(raw).hexdigest()
    try:
        data = json.loads(raw.decode("utf-8-sig"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise ValueError(
            f"The word timing for '{label}' is not valid JSON ({exc}). Generate the timing again before approving it."
        )
    words = _payload_words(data)
    return {
        "words_path": path,
        "words": words,
        "words_path_basename": os.path.basename(path),
        "words_file_sha256": digest,
        "word_count": len(words),
    }



NO_TIMING_REVISION = "no_timing"


def _assert_generation_srt_revision(stem: Dict[str, Any], payload: Dict[str, Any]) -> None:
    """Refuse a generation result that started from an SRT revision the stem no longer has.

    A caller that opened an existing timing sends ``expected_srt_hash``: the saved SRT is re-read and must
    still hash to it, so a generation prepared in one tab cannot overwrite newer line edits (or a newer
    generation) saved in another. The special value :data:`NO_TIMING_REVISION` (``"no_timing"``) is an
    explicit assertion that the stem had no timing when the generation started; it is accepted only while
    the stem still has no readable saved SRT, so a first generation cannot overwrite a timing another tab
    created meanwhile. Nothing is written here, and an absent value keeps the legacy behavior where the
    result simply replaces whatever timing is stored.
    """
    expected = str(payload.get("expected_srt_hash") or "").strip().lower()
    if not expected:
        return
    label = str(stem.get("label") or stem.get("id") or "stem")
    try:
        current_srt = _stored_srt(stem)
    except ValueError:
        # No saved timing (or no readable SRT for it): nothing exists for this generation to overwrite.
        current_srt = ""
    if expected == NO_TIMING_REVISION:
        if current_srt:
            raise ValueError(
                f"A timing appeared for '{label}' while this first generation was running (another tab "
                "generated or edited it), so this result was not saved. Generate the timing again from the "
                "current timing."
            )
        return
    if not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise ValueError("expected_srt_hash is not a SHA-256 revision. Open the current timing and generate again.")
    if not current_srt:
        raise ValueError(
            f"The saved timing for '{label}' is gone, so the revision this generation started from no longer "
            "exists. Nothing was saved; generate the timing again."
        )
    if hashlib.sha256(current_srt.encode("utf-8")).hexdigest() != expected:
        raise ValueError(
            f"The saved SRT for '{label}' changed while its timing was being generated (a newer generation or a "
            "line edit wrote it), so this result was not saved. Generate the timing again from the current timing."
        )


@_locked_timing_operation
def save_timing_result(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Persist the SRT and word payload generated for one stem.

    The SRT is built from the words the workflow returned when ``srt_text`` is not supplied. Cue
    validation must pass; nothing is repaired. A stem whose audio was replaced keeps its old timing
    but is marked stale rather than silently approved.

    When the caller supplies ``expected_srt_hash`` (the SRT revision the generation started from), the
    saved SRT is re-read first and must still hash to it, so a generation that began before a newer line
    edit in another tab is rejected before anything is written. The token ``"no_timing"`` asserts that no
    timing existed, and is rejected as soon as one appears. An absent hash keeps the legacy behavior.

    The SRT, word payload and manifest are written together: the previous bytes are snapshotted first, and
    a failed words or manifest write restores them so the prior generation, its review state and its
    approval are left exactly as they were.
    """
    project = _project_folder(payload.get("project_folder"))
    manifest = load_manifest(project)
    stem = _find_stem(manifest, payload.get("stem_id"))
    _assert_generation_srt_revision(stem, payload)
    file_path = str(stem.get("file_path") or "")
    if not file_path or not os.path.isfile(file_path):
        raise ValueError("This timing stem's audio file is missing. Add the stem again.")
    source_hash = _hash_file(file_path)
    recorded_hash = str(stem.get("source_hash") or "")
    expected_hash = str(payload.get("expected_source_hash") or "").strip()
    if recorded_hash and source_hash != recorded_hash:
        message = (
            f"The audio for '{stem.get('label') or stem.get('id')}' changed after it was imported, so this "
            "timing was not saved. Add the stem again and generate it once more."
        )
        _record_error(project, manifest, stem, message)
        raise ValueError(message)
    if expected_hash and source_hash != expected_hash:
        message = (
            f"The audio for '{stem.get('label') or stem.get('id')}' changed while its timing was being generated, "
            "so this result belongs to different audio and was not saved. Generate the timing again."
        )
        _record_error(project, manifest, stem, message)
        raise ValueError(message)
    model_name = str(payload.get("model_name") or MODEL_NAME)
    if model_name not in MODEL_OPTIONS:
        raise ValueError(f"Unsupported Whisper model '{model_name}'. Choose one of: {', '.join(MODEL_OPTIONS)}.")
    transcript = payload.get("payload")
    srt_text = str(payload.get("srt_text") or "")
    dropped: List[Dict[str, Any]] = []
    words: List[Dict[str, Any]] = []
    if srt_text.strip():
        cues = parse_srt_cues(srt_text)
        words = _payload_words(transcript)
    else:
        built = cues_from_payload(transcript)
        cues = built["cues"]
        dropped = built["dropped"]
        words = built["words"]
        srt_text = format_srt_cues(cues)
    validation = validate_cues(cues, payload.get("duration_seconds") or stem.get("duration_seconds"))
    if not validation["ok"]:
        message = "The generated SRT is not usable: " + " ".join(validation["problems"][:4])
        _record_error(project, manifest, stem, message)
        raise ValueError(message)
    if not cues:
        message = "The transcription returned no usable lyric timing for this stem."
        _record_error(project, manifest, stem, message)
        raise ValueError(message)
    folder = os.path.dirname(str(stem.get("file_path")))
    srt_path = os.path.join(folder, f"{stem.get('id')}.srt")
    words_path = os.path.join(folder, f"{stem.get('id')}.words.json")
    # Snapshot the previous bytes first: this result replaces both files, and a failed words or manifest
    # write must leave the previous generation (and its manifest/review state) exactly as it was.
    original_srt_bytes = _existing_bytes(srt_path)
    original_words_bytes = _existing_bytes(words_path)
    srt_written = False
    words_written = False
    settings = payload.get("settings") if isinstance(payload.get("settings"), dict) else {}
    previous = stem.get("timing") if isinstance(stem.get("timing"), dict) else {}
    history = previous.get("history") if isinstance(previous.get("history"), list) else []
    history = (history + [{
        "srt_hash": previous.get("srt_hash"),
        "generated_at": previous.get("generated_at"),
        "replaced_at": time.time(),
    }])[-10:]
    warnings = list(validation["warnings"])
    if dropped:
        warnings.append(
            f"{len(dropped)} transcribed segment{'s' if len(dropped) != 1 else ''} had no usable timing and "
            "was left out of the SRT."
        )
    lyrics = normalize_reference_lyrics(payload.get("reference_lyrics"))
    timing = {
        "srt_path": srt_path,
        "words_path": words_path,
        "srt_hash": hashlib.sha256(srt_text.encode("utf-8")).hexdigest(),
        "cue_count": len(cues),
        "word_count": len(words),
        "model_name": model_name,
        "language": str(payload.get("language") or "english"),
        "segment_mode": str(payload.get("segment_mode") or "exact_reference_lines"),
        "reference_lyrics_hash": reference_lyrics_hash(lyrics),
        "reference_lyrics_line_count": len(lyrics.splitlines()) if lyrics else 0,
        "settings": settings,
        "engine": ENGINE,
        "generated_at": time.time(),
        "source_hash": source_hash,
        "review_status": "needs_review",
        "edited": False,
        "edited_at": None,
        "stale": False,
        "dropped_segments": dropped,
        "warnings": warnings,
        "history": history,
        "estimated": True,
        "exact": False,
        "estimated_note": ESTIMATED_NOTE,
    }
    stem["timing"] = timing
    stem["review_status"] = "needs_review"
    stem["last_error"] = ""
    stem["updated_at"] = time.time()
    _mark_approval_stale(manifest, stem.get("id"), "The approved timing is stale: this stem's timing was generated again after approval.")
    try:
        _atomic_write_text(srt_path, srt_text)
        srt_written = True
        if transcript is not None:
            _atomic_write_json(words_path, transcript)
            words_written = True
        _save_manifest(project, manifest)
    except BaseException as exc:
        rollback_errors = []
        if words_written:
            try:
                _restore_file_bytes(words_path, original_words_bytes)
            except Exception as rollback_exc:
                rollback_errors.append(f"word payload: {rollback_exc}")
        if srt_written:
            try:
                _restore_file_bytes(srt_path, original_srt_bytes)
            except Exception as rollback_exc:
                rollback_errors.append(f"SRT: {rollback_exc}")
        if rollback_errors:
            raise RuntimeError(
                f"Saving the generated timing failed and the previous files could not be fully restored: {exc}; "
                + "; ".join(rollback_errors)
            ) from exc
        raise
    return {
        "ok": True,
        "stem": _clean_stem(stem),
        "srt_text": srt_text,
        "cues": cues,
        "cue_count": len(cues),
        "warnings": warnings,
        "estimated": True,
        "estimated_note": ESTIMATED_NOTE,
    }


def _record_error(project: str, manifest: Dict[str, Any], stem: Dict[str, Any], message: str) -> None:
    stem["review_status"] = "error"
    stem["last_error"] = message
    stem["updated_at"] = time.time()
    _save_manifest(project, manifest)


@_locked_timing_operation
def record_timing_error(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Store a generation failure on the stem so the panel can show what went wrong."""
    project = _project_folder(payload.get("project_folder"))
    manifest = load_manifest(project)
    stem = _find_stem(manifest, payload.get("stem_id"))
    message = str(payload.get("error") or "The transcription did not return timing.").strip()[:2000]
    _record_error(project, manifest, stem, message)
    return {"ok": True, "stem": _clean_stem(stem), "error": message}


@_locked_timing_operation
def save_review(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Save an edited SRT and/or a review state for one stem. Edited timing stays estimated.

    A caller that opened the SRT editor sends ``expected_srt_hash``, the revision it opened. The
    current saved SRT is re-read and must still hash to that value, so a buffer prepared before a
    newer generation or refinement cannot overwrite newer cues. Callers that send no hash keep the
    previous behavior, and the check runs before any file or manifest write.
    """
    project = _project_folder(payload.get("project_folder"))
    manifest = load_manifest(project)
    stem = _find_stem(manifest, payload.get("stem_id"))
    timing = stem.get("timing") if isinstance(stem.get("timing"), dict) else None
    if not timing:
        raise ValueError("Generate timing for this stem before reviewing it.")
    expected_srt_hash = str(payload.get("expected_srt_hash") or "").strip().lower()
    if expected_srt_hash:
        if not re.fullmatch(r"[0-9a-f]{64}", expected_srt_hash):
            raise ValueError(
                "expected_srt_hash is not a SHA-256 revision. Reopen the timing and save again."
            )
        current_srt_hash = hashlib.sha256(_stored_srt(stem).encode("utf-8")).hexdigest()
        if current_srt_hash != expected_srt_hash:
            raise ValueError(
                "The saved SRT changed while it was open for review (a newer generation or refinement "
                "wrote it). Nothing was saved; reopen the timing and review the current cues."
            )
    status = str(payload.get("review_status") or "").strip()
    if status and status not in REVIEW_STATUSES:
        raise ValueError(f"Unknown review status: {status}")
    srt_text = payload.get("srt_text")
    if srt_text is not None:
        srt_text = str(srt_text)
        cues = parse_srt_cues(srt_text)
        validation = validate_cues(cues, stem.get("duration_seconds"))
        if not validation["ok"]:
            raise ValueError("The edited SRT is not usable: " + " ".join(validation["problems"][:4]))
        _atomic_write_text(str(timing.get("srt_path")), srt_text)
        timing["srt_hash"] = hashlib.sha256(srt_text.encode("utf-8")).hexdigest()
        timing["cue_count"] = len(cues)
        timing["edited"] = True
        timing["edited_at"] = time.time()
        timing["warnings"] = validation["warnings"]
        stem["review_status"] = status or "needs_review"
        _mark_approval_stale(manifest, stem.get("id"), "The approved timing is stale: this stem's SRT was edited after approval.")
    elif status:
        stem["review_status"] = status
    timing["review_status"] = stem["review_status"]
    stem["updated_at"] = time.time()
    _save_manifest(project, manifest)
    return {
        "ok": True,
        "stem": _clean_stem(stem),
        "cues": parse_srt_cues(_stored_srt(stem)),
        "estimated": True,
        "estimated_note": ESTIMATED_NOTE,
    }


# ----------------------------------------------------------------------------------------------------------------------
# Unified line editor: the complete edited SRT line list, saved atomically with its word payload.
#
# The editor owns both the lyric text and the cue times of every line, so it posts the whole list rather
# than one delta. The saved SRT revision it opened (``expected_srt_hash``) is required and re-checked
# against the file on disk before anything is written, so a buffer prepared before a newer generation or
# refinement cannot overwrite newer cues. Cue identity is therefore pinned by the file itself: the same
# number of cues, contiguous 1-based indices and the same revision. Word segments are edited only through
# their recorded 1-based line index, so a repeated lyric line is never the wrong one.
# ----------------------------------------------------------------------------------------------------------------------

LINE_TEXT_UNVERIFIED_WARNING = (
    "Line {line}: the lyric text changed, so its previous word timings were kept exactly as they were. They "
    "belong to the old words and were not aligned to the new text; refine the line to align the new words."
)
LINE_SCALED_WARNING = (
    "Line {line}: the line's duration changed, so its word timings were scaled from {old_start:.3f}-"
    "{old_end:.3f}s into {new_start:.3f}-{new_end:.3f}s. Scaled word estimates are approximate; refine the "
    "line to align them again."
)
LINE_ADDED_WARNING = (
    "Line {line}: this lyric line was added in the line editor, so it has no word timings yet. Its cue and "
    "words are marked manual_unverified; refine the line to align words to it."
)
MANUAL_EDIT_HISTORY_LIMIT = 40
# The keys a stored word segment may use to say which saved 1-based line it belongs to, in the order
# ``_segment_line_identity`` reads them. Reordering the cues rewrites every one of them.
SEGMENT_IDENTITY_KEYS = ("index", "segment_index", "cue_index", "line")
# A transformed word that would collapse to nothing is widened by at most this much, so every kept word
# still has a positive duration inside the new line.
MANUAL_WORD_MIN_DURATION = 0.001


def _line_edit_index(value: Any, count: int) -> int:
    """One line's 1-based SRT index. A bool, a fraction, or an out-of-range value is rejected."""
    if isinstance(value, bool):
        raise ValueError("Every edited lyric line needs its 1-based SRT line number.")
    try:
        number = int(value)
        numeric = float(value)
    except (TypeError, ValueError):
        raise ValueError("Every edited lyric line needs its 1-based SRT line number.")
    if not math.isfinite(numeric) or numeric != number:
        raise ValueError("Every edited lyric line needs its 1-based SRT line number.")
    if number < 1 or number > count:
        raise ValueError(f"Line {number} is outside the saved timing (1 to {count}).")
    return number


def _line_edit_seconds(value: Any, label: str, edge: str) -> float:
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{label} has a missing or non-numeric {edge} time.")
    if not math.isfinite(seconds):
        raise ValueError(f"{label} has a non-finite {edge} time.")
    return seconds


def _line_source_index(value: Any, old_count: int, new_index: int, label: str) -> Optional[int]:
    """The saved 1-based line an edited line came from, or ``None`` when the line was added.

    The identity is never inferred from the new position: a saved line may move when a line is inserted
    before it, and its text, times and words must still travel with it. Anything that is not a whole
    number inside the saved timing (a bool, a fraction, a string, a blank, an out-of-range line) is
    rejected before any write.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(
            f"Line {new_index} has an invalid source_index. Send the saved 1-based line it came from, or null "
            "for an added line."
        )
    try:
        number = int(value)
        numeric = float(value)
    except (TypeError, ValueError):
        raise ValueError(
            f"Line {new_index} has an invalid source_index. Send the saved 1-based line it came from, or null "
            "for an added line."
        )
    if not math.isfinite(numeric) or numeric != number:
        raise ValueError(
            f"Line {new_index} has a fractional source_index ({value!r}). Send a whole saved 1-based line, or "
            "null for an added line."
        )
    if number < 1 or number > old_count:
        raise ValueError(
            f"Line {new_index} says it came from saved line {number}, which is outside '{label}' (1 to "
            f"{old_count}). A saved line can move, but every saved line must still be present."
        )
    return number


def _line_transform(old_start: float, old_end: float, new_start: float, new_end: float) -> str:
    """How the cue times changed: ``none``, ``shift`` (start moved, same length) or ``scale``."""
    if abs(new_start - old_start) <= CUE_EPSILON and abs(new_end - old_end) <= CUE_EPSILON:
        return "none"
    if abs((new_end - new_start) - (old_end - old_start)) <= CUE_EPSILON:
        return "shift"
    return "scale"


def _validated_timing_lines(
    raw: Any,
    old_cues: List[Dict[str, Any]],
    duration: float,
    label: str,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """The editor's complete line list, checked against the saved timing before any write.

    Required and rejected here (never repaired): the complete list, contiguous 1-based ``index`` values,
    a dict per line, finite non-negative times, a positive line duration, nonempty lyric text, no overlap
    between consecutive lines, and no line ending after the stem audio. Every line also carries a
    ``source_index``: the saved 1-based line it came from, or ``null`` for a cue added in the editor.

    A saved line may move when a line is inserted before it, but every saved line must still appear
    exactly once, so a saved cue can never be deleted or duplicated. A same-count request that sends no
    ``source_index`` keeps the legacy meaning (line ``index`` came from saved line ``index``); a request
    that adds lines must send the identity of every line explicitly. Returns the new cues in line order
    plus one change record per line; a change record for an added line has ``old: None`` and
    ``timing_transform: "add"``.
    """
    if not isinstance(raw, list) or not raw:
        raise ValueError("The line editor must send the complete list of lyric lines, not a partial edit.")
    old_count = len(old_cues)
    new_count = len(raw)
    if new_count < old_count:
        raise ValueError(
            f"The line editor sent {new_count} line{'s' if new_count != 1 else ''} but '{label}' has "
            f"{old_count} timed line{'s' if old_count != 1 else ''}. Removing a saved lyric line is not "
            "supported; send every saved line plus any added lines."
        )
    explicit_sources = any(isinstance(entry, dict) and "source_index" in entry for entry in raw)
    if new_count > old_count and not explicit_sources:
        raise ValueError(
            f"The line editor sent {new_count} lines but '{label}' has {old_count} timed "
            f"line{'s' if old_count != 1 else ''}. When a line is added, every line must send source_index: the "
            "saved 1-based line it came from, or null for an added line."
        )
    if explicit_sources and not all(
        isinstance(entry, dict) and "source_index" in entry for entry in raw
    ):
        raise ValueError(
            "The line editor sent source_index for some lines only. Send it for every line, or for none on a "
            "same-count edit."
        )
    by_index: Dict[int, Dict[str, Any]] = {}
    for position, entry in enumerate(raw, start=1):
        if not isinstance(entry, dict):
            raise ValueError(f"Edited line {position} is not a line object.")
        index = _line_edit_index(entry.get("index"), new_count)
        if index in by_index:
            raise ValueError(f"Line {index} was sent more than once; every line appears exactly once.")
        label_for_line = f"Line {index}"
        start = _line_edit_seconds(entry.get("start"), label_for_line, "start")
        end = _line_edit_seconds(entry.get("end"), label_for_line, "end")
        if start < 0:
            raise ValueError(f"{label_for_line} starts before 0s ({start:.3f}).")
        if end <= start + CUE_EPSILON:
            raise ValueError(
                f"{label_for_line} ends at or before it starts ({start:.3f} to {end:.3f}). A lyric line needs a "
                "positive duration."
            )
        if duration and duration > 0 and end > duration + MAIN_AUDIO_DURATION_TOLERANCE_SECONDS:
            raise ValueError(
                f"{label_for_line} ends at {end:.3f}s, after '{label}' ends at {duration:.3f}s. Keep the line "
                "inside the stem audio."
            )
        text = str(entry.get("text") or "").strip()
        if not text:
            raise ValueError(f"{label_for_line} has no lyric text. Every line needs its lyrics.")
        if explicit_sources:
            source_index = _line_source_index(entry.get("source_index"), old_count, index, label)
        else:
            source_index = index
        by_index[index] = {
            "index": index,
            "source_index": source_index,
            "start": round(start, 3),
            "end": round(end, 3),
            "text": text,
        }
    entries = [by_index[index] for index in range(1, new_count + 1)]
    seen_sources: Dict[int, int] = {}
    for entry in entries:
        source_index = entry["source_index"]
        if source_index is None:
            continue
        if source_index in seen_sources:
            raise ValueError(
                f"Saved line {source_index} was sent more than once (on lines {seen_sources[source_index]} and "
                f"{entry['index']}). Each saved line can appear once; send the complete line list again."
            )
        seen_sources[source_index] = entry["index"]
    missing = [index for index in range(1, old_count + 1) if index not in seen_sources]
    if missing:
        shown = ", ".join(str(index) for index in missing[:6]) + ("" if len(missing) <= 6 else ", ...")
        raise ValueError(
            f"The line list is missing saved line{'s' if len(missing) != 1 else ''} {shown}. Every saved line "
            "must appear exactly once; lines can be added, not removed."
        )
    new_cues = [
        {"index": entry["index"], "start": entry["start"], "end": entry["end"], "text": entry["text"]}
        for entry in entries
    ]
    previous_end: Optional[float] = None
    for cue in new_cues:
        if previous_end is not None and cue["start"] < previous_end - CUE_EPSILON:
            raise ValueError(
                f"Line {cue['index']} starts at {cue['start']:.3f}s but line {cue['index'] - 1} ends at "
                f"{previous_end:.3f}s. Lyric lines may not overlap."
            )
        previous_end = cue["end"]
    changes: List[Dict[str, Any]] = []
    for entry in entries:
        source_index = entry["source_index"]
        new_cue = {"start": entry["start"], "end": entry["end"], "text": entry["text"]}
        if source_index is None:
            # An added line has no saved text, times or words to inherit, so nothing is compared; its cue
            # is new and its words are explicitly unverified (no timings are invented for it).
            changes.append({
                "index": entry["index"],
                "source_index": None,
                "added": True,
                "old": None,
                "new": new_cue,
                "timing_transform": "add",
                "text_edited": False,
                "text_changed": False,
                "timing_source": "manual_unverified",
                "changed": True,
                "start_delta": None,
                "duration_delta": None,
            })
            continue
        old_cue = old_cues[source_index - 1]
        old_start = round(float(old_cue.get("start") or 0.0), 3)
        old_end = round(float(old_cue.get("end") or 0.0), 3)
        old_text = str(old_cue.get("text") or "").strip()
        transform = _line_transform(old_start, old_end, entry["start"], entry["end"])
        text_edited = old_text != entry["text"]
        text_changed = normalize_cue_text(old_text) != normalize_cue_text(entry["text"])
        timing_source = ""
        if text_changed:
            # The words belong to the old words, so their times are never moved to imply alignment with
            # the new text: a shifted/scaled word list under different lyrics would be a false alignment.
            timing_source = "text_unverified"
        elif transform == "shift":
            timing_source = "manual_shift"
        elif transform == "scale":
            timing_source = "manual_scaled"
        changes.append({
            "index": entry["index"],
            "source_index": source_index,
            "added": False,
            "old": {"start": old_start, "end": old_end, "text": old_text},
            "new": new_cue,
            "timing_transform": transform,
            "text_edited": text_edited,
            "text_changed": text_changed,
            "timing_source": timing_source,
            "changed": text_edited or transform != "none",
            "start_delta": round(entry["start"] - old_start, 3),
            "duration_delta": round((entry["end"] - entry["start"]) - (old_end - old_start), 3),
        })
    return new_cues, changes


def _retimed_words(
    words: List[Dict[str, Any]],
    old_start: float,
    old_end: float,
    new_start: float,
    new_end: float,
    transform: str,
) -> List[Dict[str, Any]]:
    """Copy one line's words onto its new cue bounds, shifted or scaled, and keep them usable.

    ``shift`` adds the start delta, so every word keeps its length and the internal spacing of the line.
    ``scale`` maps ``[old_start, old_end]`` linearly onto ``[new_start, new_end]``. Both keep the order
    monotonic, clamp every word inside the new line, and widen a collapsed word to a positive duration
    where the new line has room. Word text and scores are untouched: the estimates stay estimates.
    """
    ordered = sorted(
        (word for word in words if isinstance(word, dict)),
        key=lambda word: (float(word.get("start") or 0.0), float(word.get("end") or 0.0)),
    )
    if transform == "scale":
        old_duration = old_end - old_start
        if old_duration <= CUE_EPSILON:
            raise ValueError(
                f"The saved line at {old_start:.3f}-{old_end:.3f}s has no positive duration, so its word timings "
                "cannot be scaled. Generate the timing again."
            )
        ratio = (new_end - new_start) / old_duration

        def map_time(value: float) -> float:
            return new_start + (value - old_start) * ratio
    else:
        delta = new_start - old_start

        def map_time(value: float) -> float:
            return value + delta

    retimed: List[Dict[str, Any]] = []
    for word in ordered:
        start = min(max(map_time(float(word.get("start") or 0.0)), new_start), new_end)
        end = min(max(map_time(float(word.get("end", start) or start)), start), new_end)
        retimed.append({**word, "start": round(start, 3), "end": round(end, 3)})
    span = new_end - new_start
    smallest = min(MANUAL_WORD_MIN_DURATION, span / max(1, len(retimed)))
    for word in retimed:
        if word["end"] - word["start"] > 0:
            continue
        word["end"] = round(min(new_end, word["start"] + smallest), 3)
        if word["end"] - word["start"] <= 0:
            word["start"] = round(max(new_start, word["end"] - smallest), 3)
    return retimed


def _resolve_line_segments(
    data: Any,
    line_numbers: List[int],
    old_texts: Dict[int, str],
    label: str,
) -> Optional[Dict[int, int]]:
    """Position in ``data['segments']`` for every line whose words or text must change.

    The recorded 1-based line index is the only identity used, so two identical lyric lines are edited
    independently and never swapped. A payload written without any index (a legacy extractor result) is
    accepted only when exactly one segment spells the saved line; two identical segments are rejected as
    ambiguous rather than guessed. ``None`` means the stored payload carries no segments at all, which the
    caller reports instead of silently writing the SRT alone.
    """
    if not isinstance(data, dict):
        return None
    segments = data.get("segments")
    if not isinstance(segments, list) or not segments:
        return None
    indexed: List[Tuple[int, int]] = []
    for position, segment in enumerate(segments):
        if not isinstance(segment, dict):
            continue
        identity = _segment_line_identity(segment)
        if identity is not None:
            indexed.append((position, identity))
    positions: Dict[int, int] = {}
    for line in line_numbers:
        old_norm = normalize_cue_text(old_texts.get(line, ""))
        if indexed:
            matches = [position for position, identity in indexed if identity == line]
            if not matches:
                raise ValueError(
                    f"The stored word payload records no segment for line {line} of '{label}'. Generate the timing "
                    "again before editing that line."
                )
            if len(matches) > 1:
                raise ValueError(
                    f"The stored word payload records {len(matches)} segments for line {line} of '{label}', so the "
                    "line is ambiguous. Generate the timing again before editing it."
                )
            target = segments[matches[0]]
            target_norm = normalize_cue_text(target.get("text"))
            if target_norm and old_norm and target_norm != old_norm:
                raise ValueError(
                    f"The stored word segment for line {line} of '{label}' does not spell the saved lyric line, so "
                    "the saved SRT and word payload disagree. Generate the timing again before editing it."
                )
            positions[line] = matches[0]
            continue
        candidates = [
            position
            for position, segment in enumerate(segments)
            if isinstance(segment, dict)
            and old_norm
            and normalize_cue_text(segment.get("text")) == old_norm
        ]
        if len(candidates) > 1:
            raise ValueError(
                f"The stored word payload has {len(candidates)} identical segments and no line index for line "
                f"{line} of '{label}'. A repeated lyric line cannot be matched safely; generate the timing again "
                "before editing it."
            )
        if not candidates:
            raise ValueError(
                f"No stored word segment matches line {line} of '{label}'. Generate the timing again before "
                "editing it."
            )
        positions[line] = candidates[0]
    return positions


def _resolve_all_line_segments(
    data: Any,
    old_cues: List[Dict[str, Any]],
    label: str,
) -> Optional[Dict[int, int]]:
    """Position in ``data['segments']`` for every saved line, so a reordered list can be rebuilt.

    Adding a line changes the cue order, so every stored segment must be placed by its identity before the
    word payload is rewritten: words may only follow the saved line they were aligned to. An indexed
    payload resolves by its recorded 1-based line index; a legacy payload without indexes is accepted only
    when exactly one segment spells each saved line. Missing, repeated, out-of-range, mixed or unmatched
    segments are rejected before any write instead of being guessed or dropped. ``None`` means the stored
    payload carries no segments at all, which the caller reports instead of writing the SRT alone.
    """
    if not isinstance(data, dict):
        return None
    segments = data.get("segments")
    if not isinstance(segments, list) or not segments:
        return None
    old_count = len(old_cues)
    identities: Dict[int, List[int]] = {}
    unindexed: List[int] = []
    malformed = 0
    for position, segment in enumerate(segments):
        if not isinstance(segment, dict):
            malformed += 1
            continue
        identity = _segment_line_identity(segment)
        if identity is None:
            unindexed.append(position)
            continue
        identities.setdefault(identity, []).append(position)
    if identities and (unindexed or malformed):
        raise ValueError(
            f"The stored word payload for '{label}' mixes segments with and without a line index, so an added "
            "line cannot be placed safely. Generate the timing again before adding a line."
        )
    if identities:
        for identity in sorted(identities):
            if identity < 1 or identity > old_count:
                raise ValueError(
                    f"The stored word payload records a segment for line {identity}, outside the saved timing "
                    f"(1 to {old_count}) of '{label}'. Generate the timing again before adding a line."
                )
            if len(identities[identity]) > 1:
                raise ValueError(
                    f"The stored word payload records {len(identities[identity])} segments for line {identity} of "
                    f"'{label}', so the line is ambiguous. Generate the timing again before adding a line."
                )
        positions: Dict[int, int] = {}
        for line in range(1, old_count + 1):
            if line not in identities:
                raise ValueError(
                    f"The stored word payload records no segment for line {line} of '{label}'. Generate the timing "
                    "again before adding a line."
                )
            position = identities[line][0]
            target_norm = normalize_cue_text(segments[position].get("text"))
            old_norm = normalize_cue_text(old_cues[line - 1].get("text"))
            if target_norm and old_norm and target_norm != old_norm:
                raise ValueError(
                    f"The stored word segment for line {line} of '{label}' does not spell the saved lyric line, so "
                    "the saved SRT and word payload disagree. Generate the timing again before adding a line."
                )
            positions[line] = position
        return positions
    positions = {}
    claimed: Dict[int, int] = {}
    for line in range(1, old_count + 1):
        old_norm = normalize_cue_text(old_cues[line - 1].get("text"))
        candidates = [
            position
            for position, segment in enumerate(segments)
            if isinstance(segment, dict)
            and old_norm
            and normalize_cue_text(segment.get("text")) == old_norm
        ]
        if len(candidates) > 1:
            raise ValueError(
                f"The stored word payload has {len(candidates)} identical segments and no line index for line "
                f"{line} of '{label}'. A repeated lyric line cannot be matched safely; generate the timing again "
                "before adding a line."
            )
        if not candidates:
            raise ValueError(
                f"No stored word segment matches line {line} of '{label}'. Generate the timing again before "
                "adding a line."
            )
        position = candidates[0]
        if position in claimed:
            raise ValueError(
                f"The stored word segments for lines {claimed[position]} and {line} of '{label}' are the same "
                "segment, so the words cannot be assigned safely. Generate the timing again before adding a line."
            )
        claimed[position] = line
        positions[line] = position
    if len(claimed) != len(segments) - malformed:
        raise ValueError(
            f"The stored word payload for '{label}' has more segments than the saved lyric lines. Generate the "
            "timing again before adding a line."
        )
    return positions


def _set_segment_index(segment: Dict[str, Any], index: int) -> None:
    """Point a rewritten word segment at its new 1-based cue, whatever identity key it recorded."""
    for key in SEGMENT_IDENTITY_KEYS:
        if key == "index" or key in segment:
            segment[key] = index


def _placeholder_word_segment(change: Dict[str, Any]) -> Dict[str, Any]:
    """The stored segment for an added line: its real cue, and explicitly no word timings."""
    return {
        "index": change["index"],
        "start": change["new"]["start"],
        "end": change["new"]["end"],
        "duration": round(change["new"]["end"] - change["new"]["start"], 3),
        "text": change["new"]["text"],
        "words": [],
        "timing_source": "manual_unverified",
    }


def _apply_line_edit_to_segment(
    segment: Dict[str, Any],
    change: Dict[str, Any],
    timing: Dict[str, Any],
    unverified_lines: Dict[int, str],
) -> Dict[str, Any]:
    """One stored word segment after its saved line was edited, decided by the saved line's identity.

    ``change`` compares the saved source cue with the new cue, so the words that move are always the words
    that belonged to that saved line. A changed text keeps the old word tokens exactly; a line already
    marked ``text_unverified`` keeps them too across a timing-only edit. Only a genuine shift or scale
    rewrites the tokens.
    """
    updated = dict(segment)
    source = change["source_index"]
    updated["text"] = change["new"]["text"]
    if change["text_changed"]:
        # The old words are kept exactly: moving them under new lyrics would fake an alignment.
        updated["timing_source"] = "text_unverified"
    elif str(updated.get("timing_source") or "") == "text_unverified":
        # This line's stored words were never aligned to its current text (an earlier text edit kept
        # them and said so). A later cue-time edit must not shift or scale them: that would fake an
        # alignment the line never had. Only the cue times move, the word tokens and the
        # ``text_unverified`` source stay, and its warning is retained.
        unverified_lines[source] = _retained_manual_warning(timing, source)
    elif change["timing_transform"] != "none":
        updated["words"] = _retimed_words(
            list(updated.get("words") or []),
            change["old"]["start"],
            change["old"]["end"],
            change["new"]["start"],
            change["new"]["end"],
            change["timing_transform"],
        )
        updated["start"] = change["new"]["start"]
        updated["end"] = change["new"]["end"]
        updated["duration"] = round(change["new"]["end"] - change["new"]["start"], 3)
        updated["timing_source"] = change["timing_source"]
    return updated


def _remap_line_number(value: Any, mapping: Dict[int, int]) -> Any:
    """A stored line number moved onto the new cue order, or left alone when it is not a saved line."""
    if isinstance(value, bool):
        return value
    try:
        number = int(value)
        numeric = float(value)
    except (TypeError, ValueError):
        return value
    if not math.isfinite(numeric) or numeric != number:
        return value
    return mapping.get(number, number)


_LINE_PREFIX = re.compile(r"^Line (\d+):")


def _remap_line_message(message: str, mapping: Dict[int, int]) -> str:
    """Rewrite a leading ``Line N:`` warning prefix after the cues were renumbered."""
    match = _LINE_PREFIX.match(message)
    if not match:
        return message
    line = int(match.group(1))
    new_line = mapping.get(line)
    if new_line is None or new_line == line:
        return message
    return f"Line {new_line}:" + message[match.end():]


def _remap_manual_history(
    edits: List[Any],
    manual_warnings: List[Any],
    mapping: Dict[int, int],
) -> Tuple[List[Any], List[Any]]:
    """Move earlier manual edit records and warnings onto the line numbers the new cue order gives them.

    A saved line keeps its identity while its new 1-based index changes, so the recorded ``line`` and the
    ``Line N:`` warning prefix are rewritten together. Line numbers that are not saved lines are left
    untouched.
    """
    def remap_entry(entry: Any) -> Any:
        if not isinstance(entry, dict):
            return entry
        updated = dict(entry)
        updated["line"] = _remap_line_number(updated.get("line"), mapping)
        for key in ("warning", "message"):
            text = str(updated.get(key) or "")
            if text:
                updated[key] = _remap_line_message(text, mapping)
        return updated

    return (
        [remap_entry(entry) for entry in edits],
        [remap_entry(entry) for entry in manual_warnings],
    )


def _manual_line_warning(change: Dict[str, Any]) -> str:
    line = change["index"]
    if change["text_changed"]:
        return LINE_TEXT_UNVERIFIED_WARNING.format(line=line)
    return LINE_SCALED_WARNING.format(
        line=line,
        old_start=change["old"]["start"],
        old_end=change["old"]["end"],
        new_start=change["new"]["start"],
        new_end=change["new"]["end"],
    )


def _clear_manual_line_edits(timing: Dict[str, Any], line: int) -> List[str]:
    """Drop one line's manual-edit record and its warnings once a refinement replaces that line.

    Returns the warning messages that were removed, so the caller can also drop them from the stem's
    general ``warnings`` list. The refinement's own record and warnings are untouched.
    """
    removed: List[str] = []
    edits = timing.get("manual_edits")
    if isinstance(edits, list):
        kept_edits = []
        for entry in edits:
            if isinstance(entry, dict) and str(entry.get("line")) == str(line):
                message = str(entry.get("warning") or "").strip()
                if message:
                    removed.append(message)
                continue
            kept_edits.append(entry)
        timing["manual_edits"] = kept_edits
    warnings = timing.get("manual_warnings")
    if isinstance(warnings, list):
        kept_warnings = []
        for entry in warnings:
            if isinstance(entry, dict) and str(entry.get("line")) == str(line):
                message = str(entry.get("message") or "").strip()
                if message and message not in removed:
                    removed.append(message)
                continue
            kept_warnings.append(entry)
        timing["manual_warnings"] = kept_warnings
    return removed


def _retained_manual_warning(timing: Dict[str, Any], line: int) -> str:
    """The warning an earlier text edit left for this line, so a cue-time edit can keep saying it."""
    warnings = timing.get("manual_warnings")
    if not isinstance(warnings, list):
        return ""
    for entry in reversed(warnings):
        if isinstance(entry, dict) and str(entry.get("line")) == str(line):
            message = str(entry.get("message") or "").strip()
            if message:
                return message
    return ""


def _json_copy(value: Any) -> Any:
    """A detached copy of a stored JSON payload, so an edit never mutates the caller's object."""
    return json.loads(json.dumps(value))


@_locked_timing_operation
def save_timing_lines(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Save the unified line editor's complete lyric list: SRT, word payload and manifest, atomically.

    ``lines`` is the complete current SRT list (1-based contiguous ``index``, ``start``, ``end``,
    ``text``), never a single delta, so a line that was added, removed or renamed is either fully
    described or rejected before any write. Each line also carries ``source_index``: the saved 1-based
    line it came from, or ``null`` for a line added in the editor. The saved lines must appear exactly
    once each, so a line may move when one is inserted before it but can never be deleted; a same-count
    request without ``source_index`` keeps the legacy meaning (line ``index`` came from line ``index``).
    ``expected_srt_hash`` is required: the saved SRT is re-read and must still hash to it, so a buffer
    opened before a newer generation or refinement cannot overwrite newer cues.

    Word payload rules (the words stay estimates throughout):

    * segments are matched by their recorded 1-based line index; a payload without a usable identity for
      the edited line is rejected instead of editing a repeated lyric line by mistake;
    * adding a line renumbers the cues, so every stored segment is rebuilt in the new cue order under its
      saved line's identity, with the new 1-based index; the word tokens still travel with the saved line;
    * an added line gets a real placeholder segment: its cue, no words, and ``manual_unverified``, so no
      word timing is ever invented for it;
    * unchanged normalized text may still sync the segment's raw text, and never touches the word tokens;
    * changed normalized text keeps every old word time untouched and records a ``text_unverified``
      warning, so nothing pretends the new words were aligned;
    * a line that is already ``text_unverified`` keeps those old words and that source across later
      timing-only edits too: its cue times move, but its word tokens are never shifted or scaled until a
      refinement replaces the line;
    * a start move with the same length shifts word times by that delta (``manual_shift``);
    * a changed duration scales word times linearly from the old interval into the new one
      (``manual_scaled``) with a review warning; pathological zero/negative line durations are rejected.

    Manual edits are recorded in ``timing.manual_edits`` / ``timing.manual_warnings`` and are not added to
    the WhisperX ``refinements`` history. When a line is inserted, the earlier manual records and their
    ``Line N:`` warning prefixes are moved onto the new indices first, so a later refinement still clears
    the right line. Only the stem SRT, its word payload and the manifest are written; the main audio,
    scenes and the approved SRT are untouched, and an approval that used this stem becomes stale through
    :func:`_mark_approval_stale`. Any failed write restores the previous files.
    """
    project = _project_folder(payload.get("project_folder"))
    manifest = load_manifest(project)
    stem = _find_stem(manifest, payload.get("stem_id"))
    label = str(stem.get("label") or stem.get("id") or "stem")
    timing = stem.get("timing") if isinstance(stem.get("timing"), dict) else None
    if not timing or not str(timing.get("srt_path") or ""):
        raise ValueError(f"Generate timing for '{label}' before editing its lines.")
    current_srt = _stored_srt(stem)
    expected_srt_hash = str(payload.get("expected_srt_hash") or "").strip().lower()
    if not expected_srt_hash:
        raise ValueError(
            "The line editor must send the SRT revision it opened (expected_srt_hash), so a newer generation or "
            "refinement is never overwritten. Reopen the timing and save again."
        )
    if not re.fullmatch(r"[0-9a-f]{64}", expected_srt_hash):
        raise ValueError("expected_srt_hash is not a SHA-256 revision. Reopen the timing and save again.")
    current_srt_hash = hashlib.sha256(current_srt.encode("utf-8")).hexdigest()
    if current_srt_hash != expected_srt_hash:
        raise ValueError(
            f"The saved SRT for '{label}' changed while it was open in the line editor (a newer generation or "
            "refinement wrote it). Nothing was saved; reopen the timing and edit the current lines."
        )
    old_cues = parse_srt_cues(current_srt)
    if not old_cues:
        raise ValueError(f"The saved timing for '{label}' has no cues to edit.")
    duration = _stem_duration(stem)
    new_cues, changes = _validated_timing_lines(payload.get("lines"), old_cues, duration, label)
    validation = validate_cues(new_cues, duration or None)
    if not validation["ok"]:
        raise ValueError("The edited lines are not usable: " + " ".join(validation["problems"][:4]))
    changed = [change for change in changes if change["changed"]]
    line_map = [
        {"source_index": change["source_index"], "new_index": change["index"]}
        for change in changes
    ]
    added_lines = [change["index"] for change in changes if change["added"]]
    if not changed:
        # Nothing to write: the editor sent the saved lines back unchanged (the matching-revision case).
        return {
            "ok": True,
            "stem_id": str(stem.get("id")),
            "stem_label": label,
            "srt_text": current_srt,
            "srt_hash": current_srt_hash,
            "cues": new_cues,
            "cue_count": len(new_cues),
            "edited": 0,
            "edited_lines": [],
            "line_map": line_map,
            "added_lines": added_lines,
            "manual_warnings": [],
            "warnings": list(validation["warnings"]),
            "word_payload_updated": False,
            "approval_stale": bool(
                isinstance(manifest.get("approval"), dict) and manifest["approval"].get("stale")
            ),
            "estimated": True,
            "exact": False,
            "estimated_note": ESTIMATED_NOTE,
        }

    old_texts = {
        change["source_index"]: change["old"]["text"] for change in changes if not change["added"]
    }
    old_index_to_new = {
        change["source_index"]: change["index"] for change in changes if not change["added"]
    }
    # A moved or inserted line renumbers the cues, so the stored segments must be rebuilt in the new cue
    # order even when no saved line's text or times changed: the words follow their saved line, not the
    # position that line used to hold.
    needs_rebuild = bool(added_lines) or any(
        change["source_index"] != change["index"] for change in changes
    )
    edit_lines = [change for change in changed if not change["added"]]
    word_lines = [change["source_index"] for change in edit_lines]
    words_path = str(timing.get("words_path") or "")
    original_words_bytes: Optional[bytes] = None
    stored_payload: Any = None
    if words_path and os.path.isfile(words_path):
        with open(words_path, "rb") as handle:
            original_words_bytes = handle.read()
        try:
            stored_payload = json.loads(original_words_bytes.decode("utf-8-sig"))
        except (ValueError, UnicodeDecodeError):
            stored_payload = None
    warnings: List[str] = list(validation["warnings"])
    manual_warnings: List[Dict[str, Any]] = []
    edit_entries: List[Dict[str, Any]] = []
    # Lines whose stored words are still the old, never-aligned words (``text_unverified``). Their cue
    # times may move, but their word tokens must not until a refinement replaces the line. The value is
    # the retained warning message, when the earlier text edit left one.
    unverified_lines: Dict[int, str] = {}
    merged_payload: Any = None
    payload_updated = False
    if needs_rebuild:
        positions = _resolve_all_line_segments(stored_payload, old_cues, label)
        if positions is None:
            warnings.append(
                "The stored word payload has no segments, so only the SRT was updated. Generate the timing again "
                "to restore word timings for these lines."
            )
        else:
            merged_payload = _json_copy(stored_payload)
            stored_segments = merged_payload["segments"]
            ordered_segments: List[Any] = []
            for change in changes:
                if change["added"]:
                    ordered_segments.append(_placeholder_word_segment(change))
                    continue
                segment = _apply_line_edit_to_segment(
                    stored_segments[positions[change["source_index"]]],
                    change,
                    timing,
                    unverified_lines,
                )
                _set_segment_index(segment, change["index"])
                ordered_segments.append(segment)
            merged_payload["segments"] = ordered_segments
            payload_updated = True
    elif word_lines:
        positions = _resolve_line_segments(stored_payload, word_lines, old_texts, label)
        if positions is None:
            warnings.append(
                "The stored word payload has no segments, so only the SRT was updated. Generate the timing again "
                "to restore word timings for these lines."
            )
        else:
            merged_payload = _json_copy(stored_payload)
            segments = merged_payload["segments"]
            for change in edit_lines:
                source = change["source_index"]
                if source not in positions:
                    continue
                segments[positions[source]] = _apply_line_edit_to_segment(
                    segments[positions[source]], change, timing, unverified_lines
                )
            merged_payload["segments"] = segments
            payload_updated = True
    previous_edits = timing.get("manual_edits") if isinstance(timing.get("manual_edits"), list) else []
    previous_manual_warnings = (
        timing.get("manual_warnings") if isinstance(timing.get("manual_warnings"), list) else []
    )
    if any(source != new_index for source, new_index in old_index_to_new.items()):
        # The cues were renumbered, so earlier manual records and warnings still name the old indices.
        # Move them (and their ``Line N:`` prefixes) onto the new order before this edit's records are
        # appended, so a later refinement still clears the line it refined.
        previous_edits, previous_manual_warnings = _remap_manual_history(
            previous_edits, previous_manual_warnings, old_index_to_new
        )
        timing["warnings"] = [
            _remap_line_message(str(item), old_index_to_new)
            for item in (timing.get("warnings") if isinstance(timing.get("warnings"), list) else [])
        ]
    for change in changed:
        line = change["index"]
        if change["added"]:
            # Nothing was ever aligned to an added line, so its record says exactly that: a new cue with
            # no words, not a preserved or shifted alignment.
            message = LINE_ADDED_WARNING.format(line=line)
            edit_entries.append({
                "line": line,
                "source_index": None,
                "added": True,
                "old": None,
                "new": dict(change["new"]),
                "transformation": "add",
                "timing_source": "manual_unverified",
                "word_timing": "none",
                "text_unverified": True,
                "edited_at": time.time(),
                "warning": message,
            })
            manual_warnings.append({"line": line, "kind": "manual_unverified", "message": message})
            warnings.append(message)
            continue
        source = change["source_index"]
        retained = unverified_lines.get(source, "")
        retained_warning = _remap_line_message(retained, old_index_to_new) if retained else ""
        if source in unverified_lines:
            # The cue edit is recorded on its own; the words stay exactly as they were left.
            transformation = (
                change["timing_transform"] if change["timing_transform"] != "none"
                else ("text_only" if change["text_edited"] else "none")
            )
            word_timing = "preserved"
            timing_source = "text_unverified"
            text_unverified = True
        else:
            if change["timing_transform"] != "none":
                transformation = (
                    "text_" + change["timing_transform"] if change["text_changed"] else change["timing_transform"]
                )
            else:
                transformation = "text_only" if change["text_edited"] else "none"
            if change["text_changed"]:
                word_timing = "preserved"
            elif change["timing_transform"] == "shift":
                word_timing = "shifted"
            elif change["timing_transform"] == "scale":
                word_timing = "scaled"
            else:
                word_timing = "unchanged"
            timing_source = change["timing_source"]
            text_unverified = change["text_changed"]
        entry = {
            "line": line,
            "source_index": source,
            "added": False,
            "old": dict(change["old"]),
            "new": dict(change["new"]),
            "transformation": transformation,
            "timing_source": timing_source,
            "word_timing": word_timing,
            "text_unverified": text_unverified,
            "edited_at": time.time(),
        }
        if retained_warning:
            # Keep the earlier text-unverified warning instead of adding a second one; the cue edit is
            # still visible in the response and in this entry's old/new times.
            warnings.append(retained_warning)
        elif change["text_changed"] or change["timing_transform"] == "scale":
            message = _manual_line_warning(change)
            entry["warning"] = message
            manual_warnings.append({"line": line, "kind": timing_source, "message": message})
            warnings.append(message)
        edit_entries.append(entry)
    timing["manual_edits"] = [
        entry for entry in previous_edits if isinstance(entry, dict)
    ][-MANUAL_EDIT_HISTORY_LIMIT:] + edit_entries
    timing["manual_edits"] = timing["manual_edits"][-MANUAL_EDIT_HISTORY_LIMIT:]
    timing["manual_warnings"] = (previous_manual_warnings + manual_warnings)[-MANUAL_EDIT_HISTORY_LIMIT:]
    warnings = _unique_strings(warnings)
    try:
        previous_edit_count = int(timing.get("manual_edit_count") or 0)
    except (TypeError, ValueError):
        previous_edit_count = 0

    new_srt_text = format_srt_cues(new_cues)
    srt_path = str(timing.get("srt_path") or "")
    if not srt_path:
        raise ValueError("The saved SRT path is missing. Generate the timing again.")
    with open(srt_path, "rb") as handle:
        original_srt_bytes = handle.read()
    now = time.time()
    history = timing.get("history") if isinstance(timing.get("history"), list) else []
    previous_warnings = timing.get("warnings") if isinstance(timing.get("warnings"), list) else []
    srt_written = False
    words_written = False
    try:
        _atomic_write_text(srt_path, new_srt_text)
        srt_written = True
        if payload_updated and merged_payload is not None and words_path:
            _atomic_write_json(words_path, merged_payload)
            words_written = True
        timing.update({
            "srt_hash": hashlib.sha256(new_srt_text.encode("utf-8")).hexdigest(),
            "cue_count": len(new_cues),
            "word_count": len(_payload_words(merged_payload)) if payload_updated else timing.get("word_count"),
            "edited": True,
            "edited_at": now,
            "manual_edit_count": previous_edit_count + len(changed),
            "warnings": list(dict.fromkeys([str(item) for item in previous_warnings] + warnings)),
            "history": (history + [{
                "srt_hash": current_srt_hash,
                "generated_at": timing.get("generated_at"),
                "replaced_at": now,
                "edited_lines": [change["index"] for change in changed],
                "added_lines": added_lines,
            }])[-10:],
            "estimated": True,
            "exact": False,
            "estimated_note": ESTIMATED_NOTE,
        })
        stem["review_status"] = "needs_review"
        stem["last_error"] = ""
        stem["updated_at"] = now
        timing["review_status"] = "needs_review"
        stale_reason = (
            f"The approved timing is stale: {len(changed)} line"
            f"{'s were' if len(changed) != 1 else ' was'} edited"
        )
        if added_lines:
            stale_reason += (
                f" and {len(added_lines)} line{'s were' if len(added_lines) != 1 else ' was'} added"
            )
        stale_reason += " in the line editor after approval. Review the edited lines and approve the timing again."
        _mark_approval_stale(manifest, stem.get("id"), stale_reason)
        _save_manifest(project, manifest)
    except BaseException as exc:
        rollback_errors = []
        if words_written:
            try:
                _restore_file_bytes(words_path, original_words_bytes)
            except Exception as rollback_exc:
                rollback_errors.append(f"word payload: {rollback_exc}")
        if srt_written:
            try:
                _restore_file_bytes(srt_path, original_srt_bytes)
            except Exception as rollback_exc:
                rollback_errors.append(f"SRT: {rollback_exc}")
        if rollback_errors:
            raise RuntimeError(
                f"Saving the edited timing lines failed and the previous files could not be fully restored: {exc}; "
                + "; ".join(rollback_errors)
            ) from exc
        raise
    return {
        "ok": True,
        "stem": _clean_stem(stem),
        "stem_id": str(stem.get("id")),
        "stem_label": label,
        "srt_text": new_srt_text,
        "srt_hash": timing["srt_hash"],
        "cues": new_cues,
        "cue_count": len(new_cues),
        "edited": len(changed),
        "edited_lines": [
            {
                "line": entry["line"],
                "source_index": entry.get("source_index"),
                "added": bool(entry.get("added")),
                "transformation": entry["transformation"],
                "timing_source": entry["timing_source"],
                "word_timing": entry["word_timing"],
                "text_unverified": bool(entry.get("text_unverified")),
                "start_delta": change["start_delta"],
                "duration_delta": change["duration_delta"],
                "text_changed": change["text_changed"],
            }
            for change, entry in zip(changed, edit_entries)
        ],
        "line_map": line_map,
        "added_lines": added_lines,
        "manual_warnings": manual_warnings,
        "warnings": warnings,
        "word_payload_updated": payload_updated,
        "approval_stale": bool(
            isinstance(manifest.get("approval"), dict) and manifest["approval"].get("stale")
        ),
        "main_audio_unchanged": True,
        "scenes_unchanged": True,
        "estimated": True,
        "exact": False,
        "estimated_note": ESTIMATED_NOTE,
    }


# ----------------------------------------------------------------------------------------------------------------------
# Local two-pass refinement: re-run one saved lyric line on a padded crop of the stem audio.
# ----------------------------------------------------------------------------------------------------------------------

def normalize_refine_padding(value: Any, default: float = REFINE_DEFAULT_PADDING_SECONDS) -> float:
    """Padding around a selected cue, clamped to the allowed 0.25-1.0 s range."""
    try:
        padding = float(value)
    except (TypeError, ValueError):
        padding = float(default)
    if not math.isfinite(padding):
        padding = float(default)
    return min(REFINE_MAX_PADDING_SECONDS, max(REFINE_MIN_PADDING_SECONDS, padding))


def refine_crop_bounds(
    cue_start: Any,
    cue_end: Any,
    padding: Any = REFINE_DEFAULT_PADDING_SECONDS,
    duration: Any = None,
) -> Tuple[float, float, float]:
    """``(crop_start, crop_end, padding)`` for one cue: start at max(0, start-padding), end at
    min(stem duration, end+padding). Nothing is silently extended past the stem audio."""
    try:
        start = float(cue_start)
        end = float(cue_end)
    except (TypeError, ValueError):
        raise ValueError("The selected line has a missing or non-numeric time.")
    if not (math.isfinite(start) and math.isfinite(end)):
        raise ValueError("The selected line has a non-finite time.")
    if end <= start + CUE_EPSILON:
        raise ValueError(f"The selected line ends at or before it starts ({start:.3f} to {end:.3f}).")
    try:
        audio_duration = float(duration)
    except (TypeError, ValueError):
        audio_duration = 0.0
    if not math.isfinite(audio_duration) or audio_duration <= 0:
        raise ValueError("The stem audio duration is unknown, so a crop cannot be prepared.")
    applied_padding = normalize_refine_padding(padding)
    crop_start = max(0.0, start - applied_padding)
    crop_end = min(audio_duration, end + applied_padding)
    if crop_end <= crop_start + CUE_EPSILON:
        raise ValueError(
            f"The selected line at {start:.3f}-{end:.3f}s is outside the stem audio ({audio_duration:.3f}s)."
        )
    return round(crop_start, 3), round(crop_end, 3), applied_padding


def _stem_duration(stem: Dict[str, Any]) -> float:
    """The stem's audio duration, probed from the file with the recorded value only as a fallback."""
    path = str(stem.get("file_path") or "")
    if path and os.path.isfile(path):
        probed = _probe_audio(path).get("duration_seconds")
        if probed:
            try:
                value = float(probed)
                if math.isfinite(value) and value > 0:
                    return value
            except (TypeError, ValueError):
                pass
    try:
        value = float(stem.get("duration_seconds"))
    except (TypeError, ValueError):
        value = 0.0
    return value if math.isfinite(value) and value > 0 else 0.0


def _ffmpeg_executable() -> str:
    executable = shutil.which("ffmpeg")
    if executable:
        return executable
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:
        raise RuntimeError("ffmpeg was not found. Install ffmpeg or imageio-ffmpeg to crop stem audio.") from exc


def _write_crop_audio(source_path: str, target_path: str, start: float, duration: float) -> str:
    """Write ``duration`` seconds of the stem starting at ``start`` into ``target_path``.

    A PCM WAV stem is sliced with the standard ``wave`` module, so no external tool is needed for the
    common case. Other formats (or a WAV ``wave`` cannot read) use ffmpeg. The source is only read; the
    main project audio is never involved.
    """
    if duration <= 0:
        raise ValueError("The audio crop has no duration.")
    target = os.path.abspath(target_path)
    os.makedirs(os.path.dirname(target), exist_ok=True)
    try:
        with wave.open(source_path, "rb") as reader:
            rate = int(reader.getframerate() or 0)
            channels = int(reader.getnchannels() or 0)
            sample_width = int(reader.getsampwidth() or 0)
            if rate > 0 and channels > 0 and sample_width > 0:
                frames_total = int(reader.getnframes() or 0)
                start_frame = max(0, min(frames_total, int(round(start * rate))))
                frame_count = max(1, int(round(duration * rate)))
                reader.setpos(start_frame)
                frames = reader.readframes(frame_count)
                fd, temporary = tempfile.mkstemp(
                    prefix=f".{os.path.basename(target)}.", suffix=".tmp", dir=os.path.dirname(target)
                )
                try:
                    with os.fdopen(fd, "wb") as handle:
                        with wave.open(handle, "wb") as writer:
                            writer.setnchannels(channels)
                            writer.setsampwidth(sample_width)
                            writer.setframerate(rate)
                            writer.writeframes(frames)
                    os.replace(temporary, target)
                except BaseException:
                    try:
                        os.unlink(temporary)
                    except OSError:
                        pass
                    raise
                if os.path.isfile(target) and os.path.getsize(target) > 0:
                    return target
    except (wave.Error, OSError, EOFError, ValueError):
        pass
    command = [
        _ffmpeg_executable(),
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-ss",
        f"{float(start):.6f}",
        "-i",
        source_path,
        "-t",
        f"{float(duration):.6f}",
        "-vn",
        "-ac",
        "2",
        "-ar",
        "44100",
        "-c:a",
        "pcm_s16le",
        target,
    ]
    result = subprocess.run(command, capture_output=True, text=True, errors="replace", check=False)
    if result.returncode != 0:
        raise RuntimeError((result.stderr or result.stdout or "ffmpeg failed to crop the stem audio.").strip())
    if not os.path.isfile(target) or os.path.getsize(target) <= 0:
        raise ValueError("The stem audio crop finished, but the crop file was not created.")
    return target


def _refine_ready_stem(project: str, payload: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], List[Dict[str, Any]], str]:
    """Load the manifest, stem and its saved timing/cues, and verify the timing still belongs to its audio."""
    manifest = load_manifest(project)
    stem = _find_stem(manifest, payload.get("stem_id"))
    label = str(stem.get("label") or stem.get("id") or "stem")
    timing = stem.get("timing") if isinstance(stem.get("timing"), dict) else None
    if not timing or not str(timing.get("srt_path") or ""):
        raise ValueError(f"Generate timing for '{label}' before refining a line.")
    file_path = str(stem.get("file_path") or "")
    if not file_path or not os.path.isfile(file_path):
        raise ValueError(f"The audio file for '{label}' is missing. Add the stem again.")
    current_hash = _hash_file(file_path)
    recorded_hash = str(stem.get("source_hash") or "")
    timing_hash = str(timing.get("source_hash") or "")
    if recorded_hash and current_hash != recorded_hash:
        raise ValueError(
            f"The audio file for '{label}' changed on disk after it was imported. Add the stem again before refining."
        )
    if timing.get("stale") or (timing_hash and timing_hash != current_hash):
        raise ValueError(
            f"The timing for '{label}' is stale because its audio changed. Generate the timing again before refining."
        )
    expected_hash = str(payload.get("expected_source_hash") or "").strip()
    if expected_hash and current_hash != expected_hash:
        raise ValueError(
            f"The audio for '{label}' changed after this refinement was prepared, so the result was not applied. "
            "Prepare the crop again."
        )
    try:
        srt_text = _stored_srt(stem)
    except ValueError as exc:
        raise ValueError(f"The saved SRT for '{label}' is missing: {exc}")
    try:
        cues = parse_srt_cues(srt_text)
    except ValueError as exc:
        raise ValueError(f"The saved SRT for '{label}' is malformed: {exc}")
    duration = _stem_duration(stem)
    validation = validate_cues(cues, duration or None)
    if not validation["ok"]:
        raise ValueError(f"The saved timing for '{label}' is not usable: " + " ".join(validation["problems"][:4]))
    return manifest, stem, timing, cues, srt_text


def prepare_refine_crop(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Prepare a padded crop of one saved lyric line for a local second pass.

    Returns the crop file, ``crop_start``/``crop_end``, the exact reference lyric (the cue's own text)
    and the stem's source hash. Nothing about the stem's timing, approval or the main audio changes.
    The line is a 1-based SRT line number. Padding defaults to 0.5 s and is clamped to 0.25-1.0 s.
    """
    project = _project_folder(payload.get("project_folder"))
    _manifest, stem, _timing, cues, srt_text = _refine_ready_stem(project, payload)
    label = str(stem.get("label") or stem.get("id") or "stem")
    try:
        line = int(payload.get("line"))
    except (TypeError, ValueError):
        raise ValueError("Choose a 1-based SRT line number to refine.")
    if line < 1 or line > len(cues):
        raise ValueError(
            f"Line {line} is outside '{label}' (1 to {len(cues)})."
        )
    cue = cues[line - 1]
    duration = _stem_duration(stem)
    crop_start, crop_end, padding = refine_crop_bounds(
        cue.get("start"), cue.get("end"), payload.get("padding_seconds", REFINE_DEFAULT_PADDING_SECONDS), duration
    )
    reference_line = str(cue.get("text") or "").strip()
    if not reference_line:
        raise ValueError(f"Line {line} has no lyric text, so it cannot be refined.")
    srt_hash = hashlib.sha256(srt_text.encode("utf-8")).hexdigest()
    expected_cue = {
        "index": line,
        "start": round(float(cue.get("start") or 0.0), 3),
        "end": round(float(cue.get("end") or 0.0), 3),
        "text": reference_line,
    }
    # A unique name per preparation: a second prepare must never overwrite the crop still being queued.
    crop_token = secrets.token_hex(8)
    folder = os.path.join(os.path.dirname(str(stem.get("file_path"))), "refine")
    crop_path = os.path.join(folder, f"line-{line:04d}-{crop_token}.wav")
    _write_crop_audio(str(stem.get("file_path")), crop_path, crop_start, crop_end - crop_start)
    crop_sha256 = _hash_file(crop_path)
    source_hash = _hash_file(str(stem.get("file_path")))
    return {
        "ok": True,
        "stem_id": str(stem.get("id")),
        "stem_label": label,
        "line": line,
        "cue": dict(expected_cue),
        "expected_cue": dict(expected_cue),
        "reference_line": reference_line,
        "reference_lyric": reference_line,
        "padding_seconds": padding,
        "crop_start": crop_start,
        "crop_end": crop_end,
        "crop_duration_seconds": round(crop_end - crop_start, 3),
        "crop_path": crop_path,
        "crop_token": crop_token,
        "crop_sha256": crop_sha256,
        "expected_srt_hash": srt_hash,
        "srt_hash": srt_hash,
        "expected_source_hash": source_hash,
        "source_hash": source_hash,
        "main_audio_unchanged": True,
        "estimated": True,
        "exact": False,
        "estimated_note": ESTIMATED_NOTE,
    }


# ----------------------------------------------------------------------------------------------------------------------
# Audio review of one candidate: serve the prepared crop and its waveform, never a raw audio path.
#
# The browser only sends the candidate's own binding (project, stem id, 1-based line, crop token and
# crop SHA-256). The crop is reconstructed from the manifest as the unique ``line-<line>-<token>.wav``
# inside that stem's ``refine`` folder, so no request field can name a file. Symlinks are resolved and
# must stay inside the refine folder and the project, the crop must be a WAV, and its bytes must still
# hash to the expected value before a byte is served or decoded. Peaks read only that crop, never the
# main project audio or the full stem.
# ----------------------------------------------------------------------------------------------------------------------

REVIEW_DEFAULT_PEAKS = 2000
# The review panel clamps its own request to 20000; keep the server cap identical so a wider canvas
# still gets a bounded waveform instead of a rejection.
REVIEW_MAX_PEAKS = 20000
REVIEW_CROP_TOKEN_RE = re.compile(r"^[0-9a-f]{8,64}$")
REVIEW_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class TimingReviewError(ValueError):
    """A review request rejected with an HTTP status the routes can return unchanged.

    ``404`` means the project, stem, saved line or prepared crop was not found; ``400`` means the
    request did not validate (line, token, hash, WAV extension, ``max_points``, or a path that escapes
    the stem's refine folder). Callers never fall back to another file.
    """

    def __init__(self, message: Any, status: int = 400) -> None:
        super().__init__(str(message))
        self.status = int(status)


def _review_line(value: Any) -> int:
    """The candidate's 1-based line number; a bool, fraction or non-number is rejected."""
    if isinstance(value, bool):
        raise TimingReviewError("Choose the candidate's 1-based line number.")
    if isinstance(value, float) and not value.is_integer():
        raise TimingReviewError("Choose the candidate's 1-based line number.")
    try:
        line = int(value) if isinstance(value, (int, float)) else int(str(value).strip())
    except (TypeError, ValueError, OverflowError):
        raise TimingReviewError("Choose the candidate's 1-based line number.")
    if line < 1:
        raise TimingReviewError("Choose the candidate's 1-based line number (1 or greater).")
    return line


def normalize_review_max_points(value: Any) -> int:
    """Waveform point count for review peaks: default 2000, clamped range rejected at the edges."""
    if value is None or str(value).strip() == "":
        return REVIEW_DEFAULT_PEAKS
    if isinstance(value, bool):
        raise TimingReviewError(f"max_points must be a whole number between 1 and {REVIEW_MAX_PEAKS}.")
    try:
        points = int(value)
        numeric = float(value)
    except (TypeError, ValueError):
        raise TimingReviewError(f"max_points must be a whole number between 1 and {REVIEW_MAX_PEAKS}.")
    if not math.isfinite(numeric) or numeric != points or points < 1 or points > REVIEW_MAX_PEAKS:
        raise TimingReviewError(f"max_points must be a whole number between 1 and {REVIEW_MAX_PEAKS}.")
    return points


def _review_cues(stem: Dict[str, Any], label: str) -> List[Dict[str, Any]]:
    timing = stem.get("timing") if isinstance(stem.get("timing"), dict) else None
    if not timing or not str(timing.get("srt_path") or "").strip():
        raise TimingReviewError(f"Generate timing for '{label}' before reviewing a line.", 404)
    try:
        return parse_srt_cues(_stored_srt(stem))
    except ValueError as exc:
        raise TimingReviewError(f"The saved timing for '{label}' could not be read: {exc}")


def _review_refine_folder(project: str, stem: Dict[str, Any], label: str) -> str:
    """Real path of the stem's ``refine`` folder, which must stay inside the Timing Stems folder."""
    stem_path = str(stem.get("file_path") or "").strip()
    if not stem_path:
        raise TimingReviewError(f"The audio file for '{label}' is missing. Add the stem again.", 404)
    if not os.path.isabs(stem_path):
        stem_path = os.path.join(project, stem_path)
    stems_root = os.path.realpath(timing_stems_folder(project))
    stem_real = os.path.realpath(stem_path)
    try:
        stem_contained = os.path.commonpath([stems_root, stem_real]) == stems_root
    except ValueError:
        stem_contained = False
    if not stem_contained or stem_real == stems_root:
        raise TimingReviewError(
            f"The audio file for '{label}' resolves outside the Timing Stems folder. Add the stem again."
        )
    folder = os.path.realpath(os.path.join(os.path.dirname(stem_real), "refine"))
    try:
        contained = os.path.commonpath([stems_root, folder]) == stems_root
    except ValueError:
        contained = False
    if not contained or folder == stems_root:
        raise TimingReviewError(
            f"The refine folder for '{label}' resolves outside the Timing Stems folder. Add the stem again."
        )
    if not os.path.isdir(folder):
        raise TimingReviewError(f"No prepared crops exist for '{label}'. Prepare the crop again.", 404)
    return folder


def resolve_review_crop(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Resolve exactly one candidate's prepared crop, from manifest data only.

    The request carries no filesystem path. The project opens through the manifest helpers, the stem
    is found by id, and the crop is the unique ``line-<line>-<token>.wav`` in that stem's ``refine``
    folder. The resolved file must stay inside the refine folder and the project (so a symlink escape
    is rejected), must be a WAV, and must still hash to ``crop_sha256`` before it is returned.
    """
    if not isinstance(payload, dict):
        raise TimingReviewError("A timing stem review request must be an object.")
    try:
        project = _project_folder(payload.get("project_folder"))
        manifest = load_manifest(project)
    except ValueError as exc:
        raise TimingReviewError(exc)
    stem_id = str(payload.get("stem_id") or "").strip()
    try:
        stem = _find_stem(manifest, stem_id)
    except ValueError as exc:
        raise TimingReviewError(exc, 404)
    label = str(stem.get("label") or stem.get("id") or "stem")
    line = _review_line(payload.get("line"))
    cues = _review_cues(stem, label)
    if line > len(cues):
        raise TimingReviewError(f"Line {line} is outside '{label}' (1 to {len(cues)}).")
    token = str(payload.get("crop_token") or "").strip()
    if not REVIEW_CROP_TOKEN_RE.match(token):
        raise TimingReviewError("The prepared crop token is missing or malformed. Prepare the crop again.")
    expected_hash = str(payload.get("crop_sha256") or "").strip().lower()
    if not REVIEW_SHA256_RE.match(expected_hash):
        raise TimingReviewError("The prepared crop SHA-256 is missing or malformed. Prepare the crop again.")
    folder = _review_refine_folder(project, stem, label)
    crop_name = f"line-{line:04d}-{token}.wav"
    crop_path = os.path.join(folder, crop_name)
    if not os.path.isfile(crop_path):
        raise TimingReviewError(
            f"The prepared crop for line {line} of '{label}' was not found. Prepare the crop again.", 404
        )
    real_crop = os.path.realpath(crop_path)
    try:
        contained = os.path.commonpath([folder, real_crop]) == folder
    except ValueError:
        contained = False
    if not contained:
        raise TimingReviewError("The prepared crop resolves outside this stem's refine folder.")
    if os.path.splitext(real_crop)[1].lower() != ".wav":
        raise TimingReviewError("Only WAV crops can be reviewed.")
    if not os.path.isfile(real_crop):
        raise TimingReviewError(
            f"The prepared crop for line {line} of '{label}' was not found. Prepare the crop again.", 404
        )
    if _hash_file(real_crop).lower() != expected_hash:
        raise TimingReviewError(
            f"The prepared crop for line {line} of '{label}' changed or was replaced. Prepare the crop again."
        )
    return {
        "project": project,
        "stem": stem,
        "stem_id": str(stem.get("id")),
        "stem_label": label,
        "line": line,
        "cue": dict(cues[line - 1]),
        "crop_path": real_crop,
        "crop_token": token,
        "crop_sha256": expected_hash,
        "refine_folder": folder,
    }


def review_crop_audio_path(payload: Dict[str, Any]) -> str:
    """Absolute path of the verified prepared crop, for ``web.FileResponse``."""
    return resolve_review_crop(payload)["crop_path"]


def review_crop_bounds(
    cue_start: Any,
    cue_end: Any,
    crop_duration: Any,
    stem_duration: Any = None,
) -> Tuple[float, float]:
    """Full-song ``(crop_start, crop_end)`` of the prepared crop, rebuilt from its own duration.

    ``prepare_refine_crop`` pads the saved cue equally on both sides and clamps at the stem audio's
    edges, so the crop length is the line length plus twice the padding. Rebuilding the bounds from
    that length is exact for an unclamped crop and for either edge clamp (the clamp is re-applied here).
    The result is review labelling only; nothing is written.
    """
    try:
        start = float(cue_start)
        end = float(cue_end)
        duration = float(crop_duration)
    except (TypeError, ValueError):
        raise TimingReviewError("The saved line or the prepared crop has no usable duration.")
    if not all(math.isfinite(value) for value in (start, end, duration)) or duration <= 0:
        raise TimingReviewError("The prepared crop has no usable duration.")
    if end <= start + CUE_EPSILON:
        raise TimingReviewError("The saved line has no positive duration.")
    line_length = end - start
    if duration + REFINE_CROP_TOLERANCE_SECONDS < line_length:
        raise TimingReviewError("The prepared crop is shorter than the saved line. Prepare the crop again.")
    padding = (duration - line_length) / 2.0
    crop_start = start - padding
    crop_end = crop_start + duration
    try:
        stem_length = float(stem_duration)
    except (TypeError, ValueError):
        stem_length = 0.0
    if not math.isfinite(stem_length) or stem_length <= 0:
        stem_length = 0.0
    if crop_start < 0:
        crop_start, crop_end = 0.0, duration
    elif stem_length and crop_end > stem_length + REFINE_CROP_TOLERANCE_SECONDS:
        crop_end, crop_start = stem_length, max(0.0, stem_length - duration)
    if crop_start > start + REFINE_CROP_TOLERANCE_SECONDS or crop_end < end - REFINE_CROP_TOLERANCE_SECONDS:
        raise TimingReviewError("The prepared crop does not cover the saved line. Prepare the crop again.")
    return round(crop_start, 3), round(crop_end, 3)


def review_crop_peaks(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Waveform peaks for one candidate's prepared crop, with its full-song crop bounds.

    Only the crop is decoded: the main audio and the rest of the stem are never touched. The peak
    count defaults to 2000 and is capped at 20000 so a canvas cannot ask for a whole-file sidecar.
    """
    resolved = resolve_review_crop(payload)
    max_points = normalize_review_max_points(payload.get("max_points"))
    from .audio import _read_audio_peaks  # delayed: torch/ComfyUI must not load with this module

    try:
        info = _read_audio_peaks(resolved["crop_path"], max_points)
    except Exception as exc:
        raise TimingReviewError(f"The prepared crop could not be decoded for a waveform: {exc}") from exc
    peaks = [round(float(value), 6) for value in (info.get("peaks") or [])]
    try:
        duration = float(info.get("duration") or 0.0)
    except (TypeError, ValueError):
        duration = 0.0
    if not math.isfinite(duration) or duration <= 0:
        raise TimingReviewError("The prepared crop has no usable duration.")
    requested_start = payload.get("crop_start")
    requested_end = payload.get("crop_end")
    if requested_start is not None or requested_end is not None:
        # Accepted edits change the cue, not the prepared crop. Use the candidate's original bounds,
        # never rebuild them from that edited cue. The times label only this hash-verified audio file.
        if requested_start is None or requested_end is None:
            raise TimingReviewError("Both prepared crop bounds are required when either is supplied.")
        try:
            crop_start = float(requested_start)
            crop_end = float(requested_end)
        except (TypeError, ValueError):
            raise TimingReviewError("The prepared crop bounds are invalid.")
        stem_length = float(_stem_duration(resolved["stem"]) or 0.0)
        if (
            not all(math.isfinite(value) for value in (crop_start, crop_end, stem_length))
            or crop_start < 0
            or crop_end <= crop_start
            or abs((crop_end - crop_start) - duration) > 0.01
            or (stem_length and crop_end > stem_length + REFINE_CROP_TOLERANCE_SECONDS)
        ):
            raise TimingReviewError("The prepared crop bounds do not match the crop audio. Prepare the crop again.")
        crop_start, crop_end = round(crop_start, 3), round(crop_end, 3)
    else:
        crop_start, crop_end = review_crop_bounds(
            resolved["cue"].get("start"), resolved["cue"].get("end"), duration, _stem_duration(resolved["stem"])
        )
    return {
        "ok": True,
        "peaks": peaks,
        "duration": round(duration, 4),
        "sample_rate": int(info.get("sample_rate") or 0),
        "channels": int(info.get("channels") or 0),
        "crop_start": crop_start,
        "crop_end": crop_end,
    }


def _review_protected_paths(project: str, stem: Dict[str, Any], timing: Dict[str, Any]) -> set:
    """Files a crop disposal must never remove: manifest, SRT/word payload, approvals and the stem audio."""
    protected = {os.path.realpath(os.path.join(timing_stems_folder(project), MANIFEST_NAME))}
    for value in (
        stem.get("file_path"),
        timing.get("srt_path"),
        timing.get("words_path"),
    ):
        text = str(value or "").strip()
        if not text:
            continue
        if not os.path.isabs(text):
            text = os.path.join(project, text)
        protected.add(os.path.realpath(text))
    return protected


def delete_review_crop(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Delete exactly one candidate's own prepared crop, after the same binding checks as review.

    The request carries no path: :func:`resolve_review_crop` rebuilds the unique
    ``line-<line>-<token>.wav`` from the manifest, checks realpath containment inside the stem's
    refine folder, requires a WAV, and requires the file to still hash to ``crop_sha256``. Only that
    one resolved file is unlinked, so the manifest, SRT, word payload, approved snapshot and stem or
    main audio can never be named. A second delete of the same crop is a ``404`` because the binding
    no longer resolves to an existing file.

    Nothing else changes: the manifest, the saved timing, the word payload, the review state and the
    approval are untouched, so a disposal cannot make timing stale or alter a cue.
    """
    if not isinstance(payload, dict):
        raise TimingReviewError("A timing stem review request must be an object.")
    resolved = resolve_review_crop(payload)
    crop_path = resolved["crop_path"]
    timing = resolved["stem"].get("timing") if isinstance(resolved["stem"].get("timing"), dict) else {}
    refine_folder = resolved["refine_folder"]
    expected_name = f"line-{resolved['line']:04d}-{resolved['crop_token']}.wav"
    # Defense in depth: the resolved file must still be this stem's own crop, not another file that
    # happens to sit in the refine folder (or the manifest, SRT, word payload, approvals, stem audio).
    if os.path.basename(crop_path) != expected_name:
        raise TimingReviewError("The prepared crop does not match its binding, so it was not deleted.", 404)
    if os.path.splitext(crop_path)[1].lower() != ".wav":
        raise TimingReviewError("Only a prepared WAV crop can be deleted.", 404)
    try:
        contained = os.path.commonpath([refine_folder, crop_path]) == refine_folder
    except ValueError:
        contained = False
    if not contained or crop_path in _review_protected_paths(resolved["project"], resolved["stem"], timing):
        raise TimingReviewError("The prepared crop resolves outside this stem's refine folder.", 400)
    if not os.path.isfile(crop_path):
        raise TimingReviewError(
            f"The prepared crop for line {resolved['line']} of '{resolved['stem_label']}' was not found. "
            "Prepare the crop again.",
            404,
        )
    try:
        os.unlink(crop_path)
    except FileNotFoundError:
        raise TimingReviewError(
            f"The prepared crop for line {resolved['line']} of '{resolved['stem_label']}' was not found. "
            "Prepare the crop again.",
            404,
        )
    except OSError as exc:
        raise TimingReviewError(f"The prepared crop could not be deleted: {exc}")
    return {"ok": True, "deleted": True}


# ----------------------------------------------------------------------------------------------------------------------
# Full stem media: play and draw one stem's whole source audio, never a raw path.
#
# The browser sends the same manifest binding the review routes use (project folder, stem id) plus the
# stem's expected source SHA-256. The file comes from the manifest record only, so no request field
# can name a path: the file is resolved through realpath, must stay inside
# ``<project>/project_audio/timing_stems``, must carry a supported audio extension, must still hash to
# the expected value, and must still match the hash the manifest recorded. The main project audio, the
# project SRT, the manifest and any approval are read here and never written.
#
# Waveform peaks are the expensive part, so a small keyed cache holds the decoded result for
# ``(real path, source SHA-256, point count)``. The hash is part of the key, so a replaced stem can
# never be served a stale waveform. The source bytes are re-hashed on every request: the cache saves
# the decode, not the integrity check.
# ----------------------------------------------------------------------------------------------------------------------

STEM_PEAKS_DEFAULT_POINTS = 4000
# A whole song is far longer than one line crop, so the default stays at 4000 points. The cap matches
# the review panel's 20000 so a wide canvas still gets a bounded waveform instead of a rejection.
STEM_PEAKS_MAX_POINTS = 20000
STEM_PEAKS_CACHE_ENTRIES = 8

_STEM_PEAKS_CACHE: "OrderedDict[Tuple[str, str, int], Dict[str, Any]]" = OrderedDict()
_STEM_PEAKS_CACHE_LOCK = threading.Lock()


class TimingStemMediaError(ValueError):
    """A full-stem media request rejected with an HTTP status the routes can return unchanged.

    ``404`` means the project, stem or stem audio file was not found; ``400`` means the request did
    not validate (stem id, source SHA-256, ``max_points``, audio extension, or a path that resolves
    outside the Timing Stems folder). Callers never fall back to another file.
    """

    def __init__(self, message: Any, status: int = 400) -> None:
        super().__init__(str(message))
        self.status = int(status)


def normalize_stem_max_points(value: Any) -> int:
    """Waveform point count for a whole stem: default 4000, whole numbers only, capped at 20000."""
    if value is None or str(value).strip() == "":
        return STEM_PEAKS_DEFAULT_POINTS
    if isinstance(value, bool):
        raise TimingStemMediaError(f"max_points must be a whole number between 1 and {STEM_PEAKS_MAX_POINTS}.")
    try:
        points = int(value)
        numeric = float(value)
    except (TypeError, ValueError):
        raise TimingStemMediaError(f"max_points must be a whole number between 1 and {STEM_PEAKS_MAX_POINTS}.")
    if not math.isfinite(numeric) or numeric != points or points < 1 or points > STEM_PEAKS_MAX_POINTS:
        raise TimingStemMediaError(f"max_points must be a whole number between 1 and {STEM_PEAKS_MAX_POINTS}.")
    return points


def resolve_stem_source_audio(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Resolve one stem's whole source audio from manifest data only.

    The request carries no filesystem path: the project opens through the manifest helpers, the stem
    is found by id, and the audio is the ``file_path`` the manifest recorded for that stem. The
    resolved file must stay inside ``<project>/project_audio/timing_stems`` (so a symlink or ``..``
    escape is rejected), must be a supported audio file, must still hash to the requested
    ``source_hash``, and must still match the hash the manifest recorded. Nothing is written.
    """
    if not isinstance(payload, dict):
        raise TimingStemMediaError("A timing stem media request must be an object.")
    try:
        project = _project_folder(payload.get("project_folder"))
        manifest = load_manifest(project)
    except ValueError as exc:
        raise TimingStemMediaError(exc)
    stem_id = str(payload.get("stem_id") or "").strip()
    try:
        stem = _find_stem(manifest, stem_id)
    except ValueError as exc:
        raise TimingStemMediaError(exc, 404)
    label = str(stem.get("label") or stem.get("id") or "stem")
    expected_hash = str(payload.get("source_hash") or "").strip().lower()
    if not REVIEW_SHA256_RE.match(expected_hash):
        raise TimingStemMediaError("The stem audio SHA-256 is missing or malformed.")
    recorded_hash = str(stem.get("source_hash") or "").strip().lower()
    if recorded_hash and recorded_hash != expected_hash:
        raise TimingStemMediaError(f"The audio for '{label}' changed since it was added. Add the stem again.")
    raw_path = str(stem.get("file_path") or "").strip()
    if not raw_path:
        raise TimingStemMediaError(f"The audio file for '{label}' is missing. Add the stem again.", 404)
    if not os.path.isabs(raw_path):
        raw_path = os.path.join(project, raw_path)
    stems_root = os.path.realpath(timing_stems_folder(project))
    real_path = os.path.realpath(raw_path)
    try:
        contained = os.path.commonpath([stems_root, real_path]) == stems_root
    except ValueError:
        contained = False
    if not contained or real_path == stems_root:
        raise TimingStemMediaError(f"The audio file for '{label}' resolves outside the Timing Stems folder.")
    if not os.path.isfile(real_path):
        raise TimingStemMediaError(f"The audio file for '{label}' was not found. Add the stem again.", 404)
    if os.path.splitext(real_path)[1].lower() not in AUDIO_EXTENSIONS:
        raise TimingStemMediaError(f"The audio file for '{label}' is not a supported audio format.")
    current_hash = _hash_file(real_path)
    if current_hash.lower() != expected_hash:
        raise TimingStemMediaError(f"The audio for '{label}' changed on disk. Add the stem again.")
    return {
        "project": project,
        "stem": stem,
        "stem_id": str(stem.get("id")),
        "stem_label": label,
        "audio_path": real_path,
        "source_hash": current_hash,
        "stems_root": stems_root,
    }


def stem_source_audio_path(payload: Dict[str, Any]) -> str:
    """Absolute path of the verified whole stem audio, for ``web.FileResponse``."""
    return resolve_stem_source_audio(payload)["audio_path"]


def _stem_peaks_cache_get(key: Tuple[str, str, int]) -> Optional[Dict[str, Any]]:
    """A cached waveform for this exact path, hash and point count, or ``None``. Returns a copy."""
    with _STEM_PEAKS_CACHE_LOCK:
        entry = _STEM_PEAKS_CACHE.get(key)
        if entry is None:
            return None
        _STEM_PEAKS_CACHE.move_to_end(key)
        return {
            "peaks": list(entry["peaks"]),
            "duration": entry["duration"],
            "sample_rate": entry["sample_rate"],
            "channels": entry["channels"],
        }


def _stem_peaks_cache_put(key: Tuple[str, str, int], entry: Dict[str, Any]) -> Dict[str, Any]:
    """Store one waveform and evict the oldest entry beyond the small bound. Returns the stored copy."""
    with _STEM_PEAKS_CACHE_LOCK:
        _STEM_PEAKS_CACHE[key] = entry
        _STEM_PEAKS_CACHE.move_to_end(key)
        while len(_STEM_PEAKS_CACHE) > STEM_PEAKS_CACHE_ENTRIES:
            _STEM_PEAKS_CACHE.popitem(last=False)
    return {
        "peaks": list(entry["peaks"]),
        "duration": entry["duration"],
        "sample_rate": entry["sample_rate"],
        "channels": entry["channels"],
    }


def clear_stem_peaks_cache() -> None:
    """Drop every cached whole-stem waveform, for tests and tooling that replaced a stem in place."""
    with _STEM_PEAKS_CACHE_LOCK:
        _STEM_PEAKS_CACHE.clear()


def stem_source_peaks(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Bounded waveform peaks for one stem's whole source audio, cached by path, hash and point count."""
    resolved = resolve_stem_source_audio(payload)
    label = resolved["stem_label"]
    max_points = normalize_stem_max_points(payload.get("max_points"))
    key = (resolved["audio_path"], resolved["source_hash"], max_points)
    cached = _stem_peaks_cache_get(key)
    if cached is None:
        # The decode happens outside the lock, so a slow song never blocks the other route handlers.
        from .audio import _read_audio_peaks  # delayed: torch/ComfyUI must not load with this module
        try:
            info = _read_audio_peaks(resolved["audio_path"], max_points)
        except Exception as exc:
            raise TimingStemMediaError(f"The audio for '{label}' could not be decoded for a waveform: {exc}") from exc
        try:
            duration = float(info.get("duration") or 0.0)
        except (TypeError, ValueError):
            duration = 0.0
        if not math.isfinite(duration) or duration <= 0:
            raise TimingStemMediaError(f"The audio for '{label}' has no usable duration.")
        cached = _stem_peaks_cache_put(key, {
            "peaks": [round(float(value), 6) for value in (info.get("peaks") or [])],
            "duration": round(duration, 4),
            "sample_rate": int(info.get("sample_rate") or 0),
            "channels": int(info.get("channels") or 0),
        })
    return {"ok": True, **cached}


def _payload_from_transcript(transcript: Any) -> Optional[Dict[str, Any]]:
    data = transcript
    if isinstance(data, str):
        try:
            data = json.loads(data)
        except ValueError:
            return None
    return data if isinstance(data, dict) else None


def _mapped_refine_segments(transcript: Any, crop_start: float, crop_end: float) -> List[Dict[str, Any]]:
    """The result's segments moved onto the full-song timeline, rejecting anything outside the crop."""
    data = _payload_from_transcript(transcript)
    segments = data.get("segments") if isinstance(data, dict) else None
    if not isinstance(segments, list) or not segments:
        raise ValueError("The refined result has no timestamped segments.")
    mapped: List[Dict[str, Any]] = []
    for index, segment in enumerate(segments, start=1):
        if not isinstance(segment, dict):
            raise ValueError(f"The refined result segment {index} is malformed.")
        try:
            start = float(segment.get("start"))
            end = float(segment.get("end", start))
        except (TypeError, ValueError):
            raise ValueError(f"The refined result segment {index} has a missing or non-numeric time.")
        if not (math.isfinite(start) and math.isfinite(end)) or end < start:
            raise ValueError(f"The refined result segment {index} has an unusable time (start {start}, end {end}).")
        start += crop_start
        end += crop_start
        if start < crop_start - REFINE_CROP_TOLERANCE_SECONDS or end > crop_end + REFINE_CROP_TOLERANCE_SECONDS:
            raise ValueError(
                f"The refined result runs outside the prepared crop ({start:.3f}-{end:.3f}s of "
                f"{crop_start:.3f}-{crop_end:.3f}s). Prepare the crop again and refine the line."
            )
        words: List[Dict[str, Any]] = []
        for word in segment.get("words") or []:
            if not isinstance(word, dict):
                continue
            try:
                word_start = float(word.get("start"))
                word_end = float(word.get("end", word_start))
            except (TypeError, ValueError):
                continue
            if not (math.isfinite(word_start) and math.isfinite(word_end)) or word_end < word_start:
                continue
            word_start += crop_start
            word_end += crop_start
            if word_start < crop_start - REFINE_CROP_TOLERANCE_SECONDS or word_end > crop_end + REFINE_CROP_TOLERANCE_SECONDS:
                raise ValueError(
                    f"The refined word '{word.get('text')}' runs outside the prepared crop. Prepare the crop again."
                )
            words.append({"start": round(word_start, 3), "end": round(word_end, 3), "text": str(word.get("text") or "").strip()})
            score = _word_score(word.get("score"))
            if score is not None:
                words[-1]["score"] = score
        mapped.append({
            "type": str(segment.get("type") or "vocal"),
            "start": round(max(0.0, start), 3),
            "end": round(max(start, end), 3),
            "duration": round(max(0.0, end - start), 3),
            "text": str(segment.get("text") or "").strip(),
            "words": words,
        })
    return mapped


def _segment_line_identity(segment: Dict[str, Any]) -> Optional[int]:
    """The 1-based line a stored word segment says it belongs to, when the payload records one."""
    for key in ("index", "segment_index", "cue_index", "line"):
        if key not in segment:
            continue
        try:
            value = int(segment.get(key))
        except (TypeError, ValueError):
            continue
        if value > 0:
            return value
    return None


def _merge_refined_word_segment(
    stored: Any,
    line: int,
    line_text: str,
    mapped_segments: List[Dict[str, Any]],
) -> Tuple[Any, bool, str]:
    """Replace only the stored word segment for this line, selected by line identity.

    A payload written by the extractor records a 1-based ``index`` on each segment, so the selected
    line is matched by that index and never by text or time similarity. A legacy payload without
    indexes is only accepted when exactly one segment matches the line text; repeated lyric lines are
    rejected as ambiguous instead of guessing.
    """
    data = _payload_from_transcript(stored)
    if not isinstance(data, dict) or not isinstance(data.get("segments"), list):
        return stored, False, "The stored word payload has no segments; only the SRT was updated."
    segments = data["segments"]
    reference_norm = normalize_cue_text(line_text)
    indexed = []
    for index, segment in enumerate(segments):
        if isinstance(segment, dict):
            identity = _segment_line_identity(segment)
            if identity is not None:
                indexed.append((index, identity, segment))
    if indexed:
        matches = [item for item in indexed if item[1] == line]
        if len(matches) != 1:
            detail = "no segment" if not matches else f"{len(matches)} segments"
            raise ValueError(
                f"The stored word payload has {detail} for line {line}; generate the timing again before refining it."
            )
        target_index, _identity, target = matches[0]
        if normalize_cue_text(target.get("text")) != reference_norm:
            raise ValueError(
                f"The stored word segment for line {line} does not match the selected lyric text; "
                "generate the timing again before refining it."
            )
    else:
        matches = [
            (index, segment)
            for index, segment in enumerate(segments)
            if isinstance(segment, dict) and normalize_cue_text(segment.get("text")) == reference_norm
        ]
        if len(matches) > 1:
            raise ValueError(
                f"The stored word payload has {len(matches)} identical segments and no line index for line {line}. "
                "Repeated lyric lines cannot be matched safely; generate the timing again before refining it."
            )
        if not matches:
            raise ValueError(
                f"No stored word segment matches line {line}; generate the timing again before refining it."
            )
        target_index, target = matches[0]
    merged_start = min(segment["start"] for segment in mapped_segments)
    merged_end = max(segment["end"] for segment in mapped_segments)
    merged_words: List[Dict[str, Any]] = []
    for segment in mapped_segments:
        merged_words.extend(segment.get("words") or [])
    merged_words.sort(key=lambda word: (word["start"], word["end"]))
    replacement = dict(target) if isinstance(target, dict) else {}
    replacement.update({
        "type": "vocal",
        "start": round(merged_start, 3),
        "end": round(merged_end, 3),
        "duration": round(max(0.0, merged_end - merged_start), 3),
        "text": line_text,
        "words": merged_words,
        "timing_source": "local_refine",
    })
    updated_segments = list(segments)
    updated_segments[target_index] = replacement
    updated = dict(data)
    updated["segments"] = updated_segments
    return updated, True, ""


def _refined_word_score_summary(mapped_segments: List[Dict[str, Any]]) -> Dict[str, Any]:
    """The shared acoustic read of the words a refined result carried (empty for Stable-ts)."""
    words = [
        word
        for segment in mapped_segments
        for word in (segment.get("words") or [])
        if isinstance(word, dict)
    ]
    return _word_acoustic_summary(words)


@_locked_timing_operation
def apply_refine_result(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Apply one local second-pass result to its selected line.

    The result must belong to the stem's current audio, carry the selected line's exact text, and fall
    inside the prepared crop. Only that cue is replaced in the stem SRT and only that line's segment is
    replaced in the stored word payload. A large difference from the old timing is reported as a
    conflict/warning; the timing stays estimated, and any approval that used this stem is marked stale
    so it must be reviewed and approved again.
    """
    project = _project_folder(payload.get("project_folder"))
    manifest, stem, timing, cues, srt_text = _refine_ready_stem(project, payload)
    original_srt_bytes = srt_text.encode("utf-8")
    original_srt_path = str(timing.get("srt_path") or "")
    if original_srt_path and os.path.isfile(original_srt_path):
        with open(original_srt_path, "rb") as handle:
            original_srt_bytes = handle.read()
    label = str(stem.get("label") or stem.get("id") or "stem")
    expected_hash = str(payload.get("expected_source_hash") or "").strip()
    if not expected_hash:
        raise ValueError("The refinement has no expected source hash. Prepare the crop again before applying it.")
    # Stable-ts candidates must carry the full prepared binding on Accept too: a revision check that can be
    # bypassed by expected_cue alone, or a missing crop token, would let an unenforceable result through.
    # WhisperX keeps its legacy behavior (it always sends these fields, but its checks are unchanged).
    is_stablets_request = str(payload.get("engine") or ENGINE) == ENGINE
    try:
        line = int(payload.get("line"))
    except (TypeError, ValueError):
        raise ValueError("Choose the 1-based SRT line number that was refined.")
    if line < 1 or line > len(cues):
        raise ValueError(f"Line {line} is outside '{label}' (1 to {len(cues)}).")
    cue = cues[line - 1]
    old_start = float(cue.get("start") or 0.0)
    old_end = float(cue.get("end") or 0.0)
    # Bind to the prepared revision: a queued refinement may not be applied to a changed SRT or cue.
    expected_srt_hash = str(payload.get("expected_srt_hash") or "").strip()
    expected_cue = payload.get("expected_cue") if isinstance(payload.get("expected_cue"), dict) else None
    if is_stablets_request and not expected_srt_hash:
        raise ValueError(
            "The Stable-ts refinement has no expected SRT revision, so the saved-timing binding cannot be "
            "verified. Prepare the crop again."
        )
    if not expected_srt_hash and not expected_cue:
        raise ValueError("The refinement is not bound to a prepared SRT revision. Prepare the crop again.")
    if expected_srt_hash:
        current_srt_hash = hashlib.sha256(srt_text.encode("utf-8")).hexdigest()
        if current_srt_hash != expected_srt_hash:
            raise ValueError(
                f"The saved SRT for '{label}' changed while this refinement was queued, so the result was not applied. "
                "Prepare the crop again."
            )
    if expected_cue:
        try:
            expected_start = float(expected_cue.get("start"))
            expected_end = float(expected_cue.get("end"))
        except (TypeError, ValueError):
            raise ValueError("The prepared cue is invalid. Prepare the crop again.")
        expected_text = str(expected_cue.get("text") or "").strip()
        if (
            abs(expected_start - old_start) > CUE_EPSILON
            or abs(expected_end - old_end) > CUE_EPSILON
            or expected_text != str(cue.get("text") or "").strip()
        ):
            raise ValueError(
                f"Line {line} changed while this refinement was queued, so the result was not applied. "
                "Prepare the crop again."
            )
    reference_line = str(payload.get("reference_lyric") or payload.get("reference_line") or "").strip()
    cue_text = str(cue.get("text") or "").strip()
    if not reference_line:
        reference_line = cue_text
    if normalize_cue_text(reference_line) != normalize_cue_text(cue_text):
        raise ValueError(
            f"Line {line} changed since the crop was prepared, so the refined result was not applied. "
            "Prepare the crop again."
        )
    # The SRT and the stored word payload must carry the same prepared/current line text.
    line_text = cue_text or reference_line
    try:
        crop_start = float(payload.get("crop_start"))
    except (TypeError, ValueError):
        raise ValueError("The refinement has no crop start. Prepare the crop again.")
    if not math.isfinite(crop_start) or crop_start < 0:
        raise ValueError("The refinement has an invalid crop start. Prepare the crop again.")
    crop_path = str(payload.get("crop_path") or "").strip()
    if not crop_path or not os.path.isfile(crop_path):
        raise ValueError("The prepared crop is missing. Prepare the crop again.")
    refine_folder = os.path.abspath(os.path.join(os.path.dirname(str(stem.get("file_path"))), "refine"))
    if os.path.commonpath([refine_folder, os.path.abspath(crop_path)]) != refine_folder:
        raise ValueError("The refinement crop is not in this stem's refine folder. Prepare the crop again.")
    crop_token = str(payload.get("crop_token") or "").strip()
    if is_stablets_request:
        if not crop_token:
            raise ValueError("The Stable-ts refinement has no crop token, so its prepared crop cannot be verified. Prepare the crop again.")
        if os.path.basename(crop_path) != f"line-{line:04d}-{crop_token}.wav":
            raise ValueError("The Stable-ts refinement crop token does not match its file. Prepare the crop again.")
    elif crop_token and crop_token not in os.path.basename(crop_path):
        raise ValueError("The refinement crop token does not match its file. Prepare the crop again.")
    expected_crop_hash = str(payload.get("crop_sha256") or "").strip()
    if not expected_crop_hash:
        raise ValueError("The refinement has no crop hash. Prepare the crop again.")
    if _hash_file(crop_path) != expected_crop_hash:
        raise ValueError(
            "The prepared crop changed or was replaced while this refinement was queued, so the result was not applied. "
            "Prepare the crop again."
        )
    crop_end_value = payload.get("crop_end")
    if crop_end_value is None:
        crop_duration = _probe_audio(crop_path).get("duration_seconds")
        if crop_duration:
            crop_end_value = crop_start + float(crop_duration)
        if crop_end_value is None:
            try:
                crop_end_value = crop_start + float(payload.get("crop_duration_seconds"))
            except (TypeError, ValueError):
                raise ValueError("The refinement has no crop end. Prepare the crop again.")
    try:
        crop_end = float(crop_end_value)
    except (TypeError, ValueError):
        raise ValueError("The refinement has an invalid crop end. Prepare the crop again.")
    if not math.isfinite(crop_end) or crop_end <= crop_start + CUE_EPSILON:
        raise ValueError("The refinement has an invalid crop range. Prepare the crop again.")
    duration = _stem_duration(stem)
    if duration and crop_end > duration + REFINE_CROP_TOLERANCE_SECONDS:
        raise ValueError("The prepared crop runs past the stem audio, so the result was not applied.")
    if crop_start > old_start + CUE_EPSILON or crop_end < old_end - CUE_EPSILON:
        raise ValueError("The prepared crop does not contain the selected line. Prepare the crop again.")
    if crop_end - crop_start > (old_end - old_start) + (2 * REFINE_MAX_PADDING_SECONDS) + REFINE_CROP_TOLERANCE_SECONDS:
        raise ValueError("The prepared crop is larger than one line plus padding. Prepare the crop again.")
    mapped_segments = _mapped_refine_segments(payload.get("payload"), crop_start, crop_end)
    result_text = " ".join(segment.get("text") or "" for segment in mapped_segments).strip()
    if normalize_cue_text(result_text) != normalize_cue_text(line_text):
        raise ValueError(
            f"The refined result text does not match line {line}: \"{result_text}\" is not \"{line_text}\". "
            "The result was not applied."
        )
    refined_start = min(segment["start"] for segment in mapped_segments)
    refined_end = max(segment["end"] for segment in mapped_segments)
    if refined_end <= refined_start + CUE_EPSILON:
        raise ValueError("The refined result has no positive duration, so it was not applied.")
    if refined_start < crop_start - REFINE_CROP_TOLERANCE_SECONDS or refined_end > crop_end + REFINE_CROP_TOLERANCE_SECONDS:
        raise ValueError("The refined timing falls outside the prepared crop, so it was not applied.")
    # Auto-acceptance is gated here, not in the frontend: the request asks for it with ``require_quality``
    # and the same central checks decide from the mapped words themselves. A manual Accept leaves it false.
    require_quality = payload.get("require_quality") is True
    selection_reasons = _unique_strings(payload.get("selection_quality_reasons"))
    if require_quality:
        # VAD crop-selection uncertainty is an auto-only hold: it is checked before any write, alongside
        # (never instead of) the acoustic recheck. A manual Accept ignores both holds as before.
        if selection_reasons:
            raise ValueError(
                f"Line {line} was held for review instead of being auto-accepted: "
                + " ".join(selection_reasons)
                + " Nothing was written. Review the candidate and Accept it manually if the timing looks correct."
            )
        quality_words = [
            word
            for segment in mapped_segments
            for word in (segment.get("words") or [])
            if isinstance(word, dict)
        ]
        quality = assess_alignment_quality(quality_words, line_text, payload.get("dropped_words"))
        if not quality["auto_acceptable"]:
            raise ValueError(
                f"Line {line} was held for review instead of being auto-accepted: "
                + " ".join(quality["quality_reasons"])
                + " Nothing was written. Review the candidate and Accept it manually if the timing looks correct."
            )
    updated_cues = [dict(item) for item in cues]
    updated_cues[line - 1]["start"] = round(refined_start, 3)
    updated_cues[line - 1]["end"] = round(refined_end, 3)
    updated_cues[line - 1]["text"] = line_text
    validation = validate_cues(updated_cues, duration or None)
    if not validation["ok"]:
        raise ValueError(
            f"Refining line {line} would make the timing unusable: " + " ".join(validation["problems"][:4])
        )
    # Candidate warnings travel with Accept so the review context survives after the candidate is
    # discarded; they merge with this result's own warnings without exact duplicates.
    candidate_warnings = _unique_strings(payload.get("candidate_warnings"))
    warnings = _unique_strings(list(validation["warnings"]) + candidate_warnings)
    conflicts: List[Dict[str, Any]] = []
    start_delta = round(refined_start - old_start, 3)
    end_delta = round(refined_end - old_end, 3)
    if abs(start_delta) > WORD_BOUNDARY_TOLERANCE_SECONDS or abs(end_delta) > WORD_BOUNDARY_TOLERANCE_SECONDS:
        conflict = {
            "line": line,
            "kind": "refine_disagreement",
            "old_start": round(old_start, 3),
            "old_end": round(old_end, 3),
            "refined_start": round(refined_start, 3),
            "refined_end": round(refined_end, 3),
            "start_delta": start_delta,
            "end_delta": end_delta,
            "tolerance_seconds": WORD_BOUNDARY_TOLERANCE_SECONDS,
        }
        conflicts.append(conflict)
        warnings.append(
            f"Line {line} moved more than {WORD_BOUNDARY_TOLERANCE_SECONDS:.2f}s: "
            f"{old_start:.3f}-{old_end:.3f}s became {refined_start:.3f}-{refined_end:.3f}s. Review it; "
            "neither timing is exact."
        )
    stored_payload = None
    original_words_bytes = None
    words_path = str(timing.get("words_path") or "")
    if words_path and os.path.isfile(words_path):
        with open(words_path, "rb") as handle:
            original_words_bytes = handle.read()
        try:
            stored_payload = json.loads(original_words_bytes.decode("utf-8-sig"))
        except (ValueError, UnicodeDecodeError):
            stored_payload = None
    merged_payload, payload_updated, payload_warning = _merge_refined_word_segment(
        stored_payload, line, line_text, mapped_segments
    )
    if payload_warning:
        warnings.append(payload_warning)
    warnings = _unique_strings(warnings)
    new_srt_text = format_srt_cues(updated_cues)
    srt_path = str(timing.get("srt_path") or "")
    if not srt_path:
        raise ValueError("The saved SRT path is missing. Generate the timing again.")
    srt_written = False
    words_written = False
    try:
        _atomic_write_text(srt_path, new_srt_text)
        srt_written = True
        if payload_updated and merged_payload is not None:
            _atomic_write_json(words_path, merged_payload)
            words_written = True
        now = time.time()
        settings = payload.get("settings") if isinstance(payload.get("settings"), dict) else {}
        previous_history = timing.get("history") if isinstance(timing.get("history"), list) else []
        history = (previous_history + [{
            "srt_hash": timing.get("srt_hash"),
            "generated_at": timing.get("generated_at"),
            "replaced_at": now,
            "refined_line": line,
        }])[-10:]
        refinements = timing.get("refinements") if isinstance(timing.get("refinements"), list) else []
        score_summary = _refined_word_score_summary(mapped_segments)
        word_scores = score_summary["scores"]
        mean_word_score = score_summary["mean_score"]
        min_word_score = score_summary["min_score"]
        refinement_engine = str(payload.get("engine") or ENGINE)
        refinement_record = {
            "line": line,
            "old_start": round(old_start, 3),
            "old_end": round(old_end, 3),
            "refined_start": round(refined_start, 3),
            "refined_end": round(refined_end, 3),
            "crop_start": round(crop_start, 3),
            "crop_end": round(crop_end, 3),
            "model_name": str(payload.get("model_name") or MODEL_NAME),
            "engine": refinement_engine,
            "alignment_model": str(payload.get("alignment_model") or ""),
            "word_scores": word_scores,
            "mean_word_score": mean_word_score,
            "min_word_score": min_word_score,
            "auto_accepted": require_quality,
            "candidate_warnings": candidate_warnings,
            "selection_quality_reasons": selection_reasons,
            "settings": settings,
            "adjusted_gaps": bool(settings.get("adjust_gaps")),
            "refined_at": now,
            "source_hash": expected_hash,
            "warnings": warnings,
            "conflicts": conflicts,
            "estimated": True,
            "exact": False,
        }
        # A refined line replaces whatever a manual line edit recorded for it, so its manual warning is
        # cleared here: the manual estimate it warned about no longer describes this line.
        cleared_manual_warnings = _clear_manual_line_edits(timing, line)
        existing_warnings = timing.get("warnings") if isinstance(timing.get("warnings"), list) else []
        existing_warnings = [
            str(item) for item in existing_warnings if str(item) not in cleared_manual_warnings
        ]
        timing.update({
            "srt_hash": hashlib.sha256(new_srt_text.encode("utf-8")).hexdigest(),
            "cue_count": len(updated_cues),
            "review_status": "needs_review",
            "refined": True,
            "refined_at": now,
            "warnings": list(dict.fromkeys(existing_warnings + warnings)),
            "history": history,
            "refinements": (refinements + [refinement_record])[-20:],
            "estimated": True,
            "exact": False,
            "estimated_note": ESTIMATED_NOTE,
        })
        stem["review_status"] = "needs_review"
        stem["last_error"] = ""
        stem["updated_at"] = now
        _mark_approval_stale(
            manifest,
            stem.get("id"),
            f"The approved timing is stale: line {line} was refined after approval. Review the refined line and approve the timing again.",
        )
        _save_manifest(project, manifest)
    except BaseException as exc:
        rollback_errors = []
        if words_written:
            try:
                _restore_file_bytes(words_path, original_words_bytes)
            except Exception as rollback_exc:
                rollback_errors.append(f"word payload: {rollback_exc}")
        if srt_written:
            try:
                _restore_file_bytes(srt_path, original_srt_bytes)
            except Exception as rollback_exc:
                rollback_errors.append(f"SRT: {rollback_exc}")
        if rollback_errors:
            raise RuntimeError(
                f"Saving the refined timing failed and the previous files could not be fully restored: {exc}; "
                + "; ".join(rollback_errors)
            ) from exc
        raise
    return {
        "ok": True,
        "applied": True,
        "stem": _clean_stem(stem),
        "stem_id": str(stem.get("id")),
        "line": line,
        "old": {"start": round(old_start, 3), "end": round(old_end, 3)},
        "refined": {"start": round(refined_start, 3), "end": round(refined_end, 3)},
        "start_delta": start_delta,
        "end_delta": end_delta,
        "crop_start": round(crop_start, 3),
        "crop_end": round(crop_end, 3),
        "engine": refinement_engine,
        "alignment_model": str(payload.get("alignment_model") or ""),
        "word_scores": word_scores,
        "mean_word_score": mean_word_score,
        "min_word_score": min_word_score,
        "auto_accepted": require_quality,
        "candidate_warnings": candidate_warnings,
        "selection_quality_reasons": selection_reasons,
        "cues": updated_cues,
        "srt_text": new_srt_text,
        "word_payload_updated": payload_updated,
        "warnings": warnings,
        "conflicts": conflicts,
        "approval_stale": bool(
            isinstance(manifest.get("approval"), dict) and manifest["approval"].get("stale")
        ),
        "estimated": True,
        "exact": False,
        "estimated_note": ESTIMATED_NOTE,
    }


def _whisperx_alignment_module():
    """Import the optional alignment helper lazily, so no torch import happens until a candidate is asked for."""
    try:
        from ..general import whisperx_alignment
    except Exception as exc:
        raise RuntimeError(f"The optional WhisperX alignment helper could not be loaded: {exc}") from exc
    return whisperx_alignment


def _vad_selector_module():
    """Import the optional Silero VAD crop selector lazily, so no torch import happens until it is opted in."""
    try:
        from ..general import vad_crop_selector
    except Exception as exc:
        raise RuntimeError(f"The optional Silero VAD crop selector could not be loaded: {exc}") from exc
    return vad_crop_selector


def _crop_selection_metadata(
    selection: Optional[Dict[str, Any]],
    crop_start: float,
    crop_duration: float,
    alignment_start: float,
    alignment_end: float,
    enabled: bool,
) -> Dict[str, Any]:
    """The candidate's ``crop_selection`` block: always present, whether or not VAD guidance was used."""
    if not enabled or not isinstance(selection, dict):
        return {
            "enabled": False,
            "method": "none",
            "confident": False,
            "changed": False,
            "local": {"start": 0.0, "end": round(crop_duration, 3)},
            "full_song": {"start": round(crop_start, 3), "end": round(crop_start + crop_duration, 3)},
            "alignment": {"start": 0.0, "end": round(crop_duration, 3)},
            "detected_sections": [],
            "warnings": [],
        }
    local = selection.get("local") if isinstance(selection.get("local"), dict) else {"start": 0.0, "end": crop_duration}
    return {
        "enabled": True,
        "method": str(selection.get("method") or "none"),
        "confident": selection.get("confident") is True,
        "changed": selection.get("changed") is True,
        "local": {"start": round(float(local.get("start") or 0.0), 3), "end": round(float(local.get("end") or 0.0), 3)},
        "full_song": {
            "start": round(crop_start + float(local.get("start") or 0.0), 3),
            "end": round(crop_start + float(local.get("end") or 0.0), 3),
        },
        "alignment": {"start": round(alignment_start, 3), "end": round(alignment_end, 3)},
        "detected_sections": [
            section for section in (selection.get("detected_sections") or []) if isinstance(section, dict)
        ][:12],
        "warnings": _unique_strings(selection.get("warnings")),
    }


def _select_crop_region(
    prepared: Dict[str, Any],
) -> Tuple[Dict[str, Any], float, float, List[str]]:
    """Run the opt-in VAD guidance for one prepared crop and return the region decision.

    Returns ``(crop_selection, alignment_start, alignment_end, selection_reasons)`` where the alignment
    range is relative to the original crop. A confident selection narrows the range; an uncertain one
    keeps the full original crop for manual review and reports reasons that block auto-acceptance.
    """
    crop_start = float(prepared["crop_start"])
    crop_duration = float(prepared["crop_duration_seconds"])
    cue_start_local = float(prepared["cue"]["start"]) - crop_start
    cue_end_local = float(prepared["cue"]["end"]) - crop_start
    selector = _vad_selector_module()
    try:
        selection = selector.select_crop_region(
            prepared["crop_path"],
            cue_local_start=cue_start_local,
            cue_local_end=cue_end_local,
            crop_duration=crop_duration,
        )
    except RuntimeError as exc:
        raise RuntimeError(
            "VAD-guided crop selection was requested but is unavailable: "
            f"{exc} Turn the 'Use VAD/energy-guided crop selection for WhisperX' checkbox off to align "
            "the full crop without it."
        ) from exc
    reasons = _unique_strings(selection.get("reasons"))
    if selection.get("confident") is True:
        local = selection.get("local") if isinstance(selection.get("local"), dict) else {}
        alignment_start = max(0.0, min(crop_duration, float(local.get("start") or 0.0)))
        alignment_end = max(alignment_start, min(crop_duration, float(local.get("end") or 0.0)))
        if alignment_end <= alignment_start + CUE_EPSILON:
            alignment_start, alignment_end = 0.0, crop_duration
            reasons = reasons + ["The selected speech region was too short to align, so the full crop was used."]
    else:
        # Uncertainty always aligns the full original crop for manual review.
        alignment_start, alignment_end = 0.0, crop_duration
    metadata = _crop_selection_metadata(selection, crop_start, crop_duration, alignment_start, alignment_end, True)
    return metadata, alignment_start, alignment_end, reasons


def _whisperx_candidate_warnings(
    words: List[Dict[str, Any]],
    reference_line: str,
    crop_duration: float,
    summary: Optional[Dict[str, Any]] = None,
) -> List[str]:
    """Review warnings for one alignment: low scores, empty words, wrong text or words outside the crop.

    Thresholds here are the review hints (0.50 mean / 0.50 word / 0.30 very low), deliberately looser
    than the automatic gate. The shared :func:`_word_acoustic_summary` supplies the measurements so
    both views agree on scores, durations and text; only this function's thresholds and wording differ.
    """
    summary = summary or _word_acoustic_summary(words, reference_line)
    warnings: List[str] = []
    scored = summary["scored_words"]
    if not scored:
        warnings.append(
            "WhisperX returned no word scores, so the alignment cannot be checked for confidence. Review the word times."
        )
    else:
        mean_score = summary["mean_score_raw"]
        if mean_score < WHISPERX_LOW_MEAN_WORD_SCORE:
            warnings.append(
                f"The mean word score is {mean_score:.3f}, below {WHISPERX_LOW_MEAN_WORD_SCORE:.2f}. "
                "Low scores like this often mean the aligner locked onto a nearby phrase; review the candidate carefully."
            )
        low = [(word, score) for word, score in scored if score < WHISPERX_LOW_WORD_SCORE]
        if low:
            detail = "; ".join(
                f"\"{word.get('text')}\" {float(word['start']):.3f}-{float(word['end']):.3f}s "
                f"score {score:.3f}"
                for word, score in low[:WHISPERX_MAX_SCORE_WORDS]
            )
            more = "" if len(low) <= WHISPERX_MAX_SCORE_WORDS else f" (+{len(low) - WHISPERX_MAX_SCORE_WORDS} more)"
            warnings.append(
                f"{len(low)} word(s) scored below {WHISPERX_LOW_WORD_SCORE:.2f}: {detail}{more}."
            )
        very_low = [score for _, score in scored if score < WHISPERX_MIN_WORD_SCORE]
        if very_low:
            warnings.append(
                f"{len(very_low)} word(s) scored below {WHISPERX_MIN_WORD_SCORE:.2f}; those times are unreliable."
            )
    empty = summary["non_positive"]
    if empty:
        names = ", ".join(f"\"{text}\"" for text in empty[:WHISPERX_MAX_SCORE_WORDS])
        warnings.append(f"{len(empty)} aligned word(s) have no positive duration: {names}.")
    if summary["word_count"] != summary["reference_word_count"]:
        warnings.append(
            f"WhisperX aligned {summary['word_count']} word(s) but the saved line has "
            f"{summary['reference_word_count']}. A missing or extra word can mean the wrong phrase was aligned."
        )
    if not summary["text_matches"]:
        warnings.append(
            "The aligned words do not spell the saved line exactly. The existing apply check will reject this "
            "candidate unless the line is aligned again."
        )
    outside = []
    for word in words:
        # Candidate display words carry both full-song and crop-local times. Crop bounds only apply to
        # the local values; comparing the full-song values would reject every crop past the song opening.
        local_start = float(word.get("local_start", word.get("start", 0)))
        local_end = float(word.get("local_end", word.get("end", local_start)))
        if (
            local_start < -REFINE_CROP_TOLERANCE_SECONDS
            or local_end > float(crop_duration) + REFINE_CROP_TOLERANCE_SECONDS
        ):
            outside.append(word)
    if outside:
        warnings.append(
            f"{len(outside)} aligned word(s) fall outside the prepared crop, so the candidate cannot be applied. "
            "Prepare the crop again or use a narrower padding."
        )
    return warnings


def _discard_prepared_crop(path: Any) -> None:
    """Best-effort delete of one just-prepared crop; never replaces the original error."""
    text = str(path or "").strip()
    if not text:
        return
    try:
        os.unlink(text)
    except (OSError, ValueError):
        # A missing, already-removed or unremovable crop must not mask the failure that is re-raised.
        pass


def _whisperx_candidate_from_prepared(
    prepared: Dict[str, Any],
    payload: Dict[str, Any],
) -> Dict[str, Any]:
    """Build one WhisperX review candidate from a crop :func:`prepare_refine_crop` already wrote."""
    crop_start = float(prepared["crop_start"])
    crop_duration = float(prepared["crop_duration_seconds"])
    vad_guided = payload.get("vad_guided") is True
    selection_reasons: List[str] = []
    if vad_guided:
        crop_selection, alignment_start, alignment_end, selection_reasons = _select_crop_region(prepared)
    else:
        # Off (the default): no VAD analysis, and the same whole-crop alignment as before.
        alignment_start, alignment_end = 0.0, crop_duration
        crop_selection = _crop_selection_metadata(None, crop_start, crop_duration, alignment_start, alignment_end, False)
    alignment_module = _whisperx_alignment_module()
    alignment = alignment_module.align_reference_line(
        prepared["crop_path"],
        prepared["reference_lyric"],
        crop_duration=prepared["crop_duration_seconds"],
        language_code=str(payload.get("alignment_language") or WHISPERX_ALIGNMENT_LANGUAGE),
        device=payload.get("device") or None,
        model_name=payload.get("alignment_model") or None,
        model_dir=payload.get("model_dir") or None,
        alignment_start=alignment_start,
        alignment_end=alignment_end,
    )
    raw_words = alignment.get("words") if isinstance(alignment, dict) else None
    if not isinstance(raw_words, list) or not raw_words:
        raise ValueError("WhisperX returned no aligned words for this line, so there is no candidate to review.")
    words: List[Dict[str, Any]] = []
    for word in raw_words:
        if not isinstance(word, dict):
            continue
        try:
            start = float(word.get("start"))
            end = float(word.get("end", start))
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(start) and math.isfinite(end)) or end < start:
            continue
        item = {
            "text": str(word.get("text") or "").strip(),
            "local_start": round(start, 3),
            "local_end": round(end, 3),
            "start": round(crop_start + start, 3),
            "end": round(crop_start + end, 3),
        }
        score = _word_score(word.get("score"))
        if score is not None:
            item["score"] = score
        words.append(item)
    if not words:
        raise ValueError("WhisperX returned no usable word timings for this line, so there is no candidate to review.")
    words.sort(key=lambda item: (item["start"], item["end"]))
    local_words: List[Dict[str, Any]] = []
    for word in words:
        local_word = {
            "text": word["text"],
            "start": word["local_start"],
            "end": word["local_end"],
        }
        if "score" in word:
            local_word["score"] = word["score"]
        local_words.append(local_word)
    local_payload = {
        "engine": WHISPERX_ENGINE,
        "alignment_model": str(alignment.get("alignment_model") or WHISPERX_ALIGNMENT_MODEL),
        "reference_text": prepared["reference_lyric"],
        "duration": round(crop_duration, 3),
        "segments": [{
            "type": "vocal",
            "start": min(word["start"] for word in local_words),
            "end": max(word["end"] for word in local_words),
            # The aligned text, not the saved text, so the existing apply text check still refuses a
            # candidate that locked onto a different phrase instead of silently accepting its words.
            "text": " ".join(word["text"] for word in local_words).strip(),
            "words": local_words,
        }],
    }
    old_start = float(prepared["cue"]["start"])
    old_end = float(prepared["cue"]["end"])
    candidate_start = min(word["start"] for word in words)
    candidate_end = max(word["end"] for word in words)
    if candidate_end <= candidate_start + CUE_EPSILON:
        raise ValueError("The WhisperX candidate has no positive duration, so it cannot be reviewed.")
    start_delta = round(candidate_start - old_start, 3)
    end_delta = round(candidate_end - old_end, 3)
    text_matches = normalize_cue_text(" ".join(word["text"] for word in words)) == normalize_cue_text(
        prepared["reference_lyric"]
    )
    word_summary = _word_acoustic_summary(words, prepared["reference_lyric"])
    warnings = _whisperx_candidate_warnings(
        words, prepared["reference_lyric"], crop_duration, summary=word_summary
    )
    conflicts: List[Dict[str, Any]] = []
    if abs(start_delta) > WORD_BOUNDARY_TOLERANCE_SECONDS or abs(end_delta) > WORD_BOUNDARY_TOLERANCE_SECONDS:
        conflicts.append({
            "line": prepared["line"],
            "kind": "refine_disagreement",
            "engine": WHISPERX_ENGINE,
            "old_start": round(old_start, 3),
            "old_end": round(old_end, 3),
            "refined_start": round(candidate_start, 3),
            "refined_end": round(candidate_end, 3),
            "start_delta": start_delta,
            "end_delta": end_delta,
            "tolerance_seconds": WORD_BOUNDARY_TOLERANCE_SECONDS,
        })
        warnings.append(
            f"Line {prepared['line']} moved more than {WORD_BOUNDARY_TOLERANCE_SECONDS:.2f}s: "
            f"{old_start:.3f}-{old_end:.3f}s became {candidate_start:.3f}-{candidate_end:.3f}s. Review it; "
            "neither timing is exact."
        )
    scores = word_summary["scores"]
    quality = assess_alignment_quality(
        words,
        prepared["reference_lyric"],
        int(alignment.get("dropped_words") or 0),
        selection_reasons=selection_reasons,
    )
    model_metadata = alignment.get("model_metadata") if isinstance(alignment.get("model_metadata"), dict) else {}
    candidate = dict(prepared)
    candidate.update({
        "ok": True,
        "engine": WHISPERX_ENGINE,
        "alignment_engine": WHISPERX_ENGINE,
        "alignment_model": str(alignment.get("alignment_model") or WHISPERX_ALIGNMENT_MODEL),
        "alignment_language": str(alignment.get("language") or WHISPERX_ALIGNMENT_LANGUAGE),
        "device": str(alignment.get("device") or ""),
        "model_metadata": model_metadata,
        "old": {"start": round(old_start, 3), "end": round(old_end, 3)},
        "candidate": {"start": round(candidate_start, 3), "end": round(candidate_end, 3)},
        "start_delta": start_delta,
        "end_delta": end_delta,
        "words": words,
        "word_scores": scores,
        "mean_word_score": quality["mean_word_score"],
        "min_word_score": quality["min_word_score"],
        "auto_acceptable": quality["auto_acceptable"],
        "quality_reasons": quality["quality_reasons"],
        "selection_quality_reasons": quality["selection_quality_reasons"],
        "crop_selection": crop_selection,
        "text_matches": text_matches,
        "dropped_words": int(alignment.get("dropped_words") or 0),
        "payload": local_payload,
        "warnings": warnings,
        "conflicts": conflicts,
        "applied": False,
        "applies_automatically": False,
        "requires_accept": True,
        "estimated": True,
        "exact": False,
        "estimated_note": WHISPERX_ESTIMATED_NOTE,
    })
    return candidate


def whisperx_refine_candidate(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Align one saved line's exact text on its prepared crop with WhisperX and return a review candidate.

    The crop, source hash, SRT revision and unique crop/hash binding come from the existing
    :func:`prepare_refine_crop`; only ``reference_lyric`` is aligned, and no Whisper transcription or
    diarization is used. Nothing is written to the SRT, the word payload, the manifest, the review state
    or the approval: the response carries every prepared field plus a Stable-ts-compatible local
    ``payload`` that :func:`apply_refine_result` can later apply when the person accepts the candidate.

    The candidate is always estimated, never exact. Low word scores, missing/empty words, a text
    mismatch or words outside the crop are reported as warnings; a move over the review tolerance is
    also reported as a conflict.

    The crop prepared for this attempt is removed if anything after preparation fails (VAD, alignment or
    candidate conversion), so a failed attempt leaves no unreachable WAV. The original error is re-raised and
    no candidate is returned; successful candidates keep their crop.
    """
    prepared = prepare_refine_crop(payload)
    try:
        return _whisperx_candidate_from_prepared(prepared, payload)
    except BaseException:
        _discard_prepared_crop(prepared.get("crop_path"))
        raise


def _stablets_candidate_binding(
    stem: Dict[str, Any],
    cues: List[Dict[str, Any]],
    srt_text: str,
    payload: Dict[str, Any],
) -> Dict[str, Any]:
    """Revalidate the prepared crop/source/SRT binding a queued Stable-ts crop result came back with.

    A Stable-ts candidate is prepared by the panel through :func:`prepare_refine_crop` (it needs the crop
    path to feed the transcription workflow) and then returned here with the same prepared fields plus the
    crop-local timestamped result. This resolver checks that the saved SRT, the selected cue, the exact
    lyric text, the source hash, the crop file/token/hash and the crop bounds still match what was
    prepared, and that the crop still contains the line. It only reads: nothing is written or mutated.
    """
    label = str(stem.get("label") or stem.get("id") or "stem")
    try:
        line = int(payload.get("line"))
    except (TypeError, ValueError):
        raise ValueError("Choose the 1-based SRT line number that was refined.")
    if line < 1 or line > len(cues):
        raise ValueError(f"Line {line} is outside '{label}' (1 to {len(cues)}).")
    cue = cues[line - 1]
    old_start = float(cue.get("start") or 0.0)
    old_end = float(cue.get("end") or 0.0)
    # The saved SRT and cue are the revision the crop was prepared against; a change in either means the
    # queued result no longer describes the saved line. A Stable-ts candidate must carry the exact
    # revision, source and crop binding it was prepared with: expected_cue alone is not enough (it would
    # let a stale revision through), and a missing source/token/hash is unenforceable.
    expected_source_hash = str(payload.get("expected_source_hash") or "").strip()
    if not expected_source_hash:
        raise ValueError(
            "The Stable-ts candidate has no expected source hash, so its audio binding cannot be verified. "
            "Prepare the crop again."
        )
    expected_srt_hash = str(payload.get("expected_srt_hash") or "").strip()
    if not expected_srt_hash:
        raise ValueError(
            "The Stable-ts candidate has no expected SRT revision, so its saved-timing binding cannot be "
            "verified. Prepare the crop again."
        )
    expected_cue = payload.get("expected_cue") if isinstance(payload.get("expected_cue"), dict) else None
    if hashlib.sha256(srt_text.encode("utf-8")).hexdigest() != expected_srt_hash:
        raise ValueError(
            f"The saved SRT for '{label}' changed while this Stable-ts candidate was queued, so it was not "
            "created. Prepare the crop again."
        )
    if expected_cue:
        try:
            expected_start = float(expected_cue.get("start"))
            expected_end = float(expected_cue.get("end"))
        except (TypeError, ValueError):
            raise ValueError("The prepared cue is invalid. Prepare the crop again.")
        expected_text = str(expected_cue.get("text") or "").strip()
        if (
            abs(expected_start - old_start) > CUE_EPSILON
            or abs(expected_end - old_end) > CUE_EPSILON
            or expected_text != str(cue.get("text") or "").strip()
        ):
            raise ValueError(
                f"Line {line} changed while this Stable-ts candidate was queued, so it was not created. "
                "Prepare the crop again."
            )
    reference_line = str(payload.get("reference_lyric") or payload.get("reference_line") or "").strip()
    cue_text = str(cue.get("text") or "").strip()
    if not reference_line:
        reference_line = cue_text
    if normalize_cue_text(reference_line) != normalize_cue_text(cue_text):
        raise ValueError(
            f"Line {line} changed since the crop was prepared, so no Stable-ts candidate was created. "
            "Prepare the crop again."
        )
    line_text = cue_text or reference_line
    try:
        crop_start = float(payload.get("crop_start"))
    except (TypeError, ValueError):
        raise ValueError("The Stable-ts candidate has no crop start. Prepare the crop again.")
    if not math.isfinite(crop_start) or crop_start < 0:
        raise ValueError("The Stable-ts candidate has an invalid crop start. Prepare the crop again.")
    crop_path = str(payload.get("crop_path") or "").strip()
    if not crop_path or not os.path.isfile(crop_path):
        raise ValueError("The prepared crop is missing. Prepare the crop again.")
    refine_folder = os.path.abspath(os.path.join(os.path.dirname(str(stem.get("file_path"))), "refine"))
    if os.path.commonpath([refine_folder, os.path.abspath(crop_path)]) != refine_folder:
        raise ValueError("The Stable-ts candidate crop is not in this stem's refine folder. Prepare the crop again.")
    crop_token = str(payload.get("crop_token") or "").strip()
    if not crop_token:
        raise ValueError("The Stable-ts candidate has no crop token, so its prepared crop cannot be verified. Prepare the crop again.")
    expected_crop_name = f"line-{line:04d}-{crop_token}.wav"
    if os.path.basename(crop_path) != expected_crop_name:
        raise ValueError("The Stable-ts candidate crop token does not match its file. Prepare the crop again.")
    expected_crop_hash = str(payload.get("crop_sha256") or "").strip().lower()
    if not expected_crop_hash:
        raise ValueError(
            "The Stable-ts candidate has no crop hash, so its prepared crop cannot be verified. Prepare the crop again."
        )
    if _hash_file(crop_path).lower() != expected_crop_hash:
        raise ValueError(
            "The prepared crop changed or was replaced while this Stable-ts candidate was queued, so it was "
            "not created. Prepare the crop again."
        )
    crop_end_value = payload.get("crop_end")
    if crop_end_value is None:
        crop_duration = _probe_audio(crop_path).get("duration_seconds")
        if crop_duration:
            crop_end_value = crop_start + float(crop_duration)
        if crop_end_value is None:
            try:
                crop_end_value = crop_start + float(payload.get("crop_duration_seconds"))
            except (TypeError, ValueError):
                raise ValueError("The Stable-ts candidate has no crop end. Prepare the crop again.")
    try:
        crop_end = float(crop_end_value)
    except (TypeError, ValueError):
        raise ValueError("The Stable-ts candidate has an invalid crop end. Prepare the crop again.")
    if not math.isfinite(crop_end) or crop_end <= crop_start + CUE_EPSILON:
        raise ValueError("The Stable-ts candidate has an invalid crop range. Prepare the crop again.")
    duration = _stem_duration(stem)
    if duration and crop_end > duration + REFINE_CROP_TOLERANCE_SECONDS:
        raise ValueError("The prepared crop runs past the stem audio, so no Stable-ts candidate was created.")
    if crop_start > old_start + CUE_EPSILON or crop_end < old_end - CUE_EPSILON:
        raise ValueError("The prepared crop does not contain the selected line. Prepare the crop again.")
    if crop_end - crop_start > (old_end - old_start) + (2 * REFINE_MAX_PADDING_SECONDS) + REFINE_CROP_TOLERANCE_SECONDS:
        raise ValueError("The prepared crop is larger than one line plus padding. Prepare the crop again.")
    return {
        "label": label,
        "line": line,
        "cue": cue,
        "line_text": line_text,
        "reference_line": reference_line,
        "old_start": old_start,
        "old_end": old_end,
        "crop_start": crop_start,
        "crop_end": crop_end,
        "crop_path": crop_path,
        "crop_token": crop_token,
        "crop_sha256": expected_crop_hash,
        "expected_srt_hash": expected_srt_hash,
        "expected_cue": expected_cue,
        "expected_source_hash": str(payload.get("expected_source_hash") or "").strip(),
        "srt_hash": hashlib.sha256(srt_text.encode("utf-8")).hexdigest(),
        "source_hash": _hash_file(str(stem.get("file_path"))),
    }


def _stablets_local_payload(
    mapped_segments: List[Dict[str, Any]],
    crop_start: float,
    reference_line: str,
    model_name: str,
    duration: float,
) -> Dict[str, Any]:
    """Rebuild a crop-local Stable-ts payload that :func:`apply_refine_result` re-maps on Accept.

    The candidate carries full-song times for display, but Accept maps a local payload back onto the
    song, so the local segment/word times are derived from the same mapped segments. Stable-ts words in
    this path carry no confidence score, so scores are never copied here (and never invented).
    """
    local_segments: List[Dict[str, Any]] = []
    for segment in mapped_segments:
        words: List[Dict[str, Any]] = []
        for word in segment.get("words") or []:
            if not isinstance(word, dict):
                continue
            words.append({
                "text": str(word.get("text") or "").strip(),
                "start": round(float(word.get("start")) - crop_start, 3),
                "end": round(float(word.get("end")) - crop_start, 3),
            })
        local_segments.append({
            "type": "vocal",
            "start": round(float(segment.get("start")) - crop_start, 3),
            "end": round(float(segment.get("end")) - crop_start, 3),
            "text": str(segment.get("text") or "").strip(),
            "words": words,
        })
    return {
        "engine": ENGINE,
        "model_name": model_name,
        "reference_text": reference_line,
        "duration": round(duration, 3),
        "segments": local_segments,
    }


def stablets_refine_candidate(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Turn one queued Stable-ts crop result into a manual review candidate.

    The panel prepares the crop with :func:`prepare_refine_crop`, transcribes it with the existing
    Stable-ts workflow, and sends the prepared binding plus the crop-local result back here. This maps the
    result onto the full-song timeline, validates the text/crop binding, and returns a review candidate
    that mirrors the WhisperX candidate shape. Nothing is written to the SRT, the word payload, the
    manifest, the review state or the approval: Accept still goes through :func:`apply_refine_result`, the
    only write path, and records ``engine: stable-ts``.

    Manual candidates are the only Stable-ts refinement path: there is no acoustic score gate and no
    auto-accept, so ``auto_acceptable`` is always true and ``quality_reasons`` is always empty. The result
    is still estimated, never exact, and requires an explicit Accept.
    """
    if not isinstance(payload, dict):
        raise ValueError("A Stable-ts refinement candidate request must be an object.")
    project = _project_folder(payload.get("project_folder"))
    _manifest, stem, _timing, cues, srt_text = _refine_ready_stem(project, payload)
    binding = _stablets_candidate_binding(stem, cues, srt_text, payload)
    crop_start = binding["crop_start"]
    crop_end = binding["crop_end"]
    mapped_segments = _mapped_refine_segments(payload.get("payload"), crop_start, crop_end)
    result_text = " ".join(segment.get("text") or "" for segment in mapped_segments).strip()
    if normalize_cue_text(result_text) != normalize_cue_text(binding["line_text"]):
        raise ValueError(
            f"The Stable-ts result text does not match line {binding['line']}: \"{result_text}\" is not "
            f"\"{binding['line_text']}\". No candidate was created."
        )
    refined_start = min(segment["start"] for segment in mapped_segments)
    refined_end = max(segment["end"] for segment in mapped_segments)
    if refined_end <= refined_start + CUE_EPSILON:
        raise ValueError("The Stable-ts candidate has no positive duration, so it cannot be reviewed.")
    if refined_start < crop_start - REFINE_CROP_TOLERANCE_SECONDS or refined_end > crop_end + REFINE_CROP_TOLERANCE_SECONDS:
        raise ValueError("The Stable-ts timing falls outside the prepared crop, so no candidate was created.")
    words: List[Dict[str, Any]] = []
    for segment in mapped_segments:
        for word in segment.get("words") or []:
            if not isinstance(word, dict):
                continue
            words.append({
                "text": str(word.get("text") or "").strip(),
                "local_start": round(float(word["start"]) - crop_start, 3),
                "local_end": round(float(word["end"]) - crop_start, 3),
                "start": round(float(word["start"]), 3),
                "end": round(float(word["end"]), 3),
            })
    if not words:
        raise ValueError("The Stable-ts result has no usable word timings, so there is no candidate to review.")
    words.sort(key=lambda item: (item["start"], item["end"]))
    local_words = [
        {"text": word["text"], "start": word["local_start"], "end": word["local_end"]}
        for word in words
    ]
    model_name = str(payload.get("model_name") or MODEL_NAME)
    try:
        duration = float(payload.get("duration_seconds") or (crop_end - crop_start))
    except (TypeError, ValueError):
        duration = crop_end - crop_start
    local_payload = _stablets_local_payload(
        mapped_segments, crop_start, binding["reference_line"], model_name, duration
    )
    old_start = binding["old_start"]
    old_end = binding["old_end"]
    start_delta = round(refined_start - old_start, 3)
    end_delta = round(refined_end - old_end, 3)
    warnings: List[str] = []
    conflicts: List[Dict[str, Any]] = []
    if abs(start_delta) > WORD_BOUNDARY_TOLERANCE_SECONDS or abs(end_delta) > WORD_BOUNDARY_TOLERANCE_SECONDS:
        conflicts.append({
            "line": binding["line"],
            "kind": "refine_disagreement",
            "engine": ENGINE,
            "old_start": round(old_start, 3),
            "old_end": round(old_end, 3),
            "refined_start": round(refined_start, 3),
            "refined_end": round(refined_end, 3),
            "start_delta": start_delta,
            "end_delta": end_delta,
            "tolerance_seconds": WORD_BOUNDARY_TOLERANCE_SECONDS,
        })
        warnings.append(
            f"Line {binding['line']} moved more than {WORD_BOUNDARY_TOLERANCE_SECONDS:.2f}s: "
            f"{old_start:.3f}-{old_end:.3f}s became {refined_start:.3f}-{refined_end:.3f}s. Review it; "
            "neither timing is exact."
        )
    try:
        padding = round(float(payload.get("padding_seconds")), 3)
    except (TypeError, ValueError):
        padding = REFINE_DEFAULT_PADDING_SECONDS
    candidate = {
        "ok": True,
        "engine": ENGINE,
        "alignment_engine": ENGINE,
        "stem_id": str(stem.get("id")),
        "stem_label": binding["label"],
        "line": binding["line"],
        "cue": dict(binding["cue"]),
        "expected_cue": dict(binding["expected_cue"]) if binding["expected_cue"] else dict(binding["cue"]),
        "reference_line": binding["reference_line"],
        "reference_lyric": binding["reference_line"],
        "model_name": model_name,
        "settings": payload.get("settings") if isinstance(payload.get("settings"), dict) else {},
        "padding_seconds": padding,
        "crop_start": round(crop_start, 3),
        "crop_end": round(crop_end, 3),
        "crop_duration_seconds": round(crop_end - crop_start, 3),
        "crop_path": binding["crop_path"],
        "crop_token": binding["crop_token"],
        "crop_sha256": binding["crop_sha256"],
        "expected_srt_hash": binding["expected_srt_hash"],
        "srt_hash": binding["srt_hash"],
        "expected_source_hash": binding["expected_source_hash"],
        "source_hash": binding["source_hash"],
        "main_audio_unchanged": True,
        "old": {"start": round(old_start, 3), "end": round(old_end, 3)},
        "candidate": {"start": round(refined_start, 3), "end": round(refined_end, 3)},
        "start_delta": start_delta,
        "end_delta": end_delta,
        "words": words,
        "local_words": local_words,
        "text_matches": True,
        "payload": local_payload,
        "auto_acceptable": True,
        "quality_reasons": [],
        "warnings": warnings,
        "conflicts": conflicts,
        "requires_accept": True,
        "applies_automatically": False,
        "applied": False,
        "estimated": True,
        "exact": False,
        "estimated_note": ESTIMATED_NOTE,
    }
    return candidate


def _normalize_line_sources(raw: Any, count: int) -> Dict[int, str]:
    sources: Dict[int, str] = {}
    for key, value in (raw.items() if isinstance(raw, dict) else []):
        try:
            index = int(key)
        except (TypeError, ValueError):
            raise ValueError(f"Line source keys must be line numbers, got {key!r}.")
        if index < 0 or index >= count:
            raise ValueError(f"Line source {index} is outside the approved timing (0 to {count - 1}).")
        stem_id = str(value or "").strip()
        if not stem_id:
            raise ValueError(f"Line source {index} has no stem.")
        sources[index] = stem_id
    return sources


def _assert_cues_within_audio(cues: List[Dict[str, Any]], duration: float) -> None:
    """Approved cues must fit inside the main audio: a cue that starts at/after its end or ends more than
    1 ms past it is rejected, never trimmed or dropped (the same 1 ms boundaries enforceAudioTimelineEnd uses)."""
    tolerance = MAIN_AUDIO_DURATION_TOLERANCE_SECONDS
    for cue in cues:
        start = float(cue.get("start") or 0.0)
        end = float(cue.get("end") or 0.0)
        if start >= float(duration) - tolerance:
            raise ValueError(
                f"Cue {cue.get('index')} starts at {start:.3f}s, at or after the main audio ends at "
                f"{float(duration):.3f}s. Shorten the timing or extend the main audio; nothing was applied."
            )
        if end > float(duration) + tolerance:
            raise ValueError(
                f"Cue {cue.get('index')} ends at {end:.3f}s, after the main audio ends at "
                f"{float(duration):.3f}s. Shorten the timing or extend the main audio; nothing was applied."
            )


def _assert_matching_reference_lyrics(
    default_stem: Dict[str, Any],
    default_cues: List[Dict[str, Any]],
    by_stem: Dict[str, Dict[str, Any]],
    stem_cues: Dict[str, List[Dict[str, Any]]],
) -> str:
    """Every stem used by one approval must have been generated from the same reference lyrics.

    The stored lyric hash must agree when both stems have one, and the normalized cue text of every
    line must match. A stale or older record without a hash is still covered by the line comparison.
    """
    hashes = {}
    for stem_id, stem in by_stem.items():
        timing = stem.get("timing") if isinstance(stem.get("timing"), dict) else {}
        hashes[stem_id] = str(timing.get("reference_lyrics_hash") or "")
    present = {value for value in hashes.values() if value}
    if len(present) > 1:
        labels = ", ".join(
            f"{stem.get('label') or stem_id}" for stem_id, stem in by_stem.items() if hashes.get(stem_id)
        )
        raise ValueError(
            f"These stems were generated with different reference lyrics: {labels}. "
            "Use stems generated from the same lyrics, or regenerate the timing."
        )
    for index, default_cue in enumerate(default_cues):
        expected = normalize_cue_text(default_cue.get("text"))
        for stem_id, cues in stem_cues.items():
            if stem_id == str(default_stem.get("id")):
                continue
            received = normalize_cue_text(cues[index].get("text") if index < len(cues) else "")
            if expected != received:
                stem = by_stem[stem_id]
                raise ValueError(
                    f"Line {index + 1} differs between '{default_stem.get('label') or default_stem.get('id')}' "
                    f"and '{stem.get('label') or stem_id}'. Both stems must be generated with the same reference lyrics."
                )
    return next(iter(present), "")


def _timing_revision(manifest: Dict[str, Any], stem_ids: Any) -> str:
    """A token for the manifest and the timing of the stems an approval relied on."""
    parts: List[str] = [f"updated={manifest.get('updated')!r}"]
    for stem_id in sorted({str(item) for item in stem_ids}):
        try:
            stem = _find_stem(manifest, stem_id)
        except ValueError:
            parts.append(f"{stem_id}=missing")
            continue
        timing = stem.get("timing") if isinstance(stem.get("timing"), dict) else {}
        parts.append(":".join([
            stem_id,
            str(stem.get("source_hash") or ""),
            str(timing.get("srt_hash") or ""),
            "stale" if timing.get("stale") else "fresh",
        ]))
    return "|".join(parts)


@_locked_timing_operation
def approve_timing(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Approve timing, optionally taking individual lyric lines from different stems.

    ``line_sources`` maps a zero-based cue index to a stem id. Every stem used this way must be
    current (not stale, same audio hash) and generated with the same reference lyrics (verified by the
    stored lyric hash and the normalized text of every line). Cue boundaries that split a timed word are
    recorded as conflicts; they are reported, never repaired.

    The approval also writes ``approved_words.json``: the exact per-cue word snapshot, assigned by word
    midpoint within the stem's own cues. The manifest approval records its path and SHA-256, the per-stem
    source hashes and a content-derived ``approval_revision``. Word payloads are re-read before commit,
    and a failed write restores the previous SRT, JSON, snapshot and manifest.
    """
    project = _project_folder(payload.get("project_folder"))
    manifest = load_manifest(project)
    default_stem = _find_stem(manifest, payload.get("stem_id"))
    _assert_stem_approvable(default_stem)
    default_srt_text = _stored_srt(default_stem)
    default_cues = parse_srt_cues(default_srt_text)
    stem_srt_hashes = {
        str(default_stem.get("id")): hashlib.sha256(default_srt_text.encode("utf-8")).hexdigest()
    }
    count = len(default_cues)
    if count == 0:
        raise ValueError("The chosen timing source has no cues.")
    line_sources = _normalize_line_sources(payload.get("line_sources"), count)
    by_stem: Dict[str, Dict[str, Any]] = {str(default_stem.get("id")): default_stem}
    stem_cues: Dict[str, List[Dict[str, Any]]] = {str(default_stem.get("id")): default_cues}
    for stem_id in sorted(set(line_sources.values())):
        if stem_id in by_stem:
            continue
        stem = _find_stem(manifest, stem_id)
        _assert_stem_approvable(stem)
        stem_srt_text = _stored_srt(stem)
        stem_srt_hashes[stem_id] = hashlib.sha256(stem_srt_text.encode("utf-8")).hexdigest()
        cues = parse_srt_cues(stem_srt_text)
        if len(cues) != count:
            raise ValueError(
                f"'{stem.get('label') or stem_id}' has {len(cues)} timed line{'s' if len(cues) != 1 else ''}, "
                f"but the approved default has {count}. Use stems generated with the same reference lyrics."
            )
        by_stem[stem_id] = stem
        stem_cues[stem_id] = cues
    reference_hash = _assert_matching_reference_lyrics(default_stem, default_cues, by_stem, stem_cues)
    source_revision = _timing_revision(manifest, by_stem.keys())
    assembled: List[Dict[str, Any]] = []
    cue_sources: List[Dict[str, Any]] = []
    conflicts: List[Dict[str, Any]] = []
    for index in range(count):
        stem_id = line_sources.get(index, str(default_stem.get("id")))
        cue = dict(stem_cues[stem_id][index])
        cue["index"] = index + 1
        cue["stem_id"] = stem_id
        cue["estimated"] = True
        assembled.append(cue)
        cue_sources.append({"line": index, "stem_id": stem_id})
        for conflict in word_boundary_conflicts([cue], _stored_words(by_stem[stem_id])):
            conflicts.append({**conflict, "stem_id": stem_id})
    validation = validate_cues(assembled)
    if not validation["ok"]:
        raise ValueError("The approved timing is not usable: " + " ".join(validation["problems"][:4]))
    duration = _main_audio_duration(project, payload)
    if duration is not None:
        _assert_cues_within_audio(assembled, duration)

    # Timing provenance: record the exact mix these cues were approved against. Without it a later reader
    # cannot tell whether an approval still describes the current audio (the snapshot's own audio hash is
    # derived from whatever file is loaded at read time, so it can never prove that). This is best-effort
    # but explicit: an unreadable audio saves the approval with no fingerprint and a visible warning rather
    # than blocking the workflow, and an approval can never be silently upgraded later.
    main_audio_path = _active_audio_path(project, payload)
    main_audio_sha256: Optional[str] = None
    main_audio_size_bytes: Optional[int] = None
    provenance_warning = ""
    if not main_audio_path:
        provenance_warning = (
            "This approval records no main-audio fingerprint because no main audio is loaded, so vocal mode "
            "evidence will treat its cues as unverified. Load the song and approve again to record one."
        )
    else:
        try:
            main_audio_sha256 = _hash_file(main_audio_path)
            main_audio_size_bytes = os.path.getsize(main_audio_path)
        except OSError as exc:
            main_audio_sha256 = None
            main_audio_size_bytes = None
            provenance_warning = (
                f"This approval records no main-audio fingerprint because the audio could not be read "
                f"({exc}), so vocal mode evidence will treat its cues as unverified. Restore the audio and "
                "approve again to record one."
            )

    # The approval binds the exact words it relied on. Build the snapshot from the current word
    # payloads, then re-read them before committing; an approval can never describe words that were
    # already replaced when it was written.
    bundles = {
        stem_id: _stem_words_bundle(by_stem[stem_id]) for stem_id in sorted(by_stem)
    }
    srt_text = format_srt_cues(assembled)
    srt_hash = hashlib.sha256(srt_text.encode("utf-8")).hexdigest()
    approved_at = time.time()
    approved_at_ms = int(round(approved_at * 1000))
    word_snapshot = scene_plan_snapshot.build_approved_word_snapshot(
        assembled, bundles, srt_hash, approved_at_ms
    )
    word_snapshot_sha256 = scene_plan_snapshot.approved_word_snapshot_sha256(word_snapshot)
    cue_ids_by_stem: Dict[str, List[str]] = {}
    for position, cue in enumerate(assembled):
        cue_ids_by_stem.setdefault(str(cue.get("stem_id")), []).append(
            scene_plan_snapshot.source_cue_id(position)
        )
    stem_sources: List[Dict[str, Any]] = []
    for stem_id in sorted(by_stem):
        stem = by_stem[stem_id]
        timing = stem.get("timing") if isinstance(stem.get("timing"), dict) else {}
        stem_sources.append({
            "stem_id": stem_id,
            "label": str(stem.get("label") or stem_id),
            "role": str(stem.get("role") or ""),
            "audio_source_hash": str(stem.get("source_hash") or timing.get("source_hash") or ""),
            "words_file_sha256": bundles[stem_id]["words_file_sha256"],
            "cue_ids": cue_ids_by_stem.get(stem_id, []),
        })
    approval_revision = scene_plan_snapshot.compute_approval_revision(
        srt_hash=srt_hash,
        cue_count=len(assembled),
        default_stem_id=str(default_stem.get("id")),
        line_sources=line_sources,
        approved_at_ms=approved_at_ms,
        stem_sources=stem_sources,
        word_snapshot_sha256=word_snapshot_sha256,
    )

    # Re-read before committing: a refinement (or another process) may have changed the timing after the
    # cues above were read. The final approval must never describe source data that is no longer current.
    current_manifest = load_manifest(project)
    if _timing_revision(current_manifest, by_stem.keys()) != source_revision:
        raise ValueError(
            "The timing changed while it was being approved, so no approval was saved. Review the stems and approve again."
        )
    for stem_id, expected_srt_hash in stem_srt_hashes.items():
        current_stem = _find_stem(current_manifest, stem_id)
        _assert_stem_approvable(current_stem)
        current_srt_text = _stored_srt(current_stem)
        if hashlib.sha256(current_srt_text.encode("utf-8")).hexdigest() != expected_srt_hash:
            raise ValueError(
                "The timing changed while it was being approved, so no approval was saved. Review the stems and approve again."
            )
    for stem_id, bundle in bundles.items():
        current_stem = _find_stem(current_manifest, stem_id)
        current_bundle = _stem_words_bundle(current_stem)
        if (
            current_bundle["words_path"] != bundle["words_path"]
            or current_bundle["words_file_sha256"] != bundle["words_file_sha256"]
        ):
            raise ValueError(
                f"The words for '{current_stem.get('label') or stem_id}' changed while it was being approved, "
                "so no approval was saved. Review the stem and approve again."
            )
    if main_audio_sha256:
        recheck_path = _active_audio_path(project, payload)
        try:
            recheck_hash = _hash_file(recheck_path) if recheck_path else ""
        except OSError:
            recheck_hash = ""
        if recheck_hash != main_audio_sha256:
            raise ValueError(
                "The main audio changed while the timing was being approved, so no approval was saved. "
                "Load the intended song and approve again."
            )
    manifest = current_manifest
    folder = timing_stems_folder(project, create=True)
    srt_path = os.path.join(folder, APPROVED_SRT_NAME)
    json_path = os.path.join(folder, APPROVED_JSON_NAME)
    snapshot_path = os.path.join(folder, APPROVED_WORDS_NAME)
    approval = {
        "status": "approved",
        "default_stem_id": str(default_stem.get("id")),
        "line_sources": {str(key): value for key, value in sorted(line_sources.items())},
        "cue_sources": cue_sources,
        "srt_path": srt_path,
        "json_path": json_path,
        "srt_hash": srt_hash,
        "cue_count": len(assembled),
        "reference_lyrics_hash": reference_hash,
        "main_audio_duration_seconds": round(float(duration), 4) if duration is not None else None,
        # Provenance, not a guess: the SHA-256 of the mix file this approval was made against. Absent on
        # approvals written before this field existed, and those stay unverified for ever.
        "main_audio_sha256": main_audio_sha256,
        "main_audio_size_bytes": main_audio_size_bytes,
        "main_audio_basename": os.path.basename(main_audio_path) if main_audio_path else "",
        "approved_at": approved_at,
        "approved_at_ms": approved_at_ms,
        "conflicts": conflicts,
        "warnings": validation["warnings"],
        "approval_revision": approval_revision,
        "word_snapshot_path": snapshot_path,
        "word_snapshot_sha256": word_snapshot_sha256,
        "stem_sources": stem_sources,
        "estimated": True,
        "exact": False,
        "estimated_note": ESTIMATED_NOTE,
    }
    # The SRT, the readable approval JSON and the word snapshot are replaced together; the manifest is
    # the commit marker and is written last. A failed write restores every previous byte so the prior
    # approval stays usable.
    previous_bytes = {
        srt_path: _existing_bytes(srt_path),
        json_path: _existing_bytes(json_path),
        snapshot_path: _existing_bytes(snapshot_path),
    }
    written: List[str] = []
    manifest["approval"] = approval
    for stem_id in by_stem:
        current_stem = _find_stem(manifest, stem_id)
        current_stem["review_status"] = "approved"
        if isinstance(current_stem.get("timing"), dict):
            current_stem["timing"]["review_status"] = "approved"
    try:
        _atomic_write_text(srt_path, srt_text)
        written.append(srt_path)
        _atomic_write_json(json_path, {**approval, "cues": assembled})
        written.append(json_path)
        _atomic_write_json(snapshot_path, word_snapshot)
        written.append(snapshot_path)
        _save_manifest(project, manifest)
    except BaseException as exc:
        rollback_errors: List[str] = []
        for path in reversed(written):
            try:
                _restore_file_bytes(path, previous_bytes[path])
            except Exception as rollback_exc:
                rollback_errors.append(f"{os.path.basename(path)}: {rollback_exc}")
        if rollback_errors:
            raise RuntimeError(
                f"Saving the approval failed and the previous files could not be fully restored: {exc}; "
                + "; ".join(rollback_errors)
            ) from exc
        raise
    return {
        "ok": True,
        "approved": True,
        "approval": approval,
        "cues": assembled,
        "cue_count": len(assembled),
        "conflicts": conflicts,
        "warnings": ([*validation["warnings"], provenance_warning] if provenance_warning
                     else list(validation["warnings"])),
        "main_audio_duration_seconds": approval["main_audio_duration_seconds"],
        "main_audio_sha256": main_audio_sha256,
        "main_audio_provenance_warning": provenance_warning,
        "srt_text": srt_text,
        "estimated": True,
        "estimated_note": ESTIMATED_NOTE,
    }


def _approval_stem_ids(approval: Dict[str, Any]) -> List[str]:
    """Every stem the approval says it used, including older records without ``default_stem_id``."""
    ids: List[str] = []

    def add(value: Any) -> None:
        if isinstance(value, dict):
            value = value.get("id") or value.get("stem_id")
        text = str(value or "").strip()
        if text and text not in ids:
            ids.append(text)

    add(approval.get("default_stem_id"))
    add(approval.get("stem_id"))
    line_sources = approval.get("line_sources")
    if isinstance(line_sources, dict):
        for value in line_sources.values():
            add(value)
    elif isinstance(line_sources, list):
        for value in line_sources:
            add(value)
    cue_sources = approval.get("cue_sources")
    if isinstance(cue_sources, list):
        for entry in cue_sources:
            if isinstance(entry, dict):
                add(entry.get("stem_id"))
    stems = approval.get("stems")
    if isinstance(stems, list):
        for value in stems:
            add(value)
    return ids


def _approved_timing(
    payload: Dict[str, Any],
) -> Tuple[Dict[str, Any], str, List[Dict[str, Any]], List[Dict[str, Any]], float]:
    """Load the approved snapshot, verifying its source stems, SRT hash and audio bounds."""
    project = _project_folder(payload.get("project_folder"))
    manifest = load_manifest(project)
    approval = manifest.get("approval") if isinstance(manifest.get("approval"), dict) else None
    if not approval:
        raise ValueError("No timing has been approved for this project yet. Approve a stem's timing first.")
    if approval.get("stale"):
        raise ValueError(
            "The approved timing is stale because a stem's timing changed after approval. "
            "Review the stem and approve the timing again."
        )
    # Re-check every stem the approval used, not only the default: an audio file edited on disk
    # after approval must not be previewed, applied or committed.
    for stem_id in _approval_stem_ids(approval):
        _assert_stem_approvable(_find_stem(manifest, stem_id))
    path = str(approval.get("srt_path") or "")
    if not path or not os.path.isfile(path):
        raise ValueError("The approved timing SRT is missing. Approve the timing again.")
    with open(path, "r", encoding="utf-8-sig") as handle:
        srt_text = handle.read()
    expected_hash = str(approval.get("srt_hash") or "")
    actual_hash = hashlib.sha256(srt_text.encode("utf-8")).hexdigest()
    if not expected_hash or actual_hash != expected_hash:
        raise ValueError(
            "The approved timing SRT was changed outside the app after it was approved. "
            "Approve the timing again before previewing or applying it."
        )
    cues = parse_srt_cues(srt_text)
    if int(approval.get("cue_count") or 0) != len(cues):
        raise ValueError("The approved timing no longer matches its approval record. Approve the timing again.")
    validation = validate_cues(cues)
    if not validation["ok"]:
        raise ValueError("The approved timing is not usable: " + " ".join(validation["problems"][:4]))
    # Apply binds to the exact active main audio; a client-supplied duration is only a fallback.
    duration = _main_audio_duration(project, payload)
    if duration is None:
        raise ValueError(
            "The main audio duration is unknown. Load the main audio before previewing or applying timing."
        )
    _assert_cues_within_audio(cues, duration)
    conflicts: List[Dict[str, Any]] = []
    cue_sources = approval.get("cue_sources") if isinstance(approval.get("cue_sources"), list) else []
    if cue_sources:
        for entry in cue_sources:
            if not isinstance(entry, dict):
                continue
            try:
                index = int(entry.get("line"))
            except (TypeError, ValueError):
                continue
            if index < 0 or index >= len(cues):
                continue
            stem_id = str(entry.get("stem_id") or "")
            try:
                stem = _find_stem(manifest, stem_id)
            except ValueError:
                continue
            for conflict in word_boundary_conflicts([cues[index]], _stored_words(stem)):
                conflicts.append({**conflict, "stem_id": stem_id})
    return approval, srt_text, cues, conflicts, duration


def load_approved_word_snapshot(project_folder: Any) -> Optional[Dict[str, Any]]:
    """The approval-bound word snapshot as stored, or ``None`` when this approval has none yet.

    Reading never mutates anything. Legacy approvals (before the snapshot existed) return ``None`` so
    the legacy apply path keeps working; the planner reports ``APPROVAL_SNAPSHOT_MISSING`` itself.
    """
    project = _project_folder(project_folder)
    manifest = load_manifest(project)
    approval = manifest.get("approval") if isinstance(manifest.get("approval"), dict) else None
    if not approval:
        return None
    path = str(approval.get("word_snapshot_path") or "")
    if not path or not os.path.isfile(path):
        return None
    try:
        data = _read_json(path, None)
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def load_planned_source(project_folder: Any) -> Dict[str, Any]:
    """Load and validate the planner ``SourceSnapshot`` (see ``builder.scene_plan_store``).

    Imported lazily so ``timing_stems`` never depends on the planner store at module import time.
    """
    from . import scene_plan_store

    return scene_plan_store.load_planned_source(project_folder)


def _scene_has_video(scene: Dict[str, Any]) -> bool:
    return bool(
        str(scene.get("video_path") or "").strip()
        or str(scene.get("video_source_path") or "").strip()
        or (isinstance(scene.get("video_history"), list) and len(scene["video_history"]) > 0)
        or str(scene.get("video_status") or "") in {"done", "running", "error"}
    )


def _scene_has_active_draft(scene: Dict[str, Any]) -> bool:
    draft = scene.get("minimax_h3_draft")
    return isinstance(draft, dict) and bool(str(draft.get("id") or "").strip())


def preview_apply(payload: Dict[str, Any]) -> Dict[str, Any]:
    """What applying the approved timing would do. Nothing is written or changed."""
    approval, srt_text, cues, conflicts, duration = _approved_timing(payload)
    mode = str(payload.get("mode") or "create").strip().lower()
    if mode not in APPLY_MODES:
        raise ValueError(f"Unknown apply mode: {mode}. Use create or realign.")
    overlays = payload.get("overlay_segments")
    overlay_count = len([item for item in overlays if isinstance(item, dict)]) if isinstance(overlays, list) else 0
    existing = payload.get("segments")
    existing = existing if isinstance(existing, list) else []
    target = [scene for scene in existing if isinstance(scene, dict)]
    changes: List[Dict[str, Any]] = []
    invalidated: List[Dict[str, Any]] = []
    invalidated_drafts: List[Dict[str, Any]] = []
    custom_audio_ids: List[Any] = []
    if mode == "realign":
        if not target:
            raise ValueError("Realign needs the current timeline scenes.")
        rendering = [scene for scene in target if str(scene.get("video_status") or "") == "running"]
        if rendering:
            raise ValueError(
                f"{len(rendering)} scene{'s are' if len(rendering) != 1 else ' is'} still rendering. "
                "Wait for rendering to finish before realigning the timeline."
            )
        ordered = sorted(target, key=lambda scene: (float(scene.get("start") or 0), float(scene.get("end") or 0)))
        if len(ordered) != len(cues):
            raise ValueError(
                f"The approved timing has {len(cues)} cue{'s' if len(cues) != 1 else ''}, but the timeline has "
                f"{len(ordered)} scene{'s' if len(ordered) != 1 else ''}. Create scenes from the timing, or approve "
                "timing with the same number of lines."
            )
        for scene, cue in zip(ordered, cues):
            previous_start = float(scene.get("start") or 0)
            previous_end = float(scene.get("end") or 0)
            changed = abs(previous_start - cue["start"]) > CUE_EPSILON or abs(previous_end - cue["end"]) > CUE_EPSILON
            changes.append({
                "id": scene.get("id"),
                "label": scene.get("label"),
                "start": cue["start"],
                "end": cue["end"],
                "previous_start": previous_start,
                "previous_end": previous_end,
                "changed": changed,
            })
            if changed and _scene_has_video(scene):
                invalidated.append({"id": scene.get("id"), "label": scene.get("label")})
            if changed and _scene_has_active_draft(scene):
                invalidated_drafts.append({"id": scene.get("id"), "label": scene.get("label")})
            if str(scene.get("custom_audio_path") or "").strip():
                custom_audio_ids.append(scene.get("id"))
    return {
        "ok": True,
        "approved": True,
        "mode": mode,
        "cue_count": len(cues),
        "conflicts": conflicts,
        "needs_conflict_acknowledgement": bool(conflicts),
        "needs_acknowledgement": bool(conflicts),
        "would_replace_existing_scenes": mode == "create" and bool(target),
        "would_clear_overlays": mode == "create" and overlay_count > 0,
        "needs_overlay_acknowledgement": mode == "create" and overlay_count > 0,
        "overlays_cleared": mode == "create" and overlay_count > 0,
        "overlays_preserved": mode == "realign",
        "overlay_count": overlay_count,
        "invalidated_video_scene_ids": [item["id"] for item in invalidated],
        "invalidated_video_count": len(invalidated),
        "invalidated_videos": invalidated,
        "invalidated_draft_scene_ids": [item["id"] for item in invalidated_drafts],
        "invalidated_draft_count": len(invalidated_drafts),
        "needs_video_acknowledgement": bool(invalidated),
        "custom_audio_scene_ids": custom_audio_ids,
        "custom_audio_note": (
            "Custom scene audio keeps its own length; only its timeline start moves with the scene."
            if mode == "realign" and custom_audio_ids else ""
        ),
        "srt_text": srt_text,
        "srt_path": approval.get("srt_path"),
        "changes": changes,
        "existing_scene_count": len(target),
        "scene_count": len(cues) if mode == "create" else len(target),
        "main_audio_duration_seconds": round(float(duration), 4),
        "last_cue_end_seconds": round(float(cues[-1]["end"]), 4),
        "warnings": approval.get("warnings") if isinstance(approval.get("warnings"), list) else [],
        "estimated": True,
        "estimated_note": ESTIMATED_NOTE,
    }


@_locked_timing_operation
def apply_approved_timing(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Create scenes from the approved SRT, or move existing scene boundaries onto it.

    ``mode: "create"`` parses the approved SRT through the Builder's existing
    ``_parse_srt_segments`` and replaces the base timeline, so overlays built on the old base scenes are
    cleared; that needs ``acknowledge_overlays`` when overlays exist. It does not write
    ``builder_segments.srt``: the UI commits the session first, then calls :func:`commit_approved_srt`.
    ``mode: "realign"`` keeps each existing scene object and only replaces ``start``/``end`` (and shifts
    ``custom_audio_timeline_start`` by the same delta). A scene whose boundaries move
    and that has a rendered video is marked ``video_status: "none"`` and ``video_timing_invalidated: true``
    so it is not exported or stitched with the old timing; its media and history are kept, and the caller
    removes the scene latent through the Builder's existing latent route. That needs
    ``acknowledge_invalidated_videos``.

    Existing scene prompts, images, references, overlay clips (realign) and the main audio are untouched.
    Applying changes the timeline, so ``confirm`` must be true; word-splitting conflicts need
    ``acknowledge_conflicts``.
    """
    if not payload.get("confirm"):
        raise ValueError("Applying timing changes the timeline. Confirm it explicitly to continue.")
    preview = preview_apply(payload)
    if preview["conflicts"] and not payload.get("acknowledge_conflicts"):
        raise ValueError(
            f"{len(preview['conflicts'])} approved cue boundar{'y cuts' if len(preview['conflicts']) == 1 else 'ies cut'} "
            "through a timed word. Review the conflicts and acknowledge them before applying."
        )
    if preview.get("would_replace_existing_scenes") and not payload.get("acknowledge_replace"):
        raise ValueError(
            f"Creating scenes from the approved timing replaces the {preview['existing_scene_count']} current scene"
            f"{'s' if preview['existing_scene_count'] != 1 else ''}. Confirm the replacement before applying, or "
            "realign the existing scenes instead."
        )
    if preview.get("needs_overlay_acknowledgement") and not payload.get("acknowledge_overlays"):
        raise ValueError(
            f"Creating scenes replaces the base timeline, so the {preview['overlay_count']} overlay clip"
            f"{'s' if preview['overlay_count'] != 1 else ''} would be cleared. Acknowledge that before applying, "
            "or use realign so overlays stay in place."
        )
    if preview.get("needs_video_acknowledgement") and not payload.get("acknowledge_invalidated_videos"):
        raise ValueError(
            f"{preview['invalidated_video_count']} rendered scene"
            f"{'s' if preview['invalidated_video_count'] != 1 else ''} would be marked for rerender because their "
            "boundaries move. Their videos and history are kept, but they stop being export-ready. Acknowledge that "
            "before applying."
        )
    project = _project_folder(payload.get("project_folder"))
    mode = preview["mode"]
    srt_text = preview["srt_text"]
    # Parse through the Builder's existing SRT import, but do not write builder_segments.srt yet: the
    # UI commits the session first and then calls commit_approved_srt, so a failed/stale save cannot
    # leave the project SRT ahead of the project session.
    from .audio import _parse_srt_segments, _srt_path

    srt_path = _srt_path(project)
    cues = parse_srt_cues(srt_text)
    if mode == "create":
        segments = _parse_srt_segments(srt_text)
        if len(segments) != len(cues):
            raise ValueError("The Builder's SRT import did not produce one scene per approved cue.")
        return {
            "ok": True,
            "applied": True,
            "mode": mode,
            "segments": segments,
            "cue_count": len(cues),
            "scene_count": len(segments),
            "srt_text": srt_text,
            "srt_path": srt_path,
            "timing_frozen": True,
            "conflicts": preview["conflicts"],
            "overlays_cleared": bool(preview.get("overlays_cleared")),
            "overlay_count": preview.get("overlay_count", 0),
            "invalidated_video_scene_ids": [],
            "estimated": True,
            "estimated_note": ESTIMATED_NOTE,
        }
    target = [scene for scene in (payload.get("segments") or []) if isinstance(scene, dict)]
    ordered = sorted(target, key=lambda scene: (float(scene.get("start") or 0), float(scene.get("end") or 0)))
    updated: List[Dict[str, Any]] = []
    changed: List[Any] = []
    invalidated_ids: List[Any] = []
    invalidated_draft_ids: List[Any] = []
    custom_audio_ids: List[Any] = []
    for scene, cue in zip(ordered, cues):
        item = dict(scene)
        previous_start = float(scene.get("start") or 0)
        previous_end = float(scene.get("end") or 0)
        delta = float(cue["start"]) - previous_start
        item["start"] = cue["start"]
        item["end"] = cue["end"]
        if abs(previous_start - cue["start"]) > CUE_EPSILON or abs(previous_end - cue["end"]) > CUE_EPSILON:
            changed.append(scene.get("id"))
            if _scene_has_video(scene):
                invalidated_ids.append(scene.get("id"))
                # Keep the video and its history; only stop it counting as a ready render for the new timing.
                item["video_status"] = "none"
                item["video_timing_invalidated"] = True
            if _scene_has_active_draft(scene):
                invalidated_draft_ids.append(scene.get("id"))
                # The saved pass-1 latent belongs to the old timing: clear the active draft id so finalize
                # cannot reuse it. Its draft video stays in video_history/backups.
                item["minimax_h3_draft"] = None
        custom_start = scene.get("custom_audio_timeline_start")
        try:
            custom_start_value = float(custom_start)
        except (TypeError, ValueError):
            custom_start_value = None
        if custom_start_value is not None and abs(delta) > 1e-9:
            item["custom_audio_timeline_start"] = round(custom_start_value + delta, 4)
        if str(scene.get("custom_audio_path") or "").strip():
            custom_audio_ids.append(scene.get("id"))
        updated.append(item)
    return {
        "ok": True,
        "applied": True,
        "mode": mode,
        "segments": updated,
        "changed_ids": changed,
        "cue_count": len(cues),
        "scene_count": len(updated),
        "srt_text": srt_text,
        "srt_path": srt_path,
        "timing_frozen": True,
        "conflicts": preview["conflicts"],
        "overlays_preserved": True,
        "overlay_count": preview.get("overlay_count", 0),
        "invalidated_video_scene_ids": invalidated_ids,
        "invalidated_draft_scene_ids": invalidated_draft_ids,
        "invalidated_draft_count": len(invalidated_draft_ids),
        "custom_audio_scene_ids": custom_audio_ids,
        "estimated": True,
        "estimated_note": ESTIMATED_NOTE,
    }


@_locked_timing_operation
def commit_approved_srt(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Write the approved SRT to the project only after the UI committed the matching session.

    Re-validates the approval hash and cue/audio bounds, then uses the Builder's existing SRT import
    writer. A failure raises instead of leaving the caller to assume the file was written.
    """
    project = _project_folder(payload.get("project_folder"))
    approval, srt_text, cues, _conflicts, _duration = _approved_timing(payload)
    from .audio import _parse_srt_segments, _save_project_srt

    # Parse before the file write, so a parse failure cannot leave a new SRT beside an old session.
    segments = _parse_srt_segments(srt_text)
    if len(segments) != len(cues):
        raise ValueError("The Builder's SRT import did not produce one scene per approved cue.")
    saved = _save_project_srt({"project_folder": project, "srt_text": srt_text})
    if int(saved.get("scene_count") or 0) and int(saved.get("scene_count")) != len(cues):
        raise ValueError("The Builder's SRT import wrote a different number of scenes than the approval.")
    return {
        "ok": True,
        "srt_path": saved.get("srt_path") or approval.get("srt_path"),
        "cue_count": len(cues),
        "scene_count": len(segments),
        "segments": segments,
        "estimated": True,
        "estimated_note": ESTIMATED_NOTE,
    }
