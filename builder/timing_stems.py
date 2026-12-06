"""Vocal timing stems: extra vocal/instrumental stems that only supply lyric timing.

The main project audio stays the render and final-mux source. A timing stem is a separate upload
(usually the vocal stem of the same song). Each stem is transcribed with the existing timestamped
Stable-ts workflow and large-v3 against the same reference lyrics, and produces an SRT plus the
word-timing JSON. The timing is always labelled estimated; the person reviews and approves it, and
may take one line from one stem and the next line from another.

Files live in ``<project>/project_audio/timing_stems/``. The manifest is
``timing_stems.json``; one folder per stem holds the uploaded audio, its generated SRT and the
word-timing JSON. Approval writes ``approved_timing.srt`` / ``approved_timing.json``.

One saved lyric line can also be refined locally: a padded crop of that stem is transcribed with the
same reference line, mapped back onto the full-song timeline, and only that cue and word segment are
replaced. The original and refined times are reported, and the result stays estimated; a difference
over 0.15 s is a review conflict.

Applying an approved SRT is explicit: it either creates scenes through the Builder's existing SRT
import (``builder.audio._save_project_srt`` / ``_parse_srt_segments``), or moves existing scene
boundaries onto the approved cues. Existing scene content, prompts, references and the main audio
are never changed by this module.

Pure Python: no ComfyUI, torch or aiohttp imports. ``builder.audio`` is imported only inside
:func:`apply_approved_timing`, so tests and tools can read the manifest without ComfyUI running. The
optional WhisperX alignment helper (``general/whisperx_alignment.py``) is imported only inside
:func:`whisperx_refine_candidate`, so a host without torch/whisperx still loads this module.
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
from typing import Any, Dict, List, Optional, Tuple

FOLDER_PARTS = ("project_audio", "timing_stems")
MANIFEST_NAME = "timing_stems.json"
APPROVED_SRT_NAME = "approved_timing.srt"
APPROVED_JSON_NAME = "approved_timing.json"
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
    "Candidates are reviewed and accepted or rejected one line at a time; nothing is applied automatically."
)
# Score thresholds only produce warnings. The calibration run on a singing stem produced good words near
# 0.50-0.67, so a single low word is a review hint, not a rejection; an overall low mean is the stronger
# signal that the aligner locked onto the wrong phrase.
WHISPERX_LOW_WORD_SCORE = 0.5
WHISPERX_LOW_MEAN_WORD_SCORE = 0.6
WHISPERX_MIN_WORD_SCORE = 0.3
WHISPERX_MAX_SCORE_WORDS = 8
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


@_locked_timing_operation
def save_timing_result(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Persist the SRT and word payload generated for one stem.

    The SRT is built from the words the workflow returned when ``srt_text`` is not supplied. Cue
    validation must pass; nothing is repaired. A stem whose audio was replaced keeps its old timing
    but is marked stale rather than silently approved.
    """
    project = _project_folder(payload.get("project_folder"))
    manifest = load_manifest(project)
    stem = _find_stem(manifest, payload.get("stem_id"))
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
    _atomic_write_text(srt_path, srt_text)
    if transcript is not None:
        _atomic_write_json(words_path, transcript)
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
    _save_manifest(project, manifest)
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
    """Save an edited SRT and/or a review state for one stem. Edited timing stays estimated."""
    project = _project_folder(payload.get("project_folder"))
    manifest = load_manifest(project)
    stem = _find_stem(manifest, payload.get("stem_id"))
    timing = stem.get("timing") if isinstance(stem.get("timing"), dict) else None
    if not timing:
        raise ValueError("Generate timing for this stem before reviewing it.")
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


def _mapped_word_scores(mapped_segments: List[Dict[str, Any]]) -> List[float]:
    """Every word confidence the refined result carried, in word order (empty for Stable-ts)."""
    scores: List[float] = []
    for segment in mapped_segments:
        for word in segment.get("words") or []:
            if isinstance(word, dict):
                score = _word_score(word.get("score"))
                if score is not None:
                    scores.append(score)
    return scores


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
    if crop_token and crop_token not in os.path.basename(crop_path):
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
    updated_cues = [dict(item) for item in cues]
    updated_cues[line - 1]["start"] = round(refined_start, 3)
    updated_cues[line - 1]["end"] = round(refined_end, 3)
    updated_cues[line - 1]["text"] = line_text
    validation = validate_cues(updated_cues, duration or None)
    if not validation["ok"]:
        raise ValueError(
            f"Refining line {line} would make the timing unusable: " + " ".join(validation["problems"][:4])
        )
    warnings = list(validation["warnings"])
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
        word_scores = _mapped_word_scores(mapped_segments)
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
            "settings": settings,
            "adjusted_gaps": bool(settings.get("adjust_gaps")),
            "refined_at": now,
            "source_hash": expected_hash,
            "warnings": warnings,
            "conflicts": conflicts,
            "estimated": True,
            "exact": False,
        }
        existing_warnings = timing.get("warnings") if isinstance(timing.get("warnings"), list) else []
        timing.update({
            "srt_hash": hashlib.sha256(new_srt_text.encode("utf-8")).hexdigest(),
            "cue_count": len(updated_cues),
            "review_status": "needs_review",
            "refined": True,
            "refined_at": now,
            "warnings": list(dict.fromkeys([str(item) for item in existing_warnings] + warnings)),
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


def _whisperx_candidate_warnings(
    words: List[Dict[str, Any]],
    reference_line: str,
    crop_duration: float,
) -> List[str]:
    """Review warnings for one alignment: low scores, empty words, wrong text or words outside the crop."""
    warnings: List[str] = []
    scored = [word for word in words if word.get("score") is not None]
    if not scored:
        warnings.append(
            "WhisperX returned no word scores, so the alignment cannot be checked for confidence. Review the word times."
        )
    else:
        mean_score = sum(float(word["score"]) for word in scored) / len(scored)
        if mean_score < WHISPERX_LOW_MEAN_WORD_SCORE:
            warnings.append(
                f"The mean word score is {mean_score:.3f}, below {WHISPERX_LOW_MEAN_WORD_SCORE:.2f}. "
                "Low scores like this often mean the aligner locked onto a nearby phrase; review the candidate carefully."
            )
        low = [word for word in scored if float(word["score"]) < WHISPERX_LOW_WORD_SCORE]
        if low:
            detail = "; ".join(
                f"\"{word.get('text')}\" {float(word['start']):.3f}-{float(word['end']):.3f}s "
                f"score {float(word['score']):.3f}"
                for word in low[:WHISPERX_MAX_SCORE_WORDS]
            )
            more = "" if len(low) <= WHISPERX_MAX_SCORE_WORDS else f" (+{len(low) - WHISPERX_MAX_SCORE_WORDS} more)"
            warnings.append(
                f"{len(low)} word(s) scored below {WHISPERX_LOW_WORD_SCORE:.2f}: {detail}{more}."
            )
        very_low = [word for word in scored if float(word["score"]) < WHISPERX_MIN_WORD_SCORE]
        if very_low:
            warnings.append(
                f"{len(very_low)} word(s) scored below {WHISPERX_MIN_WORD_SCORE:.2f}; those times are unreliable."
            )
    empty = [
        word for word in words
        if float(word.get("end", 0)) <= float(word.get("start", 0)) + CUE_EPSILON
    ]
    if empty:
        names = ", ".join(f"\"{word.get('text')}\"" for word in empty[:WHISPERX_MAX_SCORE_WORDS])
        warnings.append(f"{len(empty)} aligned word(s) have no positive duration: {names}.")
    reference_tokens = normalize_cue_text(reference_line).split()
    if len(words) != len(reference_tokens):
        warnings.append(
            f"WhisperX aligned {len(words)} word(s) but the saved line has {len(reference_tokens)}. "
            "A missing or extra word can mean the wrong phrase was aligned."
        )
    aligned_text = " ".join(str(word.get("text") or "") for word in words)
    if normalize_cue_text(aligned_text) != normalize_cue_text(reference_line):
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
    """
    prepared = prepare_refine_crop(payload)
    alignment_module = _whisperx_alignment_module()
    alignment = alignment_module.align_reference_line(
        prepared["crop_path"],
        prepared["reference_lyric"],
        crop_duration=prepared["crop_duration_seconds"],
        language_code=str(payload.get("alignment_language") or WHISPERX_ALIGNMENT_LANGUAGE),
        device=payload.get("device") or None,
        model_name=payload.get("alignment_model") or None,
        model_dir=payload.get("model_dir") or None,
    )
    raw_words = alignment.get("words") if isinstance(alignment, dict) else None
    if not isinstance(raw_words, list) or not raw_words:
        raise ValueError("WhisperX returned no aligned words for this line, so there is no candidate to review.")
    crop_start = float(prepared["crop_start"])
    crop_duration = float(prepared["crop_duration_seconds"])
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
    warnings = _whisperx_candidate_warnings(words, prepared["reference_lyric"], crop_duration)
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
    scores = [float(word["score"]) for word in words if "score" in word]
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
        "mean_word_score": round(sum(scores) / len(scores), 3) if scores else None,
        "min_word_score": min(scores) if scores else None,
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
    approval_revision = _timing_revision(manifest, by_stem.keys())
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
    # Re-read before committing: a refinement (or another process) may have changed the timing after the
    # cues above were read. The final approval must never describe source data that is no longer current.
    current_manifest = load_manifest(project)
    if _timing_revision(current_manifest, by_stem.keys()) != approval_revision:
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
    manifest = current_manifest
    folder = timing_stems_folder(project, create=True)
    srt_path = os.path.join(folder, APPROVED_SRT_NAME)
    json_path = os.path.join(folder, APPROVED_JSON_NAME)
    srt_text = format_srt_cues(assembled)
    _atomic_write_text(srt_path, srt_text)
    approval = {
        "status": "approved",
        "default_stem_id": str(default_stem.get("id")),
        "line_sources": {str(key): value for key, value in sorted(line_sources.items())},
        "cue_sources": cue_sources,
        "srt_path": srt_path,
        "json_path": json_path,
        "srt_hash": hashlib.sha256(srt_text.encode("utf-8")).hexdigest(),
        "cue_count": len(assembled),
        "reference_lyrics_hash": reference_hash,
        "main_audio_duration_seconds": round(float(duration), 4) if duration is not None else None,
        "approved_at": time.time(),
        "conflicts": conflicts,
        "warnings": validation["warnings"],
        "estimated": True,
        "exact": False,
        "estimated_note": ESTIMATED_NOTE,
    }
    _atomic_write_json(json_path, {**approval, "cues": assembled})
    manifest["approval"] = approval
    for stem_id in by_stem:
        current_stem = _find_stem(manifest, stem_id)
        current_stem["review_status"] = "approved"
        if isinstance(current_stem.get("timing"), dict):
            current_stem["timing"]["review_status"] = "approved"
    _save_manifest(project, manifest)
    return {
        "ok": True,
        "approved": True,
        "approval": approval,
        "cues": assembled,
        "cue_count": len(assembled),
        "conflicts": conflicts,
        "warnings": validation["warnings"],
        "main_audio_duration_seconds": approval["main_audio_duration_seconds"],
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
