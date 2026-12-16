"""Deterministic planner prompt construction, strict preflight hand-off and response parsing.

This module builds the single full-song instruction for the already-selected Builder LLM Runner,
calls the strict preflighted runner path exactly once, and parses the reply into a validated
``LLMSelection``. It has no model picker, credential store or second request.

Architecture §7: the LLM chooses only ordered legal cut IDs. Story Builder owns all creative intent,
rationale and narrative direction. All times, lyrics and word mappings stay compiler-owned.
"""

import json
import math
import re
import unicodedata
from typing import Any, Dict, Iterable, List, Optional

from . import scene_plan_compiler as compiler
from . import scene_plan_snapshot as contracts

PROMPT_SCHEMA_VERSION = 1
CUT_ID_CHARS = 16
# The response is JSON-heavy and may contain escaped quotes/backslashes. Two characters per token is
# a deliberately conservative lower bound for the maximum serialized legal output; it is not a fixed
# per-scene allowance or a fixed JSON-overhead constant.
RESPONSE_CHARS_PER_TOKEN = 2
MAX_DIAGNOSTIC_EXCERPT = 400
PLANNER_LABEL = "Scene Planner"
RESPONSE_ENCODING_CONTRACT = (
    "Return ordinary UTF-8 JSON. Write non-ASCII characters directly; never use \\uXXXX escapes. "
    "Use only the standard JSON escapes for double quote, backslash, newline, carriage return and tab. "
    "Do not include other control characters."
)

RESPONSE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["cut_ids"],
    "properties": {
        "cut_ids": {"type": "array", "items": {"type": "string"}},
    },
}


def _short(value: Any, length: int = 12) -> str:
    text = str(value or "")
    return text[:length] if text else ""


def _seconds(value_us: Any) -> str:
    return contracts.us_to_display_seconds(int(value_us), 6)


def _notes_json(notes: Any) -> str:
    if not notes:
        return "(none)"
    return json.dumps(notes, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)


def _cue_words(cue: Dict[str, Any]) -> List[Dict[str, Any]]:
    words = cue.get("words")
    if not isinstance(words, list):
        return []
    result = []
    for word in words:
        if not isinstance(word, dict):
            continue
        result.append({
            "source_word_id": str(word.get("source_word_id") or ""),
            "start_us": int(word.get("start_us") or 0),
            "end_us": int(word.get("end_us") or 0),
            "text": str(word.get("text") or ""),
        })
    return result


def max_possible_scene_count(snapshot: Dict[str, Any], catalog: Dict[str, Any]) -> int:
    """The largest scene count the accountability invariant can imply for the response budget.

    One scene per cue, one per recorded word for an oversized complete-word cue, plus two possible
    lyric-free edge scenes. This is deliberately an overestimate; the budget is never lowered.
    """
    settings = catalog.get("settings") if isinstance(catalog.get("settings"), dict) else {}
    hard_max = int(settings.get("hard_max_us") or 0)
    total = 0
    for cue in snapshot.get("cues") or []:
        if not isinstance(cue, dict):
            continue
        duration = int(cue.get("end_us") or 0) - int(cue.get("start_us") or 0)
        words = _cue_words(cue)
        if hard_max and duration > hard_max and cue.get("words_status") == "complete":
            total += max(1, len(words))
        else:
            total += 1
    return total + 2


def max_serialized_response_chars(scene_count: Any) -> int:
    """Exact largest legal response for the cut-id-only contract.

    ``scene_count`` is the maximum possible scene count; a selection has at most one fewer cut IDs.
    The JSON contains only deterministic cut IDs and structural punctuation, serialized as ordinary
    UTF-8 with no scene prose.
    """
    count = max(1, int(scene_count))
    cut_id = f"cut_{0:012d}".ljust(CUT_ID_CHARS, "0")
    payload = {"cut_ids": [cut_id] * max(0, count - 1)}
    return len(json.dumps(payload, separators=(",", ":"), ensure_ascii=False))


def required_response_tokens_for_scene_count(scene_count: Any) -> int:
    serialized_chars = max_serialized_response_chars(scene_count)
    return int(math.ceil(serialized_chars / RESPONSE_CHARS_PER_TOKEN))


def required_response_tokens(snapshot: Dict[str, Any], catalog: Dict[str, Any]) -> int:
    """Response budget covering the maximum serialized legal output for this source/catalog."""
    return required_response_tokens_for_scene_count(max_possible_scene_count(snapshot, catalog))


def _provenance_text(cut: Dict[str, Any]) -> str:
    provenance = cut.get("provenance") if isinstance(cut.get("provenance"), dict) else {}
    parts: List[str] = []
    cue_ids = [str(value) for value in provenance.get("cue_ids") or [] if str(value)]
    if cue_ids:
        edges = ",".join(str(value) for value in provenance.get("edges") or [] if str(value))
        parts.append("cue=" + ",".join(cue_ids) + (f" edges={edges}" if edges else ""))
    if provenance.get("gap_id"):
        parts.append(f"gap={provenance['gap_id']}")
    before = provenance.get("before_word_id")
    after = provenance.get("after_word_id")
    if before or after:
        parts.append(f"words={before or '-'}->{after or '-'}")
    beat_ids = [int(value) for value in provenance.get("beat_indexes") or [] if isinstance(value, int)]
    if beat_ids:
        parts.append("beats=" + ",".join(str(value) for value in beat_ids))
    return " | ".join(parts)


def _beat_section(catalog: Dict[str, Any], beat_metadata: Optional[Dict[str, Any]]) -> str:
    metadata = beat_metadata if isinstance(beat_metadata, dict) else {}
    use_beats = metadata.get("use_beats")
    if use_beats is None:
        use_beats = catalog.get("use_beats")
    beats = metadata.get("beats_us")
    if not isinstance(beats, list):
        beats = catalog.get("beats_us") or []
    status = str(metadata.get("beat_status") or ("enabled" if use_beats else "disabled"))
    if not use_beats:
        return "MUSICAL BEATS: disabled; do not rely on beat alignment."
    warning = str(metadata.get("warning") or "").strip()
    suffix = f"; warning={warning}" if warning else ""
    return (
        f"MUSICAL BEATS: enabled; status={status}; count={len(beats)}; "
        f"beat-aligned cuts are marked in the catalog{suffix}"
    )


def build_planner_prompt(
    snapshot: Dict[str, Any],
    catalog: Dict[str, Any],
    *,
    guidance: Any = "",
    timeline_notes: Any = None,
    beat_metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build the deterministic full-song instruction and its SHA-256.

    The prompt contains every approved cue and word, the complete legal-cut registry, the audio
    identity/duration, duration settings, full untruncated guidance, saved Timeline Notes and the
    exact JSON response contract. It contains no Story Builder material, prompts, media or secrets.
    """
    approval = snapshot.get("approval") if isinstance(snapshot.get("approval"), dict) else {}
    audio = snapshot.get("audio") if isinstance(snapshot.get("audio"), dict) else {}
    settings = catalog.get("settings") if isinstance(catalog.get("settings"), dict) else {}
    duration_us = int(catalog.get("duration_us") or audio.get("duration_us") or 0)
    cues = snapshot.get("cues") if isinstance(snapshot.get("cues"), list) else []
    cuts = catalog.get("cuts") if isinstance(catalog.get("cuts"), list) else []
    guidance_text = str(guidance or "")
    lines: List[str] = [
        "You are planning scene boundaries for one complete music video song.",
        "",
        "HARD RULES:",
        "- Select only cut_id values from the LEGAL CUT CATALOG below. Never select cut_start or cut_end.",
        "- Return only an ordered cut_ids array. Do not return scenes, labels, intent, rationale, narrative purpose or substitute prose; Story Builder owns creative direction.",
        ("- Keep every SRT cue whole. Choose scene changes for dramatic beats, changes of place, action "
         "and musical phrasing. Group related cues together. Each scene can contain many independently "
         "rendered shots. Ignore previous scene numbers and generation limits." if catalog.get("narrative_scenes") else
         "- Keep every SRT cue whole. Choose cuts for the supplied narrative arc and pacing, independent of "
         "previous scene numbers. Every scene must satisfy the hard maximum." if catalog.get("whole_cues") else
         "- Use the fewest cuts that satisfy the hard maximum; every resulting scene must stay within it."),
        "- Do not rewrite lyrics.",
        "- Do not output any timestamps, times, seconds or duration fields. The deterministic compiler owns every time.",
        "- Never reorder, duplicate, omit or paraphrase lyric content. Never request a cut through a recorded word.",
        "- Prefer beat-aligned cuts only when they are legal and fit the edit; otherwise use any legal cut.",
        "- Output exactly one JSON object matching the response contract. No prose before or after it.",
        "- RESPONSE ENCODING: ordinary UTF-8 JSON. Write non-ASCII directly; never use \\uXXXX escapes.",
        "",
        f"MAIN AUDIO: duration={_seconds(duration_us)}s; cue_count={len(cues)}",
        "SOURCE IDENTITY: "
        f"approval={_short(approval.get('revision'))} "
        f"srt={_short(approval.get('srt_hash'))} "
        f"words={_short(approval.get('word_snapshot_sha256'))} "
        f"audio={_short(audio.get('content_sha256'))}",
        (
            "DURATION SETTINGS: Narrative pacing only. Any suggested duration is a soft preference."
            if catalog.get("narrative_scenes") else
            "DURATION SETTINGS: "
            f"min={_seconds(settings.get('min_us', 0))}s preferred; "
            f"target={_seconds(settings.get('target_us', 0))}s; "
            f"hard max={_seconds(settings.get('hard_max_us', 0))}s "
            "(= target + variance; a scene above it is invalid)"
        ),
        _beat_section(catalog, beat_metadata),
        "",
        "APPROVED CUES (exact text and approval-bound words):",
    ]
    if not cues:
        lines.append("(no approved cues)")
    for cue in cues:
        cue_id = str(cue.get("source_cue_id") or "")
        cue_start = int(cue.get("start_us") or 0)
        cue_end = int(cue.get("end_us") or 0)
        words = _cue_words(cue)
        status = str(cue.get("words_status") or ("none" if not words else "complete"))
        lines.append(
            f"CUE {cue_id} | index={cue.get('index')} | {_seconds(cue_start)}s-{_seconds(cue_end)}s | words={status}"
        )
        lines.append(f"TEXT: {str(cue.get('text') or '')}")
        if not words:
            lines.append("WORDS: none (no recorded word timings; plan this cue only as a whole cue)")
        elif status != "complete":
            lines.append("WORDS: ambiguous or incomplete (do not request a word-level split)")
            for word in words:
                lines.append(
                    f"  {word['source_word_id']} | {_seconds(word['start_us'])}s-{_seconds(word['end_us'])}s | {word['text']}"
                )
        else:
            lines.append("WORDS:")
            for word in words:
                lines.append(
                    f"  {word['source_word_id']} | {_seconds(word['start_us'])}s-{_seconds(word['end_us'])}s | {word['text']}"
                )
    lines.extend(["", "LEGAL CUT CATALOG (compiler-owned times; choose only these internal cut_ids):"])
    if not cuts:
        lines.append("(no legal internal cuts; return an empty cut_ids list)")
    for cut in cuts:
        if not isinstance(cut, dict):
            continue
        kinds = ",".join(str(kind) for kind in cut.get("kinds") or [])
        detail = _provenance_text(cut)
        suffix = f" | {detail}" if detail else ""
        lines.append(f"{cut.get('cut_id')} | {_seconds(cut.get('time_us', 0))}s | kinds={kinds}{suffix}")
    lines.extend([
        "Terminal cuts cut_start (0s) and cut_end (duration) are fixed and never selectable.",
        "",
        "PLANNING GUIDANCE (verbatim; never truncated):",
        "<<<",
        guidance_text if guidance_text else "(none)",
        ">>>",
        "",
        "SAVED TIMELINE NOTES (verbatim soft context; do not convert them into timestamps):",
        "<<<",
        _notes_json(timeline_notes),
        ">>>",
        "",
        "RESPONSE CONTRACT: return exactly one JSON object with this shape and no extra keys:",
        json.dumps(RESPONSE_SCHEMA, sort_keys=True, ensure_ascii=False, separators=(",", ":")),
        RESPONSE_ENCODING_CONTRACT,
    ])
    instruction = "\n".join(lines)
    metadata = beat_metadata if isinstance(beat_metadata, dict) else {}
    exact_response_tokens = required_response_tokens(snapshot, catalog)
    beats_for_hash = metadata.get("beats_us")
    if not isinstance(beats_for_hash, list):
        beats_for_hash = catalog.get("beats_us") or []
    return {
        "schema_version": PROMPT_SCHEMA_VERSION,
        "instruction": instruction,
        "prompt_sha256": contracts.sha256_text(instruction),
        "max_scenes": max_possible_scene_count(snapshot, catalog),
        # Exact cut-ID JSON budget. The preflighted runner adds any runner-specific reasoning
        # reserve (own_server only) before measuring and sending max_tokens.
        "response_json_tokens": exact_response_tokens,
        "required_output_tokens": exact_response_tokens,
        "response_schema": RESPONSE_SCHEMA,
        "catalog_hash": str(catalog.get("catalog_hash") or ""),
        "source_snapshot_hash": contracts.source_snapshot_hash(snapshot),
        "beats_sha256": compiler.beats_sha256(beats_for_hash),
    }


# ----------------------------------------------------------------------------------------------------------------------
# Strict response parsing
# ----------------------------------------------------------------------------------------------------------------------

class _DuplicateJsonKey(ValueError):
    pass


def _reject_constant(value: str) -> None:
    raise ValueError(f"Non-finite JSON number {value} is not allowed.")


def _strict_object(pairs: List[tuple]) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateJsonKey(f"Duplicate JSON key {key!r}.")
        result[key] = value
    return result


def _strip_full_fence(text: str) -> str:
    cleaned = text.strip()
    if not cleaned.startswith("```"):
        return cleaned
    match = re.fullmatch(r"```[A-Za-z0-9_-]*\s*\n?(.*?)\n?```", cleaned, flags=re.DOTALL)
    return match.group(1).strip() if match else cleaned


def _diagnostics(raw: str) -> Dict[str, Any]:
    excerpt = raw.strip()
    if len(excerpt) > MAX_DIAGNOSTIC_EXCERPT:
        excerpt = excerpt[:MAX_DIAGNOSTIC_EXCERPT]
    return {
        "response_sha256": contracts.sha256_text(raw),
        "response_length": len(raw),
        "excerpt": excerpt,
    }


_ALLOWED_JSON_ESCAPES = {'"', "\\", "/", "n", "r", "t"}
_ALLOWED_STRING_CONTROLS = {"\n", "\r", "\t"}


def _response_encoding_error(text: str) -> str:
    in_string = False
    escaped = False
    for character in text:
        if not in_string:
            if character == '"':
                in_string = True
            continue
        if escaped:
            if character == "u":
                return (
                    "gratuitous \\uXXXX escape; write non-ASCII characters as raw UTF-8 and use "
                    "only standard escapes for quotes, backslashes and whitespace"
                )
            if character not in _ALLOWED_JSON_ESCAPES:
                return f"unsupported JSON escape \\{character}; only quotes, backslashes, newline, carriage return and tab are accepted"
            escaped = False
            continue
        if character == "\\":
            escaped = True
            continue
        if character == '"':
            in_string = False
            continue
        if character in _ALLOWED_STRING_CONTROLS:
            return "raw control characters must be escaped or omitted"
        if ord(character) < 0x20:
            return f"unsupported control character U+{ord(character):04X}; write supported text without it"
    return ""


def _parsed_string_encoding_error(value: Any) -> str:
    if isinstance(value, str):
        for character in value:
            if character in _ALLOWED_STRING_CONTROLS:
                continue
            category = unicodedata.category(character)
            if category in {"Cc", "Cs"}:
                return f"unsupported control or surrogate character U+{ord(character):04X}"
        return ""
    if isinstance(value, dict):
        for key, item in value.items():
            error = _parsed_string_encoding_error(key) or _parsed_string_encoding_error(item)
            if error:
                return error
    elif isinstance(value, list):
        for item in value:
            error = _parsed_string_encoding_error(item)
            if error:
                return error
    return ""


def parse_plan_response(text: Any, catalog: Dict[str, Any]) -> Dict[str, Any]:
    """Parse exactly one JSON object and validate it as an ``LLMSelection``.

    Code fences around the whole object are removed; prose outside the object, arrays/scalars,
    malformed JSON, duplicate keys, non-finite numbers, unknown keys, timestamp-like keys and every
    selection-shape violation are rejected whole. No repair, truncation, retry or reordering occurs.
    """
    raw = str(text or "")
    cleaned = _strip_full_fence(raw.lstrip("\ufeff"))
    if not cleaned:
        raise contracts.ScenePlanError("LLM_INVALID", "The planner response was empty.", **_diagnostics(raw))
    encoding_error = _response_encoding_error(cleaned)
    if encoding_error:
        raise contracts.ScenePlanError(
            "LLM_INVALID",
            f"The planner response violates the response encoding contract: {encoding_error}.",
            field="response_encoding",
            **_diagnostics(raw),
        )
    try:
        parsed = json.loads(
            cleaned,
            object_pairs_hook=_strict_object,
            parse_constant=_reject_constant,
        )
    except (json.JSONDecodeError, _DuplicateJsonKey, ValueError) as exc:
        raise contracts.ScenePlanError(
            "LLM_INVALID",
            f"The planner response is not one valid JSON object: {exc}",
            json_error=str(exc),
            **_diagnostics(raw),
        )
    if not isinstance(parsed, dict):
        raise contracts.ScenePlanError("LLM_INVALID", "The planner response must be one JSON object.", **_diagnostics(raw))
    parsed_encoding_error = _parsed_string_encoding_error(parsed)
    if parsed_encoding_error:
        raise contracts.ScenePlanError(
            "LLM_INVALID",
            f"The planner response violates the response encoding contract: {parsed_encoding_error}.",
            field="response_encoding",
            **_diagnostics(raw),
        )
    try:
        return compiler.validate_selection(parsed, catalog)
    except contracts.ScenePlanError as exc:
        details = dict(exc.details)
        details.update(_diagnostics(raw))
        raise contracts.ScenePlanError(exc.code, str(exc), **details) from exc


# ----------------------------------------------------------------------------------------------------------------------
# One preflighted runner request
# ----------------------------------------------------------------------------------------------------------------------

def _default_preflighted_runner(payload, prompt, required_output_tokens, **kwargs):
    """Lazy import so prompt/parse tests do not load the ComfyUI runner stack."""
    from ..llm.builder_runner import run_builder_text_llm_preflighted

    return run_builder_text_llm_preflighted(payload, prompt, required_output_tokens, **kwargs)


def _run_preflighted(payload, prompt, required_output_tokens, **kwargs):
    return _default_preflighted_runner(payload, prompt, required_output_tokens, **kwargs)


_SECRET_KEY_RE = re.compile(r"api.?key|token|password|secret|authorization|credential", re.IGNORECASE)


def _secret_values(value: Any) -> List[str]:
    values: List[str] = []
    if isinstance(value, dict):
        for key, item in value.items():
            if _SECRET_KEY_RE.search(str(key)) and isinstance(item, str) and item:
                values.append(item)
            elif isinstance(item, (dict, list)):
                values.extend(_secret_values(item))
    elif isinstance(value, list):
        for item in value:
            values.extend(_secret_values(item))
    return values


def _redact_message(text: Any, payload: Any) -> str:
    result = str(text or "")
    for secret in sorted(set(_secret_values(payload)), key=len, reverse=True):
        result = result.replace(secret, "[redacted]")
    result = re.sub(r"(?i)(Bearer\s+)[^\s,'\"<>]+", r"\1[redacted]", result)
    result = re.sub(
        r"(?i)((?:api[_-]?key|access[_-]?token|token|password|secret|authorization)"
        r"[\"']?\s*[:=]\s*[\"']?)[^\s,\"'&<>]+",
        r"\1[redacted]",
        result,
    )
    return re.sub(r"(https?://)[^/\s:@]+:[^/\s@]+@", r"\1[redacted]@", result)


def _safe_message(exc: BaseException, payload: Any) -> str:
    return _redact_message(str(exc), payload)[:2000]


def request_plan(
    payload: Dict[str, Any],
    prompt: Any,
    required_output_tokens: int,
    *,
    catalog: Dict[str, Any],
    temperature: float = 0.4,
    top_p: float = 0.95,
    json_schema: Any = None,
    label: str = PLANNER_LABEL,
) -> Dict[str, Any]:
    """Make exactly one preflighted planner request and strictly parse its response.

    ``required_output_tokens`` is the exact cut-ID JSON budget; the preflighted runner adds the
    own_server reasoning reserve before measuring and sending ``max_tokens``. A blocking preflight
    raises ``CONTEXT_OVERFLOW`` with the measured requirement/limit and makes no request. Provider
    errors surface as ``LLM_FAILED`` with credentials redacted. There is no automatic second
    request, repair or reduced-context retry.
    """
    instruction = prompt.get("instruction") if isinstance(prompt, dict) else str(prompt or "")
    try:
        text, info = _run_preflighted(
            payload,
            instruction,
            int(required_output_tokens),
            temperature=float(temperature),
            top_p=float(top_p),
            label=str(label),
            preserve_paragraphs=True,
            json_schema=json_schema,
        )
    except Exception as exc:
        if exc.__class__.__name__ == "BuilderContextOverflow":
            raise contracts.ScenePlanError(
                "CONTEXT_OVERFLOW",
                _safe_message(exc, payload),
                prompt_tokens=getattr(exc, "prompt_tokens", None),
                required_output_tokens=getattr(exc, "required_output_tokens", int(required_output_tokens)),
                context_limit=getattr(exc, "context_limit", None),
                output_limit=getattr(exc, "output_limit", None),
                response_json_tokens=getattr(exc, "response_json_tokens", None),
                reasoning_reserve_tokens=getattr(exc, "reasoning_reserve_tokens", 0),
                runner=getattr(exc, "runner_label", str(label)),
                measurement_method=getattr(exc, "measurement_method", ""),
            ) from exc
        if exc.__class__.__name__ == "OwnServerToolCallError":
            raise contracts.ScenePlanError(
                "LLM_INVALID",
                f"The planner tool call was invalid: {_safe_message(exc, payload)}",
                field="tool_call",
                runner=getattr(exc, "runner_label", str(label)),
            ) from exc
        raise contracts.ScenePlanError(
            "LLM_FAILED",
            _safe_message(exc, payload),
            runner=str(label),
        ) from exc
    selection = parse_plan_response(text, catalog)
    raw = str(text or "")
    return {
        "selection": selection,
        "response_sha256": contracts.sha256_text(raw),
        "response_length": len(raw),
        "response_excerpt": _diagnostics(raw)["excerpt"],
        "prompt_sha256": contracts.sha256_text(instruction),
        "measurement": info.get("measurement") if isinstance(info, dict) else None,
        "runner": info if isinstance(info, dict) else {},
    }
