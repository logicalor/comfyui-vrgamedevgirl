# Architecture: LLM SRT Scene Planner

**Status:** Phase 4 implemented (Epics 1–8); design unchanged, synthetic verification matrix in PRD §12.3.  
**Date:** 2026-12-08  
**Requirements baseline:** `docs/LLM_SRT_SCENE_PLANNER_PRD.md` (approved Phase 2 PRD)  
**Scope of this document:** module boundaries, logical contracts, deterministic algorithms, API/UI behavior, validation, storage, apply transaction, accessibility, performance, testing, rollout, and explicit PRD adjustments. Implementation status is recorded here and in PRD §12.3; no live LLM/browser/render verification is claimed.

---

## 1. Summary

The planner is a separate, additive subsystem inside Video Builder. It reads the approved Timing Stem snapshot, builds a deterministic catalog of legal cut positions, asks the already-selected Builder LLM Runner for ordered legal cut IDs only, then compiles a contiguous scene timeline with a deterministic compiler that owns every timestamp, fragment, word assignment, scene label, and `lyric_cue_map` value. The planner decides boundaries only; Story Builder owns story, theme, story beats, creative intent and rationale, and the planner neither requests nor stores that text. Generation is preview-only; apply is an explicit, hash-checked, two-phase transaction that replaces the base timeline and leaves the approved SRT, approved words, timing-stem sources, and main audio byte-identical.

The central design rule:

> The LLM chooses semantic cut IDs. The compiler chooses time. The server stores the plan. The browser never supplies an authoritative timestamp.

This design preserves every settled PRD scope item. Section 16 lists the small number of PRD statements that need adjustment because the current codebase does not contain the state the PRD assumes; none of those adjustments weakens a correctness gate.

---

## 2. Verified current-state findings

The following facts were read from the codebase before contracts were chosen. They drive the design.

### 2.1 Approval does not store words

- `builder/timing_stems.py::approve_timing` writes `approved_timing.srt` and `approved_timing.json` and stores an approval record in `project_audio/timing_stems/timing_stems.json` (`manifest["approval"]`).
- The approval record contains `default_stem_id`, `line_sources`, `cue_sources`, `srt_path`, `json_path`, `srt_hash`, `cue_count`, `reference_lyrics_hash`, `main_audio_duration_seconds`, `approved_at`, `conflicts`, and `warnings`.
- The approval record does **not** contain word timings, a per-cue word payload, or a word-payload hash.
- Words live per stem in `<stem_id>.words.json` and are read through `builder/timing_stems.py::_stored_words(stem)` from `timing["words_path"]`.
- Word writes (`save_timing_result`, `save_timing_lines`, `apply_refine_result`, `save_review`) mark an approval stale through `_mark_approval_stale`, but approval itself never captures the words it relied on.
- `approved_timing.json` is written but is not read by the application. It is not a usable source of truth.
- `_timing_revision` includes `manifest["updated"]`, which changes on any manifest save. It is suitable for an in-flight approval race check, but not as a stable approval identity.

**Consequence:** an approval-bound immutable word snapshot must be added at approval time, or the planner cannot satisfy FR-001/FR-011. The design adds one.

### 2.2 Word payload shape and cue mapping

- `_stored_words` returns a flat, time-sorted list `{start, end, text}` through `_payload_words`.
- Words are not associated with SRT cues by the payload. Cue boundaries and word boundaries are only compared by `word_boundary_conflicts`.
- `cues_from_payload` creates cues from segments and keeps flat words; `parse_srt_cues`/`format_srt_cues` are millisecond SRT.
- Cue times are rounded to 3 decimals in `parse_srt_cues`/`cues_from_payload`; audio duration is rounded to 4 decimals by `_probe_audio`.

**Consequence:** the planner must define one deterministic word-to-cue assignment rule and one canonical timebase. It must not infer authoritative word membership from text equality alone.

### 2.3 `lyric_cue_map` contract and consumers

The existing `lyric_cue_map` entry shape after `web/music_video_builder/timeline_state.mjs::ensureSegmentRuntimeFields` is:

```
{
  type: "vocal" | "instrumental",
  text: string,
  action_note: string,
  singer_id: string,
  singer_name: string,
  start: number | null,
  end: number | null,
  vocal_start: number | null,
  vocal_end: number | null
}
```

`start`, `end`, `vocal_start`, and `vocal_end` are **scene-relative seconds** (0 = scene start). Verified consumers:

| Consumer | Location | Reads | Timebase | Extra-key behavior |
|---|---|---|---|---|
| MiniMax shot/cut plan | `minimax/prompt_assembly.py::_scene_cut_plan_by_frequency` | `cue["start"]` | scene-relative | ignores unknown keys |
| MiniMax timed rows | `minimax/shot_prompt.py::timed_cue_rows` | `type`, `text`, `singer_*`, `start`, `vocal_start`, `vocal_end`, `action_note` | scene-relative | ignores unknown keys |
| MiniMax prompt text | `llm/video_prompt_generation.py` cue-map loop | `type`, `text`, `singer_*`, `start`, `end` | scene-relative | ignores unknown keys |
| Storyboard lyric contract | `storyboard/scene_prompts.py::_storyboard_timed_lyric_contract` | `type`, `text`, `singer_name`, `start`, `end` | scene-relative | ignores unknown keys |
| Storyboard persistence | `storyboard/persistence.py`, `storyboard/session_sync.py` | whole list | unchanged | deep-copies unknown keys |
| Storyboard JS normalize | `web/storyboard_builder/scenes.mjs::normalizeScene` | whole list | unchanged | spreads unknown keys |
| Builder session load/save | `web/music_video_builder/timeline_state.mjs::ensureSegmentRuntimeFields` | known keys only | unchanged | **rebuilds the object and drops unknown keys** |
| Builder prompt normalizer | `web/music_video_builder/lyric_cues.mjs::normalizeLyricCueMapForSegment` | known keys only | scene-relative | drops unknown keys; used for prompt payloads, not persistence |
| Speaker assignment rebuild | `web/music_video_builder/minimax_speaker_assignments.mjs` | known keys | scene-relative | writes a fresh map; provenance is intentionally lost on user edit |

**Consequence:** additive provenance placed inside `lyric_cue_map` must be preserved by `ensureSegmentRuntimeFields` or it disappears on the next session load/save. Provenance must never replace existing fields. Python consumers already tolerate extra keys.

### 2.4 Builder LLM Runner

- `llm/builder_runner.py::_run_builder_text_llm` is the single text-runner entry point. It supports `builtin`/GGUF, `lm_studio`, `own_server`, and `llm_api`.
- `agent_api/llm_runtime.py::llm_payload_from_session` and `prepare_llm_payload` resolve the user's selected runner, global keys, and (for LM Studio) the already-loaded model and context.
- `_estimate_prompt_tokens` is a character heuristic (`len // 3 + 1`).
- `_fit_output_to_context` silently lowers the output budget when prompt + output do not fit.
- `_run_own_server_chat` automatically retries with a smaller `max_tokens` when the server reports a context overflow.
- `_run_lm_studio_native_chat` also caps output through `_fit_output_to_context`.
- Builtin/GGUF measures exactly with `model.tokenize` after loading, then calls `_fit_output_to_context`.
- `llm/builder_runner.py::_run_llm_api_text` has no known context limit; provider errors are surfaced as text.

**Consequence:** reusing the runner is correct, but the planner needs a strict preflight mode that measures first, refuses to lower the output budget, and never retries on overflow. Existing behavior remains unchanged for all other callers.

### 2.5 Beats

- `POST /vrgdg/music_builder/analyze_audio` calls `_read_audio_peaks` and `_estimate_beats_from_audio`.
- `_estimate_beats_from_audio` uses librosa when available, falls back to an RMS peak detector, and never raises: failures become an empty/short beat list.
- The Builder saves `beat_markers`, `detected_tempo_bpm`, `audio_peaks`, and `audio_duration` in the session (`web/music_video_builder/session.mjs::currentSessionData`).
- The session does **not** save the main-audio hash that produced those beats. It therefore cannot prove that saved beats belong to the current audio file.

**Consequence:** the planner cannot safely reuse session beats merely because they exist. It reuses a planner-owned beat cache keyed by audio SHA-256 + probed duration, and otherwise calls the existing analysis function.

### 2.6 Timing Stems state and save revisions

- `POST /vrgdg/music_builder/timing_stems/state` returns stems, approval, and sources. It does not return words.
- `timing_stem_settings` is persisted in the session and normalized by `web/music_video_builder/timing_stems.mjs::normalizeTimingStemSettings`; unknown keys are carried through.
- Min/max/variance scene seconds are **not** persisted Builder settings. They are transient fields in the Transcribe Lyrics modal (`web/music_video_builder/lyric_transcription.mjs`, around the `minScene`/`maxScene`/`sceneVariance` inputs).
- Session saves use `builder_save_revision` (client counter) and `revision` (server counter) in `builder/project.py::_save_builder_session_unlocked`.
- A stale incoming snapshot is refused and the server returns `{stale: true, current_revision}`.
- `web/music_video_builder/session.mjs::saveSession` commits the session and writes the derived `builder_segments.srt` through `_segments_to_srt`.
- `web/music_video_builder/timing_stems.mjs::applyTimingWithSaveBoundary` already implements: apply in-memory, save session, write SRT, rollback session on failure, run derived files only after commit.

**Consequence:** the planner should reuse this save boundary for apply, but its own routes must revalidate the plan and source before returning segments, and again before the authoritative SRT commit.

### 2.7 Scene creation and SRT commit

- Server-side `builder/audio.py::_parse_srt_segments` creates exactly one scene per SRT block, forces `end >= start + 0.1`, truncates `label` to 80 characters, and sets `source: "srt"`.
- `apply_approved_timing` (`mode: "create"`) requires `len(segments) == len(cues)` and therefore encodes the old one-cue-one-scene assumption.
- `commit_approved_srt` also requires one scene per approved cue.
- Client-side `web/music_video_builder/timeline_state.mjs::normalizeImportedSrtSegments` maps each server segment through `ensureSegmentRuntimeFields` and preserves an existing `lyric_text`; it does not force one cue per scene.
- `web/music_video_builder/timeline_view.mjs::normalizeSegments` enforces a 0.1 s minimum and moves unlocked neighbours. It must not be used for planner apply.
- `web/music_video_builder/segments.mjs::newSegment` defines the full scene shape; `ensureSegmentRuntimeFields` fills defaults on load.

**Consequence:** the planner apply path must return compiled scene objects directly, bypass `_parse_srt_segments` for authority, and use `normalizeImportedSrtSegments` (not `normalizeSegments`) on the client. A new commit route must write the compiled scene SRT without the one-cue assertion.

### 2.8 Existing repair behaviour that must not leak into the planner

`builder/lyric_scenes.py` and `web/music_video_builder/lyric_transcription.mjs` contain sorting, gap-scene creation, clamping, equal-split, and merge rules (`enforce_scene_lengths`, `next_length_fix`, `normalizeTimestampedSceneDurations`, `enforceTimestampedSceneLengths`). The planner must not call any of them. They are explicitly excluded from the compiler.

---

## 3. Module boundaries

### 3.1 New modules

| Module | Responsibility |
|---|---|
| `builder/scene_plan_snapshot.py` | Pure contract code: canonical JSON, microsecond conversion, hashing, `ApprovedWordSnapshot` construction, `SourceSnapshot` assembly/validation. No ComfyUI, no aiohttp, no timing-stem imports. |
| `builder/scene_plan_compiler.py` | Pure deterministic catalog generation and compilation: legal cuts, selection validation, scene/fragment construction, `lyric_cue_map`, duration notices, invariant checks. No file I/O and no LLM. |
| `builder/scene_plan_store.py` | Project-side persistence: snapshot loading from `timing_stems`, audio identity/probe/hash cache, beat cache, plan index/revision, atomic plan writes, freshness checks, apply-token files. May import `builder.timing_stems` helpers. |
| `builder/scene_plan_llm.py` | Prompt construction, strict context preflight, one runner call through `llm/builder_runner.py`, strict response parsing, response hashing. No retries, no chunking, no repair. |
| `builder/scene_plan_routes.py` | aiohttp routes under `/vrgdg/music_builder/timing_stems/planner/...`; registered from `builder/routes.py::_ensure_music_builder_routes`. |
| `web/music_video_builder/scene_planner.mjs` | Pure UI state/format helpers and the planner panel renderer. Imports existing `controls.mjs` primitives; no new component library. |
| `tests/test_scene_plan_*.py`, `tests/scene_planner.cjs`, `tests/scene_planner_a11y.mjs` | Unit, contract, fake-runner, integration, JS pure, and accessibility tests. |

### 3.2 Existing modules edited

| File | Change |
|---|---|
| `builder/timing_stems.py` | In `approve_timing`, build and atomically write the approval-bound word snapshot; add `approval_revision`, `word_snapshot_path`, `word_snapshot_sha256`, `stem_sources` to the approval record. Add a public `load_planned_source(project_folder)` used by the planner. No change to legacy `apply_approved_timing`. |
| `builder/routes.py` | Call `register_scene_plan_routes(server_instance)` once. |
| `llm/builder_runner.py` | Add an additive `run_builder_text_llm_preflighted(...)` and `measure_builder_prompt(...)` path. Existing callers unchanged. |
| `web/music_video_builder/lyric_mapping.mjs` | Add **Option 3: Approved SRT (Timing Stems)** as the source card in Line Mapping Step 1, keep **Option 4: Import SRT file** separate, create one planner controller per modal, render the planner full-width below the option cards, and destroy it on close/backdrop. Delegate rendering to `scene_planner.mjs`. |
| `web/music_video_builder/builder.mjs` | Add planner apply callbacks using the existing `applyTimingWithSaveBoundary` pattern (or a planner-specific wrapper with the same ordering). |
| `web/music_video_builder/timeline_state.mjs` | Extend `ensureSegmentRuntimeFields` to preserve additive cue-map provenance keys and `scene_plan` scene metadata. |
| `web/music_video_builder/session.mjs` | Persist planner duration settings; expose the current `builder_save_revision` for apply requests. |
| `web/music_video_builder/comfy_api.mjs` | Export `getBuilderSessionSaveRevision()`. |
| `web/music_video_builder/lyric_transcription.mjs` | Prefill and save the shared min/target/variance values so the "existing Builder controls" become persisted. |

### 3.3 Dependency direction

```
scene_plan_routes
  -> scene_plan_llm -> llm.builder_runner
  -> scene_plan_store -> builder.timing_stems (read-only helpers), builder.project (session read)
  -> scene_plan_compiler (pure)
       -> scene_plan_snapshot (pure)

builder.timing_stems -> scene_plan_snapshot (snapshot construction only)
```

`scene_plan_snapshot` and `scene_plan_compiler` must remain importable without ComfyUI, aiohttp, torch, or network access, so the deterministic tests can run in a plain Python environment.

---

## 4. Canonical timebase, precision, and hashing

### 4.1 Canonical unit

All authoritative planner times are **integer microseconds (`*_us`)** since the start of the main audio.

- Parse SRT millisecond times exactly: `start_us = ms * 1000`.
- Convert word/beat seconds through a single helper using `Decimal(str(value)) * 1_000_000` and `ROUND_HALF_UP`.
- Store audio duration as `duration_us` from the existing probed duration (4 decimal places), converted once.
- Shared boundaries are assigned from one integer. Adjacent scenes use the identical integer for `scene[i].end_us` and `scene[i+1].start_us`; no independent float construction.
- Display seconds are derived, never authoritative: `seconds = us / 1_000_000`, formatted to 6 decimals for API/UI and 3 decimals (milliseconds) for SRT.
- No float may appear in a canonical hash payload.

Why microseconds and not milliseconds: FR-005 requires the last scene to end at the exact probed duration and permits non-integral audio durations. Milliseconds would force a 0–0.999 ms mismatch. Why not raw floats: binary float serialization is not stable enough for hash equality across processes and platforms.

**Precision caveat:** the project scene SRT format is millisecond text. The authoritative compiled plan and the scene objects use microseconds; the written SRT is a descriptive artifact at millisecond precision. This is called out in Section 16.

### 4.2 Canonical serialization

```
canonical_json(value) = json.dumps(
    value,
    sort_keys=True,
    separators=(",", ":"),
    ensure_ascii=False,
    allow_nan=False,
)
```

Hashes are `sha256(canonical_json(value).encode("utf-8")).hexdigest()`.

Every canonical object has a `schema_version`. Unknown future fields are not included in old hashes because each hash function explicitly selects its fields; adding a field requires a schema version bump.

### 4.3 Hash definitions

| Hash | Input |
|---|---|
| `approval_revision` | `schema_version`, `srt_hash`, `cue_count`, `default_stem_id`, canonical `line_sources`, `approved_at_ms`, ordered per-stem `{stem_id, audio_source_hash, words_file_sha256}`, `word_snapshot_sha256` |
| `word_snapshot_sha256` | Canonical snapshot file content excluding the hash field |
| `source_snapshot_hash` | Canonical `SourceSnapshot` (approval identity, audio content identity/duration, cues, words, validation flags) |
| `planning_input_hash` | `source_snapshot_hash`, settings (min/target/variance in µs), beat toggle, `beats_sha256`, `catalog_hash`, compiler version. **Hard inputs only.** |
| `context_hash` | Guidance SHA-256 + saved Timeline Notes SHA-256. Recorded for soft-drift display; not part of `planning_input_hash`. |
| `catalog_hash` | Canonical terminal + internal cuts, duration, settings, beat toggle |
| `selection_hash` | Canonical ordered `cut_ids` only |
| `compiled_output_hash` | Canonical scenes, fragments, cue maps, lyric text, notices, provenance, beat alignment, compiler version (no generation metadata) |
| `plan_hash` | `sha256("plan-v1|" + planning_input_hash + "|" + selection_hash + "|" + compiled_output_hash)` |

Why `context_hash` is separate: the PRD treats guidance and Timeline Notes changes as a visible mismatch that requires regeneration, but only the hard inputs listed in FR-011 disable apply. Putting guidance in `planning_input_hash` would make every guidance edit a hard-stale input by construction. The plan records the context hash and the panel compares it for a soft warning.

`plan_id`, `revision`, `created_at_ms`, runner name, used model, latency, raw response hash, and prompt hash are **generation metadata** and are excluded from `compiled_output_hash` and `plan_hash`. A recompile of identical input + selection produces the identical plan hash but a new plan ID/revision when stored.

### 4.4 Audio identity

- The active main audio path is resolved server-side from the Builder session (`builder/timing_stems.py::_active_audio_path` with no browser `audio_path` override).
- `audio.content_sha256` is the SHA-256 of the file bytes.
- `audio.duration_us` comes from `_probe_audio`.
- Hashing a large audio file on every panel refresh is wasteful. `scene_plan_store` keeps a small metadata cache keyed by `(realpath, size, mtime_ns, inode_when_available)`. If all metadata match, the cached hash is reused. Apply always re-hashes the file before mutation; a metadata-only spoof is therefore detected at the correctness gate.

---

## 5. Logical schemas

All schemas are logical contracts. Storage is JSON files on the project side; API responses may include derived display fields.

### 5.1 `ApprovedWordSnapshot` (new file)

Path: `<project>/project_audio/timing_stems/approved_words.json`.

```
{
  "schema_version": 1,
  "approval_srt_hash": "<sha256>",
  "created_at_ms": 1760000000000,
  "cues": [
    {
      "source_cue_id": "c0001",
      "index": 1,
      "start_us": 0,
      "end_us": 1234000,
      "text": "Exact approved lyric line",
      "stem_id": "lead-vocal",
      "words_status": "complete" | "none" | "ambiguous",
      "words_sha256": "<sha256 or null>",
      "text_agreement": true,
      "boundary_conflict": false,
      "words": [
        {
          "source_word_id": "c0001:w0001",
          "start_us": 120000,
          "end_us": 340000,
          "text": "Exact"
        }
      ]
    }
  ],
  "stem_word_files": [
    {
      "stem_id": "lead-vocal",
      "words_path_basename": "lead-vocal.words.json",
      "words_file_sha256": "<sha256>",
      "word_count": 0
    }
  ],
  "unassigned_word_count": 0
}
```

Construction rules (`approve_timing`):

1. For each cue index, take its `stem_id` from `line_sources`/default (`cue_sources` already records this).
2. From that stem's flat word list, assign each word to the cue whose half-open interval `[cue.start_us, cue.end_us)` contains the word midpoint; the last cue of a stem uses a closed end.
3. `source_word_id` is `<source_cue_id>:w<ordinal:04d>` in time order within the cue.
4. `boundary_conflict` is true when a word starts strictly before a cue start or ends strictly after a cue end (exact microseconds).
5. `text_agreement` compares the cue text and joined words after a documented normalization (lowercase, punctuation removed, whitespace collapsed). It never repairs text.
6. `words_status` is `"none"` when the cue has no words, `"ambiguous"` when a boundary conflict or text disagreement exists, otherwise `"complete"`.
7. `words_sha256` is over the cue's ordered word list.
8. `source_cue_id` is `c<index+1:04d>`. It is stable for one approval revision and source-cue index.
9. Approval records `word_snapshot_path`, `word_snapshot_sha256`, `approval_revision`, and `stem_sources`. Re-approval is required for projects approved before this change.

A cue with `words_status: "none"` can still be planned as a whole cue. `"ambiguous"` blocks only operations that require a word-level split.

### 5.2 `SourceSnapshot`

```
{
  "schema_version": 1,
  "approval": {
    "revision": "<approval_revision>",
    "approved_at_ms": 1760000000000,
    "srt_hash": "<sha256>",
    "cue_count": 42,
    "default_stem_id": "lead-vocal",
    "line_sources": {"0": "lead-vocal"},
    "stem_sources": [
      {
        "stem_id": "lead-vocal",
        "label": "Lead vocal",
        "role": "lead_vocal",
        "audio_source_hash": "<sha256>",
        "words_file_sha256": "<sha256>",
        "cue_ids": ["c0001"]
      }
    ],
    "word_snapshot_sha256": "<sha256>"
  },
  "audio": {
    "content_sha256": "<sha256>",
    "duration_us": 183450000,
    "sample_rate": 44100
  },
  "cues": [ /* same cue objects as ApprovedWordSnapshot, plus originating stem label */ ],
  "validation": {
    "cues_sorted": true,
    "cues_within_audio": true,
    "cues_non_overlapping": true,
    "word_payloads_consistent": true
  }
}
```

Only content identities participate in `source_snapshot_hash`: approval revision, cue IDs/text/times/stem IDs, word IDs/text/times, audio content hash, and duration. Display-only fields such as the audio path basename and stem labels are not hashed, so renaming a file or label does not make an otherwise unchanged plan stale.

Source validation before any LLM request:

- Approval exists and is not marked stale.
- Approval has a word snapshot with a matching hash; otherwise block with `APPROVAL_SNAPSHOT_MISSING` and ask for re-approval.
- Every stem named by the approval passes `_assert_stem_approvable` (timing exists, not stale, audio hash matches).
- Each named stem's current words file SHA-256 matches `stem_word_files[].words_file_sha256`; otherwise block with `WORDS_CHANGED` and ask for re-approval.
- Audio exists, is readable, has a positive probed duration, and its content hash is recorded.
- Cues are sorted by start, have positive duration, are within `[0, duration_us]`, and have **no positive overlap** (`next.start_us >= previous.end_us`). This is stricter than the legacy 1 ms overlap tolerance; see Section 16.
- Word payloads are internally consistent: ordered, positive duration, no duplicate `source_word_id`, and every recorded word is either assigned to a cue or counted as unassigned. A structurally inconsistent payload blocks planning.

Planning is blocked before an LLM request for any failure above, with the affected cue/word/stem/source hash named.

### 5.3 `LegalCut`

```
{
  "cut_id": "cut_000012345678",
  "time_us": 12345678,
  "kinds": ["cue_edge"] | ["gap"] | ["word_gap"] | ["beat", "gap"],
  "terminal": false,
  "provenance": {
    "cue_ids": ["c0001"],
    "edges": ["end"],
    "gap_id": null,
    "before_word_id": null,
    "after_word_id": null,
    "beat_indexes": [17]
  }
}
```

Terminal cuts are `{"cut_id":"cut_start","time_us":0,"kinds":["terminal_start"]}` and `{"cut_id":"cut_end","time_us":duration_us,"kinds":["terminal_end"]}`. They are never accepted in the LLM selection.

Cut IDs are deterministic and stable across beat-toggle changes: `cut_` plus the zero-padded 12-digit microsecond time. Candidates that land on the same microsecond are merged into one cut with merged `kinds` and provenance. Terminal IDs are fixed.

### 5.4 `LLMSelection`

```
{
  "cut_ids": ["cut_000012345678", "cut_000020000000"]
}
```

Invariants: exactly the key `cut_ids` (no `schema_version` in the LLM reply); every `cut_id` exists, is internal, unique, and strictly increasing in time. A `scenes` array, `intent`, `rationale`, narrative purpose or any substitute narrative field is rejected as `LLM_INVALID`. No timestamps, scene labels, lyric mappings, or rewritten lyrics are allowed anywhere in the payload; scene labels are compiler-generated (`Scene N`).

### 5.5 `CompiledPlan`

```
{
  "schema_version": 1,
  "plan_id": "plan_1760000000000_ab12cd34",
  "revision": 7,
  "compiler_version": "scene-plan-compiler/4",
  "generation": {
    "runner": "builtin",
    "used_model": "gemma.gguf",
    "created_at_ms": 1760000000000,
    "duration_ms": 48210,
    "prompt_sha256": "<sha256>",
    "response_sha256": "<sha256>",
    "use_beats": true,
    "beat_status": "used" | "cached" | "unavailable" | "disabled",
    "beat_warning": ""
  },
  "context": {
    "guidance": "Keep the chorus in one shot",
    "guidance_sha256": "<sha256>",
    "timeline_notes_sha256": "<sha256>",
    "context_hash": "<sha256>"
  },
  "source_snapshot": { /* Section 5.2 */ },
  "planning_input": {
    "settings": {"min_us": 1000000, "target_us": 8000000, "variance_us": 2000000, "hard_max_us": 10000000},
    "use_beats": true,
    "beats_sha256": "<sha256>",
    "catalog_hash": "<sha256>",
    "compiler_version": "scene-plan-compiler/4"
  },
  "hashes": {
    "source_snapshot_hash": "<sha256>",
    "planning_input_hash": "<sha256>",
    "selection_hash": "<sha256>",
    "compiled_output_hash": "<sha256>",
    "plan_hash": "<sha256>"
  },
  "selection": { /* Section 5.4 raw cut-ID selection */ },
  "compiled": {
    "duration_us": 183450000,
    "terminal_cuts": [ /* ... */ ],
    "boundaries": [ /* ordered internal cuts used, with kinds/provenance */ ],
    "scenes": [ /* Section 5.6 */ ],
    "warnings": [ /* plan-level deterministic warnings */ ]
  },
  "status": "fresh",
  "applied_at_ms": null,
  "applied_session_revision": null
}
```

### 5.6 `CompiledScene`

```
{
  "scene_id": "seg_p_ab12cd34_001",
  "ordinal": 1,
  "label": "Scene 1",
  "start_us": 0,
  "end_us": 10250000,
  "duration_us": 10250000,
  "start_cut_id": "cut_start",
  "end_cut_id": "cut_000010250000",
  "lyric_text": "First exact lyric line\nSecond exact lyric line",
  "notices": [
    {"code": "above_target", "message": "10.25s is above the 8.0s target but within the 10.0s hard maximum."}
  ],
  "beat_alignment": {"start": false, "end": true, "beat_ids": [17]},
  "source_fragments": [ /* Section 5.7 */ ],
  "lyric_cue_map": [ /* Section 5.8 */ ]
}
```

Every scene has positive duration and the neutral label `Scene N`. The first scene starts at 0; the last ends at `duration_us`; adjacent scenes share the identical integer boundary. A scene may have no source fragment at all: that is an intentional instrumental scene, marked `scene_kind: "instrumental"` with `lyric_text: "[instrumental]"`. Compiled scenes carry no `intent` or `rationale`; validation rejects those keys.

### 5.7 `SourceFragment`

```
{
  "fragment_id": "f_c0001_whole" | "f_c0001_p1",
  "source_cue_id": "c0001",
  "kind": "whole" | "fragment",
  "start_us": 0,
  "end_us": 1234000,
  "text": "Exact approved lyric line",
  "source_word_ids": ["c0001:w0001", "c0001:w0002"],
  "original_cue_start_us": 0,
  "original_cue_end_us": 1234000
}
```

A whole cue has `kind: "whole"`, `text` equal to the approved cue text, and all cue words. A fragment has `kind: "fragment"`, disjoint ordered word IDs, and text derived from those exact approved word texts. Fragments of one cue are ordered, disjoint, and exhaustive.

### 5.8 `CueMapEntry`

```
{
  "type": "vocal",
  "text": "Exact approved lyric line",
  "action_note": "",
  "singer_id": "",
  "singer_name": "",
  "start": 0.0,
  "end": 1.234,
  "vocal_start": 0.12,
  "vocal_end": 1.1,
  "source_cue_id": "c0001",
  "source_fragment_id": "f_c0001_whole",
  "source_word_ids": ["c0001:w0001", "c0001:w0002"],
  "words": [
    {"source_word_id": "c0001:w0001", "start": 0.12, "end": 0.34, "text": "Exact"}
  ]
}
```

`start`, `end`, `vocal_start`, `vocal_end`, and word times are **scene-relative seconds**. They are derived exactly as `absolute_us - scene.start_us`; no stretching, clipping to fill the scene, or gap erasure is allowed. `vocal_start`/`vocal_end` are the first/last word span when words exist, otherwise `null`. The additive provenance keys are preserved through session load/save by the `ensureSegmentRuntimeFields` change.

The compiler does not emit `instrumental` cue-map rows for absorbed gaps. A gap is represented by the absence of a vocal row; the scene interval still covers it. This prevents a gap from becoming a standalone interior scene or an extra shot.

### 5.9 Plan store

Path: `<project>/project_audio/timing_stems/scene_plans/`.

```
index.json
  {
    "schema_version": 1,
    "current_plan_id": "plan_...",
    "revision": 7,
    "plans": [
      {
        "plan_id": "plan_...",
        "revision": 7,
        "created_at_ms": 1760000000000,
        "plan_hash": "<sha256>",
        "source_snapshot_hash": "<sha256>",
        "planning_input_hash": "<sha256>",
        "status": "fresh" | "stale" | "applied",
        "applied_at_ms": null,
        "applied_session_revision": null
      }
    ]
  }

plans/<plan_id>.json      full CompiledPlan
apply_tokens/<nonce>.json {plan_id, plan_hash, base_save_revision, expires_at_ms, scene_fingerprint}
beats.json                {schema_version, audio_sha256, duration_us, beats_us, tempo_bpm, source, created_at_ms}
```

Writes are atomic (`_atomic_write_json`). The plan file is written first, then `index.json` (the commit marker). An orphan plan file with no index entry is ignored. Retention keeps the current plan plus the last 20 revisions; older non-applied plans and their tokens are deleted on the next successful write.

Plan storage is **server-side project files**, not session data. The session may carry a small display summary (`plan_id`, `plan_hash`, `revision`, scene count), but the server never trusts it for apply.

---

## 6. Legal-cut catalog generation

### 6.1 Inputs

Source snapshot (cues, words), settings, optional beats. Settings are read from the saved session (`timing_stem_settings.sceneLengthSettings`, new key; see Section 16) and normalized to `min_us`, `target_us`, `variance_us`, `hard_max_us = target_us + variance_us`.

### 6.2 Candidate kinds and exact rules

| Kind | Where it is generated | Rule |
|---|---|---|
| `terminal_start` | fixed | `0`. Excluded from LLM selection. |
| `terminal_end` | fixed | `duration_us`. Excluded from LLM selection. |
| `cue_edge` | every cue | Add `cue.start_us` and `cue.end_us` unless the time is 0/duration or lies strictly inside any recorded word from the snapshot. This enforces "no boundary intersects a recorded word" even at a cue edge. |
| interior `gap` | every gap between adjacent cues | Add a small deterministic anchor set strictly inside the gap: midpoint, `gap_start + min`, `gap_start + target`, `gap_end - target`, `gap_end - min`, plus every legal beat strictly inside the gap. |
| lead-in `gap` | `(0, first_cue.start)` | Add `first_cue.start - hard`, `first_cue.start - target`, `first_cue.start - min` (clamped above 0), the midpoint, plus legal beats. At most one selected cut may be used in the lead-in; two would make a lyric-free interior scene. |
| lead-out `gap` | `(last_cue.end, duration)` | Add `last_cue.end + hard`, `+ target`, `+ min` (clamped below duration), the midpoint, plus legal beats. At most one selected cut may be used in the lead-out. |
| `word_gap` | only a cue with `duration_us > hard_max_us` and `words_status == "complete"` | For each adjacent word pair inside the cue with `word[i].end_us < word[i+1].start_us`, add the gap midpoint. The cut must split the cue into two non-empty word subsets; never before the first word or after the last word. |
| `beat` | optional | A beat is a candidate only at an exact cue edge (merge into that candidate), strictly inside an interior/lead gap, or strictly inside an approved inter-word gap of an oversized cue. A beat strictly inside any recorded word is ignored. A beat inside a non-oversized cue but not in a word gap is ignored. |

Anchor positions are deduplicated by microsecond. A deduplicated position carries all contributing kinds and provenance. Candidate order is by `time_us`; terminal cuts are listed separately.

### 6.3 Determinism and legality

- The same `SourceSnapshot`, settings, and beat list produce the same ordered candidate list and the same IDs.
- Cuts through recorded words and zero-duration/sub-millisecond scenes are illegal. Scoring below 1000 µs is rejected with `SCENE_TOO_SHORT`. Lyric-free interior scenes are legal as intentional instrumental scenes; the compiler derives that status from the absence of lyric content, marks them instrumental, and keeps all boundaries contiguous.
- Non-beat candidates always exist for SRT legal choices; a missing beat never makes an SRT-only plan infeasible.
- A cue larger than the hard maximum with `words_status != "complete"` makes word-level splitting unavailable. The catalog builder performs a deterministic feasibility check: if the cue cannot be partitioned at legal word gaps into fragments each at most `hard_max_us`, planning fails **before** the LLM request with `UNSUPPORTED_SPLIT` and the cue ID/duration/word status. This is an explicit infeasibility, not a repair.
- Lead-in/out infeasibility that is not detectable cheaply is reported by the compiler with the constraining interval and boundary IDs.

### 6.4 Why these anchors

A single midpoint per gap is not sufficient. Example: cue A ends at 2 s, cue B starts at 11 s and ends at 20 s, hard maximum 10 s. A midpoint cut at 6.5 s gives a 13.5 s scene B and no valid plan. A cut at 10–11 s works. The anchor set includes `cue_B.start - hard` = 10 s and `cue_B.start - target`, so the window is representable. The set stays finite and small: at most five arithmetic anchors per gap plus beats.

---

## 7. LLM request contract

### 7.1 Runner reuse

The planner route never accepts model, provider, credentials, temperature, or token-limit fields. It loads the current Builder session and builds the runner payload exactly as the rest of the Builder does:

```
session = _load_builder_session(project)["session"]
payload = prepare_llm_payload(llm_payload_from_session(session))
```

This reuses the user's selected Builder LLM Runner, global keys, and LM Studio's loaded-model rule. No second model stack, credential store, or model picker is introduced.

### 7.2 Prompt content

One instruction string is sent. It contains, in this order:

1. Role and hard rules: choose only legal cut IDs and return only `{"cut_ids": [...]}`; never output timestamps, scenes, labels, intent, rationale or narrative purpose; use the fewest cuts that satisfy the hard maximum; prefer beat-aligned cuts only when legal; never rewrite lyrics; output strict JSON only. State that all creative direction is determined later in Story Builder.
2. Main audio duration, cue count, and duration settings with their meanings (`min` preferred, `target` target, `hard max = target + variance`).
3. Approved cues in order: `source_cue_id`, index, absolute start/end seconds, exact text.
4. Approval-bound words per cue: `source_word_id`, start/end seconds, text. Missing words are stated explicitly. Required context is never truncated.
5. The full legal-cut catalog: `cut_id`, compiler-owned time, kinds, and compact provenance (`cue`, `gap`, word pair, beat index).
6. Optional user guidance and saved Timeline Notes (`timeline_markers` labels/notes/times). No Story Builder story/theme/story-beat fields are read or injected.
7. The exact JSON response schema.

The prompt is built deterministically from the planning input and is hashed (`prompt_sha256`) for audit.

### 7.3 Response schema

```
{
  "type": "object",
  "additionalProperties": false,
  "required": ["cut_ids"],
  "properties": {
    "cut_ids": {
      "type": "array",
      "items": {"type": "string"}
    }
  }
}
```

The parser is strict:

- The cleaned response must be exactly one JSON object. Code fences may be removed by the existing plain-text cleaner; prose outside the object is rejected.
- An unknown top-level key is rejected, including a `scenes` array, `intent`, `rationale` or any narrative-purpose substitute.
- Any key matching `time|start|end|timestamp|seconds|duration` anywhere in the response is rejected as an authoritative timestamp field.
- `cut_ids` must be a list of strings.
- No sorting, deduplication or normalization of cut order is performed; no missing or overlong narrative text is filled in or truncated because none is accepted.
- A malformed or invalid response creates no plan revision and triggers no second request.

### 7.4 Strict context preflight

Add to `llm/builder_runner.py`:

```
class BuilderContextOverflow(ValueError):
    prompt_tokens: int
    required_output_tokens: int
    context_limit: int
    runner_label: str

def measure_builder_prompt(payload, instruction_text, required_output_tokens) -> dict
def run_builder_text_llm_preflighted(payload, instruction_text, required_output_tokens, **kwargs) -> tuple
```

Measurement:

| Runner | Prompt token measurement | Context limit |
|---|---|---|
| `builtin` / GGUF | exact `model.tokenize(...)` after loading with the same arguments | `model.n_ctx()` / `_gemma_local_context_limit` |
| `lm_studio` | `_estimate_prompt_tokens` (documented conservative measurement) | `prepare_llm_payload`'s clamped `lmstudio_context_limit` |
| `own_server` | `_estimate_prompt_tokens` | no declared limit; measurement recorded, provider overflow surfaced |
| `llm_api` | `_estimate_prompt_tokens` | no declared limit; provider overflow surfaced |

`required_output_tokens` is deterministic and assumes the **maximum possible cut count**, not the minimum feasible count: the exact serialized size of `{"cut_ids": [...]}` with that many deterministic cut IDs, divided by the conservative 2 characters/token rule. Only cut IDs and JSON structure are budgeted; no scene prose is reserved.

`max_valid_scenes` is the largest number of scenes that can satisfy the accountability invariant, not every catalog cut. Every cue contributes one scene; a cue that is larger than the hard maximum and has `words_status: "complete"` may contribute up to one scene per recorded word; a cue with `none`/`ambiguous` words contributes one. Add two possible edge scenes for a lead-in and a lead-out. Intentional lyric-free interior scenes are derived from the selected cut positions and need no narrative text, so they do not change the bound. A selection has at most `max_valid_scenes - 1` cut IDs.

The required budget is then checked against both the runner context window and the runner's configured output limit. It is never silently lowered to fit. If the required budget does not fit, preflight raises `BuilderContextOverflow` with the measured requirement and limit; no request is made.

If `prompt_tokens + required_output_tokens + _CONTEXT_TEMPLATE_MARGIN_TOKENS > context_limit`, raise `BuilderContextOverflow` with the exact measured requirement and limit. **No request is made.** The planner route converts this to `CONTEXT_OVERFLOW` with `prompt_tokens`, `required_output_tokens`, `context_limit`, and runner label.

For `builtin`/GGUF the model may be loaded once for measurement and reused for generation inside `run_builder_text_llm_preflighted`; it must not be silently unloaded/reloaded in a way that changes the measurement. For `own_server`, the strict path disables the existing context-overflow retry. For all runners, the output budget is passed exactly; `_fit_output_to_context` must not lower it. If the provider still reports overflow, it is surfaced as an error, never repaired.

No chunking, no reduced-context retry, no second LLM request.

---

## 8. Deterministic compilation algorithm

`scene_plan_compiler.compile_plan(snapshot, settings, beats, selection, compiler_version)`:

1. **Validate selection.** Check the exact key `cut_ids`, that it is a list of non-empty strings, that every ID exists in the catalog, and that no terminal IDs, duplicates or non-increasing `time_us` appear. Reject any `scenes` array, `intent`, `rationale` or narrative-purpose key, and reject the whole selection on any failure.
2. **Build boundaries.** `boundaries = [cut_start] + selected_cuts + [cut_end]`, each with its catalog metadata.
3. **Build scene shells.** For each adjacent pair, `start_us`, `end_us`, `duration_us = end_us - start_us`. Reject non-positive duration.
4. **Assign source.** For each cue in order, intersect its `[start_us, end_us]` with each scene. By construction a boundary is either at a cue edge or at an approved word gap inside an oversized cue, so intersections are whole cues or legal fragments.
5. **Create fragments.** A whole intersection gets `kind: "whole"`, exact cue text, all cue words. A partial intersection gets `kind: "fragment"`, the words whose midpoints lie inside the fragment, disjoint ordered word IDs, and text joined from those exact approved word texts. A fragment with no words is illegal.
6. **Accountability check.** Every cue has either one whole fragment or a set of disjoint fragments covering its word list; every word appears exactly once and in order.
7. **Instrumental scene check.** A scene with no fragments is an intentional instrumental scene, derived solely from the absence of lyric content. It must use `lyric_text: "[instrumental]"`, `scene_kind: "instrumental"`, an empty cue map and the instrumental notice, and it carries no planner-authored purpose. No `EMPTY_INTERIOR_SCENE` rejection exists.
8. **Word-cut check.** No scene boundary may lie strictly inside a recorded word. Candidate filtering should already prevent this; the compiler re-checks because the selection is untrusted.
9. **Duration checks.** `duration_us < min_us` adds `below_min` notice. `duration_us > target_us` and `<= hard_max_us` adds `above_target` notice. `duration_us > hard_max_us` rejects the whole plan with `HARD_MAX_EXCEEDED`, naming the scene, duration, hard max, and boundary IDs.
10. **Cue map.** For each fragment in scene order, emit a `CueMapEntry` with scene-relative `start`, `end`, `vocal_start`, `vocal_end`, word entries, and provenance. Use `absolute_us - scene.start_us` exactly. No stretching.
11. **Scene lyric text and label.** Assign the neutral label `Scene N` from the ordinal and reject any compiled scene that carries `intent` or `rationale`. Join fragment texts with `"\n"` in order; whole cues keep their exact approved text; a fragment-less scene uses `[instrumental]`.
12. **Beat alignment.** Record which boundary cuts came from beats (merged provenance) per scene.
13. **Canonicalize and hash.** Serialize scenes/fragments/cue maps/notices/provenance; compute `compiled_output_hash`; compute `plan_hash` from planning input + selection + compiled output.
14. **Validate invariants.** Run the Section 9 checks over the finished plan. Any failure rejects the revision.

The compiler is pure: no random values, no wall-clock time, no locale-dependent formatting, no sorting of user-approved lyrics, and no repair. Scene IDs are derived from `plan_id` + ordinal (`seg_p_<plan short>_<ordinal>`), so a recompile of the same stored plan yields the same IDs.

### 8.1 Alternative cut compilation

`compile_with_alternative(snapshot, settings, beats, selection, boundary_index, replacement_cut_id)`:

1. Validate `boundary_index` and the replacement ID.
2. Replace `selection.cut_ids[boundary_index]` only.
3. Re-run the full compiler from step 1.
4. If invalid, return the error and leave the stored plan untouched.
5. If valid and different, write a new plan revision, reset apply confirmation, and return the new plan.

This is zero LLM work. It re-validates the entire plan, not just the two adjacent scenes.

### 8.2 Alternative listing

For one boundary, the server enumerates catalog candidates whose time lies strictly between the previous and next selected cut times (plus lead/gap/word-gap legality). For each, it attempts a full recompile and returns `{cut_id, time, kinds, valid, reason}`. This is deterministic and bounded by the catalog size. Invalid alternatives carry the exact compiler reason (for example, "would create a 12.3 s scene above the 10.0 s hard maximum").

---

## 9. Validation invariants

Every preview, alternative revision, and applied plan runs all of these. A failure blocks the affected revision or apply; warnings never convert a hard failure into success.

| # | Invariant | Implementation |
|---|---|---|
| 1 | Source freshness | Recompute `SourceSnapshot` from current files; compare `source_snapshot_hash` and `approval_revision`; re-verify audio hash at apply. |
| 2 | Contiguous by construction | `scenes[0].start_us == 0`; `scenes[-1].end_us == duration_us`; `scenes[i].end_us == scenes[i+1].start_us`; every duration > 0. |
| 3 | Ordered legal cuts | Selection IDs exist, internal, unique, strictly increasing; each maps to the catalog's compiler-owned time. |
| 4 | Exact accountability | Cue/word partition check; disjoint exhaustive fragments; every word assigned once. |
| 5 | No unintended edits | Fragment text derives from approved cue/word text only; no boundary inside a word; no duplicate word IDs. |
| 6 | Intentional instrumental scenes | Every scene is contiguous; fragment-less scenes are marked instrumental with the `[instrumental]` body, no cue map and no fabricated lyrics, and contain no narrative fields. |
| 7 | Correct relative mapping | Recompute each cue-map entry and word time from absolute provenance and scene start; compare to emitted values. |
| 8 | Determinism | Recompile the canonical input; `compiled_output_hash` must match. Unit property test repeats 100 times. |
| 9 | Duration honesty | `below_min`/`above_target` notices present; `hard_max_us` enforced with rejection, never a silent overshoot. |
| 10 | Explicit apply gate | No preview/revision mutates base scenes; apply requires plan ID, plan hash, source/planning hashes, current session revision, and explicit confirmation. |

---

## 10. Freshness and stale-plan behavior

### 10.1 Hard-stale inputs (disable apply)

- Approved SRT hash, cue count, approval revision, or approval stale flag changes.
- Approval-bound word snapshot hash changes, or a named stem's current words file hash changes.
- Main audio identity/content hash or probed duration changes.
- Duration settings (`min`, `target`, `variance`) change.
- Beat toggle changes, or the planner beat cache for the current audio changes.
- The compiler version changes in a way that changes canonical output (a new compiler version marks older plans stale only if the recomputed hash differs).

On refresh, the server recomputes the current `source_snapshot_hash` and `planning_input_hash`. If either differs from the stored plan, the plan is marked `stale` and `apply` returns `PLAN_STALE` with the changed input names.

### 10.2 Soft-context drift (visible warning, apply remains allowed)

- The guidance text currently typed in the panel differs from the guidance recorded in the plan.
- Saved Timeline Notes changed after generation.

The server compares `context_hash` (guidance + saved Timeline Notes) and returns `soft_changes` when it differs. These do not alter scene timing correctness. The panel shows "Guidance or Timeline Notes changed since this plan was generated. Regenerate to use the new context." Apply remains allowed because FR-011's disable list does not include guidance/notes; the plan binding makes the mismatch visible. This is an explicit interpretation, listed in DECISIONS.

### 10.3 Source changes during planning

The snapshot is built before the request. After the response, the server re-reads and re-hashes the source under the per-project lock. If any hard input changed, it writes no plan and returns `SOURCE_CHANGED_DURING_PLANNING` with the changed input. The LLM response is discarded; no automatic retry.

---

## 11. API routes

All routes are `POST` JSON under `/vrgdg/music_builder/timing_stems/planner/`. Errors follow the existing `{ok:false, error, code, details}` shape with HTTP 400 for invalid input, 409 for stale/concurrent state, and 500 for unexpected failures. Secrets are never included; runner errors are redacted using the same key-field redaction pattern as `builder/routes.py::vrgdg_craft_scene_dialogue`.

| Route | Request | Response | LLM? |
|---|---|---|---|
| `state` | `{project_folder}` | approval summary, `snapshot_ready`, `snapshot_hash`, settings, beat status, current plan summary, freshness, `blocking_reason` | no |
| `plan` | `{project_folder, expected_save_revision, guidance, use_beats}` | full `CompiledPlan` view, warnings, beat status | exactly one after preflight, or zero |
| `alternatives` | `{project_folder, plan_id, boundary_index}` | ordered alternatives with `valid`/`reason` | no |
| `alternative` | `{project_folder, plan_id, boundary_index, cut_id}` | new `CompiledPlan` view | no |
| `apply_preview` | `{project_folder, plan_id, expected_save_revision}` | replacement counts/lists, warnings, confirmation requirements | no |
| `apply` | `{project_folder, plan_id, plan_hash, source_snapshot_hash, planning_input_hash, expected_save_revision, confirm:true, acknowledge_replace:true}` | compiled scene objects, `scene_count`, `apply_token`, replacement summary | no |
| `apply_commit` | `{project_folder, apply_token, expected_scene_count, expected_save_revision}` | `{ok, srt_path, scene_count, plan_id, applied_revision}` | no |

`state` never sends words to the browser. It may send counts, hashes, cue text, and word counts. The browser does not need the full word payload to render the two lanes; the compiled plan view carries per-scene fragments and words, which is sufficient.

### 11.1 Request rules

- `project_folder` is resolved and validated with the existing project-folder helpers; no path escapes.
- The planner reads duration settings and Timeline Notes from the saved session; `expected_save_revision` must match the saved session's `builder_save_revision` or the route returns `SESSION_NOT_SAVED` with "Save the project, then plan again." This guarantees the planning context is the saved context the PRD names. The UI waits for `whenBuilderSessionSavesIdle()` before sending a plan/apply request so an in-flight autosave cannot race the revision check.
- `audio_path` is not accepted from the browser for planner operations. The active main audio comes from the session.
- Guidance is included in full as sent; it is never truncated. There is no fixed character cap. If the complete prompt plus the required response budget exceeds the runner's measured context, preflight returns the normal `CONTEXT_OVERFLOW` with the measured requirement and limit. The user may shorten the guidance or adjust the existing runner settings and regenerate explicitly.

### 11.2 Concurrency guard

`scene_plan_store` keeps an in-process per-project planning guard. A second `plan` request while one is running returns `PLANNING_IN_PROGRESS` (409) and does not call the runner. The guard is released in `finally`. It does not survive a process restart; a stale guard after a crash cannot block because it is in memory only.

### 11.3 Response JSON encoding contract

The planner response is ordinary UTF-8 JSON. Non-ASCII characters are written directly; gratuitous `\uXXXX` escapes are rejected with `LLM_INVALID` (`field: "response_encoding"`). Standard JSON escapes for double quote, backslash, newline, carriage return and tab remain valid. Other control characters and surrogate escapes are rejected. Valid raw non-ASCII text is never rejected.

The response budget is the exact serialized size of the largest legal cut-ID list: deterministic 16-character cut IDs, `{"cut_ids": [...]}` structure, `ensure_ascii=False`, and the conservative 2 characters/token rule. Removing scene prose lowers the budget without lowering the maximum cut count.

### 7.5 Own-server reasoning headroom

`own_server` can front an Ergo-style reasoning model that spends completion tokens on hidden reasoning before emitting any JSON. Live evidence: a request with `max_tokens=700` returned `finish_reason="length"`, `completion_tokens=700`, `reasoning_tokens=700` and `content=null`. The cut-ID JSON budget was never the problem; the model had no headroom left to answer.

`llm/builder_runner.py` therefore defines `OWN_SERVER_REASONING_RESERVE_TOKENS = 32768`. `planner_runner_budget(payload, required_output_tokens)` returns:

- `response_json_tokens` — the exact cut-ID JSON budget above;
- `reasoning_reserve_tokens` — 32768 for `own_server`, 0 for every other runner;
- `required_output_tokens` — the sum, which preflight measures and which is sent as `max_tokens`.

The reserve is an upper bound, not required consumption; a model may use less. It does not change the cut-ID schema, prompt, parser or compiler. Preflight still requires the whole total to fit the configured output limit before any request, never lowers the budget, and still makes exactly one request with no overflow retry. The same three numbers are recorded in plan generation metadata and returned by the plan route.

### 7.6 Native tool calling for own_server

Ergo metadata reports `json_mode=false` and `native_tools=true`. Free-form JSON has repeatedly returned empty or malformed replies, and `response_format` is not available. The strict own_server planner request therefore uses a required function call instead:

```json
{
  "tools": [{
    "type": "function",
    "function": {
      "name": "select_scene_cuts",
      "description": "Return the ordered legal cut IDs that define the scene boundaries. ...",
      "parameters": { "type": "object", "additionalProperties": false, "required": ["cut_ids"], "properties": { "cut_ids": { "type": "array", "items": { "type": "string" } } } }
    }
  }],
  "tool_choice": {"type": "function", "function": {"name": "select_scene_cuts"}}
}
```

The `parameters` value is the existing cut-ID `RESPONSE_SCHEMA` unchanged. `response_format` is not sent on this path. The adapter accepts both `message.tool_calls[0].function` and legacy `message.function_call`, with arguments as a JSON string or an object. It returns the argument JSON to `parse_plan_response`, so cut-ID validation, duplicate/unordered/terminal rejection and the encoding contract are unchanged. `content` is never used as a fallback. A wrong tool name, missing arguments, multiple conflicting calls or malformed argument JSON raises a clear `OwnServerToolCallError`, which the planner surfaces as `LLM_INVALID` with `field: "tool_call"`. One request, no retry, no lowering.

Non-planner own_server requests and every other runner keep their existing text/`response_format` behaviour.

---

## 12. Apply transaction

### 12.1 Ordering

1. Client clicks **Apply current plan**.
2. Server `apply_preview` loads the stored plan, verifies hashes, recomputes current source/planning hashes, recompiles the stored selection, and loads the current session. It returns counts of existing base scenes, populated scene records, rendered videos, active MiniMax drafts, and overlay clips that would be replaced, detached, or cleared. It distinguishes timeline removal from files retained on disk.
3. Client shows the explicit confirmation and requirement checkboxes.
4. Client `apply` with plan ID/hash, current source/planning hashes, expected session revision, and confirmations.
5. Server re-locks the project, re-verifies all hashes, recompiles, and compares `compiled_output_hash` and `plan_hash`. It rejects missing confirmation, stale sources, hash mismatch, corrupt plan, or an unsafe active operation. It writes a short-lived apply token (`{plan_id, plan_hash, base_save_revision, expires_at_ms, scene_fingerprint}`) and returns the compiled scene objects. **No base-timeline mutation happens server-side in this step.**
6. Client snapshots its state, applies the compiled segments in memory (using `normalizeImportedSrtSegments`, not `normalizeSegments`), clears overlays for a replacement, pushes history, and renders.
7. Client saves the session with `saveSession({quiet:true, throwOnError:true, deferDerived:true})`. The existing save boundary checks the revision, refuses a stale snapshot, writes the derived scene SRT, and advances the client save revision.
8. On save failure/stale: client restores its snapshot, rolls the session back with another save, and reports failure. Nothing is reported as success.
9. Client calls `apply_commit` with the token, expected scene count, and the current `expected_save_revision` from `getBuilderSessionSaveRevision()`.
10. Server re-verifies the token (unexpired, same plan hash), verifies the current session's `builder_save_revision` is at least the client's `expected_save_revision` and greater than the token's `base_save_revision`, and verifies the saved session's scene fingerprint matches the compiled plan (scene count, IDs, exact starts/ends, cue-map hashes). A later autosave that changes unrelated session fields but leaves the applied base scenes identical still passes; a save that changes those scenes fails. The server then re-verifies source/planning hashes, recompiles, compares scene count, and writes the authoritative compiled scene SRT through `_save_project_srt`. It marks the plan `applied_at_ms`/`applied_session_revision`, deletes the token, and returns.
11. On commit failure: client restores the snapshot and rolls the session back; the error names the failed step. No false success.
12. On success: client updates `srt_path`, runs the existing derived note sync, and leaves the approved SRT, approved words, timing stems, and main audio untouched. No prompts are generated, no media is rendered, no new timing is approved, and no LLM request is made.

### 12.2 Why two phases

The base timeline lives in the browser's in-memory Builder state. The server cannot mutate that state directly without discarding unrelated unsaved edits. The existing `applyTimingWithSaveBoundary` already uses the browser save as the commit point for the session. The planner keeps that boundary and adds a server-side token + revalidation at the SRT commit, so a source change between the apply response and the commit is detected and rolled back. This is the strongest transaction the current architecture supports without a larger rewrite. The residual race is bounded and fails closed.

### 12.3 What apply writes

Scene objects written into the session:

```
{
  "id": "seg_p_ab12cd34_001",
  "start": 0.0,
  "end": 10.25,
  "label": "Scene 1",
  "notes": "",
  "lyric_text": "First exact lyric line\nSecond exact lyric line",
  "lyric_performance_mode": "cue_map",
  "lyric_shot_word_timing_enabled": false,
  "lyric_cue_map": [ /* Section 5.8 */ ],
  "source": "scene_plan",
  "scene_plan": {
    "schema_version": 1,
    "plan_id": "plan_...",
    "plan_revision": 7,
    "plan_hash": "<sha256>",
    "source_snapshot_hash": "<sha256>",
    "source_fragments": [ /* Section 5.7 */ ],
    "duration_notices": [ /* ... */ ],
    "beat_alignment": { /* ... */ }
  }
}
```

`ensureSegmentRuntimeFields` fills the remaining scene defaults. `lyric_performance_mode: "cue_map"` makes the existing MiniMax cut-plan and timed-row consumers use the map. `lyric_shot_word_timing_enabled` stays false so the planner does not silently opt a project into exact-word shot timing; a user can enable it later with existing controls. `singer_id`/`singer_name` are empty because the approved SRT has no singer assignment; existing speaker-assignment controls can fill them. Both choices are listed as decisions.

The authoritative project scene SRT is written by `apply_commit` from the plan, with one block per compiled scene. Because the scene SRT is a millisecond presentation format, the compiler rejects any compiled scene shorter than 1000 us with `SCENE_TOO_SHORT`; adjacent and terminal boundaries must remain contiguous. The block body is the scene's **exact aggregated lyric text** (whole approved cue text or legal fragment text), not the scene label. The timeline label is the neutral `Scene N` and `notes` is empty; no intent or rationale exists to store. For a lyric-free scene, the block body uses the project's existing `[instrumental]` marker so the SRT block is non-empty. It is a scene-timeline artifact, not the approved lyric SRT. The session save writes a provisional label-based scene SRT as part of the Builder's normal save. `apply_commit` replaces it with the authoritative lyric-body scene SRT. If the commit fails, the client restores the previous session and the rollback save restores the previous SRT.

The approved SRT remains at `project_audio/timing_stems/approved_timing.srt`.

---

## 13. UI state, transitions, and accessibility

### 13.1 Placement

Inside **Line Mapping → Step 1**, **Option 3: Approved SRT (Timing Stems)** is the source card, separate from **Option 4: Import SRT file**. The planner panel renders full-width below the option cards so scene/cue tables, provenance and boundary controls are not compressed into one third of the width. The controller is owned by the Line Mapping modal, created once per modal and destroyed on close; Timing Stems contains no planner UI.

```
Plan scenes with LLM
  Guidance (optional textarea)
  [x] Use musical beat markers
  Planning context: Min Xs · Target Ys · Hard max Zs (read-only; edit in Transcribe Lyrics)
  [Plan scenes with LLM]  [status/live region]

[Preview: two lanes]
  Scene lane (graphical) + Scene table (textual)
  Lyric-cue lane (read-only) + Cue table (textual)
  Boundary selects (legal alternatives)
  Warnings / stale badge / beat status

[Apply current plan]  (disabled unless fresh and confirmed)
```

The existing legacy Create/Realign Apply area remains below and is not removed.

### 13.2 States

| State | Entry | Actions | Exit |
|---|---|---|---|
| `blocked` | no approval, stale approval, missing snapshot, unknown audio/duration, unsupported split | none; the planner section remains visible and disabled with the reason shown | source fixed/re-approved |
| `ready` | fresh snapshot, no current plan | Plan | planning |
| `planning` | Plan/Regenerate | controls disabled; live status | plan_ready, error_keep_previous |
| `plan_ready` | valid compiled plan | review, alternatives, apply, regenerate | alternative_compiling, applying, plan_stale |
| `alternative_compiling` | boundary select | controls disabled for that boundary | plan_ready (new revision) or error_keep_previous |
| `plan_stale` | hard input changed | Regenerate; Apply disabled | planning |
| `error_keep_previous` | LLM invalid or compile invalid | previous valid plan remains visible; Regenerate; legal alternative edits | planning/alternative |
| `applying` | confirm apply | controls disabled; live status | applied or error_restored |
| `applied` | commit success | plan remains visible, marked applied; regenerate for a new plan | ready/planning |
| `beat_warning` | analysis failed/empty | non-blocking warning; plan continues SRT-only | plan_ready |

The UI must not report success before the server commit returns. It must show pending state with a live region and must not issue duplicate planning requests while one is active.

### 13.3 Two-lane rendering

- **Scene lane (graphical):** a horizontal track using the existing timeline visual language. Scene blocks show ordinal, duration and boundary handles. Boundary markers are buttons/selects. No pointer-only drag is required.
- **Scene table (textual):** columns `#`, `Start`, `End`, `Duration`, `Cue fragments`, `Notices`, `Beat alignment`. There are no Intent or Rationale columns. This is the equivalent textual representation and is always available (inside a native `<details open>` if space is tight).
- **Lyric-cue lane:** read-only list/table of approved cues with `source_cue_id`, index, exact text, original start/end, original gaps, words available, and beat markers. It is not editable.
- **Boundary alternatives:** a native `<select>` per interior boundary. Options show `cut_id`, time, kind, and beat marker. Invalid alternatives are `disabled` with the server reason appended to the option text and referenced by `aria-describedby`. Selecting a valid option sends `alternative` (no LLM).
- **Scene selection:** selecting a scene shows its ordered source fragments, word provenance, derived cue map, and notices in a detail region. Use `aria-controls`/`aria-expanded`; do not rely on hover.

### 13.4 Accessibility (WCAG 2.2 AA)

- All controls are native or existing Builder controls with visible focus.
- Keyboard order: Plan button → guidance → beat toggle → plan status → scene table/boundaries → apply confirmation. No keyboard trap.
- `role="status"` / `aria-live="polite"` for planning, compiling, beat fallback, and apply progress. `role="alert"` for errors.
- After a new plan, announce a concise summary and move focus to the "Plan preview" heading (`tabindex="-1"`); do not move focus on routine re-renders.
- Stale, warning, beat, selected, and invalid states include text labels, not color alone.
- Contrast target: normal text ≥ 4.5:1; large text and meaningful non-text markers ≥ 3:1. Use existing Builder theme tokens; verify with axe and a contrast audit.
- The textual table exposes the same boundaries, durations, provenance, notices, warnings, and actions as the graphical lane.
- Axe checks on four states: planner setup, populated two-lane review, error/stale state, apply confirmation. Zero serious or critical violations.

### 13.5 Performance

- `scene_planner.mjs` renders the planner section separately from the main panel body; routine panel renders must not rebuild the plan review or restart anything.
- Use a `DocumentFragment` for the table and cache formatted rows by `(plan_hash, selected_scene, boundary_index)`.
- Boundary alternatives are fetched on demand, not embedded for every boundary.
- Opening a boundary's alternative list must render from already-fetched data within the 100 ms review-feedback budget. Applying an alternative may take up to the 1 s deterministic recompile budget from NFR-002; the UI shows a pending state and does not block or duplicate the request.
- Plan payloads are bounded by the song; a 100-scene plan should render well under 100 ms on the supported host.
- Compiler and catalog are pure Python; no audio decode or LLM work occurs during alternatives or apply preview.

---

## 14. Error behavior

| Code | HTTP | When | Message content |
|---|---|---|---|
| `NO_APPROVAL` | 400 | no approval | "Approve a stem's timing first." |
| `APPROVAL_STALE` | 409 | approval stale | reason from `_mark_approval_stale` |
| `APPROVAL_SNAPSHOT_MISSING` | 409 | pre-upgrade approval | "Re-approve the timing to create the word snapshot." |
| `WORDS_CHANGED` | 409 | words file hash mismatch | stem + expected/actual short hashes |
| `AUDIO_MISSING` | 400 | no active main audio | path basename |
| `AUDIO_DURATION_UNKNOWN` | 400 | probe fails/≤0 | audio name |
| `SOURCE_CHANGED` | 409 | hash mismatch at plan/apply | changed input names |
| `SOURCE_CHANGED_DURING_PLANNING` | 409 | source changed during LLM call | changed input names |
| `CUE_OVERLAP` | 400 | positive overlap | cue indexes and times |
| `CUE_BEYOND_AUDIO` | 400 | cue end > duration | cue index/time/duration |
| `WORDS_INCONSISTENT` | 400 | malformed word payload | cue/word |
| `UNSUPPORTED_SPLIT` | 400 | oversized cue cannot split | cue, duration, word status |
| `CONTEXT_OVERFLOW` | 400 | preflight fails | prompt tokens, required output, limit, runner |
| `LLM_FAILED` | 400/502 | runner error | redacted error |
| `LLM_INVALID` | 400 | schema/selection invalid | failing field/index, no repair |
| `COMPILE_INVALID` | 400 | legal IDs but invalid plan | scene/cut/duration reason |
| `EMPTY_INTERIOR_SCENE` | 400 | legacy code retained for older clients; no longer emitted for intentional instrumental scenes | boundary IDs |
| `HARD_MAX_EXCEEDED` | 400 | scene > hard max | scene, duration, hard max, boundaries |
| `PLAN_NOT_FOUND` | 404 | unknown/corrupt plan | plan id |
| `PLAN_HASH_MISMATCH` | 409 | stored plan altered | plan id |
| `PLAN_STALE` | 409 | hard inputs changed | changed inputs |
| `SESSION_NOT_SAVED` | 409 | expected revision mismatch | saved vs expected |
| `PLANNING_IN_PROGRESS` | 409 | duplicate request | none |
| `APPLY_CONFIRMATION_REQUIRED` | 400 | missing confirm/ack | required acknowledgement names |
| `APPLY_TOKEN_INVALID` | 409 | missing/expired/mismatched token | plan id |
| `COMMIT_FAILED` | 500 | SRT write/count failure | stage and reason |

Logs and errors never contain API keys. Runner payload key fields are redacted the same way the existing dialogue route does.

---

## 15. Testing strategy

### 15.1 Deterministic compiler and contract tests

Fixtures are synthetic approved sources with fabricated selections; no real LLM or audio is needed.

- Lead-in, lead-out, inter-cue gaps, abutting cues, one-cue scenes, multi-cue scenes, full coverage.
- Shared-boundary exactness at millisecond cue edges, beat times, and non-integral duration.
- Below-min and above-target notices; exact hard-max boundary; overshoot rejection; infeasible plan rejection.
- Legal long-cue splits at word gaps; disjoint/exhaustive text and word subsets; missing/ambiguous word mappings; unsupported splits.
- Cue overlap (including 1 ms), out-of-audio cues, unknown duration, orphan/inconsistent words, mid-word candidates, zero-length/sub-millisecond scenes, and instrumental scenes, which are legal and carry no narrative fields.
- Unknown, duplicate, unordered, terminal, non-catalog, malformed, timestamp-bearing, and any supplied `scenes` array, `intent`, `rationale` or narrative-purpose response.
- Scene-relative cue/word conversion; stable provenance for whole and split cues.
- 100 repeated compilations deep-equal; catalog ID stability; hash stability across processes.

### 15.2 Beat tests

- Beats at cue edges, in inter-cue gaps, in lead-in/out, and in approved word gaps.
- Rejection of beats inside words or producing illegal durations/interior scenes.
- Non-beat fallback when no beat fits.
- Cache reuse only with matching audio SHA-256 + duration; analysis otherwise.
- Analysis exception/empty result warning followed by successful SRT-only planning.
- Toggle default-on and disabled input hashing.

### 15.3 Fake-runner contract tests

- Exactly one full-song request per preflight-passing explicit generation/regeneration; zero after a blocking preflight; zero for compilation/review/alternatives/apply.
- Required context presence and Story Builder story/theme/story-beat exclusion.
- Measured overflow makes zero runner calls and reports requirement/limit without truncation/chunking.
- Provider overflow and invalid responses do not cause automatic repair requests.
- Current Runner selection/credentials are reused; no new model controls appear.
- Strict mode disables the own-server context retry.

### 15.4 Apply and integration tests

- Generation/review leave source, session, project scene SRT, base scenes, media, overlays unchanged.
- Missing confirmation, stale SRT/words/audio/settings/beats, changed plan hash, corrupt plan, and concurrent session revision all block before mutation.
- Replacement warnings count affected scenes/content/overlays and reset after every plan revision.
- Successful apply persists compiled scenes and scene-relative maps, never the old one-cue mapping; approved SRT and main audio unchanged.
- A 3-cue-in-1-scene plan applies successfully (no one-cue assumption).
- Injected session or SRT-write failure verifies rollback and no false success.
- Existing Timing Stems, downstream cue-map, audio-analysis, and Builder LLM Runner regression suites pass 100%.

### 15.5 Consumer contract tests

- Python: `minimax.prompt_assembly.scene_cut_plan`, `minimax.shot_prompt.timed_cue_rows`, `storyboard.scene_prompts._storyboard_timed_lyric_contract`, `storyboard.persistence`.
- JS: `ensureSegmentRuntimeFields` round-trip preserves provenance; `normalizeLyricCueMapForSegment` still produces valid prompt rows; `normalizeScene` copies extras; session load/save round-trip.
- Fixture cue maps include `source_cue_id`, `source_fragment_id`, `source_word_ids`, `words`, and confirm consumers ignore or preserve them without changing output.

### 15.6 UI and accessibility tests

- Pure JS tests for state transitions, formatting, notices, stale labels, and alternative option models (`tests/scene_planner.cjs`).
- Playwright harness with a static page that imports `scene_planner.mjs` and renders each state; axe-core checks the four required states; keyboard-only flow; textual parity; focus/announcement assertions.
- Contrast/focus/status checks per NFR-004.

### 15.7 Performance tests

- `tests/test_scene_plan_performance.py` with the largest synthetic fixture that fits the configured test LLM context; 30 runs; p95 compile and alternative recompile ≤ 1 s excluding LLM/beat analysis.
- UI timing harness: two-lane update and boundary selection p95 ≤ 100 ms excluding audio decode/playback.

---

## 16. PRD requirements that need adjustment (no silent weakening)

These are not optional nice-to-haves. The current codebase lacks the state the PRD assumes, or the wording conflicts with an existing format.

| # | PRD statement | Verified current state | Required adjustment / design |
|---|---|---|---|
| 1 | "approval-bound per-cue word snapshot" | `approve_timing` stores cues and stem IDs, not words or word hashes. | Add `approved_words.json` and require re-approval for pre-upgrade approvals. This is an additive implementation of the requirement, not a weakening. Product must accept the one-time re-approval. |
| 2 | "existing Min scene seconds, Max scene seconds, Scene variance seconds values" | These are transient fields in the Transcribe Lyrics modal, not persisted Builder settings. | Persist them as `timing_stem_settings.sceneLengthSettings` (min/target/variance) and prefill the existing modal. The planner displays them read-only. PRD wording should say "the saved values from the existing Transcribe Lyrics controls." No new planner controls are added. |
| 3 | "reuses beats only if bound to the current main-audio identity/duration" | Session `beat_markers` have no audio hash. | Use a planner-owned beat cache keyed by audio SHA-256 + duration; re-analyze when absent. Session beats are not trusted as identity-bound. This satisfies the requirement without adding a new UI control. |
| 4 | "last scene ends at the exact probed main-audio duration" | SRT is millisecond text; audio probe is 4-decimal seconds. | The compiled plan and scene objects use microseconds and end exactly at `duration_us`. The written project scene SRT is a millisecond-precision descriptive artifact. State this explicitly; do not claim the SRT text is microsecond-exact. |
| 5 | "the server revalidates the stored plan ... before mutation" | Base-timeline mutation happens in the browser session save. | Revalidate at `apply` and again at `apply_commit`; use the existing save boundary and rollback. The PRD should accept the two-phase commit wording. The residual race fails closed. |
| 6 | "Any positive source-cue overlap is rejected" | `validate_cues` permits up to 1 ms overlap. | Planner source validation rejects any `next.start_us < previous.end_us`. Some currently approvable timings will be blocked; the user must fix/re-approve. This is stricter, not weaker. |
| 7 | "Extra provenance must not break downstream cue-map consumers" | `ensureSegmentRuntimeFields` rebuilds entries and drops unknown keys. | Extend that one persistence normalizer to preserve additive provenance. Prompt normalizers may continue to drop fields not needed for prompt text. Add consumer contract tests. |
| 8 | "One full-song request ... no chunking" | The existing runner can retry on own-server context overflow and silently lower output. | Add the strict preflight path and disable the overflow retry for the planner. Existing callers keep their behavior. |
| 9 | "stable source identity within the same approval revision" | `_timing_revision` includes mutable `manifest["updated"]`. | Use content-derived `approval_revision` (SRT hash, stem hashes, word snapshot hash, approval time). Do not use `manifest["updated"]` as plan identity. |
| 10 | "Scene SRT describes the compiled scene timeline" | Existing import assumes one block per cue and truncates labels to 80 chars. | Planner bypasses `_parse_srt_segments` for authority, returns compiled scene objects directly, and writes a scene SRT whose block body is the exact aggregated scene lyric text (with `[instrumental]` only for lyric-free edge scenes). The approved Timing Stem SRT is untouched. |

No PRD requirement was found to be technically infeasible. Items 1–3 require small additive schema changes; items 4–6 require precise wording; item 5 is the only transaction wording change.

### 16.1 Accepted readiness decisions (2026-12-08)

These decisions are accepted for readiness. They resolve the corresponding open questions and blockers in `docs/LLM_SRT_SCENE_PLANNER_STORIES.md`.

| Decision | Accepted behavior |
|---|---|
| Existing approvals | A one-time re-approval is required to create `approved_words.json`. Pre-upgrade approvals show a blocking explanation and cannot be planned until re-approved. |
| Source overlap | The planner rejects **any** positive cue overlap, including sub-millisecond overlap. It never clamps, sorts, or repairs. |
| Cue-map singers | Compiled cue-map rows keep `singer_id` / `singer_name` empty; downstream/existing speaker-assignment controls fill them later. |
| Exact-word shot timing | `lyric_shot_word_timing_enabled` stays `false`; the planner sets `lyric_performance_mode: "cue_map"` only. |
| Guidance size | No fixed 8,000-character cap. Full guidance is included in the prompt; measured context overflow returns the normal `CONTEXT_OVERFLOW` with requirement and limit. |
| Response budget | Preflight assumes the maximum possible valid scene count under the UTF-8 response encoding contract, not the minimum feasible count. The required budget is never silently lowered. |
| Plan retention | Keep the current plan plus the last 20 revisions. |
| Applied plan | The applied plan remains visible and is marked `applied`; it is not cleared automatically. |
| Scene SRT body | The project scene SRT block body is the exact aggregated scene lyric text. Timeline label is the neutral `Scene N` and `notes` is empty; no intent or rationale is stored. Lyric-free scenes use `[instrumental]` as a non-empty SRT placeholder. |
| Intentional instrumental scenes | A scene with no lyric content is allowed as an intentional instrumental scene. It is marked `scene_kind: "instrumental"`, uses `[instrumental]`, has an empty cue map, applies as no-lip-sync/no-singing without fabricating lyrics, and declares that creative direction is set later in Story Builder. |
| Stale approval | The planner section remains visible but disabled, with the stale reason; it is not hidden. |

---

## 17. Architecture decision records

### ADR-001: Approval-bound word snapshot is a separate sidecar file

**Status:** Proposed  
**Context:** Approval currently binds the SRT but not words. Embedding full words in the manifest would bloat every `timing_stems/state` response. `approved_timing.json` is not read.  
**Decision:** Write `timing_stems/approved_words.json` during `approve_timing`; store its SHA-256 and path in the approval record; include its hash in `approval_revision`.  
**Consequences:** One-time re-approval for existing projects; planner can prove exactly which words it used; apply can detect out-of-band word edits.  
**Alternatives:** Embed words in the manifest (rejected: response bloat); derive words at plan time (rejected: not approval-bound); use `approved_timing.json` (rejected: unread/untrusted).

### ADR-002: Integer microseconds and canonical JSON is the only authoritative timebase

**Status:** Proposed  
**Context:** Floats do not hash or compare stably; SRT is milliseconds; audio duration has 4 decimals; words/beats have sub-millisecond floats.  
**Decision:** Canonical times are integer microseconds; display seconds are derived; SRT is millisecond presentation. Canonical JSON is sorted, compact, UTF-8, floats forbidden.  
**Consequences:** Exact shared boundaries and stable hashes; SRT cannot express microseconds (documented).  
**Alternatives:** Milliseconds (rejected: last-scene duration mismatch); raw floats (rejected: hash instability).

### ADR-003: Catalog candidates are legal only at cue edges, anchors in gaps, approved word gaps, and legal beats

**Status:** Proposed  
**Context:** The LLM must choose semantic cuts without inventing timestamps, and a finite catalog must remain feasible under hard maxima.  
**Decision:** Cue edges (filtered against words), five arithmetic anchors per gap plus legal beats, word-gap midpoints only for oversized cues with complete words. Cut IDs are time-derived.  
**Consequences:** Finite, deterministic, beat-independent IDs; no hidden repair; infeasible oversized cues fail before the LLM.  
**Alternatives:** One midpoint per gap (rejected: infeasible windows); equal-time grid (rejected: cuts through words); LLM free timestamps (rejected by PRD).

### ADR-004: The deterministic compiler owns all time, fragments, words, and cue maps

**Status:** Proposed  
**Context:** LLM output is untrusted and non-deterministic.  
**Decision:** The compiler reconstructs everything from the snapshot + selection + catalog; rejects the whole selection on any violation; never sorts, dedups, clamps, fills, or splits equally.  
**Consequences:** Reproducible plans; strict invalid-response behavior; more compiler code and tests.  
**Alternatives:** LLM timestamps (rejected); post-hoc repair (rejected by PRD).

### ADR-005: Plans are server-side project files with an index and revision

**Status:** Proposed  
**Context:** Plans must survive UI refresh, be revalidated at apply, and not be trusted from the browser.  
**Decision:** Store plans under `project_audio/timing_stems/scene_plans/` with atomic writes, an index commit marker, and a monotonic revision. Session stores only a display summary.  
**Consequences:** Reliable apply and audit; small extra project files; retention policy required.  
**Alternatives:** Session-only storage (rejected: client-tamperable and large); memory-only (rejected: lost on restart).

### ADR-006: Reuse the Builder LLM Runner with a strict preflight wrapper

**Status:** Proposed  
**Context:** The runner already resolves the user's model, keys, and context. Its normal path can lower output or retry on overflow.  
**Decision:** Add `run_builder_text_llm_preflighted` / `measure_builder_prompt`; measure first, require the full response budget, make at most one request, and disable overflow retries.  
**Consequences:** No new model stack/credentials; explicit overflow errors; local GGUF measurement may load the model before generation.  
**Alternatives:** A second runner (rejected by PRD); reuse the normal path (rejected: silent truncation/retry).

### ADR-007: Apply uses the existing session save boundary plus a server token/commit

**Status:** Proposed  
**Context:** Base state is in the browser; the server cannot atomically mutate it without losing unsaved edits.  
**Decision:** `apply` returns compiled scenes + a token; the client saves the session; `apply_commit` revalidates and writes the scene SRT; failures restore the snapshot and roll back the session.  
**Consequences:** Strong fail-closed transaction; small residual race between session save and commit; honest error reporting.  
**Alternatives:** Server-side session rewrite (rejected: loses unsaved edits); browser-trusted apply (rejected by PRD).

### ADR-008: Additive provenance lives on the scene and in a preserved subset of cue-map fields

**Status:** Proposed  
**Context:** “Extra provenance must not break downstream cue-map consumers”; the Builder persistence normalizer drops unknown keys.  
**Decision:** Add `scene_plan` metadata and optional cue-map keys (`source_cue_id`, `source_fragment_id`, `source_word_ids`, `words`); extend `ensureSegmentRuntimeFields` to preserve them. Keep existing cue-map fields and scene-relative time semantics unchanged.  
**Consequences:** Downstream Python/JS consumers ignore extras; persistence round-trips provenance; prompt normalizers may still drop unused extras.  
**Alternatives:** Store provenance only on the scene (rejected: PRD's CueMapEntry requires source identity); change all consumers (rejected: unnecessary risk).

### ADR-009: Beat reuse is keyed by audio content hash, not session beat markers

**Status:** Proposed  
**Context:** Session beats have no audio identity.  
**Decision:** Planner-owned beat cache `{audio_sha256, duration_us, beats_us}`; reuse only on exact match; otherwise call `_estimate_beats_from_audio`; failures are non-blocking warnings.  
**Consequences:** Correct beat identity; one analysis when the cache is cold; no change to the existing analyze route.  
**Alternatives:** Trust session beats (rejected: identity unknown); always re-analyze (rejected: unnecessary latency).

### ADR-010: Duration settings are persisted in the existing timing-stem settings object

**Status:** Proposed  
**Context:** The PRD calls min/max/variance "existing Builder values", but they are modal-local today.  
**Decision:** Add `sceneLengthSettings: {minSeconds, targetSeconds, varianceSeconds}` to `timing_stem_settings`, prefill/save it in the existing Transcribe Lyrics modal, and display it read-only in the planner.  
**Consequences:** The planner has a stable server-side source of truth; settings changes mark plans stale; no duplicate planner controls.  
**Alternatives:** Read modal fields at plan time (rejected: not persisted); add planner controls (rejected by PRD).

### ADR-011: New subsystem modules, not more code in `timing_stems.py`

**Status:** Proposed  
**Context:** `builder/timing_stems.py` is ~5,055 lines and already owns approval/refinement/apply.  
**Decision:** Add the five `scene_plan_*` modules and a dedicated UI module; keep `timing_stems.py` responsible only for writing the approval snapshot and exposing read helpers.  
**Consequences:** Testable pure modules; clear dependency direction; one registration hook in `builder/routes.py`.  
**Alternatives:** Put everything in `timing_stems.py` (rejected: coupling and test cost).

### ADR-012: Intentional instrumental interior scenes are valid

**Status:** Accepted (2026-12-09 user scope correction)  
**Context:** The initial design treated every fragment-less interior scene as an invalid gap-only scene. User clarification: a lyric-free interior scene is an intentional creative scene, not a validation failure.  
**Decision:** Allow fragment-less scenes as intentional instrumental scenes, derived solely from the absence of lyric content. Mark them `scene_kind: "instrumental"`, `lyric_text: "[instrumental]"`, empty `lyric_cue_map`, instrumental notice that creative direction is set later in Story Builder, and no-singing/no-lip-sync apply fields. Keep all boundaries contiguous and never fabricate lyrics or alter cue/word timing. No `intent` or `rationale` is supplied or stored.  
**Consequences:** The old `EMPTY_INTERIOR_SCENE` rejection is not emitted for these scenes; legacy code remains mapped.  
**Alternatives:** Reject all interior lyric-free scenes (rejected: contradicts the user's intentional scene workflow).

---

## 18. Rollout

1. **Contract + snapshot foundation.** Add `scene_plan_snapshot`, approval snapshot writing, canonicalization/hashing tests. No UI and no LLM.
2. **Catalog + compiler.** Pure modules with exhaustive unit/property tests, including infeasibility and 100-run determinism.
3. **Plan store + freshness.** Beat cache, audio hash cache, plan index/revision, stale detection. No UI.
4. **Strict LLM adapter.** Prompt builder, preflight, fake-runner tests. Feature is still unreachable from the UI.
5. **Routes.** State/plan/alternatives/apply preview/apply/commit with integration tests. Still no UI.
6. **Two-lane UI + accessibility.** Panel integration, keyboard flow, textual parity, axe harness.
7. **Apply integration + consumer contracts.** Wire the existing save boundary, preserve provenance, run the full regression suites.
8. **Docs.** Update `docs/TIMING_STEMS.md` and `AGENT_GUIDE.md` with the new routes, snapshot, settings, and apply transaction.

Every stage must keep the existing Timing Stems, audio-analysis, LLM Runner, Storyboard, and session-save suites at 100%.

---

## 19. Risks and mitigations

| Risk | Mitigation |
|---|---|
| The LLM chooses legal but semantically weak cuts | Show neutral scene labels, boundaries and provenance; offer legal alternatives; correct creative direction in Story Builder, never through timing repair. |
| Full-song context exceeds the runner window | Measure before the request, fail with requirement/limit, never chunk/truncate. |
| Approved words are stale or edited out of band | Approval snapshot hash + per-stem word hash; block with re-approval. |
| A cue cannot be split safely | Block that split before the LLM with cue/word diagnostics; whole-cue planning remains available when the hard max permits. |
| Beat detection is inaccurate | Beats are optional candidates, filtered by legality, visibly identified, and always replaceable by non-beat cuts. |
| Source changes during planning/apply | Re-hash under the project lock; discard the response or block apply; apply token + commit revalidation. |
| Provenance breaks a downstream consumer | Additive keys only; extend the single persistence normalizer; consumer contract tests. |
| The browser displays a stale plan | Server-side freshness is the only apply authority; the browser summary is display-only. |
| Apply surprises the user | Exact replacement/detachment/clearing preview; confirmation reset on every plan revision; no automatic apply. |

---

## 20. Definition of done

- The PRD acceptance criteria pass with automated tests, including the invalid-input matrix and 100-run determinism.
- Every preview/alternative/apply passes all ten Section 9 invariants.
- Exactly one LLM request per explicit generation after preflight; zero in all other operations.
- Approved SRT, approved words, timing stems, and main audio are byte-identical before/after planning and apply.
- Existing consumer suites pass 100%; new cue-map fields are preserved on session round-trip.
- Axe reports zero serious/critical violations on the four required states; keyboard-only flow and textual parity pass.
- Performance gates pass on the supported host.
- The architecture and stories documents are approved, and the readiness checklist in `docs/LLM_SRT_SCENE_PLANNER_STORIES.md` is satisfied.
