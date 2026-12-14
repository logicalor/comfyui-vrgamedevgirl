# Stories: LLM SRT Scene Planner

**Status:** Phase 4 implemented (Epics 1–8); synthetic tests and release matrix recorded in PRD §12.3.  
**Date:** 2026-12-08  
**Requirements:** `docs/LLM_SRT_SCENE_PLANNER_PRD.md`  
**Architecture:** `docs/LLM_SRT_SCENE_PLANNER_ARCHITECTURE.md`  
**Rule (historical):** implementation started only after the readiness checklist in Section 6 was satisfied and the Section 7 blockers were resolved.

**Implementation status (2026-12-08):** Epics 1–8 are implemented. Epic 8.1 adds Python/Node consumer contract tests; 8.2 records the regression suites; 8.3 updates the usage docs; 8.4 records the release matrix in PRD §12.3. A disposable real-project browser E2E with a deterministic fake plan response passed review, one no-LLM alternative, explicit replacement/overlay acknowledgement, real backend apply, and source-byte checks (827 MiB peak in a 4 GiB zero-swap cgroup; cleanup complete). Real provider, full axe/contrast/keyboard audit and render/stitch remain outside this verification.

---

## 1. Delivery order

```
Epic 1  Source snapshot and approval binding
  1.1 -> 1.2 -> 1.3 -> 1.4
Epic 2  Deterministic catalog and compiler
  2.1 -> 2.2 -> 2.3 -> 2.4 -> 2.5 -> 2.6
Epic 3  Plan store, beats, freshness
  3.1 -> 3.2 -> 3.3 -> 3.4
Epic 4  LLM adapter
  4.1 -> 4.2 -> 4.3
Epic 5  Routes
  5.1 -> 5.2 -> 5.3 -> 5.4
Epic 6  Two-lane UI
  6.1 -> 6.2 -> 6.3 -> 6.4 -> 6.5 -> 6.6 -> 6.7
Epic 7  Apply integration
  7.1 -> 7.2 -> 7.3 -> 7.4 -> 7.5
Epic 8  Compatibility, regression, docs, release
  8.1 -> 8.2 -> 8.3 -> 8.4
```

Epics 2 and 3 can run in parallel after 1.4. Epic 6.1 can start once the plan view contract in 2.4 is frozen. Epic 7 depends on 3.1, 5.4, and 6.2.

---

## 2. Verification gates

| Gate | Meaning |
|---|---|
| `G1 Unit` | Pure Python or JS unit tests for the story's functions |
| `G2 Property` | Determinism/partition/coverage property tests, including 100 repeated compilations where applicable |
| `G3 Fake runner` | Call-count, preflight, no-retry, strict-parse tests with a fake runner; no real LLM |
| `G4 Integration` | Temporary project fixture; route/store/session behavior; no browser or real LLM |
| `G5 Consumer` | Downstream cue-map and scene consumers still pass with additive provenance |
| `G6 A11y` | Keyboard flow, axe (zero serious/critical), textual parity, contrast/focus/status |
| `G7 Perf` | p95 compile/alternative ≤ 1 s over 30 runs; UI review update ≤ 100 ms excluding audio |
| `G8 Regression` | Existing Timing Stems, audio-analysis, LLM Runner, Storyboard, and session suites at 100% |

Every story lists the gates it must pass. A story is not done until its gates are green and the changed behavior is documented.

---

## 3. Epics and stories

### Epic 1 — Source snapshot and approval binding

**Outcome:** Every approval carries an immutable, hash-verified per-cue word snapshot tied to the exact SRT, stems, and main audio.

#### Story 1.1 — Canonical time and hash primitives

**Depends:** none  
**Files:** `builder/scene_plan_snapshot.py` (new), `tests/test_scene_plan_contracts.py` (new)  
**Acceptance criteria:**
- `seconds_to_us` uses `Decimal(str(value)) * 1_000_000` with `ROUND_HALF_UP`; no float enters a canonical payload.
- `canonical_json` uses sorted keys, compact separators, UTF-8, `allow_nan=False`.
- `sha256_canonical` returns lowercase hex and is stable across process restarts.
- SRT millisecond parsing and `us_to_display_seconds` preserve 3- and 6-decimal representations as specified.
- Golden vectors cover 0, 1 ms, 1.234567 s, non-integral durations, and values that expose binary-float rounding.
- Module imports without ComfyUI, aiohttp, torch, or network.

**Gates:** `G1`

#### Story 1.2 — Build the approval-bound word snapshot (pure)

**Depends:** 1.1  
**Files:** `builder/scene_plan_snapshot.py`, `tests/test_scene_plan_snapshot.py` (new)  
**Acceptance criteria:**
- `build_approved_word_snapshot(cues, stem_words_by_id, srt_hash, created_at_ms)` implements the midpoint assignment rule and the boundary-conflict/text-agreement flags exactly as Architecture §5.1.
- `source_cue_id` is `c<index+1:04d>`; `source_word_id` is `<cue_id>:w<ordinal:04d>`.
- A cue with no words returns `words_status: "none"`; a cue with a boundary conflict or text disagreement returns `"ambiguous"`; otherwise `"complete"`.
- Words are assigned exactly once across cues of the same stem; unassigned words are counted, not silently dropped.
- Snapshot hash excludes the hash field itself and is stable.
- Tests cover abutting cue edges, a word crossing a cue edge, repeated lyric text, missing words, and a stem used by non-contiguous lines.

**Gates:** `G1`, `G2`

#### Story 1.3 — Write the snapshot atomically during approval

**Depends:** 1.2  
**Files:** `builder/timing_stems.py::approve_timing`, `tests/test_builder_timing_stems.py`, `tests/test_scene_plan_snapshot.py`  
**Acceptance criteria:**
- `approve_timing` writes `project_audio/timing_stems/approved_words.json` before committing the manifest.
- The approval record gains `approval_revision`, `word_snapshot_path`, `word_snapshot_sha256`, and `stem_sources` (stem id/label/role/audio hash/words file hash/cue ids).
- `approval_revision` is content-derived (no `manifest["updated"]`), and re-approval of identical data at a different time produces a new revision.
- Re-hashing every used stem's words file before commit rejects an approval whose words changed during the approval operation; nothing is written.
- A failed snapshot/SRT/manifest write restores the previous SRT, JSON, snapshot, and manifest bytes; the previous approval remains usable.
- Legacy approvals without a snapshot remain readable by the old apply path; the planner reports `APPROVAL_SNAPSHOT_MISSING` and asks for re-approval.
- The existing `timing_stems/state` response does not include full words; it may expose readiness and short hashes.

**Gates:** `G1`, `G4`, `G8`

#### Story 1.4 — Load and validate the planner source snapshot

**Depends:** 1.3  
**Files:** `builder/scene_plan_store.py` (new), `builder/timing_stems.py` (read helper), `tests/test_scene_plan_store.py` (new)  
**Acceptance criteria:**
- `load_planned_source(project_folder)` resolves the active main audio from the session only, probes duration, hashes the file, verifies approval freshness, verifies the snapshot hash, verifies every named stem's audio and words file hashes, and builds `SourceSnapshot`.
- It rejects any positive cue overlap (`next.start_us < previous.end_us`), cues outside `[0, duration_us]`, unknown/zero duration, unsorted cues, and structurally inconsistent word payloads.
- It emits the exact error codes from Architecture §14 with cue/word/stem/source-hash detail.
- It never mutates the approved SRT, words, stem files, or audio; tests compare before/after bytes.
- Audio hashing uses the metadata cache but re-hashes on any metadata change.

**Gates:** `G1`, `G4`

---

### Epic 2 — Deterministic catalog and compiler

**Outcome:** A legal-cut catalog and a compiler that can turn any valid selection into a fully validated, reproducible plan without an LLM.

#### Story 2.1 — Generate the legal-cut catalog

**Depends:** 1.4  
**Files:** `builder/scene_plan_compiler.py` (new), `tests/test_scene_plan_catalog.py` (new)  
**Acceptance criteria:**
- Terminal cuts `cut_start`/`cut_end` and internal time-derived cut IDs are produced exactly as Architecture §5.3/§6.
- Cue-edge candidates are omitted when the edge lies strictly inside a recorded word.
- Interior gaps get the five anchors plus legal beats; lead-in/out get their anchor set; oversized complete-word cues get inter-word gap midpoints only between non-empty word subsets.
- Beats are accepted only at cue edges, inside gaps, or inside approved word gaps; beats inside words are ignored.
- Same snapshot/settings/beats produce byte-identical ordered candidates and IDs; terminal IDs never enter the internal list.
- A fixture demonstrates that a single midpoint would be infeasible but the anchor set yields a valid plan.

**Gates:** `G1`, `G2`

#### Story 2.2 — Detect unsupported oversized cues before the LLM

**Depends:** 2.1  
**Files:** `builder/scene_plan_compiler.py`, `tests/test_scene_plan_catalog.py`  
**Acceptance criteria:**
- For every cue with `duration_us > hard_max_us`, a deterministic greedy feasibility check determines whether legal word-gap cuts can produce fragments each ≤ hard max.
- If not, `catalog` raises `UNSUPPORTED_SPLIT` with the cue ID, duration, `words_status`, and the constraining word gap/interval.
- Whole-cue planning remains available when no split is needed.
- Empty/ambiguous words never fall back to equal-time splitting, mid-word cuts, or dropped lyrics.

**Gates:** `G1`, `G2`

#### Story 2.3 — Strict selection validation

**Depends:** 2.1  
**Files:** `builder/scene_plan_compiler.py`, `tests/test_scene_plan_selection.py` (new)  
**Acceptance criteria:**
- The validator accepts only the exact response shape in Architecture §7.3.
- Unknown, duplicate, unordered, terminal, or non-catalog IDs reject the whole selection.
- A `scenes` array, intent, rationale, narrative purpose, unknown keys, non-string values and any timestamp-like key reject the whole selection.
- No sorting, deduplication, coercion, or default filling occurs.
- Error details name the failing index/field/ID.

**Gates:** `G1`

#### Story 2.4 — Compile scenes, fragments, cue maps, and notices

**Depends:** 2.3  
**Files:** `builder/scene_plan_compiler.py`, `tests/test_scene_plan_compiler.py` (new)  
**Acceptance criteria:**
- `compile_plan(snapshot, settings, beats, selection, compiler_version)` implements Architecture §8 steps 1–14.
- Boundaries are shared integers; first start = 0; last end = `duration_us`; all durations positive.
- Whole cues keep exact approved text and all words; fragments have disjoint ordered `source_word_ids` and word-derived text.
- Every interior scene has at least one whole cue or fragment; first/last may be lyric-free.
- Cue-map times and word times are scene-relative (`absolute_us - scene_start_us`) with no stretching/clipping; `vocal_start`/`vocal_end` come from word spans when words exist.
- Below-min and above-target notices are emitted; a scene above `hard_max_us` rejects the whole plan with `HARD_MAX_EXCEEDED`.
- Scene IDs are deterministic from `plan_id` + ordinal.
- The compiler performs no file I/O, no random generation, and no wall-clock reads.

**Gates:** `G1`, `G2`

#### Story 2.5 — Invariant validator, determinism, and performance

**Depends:** 2.4  
**Files:** `builder/scene_plan_compiler.py`, `tests/test_scene_plan_invariants.py` (new), `tests/test_scene_plan_performance.py` (new)  
**Acceptance criteria:**
- All ten invariants in Architecture §9 are individually tested with a failing fixture.
- 100 repeated compilations of the same canonical fixture are deeply identical and produce the same `compiled_output_hash`/`plan_hash`.
- A synthetic largest fixture that fits the test LLM context compiles in p95 ≤ 1 s over 30 runs.
- A 3-cue-in-1-scene fixture, an absorbed-gap fixture, a long-cue split fixture, and a lead-in/out fixture all validate.
- Mid-word, duplicate-word, and zero-duration/sub-millisecond fixtures reject with the specified codes. Intentional lyric-free interior scenes compile and validate as instrumental scenes with neutral labels and no narrative fields.

**Gates:** `G2`, `G7`

#### Story 2.6 — Alternative compilation and alternatives listing

**Depends:** 2.4  
**Files:** `builder/scene_plan_compiler.py`, `tests/test_scene_plan_alternatives.py` (new)  
**Acceptance criteria:**
- Replacing one boundary and recompiling the whole plan produces a new deterministic revision; no LLM is called.
- Invalid alternatives return `valid: false` with the exact compiler reason; the stored plan is untouched.
- Valid alternatives recompute every scene, fragment, cue map, notice, and hash.
- An alternative that creates a hard-max overshoot or mid-word cut is disabled with that reason. A legal intentional instrumental scene (no lyric content) is accepted and carries no narrative fields.
- Alternative listing is ordered by time and includes `cut_id`, time, kinds, validity, and reason.
- p95 alternative recompile ≤ 1 s over 30 runs.

**Gates:** `G1`, `G2`, `G7`

---

### Epic 3 — Plan store, beats, freshness

**Outcome:** Plans are safely persisted server-side, beats are identity-bound, and stale plans cannot be applied.

#### Story 3.1 — Project plan store with atomic index and revisions

**Depends:** 2.4  
**Files:** `builder/scene_plan_store.py`, `tests/test_scene_plan_store.py`  
**Acceptance criteria:**
- Plans are written under `project_audio/timing_stems/scene_plans/plans/<plan_id>.json`; `index.json` is the commit marker and is written last atomically.
- `revision` increments monotonically per project; every accepted generation/alternative gets a new plan ID/revision.
- Corrupt/missing plan files, mismatched plan hashes, and orphan plan files without an index entry are rejected safely.
- Retention keeps the current plan plus the last 20 non-current revisions and deletes associated expired tokens.
- No plan write touches the approved SRT, words, stems, session, scene SRT, prompts, media, or audio.
- Path containment is enforced for every read/write.

**Gates:** `G1`, `G4`

#### Story 3.2 — Beat cache and audio identity cache

**Depends:** 1.4  
**Files:** `builder/scene_plan_store.py`, `tests/test_scene_plan_beats.py` (new)  
**Acceptance criteria:**
- Beat cache stores `{audio_sha256, duration_us, beats_us, tempo_bpm, source, created_at_ms}`.
- Cache reuse requires exact audio hash + duration match; otherwise `_estimate_beats_from_audio` runs before the LLM call.
- Analysis exception or empty result returns a non-blocking `beat_status: "unavailable"`/warning and continues with SRT-only candidates.
- `use_beats: false` skips analysis and records the toggle in `planning_input_hash`.
- Existing analyze/import routes and session beat markers are unchanged.
- Tests cover cue-edge beats, gap beats, word-gap beats, beats inside words, empty beats, and analysis exceptions.

**Gates:** `G1`, `G4`, `G8`

#### Story 3.3 — Hard/soft freshness evaluator

**Depends:** 3.1, 3.2  
**Files:** `builder/scene_plan_store.py`, `tests/test_scene_plan_freshness.py` (new)  
**Acceptance criteria:**
- Hard-stale inputs: approval/SRT/words/audio/duration/settings/beats/toggle/compiler output.
- Soft drift: guidance text and saved Timeline Notes; returns a visible warning without disabling apply.
- `evaluate_freshness(plan)` returns `{status, hard_changes, soft_changes}` with field names and short hashes.
- A stored plan marked stale cannot pass `apply`; a soft drift still can.
- Every hard change has a test fixture.
- Re-hashing uses the metadata cache and re-hashes on metadata change.

**Gates:** `G1`, `G4`

#### Story 3.4 — Apply-token store

**Depends:** 3.1  
**Files:** `builder/scene_plan_store.py`, `tests/test_scene_plan_apply_token.py` (new)  
**Acceptance criteria:**
- `apply` writes `{plan_id, plan_hash, base_save_revision, expires_at_ms, scene_fingerprint}` to `apply_tokens/<nonce>.json` atomically.
- Tokens expire (5 minutes), are single-use, and are rejected on plan hash mismatch, a current `builder_save_revision` below the client's `expected_save_revision` or not greater than the token's `base_save_revision`, or a session scene fingerprint that does not match the compiled plan.
- `apply_commit` deletes the token only after a successful SRT write.
- No token is written unless all apply preconditions pass.
- Tests cover missing, expired, reused, and mismatched tokens.

**Gates:** `G1`, `G4`

---

### Epic 4 — LLM adapter

**Outcome:** Exactly one strict full-song request through the existing Builder Runner, with honest preflight and no repair.

#### Story 4.1 — Deterministic prompt builder

**Depends:** 1.4, 2.1  
**Files:** `builder/scene_plan_llm.py` (new), `tests/test_scene_plan_llm.py` (new)  
**Acceptance criteria:**
- The prompt includes cues, approval-bound words, audio identity/duration, full legal-cut catalog, settings, guidance, and saved Timeline Notes.
- It does not include Story Builder story/theme/story-beat fields, prompts, media, or credentials.
- Required SRT/word context is never truncated or omitted.
- The prompt is deterministic for identical input and hashed as `prompt_sha256`.
- Guidance is included in full; there is no fixed character cap. If the complete prompt plus the required response budget exceeds the measured context, the normal `CONTEXT_OVERFLOW` error reports the requirement and limit.
- Tests assert the absence of Story Builder fields and the presence of every required section.

**Gates:** `G1`, `G3`

#### Story 4.2 — Strict preflight in the Builder Runner

**Depends:** 4.1  
**Files:** `llm/builder_runner.py`, `tests/test_scene_plan_preflight.py` (new)  
**Acceptance criteria:**
- `measure_builder_prompt` returns prompt tokens, required output tokens, context limit, and measurement method.
- Required output budget assumes the maximum possible valid scene count (one scene per cue, one per recorded word for oversized complete-word cues, plus lead-in/out edge scenes), not the minimum feasible count.
- Builtin/GGUF uses exact tokenizer measurement; LM Studio/own_server/llm_api use the documented estimate and record the method.
- `run_builder_text_llm_preflighted` raises `BuilderContextOverflow` before any request when prompt + required output + margin exceeds the limit or the runner's configured output limit.
- It never lowers the output budget; it never retries on context overflow; own-server overflow retry is disabled on this path.
- Existing callers of `_run_builder_text_llm` are unchanged and pass their suites.
- Tests cover a fitting case, an overflow case with zero calls, an exact-boundary case, and a provider overflow without retry.

**Gates:** `G1`, `G3`, `G8`

#### Story 4.3 — One planner request and strict response parsing

**Depends:** 4.2, 2.3  
**Files:** `builder/scene_plan_llm.py`, `tests/test_scene_plan_llm.py`  
**Acceptance criteria:**
- `request_plan(payload, prompt, required_output_tokens)` calls the resolved Builder Runner exactly once after preflight passes.
- It uses `prepare_llm_payload(llm_payload_from_session(session))`; no model/key/provider field is accepted from the browser.
- A blocking preflight makes zero calls; compilation/review/alternatives/apply make zero calls.
- The parser accepts only the exact JSON object; code fences are stripped, prose outside the object, unknown keys, timestamp-like keys, malformed JSON, and invalid values reject the response.
- No automatic second request, repair, sorting, deduplication, or truncation occurs.
- Fake-runner tests assert call counts and exact error codes.

**Gates:** `G1`, `G3`

---

### Epic 5 — Routes

**Outcome:** The panel can drive state, plan, alternatives, and apply through server-revalidated routes.

#### Story 5.1 — Register routes and implement `planner/state`

**Depends:** 1.4, 3.1, 3.3  
**Files:** `builder/scene_plan_routes.py` (new), `builder/routes.py`, `tests/test_scene_plan_routes.py` (new)  
**Acceptance criteria:**
- `register_scene_plan_routes(server_instance)` is called once from `_ensure_music_builder_routes`.
- `planner/state` returns approval summary, snapshot readiness/hash, persisted settings, beat cache status, current plan summary, freshness, and `blocking_reason`.
- It performs no LLM request, no beat analysis, and no project mutation beyond reading caches.
- Errors use the Architecture §14 codes and never expose secrets.
- Missing approval/stale approval/missing snapshot/unknown audio states are covered.

**Gates:** `G1`, `G4`

#### Story 5.2 — Implement `planner/plan`

**Depends:** 5.1, 4.3, 3.2  
**Files:** `builder/scene_plan_routes.py`, `tests/test_scene_plan_routes.py`  
**Acceptance criteria:**
- Requires `expected_save_revision == saved builder_save_revision`; otherwise `SESSION_NOT_SAVED`.
- Reads settings and Timeline Notes from the saved session; does not accept browser `audio_path` or model fields.
- Builds snapshot/catalog, runs beat analysis/cache, runs strict preflight, makes at most one LLM call, strictly parses, compiles, validates, and stores the plan.
- Re-hashes the source after the response and discards the plan on any hard change.
- A duplicate concurrent request returns `PLANNING_IN_PROGRESS` without a second LLM call.
- Generation leaves base scenes, scene SRT, prompts, media, overlays, approved timing, words, stems, and audio unchanged.
- Response includes the full plan view, warnings, beat status, and hashes.

**Gates:** `G3`, `G4`, `G8`

#### Story 5.3 — Implement `planner/alternatives` and `planner/alternative`

**Depends:** 5.2, 2.6  
**Files:** `builder/scene_plan_routes.py`, `tests/test_scene_plan_alternatives.py`  
**Acceptance criteria:**
- `alternatives` returns ordered candidates for one boundary with `valid`/`reason`.
- `alternative` accepts only `boundary_index` + `cut_id`; it recompiles on the server and stores a new revision.
- It performs zero LLM calls and never trusts a browser timestamp.
- A failed alternative leaves the previous valid plan and apply confirmation state intact.
- Every accepted alternative resets apply confirmation.

**Gates:** `G1`, `G4`

#### Story 5.4 — Implement `planner/apply_preview` and `planner/apply`

**Depends:** 5.2, 3.3, 3.4  
**Files:** `builder/scene_plan_routes.py`, `builder/timing_stems.py` (reuse warning helpers), `tests/test_scene_plan_apply.py` (new)  
**Acceptance criteria:**
- `apply_preview` loads the stored plan, verifies hashes, recompiles, loads the current session, and returns exact counts/lists for existing base scenes, populated records, rendered videos, active drafts, and overlays; it distinguishes timeline removal from files retained on disk.
- `apply` requires plan ID/hash, current source/planning hashes, expected session revision, `confirm: true`, and `acknowledge_replace: true` when scenes exist.
- It re-verifies all hashes, recompiles, compares `compiled_output_hash`/`plan_hash`, and rejects on mismatch/stale/corrupt/unsafe-state.
- It returns compiled scene objects and an apply token; it does not mutate base scenes or the project SRT.
- Browser-supplied timestamps are ignored even if present in the payload.
- Tests cover missing confirmation, stale sources, hash mismatch, corrupt plan, concurrent revision, and successful response.

**Gates:** `G1`, `G4`

---

### Epic 6 — Two-lane UI

**Outcome:** A reviewable, accessible planning panel that never applies implicitly.

#### Story 6.1 — Planner pure state/format helpers

**Depends:** 2.4 contract freeze  
**Files:** `web/music_video_builder/scene_planner.mjs` (new), `tests/scene_planner.cjs` (new)  
**Acceptance criteria:**
- Pure helpers cover state transitions (`blocked`, `ready`, `planning`, `plan_ready`, `alternative_compiling`, `plan_stale`, `error_keep_previous`, `applying`, `applied`), notices, stale labels, beat status, boundary-option models, and textual row formatting.
- Formatting uses scene-relative cue times exactly as received; it does not convert or clamp.
- Tests run with `node --test` and do not require a DOM.

**Gates:** `G1`

#### Story 6.2 — Setup section and planning action

**Depends:** 6.1, 5.1, 5.2  
**Files:** `web/music_video_builder/lyric_mapping.mjs`, `scene_planner.mjs`  
**Acceptance criteria:**
- **Option 3: Approved SRT (Timing Stems)** is the source card in Line Mapping Step 1; the planner panel renders full-width below the option cards and shows guidance, `Use musical beat markers` (default on), read-only min/target/hard-max context, and the Plan button. Ordinary **Option 4: Import SRT file** remains separate.
- The context values come from the saved shared settings; no duplicate editors are added.
- Planning is disabled with a clear reason when blocked; a stale approval keeps the planner section visible and disabled with the stale explanation, rather than hiding it. Duplicate submissions are prevented; status is announced.
- A successful plan renders the two lanes; a failed response keeps the previous valid plan and shows the error.
- Legacy Apply controls remain unchanged below.

**Gates:** `G1`, `G4`, `G6`

#### Story 6.3 — Two-lane review with textual parity

**Depends:** 6.2  
**Files:** `scene_planner.mjs`, `lyric_mapping.mjs`  
**Acceptance criteria:**
- Lyric-cue lane shows cue IDs/indices, exact text, original start/end, gaps, words available, and beat markers; read-only.
- Scene lane shows ordered contiguous scenes 0..duration, shared boundaries, durations, cut IDs, neutral `Scene N` labels, beat alignment, lyric text, fragments, and notices. No Intent or Rationale column or field exists.
- Selecting a scene shows source fragments, word provenance, derived cue map, and notices.
- A textual table exposes the same boundaries, durations, provenance, notices, warnings, and actions.
- Above-hard-max scenes never appear because the plan is rejected; below-min/above-target notices are shown honestly.
- Stale/beat-fallback/error states are labelled with text, not color alone.

**Gates:** `G1`, `G6`

#### Story 6.4 — Boundary alternatives (no LLM)

**Depends:** 6.3, 5.3  
**Files:** `scene_planner.mjs`, `lyric_mapping.mjs`  
**Acceptance criteria:**
- Selecting a boundary opens a native select/listbox of legal cut IDs with times and kinds; the list renders from already-fetched data within the 100 ms review-feedback budget.
- Invalid alternatives are disabled with the server reason and accessible description.
- Choosing a valid alternative shows a pending state while the server recompiles (up to the 1 s deterministic budget), creates a new plan revision, resets confirmation, and updates both lanes.
- A failed alternative leaves the previous preview intact and announces the error.
- No free-form timestamp editor exists anywhere in the flow.

**Gates:** `G1`, `G4`, `G6`

#### Story 6.5 — Regeneration, stale, error, and applied states

**Depends:** 6.3  
**Files:** `scene_planner.mjs`, `lyric_mapping.mjs`  
**Acceptance criteria:**
- Regenerate makes exactly one new full-song request (server-enforced) and creates a replacement preview only.
- Hard-stale inputs label the plan and disable Apply; soft guidance/notes drift shows a warning but keeps Apply available.
- A rejected response does not destroy an earlier valid preview.
- Applied state is shown only after `apply_commit` succeeds; the applied plan remains visible with an `applied` status rather than being cleared. A failed save/commit restores the previous UI state and reports failure.
- No state auto-applies scenes, generates prompts, or renders.

**Gates:** `G1`, `G4`, `G6`

#### Story 6.6 — Accessibility verification

**Depends:** 6.3, 6.4, 6.5  
**Files:** `tests/scene_planner_a11y.mjs` (new), `flow_automation/package.json` (test-only axe dependency if needed)  
**Acceptance criteria:**
- Keyboard-only flow completes planning, review, boundary selection, regeneration, confirmation, and apply.
- Visible focus; logical order; no keyboard trap.
- `role="status"` announces planning/compile/apply/beat fallback; `role="alert"` announces errors.
- Focus moves to the preview heading after a new plan and not on routine re-renders.
- Axe reports zero serious/critical violations on setup, populated review, error/stale, and apply confirmation.
- Contrast: normal text ≥ 4.5:1; large text/meaningful non-text ≥ 3:1.
- Textual table parity is asserted.

**Gates:** `G6`

#### Story 6.7 — Persist shared duration settings

**Depends:** 6.2  
**Files:** `web/music_video_builder/timing_stems.mjs`, `web/music_video_builder/session.mjs`, `web/music_video_builder/lyric_transcription.mjs`, `tests/timing_stems.cjs`, `tests/test_builder_timing_stems.py`  
**Acceptance criteria:**
- `timing_stem_settings.sceneLengthSettings = {minSeconds, targetSeconds, varianceSeconds}` is normalized with defaults `1.0/8.0/2.0`, persists through session save/load, and preserves unknown keys.
- The Transcribe Lyrics modal prefills from these values and writes them back on run.
- The planner displays them read-only.
- No planner-specific duplicate fields exist.
- A settings change makes stored plans hard-stale.

**Gates:** `G1`, `G4`, `G8`

---

### Epic 7 — Apply integration

**Outcome:** A fresh plan replaces the base timeline through the existing save boundary, with no one-cue assumption and no false success.

#### Story 7.1 — Return compiled scene objects and preserve provenance

**Depends:** 2.4, 5.4  
**Files:** `builder/scene_plan_routes.py`, `web/music_video_builder/timeline_state.mjs`, `web/music_video_builder/lyric_cues.mjs` (if needed), `tests/timing_stems.cjs`  
**Acceptance criteria:**
- Compiled scene objects include `id`, `start`, `end`, `label`, `notes`, `lyric_text`, `lyric_performance_mode: "cue_map"`, `lyric_cue_map`, `source: "scene_plan"`, and `scene_plan` metadata.
- Cue-map `singer_id` / `singer_name` remain empty for downstream assignment; `lyric_shot_word_timing_enabled` remains `false`.
- Cue-map entries preserve `source_cue_id`, `source_fragment_id`, `source_word_ids`, and `words` through `ensureSegmentRuntimeFields` session load/save.
- No existing cue-map field value changes meaning; all times remain scene-relative.
- A 3-cue-in-1-scene plan produces one scene object with three cue-map rows.
- `normalizeSegments` (the 0.1 s neighbor-moving editor) is not used for apply.

**Gates:** `G1`, `G5`

#### Story 7.2 — Client apply boundary wiring

**Depends:** 7.1, 5.4  
**Files:** `web/music_video_builder/builder.mjs`, `web/music_video_builder/lyric_mapping.mjs`, `web/music_video_builder/comfy_api.mjs`  
**Acceptance criteria:**
- Apply snapshots state, applies segments, clears overlays for replacement, pushes history, saves the session, commits the SRT, and runs derived files only after commit.
- `getBuilderSessionSaveRevision()` is exported and sent as `expected_save_revision`.
- A stale/failed session save restores the snapshot and never reports success.
- A failed commit restores the snapshot and rolls the session back.
- No prompt generation or render starts during apply.

**Gates:** `G4`, `G8`

#### Story 7.3 — Commit the compiled scene SRT

**Depends:** 7.2, 3.4  
**Files:** `builder/scene_plan_routes.py`, `builder/scene_plan_store.py`, `tests/test_scene_plan_apply.py`  
**Acceptance criteria:**
- `apply_commit` validates the token, the client's `expected_save_revision` against the saved session, the session scene fingerprint against the compiled plan, and the source/planning hashes. It recompiles and checks the expected scene count.
- It writes one SRT block per compiled scene through `_save_project_srt`; the block body is the exact aggregated scene lyric text or `[instrumental]`. Scene labels are neutral `Scene N` and scene notes are empty; no intent or rationale is stored. A lyric-free block uses `[instrumental]` as a non-empty SRT placeholder.
- It does not call `_parse_srt_segments` for authority and does not assert one scene per cue.
- The approved Timing Stem SRT and main audio remain byte-identical.
- Missing/expired token, source change, and count mismatch block before the SRT write.
- A successful commit marks the plan applied and returns the SRT path/count.

**Gates:** `G4`, `G8`

#### Story 7.4 — Replacement warnings and confirmation reset

**Depends:** 5.4, 7.2  
**Files:** `builder/scene_plan_routes.py`, `scene_planner.mjs`, `tests/test_scene_plan_apply.py`  
**Acceptance criteria:**
- Preview counts existing base scenes, populated records (prompt/media/custom audio/reference fields), rendered videos, active MiniMax drafts, and overlay clips.
- It states what is removed from the timeline and what files remain on disk.
- Confirmation is required for replacement; every plan revision resets it.
- Counts come from the server's saved session, not browser-supplied timestamps.
- Tests compare counts against fixture sessions.

**Gates:** `G1`, `G4`, `G6`

#### Story 7.5 — Apply integration and failure injection

**Depends:** 7.3, 7.4  
**Files:** `tests/test_scene_plan_apply.py`, `tests/timing_stems.cjs`  
**Acceptance criteria:**
- Successful apply persists compiled scenes, cue maps, lyric text, provenance, and scene SRT; never the old one-cue mapping.
- Generation/review leave every protected artifact unchanged.
- Missing confirmation, stale SRT/words/audio/settings/beats, changed plan hash, corrupt plan, and concurrent session revision all block before mutation.
- Injected session-save failure and SRT-write failure restore the previous UI/session state and report failure.
- Existing Timing Stems, downstream cue-map, audio-analysis, and LLM Runner suites pass 100%.

**Gates:** `G4`, `G5`, `G8`

---

### Epic 8 — Compatibility, regression, docs, release

#### Story 8.1 — Cue-map and scene consumer contracts

**Depends:** 7.1  
**Files:** `tests/test_scene_plan_consumers.py` (new), `tests/scene_planner_consumers.cjs` (new)  
**Acceptance criteria:**
- Fixtures with additive cue-map fields produce unchanged output for `minimax.prompt_assembly.scene_cut_plan`, `minimax.shot_prompt.timed_cue_rows`, `storyboard.scene_prompts._storyboard_timed_lyric_contract`, and `llm.video_prompt_generation` cue text.
- Storyboard persistence/session sync and `normalizeScene` round-trip extras.
- `normalizeLyricCueMapForSegment` still produces valid prompt rows and may drop unused words/provenance.
- A user speaker-assignment rebuild may replace provenance; the scene-level `scene_plan` remains intact.

**Gates:** `G5`

#### Story 8.2 — Full regression suite

**Depends:** 8.1, 7.5  
**Files:** existing suites  
**Acceptance criteria:**
- `tests/test_builder_timing_stems.py`, timing-stem JS tests, audio-analysis tests, Builder LLM Runner tests, Storyboard tests, and session-save tests pass at 100%.
- No existing route, payload default, or legacy Create/Realign behavior changes except the additive planner entry point and the shared settings persistence.
- No new console errors in the existing test harnesses.

**Gates:** `G8`

#### Story 8.3 — Documentation

**Depends:** 8.2  
**Files:** `docs/TIMING_STEMS.md`, `AGENT_GUIDE.md`, `docs/LLM_SRT_SCENE_PLANNER_ARCHITECTURE.md` (final), `docs/LLM_SRT_SCENE_PLANNER_STORIES.md` (this file)  
**Acceptance criteria:**
- Documents describe the approval word snapshot, plan store, routes, two-phase apply, duration settings, beat cache, stale/soft-drift rules, and the SRT precision caveat.
- `AGENT_GUIDE.md` route list and Line Mapping/planner section are updated; Timing Stems documentation no longer claims to host the planner.
- No claim exceeds what the tests verify.

**Gates:** `G8`

#### Story 8.4 — Release verification matrix

**Depends:** 8.3  
**Files:** `docs/LLM_SRT_SCENE_PLANNER_PRD.md` verification section (update status only)  
**Acceptance criteria:**
- The invalid-input matrix, determinism matrix, apply mutation matrix, consumer matrix, accessibility matrix, and performance matrix are all executed and recorded.
- All release-blocking metrics are 100%/0 as specified in PRD §9.
- Remaining open questions in Section 8 are either resolved or explicitly accepted.

**Gates:** all

---

## 4. Requirements traceability

| PRD requirement | Stories |
|---|---|
| FR-001 immutable source snapshot | 1.1–1.4 |
| FR-002 deterministic legal-cut catalog | 2.1–2.2 |
| FR-003 one full-song LLM request | 4.1–4.3, 5.2 |
| FR-004 strict validation, no repair | 2.3, 4.3 |
| FR-005 contiguous coverage and duration honesty | 2.4–2.5 |
| FR-006 exact cue/word accountability and splitting | 1.2, 2.2, 2.4–2.5 |
| FR-007 provenance, scene-relative mapping, determinism | 2.4–2.5, 7.1 |
| FR-008 optional beats with fallback | 3.2 |
| FR-009 preview-only generation and two-lane review | 5.2, 6.2–6.3 |
| FR-010 alternatives and regeneration | 2.6, 5.3, 6.4–6.5 |
| FR-011 revision scope and stale enforcement | 3.3, 5.1, 6.5 |
| FR-012 explicit transactional apply | 3.4, 5.4, 7.2–7.5 |
| NFR-001 reliability/atomicity | 1.3, 3.1, 3.4, 7.5 |
| NFR-002 performance | 2.5, 2.6, 6.3, 6.6 |
| NFR-003 privacy/security | 4.1–4.3, 5.2 |
| NFR-004 accessibility | 6.6 |
| NFR-005 compatibility/regression | 8.1–8.2 |

---

## 5. Test fixtures to prepare before Epic 2

1. `basic_song`: 4 cues, small gaps, lead-in/out, 20 words; one obvious 2-cue grouping.
2. `multi_cue`: 6 cues where 3 cues fit in one scene.
3. `long_cue_split`: one 24 s cue with complete words and legal gaps; hard max 10 s.
4. `long_cue_no_words`: same but no word payload; must block split.
5. `ambiguous_words`: one word crosses a cue edge; whole-cue planning allowed, split blocked.
6. `hard_max`: a 9.5 s scene allowed with notice; a 10.1 s scene rejected (target 8, variance 2).
7. `lead_in_out`: 15 s lead-in, 12 s lead-out, cues in the middle.
8. `overlap_1ms`: two cues overlapping by 1 ms; must reject.
9. `beats_at_edges`: beats at cue edges, in gaps, in word gaps, inside words.
10. `invalid_responses`: unknown/duplicate/unordered/terminal IDs, timestamp fields, and any supplied `scenes` array, intent, rationale or narrative purpose.
11. `consumer_fixture`: a scene with additive cue-map provenance and a matching expected prompt/contract output.
12. `apply_session`: a project session with populated scenes, videos, drafts, overlays, and custom audio for warning-count tests.

All fixtures are synthetic; no real LLM, audio decode, render, or browser is required for G1–G5.

---

## 6. Readiness checklist

Readiness decisions are complete as of 2026-12-08. Engineering setup items that remain are implementation tasks, not open product decisions.

- [x] PRD `docs/LLM_SRT_SCENE_PLANNER_PRD.md` is approved and unchanged.
- [x] Architecture readiness review is complete; accepted decisions are recorded in Architecture §16.1 and Stories §7–§8.
- [x] No ADR decision remains open for readiness; ADR status is an implementation-record status, not a blocker.
- [x] The one-time re-approval requirement for existing projects (approval word snapshot) is accepted.
- [x] Persisting min/target/variance in `timing_stem_settings` is accepted.
- [x] The two-phase apply wording (revalidate at apply and commit) is accepted.
- [x] The SRT millisecond-precision caveat is accepted: the plan is microsecond-exact; the written scene SRT is descriptive.
- [x] Strict rejection of any positive cue overlap (including sub-millisecond overlap) is accepted.
- [x] Extending `ensureSegmentRuntimeFields` to preserve additive cue-map provenance is accepted.
- [x] The planner-owned beat cache (audio hash + duration) is accepted instead of trusting session beat markers.
- [x] Compiled cue-map singers stay empty; `lyric_shot_word_timing_enabled` stays false.
- [x] Guidance has no fixed character cap; full guidance is measured by preflight.
- [x] Response budget assumes the maximum possible cut count and budgets only cut IDs plus JSON overhead.
- [x] Plan retention is 20 revisions; the applied plan remains visible with `applied` status.
- [x] Scene SRT block body is the exact aggregated lyric text; scene labels are neutral and no intent/rationale exists.
- [x] A stale approval keeps the planner visible and disabled with an explanation.
- [x] No blocker in Section 7 is unresolved; no open question remains in Section 8.
- [ ] Test-only axe/Playwright harness is available or is the first task of Story 6.6 (engineering setup).
- [ ] Fixtures in Section 5 exist or are the first task of Epic 2 (engineering setup).
- [x] Implementation has not started before this checklist is complete.

---

## 7. Blockers and resolution

All readiness blockers are resolved. No open product decision remains.

| ID | Blocker | Resolution |
|---|---|---|
| B1 | Approval word snapshot requires re-approval of pre-upgrade projects | **Resolved — user confirmed.** One-time re-approval is required; stale/unmigrated approvals block planning with an explanation. |
| B2 | Duration settings must become persisted shared values | **Resolved by architecture.** Persist `timing_stem_settings.sceneLengthSettings` and show it read-only in the planner; no duplicate controls. |
| B3 | Two-phase apply wording | **Resolved by architecture.** Revalidate at `apply` and `apply_commit`, use the existing save boundary, and fail closed with rollback. |
| B4 | Strict positive-overlap rejection | **Resolved — user confirmed.** Reject any positive overlap, including sub-millisecond overlap. |
| B5 | Cue-map provenance preservation scope | **Resolved by architecture.** Preserve additive provenance in the persistence normalizer only; prompt normalizers may drop fields they do not need. |

---

## 8. Open questions — resolved

All open questions are resolved as accepted readiness decisions (2026-12-08).

| # | Question | Resolution |
|---|---|---|
| 1 | Singer assignment in compiled cue map | **Resolved.** Cue-map `singer_id`/`singer_name` stay empty; downstream/existing speaker-assignment controls fill them. |
| 2 | `lyric_shot_word_timing_enabled` | **Resolved.** Stay `false`; the planner sets `lyric_performance_mode: "cue_map"` only. |
| 3 | Guidance size | **Resolved.** No fixed 8,000-character cap. Full guidance goes to the prompt; measured context overflow returns the normal `CONTEXT_OVERFLOW`. |
| 4 | Response budget policy | **Resolved.** Budget only cut IDs and JSON structure for the maximum possible cut count, not the minimum feasible count; never silently lower the budget. |
| 5 | Plan retention | **Resolved.** Keep the current plan plus the last 20 revisions. |
| 6 | Applied plan visibility | **Resolved.** Keep the applied plan visible with `applied` status. |
| 7 | Scene SRT block body | **Resolved.** Use the exact aggregated scene lyric text; labels are neutral `Scene N` and notes are empty. Lyric-free blocks use `[instrumental]` as a non-empty placeholder. |
| 8 | Planner visibility when approval is stale | **Resolved.** Keep the planner section visible and disabled with the stale explanation; do not hide it. |

No open question remains before Epic 6.

---

## 9. Definition of done for the backlog

- Every story's acceptance criteria and gates pass.
- The Section 6 readiness checklist is complete.
- The Section 7 blockers are resolved or converted into documented decisions.
- The Section 8 open questions are resolved or explicitly accepted.
- Existing suites pass 100%; no legacy Create/Realign behavior regresses.
- The PRD verification matrix is executed and recorded; no release-blocking metric is unmet.
