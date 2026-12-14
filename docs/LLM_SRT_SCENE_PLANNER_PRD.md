# Product Requirements Document: LLM SRT Scene Planner

**Status:** Phase 4 implemented (Epics 1–8); synthetic and fake-LLM browser E2E verification recorded in §12.3. Real provider/render checks remain separate.  
**Date:** 2026-12-08  
**Priority:** P1 for every v1 requirement below; later-phase ideas are explicitly out of scope

## 1. Overview

Add an LLM-assisted scene planner to Line Mapping Step 1. It turns the current approved Timing Stem SRT and its approved word timings into a reviewable, contiguous scene timeline covering the exact main audio from `0` through `main_audio_duration`. Timing Stems remains timing generation/review/approval only.

The LLM supplies boundary choices only: an ordered list of legal cut IDs. Story, theme, story beats, creative intent, rationale and narrative direction belong to Story Builder and are neither requested nor produced here. A deterministic compiler is solely responsible for cut timestamps, scene boundaries, scene labels, lyric/word assignment, provenance, and scene-relative `lyric_cue_map` data. The LLM never supplies authoritative timestamps.

The approved SRT, its original gaps, lyric text, word timings, and main audio remain immutable. Planning creates a preview only; applying a plan is a separate, hash-checked, explicitly confirmed operation.

## 2. Target User and Problem

### Primary user

A music-video creator using Video Builder who has already generated, reviewed, and approved Timing Stem lyric timing. They want scene boundaries that follow musical and lyrical structure rather than mechanically creating one scene per SRT cue. They are willing to review cut boundaries and source provenance before replacing the base timeline.

### Problem

The current Timing Stems Create path produces one scene per approved cue, and Realign requires matching cue/scene counts. This prevents semantic grouping of several cues into one scene. A useful planner must also cover lead-in, lead-out, and inter-cue gaps without introducing timeline holes. Intentional lyric-free instrumental interior scenes are allowed; whether a scene has lyric content is derived from the approved source, and its creative direction is set later in Story Builder.

The user needs semantic flexibility without allowing an LLM to retime singing, duplicate words, cut through words, silently repair invalid plans, or mutate approved timing.

## 3. Goals and Non-Goals

### Goals

- Permit multiple complete cues in one scene and permit necessary long-cue splits at approved word boundaries.
- Maintain two distinct timelines: immutable lyric cues with original gaps, and a new contiguous scene timeline.
- Cover the full main-audio duration, including lead-in and lead-out.
- Preserve every source cue, lyric, and recorded word exactly once and in source order, subject only to legal disjoint splitting of an oversized cue.
- Use the existing Builder LLM Runner and existing duration settings.
- Make all generated timing deterministic, reviewable, source-bound, and explicitly applied.
- Allow optional musical beats to inform legal cut choice without changing lyric or word timing.

### Non-goals

- Do not make Story Builder a prerequisite or generate a competing story, theme, story beats, prompts, or renders.
- Do not preserve or migrate populated scene content, media, or overlays when the new plan replaces the base timeline in v1.
- Do not accept free-form LLM timestamps or silently clamp, sort, deduplicate, gap-fill, equal-split, or otherwise repair an invalid selection.
- Do not add model, credential, or duplicate duration controls.

## 4. UX Requirements

### Placement and flow

The post-approval **Line Mapping → Step 1** screen gains **Option 3: Approved SRT (Timing Stems)** as the source card, separate from **Option 4: Import SRT file**. The planner panel renders full-width below the option cards, not inside Option 3's narrow column:

1. **Plan scenes with LLM**.
2. Optionally enter planning guidance. Leave **Use musical beat markers** enabled by default or disable it.
3. Review the generated preview in two lanes.
4. Choose another legal cut for a boundary, or regenerate the complete plan.
5. Explicitly apply the current fresh plan after reviewing replacement warnings and confirming.

The planner uses the currently selected Builder LLM Runner and the existing **Min scene seconds**, **Max scene seconds**, and **Scene variance seconds** values. It exposes no parallel set of duration settings. The existing values and their meanings must be visible as planning context; any editing occurs through the existing Builder controls.

Generation, alternative-cut compilation, and apply are distinct actions. None implicitly performs the next action. The existing legacy Timing Stems apply modes are not removed by this feature. After apply, the user remains in Line Mapping and can continue to Step 2 Review + Map Performers / Story Builder.

### Two-lane review

- **Lyric-cue lane:** approved cue IDs/indices, exact lyric text, original cue start/end, original gaps, and available word/beat markers. This lane is read-only.
- **Scene lane:** ordered contiguous scenes from `0` to the main-audio duration, with shared boundaries, scene durations, cut IDs, neutral `Scene N` labels, beat alignment where applicable, source fragments, duration notices and the derived cue map. No intent or rationale is displayed because the planner produces none.
- Selecting a scene shows its source-cue/source-fragment provenance and derived lyric mapping. Selecting a boundary offers other legal cut IDs; it never opens a free-form timestamp editor.
- Scenes below the preferred minimum or above the target maximum display honest duration notices. A scene above the hard maximum is not a valid preview.
- A stale plan is visibly labelled and cannot be applied. Errors identify the affected cue, word, cut, or source hash where applicable.
- The two lanes have an equivalent textual/list representation so timing and provenance do not depend on canvas, SVG, color, hover, or pointer input alone.

### Design binding

Use the existing Timing Stems controls and Builder timeline visual language. No new component library or separate aesthetic direction is introduced. Accessibility commitments in NFR-004 apply to both graphical and textual views.

## 5. Functional Requirements and Acceptance Criteria

### FR-001 — Approved, immutable source snapshot

The planner must operate on a current, non-stale approval and an approval-bound per-cue word snapshot tied to the exact active main audio. Stable source identity must survive plan regeneration within the same approval revision.

**Acceptance criteria:**

- Missing/stale approval, missing main-audio identity, unknown/non-positive duration, unreadable required source data, or cue end beyond the main-audio duration blocks planning before an LLM request and identifies the problem.
- Any positive source-cue overlap is rejected in v1. The planner does not clamp or reorder overlapping cues.
- The source snapshot records approved SRT hash, approval revision, per-cue word-payload hash/provenance, main-audio content identity/hash, and probed duration.
- Planning and apply leave the approved SRT, approval-bound words, timing-stem sources, and main audio byte-identical.
- A cue with no recorded words can still be planned as a whole cue. Missing or ambiguous words block only operations that require a reliable word-level split, unless the payload is internally inconsistent or cannot account for recorded words.

### FR-002 — Deterministic legal-cut catalog

Before calling the LLM, the planner must create a finite deterministic catalog of legal cut candidates. Each candidate has a stable `cut_id`, exact compiler-owned time, kind, and relevant source/beat provenance. Fixed terminal cuts are `0` and `main_audio_duration`.

**Acceptance criteria:**

- Legal internal candidates include eligible cue edges and inter-cue gap positions. An intra-cue candidate is offered only when an oversized cue must split, and only in an approved inter-word gap/boundary that does not intersect a recorded word.
- A beat is only a candidate when its exact location is otherwise legal: at a cue edge, in an inter-cue gap, or in an approved word gap for a required long-cue split.
- Cuts through recorded words and cuts producing zero-duration or sub-millisecond scenes are illegal. An intentional lyric-free interior scene is legal; the compiler marks it `[instrumental]`/no-lip-sync and it is not an empty-gap validation failure.
- The same source snapshot, duration settings, and available beats produce the same catalog and IDs.
- The catalog supports non-beat legal choices; lack of a suitable beat never makes an otherwise feasible SRT-only plan impossible.

### FR-003 — One full-song semantic LLM request

Each explicit **Plan scenes with LLM** or **Regenerate** action makes at most one planning request through the current Builder LLM Runner: exactly one after context preflight passes, or zero when preflight blocks the request. The request covers the complete approved song; it is never silently divided into chunks.

**Acceptance criteria:**

- Request context contains the approved SRT cues, approval-bound words, audio identity and duration, legal-cut catalog, duration settings, optional user guidance, and existing saved Timeline Notes when present.
- Story Builder story/theme/story-beat material is neither required nor injected. The response contains only ordered legal cut IDs; it carries no narrative, intent, rationale or prompt material.
- The prompt requires only ordered legal cut IDs. It states that a `scenes` array, intent, rationale, narrative purpose or any substitute narrative field must not be returned, and it does not invite lyric rewriting or timestamp generation.
- Runner-appropriate context preflight measures the complete prompt and required response budget. If they exceed the applicable context, planning fails explicitly with the measured requirement and limit; no LLM request is made.
- Required SRT/word context is never truncated. Overflow never triggers chunking, silent omission, or a reduced-context retry. Provider-reported overflow is also surfaced as an error rather than repaired automatically.
- No new credentials, model picker, or runner settings are introduced.

### FR-004 — Strict response validation; no silent repair

Only the deterministic compiler may resolve cut IDs into time. Invalid LLM output is rejected as a whole; it is not normalized into an apparently valid plan.

**Acceptance criteria:**

- Unknown, duplicate, unordered, or non-catalog cut IDs are rejected; the compiler never sorts or deduplicates them for the LLM.
- A `scenes` array, intent, rationale, narrative purpose, unknown top-level key, malformed output and any authoritative free-form timestamp field are rejected.
- A rejected response produces no applicable preview, does not mutate the base timeline, and does not trigger an automatic second LLM request.
- The compiler never accepts browser-supplied or LLM-supplied scene timestamps as authority.
- Errors state the validation failure and invite explicit regeneration or legal boundary editing when an earlier valid preview still exists.

### FR-005 — Contiguous coverage and duration honesty

The compiler must construct scenes from shared ordered boundaries, not independently accumulated or rounded durations. Original lyric-cue gaps remain visible in the source lane but are absorbed into lyric-bearing scenes across shared scene boundaries.

**Acceptance criteria:**

- The first scene starts at `0`, the last ends at the exact probed main-audio duration, and for every adjacent pair `scene[i].end` is the identical value as `scene[i+1].start`.
- Every scene has positive duration. No timeline hole or overlap is introduced, including at lead-in/out and at millisecond/beat boundaries.
- Every scene covers the timeline contiguously. Interior scenes may contain complete source cues/fragments or be intentional lyric-free instrumental scenes; lead-in/out remain allowed. Original cue/word timing is unchanged.
- **Min scene seconds** is preferred, not a false hard guarantee. A shorter legal scene remains possible and displays a below-minimum notice.
- **Max scene seconds** is the target. A scene above target but no more than `max + Scene variance seconds` remains legal and displays a target-exceeded notice.
- A scene above `max + Scene variance seconds` is illegal. If no legal plan can satisfy the hard maximum, planning/compilation fails with the constraining cue or interval; it never silently overshoots or equal-splits.
- For example, with target `8` and variance `2`, an otherwise legal `9.5s` scene carries a notice, while a `10.1s` scene is rejected.

### FR-006 — Exact cue/word accountability and supported splitting

Source cues and words must form an ordered, disjoint, exhaustive partition across compiled scenes. A whole cue belongs to one scene. An oversized cue may belong to multiple scenes only through legal fragments.

**Acceptance criteria:**

- Every source cue is accounted for exactly once as either one whole-cue assignment or a complete set of disjoint split fragments.
- Every recorded source word is assigned exactly once, in original order. No word, lyric fragment, or singing interval is duplicated in two scenes.
- Split fragments contain disjoint, exhaustive lyric/word subsets. Their text is derived from the approved source; the LLM cannot paraphrase, normalize away, reorder, or invent lyrics.
- No scene boundary intersects a recorded word, including when the candidate is at an approved cue edge.
- Splitting an oversized cue with missing, incomplete, ambiguous, or conflicting word/text mapping blocks clearly with the source-cue identity and reason. The planner never falls back to equal-time splitting, mid-word cuts, word duplication, or dropped lyrics.
- Multiple unsplit cues may be grouped in one scene without changing their individual text, times, gaps, or word timings.

### FR-007 — Provenance, scene-relative lyric mapping, and determinism

The compiler must derive all `lyric_cue_map` entries and scene lyric text from source provenance. Scene-relative mapping must not stretch a cue to fill a scene or erase original gaps.

**Acceptance criteria:**

- `source_cue_id` is stable for an approval revision and source-cue index; `source_word_id` is stable within that cue. Split fragments retain the same source-cue identity plus disjoint source-word identity sets.
- Each scene stores ordered source-fragment provenance and a compiler-derived `lyric_cue_map`. Map entries and their words use scene-relative times calculated from the original absolute times and the compiled scene start.
- For an unsplit cue at absolute `12–14s` inside a scene starting at `10s`, its mapped cue range is `2–4s`; surrounding scene lead-in does not change the cue timing.
- For split cues, all retained word times are converted by the same scene-relative rule, without clipping a word to a scene or repeating it in the next scene.
- Scene lyric text is the ordered aggregation of exact whole-cue text or legal fragment text. Original source records remain unchanged.
- Identical canonical compiler input produces deeply identical cut times, scene boundaries, IDs, provenance, lyric text, and `lyric_cue_map`. Random values and wall-clock time are excluded from canonical compiler output.

### FR-008 — Optional musical beat markers

**Use musical beat markers** is a single optional setting, default on. Beats supplement semantic planning; they are never timing overrides.

**Acceptance criteria:**

- When enabled, the planner reuses beats only if bound to the current main-audio identity/duration; otherwise it invokes existing audio analysis on the main audio. Analysis occurs before the single LLM planning request.
- Available beats appear in the legal-cut catalog and review with clear beat provenance. Beat alignment is preferred only when hard constraints and the selected legal cuts allow it.
- An unsuitable beat is ignored in favor of a non-beat legal cut. A beat inside a recorded word or one that creates an illegal scene is never used.
- Beat-analysis failure or an empty beat result displays a non-blocking warning and continues with SRT/word-only legal candidates. It does not block planning or fabricate beats.
- Disabling the setting excludes beats from candidate generation and produces a plan whose input hash records that choice.

### FR-009 — Preview-only generation and two-lane review

**Acceptance criteria:**

- Successful generation returns a fresh plan revision and displays both lanes, source provenance, neutral `Scene N` labels, duration notices, beat status, and warnings.
- Generation changes neither base-timeline scenes nor the project scene SRT, prompts, media, overlays, approved timing, or main audio.
- The scene lane demonstrably covers the whole audio while the lyric-cue lane remains byte-for-byte/timestamp-for-timestamp equivalent to the approved source.
- The UI prevents duplicate submissions while a planning request is active and exposes progress, failure, staleness, and beat fallback states without reporting success prematurely.

### FR-010 — Alternative legal cuts and regeneration

**Acceptance criteria:**

- Selecting a boundary presents alternative legal cut IDs and their compiler-owned times/kinds; alternatives that would invalidate the complete plan are disabled with a reason.
- Choosing a valid alternative performs no LLM call. The compiler recomputes all affected scene times, provenance, lyric mappings, notices, and plan hashes, then validates the entire plan.
- A failed alternative compilation leaves the last valid preview intact and displays the error.
- Every accepted alternative creates a new plan revision and resets prior apply confirmation.
- **Regenerate** makes one new full-song LLM request and creates a replacement preview only. Neither regeneration nor an alternative cut applies scenes automatically.

### FR-011 — Revision scope and stale-plan enforcement

A plan is bound to its complete source and planning-input snapshot, not merely to a project name or panel session.

**Acceptance criteria:**

- The plan records source, approval, word, audio, duration-setting, legal-cut/beat, guidance/notes-context, selection, and compiled-output hashes as applicable.
- Changing the approved SRT, approval-bound words, approval revision, main-audio identity/duration, duration settings, or beat inputs marks the plan stale and disables apply until a fresh plan is compiled/generated.
- Changing semantic guidance or Timeline Notes cannot silently alter an existing plan; a new generation is required to use the changed context, and the plan binding makes the mismatch visible.
- A stale, missing, corrupt, or hash-mismatched plan cannot be applied even if the browser still displays its old scenes.

### FR-012 — Explicit, transactional apply

Apply uses the current fresh compiled plan to replace the base timeline. Preserving populated scene content/media/overlays is not required in v1, so warnings must be explicit and specific.

**Acceptance criteria:**

- Apply requires plan identity/hash, current source/planning-input hashes, and explicit confirmation. Browser-supplied timestamps are not trusted; the server revalidates the stored plan and its deterministic compilation before mutation.
- The confirmation describes the number of existing base scenes replaced and populated scene records, rendered/draft associations, and overlays that will be replaced, detached, or cleared. It distinguishes timeline removal from files retained on disk.
- Missing confirmation, stale sources, plan/hash mismatch, invalid compiled output, or an active operation that makes replacement unsafe blocks apply before any project mutation.
- Successful apply writes the compiled contiguous scene ranges, neutral `Scene N` labels, provenance, lyric text (or `[instrumental]`), and scene-relative `lyric_cue_map`; it does not write the old one-cue-per-scene mapping or move lyric/word times. No planner-authored narrative text is written.
- Any project scene-SRT artifact written during apply describes the compiled scene timeline. The approved Timing Stem SRT remains unchanged.
- Session and associated project-file writes follow the existing all-or-nothing/stale-save behavior. A failed save restores the previous UI/project state and never reports success.
- Apply does not generate prompts, render media, approve new timing, or start another LLM request.

## 6. Data and Logical Schema Requirements

These are logical contracts, not prescribed storage layouts. Phase 3 may choose modules and persistence mechanisms without weakening them.

| Record | Required high-level content |
|---|---|
| `SourceSnapshot` | Schema version; approval revision/status; approved SRT hash; main-audio identity/content hash and exact duration; ordered cues with stable `source_cue_id`, source index, original start/end/text, originating stem provenance, and ordered approved words with stable `source_word_id`, original start/end/text. |
| `LegalCut` | Stable `cut_id`; compiler-owned absolute seconds; terminal/cue-edge/gap/word-gap kind; related cue/word provenance; optional beat provenance. |
| `LLMSelection` | Ordered internal `cut_id` values only, shape `{"cut_ids": [...]}`. No scenes array, timestamps, lyric mappings, rewritten lyric text, intent, rationale or narrative text. |
| `CompiledPlan` | Plan ID/revision; source and planning-input hashes; selection hash; compiled-output/plan hash; freshness/status; warnings; raw semantic selection; ordered scenes. Generation metadata is separate from deterministic compiler output. |
| `CompiledScene` | Stable deterministic scene identity within the plan; ordinal; neutral `Scene N` label; shared absolute start/end; duration notices; ordered source-fragment references; aggregated exact lyric text or the `[instrumental]` marker; scene-relative `lyric_cue_map`. No intent or rationale. |
| `SourceFragment` | `source_cue_id`; whole/fragment marker; disjoint ordered `source_word_id` subset where split; exact derived text; original absolute source range sufficient for audit and map conversion. |
| `CueMapEntry` | Source-cue/fragment identity; exact text; scene-relative start/end; ordered scene-relative word entries retaining `source_word_id`. Extra provenance must not break downstream cue-map consumers. |

The source snapshot used at apply must be approval-bound or immutably captured with the plan; apply must not silently substitute the latest mutable stem word payload. Numeric precision and canonical serialization must be defined once in Phase 3 so hashes and repeated compilation are stable. Shared boundaries must be assigned from one value rather than reconstructed independently.

## 7. Normative Validation Invariants

Every generated preview, alternative-cut revision, and applied plan must pass all of these checks:

1. **Source freshness:** current approval, SRT, words, main audio, and planning inputs match the plan binding.
2. **Contiguous by construction:** exact shared boundaries cover `[0, main_audio_duration]` with positive-duration scenes and no holes/overlaps.
3. **Ordered legal cuts:** every selected ID exists, is strictly ordered, unique, and legal at its compiler-owned time.
4. **Exact accountability:** every source cue and recorded word is accounted for exactly once; split cue fragments are disjoint and exhaustive.
5. **No unintended edits:** no lyric duplication, reordering, paraphrase, mid-word scene cut, or singing duplication.
6. **Intentional instrumental scenes:** a scene with no lyric content is valid as an intentional instrumental scene; it is marked instrumental/no-lip-sync, carries the `[instrumental]` body and no cue map, and contains no planner-authored purpose or narrative text.
7. **Correct relative mapping:** `lyric_cue_map` and word times are compiler-derived scene-relative values with stable source provenance.
8. **Determinism:** identical canonical compiler input yields identical canonical output.
9. **Duration honesty:** minimum/target preferences and notices are visible; hard maximum is enforced without silent repair.
10. **Explicit apply gate:** no preview or revision mutates the base timeline; apply requires fresh hashes and confirmation.

A failure in any invariant blocks the affected preview revision or apply. Warnings cannot be used to convert a hard invariant failure into success.

## 8. Non-Functional Requirements

### NFR-001 — Reliability and atomicity

- Across 100 repeated compilations of the same canonical fixture, 100 outputs must be deeply identical.
- Across the invalid-input test matrix, 100% of rejected generations/revisions/applies must leave the approved sources and base timeline unchanged.
- Source/hash checks and apply writes must use the existing project serialization/stale-save protections so a concurrent source or session change cannot be overwritten.

### NFR-002 — Performance

Measured on the supported local Builder test host with the largest synthetic source fixture that fits the configured test LLM context:

- Deterministic initial compilation and alternative-cut recompilation each complete in **p95 ≤ 1 second over 30 runs**, excluding LLM and beat-analysis time.
- After a compiled result is available, two-lane review updates and boundary-selection feedback complete in **p95 ≤ 100 ms**, excluding audio decoding/playback.
- LLM and beat-analysis latency depend on the selected runner/audio and have no artificial fixed timeout promised by this PRD. The UI must show their actual pending/failure state and must not issue duplicate work.

### NFR-003 — Privacy and security

- One explicit generation/regeneration causes exactly one request to the already selected LLM Runner after preflight passes, or zero when preflight blocks it; compilation, review, alternative cuts, and apply cause zero LLM requests.
- Audio samples/files are not sent to the LLM. Only the required audio identity/duration and derived optional beat markers are included in planning context.
- Lyrics, words, guidance, and Timeline Notes go only to the user's existing selected runner after the explicit planning action; no new external service or credential store is introduced.
- Logs/errors must not expose credentials. Existing project/file authorization and path controls remain unchanged.

### NFR-004 — Accessibility

- The planner and apply confirmation target **WCAG 2.2 AA**.
- Automated axe checks on the planner setup, populated two-lane review, error/stale states, and apply confirmation report **zero serious or critical violations**.
- Every action, including scene/boundary selection and choosing a legal alternative, is keyboard-traversable in a logical order with visible focus and no keyboard trap. Pointer-only dragging is not required.
- Normal text contrast is at least **4.5:1**; large text and meaningful non-text controls/timeline markers meet at least **3:1**. Beat, warning, stale, selected, and invalid states are never conveyed by color alone.
- The textual timeline equivalent exposes the same boundaries, durations, provenance, notices, warnings, and actions as the graphical lanes. Dynamic request/compile/apply status and errors are announced accessibly.

### NFR-005 — Compatibility and regression safety

- Existing Timing Stems approval, source-staleness, export, and legacy Create/Realign behavior remains intact. The planner entry point is now the separate Line Mapping approved-SRT card; the planner panel itself is full-width below the option cards.
- Existing downstream consumers receive valid scene-relative `lyric_cue_map` data; contract tests cover the consumers that read scene lyric text and cue maps.
- Existing audio analysis and LLM Runner behavior may be extended for this feature, but their current regression suites must pass at **100%**, with new tests added for changed contracts.

## 9. Metrics

No new telemetry service is required. These metrics can be captured in local verification and moderated evaluation:

### Release-blocking correctness metrics

- **Accepted-plan invariant pass rate:** 100%; any accepted preview/apply violating Section 7 is a release blocker.
- **Rejected-operation mutation count:** 0 across stale, invalid, unconfirmed, and failed-save cases.
- **Unintended source mutation count:** 0 for approved SRT, approved words, timing stems, and main audio.
- **Automatic apply/render/prompt count:** 0 during generation, review, alternative cuts, and regeneration.

### Product-quality baseline metrics

- Valid first preview per completed LLM response; invalid-response categories and frequency.
- Previews applied without regeneration; distributions of manual boundary changes and regenerations before apply.
- Percentage of scenes containing multiple whole cues; percentage of required long-cue splits completed without word errors.
- Among legal selected cuts when beats are available, percentage beat-aligned; frequency of legal non-beat fallback and beat-analysis fallback.
- Measured context-overflow blocks and unsupported-split blocks, each with visible reason and no silent recovery.

These baseline metrics establish future quality targets; they do not justify weakening a correctness gate.

## 10. Dependencies and Current-State Constraints

- Current approved Timing Stem SRT/approval and its per-cue word payloads/provenance.
- Exact active main-audio identity and probed duration; main audio remains authoritative for render/final mix and beat analysis.
- Existing Builder LLM Runner, including its selected runner/model configuration and context-limit handling.
- Existing Builder duration settings with the semantics defined in FR-005.
- Existing saved `timeline_markers`/Timeline Notes when present; no Story Builder dependency.
- Existing main-audio peaks/beat analysis, reused only as an optional candidate source.
- Existing base-timeline session save, replacement warning, project serialization, and associated scene-SRT transaction behavior.

Current-state code inspection confirms that `builder/timing_stems.py` already verifies approval/SRT freshness and that Create produces one scene per approved cue. Existing `builder/lyric_scenes.py` contains sorting, gap-scene, clamping, and duration-splitting behavior for other workflows; those behaviors must not become hidden repair mechanisms in this planner. Existing `builder/audio.py` provides beat analysis, and `llm/builder_runner.py` provides runner/context integration. Legacy behavior may be reused only where it matches the contracts above.

## 11. Risks and Mitigations

| Risk | Mitigation |
|---|---|
| LLM chooses legal but semantically weak cuts | Show neutral scene labels, boundaries and two-lane provenance; allow legal alternatives or explicit regeneration. Creative direction is corrected in Story Builder, never through timing repair. |
| Full-song context exceeds the selected model window | Measure before request, fail with requirement/limit, and preserve the complete required input. Do not chunk or truncate. The user may adjust existing runner context or optional guidance outside automatic recovery. |
| Missing or inconsistent word alignment prevents a long-cue split | Block that split/plan with cue-specific diagnostics. Whole-cue planning remains available when hard limits permit; timing correction/reapproval stays in Timing Stems. |
| Approved words are not immutably bound and change before apply | Bind their content and provenance into the source/plan hashes and revalidate at apply; never substitute newer mutable words silently. |
| Beat detection is inaccurate or poorly aligned | Beats are optional candidates only, visibly identified, filtered by legality, and always replaceable by non-beat legal cuts. Analysis failure continues SRT-only with warning. |
| Duration preferences conflict with lyric integrity | Keep minimum and target as preferences with notices; enforce only the stated hard maximum and block infeasible plans rather than duplicating/dropping lyrics. |
| Source changes during generation or apply | Re-read/re-hash under existing project serialization and reject stale work before mutation. |
| Base-timeline replacement surprises the user | Preview exact replacement/detachment/clearing consequences, reset confirmation on every plan revision, and require fresh explicit confirmation. |
| Extra provenance breaks downstream lyric consumers | Preserve existing cue-map fields and add compatibility contract tests before apply integration. |

## 12. Testing and Verification Scope

### Deterministic compiler unit and property tests

Use synthetic approved sources and fabricated legal LLM selections; no real LLM is needed.

- Lead-in/out, inter-cue gaps, abutting cues, one-cue scenes, multi-cue scenes, and full-audio coverage.
- Shared-boundary exactness and precision at source millisecond times, beat times, and non-integral audio duration.
- Below-minimum and above-target notices; exact hard-max boundary; hard-max overshoot and infeasible-plan rejection.
- Legal long-cue splits at word gaps, with disjoint/exhaustive text and word subsets; missing/ambiguous word mappings and unsupported splits.
- Source overlap, out-of-audio cues, unknown duration, orphan/inconsistent words, mid-word candidates, zero-length/sub-millisecond scenes, and instrumental scenes, which are legal and carry no planner narrative.
- Unknown/duplicate/unordered cuts, malformed output, timestamp-bearing output, and any supplied `scenes` array, intent, rationale or narrative purpose.
- Scene-relative cue/word conversion and stable provenance for whole and split cues.
- Repeated-compilation deep equality and legal-cut-catalog stability.

### Beat tests

- Beats at cue edges, in inter-cue gaps, and in approved long-cue word gaps.
- Rejection of beats inside words or producing illegal zero-duration/sub-millisecond scenes; intentional instrumental interior scenes remain legal.
- Legal non-beat fallback when no beat fits the constraints.
- Existing-beat reuse only with matching audio identity; analysis invocation when absent.
- Analysis exception/empty result warning followed by successful SRT-only planning.
- Toggle default-on and disabled behavior.

### LLM Runner contract tests with a fake runner

- Exactly one full-song request per preflight-passing explicit generation/regeneration, zero after a blocking preflight, and zero for compilation/review/alternative/apply.
- Required context presence and Story Builder story/theme/story-beat exclusion.
- Measured preflight overflow makes zero runner calls and reports requirement/limit without truncation/chunking.
- Provider overflow and invalid responses do not cause automatic repair requests.
- Current Runner selection/credentials are reused and no new model controls appear.

### Apply and integration tests

- Generation and review leave source, session, project scene SRT, base scenes, media, and overlays unchanged.
- Missing confirmation, stale SRT/words/audio/settings/beats, changed plan hash, corrupt plan, and concurrent session revision all block before mutation.
- Replacement warnings accurately count affected scenes/content/overlays and reset after every plan revision.
- Successful apply persists compiled scenes and scene-relative maps, never the old one-cue mapping; approved Timing Stem SRT and main audio remain unchanged.
- Injected session/project-file failure verifies rollback/no false success.
- Existing Timing Stems, downstream lyric-cue-map, audio-analysis, and Builder LLM Runner regression suites.

### UI and accessibility verification

- Two-lane correctness, provenance display, neutral `Scene N` labels, duration notices, stale/failure/beat fallback states, alternative cuts, regeneration, and confirmation reset.
- Keyboard-only complete flow and textual timeline parity.
- Axe checks and contrast/focus/status-announcement checks specified in NFR-004.

**Current verification status:** implemented and covered by the synthetic suite matrix in §12.3 plus a disposable real-project browser E2E using a deterministic fake plan response and real alternative/apply routes. The browser verified two-lane review, one no-LLM alternative, replacement/overlay acknowledgement, contiguous applied scenes, lyric-body scene SRT, cleared overlays, and byte-identical approved SRT/main audio (827 MiB peak, zero swap, cleanup complete). The design detector reported no issues. A real provider request, full axe/contrast/keyboard audit, render/stitch and user-project apply remain separate.

### 12.3 Release verification matrix

| Area | PRD / invariant coverage | Regression evidence | Status |
|---|---|---|---|
| Invalid input and source binding | FR-001, FR-006, NFR-003; strict cue/word validation, overlap rejection, unsupported split, hash mismatch | `tests/test_scene_plan_contracts.py`, `test_scene_plan_snapshot.py`, `test_scene_plan_compiler.py`, `test_scene_plan_selection.py`, `test_scene_plan_preflight.py` | Pass |
| Determinism and compiler invariants | FR-002, FR-004, FR-005, FR-007, NFR-002; 100-run determinism, contiguous scenes, hard max, provenance, 1 ms presentation minimum | `tests/test_scene_plan_invariants.py`, `test_scene_plan_compiler.py`, `test_scene_plan_performance.py` | Pass |
| LLM contract | FR-003, FR-004; exactly one preflighted request, no retry/repair, strict response budget/parsing | `tests/test_scene_plan_llm.py`, `test_scene_plan_preflight.py`, `test_builder_llm_runner_token_limits.py` | Pass against fake runner; live provider unrun |
| Plan store, freshness and beats | FR-008, FR-011; stale/soft drift, beat cache identity, plan/index atomicity, alternatives | `tests/test_scene_plan_store.py`, `test_scene_plan_freshness.py`, `test_scene_plan_beats.py`, `test_scene_plan_alternatives.py` | Pass |
| Apply mutation and rollback | FR-012, NFR-001; preview/token/fingerprint/session/audio/catalog gates, overlay transition, SRT write/rollback, single-flight | `tests/test_scene_plan_apply.py`, `test_scene_plan_apply_token.py`, `test_scene_plan_routes.py` | Pass |
| Consumers and compatibility | FR-007, NFR-005; additive provenance through runtime/session/Storyboard/MiniMax/video-prompt cue text, legacy shapes unchanged | `tests/test_scene_plan_consumers.py`, `tests/scene_planner_consumers.cjs`, `tests/test_scene_plan_session_srt.py`, `tests/timing_stems.cjs`, `tests/storyboard_persistence.cjs` | Pass |
| UI/a11y source contract | FR-009, FR-010, NFR-004; two lanes, text parity, labels/live regions, apply race/confirmation reset, Line Mapping placement/lifecycle | `tests/scene_planner.cjs`, `tests/scene_planner_a11y.mjs`, `tests/lyric_mapping_planner.cjs` | Pass for fake-DOM/static checks; browser E2E/axe/design review delegated to parent |
| Regression | G8; Timing Stems, session, runner, Storyboard and consumer suites | `tests/test_builder_timing_stems.py`, `tests/timing_stems.cjs`, `tests/lyric_transcription.cjs`, `tests/builder_shared_actions.cjs`, `tests/storyboard_persistence.cjs`, `tests/test_builder_llm_runner_*.py` | Pass |

Remaining live checks (not claimed by this matrix): real Builder LLM Runner/model request, full axe/contrast/keyboard browser verification, render/stitch, and an apply in the user's current project. The separate disposable browser E2E did verify approved-SRT and main-audio byte preservation.

## 13. Explicit Out of Scope for v1

- Editing, retiming, re-approving, or replacing the approved SRT/word timings from within the planner.
- Moving original lyric gaps or changing main/timing-stem audio.
- Overlapping source-cue support.
- Arbitrary splitting of non-oversized cues, mid-word cuts, equal-time splitting, or splitting without reliable approved word/text mapping.
- Intentional lyric-free instrumental scenes are in scope; unintentional timeline holes and planner-authored narrative text are not.
- Authoritative free-form LLM timestamps, silent sorting/clamping/deduplication/gap repair, and automatic invalid-response retries.
- Silent context truncation, full-song chunking, multi-request planning, new credentials, new model controls, or duplicate duration controls.
- Story Builder prerequisites; story/theme/story-beat creation; image/video prompt generation; rendering; automatic apply.
- Preserving or migrating populated scenes, prompts, references, media, drafts, custom audio, or overlays through planner-driven base-timeline replacement.
- A free-form timestamp boundary editor or a separate manual full-song scene-planning workflow.
- Constrained LLM refinement of an existing plan and the conversational Builder Agent frontend. These are later phases and must reuse this planner's legal-cut/compiler/apply contracts rather than bypass them.

## 14. Decision Log

| Date | Decision | Rationale | Rejected alternative |
|---|---|---|---|
| 2026-12-08 | Keep immutable lyric cues and a separate contiguous scene timeline linked by provenance. | Preserves approved singing while allowing multi-cue scenes and absorbed gaps. | Treat each cue as a scene or move cues to fit scenes. |
| 2026-12-08 | LLM selects legal cut IDs; deterministic compiler owns all timing and mappings. (Superseded 2026-12-09: the LLM no longer supplies intent.) | Combines semantic planning with reproducible timing safety. | Free-form LLM timestamps or automatic clamp/sort/repair. |
| 2026-12-08 | Reuse minimum/target/variance duration settings with only `max + variance` as the hard duration ceiling. | Honors existing Builder controls without pretending every minimum is feasible. | Duplicate controls or force silent merging/splitting to satisfy preferences. |
| 2026-12-08 | Beats are optional legal candidates, never lyric-timing overrides. | Adds musical awareness without changing approved words or blocking SRT-only planning. | Snap lyric boundaries to beats or require beat analysis. |
| 2026-12-08 | Use one full-song request through the current Builder LLM Runner and fail explicitly on measured overflow. | Preserves global context and avoids incomplete or silently truncated plans. | Chunking, truncation, or new runner/model controls. |
| 2026-12-08 | Generation is preview-only; explicit hash-checked apply may replace the base timeline after warning. | Protects source freshness and user intent while keeping v1 bounded. | Automatic apply or requiring populated-scene/media/overlay preservation in v1. |

| 2026-12-09 | Allow intentional lyric-free interior instrumental scenes. (Superseded 2026-12-09: they no longer carry intent/rationale.) | User clarification: these are creative scenes, not empty-gap validation failures; they still have no fabricated lyrics and remain contiguous. | Rejecting every interior scene with no source fragment. |
| 2026-12-09 | Planner decides scene boundaries only. Intent, rationale and all narrative direction belong to Story Builder. | Removes duplicated creative authorship: the planner's job is cut selection, and Story Builder is the single owner of story, theme and beats. | Keeping intent/rationale in the planner response, compiled scenes, review lanes and apply payload. |

## Open Questions

None for v1 product scope. Phase 3 must choose internal storage, API, and component structure without changing the contracts above.
