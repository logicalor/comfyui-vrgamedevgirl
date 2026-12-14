# LLM SRT Scene Planner — usage guide

The LLM SRT Scene Planner turns an approved Timing Stem SRT into a reviewable, contiguous scene timeline. It never rewrites the approved timing.

The planner decides **where scene boundaries fall** and nothing else. Story, theme, story beats, creative intent, rationale and all narrative direction belong to Story Builder. The LLM returns only ordered legal cut IDs; it writes no scene prose.

## Where it lives

Open **Line Mapping** in a Singing or Story Mode project. In **Step 1: Transcribe**, choose **Option 3: Approved SRT (Timing Stems)**. This uses the existing approved Timing Stems snapshot; it is not an SRT file import. Ordinary file import remains separate as **Option 4: Import SRT file**. Option 3 is the source card; the planner itself opens in a full-width panel below the option cards so its tables and provenance are not squeezed into one column.

In that full-width planner:
1. Optionally enter planning guidance.
2. Leave **Use musical beat markers** on (default) or turn it off.
3. Click **Plan scenes with LLM**.
4. Review the plan in two lanes.
5. Confirm replacement/overlay warnings and click **Apply current plan**.

The planner uses the Builder's currently selected LLM Runner and the existing **Min scene seconds**, **Max scene seconds** and **Scene variance seconds** values. The duration values are read-only in the planner; edit them in Transcribe Lyrics.

## Two timelines, one immutable source

- The approved Timing Stem SRT is immutable. The planner never changes its cue text, cue times, gaps, words, stems or the main audio.
- The new scene timeline is contiguous from `0` to the main-audio duration. Adjacent scenes share identical boundaries.
- Several approved cues may be grouped into one scene. Lead-in, inter-cue gaps and lead-out may be absorbed into neighbouring scenes.
- Scenes carry neutral deterministic labels (`Scene 1`, `Scene 2`, ...). The planner writes no intent or rationale text.
- A scene with no lyric content is an intentional instrumental scene. It is marked `[instrumental]` and no-lip-sync, and it contains no fabricated lyrics. Its creative direction is determined later in Story Builder.
- Long cues may be split only at approved, unused inter-word gaps, and every resulting fragment must contain at least one word.
- A compiled scene shorter than 1000 µs is rejected with `SCENE_TOO_SHORT` because the scene SRT can only present whole milliseconds.

## Legal cuts and beats

The LLM chooses only cut IDs from a deterministic legal-cut catalog. It never supplies timestamps. Cuts come from cue edges, gap anchors, legal word-gap intervals and optional beat markers. A cut strictly inside a recorded word is never legal.

Beats are optional. With beats off, planning continues from SRT/word cuts. Beat analysis is cached by main-audio SHA-256.

## Response encoding contract

The planner asks for ordinary UTF-8 JSON. Non-ASCII characters are written directly; `\uXXXX` escapes, unsupported control characters and surrogate escapes are rejected with `LLM_INVALID`. Standard escapes for quotes, backslashes, newline, carriage return and tab remain valid.

The response schema is only `{"cut_ids": [...]}`. A `scenes` array, intent, rationale, narrative purpose or any substitute narrative field is rejected with `LLM_INVALID`. The response budget covers the exact maximum legal cut-ID list plus its JSON structure, so the maximum cut count is preserved without reserving space for prose.

**Own-server reasoning headroom.** The Custom Server runner can front a reasoning model that spends output tokens on hidden reasoning before writing JSON (observed: all 700 tokens consumed by reasoning, empty content, `finish_reason="length"`). Planning requests to that runner add a fixed `32768`-token reasoning reserve on top of the exact cut-ID JSON budget; the measured total is sent as `max_tokens`. It is an upper bound, not a required consumption. Other runners use the exact JSON budget only. The total is still checked against the runner's output limit before the single request, and it is never lowered or retried.

**Own-server native tool calling.** Some own-server models (Ergo) support native tools but not JSON mode, so the planner asks for a required `select_scene_cuts` function call instead of a JSON response format. The call's arguments are the same `{"cut_ids": [...]}` payload and go through the same strict validation. A reply with `content=null` and a valid function call is a normal success. Wrong/missing tools, conflicting calls or malformed arguments are reported as an invalid planner response, never accepted as prose.

## Review and apply

The review has two textual lanes:
- **Lyric-cue lane** — read-only approved cues, original gaps, text, words and beat markers.
- **Scene lane** — contiguous scenes with duration, neutral scene label, source fragments, derived cue map and notice text. There are no Intent or Rationale columns.

Boundary selects offer other legal cuts for one boundary and recompile without another LLM request. Regenerating or accepting an alternative resets apply confirmation. Guidance edits produce soft drift; changing the beat toggle produces hard drift and blocks apply until regenerated.

Applying replaces the base timeline with the reviewed compiled scenes. It warns about replaced scenes, populated records, rendered media, drafts and overlay clips. After apply you remain in the Line Mapping modal and can continue to **Step 2: Review + Map Performers** or Story Builder. Overlay replacement clears clips, tracks, layer tracks and layers together; any unreviewed overlay change requires a fresh preview and apply token. Rendered media, prompts and scene audio files stay on disk. The approved SRT, approved words, timing stems and main audio stay byte-identical.

The planner does not generate prompts, render media, replace the main audio or approve new timing.

## Existing projects

Older approvals that predate the approved-word snapshot require a one-time re-approval before planning. Stale approvals are shown with their reason and cannot plan.

### Approved source for MiniMax Auto Time

`POST /vrgdg/music_builder/timing_stems/planner/state` normally omits word payloads. A caller that needs the
same validated source for exact-shot timing may send `include_source: true`; the response then includes the
planner `source` object and its `source_snapshot_hash`. This is a read-only view of the approval-bound
snapshot, not a second timing store. MiniMax browser and Agent Auto Time use it before considering a new
transcription, with source-identity, lyric-text and scene-boundary checks. The approved SRT, approved words,
timing stems and main audio remain unchanged.

## Timing rules

- Approved source cues must not overlap. Any positive overlap, including sub-millisecond overlap, is rejected rather than repaired.
- The plan is microsecond-exact. The written `builder_segments.srt` is millisecond presentation only.
- The normal Builder session save writes planner scenes with their exact aggregated lyric text or `[instrumental]`, using neutral `Scene N` labels. No planner-authored narrative text reaches the session or storyboard.

## Verification scope

Python and Node regressions cover the compiler, routes, apply transaction, provenance consumers, session serialization, Line Mapping modal lifecycle, Timing Stems and Storyboard consumers. Browser E2E, axe/contrast/keyboard browser audit, visual design review, real Builder LLM Runner request, render/stitch, and user-project apply are separate parent/orchestrator gates and are not claimed here.
