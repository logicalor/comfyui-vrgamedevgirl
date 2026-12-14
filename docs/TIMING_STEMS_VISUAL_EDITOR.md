# Scoped: full-song visual Timing Stems editor

Status: **Implemented and verified on 2026-12-08, including real browser playback, 1024× zoom, keyboard navigation, panning, growth-only and independent edits, cue-list reveal, playhead insertion/removal, and revision-safe Save with source-identity preservation.**

## Approved direction

Build a full-song visual line editor that **replaces the Timing lines accordion** as the primary editing surface. Existing candidate generation, Accept/Reject/Dismiss, audio review, operation locking, and revision handling move into a line-detail panel rather than being removed.

## v1 requirements

### Waveform and lines

- Display the selected timing stem's full-song waveform with a time ruler and zoom controls from full song to **1024×**. Every zoom step narrows the actual window; a long selected line may extend off-screen at close zoom, with horizontal panning used to reach its boundaries.
- Show every saved SRT line in its current range, including pending, held, accepted, failed, and not-refined states.
- Click a line to select it, play its range, and open its detail panel. A waveform or keyboard selection scrolls the highlighted row in the cue list into view with `block: "nearest"`, without moving keyboard focus; unrelated re-renders do not reset the list's scroll position.
- Provide a moving playhead with full-song time indication, seeking, stop, and optional loop playback.
- Above zoom 1, provide horizontal panning: **Pan left** / **Pan right** buttons (a quarter of the visible span per press), a **Waveform horizontal scroll** range mapping the visible start from 0 to duration-visibleSpan, and Shift+wheel or horizontal trackpad panning. Panning moves only the view; it never changes the line data, draft dirty state, selected line, playback state or current time. At zoom 1 the controls are hidden/disabled and the full song is shown. Selecting a line exits manual pan and focuses that line; **Full song** resets the pan; a manual pan survives routine re-renders but not a source change or panel close.
- Preserve an accessible non-waveform path: keyboard line navigation and numeric start/end inputs remain available.

### Editing

- Dragging a line start/end creates an explicit **manual SRT edit**, not a model re-alignment.
- Clicking empty waveform space positions the playhead; **+ Add line** inserts a draft cue of up to 1 second into that gap without moving existing cues. Before-first and after-last gaps work, and a cue inside the playhead or a gap shorter than the 50 ms minimum is refused with a reason. The new cue is selected, its list row revealed, and its lyric field focused. Blank lyrics block Save; **Remove new line** removes only an unsaved addition, never a saved cue.
- New cues are marked **New — not saved** and have no aligned words. Adding or saving never runs refinement. Candidate writes stay blocked until the insertion is saved or removed, and structural changes are disabled during Save/other stem operations.
- Word timings follow the existing `save_lines` shift/scale semantics and remain estimates with warnings. For insertion, each existing cue sends its original `source_index` while the new cue sends `null`; the backend preserves old words/manual history by that identity, writes a `manual_unverified` empty-word placeholder, and commits SRT/word/manifest changes atomically. Panel-local pending/held/accepted/failed candidates remap by stable draft ID.
- Only the affected line(s) differ from the current saved cues; unrelated draft edits are preserved.
- Accepted-history edits use the same current-cue/revision guard and do not create a duplicate refinement.
- Affected candidates are marked for re-preparation or a new candidate, as appropriate; the previous model result is not silently treated as validated by the edit.

### Abutting lines

- Abutting means the current ranges touch within the SRT's **1 ms** precision.
- Abutting boundaries move together **only while the dragged line grows**.
- Growth forward: for `A.end == B.start`, dragging `A.end` later sets both `A.end` and `B.start` to the new time.
- Growth backward: for `A.start == B.end`, dragging `A.start` earlier sets both `A.start` and `B.end` to the new time.
- Shrinking never moves the neighbor: dragging `A.end` earlier or `A.start` later leaves `B.start` / `B.end` exactly where it was, opening a gap at the old shared boundary.
- Only those two lines change; the other boundaries remain fixed. There is no cascade through the song.
- Abutment is captured from the saved lines at pointerdown, never from the drag preview, so a gesture that starts non-abutting never becomes a shared edit when it reaches or crosses the neighbor.
- Minimum positive duration and non-overlap validation still apply.
- When lines do not abut, boundaries edit independently.

### Media and performance

- The selected timing stem supplies review audio only; main project audio remains the render/final-mux source.
- Add safe identifier/hash-validated full-stem audio and peaks routes rather than exposing arbitrary paths.
- Cache peaks by source audio hash and peak count. Avoid full-song decode on every zoom or render.
- Use streaming audio where practical and clean up playback, animation frames, and object URLs on close.

## Out of scope for v1

- Re-running WhisperX or Stable-ts on every drag
- Word-level dragging
- Multitrack/mix editing, spectral analysis, or a DAW
- Automatic acceptance based on waveform appearance
- Main-audio replacement, scene apply, or video rendering
- Candidate persistence across full panel closure, which remains a separate limitation

## Implementation and verification

`web/music_video_builder/timing_visual_editor.mjs` is the primary full-song editor, integrated into `timing_stems.mjs`. `GET /vrgdg/music_builder/timing_stems/stem_audio` and `POST /vrgdg/music_builder/timing_stems/stem_peaks` resolve only the manifest's current stem source, require its SHA-256 and realpath containment, and cache a bounded number of peak arrays by source hash and point count.

The visual editor shows all cues with state colors, selection, playback, keyboard navigation, numeric fields, drag handles, and one detail panel for existing candidate workflows. Above zoom 1 it also shows horizontal pan controls: the visible window is computed by one pure helper that accepts an optional manual pan start, so the buttons, the range and Shift/horizontal wheel all move the same window and the peaks, ruler, handles and playhead are redrawn with the same time mapping. Panning is a viewport change only: it never touches lines, the draft, the selection, playback, or the audio element's current time. A manual pan survives routine re-renders, while selecting a line or **Full song** returns to focus-following. Interactive zoom reaches 1024× and does not impose a selected-line-length floor, so every step narrows the window; panning reaches off-screen handles at close zoom. Selection also reveals the highlighted cue-list row once using nearest-edge scrolling, while preserving waveform keyboard focus and leaving later unrelated renders' scroll positions alone. A shared boundary is growth-only: a later `end` carries the next cue's `start`, an earlier `start` carries the previous cue's `end`, and any shrink leaves the neighbor untouched so a gap opens. Abutment is captured at pointerdown from the saved lines, so a non-abutting drag cannot become shared when it reaches a neighbor. Numeric edits and selected-range changes update the waveform immediately; decoded audio duration is the media axis; playback guards stop or rebind when the selected range changes. **+ Add line** uses one pure placement helper for button availability and insertion, fits up to 1 second into the playhead's empty gap, and marks the new cue with its own unsaved state. Stable draft IDs preserve candidate/UI identity during client renumbering. `save_lines` accepts old-cue `source_index` identities plus `null` for additions, rebuilds indexed word segments in new order, remaps manual history/warnings, writes an empty `manual_unverified` segment for the addition, and retains revision checks and atomic rollback. Saved-cue deletion remains out of scope.

Verification: 292 Python tests and 7 subtests; 243 affected JavaScript tests covering pure boundary/pan/window/new-line-placement helpers and panel integration, including insertion/removal, stable source identities, candidate remapping/guards, blank-text rejection and post-save refinement. Real Chromium verification passed for playback, selection, keyboard focus, 1024× zoom with a long selected line, growth-only and independent edits, direct slider input, pan buttons, Shift+wheel, cue-list reveal, and add → blank-save rejection → unsaved removal → re-add → lyric entry → Save. The browser checked 22 resulting cues, contiguous word-segment identities, the new empty `manual_unverified` segment, and preservation of subsequent word timings. The disposable project was removed. The browser ran in a transient 4 GiB cgroup with no swap and peaked at 922.2 MiB.

Test-safety record: a failed test originally clicked within the selected handle's 8 px reach, inserted at the wrong place, then passed a cyclic fake-DOM node to an absence assertion; Node's diagnostic formatter caused runaway allocation. Fake-DOM absence assertions are now booleanized. Node suites were rerun with address-space/heap/CPU limits, and the exact add/remove tests complete in milliseconds. The design detector reports no issues and `git diff --check` passes.

## Verification required

- Full-song rendering and zoom preserve the correct time ranges.
- Horizontal panning only moves the visible window: the pan buttons step a quarter of the span, the range maps visible start 0 to duration-visibleSpan, Shift+wheel and horizontal trackpad pan, and zoom 1 hides/disables the controls. Panning never changes lines, the draft or the selected line, never seeks or stops playback, and a manual pan survives routine re-renders while selecting a line or Full song resets it.
- Every SRT line is visible and selectable, including lines without candidates.
- Playback starts at the selected range and playhead time is correct across sample rates/channels.
- Growth-only shared edits: an abutting `end` dragged later moves the next cue's start, and an abutting `start` dragged earlier moves the previous cue's end; exactly two lines change and all others are preserved.
- Shrinking an abutting boundary leaves the neighbor unchanged and opens a gap; a non-abutting gesture never becomes shared, even after repeated movement reaches the neighbor.
- Non-abutting edits do not move the neighbor.
- Save/export, revision conflicts, and accepted-history behavior remain correct.
- No accidental scene apply, render, or main-audio change.
- Keyboard-only navigation and real browser playback/drag E2E pass.
