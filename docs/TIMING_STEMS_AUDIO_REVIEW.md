# Timing Stems audio-review workspace

The audio-review workspace lets a reviewer listen to a WhisperX candidate's own prepared crop, adjust
only that line's start/end, and then Accept or Reject it inside **Timing Stems**. It exists because
WhisperX auto-refinement holds low-confidence candidates instead of applying them, and SRT timestamps
plus word scores alone do not give enough evidence to accept, reject or correct a lyric boundary.

## Scope

- **Audio view:** the candidate's prepared crop, labelled in full-song time, with optional surrounding
  context. The full-song waveform is not loaded.
- **Editing:** line start/end only, using numeric fields, small nudges and waveform handles. Word
  timings and scores are read-only evidence; word-boundary editing stays out of scope.
- **Accept rule:** after listening/editing, a manual Accept may override the automatic quality hold.
  Quality reasons and scores remain visible and are retained in refinement history. Auto-accept still
  enforces the quality gate.
- A token-validated Timing Stems audio and peaks route; no arbitrary-path audio route.
- The actual crop-local candidate payload used by Accept is amended, not only the displayed range.
  Line-boundary edits do not rewrite word timings.
- Playback and audio/animation resources are released on close, candidate changes and panel rerenders.
- No candidate persistence across panel closure, no full-song/multitrack editing, no scene apply, no
  automatic approval, no video rendering and no main-audio changes.

The existing range-playback guards in `lyric_review.mjs`, canvas/time-ruler patterns in
`timeline_view.mjs`, compact scrubber behavior in `lyric_mapping.mjs` and peak extraction in
`builder/audio.py` are patterns, not drop-in components; the workspace is a separate module with its
own lifecycle.

## User experience

When a candidate is held for manual review, the reviewer can open an inline playback panel that
provides:

- A waveform of the timing-stem crop with a clear time axis.
- Play, pause, stop, seek and optional loop controls.
- A playback cursor that moves across the waveform.
- Zoom and scrolling for short lyric lines and word-level inspection.
- The existing cue range and the candidate's refined range, visually distinguished.
- Word boundaries, word text and WhisperX scores where available.
- Playback restricted to the review range, with an option to hear surrounding context.
- Accept and Reject actions that preserve the quality-gate semantics.

Before accepting, the reviewer may amend the line start/end with numeric fields, small time nudges or
waveform handles, then play the amended range immediately. Only a validated save reaches the existing
transactional writer; word markers are never dragged, and word times follow the backend's normal
shift/scale semantics when a line range changes. The resulting timing is reviewed and approved as usual.

Accepted candidates remain visible as history, and their audio review is editable too: the same line
start/end fields, nudges, drag handles, Cancel edits and playback as a pending candidate are available.
Its explicit **Apply edited timing** action saves the edited range through the normal SRT line save
(`save_lines` with the current revision), not through `refine_apply`, so it never creates a duplicate
refinement or a second WhisperX/Stable-ts accept. The entry stays accepted history (it is never marked
for lazy rebind), and Cancel restores the applied range for the current editing session. Pending, held
and failed entries keep their own status and actions, so history and live candidates are never confused.

## Timing and media safety

- The timing stem supplies review audio only. The uploaded main project audio remains the authoritative
  render/final-mux source.
- Audio review never renders video, applies scenes, changes scene content or approves timing
  automatically.
- Candidate and edit operations retain the existing source-audio hash, SRT revision, exact cue and crop
  bindings.
- If the source or cue changes while the panel is open, saving is refused and the candidate must be
  regenerated.
- Manual edits remain estimated and make any prior approval stale.
- Existing transactional writes and per-project locking apply to accepted edits.
- No audio is sent to an external review service.

## Implementation

The v1 component is `web/music_video_builder/timing_audio_review.mjs`, integrated into candidate cards
in `timing_stems.mjs`. `GET /vrgdg/music_builder/timing_stems/review_audio` serves only a
manifest-selected, token/hash-validated WAV crop; `POST /vrgdg/music_builder/timing_stems/review_peaks`
uses the same resolution and returns bounded waveform data. Neither route accepts a path and both use
realpath containment. `POST /vrgdg/music_builder/timing_stems/review_crop/delete` reuses the identical
project/stem/line/crop-token/crop-SHA resolution to delete only that one prepared crop when a candidate
is rejected, dismissed, replaced or its panel is closed; it never deletes the manifest, SRT, word
payload, approval or any audio.

In the browser, Web Audio decodes and plays the crop; a canvas or inline SVG draws the waveform,
ranges, word markers and playhead. Monotonic browser time is mapped to the audio timeline for the
playhead. Audio nodes, animation frames, timers and object URLs are explicitly released when the panel
closes or the candidate changes. The peaks request carries the original crop bounds and validates them
against the decoded duration, so an accepted edit does not break later waveform review.

## Verification performed

Browser verification covered no autoplay, whole-crop and edited-range playback, playhead progression,
pause/stop, looping, zoomed peak alignment, numeric edits, drag handles, first-click Cancel after
focused edits, parent rerenders during playback, close cleanup, and Reject with unchanged
SRT/word/manifest hashes. A disposable-project browser Accept verified that a focused numeric edit was
flushed into the real crop-local payload and saved with WhisperX scores and `needs_review` state.
Component-level visual inspection covered the waveform, ranges, time ruler, playhead, markers and
controls.

All candidate outcomes use one-open accordions with lyric, range, available scores and
pending/held/accepted/failed status in the summary. Pending and held candidates keep the existing
actions; accepted entries remain as history with **Review audio**, editable line start/end and
**Apply edited timing** (which saves through `save_lines`), plus Dismiss; failed entries expose a
collapsed error log. Verbose diagnostics live in an independently collapsed disclosure. Browser checks
confirmed summary content, one-open disclosure behavior, log toggling without playback restart, cleanup
on candidate collapse, manual reopen without autoplay, and Reject with unchanged timing. A separate
browser Accept confirmed retained accepted history, an editable accepted review whose Apply edited
timing calls `save_lines` with no second refinement, and Dismiss with no second write.

Real WhisperX and Silero VAD runs were performed on singing stems during calibration; the Python suite
itself uses a fake aligner and fake VAD module, and no video is rendered. Regression verification ran
the Python and JavaScript Timing Stems suites plus the design detector with no findings.

## Out of scope

- A full digital audio workstation or multitrack editor.
- Word-boundary editing, spectral analysis, atmosphere/mood analysis or video rendering.
- Automatic acceptance based on waveform appearance or playback.
- Changing the WhisperX quality thresholds or the crop-selection algorithm.
