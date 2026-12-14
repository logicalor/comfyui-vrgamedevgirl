# Timing Stems quick guide

Use timing stems when the full mix is difficult for the lyric aligner. A lead-vocal stem often produces a better estimated SRT. The main audio is not replaced: it remains the render and final-mix source. No atmosphere or mood analysis is performed.

## 1. Load the main audio and lyrics

Load the project audio as usual, and put the reference lyrics in Line Mapping. Those same lyrics are used for every timing stem.

## 2. Add timing stems

In a Singing or Story Mode project, open **Timing Stems** in the toolbar. For each stem:

1. Choose **Add timing stem**.
2. Give it a label and a role: **Lead vocal**, **Backing vocal**, **Instrumental**, or **Other**.
3. Upload an audio file or reuse audio already in the project.

Replacing a stem with the same label and role requires the **Replace** checkbox. Existing timing and approvals become stale when their source audio changes.

To clear the active set, use **Clear Timing Stems…** and then **Confirm clear — move to backup**. The active `project_audio/timing_stems/` folder is moved to a unique backup under `project_audio/timing_stems_backups/`, so nothing is permanently deleted. The panel and Builder session return to an empty Timing Stems state. Main audio, `builder_segments.srt`, applied scene boundaries/content and rendered media are not changed. Clearing is disabled during generation or refinement.

## 3. Generate an estimated SRT

Click **Generate timing** for a stem. Builder uses the existing stable-ts workflow. **large-v3** is the default; you can also choose **large-v2**, **medium**, **small**, **base**, or **tiny** for a particular generation. The selected model is stored with that result. Builder saves:

- The generated SRT and word timings
- Source hash, duration, sample rate and generation settings
- Review status and any generation error

### Optional Stable-ts gap adjustment

The reference-lyrics section has an opt-in **Adjust gap timings with Stable-ts** checkbox, a duration threshold (0-1, default 0.75) and a one-section option. When enabled, Stable-ts replaces segment timestamps with detected nonspeech sections. This is still an estimate, depends on the quality of those detected gaps, and is never exact. The checkbox is off by default, applies only to the next generation or refinement, and its settings are stored with that result. It is never applied retroactively to timing that already exists.

Generated timing is always labelled **estimated**, never exact. Instrumental stems may produce no vocal timing; Builder reports that instead of inventing an SRT.

### Refine selected lines

Each stem with saved timing has a **Refine selected lines** box. Enter one or more 1-based SRT line numbers (`2, 5-7` works), choose a padding from 0.25 s to 1.0 s (default 0.5 s), and click **Refine selected lines**. Each selected line is cropped from the stem audio with the chosen padding, transcribed separately with the current Whisper model and that line's exact saved text, then mapped back to the full-song timeline. Stable-ts refinement returns a **review candidate** too, exactly like WhisperX: nothing is applied by the workflow. The candidate shows the old vs candidate full-song timing and every word's time, and is accepted or rejected line by line. **Accept** sends it through the existing refinement writer (so the normal source/SRT/crop binding checks and the stale-approval rule still apply); **Reject** discards only the candidate and changes nothing. The optional gap adjustment is available for refinement too and is also off by default.

**Refinement engine** also offers **WhisperX (wav2vec2 phoneme)**, an optional alignment-only engine. It aligns the exact saved lyric text of each selected line on its prepared crop with `WAV2VEC2_ASR_BASE_960H` on CPU (device and model directory can be set with `VRGDG_WHISPERX_DEVICE` / `VRGDG_WHISPERX_MODEL_DIR`). It does not transcribe and does not use the selected Whisper checkpoint. By default it returns **review candidates** instead of applying anything: each candidate shows the old vs candidate full-song timing, every word's time and score, and score warnings. **Accept** sends the candidate through the existing refinement writer (so the normal source/SRT/crop binding checks and the stale-approval rule still apply); **Reject** discards only the candidate and changes nothing. The optional **Auto-accept quality-passing WhisperX candidates after getting them** checkbox aligns each candidate, accepts only the ones that pass the backend quality gate, and holds low-confidence candidates in the panel for manual Accept or Reject; it is off by default and reports accepted, held and failed lines separately. It does not approve timing, apply scenes, or render. The separate **Use VAD/energy-guided crop selection for WhisperX** checkbox (beside **Whisper model**, also off by default and applying to manual candidates and both auto paths) narrows WhisperX's alignment window to the most likely vocal region of the unchanged prepared crop using Silero VAD (CPU), plus a 60 ms context pad; word times stay relative to the original crop. It is conservative: several similarly overlapping regions, no detected speech, weak detection or no clear nearest region mark the selection uncertain, the full original crop is aligned, and the candidate is never auto-accepted. Silero can be wrong on singing, so review every candidate. The first use needs the optional `silero-vad` package (install with `--no-deps`) and downloads its small model. The separate **Auto-refine all lines with WhisperX after generation (quality-gated)** switch beside **Whisper model** runs this linear align, gate and accept flow over every generated line with 0.5 s padding; it is also off by default. A held or failed line keeps its generated cue, and the summary never claims every line was improved. WhisperX is not installed by this pack; see [WHISPERX_ALIGNMENT.md](WHISPERX_ALIGNMENT.md) for the no-deps install that keeps the existing torch stack.

Only the selected cue is replaced in the stem SRT, and only that line's segment is merged into the stored word payload; every other line is kept. Builder rejects a result whose source hash or text does not match the selected line, whose saved SRT or selected cue changed while the transcription was queued, or whose timing falls outside the prepared crop. Each preparation gets its own crop file and content hash, so preparing another line cannot overwrite one still being transcribed. A difference over 0.15 s is reported as a warning/conflict for review. Refining a line marks any approval that used that stem stale, so review and approve the timing again. Approval and refinement take a shared per-project lock, and approval re-reads the sources before saving so it cannot approve timing that changed while it was open. If any refinement write fails, the previous SRT, word payload and approval state are restored. Review, apply and commit also re-check the audio of every stem named by the approval, so a stem edited on disk after approval is refused rather than applied. The main audio is never changed.

## 4. Review and approve

- Use **Timing lines** to open the full-song visual editor. The waveform shows every saved cue and its state. Select a line to play or edit it, zoom as needed up to **1024×**, and use the detail panel for lyric text, boundaries, candidates, and audio review. At close zoom a long line can extend beyond the viewport; pan to reach its handles. Selecting a line in the waveform scrolls its highlighted cue-list row into view without taking keyboard focus. To add a cue, click empty waveform space in a gap and choose **+ Add line**. Builder fits a draft cue of up to 1 second into that gap without moving existing lines, selects it, and focuses its lyric field. It is marked **New — not saved** and has no aligned words. Blank lyrics cannot be saved; **Remove new line** cancels only the unsaved addition. **Save SRT** writes the complete list with each old cue's original `source_index` and `null` for the addition, preserving old word timings and candidate identity through renumbering. The new word segment is explicitly `manual_unverified` with an empty word list; adding and saving never run alignment. Above zoom 1, **Pan left**, **Pan right** and the **Waveform horizontal scroll** slider move the visible window across the full song (each button press moves a quarter of the window, and the slider jumps straight to its position); Shift+wheel or a horizontal trackpad swipe also pans. Panning only moves the view, never the cues, the draft, the selected line or the playhead. Selecting a line or **Full song** returns to following the selected line. Dragging a boundary edits the draft only; **Save SRT** writes it. Abutting lines (touching within 1 ms) move together only when the dragged line grows: a later end carries the next line's start, and an earlier start carries the previous line's end. Shrinking a line leaves its neighbor exactly where it was, so a gap opens at the old shared boundary; independent lines are unaffected. The pair is decided from the saved lines when the drag starts, so a non-abutting drag never becomes shared. **Refine selected** uses the checked lines and current engine/padding; there is no whole-SRT textarea or separate refinement panel.
- Use **Save SRT** to write the complete edited list against its original revision. Saves are transactional and preserve or explicitly flag affected word timings; stale revisions are rejected rather than overwriting newer work. Use **Export SRT** to download the currently saved SRT without applying scenes or rendering.
- Choose a default source and, when useful, select a different source for individual lyric lines.
- All stems used together must have the same reference lyrics and compatible cue text/count.
- Click **Approve this timing**.

Editing or regenerating a used stem makes its approval stale. Review and approve it again before applying. Applying is not possible while a source is stale or its audio hash has changed.

## 5. Preview and apply

Choose an apply mode and click **Preview apply**:

- **Create scenes from the approved SRT** replaces the base timeline after confirmation.
- **Move existing scene boundaries onto the approved SRT** keeps scene prompts, references and media, and requires one approved cue per existing base scene.

The preview shows word-splitting conflicts, overlay replacement, audio-duration errors and any videos/drafts that will be invalidated. Read and acknowledge the relevant warnings before applying.

Realigning a rendered scene invalidates its active video and any active pass-1 draft so the old timing cannot be reused. Media and history are preserved; the scene needs a fresh render. Custom scene audio moves with the scene start. Overlay clips are preserved during realign and replaced only in Create mode with acknowledgement.

## LLM scene planner moved to Line Mapping

Timing Stems is now timing generation, review and approval only. The LLM SRT Scene Planner lives in **Line Mapping → Step 1 → Option 3: Approved SRT (Timing Stems)**. Ordinary **Option 4: Import SRT file** remains a separate file-import path. See [LLM_SRT_SCENE_PLANNER.md](LLM_SRT_SCENE_PLANNER.md).

## Important behavior

- Refinement preferences are saved in the project session as `timing_stem_settings`: refinement engine, padding, Whisper model, auto-refine, auto-accept, VAD guidance, and gap options. They survive panel closure and full ComfyUI reloads. Candidates, accordions, selections, and operation state remain panel-local.
- The approved SRT is hash-checked before use. External edits require re-approval.
- Cues beyond the main audio duration are rejected rather than silently trimmed.
- A failed or stale session save stops the apply and restores the previous UI state; success is not reported until the session and SRT both save successfully.
- Realign does not split or merge scenes. If cue and scene counts differ, create scenes instead or adjust the timing first.
- A cleared draft cannot be finalized. Render a new draft or render the scene normally.
- An explicit video restore clears the timing-invalidation flag, but does not restore an old active draft.

## Audio review workspace

All candidate outcomes appear as collapsed accordions. The summary shows the line number and lyric, candidate full-song range, available mean/minimum word scores, and **Review suggested**, **Ready to accept**, **Accepted**, or **Alignment failed** as appropriate. Expand one candidate to reach its actions and diagnostics. Pending/held candidates keep **Accept**, **Reject**, and **Review audio**. Accepted candidates stay as history with **Review audio** and **Dismiss**; Dismiss hides only the panel entry and never undoes timing. Failed entries show **Dismiss** and a collapsed error log. Verbose diagnostics live in an independent disclosure, collapsed by default. Expansion and log state survive routine updates; replacing or dismissing a candidate resets its state.

Click **Review audio** on a candidate to open the inline waveform reviewer. It shows the prepared crop in full-song time, old and candidate ranges, read-only word markers/scores, VAD selection when present, and a moving playhead. Use **Play edited range**, **Play whole crop**, Loop, zoom, click-seek, or the numeric start/end fields, nudge buttons and waveform handles. **Cancel edits** restores the original candidate range. **Close review** keeps the candidate and current edits; **Reject candidate** discards it and asks the server to delete only its prepared review crop (never the SRT, word payload, manifest or any audio). Collapsing the candidate stops playback; re-expand and click **Review audio** to reopen it without autoplay. Accepted-history review is editable too: the same start/end fields, nudges, handles, Cancel and playback are available, and **Apply edited timing** saves the new range through the normal SRT line save (`save_lines`, with the current revision), never a second refinement. The accepted entry stays as history and is not marked for re-prepare. Crop bounds come from the original prepared candidate, so an edit does not invalidate later waveform review.

**Accept reviewed candidate** applies the edited crop-local payload through the normal transactional refinement writer and makes any approval stale. Manual review may override an automatic quality hold; the quality reasons and scores remain in the refinement record. No scene timing is applied and no video is rendered. See [TIMING_STEMS_AUDIO_REVIEW.md](TIMING_STEMS_AUDIO_REVIEW.md) for the scope, route security and browser verification.
