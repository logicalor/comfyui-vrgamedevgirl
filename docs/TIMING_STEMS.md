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

## 3. Generate an estimated SRT

Click **Generate timing** for a stem. Builder uses the existing stable-ts workflow. **large-v3** is the default; you can also choose **large-v2**, **medium**, **small**, **base**, or **tiny** for a particular generation. The selected model is stored with that result. Builder saves:

- The generated SRT and word timings
- Source hash, duration, sample rate and generation settings
- Review status and any generation error

### Optional Stable-ts gap adjustment

The reference-lyrics section has an opt-in **Adjust gap timings with Stable-ts** checkbox, a duration threshold (0-1, default 0.75) and a one-section option. When enabled, Stable-ts replaces segment timestamps with detected nonspeech sections. This is still an estimate, depends on the quality of those detected gaps, and is never exact. The checkbox is off by default, applies only to the next generation or refinement, and its settings are stored with that result. It is never applied retroactively to timing that already exists.

Generated timing is always labelled **estimated**, never exact. Instrumental stems may produce no vocal timing; Builder reports that instead of inventing an SRT.

### Refine selected lines

Each stem with saved timing has a **Refine selected lines** box. Enter one or more 1-based SRT line numbers (`2, 5-7` works), choose a padding from 0.25 s to 1.0 s (default 0.5 s), and click **Refine selected lines**. Each selected line is cropped from the stem audio with the chosen padding, transcribed separately with the current Whisper model and that line's exact saved text, then mapped back to the full-song timeline. The optional gap adjustment is available for refinement too and is also off by default.

**Refinement engine** also offers **WhisperX (wav2vec2 phoneme)**, an optional alignment-only engine. It aligns the exact saved lyric text of each selected line on its prepared crop with `WAV2VEC2_ASR_BASE_960H` on CPU (device and model directory can be set with `VRGDG_WHISPERX_DEVICE` / `VRGDG_WHISPERX_MODEL_DIR`). It does not transcribe and does not use the selected Whisper checkpoint. It returns **review candidates** instead of applying anything: each candidate shows the old vs candidate full-song timing, every word's time and score, and score warnings. **Accept** sends the candidate through the existing refinement writer (so the normal source/SRT/crop binding checks and the stale-approval rule still apply); **Reject** discards only the candidate and changes nothing. A candidate is never applied automatically. WhisperX is not installed by this pack; see [WHISPERX_ALIGNMENT.md](WHISPERX_ALIGNMENT.md) for the no-deps install that keeps the existing torch stack.

Only the selected cue is replaced in the stem SRT, and only that line's segment is merged into the stored word payload; every other line is kept. Builder rejects a result whose source hash or text does not match the selected line, whose saved SRT or selected cue changed while the transcription was queued, or whose timing falls outside the prepared crop. Each preparation gets its own crop file and content hash, so preparing another line cannot overwrite one still being transcribed. A difference over 0.15 s is reported as a warning/conflict for review. Refining a line marks any approval that used that stem stale, so review and approve the timing again. Approval and refinement take a shared per-project lock, and approval re-reads the sources before saving so it cannot approve timing that changed while it was open. If any refinement write fails, the previous SRT, word payload and approval state are restored. Review, apply and commit also re-check the audio of every stem named by the approval, so a stem edited on disk after approval is refused rather than applied. The main audio is never changed.

## 4. Review and approve

- Use **Review / edit SRT** to inspect or correct the text and timestamps.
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

## Important behavior

- The approved SRT is hash-checked before use. External edits require re-approval.
- Cues beyond the main audio duration are rejected rather than silently trimmed.
- A failed or stale session save stops the apply and restores the previous UI state; success is not reported until the session and SRT both save successfully.
- Realign does not split or merge scenes. If cue and scene counts differ, create scenes instead or adjust the timing first.
- A cleared draft cannot be finalized. Render a new draft or render the scene normally.
- An explicit video restore clears the timing-invalidation flag, but does not restore an old active draft.
