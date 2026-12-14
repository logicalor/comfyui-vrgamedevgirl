# Optional WhisperX alignment candidates

Timing Stems refinement has two engines:

- **Stable-ts (Whisper)** — the default. It transcribes a padded crop with the selected Whisper checkpoint
  and maps the result back onto the song. It also returns a **review candidate**, not a silent direct
  apply: manual Accept is the only write path (through the existing refinement writer) and Reject discards
  only the candidate.
- **WhisperX (wav2vec2 phoneme)** — optional. It *aligns* the exact saved lyric text of one line on the
  prepared crop with a wav2vec2 phoneme model. It does not transcribe, does not use the selected Whisper
  checkpoint, and does not diarize. By default it returns **review candidates only**: manual candidates
  are the default path, and nothing is written until the person accepts a candidate. The separate
  off-by-default auto-accept paths described below use the same backend quality gate to apply only
  candidates that pass it; they never approve timing or render.

WhisperX is useful on a singing stem where Stable-ts global/local timings drift: on suitably narrow
crops the phoneme alignment gives word scores and usable times, but on a contaminated crop it can lock
onto an earlier phrase. Manual candidates therefore keep their own **Accept** and **Reject** buttons; the
optional quality-gated auto-accept path is the only way a candidate is applied without a click.

## Install (keep the existing torch stack)

The current environment uses ROCm torch 2.14 / torchaudio 2.11. WhisperX's package metadata pins older
torch/torchaudio builds, so a normal install can replace the working stack. Install WhisperX **without
dependencies**:

```bash
pip install --no-deps whisperx==3.8.6 nltk
```

The alignment-only experiment succeeded with exactly that command in an isolated target, using the
existing `torch`, `torchaudio`, `transformers`, `numpy` and `pandas`. Do not add a plain `whisperx` line to
`requirements.txt`; `requirements-whisperx.txt` only documents the pinned version and this constraint.

If the package is missing the panel still works: Stable-ts remains the default and the WhisperX engine
reports that it is not installed with this install hint.

## Model and first use

The default alignment model is `WAV2VEC2_ASR_BASE_960H` (English) on CPU. The first WhisperX alignment
downloads the wav2vec2 model (torchaudio/Hugging Face) into the model directory and may need network
access, and WhisperX's Punkt tokenizer data downloads on first use as well.

Environment variables:

| Variable | Default | Meaning |
| --- | --- | --- |
| `VRGDG_WHISPERX_DEVICE` | `cpu` | torch device for the alignment model, for example `cpu` or `cuda:0`. |
| `VRGDG_WHISPERX_MODEL_DIR` | torchaudio cache | Directory for the downloaded alignment model. |

Models are cached per language/device/model/model-directory behind a lock, so concurrent first requests
load once.

## What a candidate contains

`POST /vrgdg/music_builder/timing_stems/refine_whisperx` prepares the crop through the existing
`prepare_refine_crop` (source hash, SRT revision, unique crop token/content hash) and returns **all**
prepared fields plus:

- `old` and `candidate` full-song `start`/`end`, with `start_delta`/`end_delta`.
- Every aligned word with its full-song time, local crop time and `score`.
- `word_scores`, `mean_word_score`, `min_word_score` and `dropped_words`.
- `auto_acceptable` (boolean) and `quality_reasons` (list): the backend quality gate's decision for
  automatic acceptance. Empty reasons with `auto_acceptable: true` means the candidate may be accepted
  without review; a non-empty list means it must be held for manual Accept or Reject.
- `crop_selection` (always present): `enabled`, `method` (`silero`/`energy`/`none`), `confident`,
  `changed`, the selected `local` (crop-relative) and `full_song` range, the actual `alignment` window,
  `detected_sections` and `warnings`. With the checkbox off, `enabled` is false and the whole crop is used.
- `selection_quality_reasons` (list): the VAD selection uncertainties. They are also merged in front of
  the acoustic reasons in `quality_reasons`, and any entry forces `auto_acceptable: false`.
- Warnings for low word scores (below 0.5), very low scores (below 0.3), a low mean (below 0.6), empty or
  missing words, a text mismatch, or words outside the crop.
- A `conflicts` entry when the candidate moves more than 0.15 s.
- `engine`, `alignment_model`, `device`, `language`, `model_metadata`, `estimated: true`, `exact: false`.
- `payload`: a Stable-ts-compatible local transcript (crop-relative) that the existing
  `apply_refine_result` can apply later. Nothing in the SRT, word payload, manifest, review state or
  approval changes while a candidate is being produced.

**Accept** posts the candidate's prepared binding fields and `payload` to the existing
`refine_apply` route, so the same source-hash, SRT-revision, crop-token and crop-hash checks apply. The
existing writer remains the only mutation; accepting a candidate marks any approval that used the stem
stale, so it must be reviewed and approved again. Word scores are kept in the refined word payload and
in the stem timing's `refinements` record. An Accept that requested `require_quality` also sends
`selection_quality_reasons`, and `apply_refine_result` refuses the write when any are present; a manual
Accept sends them for the record but ignores the auto-only hold. **Reject** discards the candidate and
asks the server to delete only its prepared review crop through
`POST /vrgdg/music_builder/timing_stems/review_crop/delete` (same project/stem/line/crop-token/crop-SHA
binding and realpath containment as `review_audio`); it never touches the SRT, word payload, manifest,
approval or any audio. Dismissing or replacing a candidate disposes of its crop the same way. An
accepted candidate stays in the panel as read-only history: playback, seek and zoom remain available,
but its applied range cannot be edited or accepted again. After accepting one of several candidates, the
panel re-prepares each remaining unchanged candidate through `refine_prepare`, giving it a fresh SRT
revision and crop token without rerunning its WhisperX alignment. A candidate whose own cue changed is
rejected for regeneration instead of being rebound.

For a less granular workflow, enable **Auto-accept quality-passing WhisperX candidates after getting them**.
This is off by default. Each candidate is aligned, then checked against the backend quality gate before
the next line is prepared; a candidate that passes is accepted through the same writer, so every new
candidate uses the current SRT revision and a full-song run needs no batch rebinding. A candidate that
does not pass is **held**, not applied: it stays in the panel for manual Accept or Reject, its quality
reasons and warnings are shown, and its generated cue is left unchanged. Alignment or apply failures are
reported separately as failed and remain visible. Auto-accept does not approve timing, apply scenes, or
render. All accepted timings remain estimated and still require review and reapproval.

The quality gate is computed in `builder/timing_stems.py` (`assess_alignment_quality`), not trusted from
the panel. A candidate is only auto-accepted when every word carries a usable score, the mean word score
is at least 0.60, no word scores below 0.30, every word has a positive duration, the word count and text
match the saved line, and WhisperX dropped no words. One word in the 0.30-0.49 range stays a review
warning while the mean is at least 0.60, so a candidate with mean 0.624 and lowest 0.484 may pass. A long
internal gap between words is not a reason on its own because a sung line may legitimately pause. The
same check runs in `apply_refine_result` when the request sets `require_quality`, so a caller cannot
bypass it by claiming a low-confidence candidate is acceptable. Candidate warnings are sent with Accept
and merged into the apply response, the stem timing warnings and the refinement record, together with the
mean and lowest word score.

The separate **Auto-refine all lines with WhisperX after generation (quality-gated)** switch beside
**Whisper model** runs this linear align, gate and accept flow over every generated line with 0.5 s
padding. It is also off by default. A held line stays in the panel for review with its generated cue
unchanged; a failed line keeps its generated cue and is included in the summary. The summary reports
accepted, held and failed lines separately and never claims that every line was improved.

## VAD/energy-guided crop selection (opt-in)

The **Use VAD/energy-guided crop selection for WhisperX** checkbox beside **Whisper model** is off by
default and applies to manual candidates and to both auto paths. When enabled, the server runs Silero VAD
on the *unchanged* prepared crop and asks WhisperX to align only the most likely vocal region plus a
small 60 ms context pad inside the original crop. The prepared crop file, its hash, the cue binding and
the SRT revision are exactly the same as without the checkbox; only the transcript window handed to
WhisperX changes. WhisperX adds the window start back to every word time, so the candidate's word times
remain relative to the original crop and the existing apply checks are untouched.

Selection is deliberately conservative. Overlap with the old cue's crop-local interval decides first,
then nearest centre, then RMS energy:

- exactly one plausible speech region, or one region that clearly dominates the old cue's overlap, is
  **confident** and narrows the alignment window;
- several similarly overlapping regions, no detected regions, weak detection (only very short blips) or
  no clear nearest region are **uncertain**: the full original crop is aligned for manual review and the
  candidate carries `selection_quality_reasons` that always make `auto_acceptable` false;
- an energy/RMS fallback may describe a region when VAD finds nothing, but it is never confident.

The candidate response adds `crop_selection` (`enabled`, `method`, `confident`, `changed`, `local` and
`full_song` selected range, the actual `alignment` window, `detected_sections`, `warnings`) and
`selection_quality_reasons`. Selection reasons are merged in front of the acoustic reasons in
`quality_reasons`, so `assess_alignment_quality` holds the candidate. The auto paths send
`selection_quality_reasons` with `require_quality`; `apply_refine_result` rejects them before any write,
in addition to re-checking the acoustic gate. A manual Accept ignores these auto-only holds, as before.

Silero VAD and torch are imported lazily (no torch import at Builder module import), on CPU, with one
cached model behind a lock. The crop is decoded to 16 kHz mono with `ffmpeg` into a plain float list. The
package is not installed by this pack and the small Silero model downloads on first use; install it
without dependencies so the working torch stack is kept:

    pip install --no-deps silero-vad

VAD can be wrong on singing (breaths, sustained notes and mixed backing vocals), so a confident selection
is still only a candidate improvement, never an approval or an automatic apply.

## Tests

`tests/test_builder_timing_stems.py` covers the lazy/unavailable helper, the candidate conversion and
score warnings, the no-mutation guarantee, Accept through the existing binding, and score preservation.
It also covers the opt-in VAD selector: pure region selection and ambiguity/no-region decisions, lazy
imports and model caching, the narrowed alignment window with original-crop-relative word times, the
unchanged crop/hash, and the uncertainty hold before writes. The review routes are covered by
manifest-binding resolution, token/hash mismatch, traversal and symlink-escape rejection, and crop
disposal (`delete_review_crop`: one valid delete, a mismatched token or hash, a second delete not found,
and a rejected escape deleting nothing). `node --test tests/timing_stems.cjs` covers the engine/payload
helpers, candidate notice, VAD payload/notice fields, and Accept/Reject semantics.

The Python suite runs against a fake aligner and a fake VAD module: no model download and no video
render. Real WhisperX and Silero VAD runs were performed separately on singing stems during
calibration, and the audio-review workspace was verified in a real browser (playback, edits and a
disposable-project Accept); see `docs/TIMING_STEMS_AUDIO_REVIEW.md`.
