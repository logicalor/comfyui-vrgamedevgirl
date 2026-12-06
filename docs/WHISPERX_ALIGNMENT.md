# Optional WhisperX alignment candidates

Timing Stems refinement has two engines:

- **Stable-ts (Whisper)** — the default and existing path. It transcribes a padded crop with the selected
  Whisper checkpoint and maps the result back onto the song.
- **WhisperX (wav2vec2 phoneme)** — optional. It *aligns* the exact saved lyric text of one line on the
  prepared crop with a wav2vec2 phoneme model. It does not transcribe, does not use the selected Whisper
  checkpoint, and does not diarize. It returns **review candidates only**; nothing is written until the
  person accepts a candidate.

WhisperX is useful on a singing stem where Stable-ts global/local timings drift: on suitably narrow
crops the phoneme alignment gives word scores and usable times, but on a contaminated crop it can lock
onto an earlier phrase. That is why a candidate is never auto-applied and every candidate has its own
**Accept** and **Reject** button.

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
in the stem timing's `refinements` record. **Reject** only drops the candidate in the panel and does not
call the server or touch the SRT. After accepting one of several candidates, the panel re-prepares each
remaining unchanged candidate through `refine_prepare`, giving it a fresh SRT revision and crop token
without rerunning its WhisperX alignment. A candidate whose own cue changed is rejected for regeneration
instead of being rebound.

## Tests

`tests/test_builder_timing_stems.py` covers the lazy/unavailable helper, the candidate conversion and
score warnings, the no-mutation guarantee, Accept through the existing binding, and score preservation.
`node --test tests/timing_stems.cjs` covers the engine/payload helpers, candidate notice, and
Accept/Reject semantics. These are unit tests: no real WhisperX run, no model download and no video
render.
