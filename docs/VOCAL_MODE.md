# Measured vocal mode (singing vs. speaking) per timed vocal cue

**Status:** experimental, and now exercised against the real checkpoint. The provider adapter, the immutable
record store, cue-level measurement, the review panel and the Story Scene Plan integration are implemented and
covered by tests, and the pinned SMAD weights were run on CPU in an isolated `/tmp` environment (see *Verified
run against the real checkpoint* below). The Builder's default installation still has no manifest, so it keeps
reporting `PROVIDER_UNAVAILABLE` with the exact reason until an operator installs a sealed one. Nothing in this
document claims a quality result for real recordings.

## The question this answers

Per **approved timed vocal cue**, is the voice in the audio sung or spoken, and how much of that cue supports
the reading? The answer goes into the Scene Plan prompt so `story_slice` (what happens) and the `performance`
choice can start from measurement instead of a default.

It decides nothing by itself. The user's own performance choice wins, the approved lyric timing is the
authority for lyrics, and every unsupported case reports "no measurement" rather than a guess.

## The provider

[`duclvQ/smad`](https://huggingface.co/duclvQ/smad) is an 834k-parameter CRNN that labels a **4-second,
16 kHz mono** clip:

| id | label | meaning |
|---|---|---|
| 0 | `speech_noise` | spoken voice over non-music background |
| 1 | `speech_music` | spoken voice over a music bed |
| 2 | `singing_music` | sung voice over music |
| 3 | `none` | no human voice |

**The full mix is the source, never the vocal stem.** The speech classes are defined by what the voice is
mixed with and the sung class is "sung over music"; a separated stem has no music bed, so it is a
distribution the model was not trained on. The original audio is decoded to 16 kHz mono float PCM in memory
and never rewritten, moved or replaced.

### Verified against the published files, not the model card summary

Fetched from the model repository and reproduced exactly by the pinned runner:

* `config.json` publishes `temperature = 0.709507268312107` (not the rounded `0.7095`) plus
  `sample_rate 16000`, `segment_seconds 4.0`, `num_mels 80`, `n_fft 400`, and the `id2label` order above.
  `preprocessor_config.json` publishes `feature_size 80`, `hop_length 160`, `n_fft 400`,
  `sampling_rate 16000`, `segment_seconds 4.0`. Both files are pinned artifacts and both are checked.
* `modeling_smad.py` imports its config with a **relative import**
  (`from .configuration_smad import SmadConfig`). The runner therefore imports the pinned code as a package
  whose `__path__` is the verified code directory: only files whose SHA-256 the manifest declares are
  importable from it, and an unpinned `.py` file or a subdirectory in that folder is refused before any
  import.
* The pinned code directory is inspected before it is importable: every entry must be a **pinned `.py`
  file**. An unpinned `.py`, a compiled extension (`.so`/`.pyd`/`.abi3.so`), a data file or a subdirectory
  (including `__pycache__`) is refused, and bytecode writing is disabled (`sys.dont_write_bytecode = True`) so
  the verified artifact directory is never mutated with `.pyc` files a later run would have to trust.
* `SmadForAudioClassification` holds the input-scale buffers on its inner CRNN (`model.smad.feat_mean`,
  `model.smad.feat_std`) and normalises **inside** `forward`. The Builder feeds raw log-mel; it never
  applies that normalisation itself.
* `SmadFeatureExtractor.waveform_to_mel` is `librosa.power_to_db(melspectrogram(...)).T`: **default
  reference**, **time-major** (frames × 80 mels). The runner reproduces that exactly — no `ref=np.max`, no
  transposition mistake.
* `forward(input_features=...)` returns `SequenceClassifierOutput`; probabilities are
  `softmax(logits / temperature)` with the published temperature.

### Custom code is pinned and reviewed, never remote

The Hugging Face `AutoModel` path for this checkpoint loads its code only with `trust_remote_code=True`.
This adapter never sets that flag and refuses a manifest that asks for it. The manifest must instead list the
model's code files as `role: "code"` artifacts with their SHA-256 values **and** carry a
`provider.custom_code` block:

```json
"custom_code": {
  "pinned": true,
  "reviewed": true,
  "reviewer": "<who reviewed it>",
  "reviewed_date": "YYYY-MM-DD",
  "source": "<reviewed source + commit>",
  "training_data_position": "noncommercial"
}
```

The isolated runner verifies every hash, sets `HF_HUB_OFFLINE`/`TRANSFORMERS_OFFLINE`, then imports the
local code whose hash it just checked. Unreviewed, changed or fetched-at-runtime code cannot run.

### License position (read before any use beyond local research)

The published checkpoint and code are MIT. The training corpora are not:

* `MUSDB18-HQ` supplies both halves of `singing_music` under **CC BY-NC-SA-4.0 — non-commercial**;
* a crawled real-world training subset **carries no license grant**;
* the model card states that `87.95%` accuracy is an upper bound measured on its own synthetic mixer, not an
  estimate for real recordings.

The manifest's `license_audit` must declare the whole chain non-commercial and non-redistributable; a
manifest that claims otherwise is refused with `LICENSE_INVALID`.

## Measurement: cues first, whole scene second

Full-song windows are planned every second with a 4-second width and contain four seconds of real audio.
For each known vocal cue shorter than four seconds, the runner additionally extracts that exact interval
from the full mix and pads its end with silence to four seconds before inference. The original audio is
never changed. The accuracy of padded short cues has not been established. A full source shorter than four
seconds is still not supported.

The measured unit is the **approved timed vocal cue**. For each cue, over the windows that overlap its own
range, the Builder computes:

* **coverage** — the union of overlapping window support divided by the cue duration (overlapping windows
  are never double counted);
* **shares** — time-weighted probability mass per mode group (`sung`, `spoken`, `instrumental`);
* **confidence** — time-weighted mean top-class probability.

Then one decision, with an explicit status:

| status | meaning | performance hint |
|---|---|---|
| `ok` | one mode owns ≥ 60% of the covered time and mean confidence ≥ 0.45 | `singing` / `speaking` / `instrumental` |
| `low_confidence` | one mode owns ≥ 60% but mean confidence < 0.45 | the mode still applies |
| `mixed` | two modes each hold ≥ 20% and neither reaches 60% | **none** |
| `uncertain` | no mode reaches 60% | **none** |
| `insufficient_coverage` | less than 60% of the cue is covered by labelled windows | **none** |
| `short_section` | no padded result exists for this exact short cue; save timings and rerun analysis | **none** |
| `lyric_conflict` | the model says no voice, but the cue has lyric text; both are retained | `instrumental` (model result) |
| `incomplete` | the saved cue has no usable `vocal_start`/`vocal_end`, so it has no measurable range | **none** |
| `partial` | scene level: at least one of this scene's vocal cues has no usable result | **none** |

An empty hint means *no measurement*, never *instrumental*. Every threshold is part of the record identity,
so changing one produces a new analysis instead of silently reinterpreting a cached one.

A cue that begins or ends at a mode change inherits the 4-second bleed: the cue's share reflects whole
windows, so a cue straddling the change commonly reads `uncertain` rather than guessing a side. That is the
intended behaviour.

### Where cue timings come from

Cue sourcing is **independent of Audio Affect**. Two approved sources are used, in this order:

1. the Timing Stems `SourceSnapshot` (`scene_plan_store.load_planned_source`), whose cue times are **absolute
   timeline microseconds** and which validates the approval, its word snapshot, every stem hash and the
   approved SRT;
2. the saved Builder `lyric_cue_map`, whose times are **relative to their own scene**.

The saved cue map is read from the vocal fields only, with the scene offset applied:

```text
absolute vocal window = scene.start + cue.vocal_start … scene.start + cue.vocal_end   (seconds, scene-relative)
                        scene.start + cue.vocal_start_us … scene.start + cue.vocal_end_us  (preferred when present)
```

`cue.start` / `cue.end` are the **shot** bounds, not the voice, and are never used as a vocal window: a shot can
be longer than the line inside it. A vocal row with no usable `vocal_start`/`vocal_end` (missing, equal, or
reversed) is kept as **untimed evidence** (`status: "incomplete"`) rather than dropped or timed from the shot.
An `instrumental` row is a statement that nobody sings in that shot, so it is not a vocal cue.

### Timing provenance: approvals now record the mix

A **fresh** approval records the SHA-256 of the mix it was made against (`main_audio_sha256`, plus
`main_audio_size_bytes` and `main_audio_basename`) inside the immutable approval record, written last as the
commit marker. Safe checks around it:

* the hash is taken from the active main audio, never from a scanned file;
* it is re-read immediately before the manifest write, beside the existing "timing changed while approving"
  guard — a changed song aborts the whole approval (`The main audio changed while the timing was being
  approved…`) and no approval is written;
* if the audio cannot be read, the approval still saves **without** a fingerprint and returns a visible
  warning (`main_audio_provenance_warning`, also appended to `warnings`), because blocking the workflow on an
  unreadable file would be worse than an unverified approval. That approval is `unverified` for ever.

`build_source_snapshot()` carries both the fingerprint **and** `main_audio_duration_seconds` into the
snapshot's `approval` block, which is where `approved_cues()` reads them. Neither field is part of
`source_snapshot_hash()` (that hash is cue/audio content identity), so carrying them cannot make an otherwise
unchanged plan stale. Without the duration in the snapshot the legacy "made for different-length audio" guard
could never fire — the value was dropped by the snapshot's approval whitelist. Nothing upgrades an existing approval: an approval written before this field
existed has no fingerprint, stays `unverified`, and reading it never writes one back. The unverified reason
now says what to do — *"re-approve the timing with the song loaded: Timing Stems → Approve records the
audio's SHA-256. Existing approvals are never upgraded silently."*

That is the only path to a `verified` binding: persisted approval hash == current audio hash. Duration
mismatch still reports `stale`; duration equality still proves nothing.

### Binding: only what the persisted record can prove

The snapshot's own `audio.content_sha256` is computed from the **current** file when the snapshot is loaded
(`scene_plan_store._load_audio`), so comparing it to the current file proves nothing. It is never used as
proof here.

`lyric_binding` is built only from **persisted** facts:

| binding | how it is established | effect |
|---|---|---|
| `verified` | the **persisted approval** carries a main-audio SHA-256 (`main_audio_sha256` / `audio_sha256` / `main_audio_content_sha256`) and it equals the current audio's | cue evidence may complete a scene |
| `stale` | the persisted approval proves the audio changed: a persisted mix hash differs, or its recorded `main_audio_duration_seconds` differs from the current duration | **all cue evidence withheld** — the approval's cues and the saved cue map |
| `unverified` | cues exist but nothing ties their timing to the current bytes | results remain available to scene planning and Use; the provenance is reported |
| `none` | no approved timing of either kind | whole-scene measurement only |

**Approvals written before 2026-12-15 record no main-audio hash** — `approve_timing()` used to write only
the mix duration, the SRT, stem hashes and the per-stem `audio_source_hash` (the hash of the *stem file*, not
the mix). Fresh approvals now record it (see *Timing provenance* above). Two consequences, stated plainly
rather than papered over:

* an approval created before that change is **`unverified`**. Its model results can be used, but the source
  binding is not claimed to be verified; there is no migration or silent re-approval;
* the saved Builder `lyric_cue_map` is `unverified` too: the session records `audio_path` and a duration but no
  hash.

Duration is the one audio fact an approval persists. A **difference** proves the timing belongs to other audio
(`stale`, cues withheld); **equality proves nothing about the bytes**, so it never produces `verified`. A
replaced mix of the same length with untouched stems is therefore reported `unverified` — never `verified`,
and not falsely `stale` either.

If a future approval schema records the mix hash, the adapter already reads those keys, so the binding becomes
`verified` without inventing anything. Nothing in this slice writes an approval.

A **proven-stale approval withholds everything**: neither its own cues nor the saved Builder `lyric_cue_map`
are used, because while the timing authority is stale no cue timing from this project can be trusted. The
response reports `binding: "stale"`, `available: false`, an empty cue list, and a reason asking the user to
re-approve. The map is not a fallback for staleness — it is only used when there is no approval at all.

Cues are grouped by the **request's own scene ranges** — a cue belongs to the scene containing its midpoint,
or failing that to the scene it overlaps most — so an unsaved realignment cannot inherit a cue from other
boundaries. An untimed cue is placed in the scene it was authored in, so it stays visible.

### Record promotion and recovery

A record is content-addressed and immutable, so **a run that measured nothing is never promoted**: if every
window fails to classify, `analyze` raises `PROVIDER_OUTPUT_INVALID` with the counts, writes no record and
leaves the pointer and any earlier record untouched. Otherwise a wholly broken decoder or manifest could mint
an immutable cache entry that every later (working) run would hit, with no way to recover.

A **partial** record is explicitly recoverable:

* a later attempt that measures **more** windows supersedes it. The new record gets its own id because
  `recovery_of: <partial-id>` is part of the identity, so the partial record stays on disk for inspection and
  nothing is deleted to make room; `current.json` moves to the new record and both are pruned by the normal
  newest-20 rule;
* an attempt that measures the **same or fewer** windows changes nothing (no write, no pointer move) and
  returns the stored record with a reason naming both counts;
* a **complete** record for the same identity is a cache hit and is never rewritten.

`analyze` reports `recovered_from` (the superseded id, empty otherwise) and `reason` (why a better attempt was
declined), so the review panel can say what happened instead of implying a fresh analysis.

### Scene summaries and completeness

A scene with approved cues is summarised **only** from those cues (`basis: "approved_cues"`). It is
`complete: true` when every vocal cue holds a usable measurement. Unverified binding is reported separately
and does not suppress an established result. One untimed, unmeasured, uncovered or uncertain cue makes the
scene `partial`:

* the measured cues are still reported (mode, coverage, confidence, per-cue rows);
* a consensus from the measured cues can still supply a performance hint and a **Use** action;
* the reason names the count, e.g. `1 of 2 vocal cue(s) in this scene hold no usable measurement …`.

For scene-level consensus, each classified cue receives one vote regardless of duration. If any cues
are classified as sung or spoken, `no voice` cues are excluded from the vote; their individual results
remain visible. The mode with the most votes wins, including a narrow majority; an exact tie remains mixed.
If every classified cue is `no voice`, the scene remains instrumental.

The scene measurements list is collapsible. Each scene has a performance selector, initially set to the
measured consensus when available, or to an existing manual choice. **Save choice** records a manual
override without changing the underlying measurements. It can be saved before a scene plan exists and is
honored when the scene is planned; saving it does not itself regenerate scenes or prompts.

A scene with no approved cues falls back to its own windows (`basis: "scene_windows"`) and says so. There is no
cue account to be complete or partial, so its `complete` verdict is the whole-scene measurement's own
usability (`ok`/`low_confidence`), and `basis` keeps it from ever reading as cue precision. The whole-scene
fallback is never dressed up as per-cue evidence, and it never marks a scene as a lyric conflict: a scene with
no lyrics cannot conflict with them, so a genuinely instrumental section stays `instrumental`/`ok`.

### Precision, stated rather than implied
A 4 s window is the decision context, so a cue's mode is an **estimate for that window context**, not a
frame-accurate reading of the cue's own onset or offset. Every cue entry carries `precision_us` and a
`limitations` list, the response carries `precision_us` and `limitations`, and both the prompt line
(`4 s windows, so a cue boundary is only accurate to within one window`) and the review panel
("How precise is this?") say so explicitly.

## Storage and retention

```text
<project>/project_audio/affect/vocal_mode/
  records/<analysis-id>.json   # immutable, content-addressed
  current.json                 # {"analysis_id": "speech_..."} — a pointer only
  tmp/<analysis-id>/           # transient; removed on promotion
```

`analysis_id` is `speech_` + the SHA-256 of the canonical identity: main-audio SHA-256, decode method,
validated provider descriptor (manifest hash, artifacts, taxonomy, code revision, adapter and runner source
bytes) and the decision settings.

* An identical identity is a **cache hit**: the existing record is returned and never rewritten.
* **Retention:** the newest **20** records per main-audio identity are kept. Ordering is the record's
  `created_at`, then the record file's own nanosecond mtime, then its id — `created_at` has one-second
  resolution (it is shared with the Audio Affect record format), so the file mtime is what makes "newest" true
  chronological order instead of an id-hash accident.
* **The current pointer is always protected**, even when it is older than the newest 20. A project that
  re-points `current.json` at an older analysis can therefore hold **21** records; nothing else survives the
  cap.
* Deleting a record never touches `current.json`, the session or the story layer.

Writes go through the same Builder save lock and the same contained-folder rules as Audio Affect.

## Routes

```text
GET  /vrgdg/music_builder/audio_affect/vocal_mode?project_folder=...
POST /vrgdg/music_builder/audio_affect/vocal_mode/analyze
```

`GET` returns the provider catalog row (`available`, `artifacts_valid`, `runtime_ready`,
`execution_enabled`, `code`, exact `reason`), `provider_available`, `provider_reason`, `enabled`, `analysis_id`,
`source_fresh`, `reanalyze_reason`, `record_summary`, `history`, and one entry per saved segment with `mode`,
`status`, `reason`, `basis`, `confidence`, `coverage`, `window_count`, `cue_count`, `performance_hint`,
`observation_text` and a `cues` array carrying each cue's own `cue_id`, `text`, times, mode, status,
confidence and reason.

`POST analyze` accepts an optional `main_audio_sha256`. It re-resolves and re-hashes the authoritative main
audio before and after inference, refuses with `SOURCE_CHANGED` if either check disagrees, and writes one
record plus the pointer. It never enables the opt-in, never writes the session or story layer, and never
changes the audio. There is no cancel: the model is small and CPU-only, so a rerun refreshes instead.

## Story Builder panel

`web/music_video_builder/vocal_mode.mjs` renders, in the Scenes tab:

* **the opt-in checkbox** — `use_vocal_mode_in_story_build`, written alone through the existing preferences
  route; toggling never starts an analysis and never touches a scene;
* **one status line** — the provider's exact reason when no model is available, an explicit "no analysis yet"
  state, a stale-audio warning naming the re-analyze reason, or the current analysis with how many scenes were
  measured;
* **Analyze vocal mode** — disabled with the reason as its title when the provider is unavailable; a click
  with no model writes nothing and repeats the reason in the panel's own alert. A cache hit is reported as
  such;
* **a per-scene review** — scene number, basis (`from N approved cue(s)` or `whole scene (no timed lyrics)`),
  an **INCOMPLETE** tag when the cue account is partial, mode, status, coverage, mean confidence, window count,
  the reason when there is one, a line stating that the mode is measured on 4 s windows, and one line per
  approved cue with its times and lyric text (untimed cues say so);
* **cue provenance and precision** — whether the timings came from the approved Timing Stems snapshot or the
  saved lyric cue map, whether they are **verified** or provisional, why there are none when there are none, and
  a "How precise is this?" disclosure with the measurement's limitations;
* **Use \<performance\>** — only when that scene is **complete** (every cue measured) and its
  measurement supports a single performance. It routes through the Story
  Builder's own plan save, which records `performance_mode_source: "manual"`, so the choice is the user's and
  a replan keeps it. The panel itself never writes the plan, and it says so beside the button. If the scene has
  no saved plan entry, the action is refused with a message naming that reason — never a save that changes
  nothing while reporting success. An `unverified` binding is reported but does not hide the button.
* **Live mounting** — the section is mounted into the tab and repainted with `replaceChildren`, the supported
  way to swap contents in place. It never assigns to `children` (read-only in a real DOM, where that throws in
  a module) and it stops repainting a holder that a tab re-render detached.

The section repaints itself when its state arrives; it does not force a full tab re-render, so scroll position
and any half-typed field survive.

## Story Scene Plan integration

`use_vocal_mode_in_story_build` (project preference, default **false**, independent of
`use_affect_in_story_build`) gates the evidence.

When it is on **and** the current record still describes the saved main audio, each act's scene line gains the
measured fragment for the scenes that have a usable measurement:

```text
Scene 3 (1:04.0-1:12.0, 8.0 s, Chorus) | lyric mood: "..." | measured vocal mode per approved cue: 2 of 2
cue(s) measured, scene reads sung (sung)
cue 1:04.00-1:07.20: sung voice, mean class confidence 0.92: "hold on"
cue 1:07.20-1:09.90: spoken voice, mean class confidence 0.88: "let go"
```

Every vocal cue appears in the fragment. The first **six** carry their lyric text and confidence; the rest are
listed **compactly** (their own times and mode). A normal scene fits inside the safety budget of **60 cue
lines** (`MAX_PROMPT_CUES`), so nothing is dropped. Past 60 the fragment states
`cue list truncated: N of M cue(s) listed, K omitted from this prompt; the cue-level account is incomplete and
the review panel holds all of them`, and the scene is labelled incomplete — the model is never handed a partial
list dressed up as the whole scene. Untimed cues appear as `cue untimed: "…" (reason)`. A scene with no timed
lyrics states `measured vocal mode (whole scene, no timed lyrics): …`.

`STORY_VOCAL_MODE_EVIDENCE_INSTRUCTION` (`llm/prompts/story_mode.py`) tells the model to use the measured
mode for that scene's `performance`, keep the normal choice when a scene has no note or is mixed/not
established, write the visible action to agree with the chosen performance, quote only approved lyric text,
and let explicit scene overrides, user direction, video-style rules, cast, locations and story order win. The
instruction is added only when at least one scene in that act has a usable measurement; otherwise the act's
prompt text is unchanged byte for byte. `build_story_acts()` never receives this evidence and
`STORY_SCENE_PLAN_SCHEMA` is unchanged.

### What a measured mode may and may not change

* **It may** inform the prompt and set a non-manual scene performance on explicit replan when the measurement
  supports one; it also appears in the review panel with an explicit apply action.
* **It may not** masquerade as a manual user choice. `normalize_performance_source()` rejects
  `"affect"` (only `"story"` and `"manual"` exist).
* **It may not** overwrite a performance the user set. `performance_mode_source: "manual"` is preserved by
  `preserved_performance_fields()` through a replan and an act rebuild, so a `speaking` or `instrumental`
  choice survives a replan whose audio measured `singing`.
* **It may not** silently replace anything at all: there is no automatic apply, no write on load, and no
  write on opt-in.

The Scenes-tab save diffs each row's performance: a real change becomes `manual`, an unchanged value keeps its
existing source. Typing/picking the same value back is not a change.

## Persistent provider deployment (installed 2026-12-15, activated)

The provider is installed for the **Builder container**, CPU only, with no environment variables and no
compose change — the fork and `<output>` are already bind-mounted, and the adapter's default paths are
git-ignored:

| what | host path | container path |
|---|---|---|
| interpreter + deps | `<output>/.providers/envs/smad` (1.6 GB) | `/workspace/ComfyUI/output/.providers/envs/smad` |
| weights + configs + pinned code | `<fork>/builder/audio_affect_providers/artifacts/smad/` | `/workspace/ComfyUI/custom_nodes/comfyui-vrgamedevgirl/…/artifacts/smad/` |
| sealed manifest + taxonomy | `<fork>/builder/audio_affect_providers/manifests/smad.manifest.json`, `smad.taxonomy.json` | same, under `custom_nodes` |

Built **inside** the container (`python3.12 -m venv --without-pip`, then the container's pip with
`--python`), because the image has no `ensurepip` and a host-built venv would point `home` at a host path.
`PIP_CONSTRAINT=` is cleared for those installs so the image's pip pinning cannot pull a ROCm torch; the
result is `torch 2.15.0+cpu` (`torch.version.cuda is None`), `transformers 4.57.6`, `librosa 0.11.0`,
`numpy 2.2.6`. The Builder's own interpreter and ROCm stack are untouched. The runner package is exposed to
that venv by a `.pth` file inside it.

Verified from inside the container with the image interpreter, which is exactly how ComfyUI loads it:

```bash
docker exec comfyui-builder sh -lc 'cd /workspace/ComfyUI/custom_nodes/comfyui-vrgamedevgirl && \
  /usr/bin/python3.12 -c "import sys; sys.path.insert(0, \".\"); \
  from builder.audio_affect_providers import smad; print(smad.availability()[\"available\"])"'
# -> True   (artifacts_valid True, runtime_ready True)
```

and a real end-to-end run there on a disposable project under `<output>`: 17 windows, `status=complete`,
CPU, no warnings, scenes `mixed` (no hint) and `sung` (hint), no `__pycache__` written next to the pinned
code. The disposable project was deleted afterwards; the source project's session hash and file list were
verified unchanged.

**Activated.** The Builder was restarted once, with explicit approval, after the queue was confirmed empty.
Live checks against the running server (`:8189` on the host, `:8188` in the container):

| request | result |
|---|---|
| `GET /audio_affect/vocal_mode?project_folder=<real project>` | `ok: true`, `provider_available: true`, `provider.code: ""`, no analysis id, no scenes (nothing auto-started) |
| `POST /audio_affect/preferences {use_vocal_mode_in_story_build: true}` on a **disposable** project | `ok: true`, `enabled: true` |
| `POST /audio_affect/vocal_mode/analyze` (disposable project, correct hash) | `ok: true`, `created: true`, `complete`, 9 windows, scene `sung` with hint |
| same route with a well-formed but wrong hash | `409 SOURCE_CHANGED`, nothing written |
| same route with a malformed hash | `400 INVALID_REQUEST` |
| `GET` with a folder that is not a project | `409 SESSION_MISSING` |

No disposable project was left behind, the source project's session hash still matches, and the container
queue was empty before and after.

## Verified run against the real checkpoint (this machine, CPU, 2026-12-15)

An isolated CPU environment was created under `/tmp/opencode/smad-run/` (nothing global changed, no Builder
restart, no project data written):

```bash
UV_CACHE_DIR=/tmp/opencode/smad-run/uv-cache uv venv --python 3.12 /tmp/opencode/smad-run/.venv
uv pip install --python /tmp/opencode/smad-run/.venv/bin/python \
  --index-url https://download.pytorch.org/whl/cpu "torch==2.15.0+cpu"
uv pip install --python /tmp/opencode/smad-run/.venv/bin/python \
  "numpy<2.3" "transformers>=4.44,<5" "safetensors>=0.4" "librosa>=0.10,<0.12" "soundfile>=0.12"
# the Builder's runner package is exposed to that venv only, by a .pth file inside it
echo "<repo>/builder/audio_affect_providers/runner" > <venv>/lib/python3.12/site-packages/vrgdg_smad_runner.pth
```

Pinned artifacts, downloaded from `https://huggingface.co/duclvQ/smad` at revision
`157a6316366bcf8831baf23df742edb71f07eb47`:

| file | sha256 | bytes |
|---|---|---|
| `model.safetensors` | `63818291e401ca27616cb29ba3a224b780296ac4af87e6d6b70edb9daa40f5bc` | 3342832 |
| `config.json` | `162002bd29544834f89dd63f00afbbfd1e609e1bcbcd0e47059c6300aacda6e1` | 777 |
| `preprocessor_config.json` | `10940053e32c23b508ea67ba73afc6be273cd99f443952fcc766f39793e248bb` | 286 |
| `modeling_smad.py` | `b07d625eb4602845d5441ed3870104a76e7ca8dbb6dc2e16f5256d245085948f` | 3679 |
| `configuration_smad.py` | `6a2ed6296d99b10d408d8f78d9351b45676b8f9113d4b993a600c5d2cddd6f1a` | 1235 |
| `feature_extraction_smad.py` | `6b13b48716b13d55687c6b52bfedb8eb18b6fcf927aea0315f911d7b80553eea` | 2364 |

Layout: weights/configs at the artifact root, the three `.py` files in `code/`, the taxonomy beside the sealed
manifest. Code inspection found no `eval`/`exec`/`compile`/`__import__`/`subprocess`/network/file access — only
`torch`, `transformers` and `numpy` imports plus the relative config import.

`smad.availability()` reported `available: true`, `artifacts_valid: true`, `runtime_ready: true` through the
full contract (manifest seal, every hash, taxonomy, license chain, pinned-interpreter probe).

Results (SMAD only reports classes; it produces no transcript, and none was written):

| fixture | windows | labels | mean top-class probability |
|---|---|---|---|
| near-silence 12 s | 9 | `none` ×9 | 0.92 |
| 440 Hz tone 12 s | 9 | `none` ×9 | 0.97 |
| white noise 12 s | 9 | `none` ×9 | 0.95 |
| `espeak-ng` speech 12 s | 3 | `speech_noise` ×3 | 0.96 |
| `flite` speech 11 s | 2 | `speech_noise` ×2 | 0.96 |
| 30 s excerpt of a real sung track (48 kHz stereo, decoded by the adapter) | 27 | `singing_music` ×20, `none` ×7 | 0.84 |

Two consecutive runs on the same file produced byte-identical probabilities; `__pycache__` never appeared in
the artifact or code directories, and every artifact hash was unchanged after the runs.

End-to-end on a **disposable copy** (`/tmp/opencode/smad-run/disposable-project`, 30 s excerpt + a four-scene
session): `analyze()` wrote one record plus the pointer under that copy's
`project_audio/affect/vocal_mode/`, `status=complete`, 27 windows, CPU, no warnings. Scene summaries:
`seg_1` `instrumental`/`ok` (0.75), `seg_2` `sung` (0.77), `seg_3` `sung` (0.92), `seg_4` `sung` (0.90) on the
whole-scene basis (no approved cues). In that earlier run, before short-cue padding was added, a 3 s cue reported `short_section`,
a 4 s cue `sung` at 0.91 confidence, an untimed row `incomplete`, both scenes `partial` with no hint, and the
prompt fragment carried the INCOMPLETE header plus every cue. The real project used as the excerpt source was
verified unchanged (same session hash, no `vocal_mode` directory, no file modified).

**This is not an accuracy measurement.** TTS voices are not human singing, the synthetic fixtures carry no
music bed, and no one listened to or labelled the music excerpt. `speech_music` and `singing_music` in
particular have not been validated against human judgement anywhere in this project.

Reproduce/keep the environment, or remove it:

```bash
du -sh /tmp/opencode/smad-run          # ~1.4 GB venv + 3.3 MB artifacts
rm -rf /tmp/opencode/smad-run          # fully isolated; nothing outside /tmp was changed
```

## What is deliberately not implemented

* **Per-word mode.** The unit is the approved cue, not a syllable.
* **Vocal-stem analysis.** The stem has no music bed, so the model's own classes do not apply to it.
* **Model accuracy.** The checkpoint runs here (see the verified run), but accuracy is not measured: no human
  labels, no listening test, no music-bed fixtures. The quality gates in the Audio Affect evaluation harness
  remain `not_evaluated` for this provider too.
* **Any claim that a sung/spoken reading is correct.** The model card's own error analysis puts 77% of its
  errors on `singing_music` ↔ `none`.

## Honest limitations

* `singing_music` recall is the weakest class (0.752). A sung section over a dense mix can read as `none`.
  A `none` measurement over lyric text is retained as the model's no-voice result and marked `lyric_conflict`.
* 87.95% accuracy comes from the model's own synthetic mixer with source-disjoint splits. Real, compressed,
  mastered recordings should be expected to score lower. No real-recording evaluation has been run: the 30 s
  excerpt smoke test reports classes, not correctness.
* A 4-second window is the unit of decision. Long-cue windows may include adjacent audio and blur transitions.
  Short cues instead contain only the cue plus silence padding; model accuracy under padding is unverified.
  A cue extending beyond the source is not classified.
* Speech coverage in training was English and Vietnamese. Other languages are untested by the publisher.
* Inference is CPU-only and never touches render VRAM. There is no cancel; a rerun refreshes.
* The available-state check is cached by manifest mtime. After replacing an artifact while the server keeps
  running, call `contract.clear_availability_cache()` or restart to force a re-hash.
* A cue sitting exactly on a mode change usually reads `uncertain` rather than picking a side, because the
  decision is made on whole windows. That is deliberate, and it is why the panel shows coverage and
  confidence beside every mode.

## Configuration

| Variable | Meaning |
|---|---|
| `VRGDG_AUDIO_AFFECT_SMAD_MANIFEST` | Absolute path to the sealed SMAD manifest. |
| `VRGDG_AUDIO_AFFECT_SMAD_ROOT` | Absolute path to the artifact root (checkpoint, configs, pinned code). |

Defaults are `builder/audio_affect_providers/manifests/smad.manifest.json` and
`builder/audio_affect_providers/artifacts/smad/`, both git-ignored. The distributed examples
(`manifests/smad.manifest.example.json`, `manifests/smad.taxonomy.example.json`) are intentionally invalid
until copied, populated and sealed:

```bash
python -m builder.audio_affect_providers.smad --seal-manifest /path/to/smad.manifest.json
```

`execution.python` must be a **separate** pinned environment (its own `pyvenv.cfg`, or a path other than the
Builder interpreter). Model dependencies are never installed into ComfyUI's Torch/ROCm environment, and the
Builder never downloads weights at runtime.

## Files

* `builder/audio_affect_providers/smad.py` — adapter: pinned contract, code policy, class mapping, entrypoint.
* `builder/audio_affect_providers/runner/vrgdg_audio_affect_runner/smad.py` — isolated offline runner
  (hash-verified pinned package, published feature recipe, published temperature).
* `builder/audio_affect_providers/manifests/smad.manifest.example.json`,
  `smad.taxonomy.example.json` — invalid-by-design templates documenting the exact shape.
* `builder/audio_affect_speech.py` — identity, immutable records, cue and scene aggregation, lyric
  consistency, staleness, retention and the opt-in gate.
* `builder/audio_affect_speech_routes.py` — the two routes.
* `builder/audio_affect.py` — `use_vocal_mode_in_story_build` preference (default off).
* `storyboard/story_mode.py` — `performance_mode_source`, `normalize_performance_source()`,
  `preserved_performance_fields()`.
* `storyboard/story_plan.py` — `vocal_mode_evidence_for_scenes()`, the optional
  `_scene_line(..., vocal_mode_line="")` fragment, the act-level instruction gate and the preserved
  performance.
* `llm/prompts/story_mode.py` — `STORY_VOCAL_MODE_EVIDENCE_INSTRUCTION` and the optional
  `vocal_mode_instruction` argument.
* `web/music_video_builder/vocal_mode.mjs` — the review panel, mounted in the Scenes tab.
* `web/music_video_builder/story_mode_data.mjs` — `normalizePerformanceSource()`, `performanceFields()`.
* `web/music_video_builder/story_builder.mjs` — the mount and the per-row performance diff.
* `tests/test_audio_affect_smad.py`, `tests/test_smad_runner.py`, `tests/test_audio_affect_speech.py`,
  `tests/test_audio_affect_speech_routes.py`, `tests/test_vocal_mode_story.py`, `tests/vocal_mode_ui.mjs`.

## Test commands

No Torch, no ComfyUI, no model, no network, no download:

```bash
cd comfyui-vrgamedevgirl-fork
python -m pytest tests/test_audio_affect_smad.py tests/test_smad_runner.py \
  tests/test_audio_affect_speech.py tests/test_audio_affect_speech_routes.py \
  tests/test_vocal_mode_story.py -q
node --test tests/vocal_mode_ui.mjs tests/story_mode_data.mjs tests/story_builder_ui.mjs
```

The surrounding Audio Affect and Story Build suites must keep passing:

```bash
python -m pytest tests/test_audio_affect.py tests/test_audio_affect_routes.py tests/test_audio_affect_lyrics.py \
  tests/test_story_affect.py tests/test_audio_affect_providers.py tests/test_audio_affect_eval.py -q
```
