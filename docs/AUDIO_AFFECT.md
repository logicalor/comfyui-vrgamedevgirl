# Audio Affect Map (foundation, review UI, and Story Build integration)

**Status:** experimental Slice 0 (provider/artifact contract and evaluation harness), Slice 1 (records and
aggregation), Slice 2 (routes and review UI), and Slice 3 (Story Scene Plan evidence, per-act
suggestions, apply, mood preservation, and the Scenes-tab review UI). Music2Emotion and Essentia have
pinned local weights, offline isolated runners and worker/route execution wiring. Story-level musical
briefs and low-friction batch planning are also integrated. All remain experimental: real inference and
prompt smokes verify execution, not the labelled quality, calibration or human
go/no-go gates. Analysis alone changes nothing; accepting a suggestion changes only the scene plan's
accepted mood through the existing story-save path.

The product intent and the remaining slices are defined in
`../research/reports/audio-affect-story-build-concrete-spec-2026-12-10.md` (§15, slices 0–4).

## What is implemented

This is the **Slice 0 provider/artifact contract and evaluation harness**, **Slice 1 — source identity,
records, and aggregation**, the deterministic local signal analyzer, the **Slice 2 backend routes**, the
**Slice 2 frontend review UI**, and the **Slice 3 Story Build backend and frontend UI**.

### 1. Authoritative source identity

`builder/audio_affect.py` resolves the main audio only through the saved Builder session:

```python
timing_stems._active_audio_path(project, {})
```

The empty payload is deliberate. A request-supplied `audio_path` is never accepted, and no source is
chosen by filename, recency, or by scanning `project_audio`. The record stores the duration probe, sample rate, and `audio_content_sha256(path, force=True)` for
the **original source file**, whatever its container. A readable PCM WAV is measured directly (fast
path). Any other source (mp3/flac/ogg/m4a, or a WAV the stdlib `wave` module cannot read) is decoded
once with a fixed FFmpeg argv (`-nostdin -hide_banner -loglevel error -i <path> -map 0:a:0 -vn -sn
-dn -acodec pcm_s16le -ar 48000 -ac 1 -f wav`, `shell=False`) into
`<project>/project_audio/affect/tmp/<analysis-id>/decoded.wav`. The decoded copy is removed after
measurement (and on a failed decode), so no lossy intermediate is kept. The decoder kind/version and
its settings are part of the analysis identity (`decode` in the record and the id hash), while the
source hash stays the SHA-256 of the original bytes.

The optional vocal stem is selected deterministically:

1. `approval.default_stem_id` when that stem's role is `lead_vocal` or `backing_vocal`;
2. otherwise the first `lead_vocal` stem;
3. otherwise no vocal analysis, with a visible reason.

The vocal stem's bytes are **rehashed on every call**. A manifest `source_hash` that no longer matches
the bytes is stale: the stem is skipped with a visible reason, never measured from stale bytes. A
missing stem file/hash is likewise skipped. When a requested vocal stem is unavailable, the main
record is still promoted and `current.json` remains main-only with the reason, so Story Build is not
blocked and no invalid vocal record is pointed at.

The selected provider id in `preferences.json` is never silently substituted. The local signal analyzer
records `provider.id = "local_signal"`. A fully validated Music2Emotion selection records the model
descriptor, runs its context inference in the isolated runner and also keeps deterministic local signal
windows for intensity. An unavailable model is refused with `PROVIDER_UNAVAILABLE` and the exact
manifest/runtime/license reason; the Builder never labels a local-only result as a model result. Building
a record whose measuring provider is not registered raises `UNSUPPORTED_PROVIDER`.

Before any promotion, `analyze_project_audio()` rechecks the main audio hash. A main-track change at
any of those checks aborts the whole run with `SOURCE_CHANGED` and writes no record or pointer. Only a
stem-only change may degrade to a complete main record with a main-only pointer and a visible reason.

### 1a. Stale evidence at consumption

An immutable record is only evidence about the bytes it measured. Every consumer (`/state`, `/scenes`,
Story Build evidence and the Suggestion producer) therefore re-resolves the saved main audio **once**
with the metadata-cached hash (`audio_content_sha256(..., force=False)`) at read time:

- **Main audio replaced or missing** — the record no longer describes the song, so no affect evidence
  is returned at all. `/scenes` returns empty `scenes` with `source_fresh=false` and a re-analyze
  reason; `scene_affect_evidence()` returns `{}`. The current record itself is kept for inspection.
- **Vocal stem replaced or missing** — only vocal-derived fields are invalid: `vocal_analysis_id` is
  reported as `null`, `vocal_fresh=false` with `vocal_reanalyze_reason`, and the main evidence
  (`context`, `local_intensity` excluding vocal activity) is still usable. The pointed-at vocal
  record is not deleted; `/state` still shows it and `vocal_joined=false`.

`current_state()` returns `source_fresh`, `source_reanalyze_reason`, `vocal_stem`, `vocal_fresh` and
`vocal_reanalyze_reason`; `/state` and `/scenes` add the same facts to their JSON so the UI can say why
an observation disappeared. Story Build evidence entries also carry `vocal_fresh` and
`vocal_reanalyze_reason`. No hash is forced on a poll, so a `/state` poll performs one source
resolution and at most one metadata-cached hash rather than two full-file hashes.

### 2. Immutable, content-addressed records

Records live only under:

```text
<project>/project_audio/affect/
  preferences.json
  current.json
  analyses/main_<sha256>.json
  analyses/vocal_<sha256>.json
  scenes/<main-id>__<vocal-id-or-none>__<scene-ranges-hash>.json
  jobs/<analysis-id>.json
  tmp/<analysis-id>/
```

`analysis_id` is a SHA-256 of the canonical identity: source hash, provider/version, code revision,
artifact hash, label-taxonomy hash, window, hop, and signal settings. The artifact hash covers both
the signal settings and the signal provider source bytes, so a non-git deployment cannot reuse a stale
cache after the analyzer changes without a version bump. Model-backed descriptors additionally carry
`signal_artifact_sha256`, because their records include local windows too, and `integration_sha256`,
which hashes the executing adapter and runner source so head/window wiring changes cannot reuse an old
analysis. A custom `signal_analysis`
window/hop is carried into both `provider` and `signal_analysis` identity, not silently replaced by the
defaults. A vocal identity also includes `main_audio_sha256`, `vocal_stem_sha256`, stem id, and role.

- An identical identity is a cache hit and is never rewritten.
- A changed identity creates a new immutable record.
- Promotion is atomic from `tmp/<analysis-id>/record.json`; a failed promotion leaves only files in
  `tmp/`, never a partial record in `analyses/`.
- Up to 20 distinct identities are retained per `(source, provider)` (and per vocal stem/provider).
  The newest 20 are kept. Records referenced by `current.json` or by a session/storyboard
  `affect_analysis_id` are never pruned. The pruner reads those stores but never writes them.

`current.json` is only a pointer:

```json
{"main_analysis_id": "...", "vocal_analysis_id": null, "preferences_revision": 1}
```

It is not accepted-history storage. Accepted mood is not stored here or in any scene view.

Scene views are disposable. Each save removes views whose main/vocal analysis record no longer
exists (dangling after pruning), keeps views tied to current/referenced analyses, and caps repeated
realignments per analysis (newest 5) plus a global non-protected cap (20). The most recent current
view is never removed by its own save.

`preferences.json` holds `preferences_revision`, `provider_id`, `include_vocal`,
`use_affect_in_story_build`, and `signal_version`. The revision increments on every write.
`use_affect_in_story_build` defaults to `false`; analysis never enables it.

Job records contain `analysis_id`, `status`, `pid`, `process_group_id`, `process_start_time`,
`started_at`, provider, and source hashes. The `process_start_time` value comes from
`/proc/<pid>/stat` so the Slice 2 cancel route can verify a PID before signalling it. Cancellation
is implemented in the routes, not in the signal analyzer.

### 3. Local signal analyzer

`builder/audio_affect_providers/signal.py` reads PCM WAV with the standard library and returns
deterministic features on a fixed 1 s window / 0.5 s hop:

- full-mix or stem RMS;
- onset density (positive energy-flux onsets per second);
- attack (mean positive flux in the window, normalised by the track maximum);
- optional `vocal_rms`, `vocal_activity`, and `vocal_to_mix_energy_ratio` when a vocal stem is
  analysed against the authoritative mix.

Values are rounded to six decimals so the same bytes analyze identically. There are no valence,
arousal, mood, singer-feeling, or audience-response labels. Non-WAV input raises an actionable
`SignalError`; later slices can add deterministic decoding.

### 4. Pure scene aggregation

`aggregate_scenes()` performs arithmetic only. It does not call a provider, does not run inference,
and does not depend on saved scene files:

- saved/request scenes convert seconds with `int(round(seconds * 1_000_000))`;
- `scene_ranges_sha256` hashes the sorted `{scene_id, start_us, end_us}` tuples;
- `scene_revision` is the Builder's `builder_save_revision`;
- context means and ranges are overlap-weighted by actual microsecond overlap;
- when a context window carries `support_start_us`/`support_end_us`, overlap, coverage and centres
  use those real-audio bounds; raw `start_us`/`end_us` stay in the record for provenance. A padded
  model window therefore cannot inflate scene weights or coverage;
- mood scores are overlap-weighted distributions, with all labels retained and the top three
  exposed as `mood_top`;
- local intensity reports `mean`, `p05`, `p95`, `first_third_median`, `last_third_median`,
  `endpoint_delta`, and `trend` over signal-window centres inside the scene;
- `context_ratio` and `signal_ratio` are unions of valid coverage, so overlapping windows are not
  double-counted;
- `overlap_window_count` counts all context windows with positive overlap;
- `trend_window_count` counts context windows whose centre is inside the scene.

Trend rules (versioned tuning defaults, not research thresholds):

- native valence/arousal are normalised only for display as `(native - 5) / 4`;
- a modeled trend needs at least three centres inside the scene and `context_ratio >= 0.8`;
- local intensity additionally needs `signal_ratio >= 0.8`;
- `endpoint_delta = median(last third) - median(first third)`;
- `rising`/`falling` require `abs(endpoint_delta) >= 0.15` and a matching Theil–Sen slope sign;
- `mixed` requires at least 0.25 normalised range with an inconsistent/small endpoint change;
- otherwise `stable`; inadequate context is `insufficient_context`.

Zero overlap returns `context.status = "insufficient_coverage"` and
`coverage.quality = "insufficient_coverage"`; it never fabricates zero-valued emotions. A single
long context window with no centre inside a short scene cannot produce a modeled within-scene trend.

A vocal record is joined only when its `status` is `complete`/`partial` **and** its
`main_audio_sha256` equals the main record's hash. Otherwise `vocal_analysis_id` is `null` and no
vocal evidence is presented; an `error` record is never joined or pointed at.

`observation_text` is deterministic and says the evidence is estimated and non-binding. It reports
evidence type and uncertainty and never claims what a singer or audience feels.

`filter_scene_affect()` keeps only scene entries whose `scene_id` and start/end still match the
payload. Evidence from different (unsaved) boundaries is dropped so it cannot be silently reused.

`scene_affect_evidence(project_folder, scenes)` is the read-only Story Build loader. It validates the
project folder with the non-creating helper and `realpath` containment, requires the project's
`use_affect_in_story_build` preference, loads only the current analysis records, and aggregates in
memory over the request payload's exact scene ranges. A saved scene view is never trusted for
consumption, so an unsaved realignment cannot reuse an old observation. A missing/invalid folder, a
disabled preference, no current analysis, corrupt records or a scene with `insufficient_coverage`
yields no evidence (`{}`) rather than an error or an invented neutral result. Each usable entry carries
`observation_text`, the analysis id behind it, and the context/local/coverage blocks. Accepted mood is
never read or written here.

## Slice 2 backend routes

`builder/audio_affect_routes.py` registers eight routes from the existing builder route setup. All
work runs off the event loop with `asyncio.to_thread`. Every request validates the project folder
with the non-creating project helper, a `realpath` containment check **and the saved Builder session**
(`vrgdg_builder_session.json`); a directory that merely exists is refused with `SESSION_MISSING`, so
no arbitrary folder can receive affect records, job records or session edits. No request `audio_path`
is accepted. The same session requirement is enforced inside every Audio Affect write helper
(preferences, current pointer, analysis records, job records, scene views, folder creation).

| Method | Route | Contract |
|---|---|---|
| GET | `/vrgdg/music_builder/audio_affect/state?project_folder=...` | Current/history summaries, preferences, source freshness, live source info, `vocal_fresh`/reasons, job summaries (newest first), provider catalog. Read-only; one metadata-cached source resolution per poll. |
| POST | `/vrgdg/music_builder/audio_affect/preferences` | Updates `provider_id`, `include_vocal`, `use_affect_in_story_build`; increments `preferences_revision`. Default `use_affect_in_story_build=false`. Future providers are accepted as preferences but never run. |
| POST | `/vrgdg/music_builder/audio_affect/analyze` | Requires `project_folder` and the current 64-hex `main_audio_sha256`; refuses `QUEUE_BUSY` when a Builder/Agent/H3 queue is active and `JOB_ACTIVE` when another analysis is running. Starts `builder.audio_affect_worker` in its own process group. |
| GET | `/vrgdg/music_builder/audio_affect/scenes?project_folder=...` | Reaggregates the current records over saved scene ranges with no inference. A replaced main audio returns no scenes with a stale reason; a replaced/missing vocal stem returns the main evidence with `vocal_fresh=false`. If `use_affect_in_story_build=false`, returns `enabled=false`, empty `scenes`, and a reason; raw state remains available at `/state`. |
| GET | `/vrgdg/music_builder/audio_affect/lyric_alignment?project_folder=...` | Read-only approved lyric cue and word timings joined with current affect evidence in memory, plus a deterministic track-level `musical_brief` for Draft Story. Returns explicit no-approval/no-analysis/stale/insufficient states and scene-grouped summaries; never writes a scene view, SRT, words or session. |
| POST | `/vrgdg/music_builder/audio_affect/suggest` | One act (`act_id`) at a time. Requires the opt-in, returns `entries` with only `scene_id`, `affect_suggestion` and `affect_analysis_id`, and never writes the session, mood, source or lock. The producer uses `AFFECT_SUGGESTION_SCHEMA` (separate from the Story Scene Plan schema) and is injectable for tests. |
| POST | `/vrgdg/music_builder/audio_affect/apply` | Accepts explicit `scene_ids`, `expected_save_revision` and the current 64-hex `main_audio_sha256`. Rejects `STALE_REVISION`, `SOURCE_CHANGED`, `MOOD_LOCKED`, `SUGGESTION_MISSING` and unknown scenes before writing. Sets `mood=affect_suggestion`, `mood_source="affect"`, keeps `affect_analysis_id`, and saves through the server-side Agent API `_persist_session()` so both counters advance and the external-change event is emitted. See "Apply atomicity" below. |
| POST | `/vrgdg/music_builder/audio_affect/cancel` | Verifies recorded PID, process group and `/proc` start time before signalling `SIGTERM` to the group. Unverifiable/PID-reused/dead processes are marked `orphaned` and never signalled. If the analysis record was already promoted, the job is recorded and reported `complete` instead of `cancelled`. |

Errors use the Builder's `{"ok": false, "error", "code", "details"}` shape with stable statuses
(400/404/409/500). `suggest` is the only producer of `affect_suggestion`; `apply` is the only Audio
Affect path that writes the story layer, and it never uses the browser-only `save_session` route.

The analysis job runs in `builder/audio_affect_worker.py`. It reads the same pinned preferences, calls
`analyze_project_audio()`, writes a complete/error job record, and exits. For Music2Emotion the worker
keeps the model analysis id and descriptor end to end and invokes the isolated provider subprocess; the
Builder worker itself does not import Torch. Cancellation targets a real process group instead of
pretending to interrupt an in-process thread. Partial files remain under `affect/tmp/` and are never
exposed as complete records.

#### Apply atomicity

`apply_operation()` closes the load → revision/hash check → mutate → `_persist_session` race:

1. Validate the request and hash the authoritative main audio **before** taking the lock
   (`force=True`; the correctness gate is never satisfied by a stale cache entry).
2. Take the shared `BUILDER_SAVE_LOCK`.
3. Under the lock: recover any pending journal, load the session, and re-check
   `expected_save_revision` against the reloaded save.
4. Under the lock: re-resolve the source with the metadata-cached hash (`force=False`). The file was
   just hashed, so an unchanged file is a cache hit; a replaced file changes the cache key and is
   re-hashed, producing `SOURCE_CHANGED`.
5. Mutate and call `_persist_session()` while still holding the lock. A concurrent save or audio
   replacement cannot slip between the checks and the write; a save that still loses the revision
   race is reported as `STALE_REVISION`.

The lock is not held for the initial full-file hash, and the under-lock recheck avoids a second
full-file read in the normal case. The concurrency tests drive this against real session files and the
real revision rule, not only an in-memory fake persist.

#### Job races, ordering and bounded cleanup

- Each analysis run gets a unique `run_id` (`uuid4().hex`) from the parent. The parent writes it with
  the `running` record and passes it (``--run-id``) to the worker; the worker, cancel, state and
  history all keep and expose it. The worker also passes the expected `analysis_id` into analysis;
  a provider/source identity mismatch is rejected **before** any analysis record or current pointer is
  promoted. The executed model manifest descriptor must exactly match the route/job descriptor.
- A terminal record is never downgraded to `running` **for the same run**, so a late parent write
  cannot erase its own worker's result. A terminal record from a **different** run is superseded by a
  new run's `running` record: a rerun (including a vocal-enable rerun) is visible, active and
  cancellable instead of blocked by the previous run. On a platform with verified process identity, a
  `running` record whose process is gone is superseded too, so a crashed run does not block reruns;
  where identity cannot be verified, `running` is treated as live/unknown and is not clobbered.
- A run never overwrites another live run, and an old worker's terminal write cannot overwrite the
  newer run that superseded it. If a concurrent analyze loses that write, the just-spawned worker is
  stopped and the route reports `JOB_ACTIVE`, so no duplicate active run remains.
- `cancel` reads the job again after signalling. If the analysis record was already promoted, it
  records and returns `complete` (with the promoted record kept) instead of `cancelled`.
- History and jobs are ordered by their own timestamps (`created_at`, `started_at`/`finished_at`),
  newest first — never by the analysis-id file name, which is a content hash.
- Job history is bounded to 50 entries. Verified active-process jobs, the current pointer and
  analyses referenced by the session/storyboard are never deleted.
- Temp folders under `affect/tmp` older than 24 hours are removed unless a verified active job owns
  that analysis id; fresh folders are left alone. Music2Emotion adapter and runner scratch are nested
  here, so cancelled jobs use the same janitor instead of leaking system-temp directories. Cleanup never
  follows a temp-root symlink: a stale link is unlinked without touching its external target.
- Corrupt analysis records are moved to `affect/quarantine/` only when their analysis id is not the
  current pointer or referenced; valid records and protected corrupt files are untouched.

## Slice 2 frontend review UI

`web/music_video_builder/audio_affect.mjs` is the review view for the routes above. It is wired into
`web/music_video_builder/story_builder.mjs` on the Song and Scenes tabs only. It has no imports and
no dependencies: `getJson`/`postJson` are injected, so it can be driven by fake API and DOM helpers in
tests.

### Song tab: Audio Affect (experimental)

The Song tab renders an accessible `role="region"` section (`aria-labelledby` its heading, a
`role="status"` live region, and a `role="alert"` error box) with:

- **Provider** — the server catalog is shown as-is. `local_signal`, `music2emo` and `essentia` are
  selectable only when their full artifact/license/runtime chains validate. Unavailable model providers
  are visibly disabled with the dynamic reason. A stored but unavailable provider stays visible so it
  can be switched back. Choosing one is refused before any analysis request.
- **Include vocal** — a preference only. It is used by the next analysis. When a vocal record was
  requested but is not joined, the section says so explicitly.
- **Use affect evidence in the Scene plan (Story Build)** — the opt-in preference. It only shows or
  hides evidence in the Scene plan; it never rewrites a mood, prompt, beat or the story.
- **Analyze Audio Affect / Cancel Analysis / Refresh State** — Analyze posts the project folder and
  the current 64-hex main-audio hash. It is disabled while a job runs, while the source is
  unavailable, or while an unimplemented provider is selected, so a second job cannot be started. The
  backend still enforces `JOB_ACTIVE`, `QUEUE_BUSY`, `SOURCE_CHANGED` and `UNSUPPORTED_PROVIDER`;
  every one of those codes has a named message in the alert box.
- **Source and freshness** — basename, duration, sample rate and a short hash are shown. A stale
  analysis (`source_fresh=false`) and an unverifiable one (`source_fresh=null`) each get their own
  amber message. There is no neutral "OK" for unknown state.
- **Job** — a running job names its analysis id, start time and phase, with a Cancel button. A
  finished, cancelled, errored or orphaned job names its status and error. Recent analyses are listed
  briefly.

Preferences are saved immediately and separately from analysis. A preference write never starts a
job, never re-analyzes, and never regenerates a prompt or beat. Analysis is never started
automatically when the tab opens.

### Curves and the text/table fallback

When a current record exists, the section draws inline SVG from the returned windows. No remote
script or dependency is used:

- **Local signal** — relative RMS normalized to the track's own p05–p95 window-RMS range (the same
  `_track_normalizer` scale the backend uses for local intensity) plus onset density, one point per
  valid `signal_windows` entry. The absolute p05/p95 and min/max RMS and the onset-density peak are
  stated in text, so the chart scale is never confused with the backend's absolute values.
- **Modeled context** — valence and arousal on the display scale `(native - 5) / 4`, only for
  `context_windows` with valid model frames.

Each figure has an accessible label and a `<details>` table with every window's values. When no
model window exists the section states that explicitly — it never draws a neutral line, and it never
fabricates valence, arousal or mood. Empty, missing, stale and uncalibrated states are all named.
Scene boundaries from the current segments are drawn as dashed lines and counted in the label.

### Approved lyric–affect alignment (read-only)

`builder/audio_affect_lyrics.py` loads the fully validated Timing Stems `SourceSnapshot` through
`scene_plan_store.load_planned_source()`. Approved cue text, cue ranges and per-cue word anchors are the
only lyric timings used; there is no second SRT parser and no re-estimation. Current affect records are
aggregated in memory over those exact ranges. The route returns approval identity, audio identity,
per-cue evidence and scene-grouped summaries, with `no_analysis`, `stale_source`, `insufficient_coverage`,
`partial`, `uncalibrated` and `ok` states. Missing approval and missing analysis never fabricate evidence.
A source hash or duration mismatch suppresses the joined evidence.

The Song tab draws approved cue spans as translucent purple bands and approved word midpoints as cyan
anchor ticks on the existing local-signal and modeled-context charts. Scene boundaries remain dashed.
An expandable accessible summary groups observations by saved scene, then shows each cue's lyric text,
observation, coverage and status. Modeled VA is labelled as coarse surrounding context; local intensity
supplies finer cue-level detail. Raw review works without the Story Build opt-in; the response still
reports `story_build_enabled` separately. When Story Build is opted in, up to two approved lyric–affect
observations per scene may also be appended to Scene Plan and per-act suggestion prompts. No accepted
mood, beat, timing file, scene view or session is written.

### Story-level musical brief

`audio_affect_brief.build_musical_brief()` uses inferred musical sections when Draft Story supplies them,
and deterministic opening/middle/ending time thirds otherwise. It builds a substantive narrative brief:
native VA means/ranges and deltas, normalized intensity means and transitions, mood themes, timed arousal
peaks and valence shifts, local intensity jumps/drops, and up to two salient approved lyric–affect moments.
It also explains the arc classification with the values behind it and offers two clearly marked creative
options rather than a generic "possible arc" sentence. Approved lyric timing is optional; when present, its
revision and cue count provide provenance. The route's `musical_brief` block is deterministic and never
calls an LLM. Repeated per-section uncertainty prose is replaced by one footer:
`Model estimates only · context coverage …, signal coverage …`.

### Inferred song structure instead of fixed thirds

`storyboard.song_structure.infer_song_structure()` adds an optional LLM pass before Draft Story. It uses
the approved lyric map plus scene-level affect observations to infer 1–6 musical-function sections with
labels and evidence-based rationales. The reply must be a contiguous partition of the existing timeline:
the first section starts at scene 1, every later section starts at the previous `last_scene + 1`, and the
last section ends at the final scene. Section times come only from those existing scenes, so inferred
structure cannot invent timestamps, move approved lyric cues or change SRT/scene boundaries.

`audio_affect_brief` then aggregates the same measured evidence over those inferred ranges and applies its
arc analysis to any section count. Invalid, noncontiguous, out-of-range or unavailable inference returns
`fallback_time_thirds` with a visible reason instead of blocking Draft Story. The read-only
`/lyric_alignment` route never invokes the structure LLM and therefore remains deterministic; only the
explicit Draft Story action attempts inference. The Story tab names whether structure was inferred or is
the time-thirds fallback.

### Shared affect evidence interpretation contract

`llm/prompts/affect_guidance.py` defines the versioned `AFFECT_INTERPRETATION_CONTRACT`
(`affect-interpretation-v1`). This is a prompt-side reasoning contract, not a provider, a new score, or an
automation layer. It teaches the LLM to distinguish valence, arousal, local intensity, vocal activity and
mood activations; to prefer temporal transitions over isolated scores; to respect real support, coverage,
abstention and provider disagreement; and to treat lyric–music contrast as a valid creative possibility.
Its output pattern is **observation → interpretation → evidence limit → non-binding option**, with at most
two creative options when the evidence supports them.

The structure prompt starts with this contract. Draft Story also starts with it when a musical brief is
available, followed by the ordinary story instructions and the rich brief. Scene Plan receives it only for
acts with current affect evidence, and the per-act suggestion producer uses the same contract. Prompts
without affect evidence retain their prior text. The contract explicitly bars affect from determining plot,
cast, locations, camera direction, lyric timing or accepted user direction; it never changes a session,
SRT, scene boundary or render.

With Story Build opted in and a current fresh analysis, `storyboard.story_book.draft_story_book()` adds
the brief to the existing Draft Story prompt with the rule that it is uncertain, non-binding and limited
to tone and pacing. The user's premise, cast, locations, lyrics and direction outrank it. The Agent API
passes the same server-derived project folder and returns matching `affect_analysis_id` provenance. No
brief text is stored in the story layer or stamps; later analysis never rewrites a saved book implicitly.
The Story tab shows the current brief beside Draft Story so the user can see what is included without an
extra approval step. Missing evidence never blocks drafting.

### Scenes tab

Each scene row gets an evidence slot below the Mood field, filled from
`GET /audio_affect/scenes` when the tab opens. It shows the deterministic observation, context and
signal coverage percentages, the coverage-quality word (`uncalibrated`, `partial`,
`insufficient_coverage`), local intensity mean/trend, and modeled valence/arousal when present. When
Story Build is opted out the endpoint returns `enabled=false` and **no evidence is rendered at all**.
When the project is opted in but nothing is analyzed, the tab says what to do. A scene with no
matching evidence entry says so instead of showing zeros.

Observed evidence is read-only. The Scenes tab also shows the optional suggestion and the accepted
mood as separate values; see "Slice 3 Story Build integration UI" below. Until an explicit user
action accepts a suggestion, the accepted `mood`, its source and its lock are untouched.

### Low-friction batch planning

The existing **Plan All Scenes** action becomes **Plan All Scenes With Affect** when opted in. It uses the
same act-by-act Scene Plan backend and does not add a second suggestion/approval workflow. Current scene
evidence is included automatically, including up to two approved lyric–affect notes per scene when the
approval snapshot exists. The completion message reports how many scenes have current evidence and how
many continued with Story-only guidance. Manual, accepted-affect and locked moods are preserved exactly
as on the ordinary replan path. The separate per-act Suggest/Apply actions remain available for targeted
changes, but are not required for normal batch planning.

### Polling and lifecycle

The controller is created once per open Story Builder window. While a job runs it re-reads
`/state` on a timer (2.5 s default) and updates text only — it never calls `focus()` and never
re-renders the tab. Polling stops when the window closes, when the tab's section is released, when
the job finishes or is cancelled, and when the live source hash no longer matches the hash the job
started from. Reopening the window on a running job resumes polling without starting a new job. The
`/scenes` endpoint is fetched on demand (with a short cache) rather than polled, because aggregation
writes a disposable scene view. `/lyric_alignment` is also fetched on demand with a short cache; it is
refreshed after jobs and invalidated immediately by a source change or a different analysis identity.

An opt-out or a preference change never triggers an analysis. No dialog is opened and no focus is
taken while jobs update.

## Slice 3 Story Build backend

Story Builder stays the sole owner of narrative meaning. Audio Affect only adds uncertain evidence and
an optional suggestion; accepted mood and acting direction remain the user's.

### Conditional Story Scene Plan evidence

`storyboard/story_plan.py::_scene_line(..., affect_line="")` takes an optional evidence line. It is
supplied only at the Story Scene Plan call site inside `build_story_scene_plan()`;
`build_story_acts()` keeps calling `_scene_line()` without it, so no affect evidence reaches Act
planning.

Evidence is loaded only when all of these hold:

1. the request has a project folder and the project's `use_affect_in_story_build` is `true`;
2. the folder passes the non-creating validation and containment check;
3. a current main analysis exists and aggregates to usable coverage for that scene;
4. the scene's `scene_id` and payload start/end match the aggregation.

The instruction block from the concrete spec is appended only when at least one scene in the current
act has valid evidence. `affect_evidence_for_scenes()` also joins the approved lyric alignment when it
exists and adds at most two approved cue observations per scene, preserving prompt bounds and approved
cue identity. Scenes without approval or without fresh evidence keep the original behavior:

```text
Observed audio affect is uncertain, non-binding evidence about the music's
context and local intensity. It may support or deliberately contrast the story.
It must not determine plot, location, cast, performers, lyric timing, or user
overrides. Do not restate it as a character's actual feelings.
```

Projects without affect keep the prior instruction text, and `STORY_SCENE_PLAN_SCHEMA` is unchanged.
The browser route passes the project folder; the Agent API's `create_story_scene_plan()` now passes
its server-derived folder too, so both paths produce equivalent evidence. A missing or invalid
folder yields no evidence, never a filesystem error or an arbitrary read.

### Mood metadata

`story_scene_plan` entries gained four optional, non-LLM metadata fields, normalized in
`storyboard/story_mode.py`, `web/music_video_builder/story_mode_data.mjs`,
`normalizeBuilderStoryLayer` (through `normalizeStoryModeFields`), the Agent API Story Mode edit
allowlist/orchestrator, and the Python↔JavaScript drift cases:

- `mood_source`: `"" | "story" | "affect" | "manual"`;
- `mood_locked`: boolean;
- `affect_suggestion`: string, empty when no explicit suggestion exists;
- `affect_analysis_id`: the analysis behind the current suggestion or accepted affect mood, empty when
  neither exists.

A legacy entry with no `mood_source` normalizes to `""` and behaves exactly like `"story"`: there is
no migration and no marker key, so legacy moods stay replaceable on replan.

### Replan preservation

`build_story_scene_plan()` replaces a mood only when the old entry is replaceable:

```text
if old.mood_locked is true or old.mood_source in {"manual", "affect"}:
    preserve old.mood and its source metadata exactly, including an intentionally empty mood
else:
    write the new Story Scene Plan mood and set mood_source = "story"
```

A pending `affect_suggestion` is preserved across a replan. `affect_analysis_id` stays only while a
suggestion exists or the accepted mood is `affect`; otherwise it is cleared. This prevents an LLM
failure or fallback from erasing a locked, manual or accepted-affect mood while keeping normal Story
replan behavior. The same rule is shared by `build_story_acts()` (which now carries each still-existing
scene's plan entry and remaps its act id instead of dropping it, so a rebuild cannot erase accepted
moods or the user's spot/cast/notes) and by `revise_story_from_scene()` ("Update Story From This
Scene"). Ordinary Story/legacy moods still refresh in both.

### savePlanEdits diff (`web/music_video_builder/story_builder.mjs`)

Saving the Scene plan diffs each row's Mood field rather than assigning it blind:

- changed mood: becomes `mood_source="manual"`; the lock is preserved; `affect_analysis_id` is kept
  only when `affect_suggestion` is non-empty or the replaced mood came from affect, otherwise cleared;
- unchanged mood: `mood_source` and `affect_analysis_id` stay exactly as they were;
- cleared mood: `mood_source=""`; a pending suggestion keeps its `affect_analysis_id`.

The Mood input only previews the source while typing; it does not rewrite the saved entry. Typing a
value and then reverting to the saved one is therefore not a manual change, and `manualMoodEdit()` is a
no-op when the value is unchanged. Only a real value difference sets `mood_source="manual"`.

Pure helpers `ignoreAffectSuggestion()` and `clearAffectScene()` (Python twins
`ignore_affect_suggestion()` / `clear_affect_scene()`) implement **Ignore** and **Clear** without
touching the lock; they are covered by the shared `mood_transitions` drift cases.

`story_stamps` keep using only the accepted `mood`; unapplied suggestions and analysis ids never
affect staleness or prompt/media invalidation.

### Suggestion and apply semantics

- `/suggest` runs once per act on explicit user action and uses the same story, lyric and user context
  plus the conditional affect instruction, but the separate
  `AFFECT_SUGGESTION_SCHEMA={"suggestions": [{"scene": <number>, "suggestion": <string>}]}`.
- It returns per-scene entries with only `scene_id`, `affect_suggestion` and `affect_analysis_id`. The
  client merges them and saves through its existing `saveLayer()` path. It never changes `mood`,
  `mood_source` or `mood_locked`, and a scene without evidence always gets an empty suggestion.
- `/apply` requires the current source identity, `expected_save_revision` and explicit scene ids,
  rejects stale writes, empty suggestions and locked scenes, and writes through the server-side Agent
  API `_persist_session()` so both revision counters advance and open windows receive the external
  change. Accepted mood becomes the suggestion, `mood_source="affect"`, and `affect_analysis_id` is
  retained.
- Ignore (client-side plan edit): clears `affect_suggestion`; accepted mood/source/lock are unchanged;
  `affect_analysis_id` is retained only when `mood_source="affect"`, else cleared.
- Clear (client-side plan edit): removes `affect_suggestion` and `affect_analysis_id`; if
  `mood_source="affect"` it also clears the mood and sets `mood_source=""`. The lock changes only
  through an explicit Lock/Unlock.
- New suggestions, ignores and clears never regenerate prompts or invalidate rendered media. Only an
  accepted mood change uses the existing staleness behavior.

## Slice 3 Story Build integration UI

`web/music_video_builder/story_builder.mjs` renders three distinct values for every scene, using the
metadata above. They are never conflated:

- **Observed affect** — the read-only evidence from `GET /audio_affect/scenes`, with coverage
  percentages, quality and explicit missing/stale/uncalibrated states.
- **Suggested mood** — `affect_suggestion` with its provenance: "suggested from the current analysis",
  "STALE: suggested from an older analysis", "analysis id not recorded", or "current analysis not
  loaded". A suggestion never changes the accepted mood by itself.
- **Accepted mood** — the Mood input plus `mood_source` (`from the story`, `yours`, `accepted
  suggestion`, or `not set`) and `LOCKED` when `mood_locked` is true.

### Per-act suggestions

Each act section has **Suggest Moods From Affect**. It first saves any pending scene-plan edits
through the existing `saveLayer()` path, then posts `project_folder`, `act_id`, the current story
layer, scenes, reference builder and timeline markers to `/suggest`. The returned entries are merged
into the plan, but only `affect_suggestion` and (while a suggestion exists) `affect_analysis_id` are
written. Accepted mood, source and lock are copied unchanged.

- The save passes no staleness marks, so a suggestion never invalidates a beat, a prompt or rendered
  media.
- An empty result leaves existing suggestions untouched and names the backend `reason` in the act's
  `role="alert"` message.
- `AFFECT_DISABLED`, `NO_STORY_PLAN` and request errors are shown in that alert; no session write
  happens on failure.

### Per-scene actions

Every scene row has **Use suggestion**, **Edit**, **Ignore**, **Lock/Unlock** and **Clear**, following
the same invariants as the server:

| Action | Result |
|---|---|
| Use suggestion | `mood = affect_suggestion`, `mood_source = "affect"`, `affect_analysis_id` retained, `affect_suggestion` retained, lock unchanged. Disabled (and guarded) while locked. |
| Edit (typing) | `mood_source = "manual"`, lock preserved, `affect_analysis_id` retained only while a suggestion exists or the replaced mood came from affect. |
| Ignore | Clears `affect_suggestion` only. Accepted mood, source and lock stay; `affect_analysis_id` stays only when `mood_source = "affect"`. |
| Lock / Unlock | Changes `mood_locked` only. |
| Clear | Removes `affect_suggestion` and `affect_analysis_id`; if `mood_source = "affect"` it also clears `mood` and sets the source to `""`. A Story or manual mood and the lock are kept. |

Actions edit the in-memory plan; **Save Scene Plan And Notes** persists them. The Mood input's manual
typing is diffed on save exactly as before, so a changed mood is the user's and an unchanged one keeps
its source and analysis id.

### Apply Suggestions

Each act section has **Apply Suggestions**, which uses the server's own write path:

1. Pending scene-plan edits are saved first.
2. Scenes with an **empty** accepted mood and an unlocked suggestion are applied without a prompt.
3. Every scene with a non-empty, manual or accepted-affect mood asks for its own confirmation naming
   the current mood, its source and the suggested mood. Declining that scene skips it.
4. Locked scenes are excluded. If every suggested scene is locked or declined, nothing is applied and
   the reason is shown.
5. The current main-audio hash is re-read from `/state`. Missing state/hash is an explicit error.
6. `POST /apply` is sent with the chosen `scene_ids`, `expected_save_revision` from
   `getBuilderSessionSaveRevision()`, and `main_audio_sha256`.
7. On success the returned `builder_save_revision` is adopted with
   `syncBuilderSessionSaveRevision()` **before** the in-memory story layer is replaced and re-rendered,
   so no later save can send an older revision. On failure nothing in memory is mutated and the
   `STALE_REVISION`, `SOURCE_CHANGED`, `MOOD_LOCKED`, `SUGGESTION_MISSING` or request error is shown.

Only an accepted mood change uses the existing `story_stamps` staleness chain (mood is part of the
beat print). Suggestions, ignores, clears, locks and analysis ids are not part of any stamp, so they
create no "out of date" warning by themselves and never regenerate a beat or prompt.

### What remains in Slice 3 / before enablement

- An Agent API analysis endpoint: V1 analysis stays UI-initiated. Agent parity currently means an
  already-created map produces the same Story Scene Plan evidence through `project_folder`.
- Model provider adapters, evaluation and calibration (below).

## Slice 0 — provider artifact/config contract

`builder/audio_affect_providers/contract.py` is the provider-neutral contract. It never imports Torch,
ComfyUI, a model runtime or the network. `music2emo.py` and `essentia.py` are adapters that validate the
contract and expose an isolated subprocess entrypoint. `registry.py` computes the dynamic catalog.

### Environment variables

| Variable | Meaning |
|---|---|
| `VRGDG_AUDIO_AFFECT_MUSIC2EMO_MANIFEST` | Absolute path to the sealed Music2Emotion manifest. |
| `VRGDG_AUDIO_AFFECT_MUSIC2EMO_ROOT` | Artifact root containing the hashed Music2Emotion weights. |
| `VRGDG_AUDIO_AFFECT_ESSENTIA_MANIFEST` | Absolute path to the sealed Essentia manifest. |
| `VRGDG_AUDIO_AFFECT_ESSENTIA_ROOT` | Artifact root containing the hashed Essentia models. |

Without these variables the adapters use `builder/audio_affect_providers/manifests/<id>.manifest.json`
and `builder/audio_affect_providers/artifacts/<id>/`. The real machine-specific manifests, taxonomies and
artifact directories are git-ignored; only the invalid example templates are distributed in source.

### Manifest format

The bundled `manifests/*.manifest.example.json` files are templates and are intentionally invalid until
copied, populated and sealed. Exact shape:

```json
{
  "schema_version": 1,
  "provider": {
    "id": "music2emo",
    "version": "1.0",
    "code_revision": "<7-64 lowercase hex commit>",
    "code_source": "<pinned repository + commit URL>"
  },
  "execution": {
    "device": "cpu",
    "python": "/absolute/path/to/isolated/venv/bin/python",
    "runner_module": "vrgdg_audio_affect_runner.music2emo",
    "timeout_seconds": 900
  },
  "audio": {
    "input_sample_rate": 24000,
    "channels": 1,
    "window_us": 30000000,
    "hop_us": 5000000,
    "min_support_us": 5000000
  },
  "artifacts": [
    {
      "id": "mert-encoder",
      "role": "weights",
      "path": "relative/path/inside/artifact/root",
      "sha256": "<64 hex>",
      "size_bytes": 123,
      "required": true
    }
  ],
  "taxonomy": {
    "path": "relative/taxonomy.json",
    "sha256": "<64 hex>"
  },
  "license_audit": {
    "audited": true,
    "auditor": "<name>",
    "date": "YYYY-MM-DD",
    "whole_chain": true,
    "commercial_use": false,
    "redistribution": false,
    "entries": [
      {
        "component_id": "mert-encoder",
        "component": "MERT encoder weights",
        "kind": "weights",
        "spdx": "CC-BY-NC-4.0",
        "source": "<pinned source>",
        "commercial_use": false,
        "redistribution": false
      }
    ]
  },
  "manifest_sha256": "<64 hex over the canonical manifest without this field>"
}
```

Validation rules:

- `provider.id`/`version` must match the adapter; `code_revision` must be a pinned hexadecimal commit,
  not a branch, tag or placeholder. `code_source` records provenance.
- `execution.python` is the **isolated** interpreter. The Builder's own interpreter is rejected and its
  ComfyUI/Torch/ROCm environment is never modified. A separate overlay venv may reuse installed native
  packages through `pyvenv.cfg` and system site packages without installing into ComfyUI.
- `audio.input_sample_rate` must equal the adapter requirement (24 kHz Music2Emotion, 16 kHz Essentia).
  `window_us`/`hop_us` must match the adapter (Music2Emotion 30 s / 5 s; Essentia provider-native window
  with a 5 s hop). `channels` must be 1. A mismatch is `ARTIFACT_INVALID`; nothing is resampled to a
  guess.
- Every listed artifact is required. `path` must be local and relative to the artifact root; absolute
  paths, URLs, `..` escapes and symlink escapes are rejected. Every file's SHA-256 is checked. Missing
  files and hash mismatches are `ARTIFACT_INVALID`; runtime downloads are forbidden.
- The taxonomy file is hashed and parsed. It must declare the same provider/version,
  `dimensional_scope = "static-model-estimate"`, and a unique non-empty label list. Music2Emotion
  requires at least one mood label; Essentia may declare an empty list because it returns VA only.
- The license audit must be `audited=true`, `whole_chain=true`, and include one entry for **every**
  artifact plus the taxonomy, with at least one code and one weights component. Each entry needs an
  SPDX id, source, and boolean `commercial_use`/`redistribution`. `UNKNOWN`/`NOASSERTION`, missing
  entries and contradictory top-level flags are `LICENSE_INVALID`.
- `manifest_sha256` is the canonical hash of the manifest without that field. Editing any value without
  resealing is `ARTIFACT_INVALID`. Seal with:

```bash
python -m builder.audio_affect_providers.music2emo --seal-manifest /path/to/manifest.json
python -m builder.audio_affect_providers.essentia --seal-manifest /path/to/manifest.json
```

### Music2Emotion environment setup on this machine

The Builder's Torch/ROCm installation was not changed. A lightweight uv overlay with system site packages
lives at `/workspace/ComfyUI/output/.providers/envs/music2emo`; its extra packages are outside ComfyUI's
own environment. The interpreter uses patched `pytorch-lightning 2.6.6`.

- Music2Emotion source: `c5f7984f78d9928b841f25bd05a47377c12c58ca`.
- MERT-v1-95M source revision: `12af15fef9d0ac838c3f475bfbbf26d2060dd4f5`.
- The sealed manifest and taxonomy use the default `builder/audio_affect_providers/manifests/` paths.
- Fifteen hashed artifacts (weights, source and config) live under the default ignored
  `builder/audio_affect_providers/artifacts/music2emo/` root. The manifest is machine-specific and ignored.
- `vrgdg_audio_affect_runner.music2emo` is exposed to the overlay through a `.pth` file. It rechecks the
  sealed manifest and every hash before importing Torch, sets Hugging Face offline mode, loads MERT from
  the local directory only, and uses the adapter's exact decode argv with `shell=False`.
- The CPU execution profile prevents an analysis from unexpectedly consuming render VRAM. Temporary
  float32 WAV windows and prediction JSON are removed after the run.
- The combined chain is **noncommercial**. MERT is CC-BY-NC-4.0 and the MTG-Jamendo metadata is
  CC-BY-NC-SA-4.0. No separately verified BTC checkpoint weight license was found, so the bundle is
  restricted to local research use and marked non-redistributable. See
  `research/reports/music2emo-artifact-audit-2026-12-11.json`.

Execution is enabled for experimental review after the real inference smoke. The full bundled track and
live HTTP worker results are recorded in `research/reports/music2emo-real-inference-2026-12-11.json`.
This is not a claim that the labelled benchmark, calibration or Slice 4 human quality gates have passed.

### Essentia environment setup on this machine

Essentia uses a fully separate CPU environment at `/workspace/ComfyUI/output/.providers/envs/essentia`;
it does not import or modify the Builder's Torch/ROCm stack. The runtime is the hash-pinned
`essentia-tensorflow 2.1b6.dev1389` CPython 3.12 wheel with NumPy 2.2.6, PyYAML 6.0.3 and six 1.17.0.

- Eleven artifacts cover the wheel, shared MusiCNN model, DEAM/emoMusic/MuSe v2 heads, metadata and
  license files. `msd-musicnn-1` supplies the 200-dimensional embedding once per 45-second window.
- Each head produces native 1–9 VA. The record's primary VA is the arithmetic mean of the three per-head
  window means; the individual values and patch counts are retained in `model_variants`. No categorical
  mood labels are inferred. Essentia uses a 5-second hop and 5-second minimum support. Only real support
  samples are analyzed—nominal padding never enters MusiCNN. Too little real audio for one patch yields
  an uncovered window, not synthetic VA.
- `vrgdg_audio_affect_runner.essentia` rechecks the sealed manifest and all artifact hashes, then verifies
  the distribution version and every installed payload file against the pinned wheel **before importing
  Essentia**. Inference runs offline with the adapter's exact 16 kHz decode argv.
- MTG models are **noncommercial** under CC-BY-NC-SA-4.0; Essentia code is AGPL-3.0-only. The official
  license-file heading/link inconsistency is documented in
  `research/reports/essentia-artifact-audit-2026-12-11.json`.
- Full-track and live HTTP worker results are in `research/reports/essentia-real-inference-2026-12-11.json`.

### Dynamic availability

`registry.provider_catalog()` is computed from the manifests on every state read (memoized by manifest
mtime). `local_signal` is always available. A model provider is `available=true` only when the manifest,
every artifact hash, the taxonomy, the license audit **and** the pinned runtime probe succeed **and**
model execution is enabled in this build. Until then the catalog shows `artifacts_valid`,
`runtime_ready`, `execution_enabled`, and the exact `reason`. A missing manifest, missing interpreter,
unimportable runner module, bad artifact or bad license each produce a different actionable reason.

`EXECUTION_ENABLED` is `True` for both model providers. It is deliberately not a runtime switch:
availability still requires every artifact, taxonomy, license and runtime check. Experimental execution
wiring remains separate from the incomplete labelled benchmark and Slice 4 quality gate.

### Isolated entrypoint

`python -m builder.audio_affect_providers.music2emo --source <audio> --duration-us <int> --output <json>`
(and the Essentia equivalent) validates the manifest and runtime first, then launches
`execution.runner_module` in the pinned interpreter. The runner receives:

```text
--manifest <path> --manifest-sha256 <hash> --artifacts-root <validated-root>
--source <path> --duration-us <int> --output <path> --window-us <int> --hop-us <int> --min-support-us <int>
--input-sample-rate <int> --decode-json <deterministic FFmpeg argv>
```

It must decode with the supplied argv (never `shell=True`, never a lossy intermediate), run the model,
and write `{"predictions": [...], "warnings": [], "errors": []}`. Each prediction is
`{"valence_native": 1..9, "arousal_native": 1..9, "mood_scores": {...}}`, `null`, or
`{"valid": false}`. The adapter maps those values into the existing `context_windows` shape and rejects
out-of-range/non-finite values and unknown mood labels as `PROVIDER_OUTPUT_INVALID`. No prediction is
ever synthesized by the Builder. When a model itself returns out-of-range or non-finite VA for one
window, the runner does **not** clamp it or abort the other windows: it returns `valid=false`, records a
warning containing the raw-value reason, and the main analysis is marked `partial` with zero valid model
frames for that window. Local intensity and valid model windows remain available. In this environment the entrypoint exits 3 with
`PROVIDER_UNAVAILABLE` and the missing manifest/interpreter path before any inference or output file.

### Deterministic decode and windowing

`decode_command()` returns a fixed FFmpeg argv: `-nostdin -hide_banner -loglevel error -i <path>
-map 0:a:0 -vn -sn -dn -ac 1 -ar <model-rate> -c:a pcm_f32le -f f32le pipe:1`. The source path is one
argument; empty/NUL/option-like paths and shell metacharacters in the FFmpeg binary are rejected.
Execution always uses `shell=False`.

Windowing starts at `0` and advances by the hop. `end_us` is the nominal model span; `support_start_us`/
`support_end_us` are real audio only; `pad_us` is the zero padding. Music2Emotion uses 30 s / 5 s. A
final partial window is kept when at least 5 s remain; a shorter tail is merged into the previous
window by extending its support (and nominal end when needed) so coverage is not dropped. A source
shorter than one window still yields one window. Essentia uses the manifest's provider-native window
and the pinned 5 s hop.

## Evaluation harness (metrics only)

`builder/audio_affect_eval.py` is pure Python and never loads a model or audio. It implements:

- `spearman_rho` — scene-level rho with average ranks for ties; fewer than three pairs or zero variance
  returns `insufficient_data`.
- `native_mae` — mean absolute error on the provider-native 1–9 scale.
- `macro_f1` — rising/falling/stable/mixed, excluding `insufficient_context` from scoring and
  reporting `insufficient_rate`.
- `track_cluster_bootstrap` — percentile interval that resamples whole tracks, so many scenes from one
  song do not inflate significance; one track is `insufficient_data`.
- `krippendorff_alpha` — interval or nominal; requires at least two items with two ratings and reports
  undefined agreement (all values identical) as `insufficient_data`.
- `normalized_entropy` / `mood_entropy_reduction` — per-act mood-string diversity; pass the same
  category pool to both arms.
- `contradiction_rate` / `usable_suggestion_rate` — blind Story Build review, requiring a reason for
  every affect-attributable contradiction.
- `evaluate_scene_rows` — convenience assembly of valence/arousal rho, MAE, baseline rho and trend
  macro-F1 with track-cluster intervals.
- `assemble_evaluation_record` — versioned record (`audio-affect-eval-1`) with a canonical dataset hash
  and the gate result.
- `evaluate_go_no_go` — the versioned gates below. Every gate is `pass`, `fail`,
  `insufficient_data` or `not_evaluated`; the verdict is `go` only when all gates pass, `no_go` if any
  fails, otherwise `not_evaluated`. `recommended_scope` is `full`, `partial`, `intensity_only`, `none` or
  `undetermined`, and `suppressed_outputs` names the evidence that must not ship.

Workflow for a real evaluation (later slice):

1. Build a versioned labelled set (this project's track plus 8–12 tracks across genres/vocal styles;
   short/long scenes, quiet/loud, drops, builds, lyric/delivery conflict).
2. Two reviewers independently label scene valence/arousal/trend on at least 30 adjudicated items.
   Compute `krippendorff_alpha`; require α ≥ 0.6 before interpreting model agreement.
3. Label the deterministic RMS-only baseline on the same scenes. Run both providers and build rows with
   `track_id`; call `evaluate_scene_rows`.
4. Run the blind Story Build review for mood entropy, usable-without-major-edit and adjudicated
   contradictions.
5. Assemble the metrics dict, call `evaluate_go_no_go`, and store the record. Do not claim a pass when a
   metric or gate is missing.

| Gate | Threshold |
|---|---|
| Modeled arousal vs RMS-only, scene Spearman rho | ≥ 10% relative improvement |
| Trend macro-F1 vs RMS-only | ≥ 10% relative improvement |
| Valence scene Spearman rho | ≥ 0.35 |
| Accepted-mood normalized-entropy reduction | ≤ 5% relative |
| Suggestions usable without major edit | ≥ 70% |
| Affect-attributable narrative contradictions | < 10% |
| Manual overrides / functional acceptance | 100% |

## What is deliberately not implemented

- Essentia categorical mood labels. Its installed DEAM/emoMusic/MuSe heads provide dimensional VA only;
  Music2Emotion is the provider that supplies categorical mood probabilities.
- Music2Emotion inference on the separate vocal stem. Model context windows are produced for the main
  mix; vocal analysis remains deterministic local intensity/activity evidence. Vocal records therefore
  use `provider.id="local_signal"` with `selected_provider_id="music2emo"`, never a model-measured claim.
- Model benchmark, human labels, Krippendorff/Spearman/macro-F1 results, calibration, gate decisions and
  production readiness. The evaluation harness exists; the real inference smoke is not a quality pass.
- Any change to the SRT Scene Planner, audio routing, masks, prompts, renders, accepted mood outside
  the explicit apply action, or the storyboard.

## Files

- `builder/audio_affect.py` — source identity, record I/O, preferences/current, jobs, aggregation,
  observation text.
- `builder/audio_affect_providers/__init__.py` — provider package.
- `builder/audio_affect_providers/contract.py` — provider-neutral manifest/artifact/taxonomy/license
  validation, deterministic FFmpeg argv, window planning, prediction mapping and runtime probing.
- `builder/audio_affect_providers/music2emo.py` — pinned Music2Emotion adapter and isolated entrypoint.
- `builder/audio_affect_providers/runner/vrgdg_audio_affect_runner/music2emo.py` — offline hash-checking
  model runner, local MERT loading, deterministic window inference and full mood-score capture.
- `builder/audio_affect_providers/runner/vrgdg_audio_affect_runner/essentia.py` — offline MusiCNN
  embedding and DEAM/emoMusic/MuSe ensemble runner with per-head evidence retention.
- `builder/audio_affect_providers/essentia.py` — pinned Essentia comparison adapter and entrypoint.
- `builder/audio_affect_providers/registry.py` — dynamic provider catalog and descriptor lookup.
- `builder/audio_affect_providers/manifests/*.example.json` — intentionally invalid manifest/taxonomy
  templates that document the exact format; never used until copied, populated and sealed.
- `builder/audio_affect_providers/signal.py` — deterministic local signal features.
- `builder/audio_affect_eval.py` — pure metrics, track-cluster bootstrap, Krippendorff alpha,
  normalized entropy, contradiction/usability rates, versioned evaluation records and go/no-go gates.
- `builder/audio_affect_worker.py` — subprocess CLI for the selected signal/model analysis job.
- `builder/audio_affect_lyrics.py` — read-only approved cue/word and affect alignment with scene summaries
  and lazy access to the narrative brief.
- `builder/audio_affect_brief.py` — substantive track overview, timed notable moments, arc rationale and
  creative options, with one evidence qualifier and no LLM calls.
- `storyboard/story_book.py` — conditional Draft Story musical brief, contract-first prompt integration and
  analysis-id provenance.
- `storyboard/song_structure.py` — optional LLM-inferred musical-function sections, validated as a
  contiguous partition of existing scene boundaries with time-thirds fallback.
- `llm/prompts/affect_guidance.py` — versioned shared affect evidence semantics, uncertainty rules,
  reasoning procedure, counterexamples and observation-to-option output contract.
- `llm/prompts/song_structure.py` — the contract-first structure prompt and bounded JSON schema.
- `storyboard/story_plan.py` — conditional `_scene_line(affect_line=...)`, bounded approved lyric notes,
  Story Build evidence, suggestion production and replan preservation.
- `builder/audio_affect_routes.py` — state/preferences/analyze/scenes/lyric_alignment/suggest/apply/cancel routes,
  including the lock-protected apply commit and cancel-after-promotion handling.
- `builder/save_lock.py` — the process-wide Builder save lock shared by session saves and affect commits.
- `builder/routes.py` — one-line registration call.
- `storyboard/story_revise.py` — Update Story From This Scene with the same mood-preservation rule.
- `storyboard/story_mode.py` — `mood_source`, `mood_locked`, `affect_suggestion`,
  `affect_analysis_id` normalization and the shared `preserved_mood_fields()` rule.
- `llm/prompts/story_mode.py` — conditional contract injection for Draft Story and Scene Plan, the
  evidence instruction, the separate suggestion instruction and `AFFECT_SUGGESTION_SCHEMA`.
- `agent_api/orchestrator/story_mode_orchestrator.py` — passes the server-derived project folder to
  Draft Story and Story Scene Plan, with matching affect provenance.
- `web/music_video_builder/story_mode_data.mjs` — JS twin of the new plan metadata plus the
  `useAffectSuggestion`, `manualMoodEdit` and `setMoodLocked` action helpers.
- `web/music_video_builder/story_builder.mjs` — per-row mood diff in `savePlanEdits()`, the three
  mood values, per-act Suggest/Apply, per-scene actions, and `/apply` revision adoption.
- `web/music_video_builder/audio_affect.mjs` — review UI view/controller: state, preferences,
  analyze/cancel, job polling, inline SVG curves, scene evidence, and visible action-error messages.
- `tests/test_audio_affect.py` — synthetic WAV/project core tests.
- `tests/test_audio_affect_hardening.py` — stale-evidence consumption, compressed decode/temp cleanup,
  apply atomicity against real files, job races, ordering, poll cost, project trust, trend boundary,
  scene-view budget and cleanup/quarantine bounds.
- `tests/test_audio_affect_routes.py` — route, queue, job, cancellation, suggest and apply tests.
- `tests/test_audio_affect_lyrics.py` — approved cue fidelity, scene summaries and prompt notes, missing
  approval/analysis, stale audio, local-only evidence and byte-for-byte read-only guarantees.
- `tests/test_audio_affect_providers.py` — manifest/hash/license/decode/window/prediction/catalog and
  unavailable-execution tests (no model, no network).
- `tests/test_audio_affect_eval.py` — every metric, bootstrap/Krippendorff/entropy/contradiction path,
  versioned record assembly, explicit not-evaluated/insufficient-data and gate tests.
- `tests/test_story_affect.py` — Story Build evidence, substantive track overview and timed moments,
  arc rationale, creative options, one-qualifier formatting, shared interpretation-contract semantics and
  conditional prompt injection, Draft Story prompt inclusion/opt-out, suggestion production,
  inferred-structure validation/fallback and mood preservation.
- `tests/test_agent_api_story_affect.py` — Agent API Draft Story and Scene Plan affect parity, including
  contract-first Draft Story prompts and inferred structure (needs ComfyUI; skipped otherwise).
- `tests/audio_affect_ui.mjs` — frontend suite with fake API/DOM: opt-out, preferences, analyze,
  poll, cancel, errors, source change, curves/fallback, approved lyric bands/word anchors, alignment
  summaries and unavailable states, Story tab musical brief, low-friction batch planning, scene evidence,
  accepted mood, cleanup.
- `tests/audio_affect_story_ui.mjs` — Story Build UI suite: observed/suggested/accepted rendering,
  suggestion staleness, suggest saveLayer and no-mood writes, empty/error visibility, empty-mood
  apply, per-scene replacement confirmation, revision adoption, Use/Edit/Ignore/Lock/Clear
  transitions, analysis-id provenance, no prompt invalidation, and no mutation on failure.
- `tests/story_mode_cases.json`, `tests/story_mode_data.mjs` — Python↔JavaScript metadata drift.
- `docs/AUDIO_AFFECT.md` — this document.

## Test commands

Focused suites (no Torch, no ComfyUI, no model, no network):

```bash
cd comfyui-vrgamedevgirl-fork
python -m pytest tests/test_audio_affect.py tests/test_audio_affect_hardening.py \
  tests/test_audio_affect_routes.py tests/test_audio_affect_lyrics.py tests/test_story_affect.py tests/test_story_acts.py \
  tests/test_story_revise.py tests/test_audio_affect_providers.py tests/test_audio_affect_eval.py -q
```

`test_audio_affect_hardening.py` needs FFmpeg for the compressed-source cases (mp3/flac/ogg) and skips
only those cases when it is missing.

Story Mode data/integration tests. Outside ComfyUI, stub `folder_paths` first because the project
instruction overrides import ComfyUI's module:

```bash
python - <<'PY'
import sys, types, tempfile
sys.modules['folder_paths'] = types.SimpleNamespace(
    get_output_directory=lambda: tempfile.gettempdir(),
    get_input_directory=lambda: tempfile.gettempdir(),
    get_temp_directory=lambda: tempfile.gettempdir(),
)
import pytest
raise SystemExit(pytest.main(['tests/test_story_mode_data.py', 'tests/test_story_acts.py',
                              'tests/test_story_mode_instructions.py', '-q']))
PY
```

Agent parity needs a ComfyUI install (like the other `test_agent_api_*` suites) and is skipped where
ComfyUI's `server` module is unavailable:

```bash
python -m pytest tests/test_agent_api_story_affect.py -q
```

Frontend normalization, review UI and Story Build UI (no browser, no network, no analysis):

```bash
node --test tests/story_mode_data.mjs tests/story_builder_ui.mjs tests/story_builder_data.mjs tests/story_staleness.mjs
node --test tests/audio_affect_ui.mjs tests/audio_affect_story_ui.mjs
```

The core suite verifies source identity and cache hits, independent vocal invalidation and hash-join
rejection, immutable records, failed-promotion visibility, current/history/prune protection, opt-in
defaults, WAV signal determinism, partial/zero overlap, short scenes, the three-centre rule,
rising/falling/mixed/stable trends, native normalisation, union ratios without double counting,
scene realignment without a provider call, payload range mismatches, scene array shape, observation
wording, and a subprocess assertion that importing the module does not import Torch, ComfyUI, or
`folder_paths`.

The route suite verifies project validation and symlink rejection, preference revisions and provider
catalog, future-provider refusal at analysis time, state/history/source freshness, queue-active
refusal, active-job refusal, analyze success and current pointer, missing-vocal degradation, scenes
opt-out and no-inference reaggregation, suggest's disabled gate / no-write contract / suggestion-only
response, apply's revision, source, locked and empty-suggestion refusals plus both counter advances,
verified-process cancellation, PID-reuse/orphan handling, the route registration set, and a real
worker CLI subprocess run.

The hardening suite verifies stale-evidence consumption for a replaced main audio and a replaced or
missing vocal stem (main evidence survives; only vocal fields are dropped), FFmpeg mp3/flac/ogg decode
with source-hash identity, temp cleanup and no leak, the decoder-in-identity rule, the WAV fast path,
a mid-run compressed-source change, history/job timestamp ordering, the trend mixed-range boundary,
the global scene-view budget, per-run job identity (same-run terminal guard, rerun after terminal,
old-run/new-run ordering, live-run protection, vocal-enable rerun, active detection and cancel),
job/temp/corrupt-record cleanup bounds, the
saved-session write gate, one cached source resolution per `/state` poll, `apply` revision and source
re-checks under the real save lock with real session files, and cancel-after-promotion returning
`complete`.

The Story Build suite verifies optional `_scene_line(affect_line=...)`, opt-in and folder/range
validation, no evidence from a missing/folderless project, evidence and its instruction only in acts
that have it, no affect in Act planning, the separate suggestion schema and empty/failed suggestions,
no accepted-mood writes from the producer, every mood-source transition, replan preservation for
locked/manual/affect moods including intentional empty values and LLM failure, act-rebuild carry-over
(including an intentionally empty locked mood and LLM failure), revise-from-scene preservation, and
stale analysis-id clearing. JS tests verify the same normalization through `story_mode_cases.json`,
`normalizeBuilderStoryLayer`, the p05–p95 chart scale, newest-first job/history display, the
typing-then-reverting mood diff, and the per-row `savePlanEdits()` diff.

## Known limitations

- Compressed and odd WAV sources are decoded with the host's FFmpeg; if FFmpeg is missing the analysis
  fails with `AUDIO_DECODE_FAILED` rather than silently reading or guessing bytes. Decoding is
  deterministic but is not bit-identical to every other FFmpeg build/version, so the decoder version is
  part of the analysis identity. Records written before the decoder identity existed keep their old id
  (they stay readable); the next analysis produces the new id and pointer.
- Music2Emotion and Essentia weights and offline runners are installed and execution-enabled for
  experimental review, but no labelled benchmark/quality result exists for either provider.
- The retention count and trend thresholds are versioned defaults that still need evaluation.
- Scene-view retention is a bounded convenience policy: newest 5 per analysis, current/referenced
  analyses protected, and the remaining `MAX_SCENE_VIEWS` (20) budget shared by unprotected views
  newest-first.
- Analysis promotion rechecks the source immediately before promotion, but a rewrite after that check
  and before the atomic replace is outside that promotion guarantee; the next consumption read detects
  it and returns no stale evidence (`source_fresh=false`). `apply` closes its own load→write race with
  the shared save lock.
- Path containment uses `realpath`, so a symlinked `project_audio` is rejected rather than followed.
  Writes additionally require `vrgdg_builder_session.json`, so an existing directory is not a project.
- Queue checks report unavailable queues as warnings rather than blocking; an actually active queue
  still refuses analysis.
- A local-signal analysis has no valence/arousal: only local intensity evidence reaches Story Build.
  Music2Emotion adds static modeled estimates only after full validation; an unavailable model selection
  is refused with an actionable reason rather than silently falling back.
- The Scenes-tab Suggested/Observed/Accepted UI is implemented, but suggestions are never produced
  automatically: every act needs an explicit Suggest Moods From Affect, and accepting one needs either
  Use suggestion + Save or Apply Suggestions.
- Approval of an Agent-side suggestion is not exposed through an Agent API endpoint; applying a
  suggestion is a browser-route action.
- Provider artifact validation is cached by manifest mtime to keep state reads cheap. If an artifact is
  replaced or tampered with while the server keeps running, call `contract.clear_availability_cache()`
  (or restart) to force a re-hash; changing the manifest always invalidates the cache.
- Real model evaluation remains outstanding: produce human labels for 8–12 tracks plus this project's
  track, run the quality benchmark and blind Story Build review, calibrate or abstain as required, and
  record the go/no-go decision. Runtime/RSS smoke measurements do not answer those quality gates. The
  harness reports `not_evaluated`/`insufficient_data` until that data exists. If no affect path passes,
  Story Build remains fully usable without it.

## See also: measured vocal mode

Singing-vs-speaking measurement (SMAD) is a **separate slice with its own store, routes and opt-in**. It
produces per-scene mode evidence for the Story Scene Plan's `story_slice` and performance choice; it is not
an affect provider and never supplies valence, arousal or mood. See [VOCAL_MODE.md](VOCAL_MODE.md).
