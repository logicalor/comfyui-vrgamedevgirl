// Audio Affect (experimental) review UI for the Story Builder.
//
// This module is the frontend for builder/audio_affect_routes.py. It reads the read-only state,
// saves the three preferences, starts and cancels the local-signal job, and shows observed affect
// evidence beside the Scene plan's mood field. It never writes accepted mood, never regenerates a
// prompt or a beat, and never starts an analysis on its own.
//
// The module has no imports and no dependencies: it takes `getJson`/`postJson` from the caller, so a
// test can drive it with fake API and DOM helpers. Colours and spacing follow the Story Builder's
// existing inline-style conventions.
//
// Routes (see builder/audio_affect_routes.py):
//   GET  /vrgdg/music_builder/audio_affect/state?project_folder=...
//   POST /vrgdg/music_builder/audio_affect/preferences
//   POST /vrgdg/music_builder/audio_affect/analyze
//   GET  /vrgdg/music_builder/audio_affect/scenes?project_folder=...
//   GET  /vrgdg/music_builder/audio_affect/lyric_alignment?project_folder=...
//   POST /vrgdg/music_builder/audio_affect/cancel

export const AUDIO_AFFECT_ROUTES = {
  state: "/vrgdg/music_builder/audio_affect/state",
  preferences: "/vrgdg/music_builder/audio_affect/preferences",
  analyze: "/vrgdg/music_builder/audio_affect/analyze",
  scenes: "/vrgdg/music_builder/audio_affect/scenes",
  lyricAlignment: "/vrgdg/music_builder/audio_affect/lyric_alignment",
  suggest: "/vrgdg/music_builder/audio_affect/suggest",
  apply: "/vrgdg/music_builder/audio_affect/apply",
  cancel: "/vrgdg/music_builder/audio_affect/cancel",
};

export const AUDIO_AFFECT_TITLE = "Audio Affect (experimental)";
export const AUDIO_AFFECT_NOTE =
  "Observed audio evidence only. It is estimated and non-binding: it never writes a mood, a prompt or a story decision.";

export const AUDIO_AFFECT_EMPTY_NOTE =
  "No Audio Affect analysis has been run for this song. Nothing is analyzed automatically; press Analyze Audio Affect when you want evidence.";

const DEFAULT_POLL_MS = 2500;
const SCENES_CACHE_MS = 15000;
const TONE = {
  info: { color: "#bae6fd", border: "#1e3a5f", background: "#0b1a2b" },
  warn: { color: "#fde68a", border: "#78350f", background: "#1c1207" },
  error: { color: "#fecaca", border: "#7f1d1d", background: "#1f0a0a" },
  ok: { color: "#bbf7d0", border: "#14532d", background: "#052e16" },
};

function docOf(doc) {
  return doc || globalThis.document;
}

// Merge normalized fields into an existing snapshot. The API shape and the snapshot shape differ,
// so preferences are merged instead of re-normalizing the whole snapshot.
function mergeSnapshot(base, patch) {
  const preferences = patch.preferences ? { ...base.preferences, ...patch.preferences } : base.preferences;
  return {
    ...base,
    ...patch,
    preferences,
    providers: patch.providers || base.providers,
    providersReported: patch.providers ? true : base.providersReported,
    optedIn: Boolean(preferences.use_affect_in_story_build),
  };
}

function el(tag, css = "", text = "", doc = null) {
  const node = docOf(doc).createElement(tag);
  if (css) node.style.cssText = css;
  if (text) node.textContent = text;
  return node;
}

function noteBox(message, tone = "info", doc = null) {
  const colors = TONE[tone] || TONE.info;
  return el("div",
    `font-size:12px;line-height:1.45;color:${colors.color};border:1px solid ${colors.border};border-radius:7px;background:${colors.background};padding:8px;`,
    message, doc);
}

function clockSeconds(seconds) {
  const value = Math.max(0, Number(seconds) || 0);
  return `${Math.floor(value / 60)}:${(value % 60).toFixed(1).padStart(4, "0")}`;
}
export { clockSeconds };

function finite(value) {
  const number = Number(value);
  return Number.isFinite(number) ? number : null;
}

function asArray(value) {
  return Array.isArray(value) ? value : [];
}

function stringList(value) {
  return asArray(value).map((item) => String(item ?? "").trim()).filter(Boolean);
}

// ---------------------------------------------------------------------------------------------
// Pure normalization helpers (no DOM) — used by the controller and directly by tests
// ---------------------------------------------------------------------------------------------

const DEFAULT_PROVIDERS = [{ id: "local_signal", label: "Local signal analyzer", available: true, reason: "" }];

function normalizeProvider(entry) {
  const id = String(entry?.id || "").trim();
  return {
    id,
    label: String(entry?.label || id || "Provider"),
    available: entry?.available === true,
    reason: String(entry?.reason || ""),
  };
}

export function normalizeAudioAffectState(raw) {
  const data = raw && typeof raw === "object" ? raw : {};
  const preferencesRaw = data.preferences && typeof data.preferences === "object" ? data.preferences : {};
  const currentRaw = data.current && typeof data.current === "object" ? data.current : {};
  const providers = asArray(data.providers).map(normalizeProvider).filter((entry) => entry.id);
  const jobs = asArray(data.jobs).map((job) => ({
    analysis_id: String(job?.analysis_id || ""),
    run_id: String(job?.run_id || ""),
    status: String(job?.status || ""),
    pid: job?.pid ?? null,
    started_at: job?.started_at || null,
    finished_at: job?.finished_at || null,
    error: String(job?.error || ""),
    provider: job?.provider && typeof job.provider === "object" ? job.provider : {},
    source_hashes: job?.source_hashes && typeof job.source_hashes === "object" ? job.source_hashes : {},
    result: job?.result && typeof job.result === "object" ? job.result : {},
  })).sort((left, right) => String(right.started_at || right.finished_at || "").localeCompare(String(left.started_at || left.finished_at || "")));
  const runningJob = jobs.find((job) => job.status === "running") || null;
  // Newest first by its own start/finish time; the latest job is the one actually latest, not the hash order.
  const latestJob = jobs.length ? jobs[0] : null;
  const sourceRaw = data.source && typeof data.source === "object" ? data.source : { available: false };
  return {
    projectFolder: String(data.project_folder || ""),
    preferences: {
      provider_id: String(preferencesRaw.provider_id || ""),
      include_vocal: Boolean(preferencesRaw.include_vocal),
      use_affect_in_story_build: Boolean(preferencesRaw.use_affect_in_story_build),
      preferences_revision: Number(preferencesRaw.preferences_revision) || 0,
      signal_version: String(preferencesRaw.signal_version || ""),
    },
    providers: providers.length ? providers : DEFAULT_PROVIDERS,
    providersReported: providers.length > 0,
    source: {
      available: sourceRaw.available === true,
      basename: String(sourceRaw.basename || ""),
      content_sha256: String(sourceRaw.content_sha256 || "").toLowerCase(),
      duration_us: Number(sourceRaw.duration_us) || 0,
      sample_rate: sourceRaw.sample_rate ?? null,
      code: String(sourceRaw.code || ""),
      error: String(sourceRaw.error || ""),
    },
    sourceFresh: data.source_fresh === true ? true : data.source_fresh === false ? false : null,
    current: {
      main_analysis_id: String(currentRaw.main_analysis_id || ""),
      vocal_analysis_id: currentRaw.vocal_analysis_id ? String(currentRaw.vocal_analysis_id) : null,
      preferences_revision: Number(currentRaw.preferences_revision) || 0,
    },
    mainRecord: data.main_record && typeof data.main_record === "object" ? data.main_record : null,
    mainError: String(data.main_error || ""),
    vocalError: String(data.vocal_error || ""),
    vocalJoined: data.vocal_joined === true,
    vocalFresh: data.vocal_fresh === true ? true : data.vocal_fresh === false ? false : null,
    vocalReanalyzeReason: String(data.vocal_reanalyze_reason || ""),
    sourceReanalyzeReason: String(data.source_reanalyze_reason || ""),
    // Newest first: the backend sorts by created_at, and the view shows the most recent analyses.
    history: asArray(data.history).map((entry) => ({
      analysis_id: String(entry?.analysis_id || ""),
      created_at: entry?.created_at || null,
      status: String(entry?.status || ""),
      kind: String(entry?.kind || "main"),
      main_audio_sha256: String(entry?.main_audio_sha256 || ""),
    })),
    jobs,
    runningJob,
    latestJob,
    hasAnalysis: Boolean(currentRaw.main_analysis_id) || Boolean(data.main_record),
    optedIn: Boolean(preferencesRaw.use_affect_in_story_build),
  };
}

export function providerOptions(snapshot) {
  const providers = asArray(snapshot?.providers);
  const selected = String(snapshot?.preferences?.provider_id || "");
  const options = providers.map((provider) => ({
    value: provider.id,
    label: provider.available ? provider.label : `${provider.label} — unavailable`,
    disabled: !provider.available,
    reason: provider.reason,
  }));
  // A stored future provider must stay visible and selectable so the user can move back to a real one.
  if (selected && !providers.some((provider) => provider.id === selected)) {
    options.unshift({ value: selected, label: `${selected} — selected but unavailable`, disabled: false, reason: "" });
  }
  const selectedEntry = providers.find((provider) => provider.id === selected);
  return {
    options,
    selected,
    selectedAvailable: selectedEntry ? selectedEntry.available : !selected,
    selectedLabel: selectedEntry?.label || selected,
    selectedReason: selectedEntry?.reason || (selected ? "This provider is not implemented." : ""),
  };
}

export function signalPoints(record) {
  const windows = asArray(record?.signal_windows)
    .filter((window) => window && typeof window === "object")
    .filter((window) => Number(window.coverage?.valid_signal_frames) > 0);
  const raw = windows.map((window) => {
    const start = Number(window.start_us) || 0;
    const end = Number(window.end_us) || start;
    const local = window.local && typeof window.local === "object" ? window.local : {};
    return {
      start: start / 1e6,
      end: end / 1e6,
      center: (start + end) / 2e6,
      rms: finite(local.rms),
      onsetDensity: finite(local.onset_density),
      attack: finite(local.attack),
      vocalActivity: finite(local.vocal_activity),
    };
  }).filter((point) => point.end > point.start);
  const rmsValues = raw.map((point) => point.rms).filter((value) => value !== null);
  // Same p05-p95 local normalisation the backend uses for local intensity (`_track_normalizer`), so the
  // curve and the backend's mean/p05/p95 describe the same scale. The absolute RMS stays in the table.
  const low = rmsValues.length ? percentile(rmsValues, 5) : 0;
  const high = rmsValues.length ? percentile(rmsValues, 95) : 0;
  const span = high - low;
  const points = raw.map((point) => ({
    ...point,
    rmsRelative: point.rms === null ? null : span > 0 ? Math.max(0, Math.min(1, (point.rms - low) / span)) : 0,
  }));
  const onsetValues = raw.map((point) => point.onsetDensity).filter((value) => value !== null);
  return {
    points,
    count: points.length,
    durationSeconds: points.length ? points[points.length - 1].end : 0,
    rmsP05P95: rmsValues.length ? [low, high] : null,
    rmsAbsoluteRange: rmsValues.length ? [Math.min(...rmsValues), Math.max(...rmsValues)] : null,
    maxOnsetDensity: onsetValues.length ? Math.max(...onsetValues) : null,
  };
}

// Linear-interpolated percentile, matching the backend's `_percentile` (and not NumPy's version default).
export function percentile(values, percent) {
  const ordered = asArray(values).map(Number).filter((value) => Number.isFinite(value)).sort((a, b) => a - b);
  if (!ordered.length) return 0;
  if (ordered.length === 1) return ordered[0];
  const position = (ordered.length - 1) * (Math.max(0, Math.min(100, Number(percent) || 0)) / 100);
  const lower = Math.floor(position);
  const upper = Math.ceil(position);
  if (lower === upper) return ordered[lower];
  const fraction = position - lower;
  return ordered[lower] * (1 - fraction) + ordered[upper] * fraction;
}

export function contextPoints(record) {
  const windows = asArray(record?.context_windows)
    .filter((window) => window && typeof window === "object")
    .filter((window) => Number(window.coverage?.valid_model_frames) > 0);
  return windows.map((window) => {
    const start = Number(window.support_start_us ?? window.start_us) || 0;
    const end = Number(window.support_end_us ?? window.end_us) || start;
    const context = window.context && typeof window.context === "object" ? window.context : {};
    const valence = finite(context.valence_native);
    const arousal = finite(context.arousal_native);
    return {
      center: (start + end) / 2e6,
      start: start / 1e6,
      end: end / 1e6,
      // Native 1-9 -> display-only -1..1, the same mapping the backend uses for words.
      valence: valence === null ? null : (valence - 5) / 4,
      arousal: arousal === null ? null : (arousal - 5) / 4,
      nativeValence: valence,
      nativeArousal: arousal,
    };
  }).filter((point) => point.end >= point.start);
}

export function coveragePercentText(value) {
  const number = finite(value);
  if (number === null) return "not reported";
  return `${Math.round(Math.max(0, Math.min(1, number)) * 100)}%`;
}

const QUALITY_TEXT = {
  uncalibrated: "Uncalibrated (default thresholds, no model provider)",
  partial: "Partial coverage",
  insufficient_coverage: "Insufficient coverage (no measured evidence)",
};

// What the Scene plan shows beside the mood field. Returns explicit states instead of neutral zeros.
export function sceneAffectEvidence(entry) {
  if (!entry || typeof entry !== "object") {
    return {
      state: "missing",
      chips: [],
      lines: ["No Audio Affect evidence for this scene. It may be a new analysis target, a changed scene range, or no analysis yet."],
      observation: "",
    };
  }
  const coverage = entry.coverage && typeof entry.coverage === "object" ? entry.coverage : {};
  const context = entry.context && typeof entry.context === "object" ? entry.context : {};
  const local = entry.local_intensity && typeof entry.local_intensity === "object" ? entry.local_intensity : {};
  const quality = String(coverage.quality || "");
  const contextKnown = finite(coverage.context_ratio) !== null;
  const signalKnown = finite(coverage.signal_ratio) !== null;
  const chips = [
    { label: `Context coverage ${coveragePercentText(coverage.context_ratio)}`, known: contextKnown },
    { label: `Signal coverage ${coveragePercentText(coverage.signal_ratio)}`, known: signalKnown },
  ];
  if (quality) chips.push({ label: QUALITY_TEXT[quality] || quality, known: true, quality });
  else chips.push({ label: "Coverage quality not reported", known: false });
  const lines = [];
  const observation = String(entry.observation_text || "").trim();
  if (observation) lines.push(observation);
  if (local.trend && local.mean !== null && local.mean !== undefined) {
    lines.push(`Local intensity: ${String(local.trend).replaceAll("_", " ")}, mean ${Number(local.mean).toFixed(2)} of the track's own range.`);
  } else if (local.trend) {
    lines.push(`Local intensity: ${String(local.trend).replaceAll("_", " ")}.`);
  } else {
    lines.push("Local intensity not reported for this scene.");
  }
  if (context.status === "ok") {
    const valence = finite(context.valence_native_mean);
    const arousal = finite(context.arousal_native_mean);
    lines.push(`Modeled context: valence ${valence === null ? "not reported" : ((valence - 5) / 4).toFixed(2)}, arousal ${arousal === null ? "not reported" : ((arousal - 5) / 4).toFixed(2)} (display scale -1 to 1).`);
  } else {
    lines.push("No modeled context evidence: this analysis has no valid model windows for this scene.");
  }
  lines.push("Evidence only. A suggestion is optional and never overwrites the accepted mood until you use it.");
  return { state: "ok", chips, lines, observation, quality };
}

export function normalizeMusicalBrief(raw) {
  const data = raw && typeof raw === "object" ? raw : {};
  return {
    available: data.available === true,
    reason: String(data.reason || ""),
    analysisId: String(data.analysis_id || ""),
    briefText: String(data.brief_text || ""),
    trackSummary: String(data.track_summary || ""),
    arcHint: String(data.arc_hint || ""),
    arcRationale: String(data.arc_rationale || ""),
    creativeImplications: stringList(data.creative_implications),
    notableMoments: asArray(data.notable_moments).map((moment) => ({
      kind: String(moment?.kind || ""),
      start_us: Number(moment?.start_us) || 0,
      text: String(moment?.text || ""),
    })),
    structure: {
      source: String(data.structure?.source || ""),
      reason: String(data.structure?.reason || ""),
      sections: asArray(data.structure?.sections).map((section) => ({
        label: String(section?.label || ""),
        start_us: Number(section?.start_us) || 0,
        end_us: Number(section?.end_us) || 0,
        rationale: String(section?.rationale || ""),
      })),
    },
    moodTop: asArray(data.mood_top).map((item) => ({ label: String(item?.label || ""), score: finite(item?.score) })),
    coverage: data.coverage && typeof data.coverage === "object" ? data.coverage : {},
    sections: asArray(data.sections).map((section) => ({
      label: String(section?.label || ""),
      start_us: Number(section?.start_us) || 0,
      end_us: Number(section?.end_us) || 0,
      summary: String(section?.summary || ""),
      rationale: String(section?.rationale || ""),
      evidence: section?.evidence && typeof section.evidence === "object" ? section.evidence : {},
    })),
    track: data.track && typeof data.track === "object" ? data.track : {},
    lyricApproval: data.lyric_approval && typeof data.lyric_approval === "object" ? data.lyric_approval : {},
  };
}

// Approved lyric/affect alignment is read-only review data. Cue text and times come only from the
// approval-bound snapshot; affect evidence is optional and never invents a value for an uncovered cue.
export function normalizeLyricAlignment(raw) {
  const data = raw && typeof raw === "object" ? raw : {};
  const cues = asArray(data.cues).map((cue) => {
    const evidence = cue?.evidence && typeof cue.evidence === "object" ? cue.evidence : {};
    return {
      cue_id: String(cue?.cue_id || ""),
      position: Number(cue?.position) || 0,
      start_us: Number(cue?.start_us) || 0,
      end_us: Number(cue?.end_us) || 0,
      text: String(cue?.text || ""),
      stem_label: String(cue?.stem_label || ""),
      words_status: String(cue?.words_status || ""),
      words: asArray(cue?.words).map((word) => ({
        start_us: Number(word?.start_us) || 0,
        end_us: Number(word?.end_us) || 0,
        text: String(word?.text || ""),
      })),
      evidence: {
        status: String(evidence.status || "no_analysis"),
        observation_text: String(evidence.observation_text || ""),
        context: evidence.context && typeof evidence.context === "object" ? evidence.context : {},
        local_intensity: evidence.local_intensity && typeof evidence.local_intensity === "object" ? evidence.local_intensity : {},
        coverage: evidence.coverage && typeof evidence.coverage === "object" ? evidence.coverage : {},
      },
    };
  }).filter((cue) => cue.cue_id && cue.end_us > cue.start_us);
  return {
    approved: data.approved === true,
    available: data.available === true,
    reason: String(data.reason || ""),
    storyBuildEnabled: data.story_build_enabled === true,
    approval: data.approval && typeof data.approval === "object" ? data.approval : {},
    audio: data.audio && typeof data.audio === "object" ? data.audio : {},
    analysisId: String(data.analysis_id || ""),
    sourceFresh: data.source_fresh === true ? true : data.source_fresh === false ? false : null,
    vocalFresh: data.vocal_fresh === true ? true : data.vocal_fresh === false ? false : null,
    vocalReanalyzeReason: String(data.vocal_reanalyze_reason || ""),
    cues,
    scenes: asArray(data.scenes).map((scene) => ({
      scene_id: String(scene?.scene_id || ""),
      start_us: Number(scene?.start_us) || 0,
      end_us: Number(scene?.end_us) || 0,
      cue_ids: stringList(scene?.cue_ids),
      evidence: scene?.evidence && typeof scene.evidence === "object" ? scene.evidence : {},
    })),
    musicalBrief: normalizeMusicalBrief(data.musical_brief),
  };
}

export function lyricCuesForScene(cues, scene) {
  const start = Number(scene?.start_us) || 0;
  const end = Number(scene?.end_us) || 0;
  return asArray(cues).filter((cue) => {
    const midpoint = (cue.start_us + cue.end_us) / 2;
    return start <= midpoint && (midpoint < end || (scene?.is_last === true && midpoint === end));
  });
}

export function lyricCueSummary(cue) {
  const time = `${clockSeconds(cue.start_us / 1e6)}–${clockSeconds(cue.end_us / 1e6)}`;
  const lyric = cue.text ? `“${cue.text}”` : "(no lyric text in this cue)";
  const evidence = cue.evidence || {};
  const observation = String(evidence.observation_text || "").trim();
  const status = String(evidence.status || "no_analysis").replaceAll("_", " ");
  return `${time} ${lyric}: ${observation || `No affect evidence (${status}).`}`;
}

// A visible message for every Story Build action error, keyed by the route's stable code.
export function audioAffectActionMessage(error, fallback = "The Audio Affect request failed.") {
  const code = String(error?.data?.code || "");
  const details = error?.data?.details && typeof error.data.details === "object" ? error.data.details : {};
  const ids = Array.isArray(details.scene_ids) ? details.scene_ids.map(String) : [];
  const suffix = ids.length ? ` (${ids.join(", ")})` : "";
  const messages = {
    AFFECT_DISABLED: "Use affect in Story Build is disabled. Enable it in the Song tab before suggesting moods; the analysis is kept.",
    NO_STORY_PLAN: "There is no story scene plan to use here yet. Plan the scenes first.",
    INVALID_REQUEST: `${String(error?.message || "The request was refused.")} Nothing was changed.`,
    STALE_REVISION: "The project changed since the scene plan was read. Nothing was applied; re-read the plan and try again.",
    SOURCE_CHANGED: "The song changed since it was analyzed. Nothing was applied; analyze again for the current song.",
    MOOD_LOCKED: `Locked scenes keep their mood${suffix}. Unlock them before applying a suggestion.`,
    SUGGESTION_MISSING: `No affect suggestion exists${suffix}. Suggest moods for this act first.`,
    SESSION_MISSING: "The saved Builder session was not found. Nothing was applied.",
  };
  return messages[code] || `${fallback} ${String(error?.message || error)}`.trim();
}

// ---------------------------------------------------------------------------------------------
// Controller
// ---------------------------------------------------------------------------------------------

function defaultScheduler() {
  return {
    setTimeout: (fn, ms) => setTimeout(fn, ms),
    clearTimeout: (handle) => clearTimeout(handle),
  };
}

export function createAudioAffectController({
  getJson,
  postJson,
  projectFolder = () => "",
  pollMs = DEFAULT_POLL_MS,
  scheduler = null,
  now = () => Date.now(),
  doc = null,
} = {}) {
  if (typeof getJson !== "function" || typeof postJson !== "function") {
    throw new Error("createAudioAffectController needs getJson and postJson.");
  }
  const rootDoc = () => docOf(doc);
  const timers = scheduler || defaultScheduler();
  let snapshot = normalizeAudioAffectState({});
  let stateError = "";
  let actionError = "";
  let actionNotice = "";
  let disposed = false;
  let timer = null;
  let refreshing = null;
  let analyzing = false;
  let cancelling = false;
  let scenesPayload = null;
  let scenesError = "";
  let scenesFetchedAt = 0;
  let lyricPayload = null;
  let lyricError = "";
  let lyricFetchedAt = 0;
  let lyricLoading = null;
  let sceneSlots = null;
  let sceneBanner = null;
  let sceneOnUpdate = null;
  let songSection = null;
  let jobSourceHash = "";
  let sourceChangedWhileRunning = false;
  const listeners = new Set();
  const folder = () => String(projectFolder() || "").trim();

  function subscribe(listener) {
    listeners.add(listener);
    return () => listeners.delete(listener);
  }

  function notify() {
    for (const listener of [...listeners]) {
      if (disposed) return;
      try {
        listener(view());
      } catch (error) {
        console.warn("[VRGDG Audio Affect] Listener failed", error);
      }
    }
  }

  function view() {
    return {
      snapshot,
      stateError,
      actionError,
      actionNotice,
      analyzing,
      cancelling,
      scenes: scenesPayload,
      scenesError,
      lyricAlignment: lyricPayload,
      lyricError,
      sourceChangedWhileRunning,
    };
  }

  function stopPolling() {
    if (timer !== null) {
      timers.clearTimeout(timer);
      timer = null;
    }
  }

  function schedulePoll() {
    stopPolling();
    if (disposed || !snapshot.runningJob) return;
    timer = timers.setTimeout(() => {
      timer = null;
      void poll();
    }, pollMs);
  }

  async function poll() {
    if (disposed) return;
    timer = null;
    const updated = await refreshState();
    if (disposed) return;
    // refreshState schedules the next poll while a job runs. A failed poll keeps the job visible
    // and the alert explains the state, so a retry is safe.
    if (!updated && snapshot.runningJob && !sourceChangedWhileRunning) schedulePoll();
  }

  async function loadLyricAlignment({ force = false } = {}) {
    if (disposed) return false;
    const project = folder();
    if (!project) {
      lyricError = "No project folder is open, so approved lyric timing cannot be read.";
      notify();
      return false;
    }
    if (!force && lyricPayload && now() - lyricFetchedAt < SCENES_CACHE_MS) return true;
    if (lyricLoading) return lyricLoading;
    lyricLoading = (async () => {
      try {
        const data = await getJson(`${AUDIO_AFFECT_ROUTES.lyricAlignment}?project_folder=${encodeURIComponent(project)}`);
        if (disposed) return false;
        lyricPayload = normalizeLyricAlignment(data);
        lyricError = "";
        lyricFetchedAt = now();
        return true;
      } catch (error) {
        if (disposed) return false;
        lyricPayload = null;
        lyricError = `Could not read approved lyric–affect alignment: ${String(error?.message || error)}`;
        return false;
      } finally {
        lyricLoading = null;
      }
    })();
    const ok = await lyricLoading;
    if (!disposed) notify();
    return ok === true;
  }

  async function refreshState() {
    if (disposed) return false;
    if (refreshing) return refreshing;
    const project = folder();
    if (!project) {
      stateError = "No project folder is open, so Audio Affect cannot read the song.";
      stopPolling();
      notify();
      return false;
    }
    const wasRunning = Boolean(snapshot.runningJob);
    refreshing = (async () => {
      try {
        const data = await getJson(`${AUDIO_AFFECT_ROUTES.state}?project_folder=${encodeURIComponent(project)}`);
        if (disposed) return false;
        snapshot = normalizeAudioAffectState(data);
        stateError = "";
        // A changed song or analysis identity makes cached lyric alignment stale as well as the curves.
        const live = snapshot.source.content_sha256;
        const nextAnalysisId = String(snapshot.mainRecord?.analysis_id || "");
        const alignmentStale = Boolean(lyricPayload && lyricPayload.analysisId !== nextAnalysisId);
        if (alignmentStale) {
          lyricPayload = null;
          lyricFetchedAt = 0;
          void loadLyricAlignment({ force: true });
        }
        // A changed song makes any in-flight job's target stale: say so and stop polling.
        if (snapshot.runningJob && jobSourceHash && live && live !== jobSourceHash) {
          lyricPayload = null;
          lyricFetchedAt = 0;
          void loadLyricAlignment({ force: true });
          sourceChangedWhileRunning = true;
          actionError = "The song changed while the analysis was running. Its result would be for the previous audio; analyze again to measure the current song.";
          stopPolling();
        } else if (snapshot.runningJob) {
          // Reopening the window on a running job resumes polling without starting a new one.
          schedulePoll();
        } else if (wasRunning) {
          // The job finished or stopped: scene and approved-lyric evidence are now out of date.
          scenesFetchedAt = 0;
          lyricFetchedAt = 0;
          stopPolling();
          void loadLyricAlignment({ force: true });
        }
        return true;
      } catch (error) {
        if (disposed) return false;
        stateError = `Could not read Audio Affect state: ${String(error?.message || error)}`;
        return false;
      } finally {
        refreshing = null;
      }
    })();
    const ok = await refreshing;
    if (!disposed) {
      notify();
      if (sceneSlots) sceneOnUpdate?.();
      if (wasRunning && !snapshot.runningJob && sceneSlots) void loadScenes();
    }
    return ok === true;
  }

  async function savePreferences(patch) {
    const project = folder();
    if (!project) {
      actionError = "No project folder is open, so Audio Affect preferences cannot be saved.";
      notify();
      return false;
    }
    actionError = "";
    actionNotice = "";
    try {
      const payload = { project_folder: project, ...patch };
      const data = await postJson(AUDIO_AFFECT_ROUTES.preferences, payload);
      if (disposed) return false;
      const saved = data?.preferences && typeof data.preferences === "object" ? data.preferences : {};
      snapshot = mergeSnapshot(snapshot, {
        preferences: saved,
        providers: asArray(data?.providers).length ? asArray(data.providers).map(normalizeProvider) : null,
      });
      scenesFetchedAt = 0; // opting in/out changes what the Scene plan may show
      if (patch.use_affect_in_story_build !== undefined) scenesPayload = null; // no stale evidence after an opt-out
      actionNotice = patch.use_affect_in_story_build === undefined
        ? "Preferences saved. They apply to the next analysis; nothing is re-analyzed or rewritten."
        : "Story Build preference saved. The Scene plan shows or hides evidence; no prompt, beat or mood is rewritten.";
      notify();
      if (sceneSlots) await loadScenes();
      await loadLyricAlignment({ force: true });
      return true;
    } catch (error) {
      if (disposed) return false;
      actionError = preferenceErrorMessage(error);
      notify();
      return false;
    }
  }

  function preferenceErrorMessage(error) {
    const code = String(error?.data?.code || "");
    if (code === "UNSUPPORTED_PROVIDER") return "That provider is not implemented. Only the Local signal analyzer can run.";
    if (code === "INVALID_PREFERENCES") return `The preference was refused: ${String(error?.message || error)}`;
    return `Could not save the Audio Affect preference: ${String(error?.message || error)}`;
  }

  async function analyze() {
    if (analyzing || snapshot.runningJob) return false;
    const project = folder();
    if (!project) {
      actionError = "No project folder is open, so there is nothing to analyze.";
      notify();
      return false;
    }
    const hash = snapshot.source.content_sha256;
    if (!snapshot.source.available || !hash) {
      actionError = "The project's main audio is not available, so Audio Affect cannot analyze it.";
      notify();
      return false;
    }
    analyzing = true;
    actionError = "";
    actionNotice = "";
    sourceChangedWhileRunning = false;
    notify();
    try {
      const payload = {
        project_folder: project,
        main_audio_sha256: hash,
        provider_id: snapshot.preferences.provider_id || "local_signal",
        include_vocal: snapshot.preferences.include_vocal,
      };
      const data = await postJson(AUDIO_AFFECT_ROUTES.analyze, payload);
      if (disposed) return false;
      const job = data?.job && typeof data.job === "object" ? data.job : null;
      jobSourceHash = String(job?.source_hashes?.main_audio_sha256 || data?.source?.content_sha256 || hash);
      if (job) {
        const others = snapshot.jobs.filter((entry) => entry.analysis_id !== job.analysis_id);
        const running = { ...job, status: String(job.status || "running") };
        snapshot = {
          ...snapshot,
          jobs: [running, ...others],
          runningJob: running.status === "running" ? running : snapshot.runningJob,
          latestJob: running,
          providers: asArray(data?.providers).length ? asArray(data.providers).map(normalizeProvider) : snapshot.providers,
        };
      }
      actionNotice = "Analysis started. It runs on the local audio signals in the background.";
      analyzing = false;
      notify();
      schedulePoll();
      return true;
    } catch (error) {
      if (disposed) return false;
      analyzing = false;
      actionError = analyzeErrorMessage(error);
      if (String(error?.data?.code || "") === "JOB_ACTIVE") {
        // Re-read so the already-running job and its cancel button become visible.
        await refreshState();
      }
      notify();
      return false;
    }
  }

  function analyzeErrorMessage(error) {
    const code = String(error?.data?.code || "");
    if (code === "QUEUE_BUSY") {
      return `Analysis is paused because a render queue is busy. ${String(error?.data?.details?.queue?.reasons?.join?.(" ") || error?.message || "")}`.trim();
    }
    if (code === "JOB_ACTIVE") return "An Audio Affect analysis is already running for this project. Wait for it or cancel it.";
    if (code === "SOURCE_CHANGED") return "The song changed since the state was read. Refresh the state and analyze again.";
    if (code === "UNSUPPORTED_PROVIDER") return "The selected provider cannot run yet. Choose the Local signal analyzer.";
    return `Could not start the Audio Affect analysis: ${String(error?.message || error)}`;
  }

  async function cancel() {
    const job = snapshot.runningJob;
    if (!job || cancelling) return false;
    cancelling = true;
    actionError = "";
    actionNotice = "";
    notify();
    try {
      const data = await postJson(AUDIO_AFFECT_ROUTES.cancel, {
        project_folder: folder(),
        analysis_id: job.analysis_id,
      });
      if (disposed) return false;
      const status = String(data?.status || "cancelled");
      const reason = String(data?.reason || "");
      snapshot = {
        ...snapshot,
        runningJob: null,
        jobs: snapshot.jobs.map((entry) => (entry.analysis_id === job.analysis_id
          ? { ...entry, status, error: status === "orphaned" ? reason : entry.error }
          : entry)),
      };
      stopPolling();
      cancelling = false;
      actionNotice = status === "cancelled"
        ? "Analysis cancelled. No record was promoted."
        : status === "complete"
          ? "The analysis finished before the cancellation completed; its promoted record was kept."
          : `The job was not signalled: ${reason || status}.`;
      scenesFetchedAt = 0;
      notify();
      await refreshState();
      return true;
    } catch (error) {
      if (disposed) return false;
      cancelling = false;
      actionError = `Could not cancel the Audio Affect analysis: ${String(error?.message || error)}`;
      notify();
      return false;
    }
  }

  // -------------------------------------------------------------------------------------------
  // Scenes (/scenes) — fetched on demand, never polled, because the endpoint writes a view
  // -------------------------------------------------------------------------------------------

  function scenesAreFresh() {
    return scenesPayload !== null && now() - scenesFetchedAt < SCENES_CACHE_MS;
  }

  async function loadScenes({ force = false } = {}) {
    const project = folder();
    if (!project) {
      scenesError = "No project folder is open, so scene evidence cannot be read.";
      fillSceneSlots();
      return false;
    }
    if (!force && scenesAreFresh()) {
      fillSceneSlots();
      return true;
    }
    try {
      const data = await getJson(`${AUDIO_AFFECT_ROUTES.scenes}?project_folder=${encodeURIComponent(project)}`);
      if (disposed) return false;
      scenesPayload = {
        enabled: data?.enabled === true,
        scenes: asArray(data?.scenes),
        reason: String(data?.reason || ""),
        source_fresh: data?.source_fresh === true ? true : data?.source_fresh === false ? false : null,
        vocal_fresh: data?.vocal_fresh === true ? true : data?.vocal_fresh === false ? false : null,
        vocal_reanalyze_reason: String(data?.vocal_reanalyze_reason || ""),
        main_analysis_id: String(data?.main_analysis_id || ""),
        scene_revision: Number(data?.scene_revision) || 0,
        dropped_scene_ids: asArray(data?.dropped_scene_ids).map(String),
      };
      scenesError = "";
      scenesFetchedAt = now();
      fillSceneSlots();
      return true;
    } catch (error) {
      if (disposed) return false;
      scenesPayload = null;
      scenesFetchedAt = 0;
      scenesError = `Could not read scene affect evidence: ${String(error?.message || error)}`;
      fillSceneSlots();
      return false;
    }
  }

  function invalidateScenes() {
    scenesFetchedAt = 0;
  }

  function sceneEntry(sceneId) {
    if (!scenesPayload?.enabled) return null;
    return scenesPayload.scenes.find((entry) => String(entry?.scene_id || "") === String(sceneId)) || null;
  }

  function fillSceneSlots() {
    if (!sceneSlots) return;
    const doc = rootDoc();
    for (const [sceneId, slot] of sceneSlots) {
      if (!slot) continue;
      slot.textContent = "";
      if (scenesError) {
        slot.append(noteBox(scenesError, "error", doc));
        if (slot.style) slot.style.display = "";
        continue;
      }
      if (!scenesPayload) {
        slot.append(el("div", "font-size:11px;color:#94a3b8;", "Checking Audio Affect evidence…", doc));
        if (slot.style) slot.style.display = "";
        continue;
      }
      // An opt-out shows no evidence at all: the mood field stays exactly as the user left it.
      if (!scenesPayload.enabled) {
        if (slot.style) slot.style.display = "none";
        continue;
      }
      const entry = sceneEntry(sceneId);
      if (!entry) {
        slot.append(el("div", "font-size:11px;color:#fbbf24;line-height:1.4;",
          "No affect evidence for this scene (no current analysis, or the scene range changed).", doc));
        if (slot.style) slot.style.display = "";
        continue;
      }
      slot.append(sceneEvidenceBlock(entry, doc));
      if (slot.style) slot.style.display = slot.textContent ? "" : "none";
    }
    renderSceneBanner();
    sceneOnUpdate?.();
  }

  function renderSceneBanner() {
    if (!sceneBanner) return;
    const doc = rootDoc();
    sceneBanner.textContent = "";
    if (scenesError) {
      sceneBanner.append(noteBox(scenesError, "error", doc));
      return;
    }
    if (scenesPayload && !scenesPayload.enabled) return;
    if (scenesPayload && !scenesPayload.scenes.length) {
      sceneBanner.append(noteBox(
        "Audio Affect is on for Story Build, but there is no scene evidence yet. " + (scenesPayload.reason || "Analyze the song in the Song tab, then open this tab again."),
        "warn", doc));
      return;
    }
    if (snapshot.runningJob) {
      sceneBanner.append(noteBox("An Audio Affect analysis is running. Scene evidence updates when it finishes.", "info", doc));
    }
    if (scenesPayload?.vocal_fresh === false && scenesPayload.scenes.length) {
      sceneBanner.append(noteBox(
        "Vocal evidence is stale: " + (scenesPayload.vocal_reanalyze_reason || "the vocal stem changed or is missing.") + " Main evidence is shown without it.",
        "warn", doc));
    }
  }

  function sceneEvidenceBlock(entry, doc) {
    const model = sceneAffectEvidence(entry);
    const box = el("div", "border:1px solid #155e75;border-radius:7px;background:#082f49;padding:7px;display:flex;flex-direction:column;gap:4px;", "", doc);
    const head = el("div", "font-size:11px;font-weight:900;letter-spacing:.04em;text-transform:uppercase;color:#67e8f9;", "Observed affect (estimated)", doc);
    const chips = el("div", "display:flex;flex-wrap:wrap;gap:4px;", "", doc);
    for (const chip of model.chips) {
      const tone = chip.quality === "insufficient_coverage"
        ? "color:#fecaca;border-color:#7f1d1d;background:#1f0a0a;"
        : chip.quality === "partial" || chip.known === false
          ? "color:#fde68a;border-color:#78350f;background:#1c1207;"
          : "color:#cffafe;border-color:#155e75;background:#0b1a2b;";
      chips.append(el("span", `font-size:10px;font-weight:800;border:1px solid;border-radius:999px;padding:1px 7px;${tone}`, chip.label, doc));
    }
    box.append(head, chips);
    for (const line of model.lines) box.append(el("div", "font-size:11px;color:#e2e8f0;line-height:1.45;", line, doc));
    return box;
  }

  // -------------------------------------------------------------------------------------------
  // Song section — accessible, explicit states, inline SVG curves and a table fallback
  // -------------------------------------------------------------------------------------------

  function renderSongSection({ segments = [] } = {}) {
    const doc = rootDoc();
    const element = el("section",
      "border:1px solid #334155;border-radius:8px;background:#0f172a;padding:12px;display:flex;flex-direction:column;gap:10px;", "", doc);
    element.setAttribute("role", "region");
    const headingId = `audio_affect_${Math.random().toString(36).slice(2, 9)}`;
    element.setAttribute("aria-labelledby", headingId);
    element.setAttribute("data-audio-affect", "song");

    const heading = el("div", "display:flex;flex-direction:column;gap:2px;", "", doc);
    const title = el("div", "font-size:14px;font-weight:900;color:#cffafe;", AUDIO_AFFECT_TITLE, doc);
    title.id = headingId;
    heading.append(title, el("div", "font-size:12px;color:#94a3b8;line-height:1.45;", AUDIO_AFFECT_NOTE, doc));

    const statusText = el("div", "font-size:12px;color:#e2e8f0;line-height:1.45;", "", doc);
    statusText.setAttribute("role", "status");
    statusText.setAttribute("aria-live", "polite");
    statusText.setAttribute("data-audio-affect-status", "1");

    const errorBox = noteBox("", "error", doc);
    errorBox.setAttribute("role", "alert");
    errorBox.style.display = "none";
    const noticeBox = noteBox("", "ok", doc);
    noticeBox.style.display = "none";

    // Preferences: provider, vocal, Story Build opt-in. Applying one never starts an analysis.
    const providerSelect = doc.createElement("select");
    providerSelect.setAttribute("aria-label", "Audio affect provider");
    providerSelect.style.cssText = "width:100%;box-sizing:border-box;border:1px solid #3f3f46;border-radius:6px;background:#18181b;color:#fafafa;padding:8px;font-size:12px;";
    const providerField = el("label", "display:flex;flex-direction:column;gap:5px;font-size:12px;color:#d4d4d8;font-weight:500;flex:1 1 260px;", "", doc);
    providerField.append(el("span", "", "Provider", doc), providerSelect);
    const providerHint = el("div", "font-size:11px;color:#fbbf24;line-height:1.4;", "", doc);
    let providerSignature = "";
    const onProviderChange = async () => {
      const value = String(providerSelect.value || "");
      const optionInfo = providerOptions(snapshot).options.find((item) => item.value === value);
      if (optionInfo?.disabled) {
        providerSelect.value = snapshot.preferences.provider_id;
        actionError = "That provider is not implemented yet. Only the Local signal analyzer can run.";
        notify();
        return;
      }
      if (value === snapshot.preferences.provider_id) return;
      // A preference write only. It does not start an analysis or touch prompts, beats or mood.
      await savePreferences({ provider_id: value });
    };
    providerSelect.onchange = onProviderChange;

    const vocalLabel = el("label", "display:flex;gap:8px;align-items:center;font-size:12px;color:#e2e8f0;cursor:pointer;", "", doc);
    const vocalInput = doc.createElement("input");
    vocalInput.type = "checkbox";
    vocalLabel.append(vocalInput, doc.createTextNode("Analyze the vocal stem too (when the project has one)", doc));
    const onVocalChange = async () => {
      await savePreferences({ include_vocal: Boolean(vocalInput.checked) });
    };
    vocalInput.onchange = onVocalChange;

    const optInLabel = el("label", "display:flex;gap:8px;align-items:center;font-size:12px;color:#e2e8f0;cursor:pointer;", "", doc);
    const optInInput = doc.createElement("input");
    optInInput.type = "checkbox";
    optInLabel.append(optInInput, doc.createTextNode("Use affect evidence in the Scene plan (Story Build)", doc));
    optInLabel.title = "This only shows or hides the observed evidence in the Scene plan. It never rewrites a mood, prompt or beat.";
    const onOptInChange = async () => {
      await savePreferences({ use_affect_in_story_build: Boolean(optInInput.checked) });
    };
    optInInput.onchange = onOptInChange;

    const toggles = el("div", "display:flex;flex-direction:column;gap:8px;flex:1 1 260px;", "", doc);
    toggles.append(vocalLabel, optInLabel);
    const prefRow = el("div", "display:flex;gap:12px;flex-wrap:wrap;align-items:flex-start;", "", doc);
    prefRow.append(providerField, toggles, providerHint);

    const actions = el("div", "display:flex;gap:8px;flex-wrap:wrap;align-items:center;", "", doc);
    const analyzeButton = doc.createElement("button");
    analyzeButton.type = "button";
    analyzeButton.textContent = "Analyze Audio Affect";
    analyzeButton.style.cssText = "border:1px solid #0891b2;border-radius:6px;background:#06b6d4;color:#082f49;font-size:12px;font-weight:600;padding:8px 11px;cursor:pointer;";
    analyzeButton.onclick = () => analyze();
    const cancelButton = doc.createElement("button");
    cancelButton.type = "button";
    cancelButton.textContent = "Cancel Analysis";
    cancelButton.style.cssText = "border:1px solid #7f1d1d;border-radius:6px;background:#450a0a;color:#fecaca;font-size:12px;font-weight:600;padding:8px 11px;cursor:pointer;";
    cancelButton.style.display = "none";
    cancelButton.onclick = () => cancel();
    const refreshButton = doc.createElement("button");
    refreshButton.type = "button";
    refreshButton.textContent = "Refresh State";
    refreshButton.style.cssText = "border:1px solid #3f3f46;border-radius:6px;background:#27272a;color:#f4f4f5;font-size:12px;font-weight:600;padding:8px 11px;cursor:pointer;";
    refreshButton.onclick = async () => {
      await refreshState();
      if (snapshot.optedIn || sceneSlots) scenesFetchedAt = 0;
      await loadLyricAlignment({ force: true });
      paint();
    };
    actions.append(analyzeButton, cancelButton, refreshButton);

    const jobArea = el("div", "display:flex;flex-direction:column;gap:6px;", "", doc);
    const sourceArea = el("div", "display:flex;flex-direction:column;gap:4px;", "", doc);
    const curveArea = el("div", "display:flex;flex-direction:column;gap:10px;", "", doc);
    let curveKey = "";

    element.append(heading, statusText, errorBox, noticeBox, prefRow, actions, sourceArea, jobArea, curveArea);

    function providerSignatureOf(viewNow) {
      return JSON.stringify({
        providers: viewNow.snapshot.providers.map((provider) => [provider.id, provider.available, provider.reason]),
        selected: viewNow.snapshot.preferences.provider_id,
      });
    }

    function paint() {
      if (disposed) return;
      const current = view();
      const project = folder();
      const providerInfo = providerOptions(current.snapshot);
      const job = current.snapshot.runningJob;

      // Live status, in plain text (no focus is moved while it updates).
      if (!project) {
        statusText.textContent = "No project folder is open.";
      } else if (current.snapshot.runningJob) {
        statusText.textContent = `Analysis running since ${current.snapshot.runningJob.started_at || "an unknown time"}. Phase: ${String(current.snapshot.runningJob.result?.phase || "starting")}.`;
      } else if (current.snapshot.latestJob && ["error", "cancelled", "orphaned"].includes(current.snapshot.latestJob.status)) {
        statusText.textContent = `Last analysis: ${current.snapshot.latestJob.status}.${current.snapshot.latestJob.error ? ` ${current.snapshot.latestJob.error}` : ""}`;
      } else if (current.snapshot.hasAnalysis) {
        statusText.textContent = "A current analysis is available for this song.";
      } else {
        statusText.textContent = AUDIO_AFFECT_EMPTY_NOTE;
      }

      const errorText = [current.stateError, current.actionError].filter(Boolean).join(" ");
      errorBox.textContent = errorText;
      errorBox.style.display = errorText ? "" : "none";
      noticeBox.textContent = current.actionNotice || "";
      noticeBox.style.display = current.actionNotice ? "" : "none";

      // Provider list rebuilds only when the catalog or selection changed, so an open menu is not reset.
      const signature = providerSignatureOf(current);
      if (signature !== providerSignature) {
        providerSignature = signature;
        providerSelect.textContent = "";
        for (const optionInfo of providerInfo.options) {
          const option = doc.createElement("option");
          option.value = optionInfo.value;
          option.textContent = optionInfo.label;
          option.disabled = Boolean(optionInfo.disabled);
          if (optionInfo.reason) option.title = optionInfo.reason;
          providerSelect.append(option);
        }
        providerSelect.value = providerInfo.selected;
      }
      if (doc.activeElement !== providerSelect || !providerInfo.selected) {
        providerSelect.value = providerInfo.selected;
      }
      providerSelect.disabled = !project;
      providerHint.textContent = providerInfo.selectedAvailable
        ? (providerInfo.selected === "local_signal" ? "Local signal analyzer: deterministic RMS, onset density and attack. No valence/arousal model." : "")
        : `The selected provider is not implemented (${providerInfo.selectedReason}); analysis cannot run until you choose the Local signal analyzer.`;
      providerHint.style.display = providerHint.textContent ? "" : "none";

      if (doc.activeElement !== vocalInput) vocalInput.checked = Boolean(current.snapshot.preferences.include_vocal);
      if (doc.activeElement !== optInInput) optInInput.checked = Boolean(current.snapshot.preferences.use_affect_in_story_build);
      vocalInput.disabled = !project;
      optInInput.disabled = !project;

      const source = current.snapshot.source;
      const canAnalyze = Boolean(project) && source.available && Boolean(source.content_sha256)
        && providerInfo.selectedAvailable && !job && !current.analyzing;
      analyzeButton.disabled = !canAnalyze;
      analyzeButton.title = !project ? "Open a project first."
        : !source.available ? `The main audio is not available (${source.code || source.error || "unknown reason"}).`
          : !providerInfo.selectedAvailable ? "Choose the Local signal analyzer first."
            : job ? "An analysis is already running."
              : current.analyzing ? "Starting the analysis…"
                : "Measures the saved song's local audio signals in the background. It never writes a mood or a prompt.";
      cancelButton.style.display = job ? "" : "none";
      cancelButton.disabled = !job || current.cancelling || !project;
      refreshButton.disabled = !project;

      // Source and freshness, always explicit (never a neutral "OK").
      sourceArea.textContent = "";
      if (!project) {
        sourceArea.append(noteBox("No project folder is open, so there is no song to analyze.", "warn", doc));
      } else if (!source.available) {
        sourceArea.append(noteBox(`The project's main audio is not available: ${source.error || source.code || "unknown reason"}. Audio Affect cannot analyze it.`, "error", doc));
      } else {
        const bits = [source.basename || "main audio"];
        if (source.duration_us) bits.push(`${clockSeconds(source.duration_us / 1e6)} long`);
        if (source.sample_rate) bits.push(`${source.sample_rate} Hz`);
        if (source.content_sha256) bits.push(`sha256 ${source.content_sha256.slice(0, 12)}…`);
        sourceArea.append(el("div", "font-size:11px;color:#cbd5e1;line-height:1.4;", `Source: ${bits.join(" · ")}`, doc));
        if (current.snapshot.hasAnalysis) {
          if (current.snapshot.sourceFresh === false) {
            sourceArea.append(noteBox("Stale analysis: the song changed after this analysis. The evidence below is for the previous audio; analyze again for the current song.", "warn", doc));
          } else if (current.snapshot.sourceFresh === null) {
            sourceArea.append(noteBox("Freshness could not be verified for the current analysis. Treat the evidence as possibly stale.", "warn", doc));
          } else {
            sourceArea.append(noteBox("The analysis matches the current song bytes.", "ok", doc));
          }
        }
      }
      if (current.snapshot.mainError) sourceArea.append(noteBox(`Main analysis record: ${current.snapshot.mainError}`, "error", doc));
      if (current.snapshot.vocalError) sourceArea.append(noteBox(`Vocal analysis record: ${current.snapshot.vocalError}`, "warn", doc));
      if (current.snapshot.preferences.include_vocal && current.snapshot.hasAnalysis && !current.snapshot.vocalJoined) {
        sourceArea.append(noteBox(
          current.snapshot.vocalFresh === false
            ? `Vocal evidence is stale: ${current.snapshot.vocalReanalyzeReason || "the vocal stem changed or is missing."} The main record is used on its own.`
            : "Vocal analysis was requested but no current vocal record is joined. The main record is used on its own.",
          "warn", doc));
      }
      if (current.snapshot.sourceFresh === false) {
        sourceArea.append(noteBox(
          current.snapshot.sourceReanalyzeReason || "The saved main audio changed after this analysis. Re-analyze before using its evidence.",
          "warn", doc));
      }

      // Job area: running, finished, failed — each state is named.
      jobArea.textContent = "";
      if (job) {
        const bar = el("div", "height:4px;border-radius:999px;background:#155e75;overflow:hidden;", "", doc);
        const fill = el("div", "height:100%;width:40%;background:#22d3ee;", "", doc);
        bar.append(fill);
        jobArea.append(el("div", "font-size:12px;font-weight:800;color:#67e8f9;", `Analysis ${job.analysis_id.slice(0, 18)}… is running.`, doc), bar);
      } else if (current.snapshot.latestJob) {
        const finished = current.snapshot.latestJob;
        const tone = finished.status === "complete" ? "ok" : finished.status === "cancelled" ? "warn" : "error";
        const suffix = finished.error ? ` ${finished.error}` : "";
        jobArea.append(noteBox(`Last job ${finished.analysis_id.slice(0, 18)}…: ${finished.status}.${suffix}`, tone, doc));
      }

      // Curves rebuild only when the analysis identity or scene boundaries changed.
      const record = current.snapshot.mainRecord;
      const nextCurveKey = JSON.stringify({
        id: record?.analysis_id || "",
        hash: current.snapshot.source.content_sha256,
        status: record?.status || "",
        scenes: segments.map((segment) => [segment.id, segment.start, segment.end]),
        lyric: current.lyricAlignment ? {
          revision: current.lyricAlignment.approval.revision || "",
          analysis: current.lyricAlignment.analysisId,
          available: current.lyricAlignment.available,
          cues: current.lyricAlignment.cues.map((cue) => [cue.cue_id, cue.start_us, cue.end_us, cue.evidence.status]),
        } : current.lyricError,
      });
      if (nextCurveKey !== curveKey) {
        curveKey = nextCurveKey;
        curveArea.textContent = "";
        if (!record) {
          curveArea.append(noteBox(project ? AUDIO_AFFECT_EMPTY_NOTE : "No project folder is open.", "info", doc));
          if (current.lyricAlignment?.approved) {
            curveArea.append(lyricAlignmentSection(current.lyricAlignment, doc));
          }
        } else {
          curveArea.append(buildCurveSection(record, segments, doc, current.lyricAlignment));
        }
        if (current.lyricError) curveArea.append(noteBox(current.lyricError, "warn", doc));
      }

      // History stays short; it is evidence, not an action list.
      renderHistory();
    }

    const historyArea = el("div", "display:flex;flex-direction:column;gap:3px;", "", doc);
    element.append(historyArea);
    function renderHistory() {
      if (disposed) return;
      historyArea.textContent = "";
      const history = view().snapshot.history.slice(0, 5);
      if (!history.length) return;
      historyArea.append(el("div", "font-size:11px;font-weight:800;color:#94a3b8;text-transform:uppercase;letter-spacing:.04em;", "Recent analyses", doc));
      for (const entry of history) {
        historyArea.append(el("div", "font-size:11px;color:#cbd5e1;",
          `${entry.created_at || "unknown time"} · ${entry.kind} · ${entry.status} · ${entry.analysis_id.slice(0, 18)}…`, doc));
      }
    }

    const unsubscribe = subscribe(paint);
    songSection = { element, unsubscribe, paint };
    paint();
    // Read the state once when the section appears; nothing is analyzed.
    if (folder() && snapshot.projectFolder !== folder()) void refreshState().then(() => paint());
    if (folder()) void loadLyricAlignment().then(() => paint());
    return element;
  }

  // -------------------------------------------------------------------------------------------
  // Inline SVG curves with a text/table fallback
  // -------------------------------------------------------------------------------------------

  function buildCurveSection(record, segments, doc, lyricAlignment = null) {
    const holder = el("div", "display:flex;flex-direction:column;gap:10px;", "", doc);
    const lyricCues = lyricAlignment?.approved ? lyricAlignment.cues : [];
    const signal = signalPoints(record);
    const context = contextPoints(record);

    if (record.status && record.status !== "complete") {
      holder.append(noteBox(`This record is ${record.status}; treat it as incomplete evidence.`, "warn", doc));
    }
    for (const warning of stringList(record.warnings)) holder.append(noteBox(`Warning: ${warning}`, "warn", doc));
    for (const error of stringList(record.errors)) holder.append(noteBox(`Record error: ${error}`, "error", doc));

    if (!signal.count) {
      holder.append(noteBox("No local signal windows are stored in this analysis, so there is nothing to draw.", "warn", doc));
    } else {
      holder.append(curveFigure({
        doc,
        title: "Local signal intensity",
        label: `Local signal over ${signal.count} windows across ${clockSeconds(signal.durationSeconds)}. Cyan is relative RMS normalized to the track's p05–p95 (the backend's local-intensity scale); amber is onset density.`,
        series: [
          { key: "rms", label: "Relative RMS (track p05–p95)", color: "#22d3ee", values: signal.points.map((point) => ({ x: point.center, y: point.rmsRelative })) },
          { key: "onset", label: "Onset density (scaled)", color: "#fbbf24", values: signal.points.map((point) => ({
            x: point.center,
            y: signal.maxOnsetDensity ? Math.max(0, Math.min(1, point.onsetDensity / signal.maxOnsetDensity)) : null,
          })) },
        ],
        duration: signal.durationSeconds,
        segments,
        lyricCues,
      }));
      const legend = el("div", "font-size:11px;color:#94a3b8;line-height:1.45;", "", doc);
      legend.append(el("div", "", signal.rmsP05P95
        ? `RMS p05–p95 in this track: ${signal.rmsP05P95[0].toFixed(4)} – ${signal.rmsP05P95[1].toFixed(4)} (absolute). The curve is normalized to that p05–p95 range, the same range the backend uses for local intensity; the absolute values are in the table.`
        : "RMS range: not reported", doc));
      legend.append(el("div", "", `Absolute RMS range: ${signal.rmsAbsoluteRange ? `${signal.rmsAbsoluteRange[0].toFixed(4)} – ${signal.rmsAbsoluteRange[1].toFixed(4)}` : "not reported"}.`, doc));
      legend.append(el("div", "", `Onset density peak: ${signal.maxOnsetDensity === null ? "not reported" : signal.maxOnsetDensity.toFixed(3)} onsets/second.`, doc));
      legend.append(el("div", "color:#fbbf24;", "Uncalibrated: these local-signal and trend settings are versioned defaults, not evaluated research thresholds.", doc));
      holder.append(legend);
      holder.append(signalTable(signal, doc));
    }

    if (context.length) {
      holder.append(curveFigure({
        doc,
        title: "Modeled context (valence and arousal)",
        label: `Modeled context over ${context.length} windows. Valence and arousal use a display scale of -1 to 1.`,
        series: [
          { key: "valence", label: "Valence", color: "#a78bfa", values: context.map((point) => ({ x: point.center, y: point.valence })) },
          { key: "arousal", label: "Arousal", color: "#fb7185", values: context.map((point) => ({ x: point.center, y: point.arousal })) },
        ],
        duration: Math.max(...context.map((point) => point.end), 0),
        segments,
        range: [-1, 1],
        zeroLine: true,
        lyricCues,
      }));
      holder.append(contextTable(context, doc));
    } else {
      const windowCount = asArray(record.context_windows).length;
      holder.append(noteBox(windowCount
        ? `${windowCount} modeled context window${windowCount === 1 ? " exists" : "s exist"} but none carry valid model frames. No valence or arousal is shown.`
        : "No modeled context windows: this analysis was measured by the local signal analyzer only, so valence, arousal and mood labels are unavailable. Nothing is drawn for them.", "warn", doc));
    }
    if (lyricAlignment?.approved) holder.append(lyricAlignmentSection(lyricAlignment, doc));
    return holder;
  }

  function lyricAlignmentSection(alignment, doc) {
    const details = doc.createElement("details");
    details.style.cssText = "border:1px solid #334155;border-radius:7px;padding:8px;background:#0b1220;";
    const count = alignment.cues.length;
    details.append(el("summary", "font-size:12px;color:#cffafe;font-weight:800;cursor:pointer;",
      `Approved lyric–affect alignment (${count} cue${count === 1 ? "" : "s"})`, doc));
    details.append(el("div", "font-size:11px;color:#94a3b8;line-height:1.45;padding:6px 0;",
      "Approved cue and word times are unchanged. Modeled VA is surrounding context; local intensity supplies finer cue-level detail. Read these as evidence, not as the singer's or a character's actual feelings.", doc));
    if (!alignment.available) {
      details.append(noteBox(alignment.reason || "No current fresh affect analysis is available for these approved cues.", "warn", doc));
    }
    if (alignment.vocalFresh === false) {
      details.append(noteBox(`Vocal evidence is stale: ${alignment.vocalReanalyzeReason || "the vocal stem changed or is missing."} Main evidence remains available.`, "warn", doc));
    }
    const byId = new Map(alignment.cues.map((cue) => [cue.cue_id, cue]));
    const groups = alignment.scenes.length ? alignment.scenes : [{ scene_id: "", cue_ids: alignment.cues.map((cue) => cue.cue_id), evidence: {} }];
    for (const [groupIndex, group] of groups.entries()) {
      const groupBox = el("div", "display:flex;flex-direction:column;gap:5px;margin-top:7px;", "", doc);
      if (group.scene_id) {
        groupBox.append(el("div", "font-size:11px;font-weight:800;color:#bae6fd;", `Scene ${groupIndex + 1}: ${group.scene_id}`, doc));
      }
      const observation = alignment.available ? String(group.evidence?.observation_text || "").trim() : "";
      if (observation) groupBox.append(el("div", "font-size:11px;color:#cbd5e1;line-height:1.45;", observation, doc));
      for (const cueId of group.cue_ids) {
        const cue = byId.get(cueId);
        if (!cue) continue;
        const row = el("div", "border-left:2px solid #8b5cf6;padding:4px 6px;display:flex;flex-direction:column;gap:2px;", "", doc);
        row.append(el("div", "font-size:11px;color:#e2e8f0;line-height:1.4;", lyricCueSummary(cue), doc));
        const evidence = cue.evidence;
        const coverage = evidence.coverage || {};
        const coverageText = `Context coverage ${coveragePercentText(coverage.context_ratio)} · signal coverage ${coveragePercentText(coverage.signal_ratio)} · ${String(evidence.status || "unknown").replaceAll("_", " ")}`;
        row.append(el("div", "font-size:10px;color:#94a3b8;line-height:1.35;", coverageText, doc));
        if (cue.words.length) {
          row.append(el("div", "font-size:10px;color:#67e8f9;line-height:1.35;",
            `${cue.words.length} approved word anchor${cue.words.length === 1 ? "" : "s"}; timing unchanged.`, doc));
        }
        groupBox.append(row);
      }
      details.append(groupBox);
    }
    return details;
  }

  function curveFigure({ doc, title, label, series, duration, segments = [], range = [0, 1], zeroLine = false, lyricCues = [] }) {
    const width = 640;
    const height = 150;
    const pad = { left: 34, right: 12, top: 14, bottom: 20 };
    const plotWidth = width - pad.left - pad.right;
    const plotHeight = height - pad.top - pad.bottom;
    const span = Math.max(0.001, Number(duration) || 0);
    const [low, high] = range;
    const x = (seconds) => pad.left + (Math.max(0, Math.min(span, seconds)) / span) * plotWidth;
    const y = (value) => pad.top + (1 - Math.max(0, Math.min(1, (Number(value) - low) / (high - low || 1)))) * plotHeight;

    const figure = el("figure", "margin:0;display:flex;flex-direction:column;gap:4px;", "", doc);
    figure.setAttribute("role", "group");
    figure.setAttribute("aria-label", `${title}. ${label}${segments.length ? ` ${segments.length} scene boundaries are marked.` : ""}${lyricCues.length ? ` ${lyricCues.length} approved lyric cues are shaded.` : ""}`);
    figure.append(el("figcaption", "font-size:12px;font-weight:800;color:#cffafe;", title, doc));

    const svg = typeof doc.createElementNS === "function" ? doc.createElementNS("http://www.w3.org/2000/svg", "svg") : doc.createElement("svg");
    svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
    svg.setAttribute("width", "100%");
    svg.setAttribute("height", String(height));
    svg.setAttribute("preserveAspectRatio", "none");
    svg.setAttribute("aria-hidden", "true");
    svg.setAttribute("focusable", "false");
    svg.style.cssText = "width:100%;height:auto;display:block;background:#080d17;border:1px solid #1e3a5f;border-radius:6px;";
    const add = (tag, attrs) => {
      const node = typeof doc.createElementNS === "function" ? doc.createElementNS("http://www.w3.org/2000/svg", tag) : doc.createElement(tag);
      for (const [name, value] of Object.entries(attrs)) node.setAttribute(name, String(value));
      svg.append(node);
      return node;
    };
    add("rect", { x: pad.left, y: pad.top, width: plotWidth, height: plotHeight, fill: "#0b1220", stroke: "#1e3a5f" });
    // Approved lyric spans and word anchors are read-only overlays, never replacements for the SRT.
    for (const cue of lyricCues) {
      const start = x(cue.start_us / 1e6);
      const end = x(cue.end_us / 1e6);
      add("rect", {
        x: start,
        y: pad.top,
        width: Math.max(1, end - start),
        height: plotHeight,
        fill: "#8b5cf6",
        opacity: "0.09",
      });
      add("line", { x1: start, x2: start, y1: pad.top, y2: pad.top + plotHeight, stroke: "#a78bfa", "stroke-width": "0.8", opacity: "0.55" });
      for (const word of cue.words) {
        const at = x((word.start_us + word.end_us) / 2e6);
        add("line", {
          x1: at,
          x2: at,
          y1: pad.top + plotHeight - 5,
          y2: pad.top + plotHeight,
          stroke: "#67e8f9",
          "stroke-width": "0.7",
          opacity: "0.55",
        });
      }
    }
    // Scene boundaries are evidence about where the song was cut, never a suggestion.
    for (const segment of segments) {
      const at = x(Number(segment.start) || 0);
      add("line", { x1: at, x2: at, y1: pad.top, y2: pad.top + plotHeight, stroke: "#475569", "stroke-dasharray": "3 3" });
    }
    if (zeroLine) {
      const zero = y(0);
      add("line", { x1: pad.left, x2: pad.left + plotWidth, y1: zero, y2: zero, stroke: "#334155" });
    }
    for (const line of series) {
      let path = "";
      let open = false;
      for (const point of line.values) {
        if (point.y === null || point.y === undefined || !Number.isFinite(Number(point.y))) {
          open = false;
          continue;
        }
        path += `${open ? " L" : " M"} ${x(point.x).toFixed(1)} ${y(point.y).toFixed(1)}`;
        open = true;
      }
      if (path) add("path", { d: path.trim(), fill: "none", stroke: line.color, "stroke-width": "1.8", "stroke-linejoin": "round" });
    }
    figure.append(svg);

    const legend = el("div", "display:flex;gap:12px;flex-wrap:wrap;font-size:11px;color:#cbd5e1;", "", doc);
    for (const line of series) {
      const item = el("span", "display:inline-flex;align-items:center;gap:4px;", "", doc);
      const dot = el("span", `display:inline-block;width:9px;height:9px;border-radius:999px;background:${line.color};`, "", doc);
      item.append(dot, doc.createTextNode(line.label));
      legend.append(item);
    }
    if (segments.length) legend.append(el("span", "color:#94a3b8;", `${segments.length} scene boundar${segments.length === 1 ? "y" : "ies"} shown as dashed lines.`, doc));
    if (lyricCues.length) legend.append(el("span", "color:#c4b5fd;", `${lyricCues.length} approved lyric cue${lyricCues.length === 1 ? "" : "s"} shaded; cyan ticks are approved word anchors.`, doc));
    figure.append(legend);
    return figure;
  }

  function signalTable(signal, doc) {
    const details = doc.createElement("details");
    details.append(el("summary", "font-size:11px;color:#94a3b8;cursor:pointer;", "Numbers behind the local signal curve", doc));
    const table = doc.createElement("table");
    table.style.cssText = "width:100%;border-collapse:collapse;font-size:11px;color:#e2e8f0;";
    const head = doc.createElement("tr");
    for (const label of ["Window", "Start", "End", "RMS (relative)", "RMS (absolute)", "Onset density", "Attack"]) {
      const cell = doc.createElement("th");
      cell.textContent = label;
      cell.style.cssText = "text-align:left;border-bottom:1px solid #334155;padding:3px 4px;color:#94a3b8;font-weight:800;";
      head.append(cell);
    }
    table.append(head);
    signal.points.forEach((point, index) => {
      const line = doc.createElement("tr");
      const cells = [
        String(index + 1),
        clockSeconds(point.start),
        clockSeconds(point.end),
        point.rmsRelative === null ? "not reported" : point.rmsRelative.toFixed(3),
        point.rms === null ? "not reported" : point.rms.toFixed(4),
        point.onsetDensity === null ? "not reported" : point.onsetDensity.toFixed(3),
        point.attack === null ? "not reported" : point.attack.toFixed(3),
      ];
      for (const value of cells) {
        const cell = doc.createElement("td");
        cell.textContent = value;
        cell.style.cssText = "border-bottom:1px solid #1e293b;padding:3px 4px;";
        line.append(cell);
      }
      table.append(line);
    });
    details.append(table);
    return details;
  }

  function contextTable(context, doc) {
    const details = doc.createElement("details");
    details.append(el("summary", "font-size:11px;color:#94a3b8;cursor:pointer;", "Numbers behind the modeled context curve", doc));
    const table = doc.createElement("table");
    table.style.cssText = "width:100%;border-collapse:collapse;font-size:11px;color:#e2e8f0;";
    const head = doc.createElement("tr");
    for (const label of ["Window", "Centre", "Valence (display)", "Arousal (display)", "Valence (native 1-9)", "Arousal (native 1-9)"]) {
      const cell = doc.createElement("th");
      cell.textContent = label;
      cell.style.cssText = "text-align:left;border-bottom:1px solid #334155;padding:3px 4px;color:#94a3b8;font-weight:800;";
      head.append(cell);
    }
    table.append(head);
    context.forEach((point, index) => {
      const line = doc.createElement("tr");
      const cells = [
        String(index + 1),
        clockSeconds(point.center),
        point.valence === null ? "not reported" : point.valence.toFixed(2),
        point.arousal === null ? "not reported" : point.arousal.toFixed(2),
        point.nativeValence === null ? "not reported" : point.nativeValence.toFixed(2),
        point.nativeArousal === null ? "not reported" : point.nativeArousal.toFixed(2),
      ];
      for (const value of cells) {
        const cell = doc.createElement("td");
        cell.textContent = value;
        cell.style.cssText = "border-bottom:1px solid #1e293b;padding:3px 4px;";
        line.append(cell);
      }
      table.append(line);
    });
    details.append(table);
    return details;
  }

  // -------------------------------------------------------------------------------------------
  // Scene plan attachment and teardown
  // -------------------------------------------------------------------------------------------

  async function attachSceneSlots(slots, { banner = null, force = false, onUpdate = null } = {}) {
    sceneSlots = slots instanceof Map ? slots : new Map(Object.entries(slots || {}));
    sceneBanner = banner || null;
    sceneOnUpdate = typeof onUpdate === "function" ? onUpdate : null;
    fillSceneSlots();
    if (!folder()) {
      scenesError = "No project folder is open, so scene evidence cannot be read.";
      fillSceneSlots();
      return false;
    }
    // Re-read the current pointer too: a suggestion's provenance and staleness compare against it.
    void refreshState();
    return loadScenes({ force });
  }

  function release() {
    if (songSection) {
      try { songSection.unsubscribe(); } catch (error) { console.warn("[VRGDG Audio Affect] Unsubscribe failed", error); }
      songSection = null;
    }
    sceneSlots = null;
    sceneBanner = null;
    sceneOnUpdate = null;
  }

  function destroy() {
    disposed = true;
    stopPolling();
    release();
    listeners.clear();
    refreshing = null;
  }

  return {
    get snapshot() { return snapshot; },
    get scenes() { return scenesPayload; },
    get lyricAlignment() { return lyricPayload; },
    get musicalBrief() { return lyricPayload?.musicalBrief || null; },
    get error() { return stateError || actionError; },
    subscribe,
    refreshState,
    savePreferences,
    analyze,
    cancel,
    loadScenes,
    loadLyricAlignment,
    invalidateScenes,
    attachSceneSlots,
    renderSongSection,
    release,
    destroy,
  };
}
