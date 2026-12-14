import { postJson, queueWorkflowPrompt, waitForText } from "./comfy_api.mjs";
import { makeButton, makeCheckbox, makeField, makeInput, makeSelect, toast } from "./controls.mjs";
import { parseTimestampedLyricsOutput } from "./lyric_transcription.mjs";
import { createTimingAudioReviewPanel, timingReviewCandidateSnapshot } from "./timing_audio_review.mjs";
import {
  createTimingVisualEditor,
  timingVisualChangedLines,
  timingVisualSelectionStep,
} from "./timing_visual_editor.mjs";

// Vocal timing stems. Extra stems (usually the song's vocal stem) supply lyric timing only; the main
// project audio keeps being the render and final-mux source. Everything here is estimated until the
// person approves it, and applying it is always explicit.

export const TIMING_STEM_ROLES = [
  { value: "lead_vocal", label: "Lead vocal" },
  { value: "backing_vocal", label: "Backing vocal" },
  { value: "instrumental", label: "Instrumental" },
  { value: "other", label: "Other" },
];

export const TIMING_STEM_MODEL = "large-v3";
export const TIMING_STEM_MODEL_OPTIONS = ["large-v3", "large-v2", "medium", "small", "base", "tiny"];
export const TIMING_STEM_ENGINE = "stable-ts";
export const TIMING_STEM_REFINEMENT_ENGINES = [
  { value: "stable-ts", label: "Stable-ts (Whisper)" },
  { value: "whisperx", label: "WhisperX (wav2vec2 phoneme)" },
];
export const TIMING_STEM_DEFAULT_REFINEMENT_ENGINE = "stable-ts";
export const TIMING_STEM_WHISPERX_ENGINE = "whisperx";
export const TIMING_STEM_WHISPERX_ALIGNMENT_MODEL = "WAV2VEC2_ASR_BASE_960H";
export const TIMING_STEM_WHISPERX_NOTE = "WhisperX aligns the exact saved lyric text with a wav2vec2 phoneme model. It does not use the selected Whisper checkpoint. Candidates are handled one line at a time: manually unless the off-by-default quality-gated auto-accept switch is enabled.";
export const TIMING_STEM_ESTIMATED_NOTE = "Estimated from Stable-ts word timings. Review and approve before applying.";
export const TIMING_STEM_REFINE_DEFAULT_PADDING = 0.5;
export const TIMING_STEM_REFINE_MIN_PADDING = 0.25;
export const TIMING_STEM_REFINE_MAX_PADDING = 1.0;
export const TIMING_STEM_GAP_DEFAULT_THRESHOLD = 0.75;
// save_result's expected_srt_hash marker for a stem that has no timing yet: the backend rejects the
// result when another initial generation produced timing while this one was running.
export const TIMING_STEM_NO_TIMING_TOKEN = "no_timing";

// The panel's own options (refinement engine, padding, Whisper model, the auto/VAD/gap switches) are
// the person's choices, not the project's timing data. They are saved with the Builder session under
// `timing_stem_settings` and handed back to the next panel, so closing the panel or reloading ComfyUI
// does not silently reset them. Stems and the approval snapshot keep living in `timing_stems`; nothing
// here is a candidate, accordion or running operation, and those stay panel-local.
export const TIMING_STEM_SCENE_LENGTH_DEFAULTS = Object.freeze({
  minSeconds: 1,
  targetSeconds: 8,
  varianceSeconds: 2,
});

export function normalizeTimingStemSceneLengthSettings(value) {
  const saved = value && typeof value === "object" && !Array.isArray(value) ? value : {};
  const number = (key, fallback) => {
    const parsed = Number(saved[key]);
    return Number.isFinite(parsed) ? parsed : fallback;
  };
  const minSeconds = Math.max(0.1, number("minSeconds", TIMING_STEM_SCENE_LENGTH_DEFAULTS.minSeconds));
  const targetSeconds = Math.max(minSeconds, number("targetSeconds", TIMING_STEM_SCENE_LENGTH_DEFAULTS.targetSeconds));
  const varianceSeconds = Math.max(0, number("varianceSeconds", TIMING_STEM_SCENE_LENGTH_DEFAULTS.varianceSeconds));
  return {
    minSeconds: Math.round(minSeconds * 1000) / 1000,
    targetSeconds: Math.round(targetSeconds * 1000) / 1000,
    varianceSeconds: Math.round(varianceSeconds * 1000) / 1000,
  };
}

export const TIMING_STEM_SETTINGS_DEFAULTS = Object.freeze({
  refineEngine: TIMING_STEM_DEFAULT_REFINEMENT_ENGINE,
  refinePadding: TIMING_STEM_REFINE_DEFAULT_PADDING,
  modelName: TIMING_STEM_MODEL,
  autoRefineAfterGeneration: false,
  autoAcceptWhisperx: false,
  vadGuidedWhisperx: false,
  adjustGaps: false,
  gapDurationThreshold: TIMING_STEM_GAP_DEFAULT_THRESHOLD,
  gapOneSection: false,
  refineAdjustGaps: false,
  sceneLengthSettings: TIMING_STEM_SCENE_LENGTH_DEFAULTS,
});

// Merge a saved object over the defaults. A session written before a setting existed (or before this
// whole object existed) still opens with every control at a valid value, and an unknown key a newer
// build saved is carried through unchanged instead of being dropped on the next save.
export function normalizeTimingStemSettings(settings) {
  const saved = settings && typeof settings === "object" && !Array.isArray(settings) ? settings : {};
  const bool = (key) => (typeof saved[key] === "boolean" ? saved[key] : TIMING_STEM_SETTINGS_DEFAULTS[key]);
  const modelName = String(saved.modelName ?? "").trim();
  const threshold = Number(saved.gapDurationThreshold);
  return {
    ...TIMING_STEM_SETTINGS_DEFAULTS,
    ...saved,
    refineEngine: normalizeRefinementEngine(saved.refineEngine ?? TIMING_STEM_SETTINGS_DEFAULTS.refineEngine),
    refinePadding: refinePaddingSeconds(saved.refinePadding ?? TIMING_STEM_SETTINGS_DEFAULTS.refinePadding),
    // Only a model the panel offers is kept, so the select always shows a real checkpoint.
    modelName: TIMING_STEM_MODEL_OPTIONS.includes(modelName) ? modelName : TIMING_STEM_SETTINGS_DEFAULTS.modelName,
    autoRefineAfterGeneration: bool("autoRefineAfterGeneration"),
    autoAcceptWhisperx: bool("autoAcceptWhisperx"),
    vadGuidedWhisperx: bool("vadGuidedWhisperx"),
    adjustGaps: bool("adjustGaps"),
    gapDurationThreshold: Number.isFinite(threshold) ? Math.min(1, Math.max(0, threshold)) : TIMING_STEM_SETTINGS_DEFAULTS.gapDurationThreshold,
    gapOneSection: bool("gapOneSection"),
    refineAdjustGaps: bool("refineAdjustGaps"),
    sceneLengthSettings: normalizeTimingStemSceneLengthSettings(saved.sceneLengthSettings ?? TIMING_STEM_SCENE_LENGTH_DEFAULTS),
  };
}

// The settings a loaded session carries. A session without the key (every session saved before this
// object existed) opens on the defaults instead of failing.
export function timingStemSettingsFromSession(session) {
  return normalizeTimingStemSettings(session && typeof session === "object" ? session.timing_stem_settings : null);
}

// Optional Stable-ts gap adjustment, recorded with a generation/refinement. Off by default and never
// applied to a result that already exists; the checkbox only affects the next run.
export function timingStemGapSettings({ adjustGaps = false, durationThreshold = TIMING_STEM_GAP_DEFAULT_THRESHOLD, oneSection = false } = {}) {
  const threshold = Number(durationThreshold);
  return {
    adjust_gaps: Boolean(adjustGaps),
    duration_threshold: Number.isFinite(threshold) ? Math.min(1, Math.max(0, threshold)) : TIMING_STEM_GAP_DEFAULT_THRESHOLD,
    one_section: Boolean(oneSection),
  };
}

// Refinement padding around the selected cue, clamped to 0.25-1.0 s (0.5 s default).
export function refinePaddingSeconds(value) {
  const number = Number(value);
  const padding = Number.isFinite(number) ? number : TIMING_STEM_REFINE_DEFAULT_PADDING;
  return Math.min(TIMING_STEM_REFINE_MAX_PADDING, Math.max(TIMING_STEM_REFINE_MIN_PADDING, padding));
}

// 1-based SRT line numbers for refinement. Accepts "2, 5-7" and repeated/unsorted values, returns
// unique ascending numbers. A value outside the stem's saved cues is rejected instead of skipped.
export function parseRefineLines(value, cueCount = 0) {
  const text = Array.isArray(value) ? value.join(",") : String(value || "");
  const tokens = text.split(/[\s,;]+/).filter(Boolean);
  if (!tokens.length) throw new Error("Choose one or more 1-based SRT line numbers to refine.");
  const limit = Number(cueCount);
  const numbers = new Set();
  for (const token of tokens) {
    const range = token.match(/^(\d+)-(\d+)$/);
    if (range) {
      const start = Number(range[1]);
      const end = Number(range[2]);
      if (start < 1 || end < start) throw new Error(`Invalid line range: ${token}.`);
      if (Number.isFinite(limit) && limit > 0 && end > limit) {
        throw new Error(`Line ${end} is outside this stem's ${limit} saved line(s).`);
      }
      for (let line = start; line <= end; line += 1) numbers.add(line);
      continue;
    }
    if (!/^\d+$/.test(token)) throw new Error(`Invalid line number: ${token}.`);
    const line = Number(token);
    if (line < 1) throw new Error("SRT line numbers start at 1.");
    if (Number.isFinite(limit) && limit > 0 && line > limit) {
      throw new Error(`Line ${line} is outside this stem's ${limit} saved line(s).`);
    }
    numbers.add(line);
  }
  return [...numbers].sort((a, b) => a - b);
}

export function timingStemRefinePreparePayload({ stemId, line, padding, expectedSourceHash } = {}) {
  return {
    stem_id: String(stemId || ""),
    line: Number(line),
    padding_seconds: refinePaddingSeconds(padding),
    expected_source_hash: String(expectedSourceHash || ""),
  };
}

export function timingStemRefineApplyPayload({
  stemId, line, cropPath, cropToken, cropSha256, cropStart, cropEnd, referenceLyric,
  expectedSourceHash, expectedSrtHash, expectedCue, payload, modelName, settings, durationSeconds,
} = {}) {
  const config = settings && typeof settings === "object" ? settings : {};
  return {
    stem_id: String(stemId || ""),
    line: Number(line),
    crop_path: String(cropPath || ""),
    crop_token: String(cropToken || ""),
    crop_sha256: String(cropSha256 || ""),
    crop_start: Number(cropStart || 0),
    crop_end: Number(cropEnd || 0),
    reference_lyric: String(referenceLyric || ""),
    expected_source_hash: String(expectedSourceHash || ""),
    expected_srt_hash: String(expectedSrtHash || ""),
    expected_cue: expectedCue && typeof expectedCue === "object" ? expectedCue : null,
    payload,
    model_name: String(modelName || config.model_name || TIMING_STEM_MODEL),
    settings: config,
    duration_seconds: Number(durationSeconds || 0),
  };
}

export function normalizeRefinementEngine(value) {
  const text = String(value || "").trim().toLowerCase();
  return TIMING_STEM_REFINEMENT_ENGINES.some((item) => item.value === text)
    ? text
    : TIMING_STEM_DEFAULT_REFINEMENT_ENGINE;
}

// Request body for POST .../timing_stems/refine_whisperx. It reuses the prepared crop binding from the
// existing preparation route; the server prepares the crop itself, so only the line, padding and source
// hash are sent. An empty device lets the server use VRGDG_WHISPERX_DEVICE or CPU. ``vad_guided`` is an
// opt-in, off-by-default flag: the server then narrows WhisperX's alignment window to the most likely
// vocal region of the unchanged prepared crop, and holds the candidate for review when unsure.
export function timingStemWhisperxCandidatePayload({
  stemId, line, padding, expectedSourceHash, device, alignmentModel, language, vadGuided,
} = {}) {
  return {
    stem_id: String(stemId || ""),
    line: Number(line),
    padding_seconds: refinePaddingSeconds(padding),
    expected_source_hash: String(expectedSourceHash || ""),
    alignment_model: String(alignmentModel || TIMING_STEM_WHISPERX_ALIGNMENT_MODEL),
    alignment_language: String(language || "en"),
    device: String(device || ""),
    vad_guided: Boolean(vadGuided),
  };
}

// Request body for POST .../timing_stems/refine_stablets_candidate. The crop is prepared first (the panel
// needs its path to feed the Stable-ts workflow), then this carries the prepared binding plus the
// crop-local Stable-ts result. It is a review candidate only; Accept still goes through refine_apply.
export function timingStemStabletsCandidatePayload({
  stemId, line, prepared = {}, payload, modelName, settings, durationSeconds,
} = {}) {
  const preparedFields = prepared && typeof prepared === "object" ? prepared : {};
  return {
    ...timingStemRefineApplyPayload({
      stemId,
      line,
      cropPath: preparedFields.crop_path,
      cropToken: preparedFields.crop_token,
      cropSha256: preparedFields.crop_sha256,
      cropStart: preparedFields.crop_start,
      cropEnd: preparedFields.crop_end,
      referenceLyric: preparedFields.reference_lyric,
      expectedSourceHash: preparedFields.expected_source_hash,
      expectedSrtHash: preparedFields.expected_srt_hash,
      expectedCue: preparedFields.expected_cue,
      payload,
      modelName,
      settings,
      durationSeconds: durationSeconds ?? preparedFields.crop_duration_seconds,
    }),
    padding_seconds: refinePaddingSeconds(preparedFields.padding_seconds),
  };
}

// Accept reuses the existing refinement writer, so a candidate's local payload goes through the same
// source hash, SRT revision, crop token and crop hash checks as any other result. It never writes by
// itself. The candidate's own engine is preserved: a WhisperX candidate records whisperx (with its
// alignment model), while a Stable-ts candidate records stable-ts and its Whisper model name. The auto
// paths ask for the backend quality gate with ``require_quality``; a manual Accept leaves it false after
// the person reviewed the candidate. Candidate warnings are carried along so the accepted record keeps
// the review context instead of losing it when the candidate is discarded.
export function timingStemWhisperxAcceptPayload(candidate = {}, options = {}) {
  const engine = normalizeRefinementEngine(candidate.engine || TIMING_STEM_DEFAULT_REFINEMENT_ENGINE);
  const isWhisperx = engine === TIMING_STEM_WHISPERX_ENGINE;
  const alignmentModel = isWhisperx
    ? String(candidate.alignment_model || TIMING_STEM_WHISPERX_ALIGNMENT_MODEL)
    : String(candidate.alignment_model || "");
  const modelName = isWhisperx
    ? alignmentModel
    : String(candidate.model_name || TIMING_STEM_MODEL);
  const warnSource = Array.isArray(options.candidateWarnings)
    ? options.candidateWarnings
    : (Array.isArray(candidate.warnings) ? candidate.warnings : []);
  const candidateWarnings = [...new Set(warnSource.map((warning) => String(warning || "").trim()).filter(Boolean))];
  const selectionReasons = [...new Set(
    (Array.isArray(candidate.selection_quality_reasons) ? candidate.selection_quality_reasons : [])
      .map((reason) => String(reason || "").trim())
      .filter(Boolean),
  )];
  const candidateSettings = candidate.settings && typeof candidate.settings === "object" ? candidate.settings : {};
  const settings = isWhisperx
    ? {
      refinement: true,
      engine,
      alignment_model: alignmentModel,
      adjust_gaps: false,
    }
    : {
      // Stable-ts keeps the gap settings it refined with (adjust_gaps, duration_threshold, one_section,
      // padding and model provenance). Force the engine so the accepted record is unambiguous.
      ...candidateSettings,
      refinement: true,
      engine,
      adjust_gaps: candidateSettings.adjust_gaps === true,
    };
  return {
    ...timingStemRefineApplyPayload({
      stemId: candidate.stem_id,
      line: candidate.line,
      cropPath: candidate.crop_path,
      cropToken: candidate.crop_token,
      cropSha256: candidate.crop_sha256,
      cropStart: candidate.crop_start,
      cropEnd: candidate.crop_end,
      referenceLyric: candidate.reference_lyric,
      expectedSourceHash: candidate.expected_source_hash,
      expectedSrtHash: candidate.expected_srt_hash,
      expectedCue: candidate.expected_cue,
      payload: candidate.payload,
      modelName,
      settings,
      durationSeconds: candidate.crop_duration_seconds,
    }),
    engine,
    alignment_model: alignmentModel,
    require_quality: options.requireQuality === true,
    candidate_warnings: candidateWarnings,
    selection_quality_reasons: selectionReasons,
    dropped_words: Number(candidate.dropped_words || 0),
  };
}

// Accepting another line changes the SRT hash. Re-preparing gives an unaccepted candidate a fresh
// server-issued crop/token/revision without rerunning WhisperX. Its exact line must be unchanged:
// a manual edit or external timing change invalidates the old alignment instead of rebinding it.
export function timingStemRebindWhisperxCandidate(candidate = {}, prepared = {}) {
  const before = candidate.expected_cue || {};
  const after = prepared.expected_cue || {};
  const unchanged = Number(candidate.line) === Number(prepared.line)
    && String(candidate.reference_lyric || "") === String(prepared.reference_lyric || "")
    && String(before.text || "") === String(after.text || "")
    && Math.abs(Number(before.start) - Number(after.start)) <= 0.001
    && Math.abs(Number(before.end) - Number(after.end)) <= 0.001;
  if (!unchanged) {
    throw new Error(`Line ${candidate.line} changed after its ${timingStemEngineLabel(candidate.engine)} candidate was prepared. Generate a new candidate.`);
  }
  return { ...candidate, ...prepared, payload: candidate.payload };
}

// Candidates stay in the panel until the person dismisses/rejects them; an accepted candidate is kept
// as accepted history instead of being removed. These store helpers never touch the server: Dismiss and
// Reject only drop the entry, and the SRT/word payload stay as they were.
export function timingStemCandidateStore() {
  return {};
}

export function timingStemStoreCandidate(store, stemId, entry) {
  const next = { ...(store && typeof store === "object" ? store : {}) };
  const key = String(stemId || "");
  const line = Number(entry?.line ?? entry?.candidate?.line ?? 0);
  const existing = Array.isArray(next[key]) ? next[key] : [];
  next[key] = [...existing.filter((item) => Number(item?.line) !== line), entry]
    .sort((left, right) => Number(left?.line) - Number(right?.line));
  return next;
}

export function timingStemRejectCandidate(store, stemId, line) {
  const next = { ...(store && typeof store === "object" ? store : {}) };
  const key = String(stemId || "");
  const wanted = Number(line);
  next[key] = (Array.isArray(next[key]) ? next[key] : []).filter((item) => Number(item?.line ?? item?.candidate?.line) !== wanted);
  return next;
}

export function timingStemCandidatesFor(store, stemId) {
  const key = String(stemId || "");
  const list = store && typeof store === "object" && Array.isArray(store[key]) ? store[key] : [];
  return [...list].sort((left, right) => Number(left?.line) - Number(right?.line));
}

function timingStemEntryLine(entry) {
  return Number(entry?.line ?? entry?.candidate?.line ?? 0);
}

export function timingStemCandidateEntryFor(store, stemId, line) {
  const wanted = Number(line);
  return timingStemCandidatesFor(store, stemId)
    .find((item) => timingStemEntryLine(item) === wanted) || null;
}

// Two entries describe the same prepared candidate when they are the same object or share the unique
// crop token issued by refine_prepare. A newer candidate for the same line has a different token.
export function timingStemSameCandidateEntry(left, right) {
  if (!left || !right) return false;
  if (left === right) return true;
  if (timingStemEntryLine(left) !== timingStemEntryLine(right)) return false;
  const leftCandidate = left.candidate && typeof left.candidate === "object" ? left.candidate : null;
  const rightCandidate = right.candidate && typeof right.candidate === "object" ? right.candidate : null;
  if (leftCandidate && rightCandidate && leftCandidate === rightCandidate) return true;
  const leftToken = String(leftCandidate?.crop_token || "").trim();
  const rightToken = String(rightCandidate?.crop_token || "").trim();
  return Boolean(leftToken) && leftToken === rightToken;
}

// What refine_apply changed, judged against the store as it is *after* the async accept returns. The
// accepted line may have been replaced while the request was in flight; a newer candidate is preserved
// (and rebound by the caller) instead of being deleted with the accepted one. Accepted history entries
// are review records, not work: they are never handed back for rebinding or re-preparation.
export function timingStemPostAcceptPlan(store, stemId, acceptedEntry) {
  const line = timingStemEntryLine(acceptedEntry);
  const current = timingStemCandidateEntryFor(store, stemId, line);
  const acceptedIsCurrent = Boolean(current) && timingStemSameCandidateEntry(current, acceptedEntry);
  const currentIsAcceptedHistory = current?.accepted === true;
  return {
    line,
    currentEntry: current,
    acceptedIsCurrent,
    currentIsAcceptedHistory,
    // A newer candidate that landed during the await is preserved; accepted history for the line is
    // just an older record and is replaced by the newly accepted candidate.
    preserveCurrent: Boolean(current?.candidate) && !acceptedIsCurrent && !currentIsAcceptedHistory,
    pendingEntries: timingStemCandidatesFor(store, stemId)
      .filter((item) => timingStemEntryLine(item) !== line && item?.accepted !== true),
  };
}

function timingStemFiniteNumber(value) {
  const number = Number(value);
  return Number.isFinite(number) ? number : NaN;
}

function timingStemRoundTime(value) {
  return Math.round(Number(value) * 1000) / 1000;
}

function timingStemClone(value) {
  try {
    return JSON.parse(JSON.stringify(value && typeof value === "object" ? value : {}));
  } catch {
    return {};
  }
}

// Deep snapshot of an accepted candidate at the range that refine_apply actually committed. Cancel in an
// accepted-history review restores this snapshot, so it must never be a pre-Accept edited range that was
// never applied. The candidate's full-song range and its payload's crop-local outer bounds are both set
// to the committed range.
function timingStemAcceptedAudioReviewSnapshot(candidate, applied) {
  const snapshot = timingStemClone(candidate);
  const refined = applied && typeof applied === "object" ? applied.refined : null;
  const start = timingStemFiniteNumber(refined?.start);
  const end = timingStemFiniteNumber(refined?.end);
  if (!snapshot || !Number.isFinite(start) || !Number.isFinite(end)) return snapshot;
  const target = snapshot.candidate && typeof snapshot.candidate === "object" ? snapshot.candidate : {};
  target.start = timingStemRoundTime(start);
  target.end = timingStemRoundTime(end);
  snapshot.candidate = target;
  const cropStart = timingStemFiniteNumber(snapshot.crop_start);
  const segments = snapshot.payload && Array.isArray(snapshot.payload.segments) ? snapshot.payload.segments : [];
  if (segments.length) {
    const localStart = Number.isFinite(cropStart) ? timingStemRoundTime(start - cropStart) : timingStemRoundTime(start);
    const localEnd = Number.isFinite(cropStart) ? timingStemRoundTime(end - cropStart) : timingStemRoundTime(end);
    if (segments.length === 1) {
      segments[0].start = localStart;
      segments[0].end = localEnd;
    } else {
      segments[0].start = localStart;
      segments[segments.length - 1].end = localEnd;
    }
  }
  return snapshot;
}

// The accepted entry is kept as panel-local history: the candidate data, the quality context it was
// accepted with, and the applied refine_apply result. It is excluded from every future rebind/prepare
// pass and never applied a second time; Dismiss only removes the record. acceptedCue is the saved line as
// it existed right after Accept, so a later accepted-history edit can detect a same-line change (another
// tab or refinement) even when the SRT hash itself moved on for other lines.
export function timingStemAcceptedCandidateEntry(entry = {}, applied = null) {
  const candidate = entry?.candidate && typeof entry.candidate === "object" ? entry.candidate : null;
  const refined = applied && typeof applied === "object" && applied.refined && typeof applied.refined === "object"
    ? applied.refined : null;
  const refinedStart = timingStemFiniteNumber(refined?.start);
  const refinedEnd = timingStemFiniteNumber(refined?.end);
  const acceptedCandidate = candidate && Number.isFinite(refinedStart) && Number.isFinite(refinedEnd)
    ? { ...candidate, candidate: { start: refinedStart, end: refinedEnd } }
    : candidate;
  const acceptedCue = acceptedCandidate && Number.isFinite(refinedStart) && Number.isFinite(refinedEnd)
    ? {
      start: refinedStart,
      end: refinedEnd,
      text: String(acceptedCandidate.reference_lyric || acceptedCandidate.expected_cue?.text || ""),
    }
    : (entry?.acceptedCue && typeof entry.acceptedCue === "object" ? entry.acceptedCue : null);
  return {
    ...entry,
    ok: true,
    accepted: true,
    // The quality hold is a property of the generated candidate, not just of the entry: a candidate
    // produced as held and accepted manually must still show that it was held.
    held: Boolean(entry?.held) || candidate?.auto_acceptable === false,
    operationError: "",
    error: "",
    candidate: acceptedCandidate,
    applied: applied && typeof applied === "object" ? applied : null,
    acceptedCue,
    // Cancel in the accepted review must restore the committed range, not a pre-Accept edit.
    audioReviewOriginal: timingStemAcceptedAudioReviewSnapshot(acceptedCandidate, applied),
  };
}

// Decide what a successful apply does to the store. The accepted entry is only recorded when the store
// still holds it (or holds nothing for that line): a newer candidate that landed during the await wins
// the line, survives untouched, and is explicitly *not* marked accepted.
export function timingStemAcceptedCandidateChange(store, stemId, entry, applied = null) {
  const plan = timingStemPostAcceptPlan(store, stemId, entry);
  const acceptedEntry = timingStemAcceptedCandidateEntry(entry, applied);
  const replaceable = !plan.currentEntry || plan.acceptedIsCurrent || plan.currentIsAcceptedHistory;
  const changes = replaceable
    ? [{ line: plan.line, expectedEntry: plan.currentEntry || null, entry: acceptedEntry }]
    : [];
  return { plan, acceptedEntry, changes };
}

// A freshly aligned auto-accept candidate is written to the store *before* acceptWhisperxCandidates
// runs, so the accept is judged against the fresh entry (same object) instead of whatever stale
// failed/pending entry the line still held. That stale entry is replaced by the accepted history.
export function timingStemFreshCandidateEntry(candidate = {}) {
  return {
    line: Number(candidate.line ?? candidate.candidate?.line ?? 0),
    ok: true,
    held: candidate.auto_acceptable === false,
    candidate,
  };
}

// Install one aligned batch result, but only while its line still holds the entry it held when the batch
// started. An accept/reject/replacement that landed during the aligns is a different object (identity,
// not content), so a stale batch result can never replace accepted history or a newer candidate.
export function timingStemMergeCollectedCandidates(store, stemId, baselineStore, entries = []) {
  let next = store;
  for (const entry of Array.isArray(entries) ? entries : []) {
    const line = timingStemEntryLine(entry);
    if (!Number.isFinite(line) || line <= 0) continue;
    const current = timingStemCandidateEntryFor(next, stemId, line);
    const baseline = timingStemCandidateEntryFor(baselineStore, stemId, line);
    if (current !== baseline) continue;
    next = timingStemStoreCandidate(next, stemId, entry);
  }
  return next;
}

// Apply planned removals/replacements only where the store still holds the entry the plan was made for.
// Anything newer that landed during the awaits is left untouched. An expected entry of null means the
// line held nothing when the change was planned, so the change only applies while it still holds nothing.
export function timingStemApplyCandidateChanges(store, stemId, changes = []) {
  let next = store;
  for (const change of Array.isArray(changes) ? changes : []) {
    const line = Number(change?.line);
    if (!Number.isFinite(line)) continue;
    const current = timingStemCandidateEntryFor(next, stemId, line);
    const expectedEntry = change?.expectedEntry ?? null;
    const matches = expectedEntry
      ? timingStemSameCandidateEntry(current, expectedEntry)
      : !current;
    if (!matches) continue;
    if (change.remove === true) next = timingStemRejectCandidate(next, stemId, line);
    else if (change.entry) next = timingStemStoreCandidate(next, stemId, change.entry);
  }
  return next;
}

// Reject must also refuse to remove a candidate that was replaced after the card was rendered.
export function timingStemRemoveCandidateIfCurrent(store, stemId, expectedEntry) {
  const line = timingStemEntryLine(expectedEntry);
  const current = timingStemCandidateEntryFor(store, stemId, line);
  if (!timingStemSameCandidateEntry(current, expectedEntry)) {
    return { store, removed: false, currentEntry: current };
  }
  return { store: timingStemRejectCandidate(store, stemId, line), removed: true, currentEntry: current };
}

// Presentation-only state for the candidate accordions: which candidate is expanded (at most one per
// stem) and which candidates show their alignment log. Kept as pure helpers so a routine parent render
// rebuilds the DOM from this state instead of losing it, and so the reset rules are testable without a
// DOM. Nothing here touches the server or a candidate payload; Accept/Reject own those.
export function timingStemCandidateUiState() {
  return { stems: {} };
}

// The prepare-issued crop token identifies a prepared candidate. A newer crop for the same line has a
// different token, which is how a replacement starts collapsed.
export function timingStemCandidateToken(entry) {
  const candidate = entry?.candidate && typeof entry.candidate === "object" ? entry.candidate : {};
  return String(candidate.crop_token || candidate.crop_sha256 || "").trim();
}

// A failed alignment has no prepared crop, so its identity is the error it recorded. A new failure with
// a different error starts collapsed, just like a replacement crop on a pending candidate.
function timingStemCandidateUiIdentity(entry) {
  if (entry?.ok === false) return `error:${String(entry?.error || "").trim()}`;
  return timingStemCandidateToken(entry);
}

// The saved cue a failed line was going to be aligned against, used for its summary line/lyric/range.
export function timingStemSavedCue(stem, line) {
  const index = Number(line) - 1;
  if (!Number.isFinite(index) || index < 0) return null;
  const cue = parseTimingSrtCues(stem?.timing?.srt_text || "")[index];
  return cue
    ? { text: String(cue.text || ""), start: cue.start, end: cue.end }
    : null;
}

// A candidate was aligned against one saved cue. If that cue's lyric or start/end changed afterwards (a
// manual line edit plus Save, or another tab), the prepared crop no longer describes this line: a fresh
// prepare would bind the new cue to an alignment made for the old one, and applying it would fail the
// revision check. Such a candidate needs a new alignment, not another re-prepare.
export function timingStemCandidateCueChanged(candidate = {}, cue = null) {
  const expected = candidate?.expected_cue;
  if (!expected || typeof expected !== "object") return false;
  if (!cue || typeof cue !== "object") return true;
  if (String(expected.text ?? "").trim() !== String(cue.text ?? "").trim()) return true;
  const expectedStart = Number(expected.start);
  const expectedEnd = Number(expected.end);
  if (!Number.isFinite(expectedStart) || !Number.isFinite(expectedEnd)) return false;
  const cueStart = Number(cue.start);
  const cueEnd = Number(cue.end);
  if (!Number.isFinite(cueStart) || !Number.isFinite(cueEnd)) return true;
  return Math.abs(expectedStart - cueStart) > 0.001 || Math.abs(expectedEnd - cueEnd) > 0.001;
}

function timingStemCandidateUiStem(state, stemId) {
  const key = String(stemId || "");
  const stems = state && typeof state === "object" && state.stems && typeof state.stems === "object" ? state.stems : {};
  const stem = stems[key];
  if (!stem || typeof stem !== "object") return { openLine: 0, candidates: {} };
  return {
    openLine: Number(stem.openLine) || 0,
    candidates: stem.candidates && typeof stem.candidates === "object" ? stem.candidates : {},
  };
}

function timingStemCandidateUiNext(state, stemId, stem) {
  const stems = state && typeof state === "object" && state.stems && typeof state.stems === "object" ? state.stems : {};
  return {
    stems: {
      ...stems,
      [String(stemId || "")]: { openLine: Number(stem.openLine) || 0, candidates: { ...stem.candidates } },
    },
  };
}

// Reconcile the stored state with the candidates a render is about to show. Entries that are gone are
// dropped (Reject/Dismiss, a new generation), a replaced crop or a different failure forgets its
// expansion and log, and the open line survives only while the same entry is still on screen. Failed
// alignments participate: they are accordions too, and skipping them would let their slot go stale.
export function timingStemCandidateUiSync(state, stemId, entries = []) {
  const before = timingStemCandidateUiStem(state, stemId);
  const candidates = {};
  for (const entry of Array.isArray(entries) ? entries : []) {
    if (!entry || typeof entry !== "object") continue;
    const line = Number(entry.line ?? entry.candidate?.line);
    if (!Number.isFinite(line) || line <= 0) continue;
    // A failed entry has no candidate; it is still an accordion the person can open.
    if (entry.ok !== false && !entry.candidate) continue;
    const token = timingStemCandidateUiIdentity(entry);
    const previous = before.candidates[line];
    const sameCrop = Boolean(previous) && String(previous.token || "") === token;
    candidates[line] = { token, logOpen: sameCrop && previous.logOpen === true };
  }
  const openLine = Number(before.openLine) || 0;
  const previousOpen = before.candidates[openLine];
  const openStillCurrent = Boolean(candidates[openLine])
    && (!previousOpen || String(previousOpen.token || "") === String(candidates[openLine].token || ""));
  return timingStemCandidateUiNext(state, stemId, { openLine: openStillCurrent ? openLine : 0, candidates });
}

export function timingStemCandidateUiOpen(state, stemId, line) {
  const wanted = Number(line);
  if (!Number.isFinite(wanted) || wanted <= 0) return state;
  const before = timingStemCandidateUiStem(state, stemId);
  return timingStemCandidateUiNext(state, stemId, { openLine: wanted, candidates: before.candidates });
}

// Close the open candidate. Passing a line only closes when that line is the one currently open, so a
// sibling accordion closing itself never clears the candidate the person just opened.
export function timingStemCandidateUiClose(state, stemId, line) {
  const before = timingStemCandidateUiStem(state, stemId);
  const openLine = Number(before.openLine) || 0;
  if (!openLine) return state;
  if (line !== undefined && line !== null) {
    const closing = Number(line);
    if (!Number.isFinite(closing) || closing !== openLine) return state;
  }
  return timingStemCandidateUiNext(state, stemId, { openLine: 0, candidates: before.candidates });
}

export function timingStemCandidateUiToggle(state, stemId, line) {
  const wanted = Number(line);
  if (Number(timingStemCandidateUiStem(state, stemId).openLine) === wanted) {
    return timingStemCandidateUiClose(state, stemId, wanted);
  }
  return timingStemCandidateUiOpen(state, stemId, wanted);
}

export function timingStemCandidateUiIsOpen(state, stemId, line) {
  return Number(timingStemCandidateUiStem(state, stemId).openLine) === Number(line);
}

// Reject/Dismiss remove the entry, so its expansion and log never come back. Accept keeps the entry as
// accepted history, so it deliberately does not forget the line.
export function timingStemCandidateUiForget(state, stemId, line) {
  const before = timingStemCandidateUiStem(state, stemId);
  const wanted = Number(line);
  const candidates = { ...before.candidates };
  delete candidates[wanted];
  return timingStemCandidateUiNext(state, stemId, {
    openLine: Number(before.openLine) === wanted ? 0 : before.openLine,
    candidates,
  });
}

export function timingStemCandidateUiLogOpen(state, stemId, line) {
  const record = timingStemCandidateUiStem(state, stemId).candidates[Number(line)];
  return Boolean(record) && record.logOpen === true;
}

export function timingStemCandidateUiSetLog(state, stemId, line, open) {
  const before = timingStemCandidateUiStem(state, stemId);
  const wanted = Number(line);
  const record = before.candidates[wanted];
  if (!record) return state;
  return timingStemCandidateUiNext(state, stemId, {
    openLine: before.openLine,
    candidates: { ...before.candidates, [wanted]: { ...record, logOpen: Boolean(open) } },
  });
}

// What a collapsed candidate title says: line and lyric, the candidate's full-song range, its mean (and
// lowest) word score when it returned any, and whether it is accepted history, an alignment failure, or
// still pending (with the quality gate holding it). Scores are word scores, not a calibrated confidence.
export function timingStemCandidateSummary(entry = {}) {
  const candidate = entry?.candidate && typeof entry.candidate === "object" ? entry.candidate : {};
  const engine = String(candidate.engine || entry?.engine || TIMING_STEM_WHISPERX_ENGINE);
  const failed = entry?.ok === false;
  const accepted = entry?.accepted === true;
  const cue = entry?.cue && typeof entry.cue === "object" ? entry.cue : null;
  const line = Number(entry?.line ?? candidate.line ?? 0);
  const lyric = String(
    cue?.text
      || candidate.reference_lyric
      || candidate.expected_cue?.text
      || (Array.isArray(candidate.payload?.segments)
        ? candidate.payload.segments.map((segment) => String(segment?.text || "")).join(" ")
        : ""),
  ).replace(/\s+/g, " ").trim();
  const range = candidate.candidate && typeof candidate.candidate === "object" ? candidate.candidate : {};
  const start = Number(cue?.start ?? range.start);
  const end = Number(cue?.end ?? range.end);
  const hasRange = Number.isFinite(start) && Number.isFinite(end);
  // Accepted history may carry the scores the refinement writer recorded; pending candidates carry
  // theirs on the candidate. Scores appear only when one of them actually returned them.
  const applied = entry?.applied && typeof entry.applied === "object" ? entry.applied : {};
  const meanRaw = candidate.mean_word_score ?? applied.mean_word_score;
  const lowestRaw = candidate.min_word_score ?? applied.min_word_score;
  const mean = meanRaw === null || meanRaw === undefined ? NaN : Number(meanRaw);
  const lowest = lowestRaw === null || lowestRaw === undefined ? NaN : Number(lowestRaw);
  const held = entry?.held === true || candidate.auto_acceptable === false;
  const needsRebind = entry?.needsRebind === true && !accepted && !failed;
  const rebindBlocked = entry?.rebindBlocked === true && !accepted && !failed;
  const status = accepted ? "accepted" : failed ? "failed" : held ? "held" : "pending";
  const statusText = accepted
    ? "Accepted"
    : failed
      ? (engine === TIMING_STEM_ENGINE ? "Refinement failed" : "Alignment failed")
      : rebindBlocked
        ? "Needs a new candidate"
        : needsRebind
          ? "Needs re-prepare"
          : held
            ? "Review suggested"
            : "Ready to accept";
  return {
    line: Number.isFinite(line) ? line : 0,
    lyric,
    engine,
    start: hasRange ? start : null,
    end: hasRange ? end : null,
    rangeText: hasRange ? `${start.toFixed(3)}-${end.toFixed(3)}s full song` : "time range unavailable",
    meanScore: Number.isFinite(mean) ? mean : null,
    minScore: Number.isFinite(lowest) ? lowest : null,
    meanText: Number.isFinite(mean) ? `mean score ${mean.toFixed(3)}` : "",
    minText: Number.isFinite(lowest) ? `min ${lowest.toFixed(3)}` : "",
    statusText,
    status,
    held,
    accepted,
    failed,
    needsRebind,
    rebindBlocked,
    operationError: String(entry?.operationError || ""),
  };
}

// Store an entry rebuilt from a fresh prepare while keeping the entry's review-only metadata. The
// original-range snapshot is what Cancel restores; it must survive another line's accept/rebind.
export function timingStemReboundCandidateEntry(entry = {}, prepared = {}) {
  return {
    ...entry,
    ok: true,
    error: "",
    held: Boolean(entry?.held),
    // The fresh prepare has just bound this line to the current SRT revision, so a later Accept no
    // longer needs another prepare, and any earlier prepare/apply error is cleared.
    needsRebind: false,
    rebindBlocked: false,
    operationError: "",
    candidate: timingStemRebindWhisperxCandidate(entry?.candidate || {}, prepared),
  };
}

// Accept changes the SRT every other candidate was prepared against. Rather than preparing every
// sibling up front (one server crop write per Accept, quadratic across a batch), describe the marks
// that say "prepare this line once, when it is accepted". Accepted history is a record of what was
// already applied and is excluded; failures have no candidate to prepare.
export function timingStemRebindMarks(entries = []) {
  const marks = [];
  for (const entry of Array.isArray(entries) ? entries : []) {
    if (!entry || typeof entry !== "object") continue;
    if (!entry.candidate || entry.accepted === true || entry.needsRebind === true) continue;
    // A candidate that cannot be re-bound (its saved line changed, or the prepare failed) must stay
    // blocked: re-marking it would restart the retry loop this record exists to stop.
    if (entry.rebindBlocked === true) continue;
    marks.push({
      line: timingStemEntryLine(entry),
      expectedEntry: entry,
      entry: { ...entry, needsRebind: true },
    });
  }
  return marks;
}

// ----------------------------------------------------------------------------------------------------------------------
// One operation guard per stem. Generation, WhisperX collection/refinement, Accept and Clear all run
// against the same stem files, so exactly one of them may be active for a stem at a time. Clear is a
// project-wide operation and refuses while any stem is busy. The helpers are pure so the panel's
// button state and the refusal text have one source of truth.
// ----------------------------------------------------------------------------------------------------------------------

export const TIMING_STEM_OPERATION_KINDS = ["generate", "collect", "refine", "accept", "save"];

export function timingStemOperationGuard() {
  return { clear: false, stems: {} };
}

export function timingStemOperationFor(state, stemId) {
  const stems = state && typeof state === "object" && state.stems && typeof state.stems === "object" ? state.stems : {};
  const operation = stems[String(stemId || "")];
  return operation && typeof operation === "object" ? operation : null;
}

export function timingStemOperationBusy(state) {
  if (state && state.clear === true) return true;
  const stems = state && typeof state === "object" && state.stems && typeof state.stems === "object" ? state.stems : {};
  return Object.keys(stems).length > 0;
}

export function timingStemOperationReason(operation) {
  if (!operation || typeof operation !== "object") return "";
  if (operation.kind === "accept") {
    return `Wait for the WhisperX candidate for line ${Number(operation.line) || "?"} that is currently being accepted.`;
  }
  if (operation.kind === "generate") return "Wait for this stem's running timing generation to finish.";
  if (operation.kind === "collect") return "Wait for the running WhisperX candidate collection to finish.";
  if (operation.kind === "refine") return "Wait for the running refinement to finish.";
  if (operation.kind === "save") return "Wait for the edited timing lines to finish saving.";
  return "Wait for the running timing operation to finish.";
}

export function timingStemOperationActivity(operation) {
  if (!operation || typeof operation !== "object") return "";
  if (operation.kind === "accept") return `a WhisperX candidate for line ${Number(operation.line) || "?"} is being accepted`;
  if (operation.kind === "generate") return "timing generation is running";
  if (operation.kind === "collect") return "a WhisperX candidate collection is running";
  if (operation.kind === "refine") return "a refinement is running";
  if (operation.kind === "save") return "edited timing lines are being saved";
  return "a timing operation is running";
}

// Refusal for a new operation, or "" when it may start. `kind` is one of TIMING_STEM_OPERATION_KINDS.
export function timingStemOperationRefusal(state, stemId, kind) {
  if (!TIMING_STEM_OPERATION_KINDS.includes(String(kind))) return `Unknown timing operation: ${kind}.`;
  if (state && state.clear === true) return "Timing Stems is being cleared. Wait for it to finish.";
  const busy = timingStemOperationFor(state, stemId);
  if (!busy) return "";
  if (kind === "generate" && busy.kind === "accept") {
    return `Generate timing must wait: the WhisperX candidate for line ${Number(busy.line) || "?"} is being accepted.`;
  }
  if (kind === "accept" && busy.kind === "generate") {
    return "Accept must wait: this stem's timing generation is still running.";
  }
  return timingStemOperationReason(busy);
}

export function timingStemBeginOperation(state, stemId, kind, { line = 0 } = {}) {
  const reason = timingStemOperationRefusal(state, stemId, kind);
  if (reason) return { ok: false, reason, state, operation: null };
  return {
    ok: true,
    reason: "",
    state: {
      clear: Boolean(state?.clear),
      stems: {
        ...(state && typeof state === "object" && state.stems && typeof state.stems === "object" ? state.stems : {}),
        [String(stemId || "")]: { kind: String(kind), line: Number(line) || 0 },
      },
    },
    operation: { kind: String(kind), line: Number(line) || 0 },
  };
}

export function timingStemEndOperation(state, stemId) {
  const stems = { ...(state && typeof state === "object" && state.stems && typeof state.stems === "object" ? state.stems : {}) };
  delete stems[String(stemId || "")];
  return { clear: Boolean(state?.clear), stems };
}

export function timingStemBeginClear(state) {
  if (state && state.clear === true) {
    return { ok: false, reason: "Timing Stems is already being cleared.", state };
  }
  const stems = state && typeof state === "object" && state.stems && typeof state.stems === "object" ? state.stems : {};
  const busyStem = Object.keys(stems)[0];
  if (busyStem) {
    return {
      ok: false,
      reason: `Cannot clear Timing Stems while ${timingStemOperationActivity(stems[busyStem])}.`,
      state,
    };
  }
  return { ok: true, reason: "", state: { clear: true, stems: {} } };
}

export function timingStemEndClear(state) {
  return { clear: false, stems: { ...(state && typeof state === "object" && state.stems && typeof state.stems === "object" ? state.stems : {}) } };
}

// ----------------------------------------------------------------------------------------------------------------------
// Prepared-crop cleanup. The crop belongs to one candidate and is review-only audio: it is never the
// SRT or the main project audio. The request carries the same bindings as review_peaks so the server
// can resolve the one file from the manifest; the frontend never sends a path. Returns null when there
// is no valid candidate/token/hash to delete, so Reject/Dismiss can skip the call entirely.
// ----------------------------------------------------------------------------------------------------------------------

export const TIMING_STEM_CROP_DELETE_ROUTE = "/vrgdg/music_builder/timing_stems/review_crop/delete";

export function timingStemCropDeleteRequest({ projectFolder, stemId, line, candidate } = {}) {
  const folder = String(projectFolder || "").trim();
  const stem = String(stemId || "").trim();
  const source = candidate && typeof candidate === "object" ? candidate : {};
  const number = Number(line ?? source.line);
  const token = String(source.crop_token || "").trim();
  const sha = String(source.crop_sha256 || "").trim();
  if (!folder || !stem) return null;
  if (!Number.isInteger(number) || number < 1) return null;
  if (!token || !sha) return null;
  return {
    project_folder: folder,
    stem_id: stem,
    line: number,
    crop_token: token,
    crop_sha256: sha,
  };
}

// A refine_apply refusal caused by the saved SRT/cue changing while the refinement was queued is
// recoverable by preparing a fresh binding for the preserved candidate. Other apply failures do not
// imply a stale binding, so they must not blindly trigger a rebind.
export function timingStemApplyNeedsRebind(message) {
  return /changed while this refinement was queued/i.test(String(message || ""));
}

// Auto refinement is an explicit opt-in batch action. Align one line, then decide from the backend's
// quality gate: a candidate that passed is accepted before the next line is prepared, so a full-song run
// is linear, not quadratic. A candidate the gate held is handed to ``holdCandidate`` (the panel stores it
// for manual Accept/Reject) and is never applied. Alignment failures (no candidate) are reported in
// ``failed``; prepare/apply failures keep their candidate and are reported separately in
// ``acceptFailed`` so they never become "no candidate produced" cards.
export async function timingStemAutoRefineLines({ lines = [], alignLine, acceptLine, holdCandidate } = {}) {
  const accepted = [];
  const held = [];
  const failed = [];
  const acceptFailed = [];
  const warnings = [];
  for (const rawLine of lines) {
    const line = Number(rawLine);
    let candidate;
    try {
      candidate = await alignLine(line);
    } catch (error) {
      failed.push({ line, error: String(error?.message || error) });
      continue;
    }
    if (candidate && candidate.auto_acceptable === false) {
      const reasons = Array.isArray(candidate.quality_reasons)
        ? candidate.quality_reasons.map((reason) => String(reason))
        : [];
      try {
        if (typeof holdCandidate === "function") await holdCandidate(candidate);
        held.push({ line, reasons });
      } catch (error) {
        failed.push({ line, error: `The candidate could not be held for review: ${String(error?.message || error)}` });
      }
      continue;
    }
    try {
      const result = await acceptLine(candidate);
      if (result?.ok) {
        accepted.push(line);
        for (const error of result.refresh_errors || []) warnings.push({ line, error: String(error) });
      } else acceptFailed.push({ line, error: String(result?.error || "The candidate was not accepted.") });
    } catch (error) {
      acceptFailed.push({ line, error: String(error?.message || error) });
    }
  }
  return { accepted, held, failed, acceptFailed, warnings };
}

function timingStemSeconds(value) {
  const number = Number(value);
  return Number.isFinite(number) ? number.toFixed(3) : "?";
}

// Human label for a candidate's refinement engine. WhisperX stays the default label for older entries
// that predate the engine field, so existing candidate text is unchanged.
function timingStemEngineLabel(engine) {
  return String(engine || "") === TIMING_STEM_ENGINE ? "Stable-ts" : "WhisperX";
}

// Old vs candidate full-song timing, every word's time and (for WhisperX) score, and the score warnings.
// Accept and Reject stay explicit; the text always says the candidate is estimated and has not been
// applied. Stable-ts candidates carry no word scores and have no automatic quality gate, so their engine
// text and quality text never mention wav2vec2, the Whisper checkpoint, scores or auto-accept.
export function timingStemWhisperxCandidateNotice(candidate = {}) {
  const lines = [];
  const isWhisperx = String(candidate.engine || TIMING_STEM_WHISPERX_ENGINE) !== TIMING_STEM_ENGINE;
  const engineLabel = isWhisperx ? "WhisperX" : "Stable-ts";
  const number = Number(candidate.line || 0);
  const old = candidate.old || {};
  const next = candidate.candidate || {};
  lines.push(
    `Line ${number} ${engineLabel} candidate: ${timingStemSeconds(old.start)}-${timingStemSeconds(old.end)}s `
    + `becomes ${timingStemSeconds(next.start)}-${timingStemSeconds(next.end)}s (full song).`,
  );
  if (isWhisperx) {
    lines.push(
      `Engine: WhisperX ${candidate.alignment_model || TIMING_STEM_WHISPERX_ALIGNMENT_MODEL} `
      + `(${candidate.device || "cpu"}). It aligns the exact saved lyric text and ignores the selected Whisper checkpoint.`,
    );
  } else {
    const model = String(candidate.model_name || TIMING_STEM_MODEL);
    lines.push(
      `Engine: Stable-ts ${model} re-transcribed the exact saved lyric line on the prepared crop. `
      + "The timing is still estimated, and each candidate is accepted or rejected by hand.",
    );
  }
  const selectionReasons = (Array.isArray(candidate.selection_quality_reasons) ? candidate.selection_quality_reasons : [])
    .map((reason) => String(reason || "").trim())
    .filter(Boolean);
  const selection = candidate.crop_selection && typeof candidate.crop_selection === "object" ? candidate.crop_selection : null;
  if (selection && selection.enabled) {
    const local = selection.local || {};
    const full = selection.full_song || {};
    const aligned = selection.alignment || {};
    lines.push(
      `VAD-guided crop selection (${selection.method || "silero"}): selected `
      + `${timingStemSeconds(local.start)}-${timingStemSeconds(local.end)}s of the prepared crop `
      + `(${timingStemSeconds(full.start)}-${timingStemSeconds(full.end)}s full song).`,
    );
    lines.push(
      `WhisperX aligned ${timingStemSeconds(aligned.start)}-${timingStemSeconds(aligned.end)}s of the original crop. `
      + "The prepared crop, cue and word times are unchanged.",
    );
    if (selection.confident === true) {
      lines.push(`Crop selection: confident${selection.changed ? " (it narrowed the aligned region)" : ""}.`);
    } else {
      lines.push("Crop selection: uncertain. The full original crop was aligned for manual review, and this candidate is never auto-accepted.");
    }
    const sections = Array.isArray(selection.detected_sections) ? selection.detected_sections : [];
    if (sections.length) {
      lines.push(
        "Detected speech regions: "
        + sections.map((section) => `${timingStemSeconds(section?.start)}-${timingStemSeconds(section?.end)}s`).join(", ")
        + ".",
      );
    }
    (Array.isArray(selection.warnings) ? selection.warnings : []).forEach((warning) => {
      lines.push(`Crop selection: ${String(warning)}`);
    });
    selectionReasons.forEach((reason) => lines.push(`Crop selection: ${reason}`));
  }
  const words = Array.isArray(candidate.words) ? candidate.words : [];
  if (words.length) {
    lines.push(
      "Words: " + words.map((word) => {
        if (!isWhisperx) {
          return `"${String(word?.text || "")}" ${timingStemSeconds(word?.start)}-${timingStemSeconds(word?.end)}s`;
        }
        const score = Number(word?.score);
        const scoreText = word?.score === null || word?.score === undefined || !Number.isFinite(score)
          ? "no score"
          : score.toFixed(3);
        return `"${String(word?.text || "")}" ${timingStemSeconds(word?.start)}-${timingStemSeconds(word?.end)}s (${scoreText})`;
      }).join(" | "),
    );
  }
  if (isWhisperx) {
    const mean = candidate.mean_word_score === null || candidate.mean_word_score === undefined
      ? NaN : Number(candidate.mean_word_score);
    const lowest = candidate.min_word_score === null || candidate.min_word_score === undefined
      ? NaN : Number(candidate.min_word_score);
    if (Number.isFinite(mean) || Number.isFinite(lowest)) {
      lines.push(
        `Word confidence: mean ${Number.isFinite(mean) ? mean.toFixed(3) : "?"}`
        + `, lowest ${Number.isFinite(lowest) ? lowest.toFixed(3) : "?"}.`,
      );
    } else {
      lines.push("Word confidence: no scores returned.");
    }
  }
  const warnings = Array.isArray(candidate.warnings) ? candidate.warnings : [];
  warnings.forEach((warning) => lines.push(String(warning)));
  const qualityReasons = Array.isArray(candidate.quality_reasons) ? candidate.quality_reasons : [];
  const selectionReasonSet = new Set(selectionReasons);
  const acousticReasons = qualityReasons.filter((reason) => !selectionReasonSet.has(String(reason || "").trim()));
  if (!isWhisperx) {
    lines.push("Manual candidate: there is no automatic acceptance gate for Stable-ts; Accept or Reject it after review.");
  } else if (candidate.auto_acceptable === false) {
    lines.push(
      "Held for review: this candidate does not meet the automatic acceptance quality gate, so it is never auto-accepted. "
      + "Its existing generated cue is unchanged. Review the reasons below and Accept or Reject it manually.",
    );
    if (acousticReasons.length) {
      acousticReasons.forEach((reason) => lines.push(`Quality gate: ${String(reason)}`));
    } else if (!selectionReasons.length) {
      lines.push("Quality gate: the candidate was reported as not auto-acceptable.");
    }
  } else if (candidate.auto_acceptable === true) {
    lines.push("Quality gate: passed, so an off-by-default auto switch may accept this candidate without review. The timing is still estimated.");
  }
  lines.push("Estimated, never exact. Accept applies this candidate through the existing refinement and makes any approval stale; Reject discards it and changes nothing.");
  return lines;
}

// The details log of an accepted history entry: what was applied, with the same estimated wording. It
// never offers Accept/Reject, because the candidate is already part of the saved timing.
export function timingStemAcceptedCandidateNotice(entry = {}) {
  const candidate = entry?.candidate && typeof entry.candidate === "object" ? entry.candidate : {};
  const applied = entry?.applied && typeof entry.applied === "object" ? entry.applied : {};
  const line = Number(entry?.line ?? candidate.line ?? 0);
  const lines = [];
  lines.push(`Line ${line}: this candidate was accepted and applied through the existing refinement writer.`);
  const old = applied.old || candidate.old || {};
  const refined = applied.refined || candidate.candidate || {};
  const oldStart = Number(old.start);
  const oldEnd = Number(old.end);
  const newStart = Number(refined.start);
  const newEnd = Number(refined.end);
  if ([oldStart, oldEnd, newStart, newEnd].every((value) => Number.isFinite(value))) {
    lines.push(`Applied timing: ${timingStemSeconds(oldStart)}-${timingStemSeconds(oldEnd)}s became ${timingStemSeconds(newStart)}-${timingStemSeconds(newEnd)}s.`);
  }
  const meanRaw = candidate.mean_word_score ?? applied.mean_word_score;
  const lowestRaw = candidate.min_word_score ?? applied.min_word_score;
  const mean = meanRaw === null || meanRaw === undefined ? NaN : Number(meanRaw);
  const lowest = lowestRaw === null || lowestRaw === undefined ? NaN : Number(lowestRaw);
  if (Number.isFinite(mean) || Number.isFinite(lowest)) {
    lines.push(
      `Word confidence: mean ${Number.isFinite(mean) ? mean.toFixed(3) : "?"}`
      + `, lowest ${Number.isFinite(lowest) ? lowest.toFixed(3) : "?"}.`,
    );
  }
  const warnings = Array.isArray(applied.warnings) && applied.warnings.length
    ? applied.warnings
    : (Array.isArray(candidate.warnings) ? candidate.warnings : []);
  warnings.forEach((warning) => lines.push(String(warning)));
  // The quality hold and its gate reasons are not score-warning bands: a candidate can be held because
  // the mean is below the auto-accept threshold while every word warning band is clear. Keep the gate
  // reasons and the VAD/selection reasons in the accepted record so the hold stays explained.
  const held = entry?.held === true || candidate.auto_acceptable === false;
  const qualityReasons = [
    ...(Array.isArray(candidate.quality_reasons) ? candidate.quality_reasons : []),
    ...(Array.isArray(applied.quality_reasons) ? applied.quality_reasons : []),
  ].map((reason) => String(reason || "").trim()).filter(Boolean);
  const selectionReasons = [
    ...(Array.isArray(candidate.selection_quality_reasons) ? candidate.selection_quality_reasons : []),
    ...(Array.isArray(applied.selection_quality_reasons) ? applied.selection_quality_reasons : []),
  ].map((reason) => String(reason || "").trim()).filter(Boolean);
  if (held) {
    lines.push("Held for review when it was produced: this candidate did not meet the automatic acceptance quality gate; it was accepted manually.");
  }
  [...new Set(qualityReasons)].forEach((reason) => lines.push(`Quality gate: ${reason}`));
  [...new Set(selectionReasons)].forEach((reason) => lines.push(`Crop selection: ${reason}`));
  lines.push("This is accepted history. The SRT and word timings already include it; Review audio can still edit this line's start/end and Apply edited timing saves the new range through the normal SRT save. Dismiss hides this entry and may delete its review-only crop, and never undoes the timing.");
  return lines;
}

// The details log of a failed alignment. There is no candidate and nothing was applied.
export function timingStemFailedCandidateNotice(entry = {}) {
  const line = Number(entry?.line ?? 0);
  const cue = entry?.cue && typeof entry.cue === "object" ? entry.cue : null;
  const engine = String(entry?.engine || entry?.candidate?.engine || TIMING_STEM_WHISPERX_ENGINE);
  const engineLabel = engine === TIMING_STEM_ENGINE ? "Stable-ts" : "WhisperX";
  const verb = engine === TIMING_STEM_ENGINE ? "refined" : "aligned";
  const lines = [];
  if (cue) {
    lines.push(`Saved cue for line ${line}: ${timingStemSeconds(cue.start)}-${timingStemSeconds(cue.end)}s, "${String(cue.text || "")}".`);
  }
  lines.push(`Line ${line} could not be ${verb} with ${engineLabel}: ${String(entry?.error || "unknown error")}`);
  lines.push("No candidate was produced and nothing was applied. Dismiss hides this entry; the SRT and word timings are unchanged.");
  return lines;
}


// Human-readable old vs refined line for the panel. Always says the timing is estimated and flags
// differences over the review threshold; nothing is called exact.
export function timingStemRefineNotice(result = {}) {
  const lines = [];
  const number = Number(result.line || 0);
  const old = result.old || {};
  const refined = result.refined || {};
  const oldStart = Number(old.start);
  const oldEnd = Number(old.end);
  const refinedStart = Number(refined.start);
  const refinedEnd = Number(refined.end);
  lines.push(`Line ${number} refined: ${oldStart.toFixed(3)}-${oldEnd.toFixed(3)}s became ${refinedStart.toFixed(3)}-${refinedEnd.toFixed(3)}s.`);
  lines.push("Estimated timing from the local second pass. Review it; it is not exact.");
  const conflicts = Array.isArray(result.conflicts) ? result.conflicts : [];
  if (conflicts.length) lines.push(`${conflicts.length} refined line(s) moved more than 0.15s and need review.`);
  const warnings = Array.isArray(result.warnings) ? result.warnings : [];
  warnings
    .filter((warning) => !/^Line \d+ moved more than/.test(String(warning)))
    .forEach((warning) => lines.push(String(warning)));
  if (result.approval_stale) lines.push("The existing approval is now stale. Review the refined timing and approve it again.");
  return lines;
}


export function normalizeTimingStemRole(role) {
  const value = String(role || "").trim().toLowerCase().replace(/[\s-]+/g, "_");
  return TIMING_STEM_ROLES.some((item) => item.value === value) ? value : "";
}

// Request body for POST .../timing_stems/import. Validates the label and role before anything is uploaded.
export function timingStemUploadPayload({ label, role, sourcePath, fileName, dataUrl, replace } = {}) {
  const cleanLabel = String(label || "").trim();
  const cleanRole = normalizeTimingStemRole(role || "lead_vocal");
  if (!cleanLabel) throw new Error("Give this timing stem a label, such as Lead vocal.");
  if (!cleanRole) throw new Error(`Unknown timing stem role: ${role}.`);
  if (String(sourcePath || "").trim()) {
    return { label: cleanLabel, role: cleanRole, source_path: String(sourcePath).trim(), replace: Boolean(replace) };
  }
  if (String(dataUrl || "").trim()) {
    return {
      label: cleanLabel,
      role: cleanRole,
      audio_data: String(dataUrl),
      audio_name: String(fileName || `${cleanRole}.wav`),
      replace: Boolean(replace),
    };
  }
  throw new Error("Choose a stem audio file, or an audio file that is already in the project.");
}

// Request for save_result. The expected hash is captured before generation starts, so a stem replaced
// while Stable-ts runs cannot have another stem's result recorded against it.
export function timingStemSaveResultPayload({ stemId, payload, referenceLyrics, expectedSourceHash, expectedSrtHash, settings, durationSeconds, modelName } = {}) {
  const config = settings && typeof settings === "object" ? settings : {};
  const gapSettings = timingStemGapSettings({
    adjustGaps: config.adjust_gaps,
    durationThreshold: config.duration_threshold,
    oneSection: config.one_section,
  });
  const recordedSettings = { ...config, ...gapSettings };
  // A regeneration reads the stem's saved SRT before it runs. Sending the revision it started from lets
  // the server refuse the result when another tab saved or refined that SRT while the generation ran,
  // instead of overwriting the newer timing. Omitted when the stem has no timing yet.
  const expectedSrtHashValue = String(expectedSrtHash || "").trim();
  return {
    stem_id: String(stemId || ""),
    payload,
    reference_lyrics: String(referenceLyrics || ""),
    expected_source_hash: String(expectedSourceHash || ""),
    ...(expectedSrtHashValue ? { expected_srt_hash: expectedSrtHashValue } : {}),
    settings: recordedSettings,
    model_name: String(modelName || config.model_name || TIMING_STEM_MODEL),
    language: String(config.language || "english"),
    segment_mode: String(config.segment_mode || "exact_reference_lines"),
    duration_seconds: Number(durationSeconds || 0),
  };
}

export function timingSrtSeconds(value) {
  const match = String(value || "").trim().match(/^(\d+):(\d{2}):(\d{2})[,.](\d{1,3})$/);
  if (!match) return null;
  const millis = Number(String(match[4] || "0").padEnd(3, "0").slice(0, 3));
  return (Number(match[1]) * 3600) + (Number(match[2]) * 60) + Number(match[3]) + (millis / 1000);
}

export function formatTimingSrtTime(seconds) {
  const totalMs = Math.max(0, Math.round(Number(seconds || 0) * 1000));
  const ms = totalMs % 1000;
  const totalSeconds = Math.floor(totalMs / 1000);
  const sec = totalSeconds % 60;
  const totalMinutes = Math.floor(totalSeconds / 60);
  const min = totalMinutes % 60;
  const hours = Math.floor(totalMinutes / 60);
  return `${String(hours).padStart(2, "0")}:${String(min).padStart(2, "0")}:${String(sec).padStart(2, "0")},${String(ms).padStart(3, "0")}`;
}

// The same timing blocks the backend reads. Order is kept as written so validation can report
// decreasing or overlapping cues instead of quietly sorting them.
export function parseTimingSrtCues(text) {
  const blocks = String(text || "").replace(/\r\n?/g, "\n").trim().split(/\n{2,}/).filter((block) => block.trim());
  const cues = [];
  for (const block of blocks) {
    const lines = block.split("\n").map((line) => line.trim()).filter(Boolean);
    const timingIndex = lines.findIndex((line) => line.includes("-->"));
    if (timingIndex < 0) continue;
    const [left, right] = lines[timingIndex].split("-->");
    cues.push({
      index: cues.length + 1,
      start: timingSrtSeconds(left),
      end: timingSrtSeconds(right),
      text: lines.slice(timingIndex + 1).join(" ").trim(),
    });
  }
  return cues;
}

// Same rules as builder/timing_stems.py validate_cues: finite increasing times, no overlaps.
export function validateTimingCues(cues, duration = 0) {
  const problems = [];
  const warnings = [];
  if (!Array.isArray(cues) || !cues.length) return { ok: false, problems: ["The SRT has no timing cues."], warnings };
  let previousEnd = null;
  cues.forEach((cue, position) => {
    const label = `Line ${position + 1}`;
    const start = Number(cue?.start);
    const end = Number(cue?.end);
    if (!Number.isFinite(start) || !Number.isFinite(end)) {
      problems.push(`${label} has a missing or non-numeric time.`);
      return;
    }
    if (start < 0 || end < 0) {
      problems.push(`${label} starts before 0s.`);
      return;
    }
    if (end <= start + 0.001) {
      problems.push(`${label} ends at or before it starts (${start.toFixed(3)}s to ${end.toFixed(3)}s).`);
      return;
    }
    if (previousEnd !== null && start < previousEnd - 0.001) {
      problems.push(`${label} overlaps the previous line: starts at ${start.toFixed(3)}s, previous line ends at ${previousEnd.toFixed(3)}s.`);
    }
    if (previousEnd !== null && start < previousEnd) {
      warnings.push(`${label} starts ${Math.round(Math.abs(start - previousEnd) * 1000)}ms before the previous line ends.`);
    }
    const audioDuration = Number(duration);
    if (Number.isFinite(audioDuration) && audioDuration > 0 && end > audioDuration + 0.05) {
      warnings.push(`${label} ends after the stem audio (${end.toFixed(3)}s of ${audioDuration.toFixed(3)}s).`);
    }
    previousEnd = previousEnd === null ? end : Math.max(previousEnd, end);
  });
  return { ok: problems.length === 0, problems, warnings };
}

// ----------------------------------------------------------------------------------------------------------------------
// Timing lines: one editable row per saved SRT cue. The panel edits these lines in place instead of a
// whole-SRT textarea. Saving sends the complete list with the SRT revision the list was read from, so a
// generation/refinement that lands mid-edit can never be overwritten silently: the server refuses a
// stale revision and the panel reloads the newer lines.
// ----------------------------------------------------------------------------------------------------------------------

// Seconds shown in an editable line field. Values are rounded to milliseconds so a saved SRT keeps the
// same times it was read with. An unparsable field yields NaN, which validation reports instead of
// silently turning into 0.
export function timingStemLineTimeValue(value) {
  const raw = String(value ?? "").trim();
  if (!raw) return NaN;
  const number = Number(raw);
  return Number.isFinite(number) ? Math.round(number * 1000) / 1000 : NaN;
}

export function timingStemLineDraftFromSrt(srtText, srtHash = "") {
  const cues = parseTimingSrtCues(srtText);
  return {
    hash: String(srtHash || ""),
    dirty: false,
    // Monotonic count of edits made to this draft. A save remembers the version it sent, so edits made
    // while the request is in flight are never reported as saved or silently cleared.
    version: 0,
    // Set when a reload returned a different revision than this draft is based on and than the save that
    // was in flight stored. The edits are kept but must not be applied to that other revision.
    conflict: null,
    lines: cues.map((cue, position) => {
      const start = Number(cue.start);
      const end = Number(cue.end);
      return {
        index: position + 1,
        // Stable within the draft, so a client-side insertion/removal can renumber the list and still
        // prove which candidate/selection belonged to which cue. sourceIndex is the saved 1-based line
        // the draft line came from; a new unsaved line has none.
        draftId: `saved-${position + 1}`,
        sourceIndex: position + 1,
        isNew: false,
        start: Number.isFinite(start) ? Math.round(start * 1000) / 1000 : NaN,
        end: Number.isFinite(end) ? Math.round(end * 1000) / 1000 : NaN,
        text: String(cue.text || ""),
        startText: Number.isFinite(start) ? start.toFixed(3) : "",
        endText: Number.isFinite(end) ? end.toFixed(3) : "",
      };
    }),
  };
}

// A draft with at least one unsaved added line. Refinement, Accept, accepted-history Apply and the
// candidate store all address saved 1-based lines, so they must wait until the complete list is saved
// (or the new line is removed). The same sentence is used everywhere so the reason is unambiguous.
export function timingStemDraftHasNewLines(lines = []) {
  return (Array.isArray(lines) ? lines : []).some((line) => line?.isNew === true);
}

export function timingStemNewLineSaveReason(lines = []) {
  return timingStemDraftHasNewLines(lines) ? "Save SRT or remove the new line first." : "";
}

// List/detail status for one draft line. An unsaved new cue says so instead of "Not refined": it has no
// saved line and no candidate by design.
export function timingStemDraftLineStatus(line, entry) {
  if (line?.isNew === true) return { status: "new", text: "New — not saved" };
  return timingStemLineCandidateStatus(entry);
}

// Give every draft line its contiguous 1-based position while preserving the saved index it came from.
// A new line keeps no sourceIndex; a saved line that somehow lost one falls back to its position.
export function timingStemReindexDraftLines(lines = []) {
  return (Array.isArray(lines) ? lines : []).map((line, position) => {
    const source = Number(line?.sourceIndex);
    return {
      ...line,
      index: position + 1,
      draftId: String(line?.draftId || `line-${position + 1}`),
      sourceIndex: line?.isNew === true
        ? null
        : (Number.isInteger(source) && source >= 1 ? source : position + 1),
      isNew: line?.isNew === true,
    };
  });
}

// Insert an unsaved line into draft order and renumber every line. Existing cues keep their times and
// sourceIndex untouched; only their position in the list changes. The new line is inserted by start
// time so the list stays in SRT order.
export function timingStemInsertDraftLine(lines = [], { draftId, start, end, text = "" } = {}) {
  const list = Array.isArray(lines) ? lines.map((line) => ({ ...line })) : [];
  const cleanId = String(draftId || "").trim();
  if (!cleanId) throw new Error("The new line needs a draft id.");
  const from = timingStemLineTimeValue(start);
  const to = timingStemLineTimeValue(end);
  if (!Number.isFinite(from) || !Number.isFinite(to) || to <= from) {
    throw new Error("The new line needs a valid start and end time.");
  }
  const line = {
    index: 0,
    draftId: cleanId,
    sourceIndex: null,
    isNew: true,
    start: from,
    end: to,
    text: String(text ?? ""),
    startText: Number(from).toFixed(3),
    endText: Number(to).toFixed(3),
  };
  let position = list.findIndex((item) => Number(item?.start) > from);
  if (position < 0) position = list.length;
  list.splice(position, 0, line);
  const next = timingStemReindexDraftLines(list);
  return { lines: next, line: next[position] };
}

// Remove only a draft line this session added. Saved cues are never deleted here; the server owns the
// saved SRT and deletion of a saved cue is not part of this workflow.
export function timingStemRemoveDraftLine(lines = [], draftId = "") {
  const list = Array.isArray(lines) ? lines : [];
  const wanted = String(draftId || "").trim();
  const position = list.findIndex((line) => String(line?.draftId || "") === wanted);
  if (position < 0) return { ok: false, reason: "That new line is no longer in the draft.", lines: list };
  if (list[position]?.isNew !== true) {
    return {
      ok: false,
      reason: "Only an unsaved new line can be removed here. Saved cues are never deleted.",
      lines: list,
    };
  }
  const removed = list[position];
  const next = timingStemReindexDraftLines(list.filter((_, index) => index !== position));
  return { ok: true, lines: next, removed, position };
}

// Map every previous draft index to its new index by draftId. This is the one thing that makes a
// renumbering safe: lyric text and times can be edited (and duplicated) mid-draft, but a draftId never
// changes, so a candidate follows its cue rather than whatever text happens to sit at a line number.
// A removed line simply has no mapping.
export function timingStemDraftLineMap(previousLines = [], nextLines = []) {
  const nextByDraft = new Map();
  for (const line of Array.isArray(nextLines) ? nextLines : []) {
    if (line?.draftId) nextByDraft.set(String(line.draftId), line);
  }
  const mapping = {};
  for (const line of Array.isArray(previousLines) ? previousLines : []) {
    const index = Number(line?.index);
    if (!Number.isInteger(index) || index < 1) continue;
    const match = line?.draftId ? nextByDraft.get(String(line.draftId)) : null;
    if (match) mapping[String(index)] = Number(match.index);
  }
  return mapping;
}

// Apply a line-number map to a Set of selected lines. A removed line drops out of the selection.
export function timingStemRemapLineNumbers(numbers, mapping = {}) {
  const values = numbers && typeof numbers[Symbol.iterator] === "function" ? [...numbers] : [];
  const next = new Set();
  for (const value of values) {
    const mapped = mapping[String(Number(value))];
    if (mapped !== undefined) next.add(Number(mapped));
  }
  return next;
}

// Renumber the numeric `line` fields a candidate carries so the store still points at the same cue
// after a client-side insertion/removal. Crop paths, tokens and hashes are deliberately untouched.
export function timingStemRemapCandidateEntry(entry, mapping = {}) {
  if (!entry || typeof entry !== "object") return entry;
  const remap = (value) => {
    const wanted = Number(value);
    if (!Number.isFinite(wanted)) return value;
    const mapped = mapping[String(wanted)];
    return mapped === undefined ? value : Number(mapped);
  };
  const next = { ...entry };
  if (Number.isFinite(Number(entry.line))) next.line = remap(entry.line);
  if (entry.cue && typeof entry.cue === "object") {
    next.cue = { ...entry.cue };
    if (Number.isFinite(Number(entry.cue.line))) next.cue.line = remap(entry.cue.line);
  }
  if (entry.applied && typeof entry.applied === "object") {
    next.applied = { ...entry.applied };
    if (Number.isFinite(Number(entry.applied.line))) next.applied.line = remap(entry.applied.line);
  }
  const candidate = entry.candidate && typeof entry.candidate === "object" ? { ...entry.candidate } : null;
  if (candidate) {
    if (Number.isFinite(Number(candidate.line))) candidate.line = remap(candidate.line);
    if (candidate.cue && typeof candidate.cue === "object") {
      candidate.cue = { ...candidate.cue };
      if (Number.isFinite(Number(candidate.cue.line))) candidate.cue.line = remap(candidate.cue.line);
    }
    if (candidate.expected_cue && typeof candidate.expected_cue === "object") {
      candidate.expected_cue = { ...candidate.expected_cue };
      if (Number.isFinite(Number(candidate.expected_cue.line))) candidate.expected_cue.line = remap(candidate.expected_cue.line);
    }
    if (candidate.payload && typeof candidate.payload === "object") {
      candidate.payload = { ...candidate.payload };
      if (Number.isFinite(Number(candidate.payload.line))) candidate.payload.line = remap(candidate.payload.line);
      if (Array.isArray(candidate.payload.segments)) {
        candidate.payload.segments = candidate.payload.segments.map((segment) => {
          if (!segment || typeof segment !== "object" || !Number.isFinite(Number(segment.line))) return segment;
          return { ...segment, line: remap(segment.line) };
        });
      }
    }
    next.candidate = candidate;
  }
  return next;
}

// Remap one stem's candidate list. Accepted history, pending, held and failed entries all use the same
// numeric line keys, so they all follow their cue.
export function timingStemRemapCandidateStore(store, stemId, mapping = {}) {
  const key = String(stemId || "");
  const list = store && typeof store === "object" && Array.isArray(store[key]) ? store[key] : [];
  if (!list.length || !Object.keys(mapping).length) return store;
  const remapped = list
    .map((entry) => timingStemRemapCandidateEntry(entry, mapping))
    .sort((left, right) => Number(left?.line ?? left?.candidate?.line) - Number(right?.line ?? right?.candidate?.line));
  return { ...store, [key]: remapped };
}

// Remap the line-detail/open-line UI for one stem.
export function timingStemRemapLineUi(state, stemId, mapping = {}) {
  const before = timingStemLineUiStem(state, stemId);
  const mapped = mapping[String(Number(before.openLine))];
  return timingStemLineUiNext(state, stemId, { openLine: mapped === undefined ? 0 : mapped });
}

// Remap the candidate accordion open/log state, dropping records for a line that no longer exists.
export function timingStemRemapCandidateUi(state, stemId, mapping = {}) {
  const before = timingStemCandidateUiStem(state, stemId);
  const candidates = {};
  for (const [line, record] of Object.entries(before.candidates)) {
    const mapped = mapping[String(Number(line))];
    if (mapped === undefined) continue;
    candidates[mapped] = record;
  }
  const openLine = mapping[String(Number(before.openLine))];
  return timingStemCandidateUiNext(state, stemId, {
    openLine: openLine === undefined ? 0 : openLine,
    candidates,
  });
}

export function timingStemLineDraftProblems(lines = []) {
  const list = Array.isArray(lines) ? lines : [];
  if (!list.length) return ["There are no saved timing lines to save."];
  const problems = [];
  // Requiring index === position + 1 also covers gaps, duplicates and out-of-order lists.
  list.forEach((line, position) => {
    const index = Number(line?.index);
    if (!Number.isInteger(index) || index !== position + 1) {
      problems.push(`Line ${position + 1} is missing its line number or is out of order.`);
      return;
    }
    const start = Number(line?.start);
    const end = Number(line?.end);
    if (!Number.isFinite(start) || !Number.isFinite(end)) {
      problems.push(`Line ${index} needs a numeric start and end time.`);
      return;
    }
    if (start < 0) problems.push(`Line ${index} starts before 0s.`);
    if (end <= start) problems.push(`Line ${index} must end after it starts.`);
    if (!String(line?.text ?? "").trim()) problems.push(`Line ${index} needs lyric text.`);
  });
  return problems;
}

export function timingStemSaveLinesPayload({ stemId, expectedSrtHash, lines } = {}) {
  const problems = timingStemLineDraftProblems(lines);
  if (problems.length) throw new Error(problems[0]);
  return {
    stem_id: String(stemId || ""),
    expected_srt_hash: String(expectedSrtHash || ""),
    lines: lines.map((line) => {
      const source = Number(line.sourceIndex);
      return {
        index: Number(line.index),
        // The save_lines contract: an existing line names the saved 1-based index it came from, a new
        // unsaved line sends null. A legacy same-count request without this field still works server-side.
        source_index: line.isNew === true
          ? null
          : (Number.isInteger(source) && source >= 1 ? source : Number(line.index)),
        start: Math.round(Number(line.start) * 1000) / 1000,
        end: Math.round(Number(line.end) * 1000) / 1000,
        text: String(line.text ?? "").trim(),
      };
    }),
  };
}

// Selected line numbers for a batch refinement. Out-of-range selections are dropped rather than sent,
// and the result is unique and ascending so the batch runs in SRT order.
export function timingStemSelectedLineNumbers(selection, lineCount = 0) {
  const values = selection && typeof selection[Symbol.iterator] === "function" ? [...selection] : [];
  const limit = Number(lineCount);
  const bounded = Number.isFinite(limit) && limit > 0;
  const numbers = values
    .map((value) => Number(value))
    .filter((value) => Number.isInteger(value) && value >= 1 && (!bounded || value <= limit));
  return [...new Set(numbers)].sort((left, right) => left - right);
}

// The collapsed line title reports the candidate state in plain terms; a line with no candidate is
// still listed (the list always contains every saved cue), it just says it was never refined.
export function timingStemLineCandidateStatus(entry) {
  if (!entry || typeof entry !== "object") return { status: "none", text: "Not refined" };
  if (entry.ok === false) return { status: "failed", text: "Failed" };
  if (entry.accepted === true) return { status: "accepted", text: "Accepted" };
  const held = entry.held === true || entry.candidate?.auto_acceptable === false;
  if (held) return { status: "held", text: "Held for review" };
  return { status: "pending", text: "Pending" };
}

// Presentation-only state for the line accordions: at most one line expanded per stem. Kept as pure
// helpers so a routine render rebuilds the list from state instead of losing which line was open, and
// so the reset rules are testable without a DOM. Nothing here touches the server or a candidate.
export function timingStemLineUiState() {
  return { stems: {} };
}

function timingStemLineUiStem(state, stemId) {
  const key = String(stemId || "");
  const stems = state && typeof state === "object" && state.stems && typeof state.stems === "object" ? state.stems : {};
  const stem = stems[key];
  return {
    openLine: stem && typeof stem === "object" ? Number(stem.openLine) || 0 : 0,
  };
}

function timingStemLineUiNext(state, stemId, stem) {
  const stems = state && typeof state === "object" && state.stems && typeof state.stems === "object" ? state.stems : {};
  return { stems: { ...stems, [String(stemId || "")]: { openLine: Number(stem.openLine) || 0 } } };
}

// Keep the open line only while it is still a saved line of this stem: an edit never removes a line,
// but a generation can return fewer or more cues.
export function timingStemLineUiSync(state, stemId, lineCount = 0) {
  const before = timingStemLineUiStem(state, stemId);
  const limit = Number(lineCount);
  const openLine = Number(before.openLine) || 0;
  const valid = openLine > 0 && (!Number.isFinite(limit) || limit <= 0 || openLine <= limit);
  return timingStemLineUiNext(state, stemId, { openLine: valid ? openLine : 0 });
}

export function timingStemLineUiOpen(state, stemId, line) {
  const wanted = Number(line);
  if (!Number.isFinite(wanted) || wanted <= 0) return state;
  return timingStemLineUiNext(state, stemId, { openLine: wanted });
}

// Close only when the line passed is the open one, so a sibling accordion closing itself never clears
// the line the person just opened.
export function timingStemLineUiClose(state, stemId, line) {
  const before = timingStemLineUiStem(state, stemId);
  if (!before.openLine) return state;
  if (line !== undefined && line !== null && Number(line) !== before.openLine) return state;
  return timingStemLineUiNext(state, stemId, { openLine: 0 });
}

export function timingStemLineUiIsOpen(state, stemId, line) {
  return Number(timingStemLineUiStem(state, stemId).openLine) === Number(line);
}

// Export is a client-side download of the current saved SRT. It never applies scenes, renders or writes
// anything: the text comes from the loaded stem state, not from unsaved line edits.
export function timingStemSrtFileName(stem = {}) {
  const raw = String(stem?.label || stem?.id || "timing").trim().toLowerCase();
  const slug = raw.replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "") || "timing";
  return `${slug}-timing.srt`;
}

export function timingSrtExportPlan(stem = {}) {
  return {
    text: String(stem?.timing?.srt_text || ""),
    fileName: timingStemSrtFileName(stem),
  };
}

export function timingStemsWithTiming(stems = []) {
  return (Array.isArray(stems) ? stems : []).filter((stem) => stem && stem.timing && stem.timing.srt_exists !== false);
}

// A timing is only usable for approval while it belongs to the stem's current audio file.
export function timingStemNeedsRegeneration(stem) {
  const timing = stem?.timing;
  if (!timing || timing.stale) return true;
  const stemHash = String(stem?.source_hash || "");
  const timingHash = String(timing.source_hash || "");
  return Boolean(stemHash && timingHash && stemHash !== timingHash);
}

export function timingStemsApprovable(stems = []) {
  return timingStemsWithTiming(stems).filter((stem) => !timingStemNeedsRegeneration(stem));
}

export function timingCueCount(stem) {
  return Math.max(0, Number(stem?.timing?.cue_count || 0));
}

// Per-line source map for approval. Only overrides that differ from the default are returned, and every
// chosen stem must have the same number of timed lines as the default (same reference lyrics).
export function resolveLineSourceOverrides(stems = [], defaultStemId = "", overrides = {}, cueCount = 0) {
  const available = timingStemsApprovable(stems);
  const defaultStem = available.find((stem) => String(stem.id) === String(defaultStemId));
  if (!defaultStem) throw new Error("Choose the timing stem that should supply most lines.");
  const expected = Number(cueCount || timingCueCount(defaultStem));
  if (expected <= 0) throw new Error("The chosen timing stem has no timed lines.");
  const resolved = {};
  for (const [key, value] of Object.entries(overrides || {})) {
    const index = Number(key);
    const stemId = String(value || "").trim();
    if (!Number.isInteger(index) || index < 0 || index >= expected) {
      throw new Error(`Line ${key} is outside the approved timing (1 to ${expected}).`);
    }
    if (!stemId || stemId === String(defaultStemId)) continue;
    const stem = available.find((item) => String(item.id) === stemId);
    if (!stem) throw new Error(`Timing stem not found for line ${index + 1}.`);
    if (timingCueCount(stem) !== expected) {
      throw new Error(
        `"${stem.label || stem.id}" has ${timingCueCount(stem)} timed line(s), but the default stem has ${expected}. `
        + "Use stems generated with the same reference lyrics."
      );
    }
    resolved[index] = stemId;
  }
  return resolved;
}

// State label shown beside a stem. Timing is always estimated; approval only means the person checked it.
export function timingStemBadge(stem) {
  const status = String(stem?.review_status || "no_timing");
  if (status === "error") return { text: "Generation error", tone: "error", estimated: true };
  if (timingStemNeedsRegeneration(stem)) {
    if (!stem?.timing) return { text: "No timing yet", tone: "none", estimated: true };
    return { text: "Generate timing again (stale, estimated timing)", tone: "error", estimated: true };
  }
  if (status === "approved") return { text: "Approved (estimated timing)", tone: "approved", estimated: true };
  if (status === "needs_review") return { text: "Needs review (estimated timing)", tone: "review", estimated: true };
  return { text: "Estimated timing", tone: "review", estimated: true };
}

// What the Builder stores in the session: durable stem metadata, no full SRT text (the SRT lives on disk).
export function timingStemsSessionSnapshot(data) {
  const stems = (Array.isArray(data?.stems) ? data.stems : []).map((stem) => {
    const timing = stem?.timing ? { ...stem.timing } : null;
    if (timing) {
      delete timing.srt_text;
      if (Array.isArray(timing.dropped_segments)) timing.dropped_segments = timing.dropped_segments.slice(0, 10);
    }
    return {
      id: stem.id, label: stem.label, role: stem.role, file_path: stem.file_path,
      source_hash: stem.source_hash, duration_seconds: stem.duration_seconds, sample_rate: stem.sample_rate,
      review_status: stem.review_status, last_error: stem.last_error || "", estimated: true, timing,
    };
  });
  const approval = data?.approval
    ? { status: data.approval.status, default_stem_id: data.approval.default_stem_id, line_sources: data.approval.line_sources, cue_count: data.approval.cue_count, srt_path: data.approval.srt_path, conflicts: data.approval.conflicts, stale: Boolean(data.approval.stale), stale_reason: data.approval.stale_reason || "", estimated: true }
    : null;
  return { updated: data?.updated || null, stems, approval };
}

// Turn an apply result into the Builder state change. `create` goes through the same normalization as
// the Load SRT button; `realign` keeps every existing scene object and only takes its new boundaries.
export function buildAppliedState(result, { normalizeSegments, ensureRuntimeFields, currentSegments } = {}) {
  if (!result || !result.applied || !Array.isArray(result.segments)) {
    throw new Error("The apply request did not return timing scenes.");
  }
  const normalize = typeof normalizeSegments === "function" ? normalizeSegments : (segments) => segments;
  const ensure = typeof ensureRuntimeFields === "function" ? ensureRuntimeFields : (segment) => segment;
  const segments = result.mode === "realign"
    ? result.segments.map((segment) => ensure(segment && typeof segment === "object" ? { ...segment } : segment))
    : normalize(result.segments);
  if (!segments.length) throw new Error("The approved timing produced no scenes.");
  return {
    segments,
    timingFrozen: result.timing_frozen !== false,
    srtMode: true,
    srtPath: String(result.srt_path || ""),
    previousSegmentCount: Array.isArray(currentSegments) ? currentSegments.length : 0,
    sceneCount: Number(result.scene_count || segments.length),
    overlaysCleared: Boolean(result.overlays_cleared),
    invalidatedVideoIds: Array.isArray(result.invalidated_video_scene_ids) ? result.invalidated_video_scene_ids : [],
  };
}

// The save boundary for Apply: state change, session commit, SRT write, derived notes, latents, in that
// order. Any earlier failure restores the snapshot, and nothing derived runs without a saved session.
export async function applyTimingWithSaveBoundary({
  applyState, restoreState, saveSession, commitSrt, rollbackSession, onCommitted, runDerived, invalidateLatents,
  expectedSceneCount = null,
} = {}) {
  const appliedInfo = await applyState();
  const restore = async () => { if (typeof restoreState === "function") await restoreState(); };
  const message = (error) => String(error?.message || error);
  let saved;
  try {
    saved = await saveSession();
  } catch (error) {
    await restore();
    throw new Error(`The timeline was not applied because the project session could not be saved. ${message(error)}`);
  }
  if (!saved) {
    await restore();
    throw new Error("The timeline was not applied because the project session was not saved.");
  }
  if (saved.stale) {
    await restore();
    throw new Error("The timeline was not applied because the project was modified elsewhere. Reload the project, then apply again.");
  }
  const rollback = async () => {
    if (typeof rollbackSession !== "function") return "";
    try {
      return String((await rollbackSession()) || "");
    } catch (error) {
      return message(error);
    }
  };
  let committed;
  try {
    committed = await commitSrt();
  } catch (error) {
    await restore();
    const rollbackError = await rollback();
    throw new Error(
      "The project session was saved but its SRT could not be written; the previous timeline was restored. "
      + message(error)
      + (rollbackError ? ` The rollback save also failed: ${rollbackError}` : ""),
    );
  }
  const expected = Number(expectedSceneCount ?? appliedInfo?.sceneCount ?? NaN);
  if (Number.isFinite(expected) && Number(committed?.scene_count) !== expected) {
    await restore();
    const rollbackError = await rollback();
    throw new Error(
      "The saved SRT did not match the applied timeline, so the previous timeline was restored."
      + (rollbackError ? ` The rollback save also failed: ${rollbackError}` : ""),
    );
  }
  if (typeof onCommitted === "function") await onCommitted(committed);
  try {
    if (typeof runDerived === "function") await runDerived(committed);
  } catch (error) {
    throw new Error(
      "The timing was applied and saved, but the derived notes could not be updated. Reload the project before editing. "
      + message(error),
    );
  }
  if (typeof invalidateLatents === "function") await invalidateLatents(committed);
  return committed;
}

// Realign keeps the overlay track exactly as it is; create replaces the base timeline, so its overlays go.
export function timingStemsNextOverlays(result, overlaySegments = []) {
  const current = Array.isArray(overlaySegments) ? overlaySegments : [];
  return result?.mode === "realign" ? current : [];
}

// The lines the Apply preview shows. Kept here so the disclosure is testable without a DOM.
export function timingStemsApplyNotice(preview = {}) {
  const lines = [];
  const count = Number(preview.cue_count || 0);
  lines.push(`${count} approved cue(s).`);
  if (preview.mode === "create") {
    lines.push(`Creates ${count} new scene(s) through the normal SRT import and replaces the current base timeline.`);
    if (preview.would_replace_existing_scenes) lines.push(`${preview.existing_scene_count} current scene(s) will be replaced.`);
    if (preview.overlay_count) lines.push(`Clears ${preview.overlay_count} overlay clip(s); they are not kept.`);
    lines.push("The main audio is never replaced.");
  } else {
    lines.push(`${Number(preview.changes?.length || 0)} existing scene(s) move onto the approved cues; prompts, references and media stay in place.`);
    lines.push("Overlay clips stay in place.");
    if (preview.invalidated_video_count) {
      lines.push(
        `${preview.invalidated_video_count} rendered scene(s) will be marked for rerender because their boundaries move. `
        + "Their videos and history are kept, but they stop being export-ready and are not stitched with the old timing.",
      );
    }
    if (preview.invalidated_draft_count) {
      lines.push(
        `${preview.invalidated_draft_count} saved MiniMax pass-1 draft(s) are cleared because they belong to the old timing. `
        + "Their draft videos stay in history; render a new draft before finalizing.",
      );
    }
    if (preview.custom_audio_note) lines.push(preview.custom_audio_note);
    lines.push("The main audio is never replaced.");
  }
  if (preview.conflicts?.length) lines.push(`${preview.conflicts.length} cue boundar(ies) cut through a timed word.`);
  return lines;
}

function timingStemRowText(stem) {
  const badge = timingStemBadge(stem);
  const duration = Number(stem?.duration_seconds);
  const parts = [stem?.label || stem?.id, badge.text];
  if (Number.isFinite(duration) && duration > 0) parts.push(`${duration.toFixed(2)}s`);
  if (stem?.timing?.cue_count) parts.push(`${stem.timing.cue_count} timed lines`);
  if (stem?.timing?.model_name) parts.push(stem.timing.model_name);
  return parts.join(" | ");
}

export function openTimingStemsPanel(options = {}) {
  const projectFolder = String(options.projectFolder?.() || "").trim();
  if (!projectFolder) {
    toast("Open or save a project first so timing stems can be stored in it.", true);
    return null;
  }
  const getReferenceLyrics = options.getReferenceLyrics || (() => "");
  const getSegments = options.getSegments || (() => []);
  const getDuration = options.getDuration || (() => 0);
  const getAudioPath = options.getAudioPath || (() => "");
  const getOverlaySegments = options.getOverlaySegments || (() => []);
  const applyTiming = options.applyTiming || (async () => {});
  const onStateChange = options.onStateChange || (() => {});
  // The options the panel persists are the ones the last panel left, merged with the defaults so an
  // older saved object (or none at all) still opens on valid values.
  const savedSettings = normalizeTimingStemSettings(options.settings);
  const onSettingsChange = typeof options.onSettingsChange === "function" ? options.onSettingsChange : null;

  const view = {
    data: null,
    lyrics: String(getReferenceLyrics() || ""),
    modelName: String(savedSettings.modelName || options.defaultModel || TIMING_STEM_MODEL),
    // One editable draft per stem, read from the saved SRT and carrying the revision hash it came from.
    // Saving sends the complete list against that hash; a newer generation/refinement is never
    // overwritten by stale text or times.
    lineDrafts: {},
    // Which saved lines are selected for a batch refinement (a Set of 1-based line numbers per stem).
    lineSelection: {},
    // Which saved line's accordion is expanded (at most one per stem).
    lineUi: timingStemLineUiState(),
    // One full-song visual editor per stem (keyed by stem id + source hash). It survives routine
    // re-renders by being detached and re-appended, so zoom, playback and cached peaks are not lost;
    // it is destroyed when the stem changes, disappears or the panel closes.
    visualEditors: {},
    // Cached full-song peaks per stem + source hash + point count, shared with the editors so a
    // re-created editor never decodes the whole song again.
    visualPeaks: new Map(),
    // Per-stem callbacks that update draft-dependent controls in place after an edit (no re-render).
    lineDraftRefreshers: {},
    // Saves that finished while their draft was edited again, keyed by stem: the newer edits are rebased
    // onto the saved revision during the reload instead of being marked clean or discarded.
    linePendingRebases: {},
    // Set by the "Timing lines" button so the next render scrolls to that stem's unified list.
    focusLinesStemId: "",
    // A selection change reveals its highlighted row once, after the replacement list is connected.
    // Routine renders do not touch the user's scroll position.
    lineScrollRequest: null,
    status: "",
    preview: null,
    lineOverrides: {},
    defaultStemId: "",
    applyConfirm: false,
    acknowledgeConflicts: false,
    acknowledgeOverlays: false,
    acknowledgeInvalidatedVideos: false,
    adjustGaps: savedSettings.adjustGaps,
    gapDurationThreshold: savedSettings.gapDurationThreshold,
    gapOneSection: savedSettings.gapOneSection,
    refinePadding: savedSettings.refinePadding,
    refineAdjustGaps: savedSettings.refineAdjustGaps,
    refineResults: {},
    // One exclusive operation per stem (generate / collect / refine / accept) plus project-wide clear.
    operations: timingStemOperationGuard(),
    clearConfirm: false,
    refineEngine: savedSettings.refineEngine,
    autoAcceptWhisperx: savedSettings.autoAcceptWhisperx,
    autoRefineAfterGeneration: savedSettings.autoRefineAfterGeneration,
    vadGuidedWhisperx: savedSettings.vadGuidedWhisperx,
    whisperxCandidates: timingStemCandidateStore(),
    // Which candidate accordion is expanded and which alignment logs are open. Panel-local and
    // deliberately not part of the saved session.
    candidateUi: timingStemCandidateUiState(),
    audioReview: null,
    audioReviewController: null,
  };
  // Panel-local draft line ids. Saved lines are "saved-N" from their SRT position; every added line gets
  // a fresh id, so a later renumbering can prove which candidate/selection belonged to which line.
  let draftIdSeq = 0;
  const nextDraftId = () => {
    draftIdSeq += 1;
    return `new-${draftIdSeq}`;
  };
  // Set by Add/Remove line so the render that rebuilds the detail panel can focus the right control:
  // the new line's lyric field after an add, or the selected row after a removal.
  let pendingLyricFocus = null;
  let pendingLineRowFocus = null;

  // The complete object a setting change sends back. Any extra key the saved object carried rides along
  // so a save never drops a setting this build does not know about.
  const carriedSettings = { ...savedSettings };
  function timingSettingsSnapshot() {
    return {
      ...carriedSettings,
      refineEngine: view.refineEngine,
      refinePadding: view.refinePadding,
      modelName: view.modelName,
      autoRefineAfterGeneration: view.autoRefineAfterGeneration,
      autoAcceptWhisperx: view.autoAcceptWhisperx,
      vadGuidedWhisperx: view.vadGuidedWhisperx,
      adjustGaps: view.adjustGaps,
      gapDurationThreshold: view.gapDurationThreshold,
      gapOneSection: view.gapOneSection,
      refineAdjustGaps: view.refineAdjustGaps,
      // The Transcribe Lyrics modal owns this shared object; read the live session value so a panel
      // open before that edit cannot write an older min/target/variance back.
      sceneLengthSettings: normalizeTimingStemSceneLengthSettings(
        options.settings?.sceneLengthSettings ?? carriedSettings.sceneLengthSettings,
      ),
    };
  }
  let lastSettingsSignature = JSON.stringify(timingSettingsSnapshot());
  let settingsSaveChain = Promise.resolve();
  // Send the current options to the caller, which writes them to the Builder session. Saves are chained
  // so two quick toggles cannot race, and an unchanged object is not saved again. A failed save is
  // reported as a warning: the panel never pretends the choice will survive a reload when it will not.
  function persistTimingSettings() {
    if (!onSettingsChange) return Promise.resolve(true);
    const snapshot = timingSettingsSnapshot();
    const signature = JSON.stringify(snapshot);
    if (signature === lastSettingsSignature) return settingsSaveChain;
    lastSettingsSignature = signature;
    const report = (message) => {
      if (lastSettingsSignature === signature) lastSettingsSignature = "";
      if (message) toast(String(message), true);
    };
    settingsSaveChain = settingsSaveChain.catch(() => {}).then(async () => {
      try {
        const result = await onSettingsChange(snapshot);
        if (result && result.ok === false) {
          report(result.message);
          return false;
        }
        return true;
      } catch (error) {
        report(`These timing settings could not be saved with the project, so they will reset when the panel is reopened: ${String(error?.message || error)}`);
        return false;
      }
    });
    return settingsSaveChain;
  }

  // The overlay is a real modal dialog: labelled, modal, initial focus inside, Tab contained, Escape
  // closes, and the page behind it is inert while the browser supports it. The element that opened the
  // panel (usually the toolbar button) gets focus back on close. Closing still runs the audio-review
  // cleanup before the DOM disappears.
  const panelId = `vrgdg-timing-stems-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`;
  const focusReturn = typeof document !== "undefined" && document.activeElement && document.activeElement !== document.body
    ? document.activeElement
    : null;
  let closed = false;
  const inertedBackground = [];

  const backdrop = document.createElement("div");
  backdrop.setAttribute("data-slot", "timing-stems-dialog");
  backdrop.setAttribute("role", "presentation");
  backdrop.style.cssText = "position:fixed;inset:0;z-index:100040;background:rgba(0,0,0,.62);display:flex;align-items:center;justify-content:center;padding:18px;box-sizing:border-box;";
  const box = document.createElement("div");
  box.setAttribute("role", "dialog");
  box.setAttribute("aria-modal", "true");
  box.setAttribute("aria-labelledby", `${panelId}-title`);
  box.tabIndex = -1;
  box.style.cssText = "width:min(1080px,calc(100vw - 36px));max-height:calc(100vh - 36px);display:flex;flex-direction:column;border:1px solid #155e75;border-radius:10px;background:#0f172a;color:#f8fafc;box-shadow:0 24px 80px rgba(0,0,0,.6);overflow:hidden;";
  const header = document.createElement("div");
  header.style.cssText = "display:flex;align-items:center;justify-content:space-between;gap:12px;padding:14px 16px;border-bottom:1px solid #155e75;background:#083f4f;";
  const heading = document.createElement("div");
  heading.id = `${panelId}-title`;
  heading.textContent = "Vocal Timing Stems";
  heading.style.cssText = "font-size:16px;font-weight:900;color:#cffafe;";
  const close = makeButton("Close");
  close.onclick = () => requestPanelClose();
  header.append(heading, close);
  const body = document.createElement("div");
  body.style.cssText = "padding:14px 16px;display:flex;flex-direction:column;gap:12px;overflow:auto;";
  const status = document.createElement("div");
  status.style.cssText = "min-height:18px;color:#a5f3fc;font-size:12px;white-space:pre-wrap;";
  box.append(header, body, status);
  backdrop.append(box);
  document.body.append(backdrop);

  // Inert the page behind the dialog where the browser supports it. The stored list is restored on
  // close; an unsupported property is simply skipped.
  if (document.body && document.body.children) {
    for (const child of Array.from(document.body.children)) {
      if (!child || child === backdrop) continue;
      if (typeof child === "object" && "inert" in child) {
        try {
          inertedBackground.push({ element: child, inert: Boolean(child.inert) });
          child.inert = true;
        } catch {
          // A read-only or exotic node: leave it alone.
        }
      }
    }
  }

  function restoreBackgroundInert() {
    inertedBackground.splice(0).forEach((record) => {
      try {
        record.element.inert = record.inert;
      } catch {
        // Nothing to restore for this node.
      }
    });
  }

  // Focusable descendants of the dialog in document order, used for Tab containment. Only elements a
  // keyboard user can actually reach count: disabled controls, inline display:none subtrees, hidden
  // inputs and descendants of a closed <details> (except that details' own summary) are excluded.
  function panelFocusables() {
    const focusableTags = new Set(["button", "input", "select", "textarea", "a", "summary"]);
    // Real DOM elements expose parentElement/parentNode, not a `.parent` field.
    const parentOf = (node) => node.parentElement || node.parentNode || null;
    const visible = (element) => {
      for (let node = element; node && node !== box; node = parentOf(node)) {
        if (node.style && node.style.display === "none") return false;
        if (node.hidden === true) return false;
        if (node.getAttribute && node.getAttribute("aria-hidden") === "true") return false;
      }
      return true;
    };
    const summaryOf = (details) => {
      const children = details.children ? Array.from(details.children) : [];
      const direct = children.find((child) => String(child.tagName || "").toLowerCase() === "summary");
      if (direct) return direct;
      return typeof details.querySelector === "function" ? details.querySelector("summary") : null;
    };
    const inside = (element, ancestor) => {
      for (let node = parentOf(element); node; node = parentOf(node)) {
        if (node === ancestor) return true;
        if (node === box) return false;
      }
      return false;
    };
    const reachableInDetails = (element) => {
      for (let node = parentOf(element); node && node !== box; node = parentOf(node)) {
        if (String(node.tagName || "").toLowerCase() !== "details" || node.open) continue;
        // A closed details keeps only its own summary reachable: the summary itself and any control
        // inside it (for example a line-selection checkbox) stay keyboard focusable.
        const summary = summaryOf(node);
        if (!summary) return false;
        if (element !== summary && !inside(element, summary)) return false;
      }
      return true;
    };
    const focusable = (element) => {
      if (!element || typeof element !== "object") return false;
      const tag = String(element.tagName || "").toLowerCase();
      if (!focusableTags.has(tag)) return false;
      if (element.disabled === true) return false;
      if (tag === "input" && String(element.type || "").toLowerCase() === "hidden") return false;
      if (tag === "a" && !element.href) return false;
      if (String(element.getAttribute?.("tabindex") ?? "") === "-1") return false;
      if (!visible(element) || !reachableInDetails(element)) return false;
      return true;
    };
    const found = [];
    const walk = (element) => {
      for (const child of element.children || []) {
        if (focusable(child)) found.push(child);
        walk(child);
      }
    };
    walk(box);
    return found;
  }

  backdrop.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
      // The inline audio review handles its own Escape first and stops propagation there.
      event.preventDefault?.();
      event.stopPropagation?.();
      requestPanelClose();
      return;
    }
    if (event.key !== "Tab") return;
    const focusables = panelFocusables();
    if (!focusables.length) return;
    const index = focusables.indexOf(document.activeElement);
    if (event.shiftKey) {
      if (index <= 0) {
        event.preventDefault?.();
        focusables[focusables.length - 1].focus();
      }
      return;
    }
    if (index === -1 || index === focusables.length - 1) {
      event.preventDefault?.();
      focusables[0].focus();
    }
  });
  backdrop.addEventListener("pointerdown", (event) => {
    if (event.target === backdrop) requestPanelClose();
  });
  // Initial focus inside the dialog. It starts on Close so an immediate Escape/Enter is predictable.
  try {
    close.focus();
  } catch {
    // A detached focus target is not fatal.
  }

  // A user close (Close button, backdrop click, Escape) is refused while any operation is active for
  // this panel. Closing would discard the panel but leave the write running; a reopened panel would
  // bypass the per-stem guard and could start a competing generate/accept/clear.
  function panelCloseBlockedReason() {
    if (!timingStemOperationBusy(view.operations)) return "";
    if (view.operations.clear) {
      return "Timing Stems is being cleared. Wait for it to finish before closing this panel.";
    }
    const stems = view.operations.stems && typeof view.operations.stems === "object" ? view.operations.stems : {};
    const busy = stems[Object.keys(stems)[0]];
    return `${timingStemOperationReason(busy)} Closing now would let a reopened panel start another operation while this one is still writing.`;
  }

  function requestPanelClose() {
    const reason = panelCloseBlockedReason();
    if (reason) {
      toast(reason, true);
      return false;
    }
    closeTimingStemsPanel();
    return true;
  }

  // Closing the modal is also a lifecycle boundary: the inline audio review must stop its audio,
  // animation frames, timers and listeners before its DOM disappears. Accordion/log state is not
  // persisted past the panel, so a reopened panel starts with every candidate collapsed.
  function closeTimingStemsPanel() {
    if (closed) return;
    closed = true;
    closeAudioReview();
    destroyVisualEditors();
    view.candidateUi = timingStemCandidateUiState();
    view.lineUi = timingStemLineUiState();
    view.lineDraftRefreshers = {};
    view.linePendingRebases = {};
    // Abandoned candidate crops are left on disk: several panels/tabs can review the same project, so a
    // panel-local close cannot prove a crop is unreferenced. The server backup/clear path owns cleanup.
    restoreBackgroundInert();
    backdrop.remove();
    if (focusReturn && focusReturn.isConnected !== false && typeof focusReturn.focus === "function") {
      try {
        focusReturn.focus();
      } catch {
        // The opener is gone; nothing to restore.
      }
    }
  }

  function closeAudioReview() {
    view.audioReview = null;
    destroyAudioReviewController();
  }

  function destroyAudioReviewController() {
    const controller = view.audioReviewController;
    view.audioReviewController = null;
    if (controller && typeof controller.destroy === "function") controller.destroy();
  }

  function stemOperation(stemId) {
    return timingStemOperationFor(view.operations, stemId);
  }

  function stemOperationBlocked(stemId) {
    return Boolean(stemOperation(stemId)) || view.operations.clear;
  }

  function stemOperationBlockedTitle(stemId) {
    if (view.operations.clear) return "Wait for Timing Stems to finish clearing.";
    return timingStemOperationReason(stemOperation(stemId)) || "Wait for the running timing operation to finish.";
  }

  function beginStemOperation(stemId, kind, { line = 0, notify = true } = {}) {
    const begun = timingStemBeginOperation(view.operations, stemId, kind, { line });
    if (!begun.ok) {
      if (notify) toast(begun.reason, true);
      return false;
    }
    view.operations = begun.state;
    return true;
  }

  function endStemOperation(stemId) {
    view.operations = timingStemEndOperation(view.operations, stemId);
  }

  // Best-effort delete of one candidate's prepared crop. Accepted history is a review record and is
  // only deletable when the caller can prove it is no longer displayed (Dismiss); a failure is returned
  // so the caller can report it without claiming removal.
  function cropDeleteRequest(stemId, entry, { allowAccepted = false } = {}) {
    if (!entry || !entry.candidate) return null;
    if (entry.accepted === true && !allowAccepted) return null;
    return timingStemCropDeleteRequest({
      projectFolder,
      stemId,
      line: entry.line ?? entry.candidate.line,
      candidate: entry.candidate,
    });
  }

  async function deleteCandidateCrop(stemId, entry, { allowAccepted = false } = {}) {
    const request = cropDeleteRequest(stemId, entry, { allowAccepted });
    if (!request) return { attempted: false, deleted: false, line: Number(entry?.line ?? 0), error: "" };
    try {
      const response = await postJson(TIMING_STEM_CROP_DELETE_ROUTE, request, 30000);
      if (response && response.deleted === true) {
        return { attempted: true, deleted: true, line: request.line, error: "" };
      }
      return {
        attempted: true,
        deleted: false,
        line: request.line,
        error: String(response?.error || "The server did not confirm the crop was deleted."),
      };
    } catch (error) {
      return { attempted: true, deleted: false, line: request.line, error: String(error?.message || error) };
    }
  }

  async function deleteCandidateCrops(stemId, entries, { allowAccepted = false } = {}) {
    const list = (Array.isArray(entries) ? entries : [])
      .filter((entry) => Boolean(cropDeleteRequest(stemId, entry, { allowAccepted })));
    const outcomes = await Promise.all(list.map((entry) => deleteCandidateCrop(stemId, entry, { allowAccepted })));
    return {
      deleted: outcomes.filter((outcome) => outcome.deleted),
      failures: outcomes.filter((outcome) => outcome.attempted && !outcome.deleted),
    };
  }

  function cropCleanupMessage(result) {
    if (!result || !result.failures.length) return "";
    return `The prepared crop file(s) for line(s) ${result.failures.map((failure) => failure.line).join(", ")} could not be removed: `
      + `${result.failures.map((failure) => failure.error).join("; ")}. The timing and every other file are unchanged.`;
  }

  function audioReviewEntry(stemId, line) {
    return timingStemCandidatesFor(view.whisperxCandidates, stemId)
      .find((item) => item?.ok && item.candidate && Number(item.line) === Number(line)) || null;
  }

  function openAudioReview(stem, entry) {
    const candidate = entry?.candidate;
    if (!candidate) return;
    if (stemOperationBlocked(stem.id)) {
      // A generation/collection/accept is about to replace or rewrite this entry; opening a review
      // would race it.
      toast(`${stemOperationBlockedTitle(stem.id)} An audio review cannot open until it finishes.`, true);
      return;
    }
    // A review can Accept or Apply edited timing, which writes the saved SRT. While an unsaved added
    // line is in the draft those writes would renumber the draft under the person, so the review waits
    // for Save SRT or removal of the new line.
    const draft = view.lineDrafts[String(stem.id)];
    if (draft && timingStemDraftHasNewLines(draft.lines)) {
      toast(`${timingStemNewLineSaveReason(draft.lines)} An audio review cannot open until then.`, true);
      return;
    }
    const line = Number(entry?.line ?? candidate.line);
    if (view.audioReview
      && String(view.audioReview.stemId) === String(stem.id)
      && Number(view.audioReview.line) === line) {
      return;
    }
    // One candidate at a time: the old controller is destroyed before the new one is built.
    closeAudioReview();
    if (!entry.audioReviewOriginal) entry.audioReviewOriginal = timingReviewCandidateSnapshot(candidate);
    view.audioReview = { stemId: String(stem.id), line };
    render();
  }

  function section(title, children) {
    const wrap = document.createElement("div");
    wrap.style.cssText = "border:1px solid #334155;border-radius:8px;background:#111827;padding:10px 12px;display:flex;flex-direction:column;gap:8px;";
    const label = document.createElement("div");
    label.textContent = title;
    label.style.cssText = "font-size:13px;font-weight:800;color:#e0f2fe;";
    wrap.append(label, ...children);
    return wrap;
  }

  function note(text, tone = "muted") {
    const element = document.createElement("div");
    element.textContent = text;
    element.style.cssText = `font-size:12px;line-height:1.45;white-space:pre-wrap;color:${tone === "error" ? "#fecaca" : tone === "warn" ? "#fde68a" : "#a1a1aa"};`;
    return element;
  }

  // Native details/summary disclosure for quieter settings and accumulated warnings. Collapsed by
  // default; the summary is keyboard-focusable and toggles with Enter/Space, so no custom JS is needed.
  function disclosure(titleText, children, { open = false, tone = "muted" } = {}) {
    const details = document.createElement("details");
    details.className = "vrgdg-timing-disclosure";
    details.open = Boolean(open);
    details.style.cssText = "border:1px solid #334155;border-radius:7px;background:#0b1220;";
    const summary = document.createElement("summary");
    summary.textContent = titleText;
    summary.style.cssText = `padding:6px 9px;border-radius:6px;cursor:pointer;font-size:12px;font-weight:700;color:${tone === "warn" ? "#fde68a" : "#a5f3fc"};`;
    const wrapper = document.createElement("div");
    wrapper.style.cssText = "display:flex;flex-direction:column;gap:6px;padding:8px 9px;";
    wrapper.append(...children);
    details.append(summary, wrapper);
    return details;
  }

  // One stylesheet for the candidate accordions: native details/summary keeps the disclosure keyboard
  // accessible, and the focus ring stays visible on the summary it gives us.
  function ensureCandidateAccordionStyles() {
    const id = "vrgdg-timing-candidate-styles";
    if (typeof document.getElementById === "function" && document.getElementById(id)) return;
    const style = document.createElement("style");
    style.id = id;
    style.textContent = `
      .vrgdg-timing-candidate { border:1px solid #164e63;border-radius:7px;background:#06131c; }
      .vrgdg-timing-candidate[data-held="true"] { border-color:#a16207; }
      .vrgdg-timing-candidate[data-status="accepted"] { border-color:#15803d; }
      .vrgdg-timing-candidate[data-status="failed"] { border-color:#b91c1c; }
      .vrgdg-timing-candidate > summary { display:flex;flex-wrap:wrap;align-items:baseline;gap:2px 10px;padding:7px 9px;border-radius:6px;cursor:pointer;font-size:12px;line-height:1.4;color:#e2e8f0; }
      .vrgdg-timing-candidate > summary:hover { background:#0b1d29; }
      .vrgdg-timing-candidate > summary:focus-visible { outline:2px solid #22d3ee;outline-offset:-2px; }
      .vrgdg-timing-candidate[open] > summary { border-bottom:1px solid #155e75;border-radius:6px 6px 0 0; }
      .vrgdg-timing-candidate-line { flex:none;font-weight:800;color:#cffafe; }
      .vrgdg-timing-candidate-lyric { flex:1 1 240px;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap; }
      .vrgdg-timing-candidate-meta { flex:none;color:#94a3b8;font-variant-numeric:tabular-nums; }
      .vrgdg-timing-candidate-status { flex:none;font-weight:800; }
      .vrgdg-timing-candidate-status[data-tone="held"] { color:#fde68a; }
      .vrgdg-timing-candidate-status[data-tone="ready"] { color:#a7f3d0; }
      .vrgdg-timing-candidate-status[data-tone="accepted"] { color:#86efac; }
      .vrgdg-timing-candidate-status[data-tone="failed"] { color:#fca5a5; }
      .vrgdg-timing-candidate-body { display:flex;flex-direction:column;gap:6px;padding:8px 9px; }
      .vrgdg-timing-log > summary { padding:2px 0;border-radius:4px;color:#a5f3fc;font-size:12px;font-weight:700;cursor:pointer; }
      .vrgdg-timing-log > summary:focus-visible { outline:2px solid #22d3ee;outline-offset:2px; }
      .vrgdg-timing-log-body { padding-top:4px; }
      .vrgdg-timing-line { display:flex;align-items:center;gap:6px; }
      .vrgdg-timing-line-summary { flex:1 1 auto;display:flex;flex-wrap:wrap;align-items:baseline;gap:4px 10px; }
      .vrgdg-timing-line-status[data-tone="new"] { color:#d8b4fe; font-weight:800; }
      .vrgdg-timing-line-summary:focus-visible { outline:2px solid #22d3ee;outline-offset:1px; }
      .vrgdg-timing-line[data-selected="true"] .vrgdg-timing-line-summary { border-color:#38bdf8;background:#0f2233; }
      .vrgdg-timing-line-summary:hover { border-color:#155e75; }
      .vrgdg-timing-line-index { font-weight:800;color:#bae6fd; }
      .vrgdg-timing-line-lyric { flex:1 1 240px;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;color:#e2e8f0; }
      .vrgdg-timing-line-range { color:#a1a1aa;font-variant-numeric:tabular-nums; }
      .vrgdg-timing-line-status { color:#a5f3fc;font-weight:700; }
      .vrgdg-timing-line-status[data-tone="accepted"] { color:#bbf7d0; }
      .vrgdg-timing-line-status[data-tone="held"] { color:#fde68a; }
      .vrgdg-timing-line-status[data-tone="failed"] { color:#fca5a5; }
      .vrgdg-timing-line-status[data-tone="none"] { color:#94a3b8;font-weight:600; }
      .vrgdg-timing-line-detail-header { display:flex;flex-wrap:wrap;align-items:baseline;gap:4px 10px; }
      .vrgdg-timing-disclosure > summary { padding:6px 9px;border-radius:6px;cursor:pointer;font-size:12px;font-weight:700;color:#a5f3fc; }
      .vrgdg-timing-disclosure > summary:focus-visible { outline:2px solid #22d3ee;outline-offset:2px; }
      @media (prefers-reduced-motion:reduce) { .vrgdg-timing-candidate > summary { transition:none; } .vrgdg-timing-line-summary { transition:none; } }
    `;
    if (document.head && typeof document.head.append === "function") document.head.append(style);
  }

  function textarea(value, rows = 8) {
    const element = document.createElement("textarea");
    element.value = String(value || "");
    element.rows = rows;
    element.style.cssText = "width:100%;box-sizing:border-box;resize:vertical;border:1px solid #3f3f46;border-radius:7px;background:#09090b;color:#f8fafc;padding:9px;font-size:12px;font-family:monospace;line-height:1.45;";
    return element;
  }

  function setStatus(text) {
    view.status = String(text || "");
    status.textContent = view.status;
  }

  // The editable draft for a stem, read lazily from its saved SRT and kept until reconcileLineDrafts
  // decides a reload actually changed the revision. Building on any hash difference here would silently
  // throw away unsaved edits between a server-side change and the reload that reports it.
  function lineDraftFor(stem) {
    const key = String(stem?.id || "");
    const existing = view.lineDrafts[key];
    if (existing) return existing;
    const fresh = timingStemLineDraftFromSrt(stem?.timing?.srt_text || "", String(stem?.timing?.srt_hash || ""));
    view.lineDrafts[key] = fresh;
    return fresh;
  }

  // Reconcile every draft with the reloaded state. A generation, refinement or save changes the stem's
  // SRT hash; stale edits must never be saved over it. A clean draft reloads the new lines silently, a
  // dirty draft is discarded explicitly so the newer timing always wins, and a draft edited while its own
  // save was in flight is rebased onto the stored revision so those newer edits survive.
  function reconcileLineDrafts() {
    const stems = (view.data?.stems || []).filter((stem) => stem && stem.timing);
    const live = new Set();
    for (const stem of stems) {
      const key = String(stem.id);
      live.add(key);
      const hash = String(stem.timing.srt_hash || "");
      const draft = view.lineDrafts[key];
      const rebase = view.linePendingRebases[key];
      if (!draft) continue;
      if (draft.hash === hash) {
        // The reload still shows the revision this draft was read from (a stale read, or a save whose
        // write is not visible yet). Keep the draft and any pending rebase marker: the committed
        // revision may arrive on a later reload. A conflict is moot if the base revision is back.
        if (draft.conflict) delete draft.conflict;
        continue;
      }
      if (rebase) {
        const committedHash = String(rebase.committedHash || "");
        if (committedHash && committedHash === hash) {
          // The loaded revision is exactly what this save stored. Anything edited after the save
          // snapshot is a newer change on top of known lines, so it can be merged by line index.
          delete view.linePendingRebases[key];
          const fresh = timingStemLineDraftFromSrt(stem.timing.srt_text || "", hash);
          const freshByIndex = new Map(fresh.lines.map((line) => [Number(line.index), line]));
          const editedByIndex = new Map(draft.lines.map((line) => [Number(line.index), line]));
          let changed = false;
          for (const saved of Array.isArray(rebase.snapshotLines) ? rebase.snapshotLines : []) {
            const index = Number(saved.index);
            const current = freshByIndex.get(index);
            const edited = editedByIndex.get(index);
            if (!current || !edited) continue;
            if (String(edited.text ?? "") !== String(saved.text ?? "")) {
              current.text = String(edited.text ?? "");
              changed = true;
            }
            if (String(edited.startText ?? "") !== String(saved.startText ?? "")) {
              current.startText = String(edited.startText ?? "");
              current.start = edited.start;
              changed = true;
            }
            if (String(edited.endText ?? "") !== String(saved.endText ?? "")) {
              current.endText = String(edited.endText ?? "");
              current.end = edited.end;
              changed = true;
            }
          }
          fresh.dirty = changed;
          fresh.version = Number(draft.version) || Number(rebase.version) || 0;
          view.lineDrafts[key] = fresh;
          continue;
        }
        // The reload returned another revision (another tab/session changed the SRT, or the save's own
        // revision is no longer what the project holds). Re-applying edits by line index here would
        // silently overwrite that other revision's changes, so keep the edits and their revision
        // untouched and surface the conflict instead.
        const firstConflict = !draft.conflict || String(draft.conflict.loadedHash || "") !== hash;
        delete view.linePendingRebases[key];
        draft.conflict = { committedHash, loadedHash: hash };
        draft.dirty = true;
        view.lineDrafts[key] = draft;
        if (firstConflict) {
          toast(
            "This stem's saved SRT was changed somewhere else after this save "
            + `(saved revision ${committedHash ? committedHash.slice(0, 8) : "unknown"}, now ${hash.slice(0, 8)}). `
            + "Your unsaved line edits were kept and were not applied to that other revision. "
            + "Discard them to use the saved lines.",
            true,
          );
        }
        continue;
      }
      // A conflicted draft is preserved across reloads; only Discard edits replaces it.
      if (draft.conflict) {
        if (String(draft.conflict.loadedHash || "") !== hash) {
          draft.conflict = { ...draft.conflict, loadedHash: hash };
        }
        continue;
      }
      const discarded = draft.dirty === true;
      // A discarded draft may have added unsaved lines that renumbered the candidates. Put the store
      // back on saved indices before the fresh draft replaces this one, so no candidate stays attached
      // to a number that only existed in the discarded draft. A conflict keeps its draft, so it is not
      // touched here.
      if (discarded) remapDraftToSavedIndices(stem, draft);
      view.lineDrafts[key] = timingStemLineDraftFromSrt(stem.timing.srt_text || "", hash);
      view.lineSelection[key] = new Set();
      if (discarded) {
        toast(
          "The saved SRT changed while you were editing its lines (a generation, refinement or save ran). "
          + "Your unsaved line edits were discarded so they cannot overwrite the newer timing. Timing lines now shows the current saved lines.",
          true,
        );
      }
    }
    for (const key of Object.keys(view.lineDrafts)) {
      if (live.has(key)) continue;
      delete view.lineDrafts[key];
      delete view.lineSelection[key];
      delete view.linePendingRebases[key];
    }
  }

  // Drop a draft (and any pending rebase) so the next render shows the currently loaded saved lines.
  // Used by Discard edits after a conflict; it never writes to the server.
  function discardLineDraft(stem) {
    const key = String(stem?.id || "");
    const draft = view.lineDrafts[key];
    if (draft) remapDraftToSavedIndices(stem, draft);
    delete view.lineDrafts[key];
    delete view.linePendingRebases[key];
    view.lineSelection[key] = new Set();
    pendingLyricFocus = null;
    pendingLineRowFocus = null;
    render();
  }

  function lineSelectionFor(stem) {
    const key = String(stem?.id || "");
    const existing = view.lineSelection[key];
    if (existing && typeof existing.add === "function") return existing;
    const fresh = new Set();
    view.lineSelection[key] = fresh;
    return fresh;
  }

  // Edit one draft line in place and mark the draft dirty. Time fields keep their typed text so an empty
  // or partial value becomes a validation problem instead of silently saving as 0.
  function updateDraftLine(stem, index, patch = {}) {
    const key = String(stem?.id || "");
    const draft = lineDraftFor(stem);
    const line = draft.lines.find((item) => Number(item.index) === Number(index));
    if (!line) return null;
    if (Object.prototype.hasOwnProperty.call(patch, "text")) line.text = String(patch.text ?? "");
    if (Object.prototype.hasOwnProperty.call(patch, "startText")) {
      line.startText = String(patch.startText ?? "");
      line.start = timingStemLineTimeValue(line.startText);
    }
    if (Object.prototype.hasOwnProperty.call(patch, "endText")) {
      line.endText = String(patch.endText ?? "");
      line.end = timingStemLineTimeValue(line.endText);
    }
    draft.dirty = true;
    draft.version = (Number(draft.version) || 0) + 1;
    view.lineDrafts[key] = draft;
    // The refine buttons and the unsaved-edits notice are computed during a render; an input event does
    // not re-render (that would steal focus), so update those controls in place instead.
    const refresh = view.lineDraftRefreshers[key];
    if (typeof refresh === "function") refresh();
    // The waveform holds its own copy of the lines. A numeric edit must reach it immediately, without a
    // full re-render (which would replace the focused field), so handles, playback and the drag clamp use
    // the new range straight away.
    syncVisualEditorLines(stem);
    return line;
  }

  // Push the current draft lines into the stem's live editor without rebuilding the panel.
  function syncVisualEditorLines(stem) {
    const key = `${String(stem?.id || "")}|${String(stem?.source_hash || "")}`;
    const editor = view.visualEditors[key];
    if (!editor || typeof editor.update !== "function") return;
    editor.update({ lines: lineDraftFor(stem).lines });
  }

  // Structural draft edits renumber the list, while candidates, the open line/candidate, the batch
  // selection and the list scroll all store 1-based line numbers. Remap them by draftId in one place.
  // An open audio review is closed rather than remapped: its controller holds the line it was built for.
  function applyDraftLineRemap(stem, mapping) {
    const key = String(stem?.id || "");
    if (!mapping || !Object.keys(mapping).length) return;
    view.whisperxCandidates = timingStemRemapCandidateStore(view.whisperxCandidates, key, mapping);
    view.candidateUi = timingStemRemapCandidateUi(view.candidateUi, key, mapping);
    view.lineUi = timingStemRemapLineUi(view.lineUi, key, mapping);
    const selection = view.lineSelection[key];
    if (selection && typeof selection.add === "function") {
      view.lineSelection[key] = timingStemRemapLineNumbers(selection, mapping);
    }
    if (view.audioReview && String(view.audioReview.stemId) === key) closeAudioReview();
    if (view.lineScrollRequest && String(view.lineScrollRequest.stemId) === key) {
      const mapped = mapping[String(Number(view.lineScrollRequest.line))];
      view.lineScrollRequest = mapped === undefined ? null : { ...view.lineScrollRequest, line: mapped };
    }
  }

  // Undo a client-side renumbering before the draft is replaced by the saved SRT: every saved line knows
  // the 1-based index it originally came from, so the candidate store returns to those indices and never
  // stays attached to a line that only existed in the discarded draft.
  function remapDraftToSavedIndices(stem, draft) {
    const saved = timingStemLineDraftFromSrt(stem?.timing?.srt_text || "", String(stem?.timing?.srt_hash || ""));
    const mapping = {};
    for (const line of Array.isArray(draft?.lines) ? draft.lines : []) {
      const oldIndex = Number(line?.index);
      const source = Number(line?.sourceIndex);
      if (Number.isInteger(oldIndex) && oldIndex >= 1
        && Number.isInteger(source) && source >= 1 && source <= saved.lines.length) {
        mapping[String(oldIndex)] = source;
      }
    }
    applyDraftLineRemap(stem, mapping);
  }

  // Add a draft cue at the playhead placement the waveform computed. Draft-only: it never saves, refines
  // or changes an existing cue's times. The new cue is selected, its list row revealed and its lyric
  // field focused after the render.
  function addDraftLineAt(stem, placement = {}) {
    if (stemOperationBlocked(stem.id)) {
      toast(`${stemOperationBlockedTitle(stem.id)} A new line was not added.`, true);
      return null;
    }
    const draft = lineDraftFor(stem);
    if (draft.conflict) {
      toast("The saved SRT changed elsewhere and these edits were not applied to it. Discard the edits before adding a line.", true);
      return null;
    }
    let inserted;
    try {
      inserted = timingStemInsertDraftLine(draft.lines, {
        draftId: nextDraftId(),
        start: placement.start,
        end: placement.end,
      });
    } catch (error) {
      toast(String(error?.message || error), true);
      return null;
    }
    const mapping = timingStemDraftLineMap(draft.lines, inserted.lines);
    draft.lines = inserted.lines;
    draft.dirty = true;
    draft.version = (Number(draft.version) || 0) + 1;
    view.lineDrafts[String(stem.id)] = draft;
    applyDraftLineRemap(stem, mapping);
    view.lineUi = timingStemLineUiOpen(view.lineUi, stem.id, inserted.line.index);
    view.lineScrollRequest = { stemId: String(stem.id), line: Number(inserted.line.index) };
    pendingLyricFocus = { stemId: String(stem.id), draftId: String(inserted.line.draftId) };
    pendingLineRowFocus = null;
    render();
    return inserted.line;
  }

  // Remove only the unsaved line this session added. The selection/list fall to the cue that now occupies
  // its place (or the previous cue), and candidate mappings are renumbered back by draftId.
  function removeDraftLine(stem, draftId) {
    if (stemOperationBlocked(stem.id)) {
      toast(`${stemOperationBlockedTitle(stem.id)} The new line was not removed.`, true);
      return false;
    }
    const draft = lineDraftFor(stem);
    const result = timingStemRemoveDraftLine(draft.lines, draftId);
    if (!result.ok) {
      toast(result.reason, true);
      return false;
    }
    const mapping = timingStemDraftLineMap(draft.lines, result.lines);
    draft.lines = result.lines;
    // Removing the only unsaved addition restores the saved list: report it clean unless other text or
    // time edits remain, so refinement does not demand a no-op Save SRT.
    const savedBaseline = timingStemLineDraftFromSrt(stem?.timing?.srt_text || "", String(stem?.timing?.srt_hash || ""));
    draft.dirty = timingVisualChangedLines(savedBaseline.lines, draft.lines).length > 0;
    draft.version = (Number(draft.version) || 0) + 1;
    view.lineDrafts[String(stem.id)] = draft;
    applyDraftLineRemap(stem, mapping);
    const next = result.lines;
    const selection = next.length ? Number(next[Math.min(result.position, next.length - 1)].index) : 0;
    if (selection) {
      view.lineUi = timingStemLineUiOpen(view.lineUi, stem.id, selection);
      view.lineScrollRequest = { stemId: String(stem.id), line: selection };
      pendingLineRowFocus = { stemId: String(stem.id), index: selection };
    } else {
      view.lineUi = timingStemLineUiClose(view.lineUi, stem.id);
      view.lineScrollRequest = null;
      pendingLineRowFocus = null;
    }
    pendingLyricFocus = null;
    render();
    return true;
  }

  // Select one saved line as the detail-panel subject. A review that belongs to another line is closed
  // first, so its controller is never left running behind a different selection. ``focus`` restores
  // keyboard focus to the waveform canvas after the re-render (a render replaces the panel's DOM), so
  // Up/Down keeps working instead of dropping focus to the page.
  function selectTimingLine(stem, index, { focus = false } = {}) {
    const wanted = Number(index);
    if (!Number.isFinite(wanted) || wanted <= 0) return false;
    const reviewLine = view.audioReview && String(view.audioReview.stemId) === String(stem.id)
      ? Number(view.audioReview.line) : 0;
    if (reviewLine && reviewLine !== wanted) closeAudioReview();
    if (timingStemLineUiIsOpen(view.lineUi, stem.id, wanted) && !reviewLine) return false;
    view.lineScrollRequest = { stemId: String(stem.id), line: wanted };
    view.lineUi = timingStemLineUiOpen(view.lineUi, stem.id, wanted);
    render();
    if (focus) {
      const key = `${String(stem?.id || "")}|${String(stem?.source_hash || "")}`;
      const editor = view.visualEditors[key];
      if (editor && typeof editor.focus === "function") editor.focus();
    }
    return true;
  }

  // A completed waveform drag writes the affected draft lines only. Save SRT still sends the complete
  // list; unrelated draft edits are untouched and the drag never talks to the server.
  function applyVisualLineChanges(stem, changes = []) {
    if (stemOperationBlocked(stem.id)) {
      toast(`${stemOperationBlockedTitle(stem.id)} The dragged timing was not applied to the draft.`, true);
      return false;
    }
    let applied = 0;
    for (const change of Array.isArray(changes) ? changes : []) {
      const updated = updateDraftLine(stem, change.index, {
        startText: Number(change.start).toFixed(3),
        endText: Number(change.end).toFixed(3),
      });
      if (updated) applied += 1;
    }
    if (!applied) return false;
    render();
    return true;
  }

  // The full-song editor for one stem, created once and reused across renders. It is only re-created
  // when its stem's audio changed (source hash) or it was destroyed.
  function visualEditorFor(stem, draft, selectedLine, states, blocked) {
    const key = `${String(stem?.id || "")}|${String(stem?.source_hash || "")}`;
    if (!String(stem?.source_hash || "").trim()) {
      // The stem-audio routes are hash-validated, so a stem without one has no waveform to show. The
      // list, numeric fields, refinement and saving still work.
      return { element: null, error: "this stem has no source hash, so its audio cannot be addressed safely" };
    }
    const stemDuration = Number(stem?.duration_seconds);
    const fallbackDuration = Number(getDuration());
    const duration = stemDuration > 0 ? stemDuration : (fallbackDuration > 0 ? fallbackDuration : 0);
    let editor = view.visualEditors[key];
    if (editor && typeof editor.isDestroyed === "function" && editor.isDestroyed()) {
      delete view.visualEditors[key];
      editor = null;
    }
    if (!editor) {
      try {
        editor = createTimingVisualEditor({
          projectFolder,
          stemId: stem.id,
          sourceHash: stem.source_hash,
          duration,
          peaksCache: view.visualPeaks,
          onSelectLine: (index, meta = {}) => {
            selectTimingLine(stem, index, { focus: meta.source === "keyboard" });
          },
          onLinesChange: (changes) => { applyVisualLineChanges(stem, changes); },
          onAddLine: (placement) => { addDraftLineAt(stem, placement); },
        });
        view.visualEditors[key] = editor;
      } catch (error) {
        return { element: null, error: String(error?.message || error) };
      }
    }
    if (typeof editor.update === "function") {
      const disabledReason = blocked === true
        ? (draft?.conflict
          ? "The saved SRT changed elsewhere. Discard the edits before adding a line."
          : stemOperationBlockedTitle(stem.id))
        : "";
      editor.update({ lines: draft.lines, selectedLine, states, duration, disabled: blocked === true, disabledReason });
    }
    if (typeof editor.detach === "function") editor.detach();
    return { element: editor.element, error: "" };
  }

  // Editors for stems that are gone or whose audio changed are destroyed, so no audio or animation
  // frame outlives the stem it belonged to.
  function pruneVisualEditors() {
    const stems = Array.isArray(view.data?.stems) ? view.data.stems : [];
    const live = new Set(stems
      .filter((stem) => stem && stem.timing)
      .map((stem) => `${String(stem.id)}|${String(stem.source_hash || "")}`));
    for (const key of Object.keys(view.visualEditors)) {
      if (live.has(key)) continue;
      const editor = view.visualEditors[key];
      delete view.visualEditors[key];
      if (editor && typeof editor.destroy === "function") {
        try {
          editor.destroy();
        } catch {
          // A half-built editor has nothing left to clean up.
        }
      }
    }
  }

  function destroyVisualEditors() {
    const editors = view.visualEditors || {};
    view.visualEditors = {};
    for (const key of Object.keys(editors)) {
      const editor = editors[key];
      if (editor && typeof editor.destroy === "function") {
        try {
          editor.destroy();
        } catch {
          // Already torn down.
        }
      }
    }
    if (view.visualPeaks && typeof view.visualPeaks.clear === "function") view.visualPeaks.clear();
  }

  async function loadState() {
    setStatus("Loading timing stems...");
    const data = await postJson("/vrgdg/music_builder/timing_stems/state", { project_folder: projectFolder });
    view.data = data;
    reconcileLineDrafts();
    onStateChange(timingStemsSessionSnapshot(data));
    const stems = timingStemsApprovable(data.stems || []);
    if (!stems.some((stem) => String(stem.id) === String(view.defaultStemId))) {
      view.defaultStemId = stems[0] ? String(stems[0].id) : "";
      view.lineOverrides = {};
    }
    setStatus("");
    render();
  }

  async function addStem(payload) {
    setStatus("Saving the timing stem...");
    try {
      await postJson("/vrgdg/music_builder/timing_stems/import", { project_folder: projectFolder, ...payload }, 180000);
      await loadState();
      toast("Timing stem added. The main audio was not changed.");
    } catch (error) {
      setStatus("");
      toast(String(error?.message || error), true);
    }
  }

  async function clearTimingStems() {
    if (!view.clearConfirm) return;
    closeAudioReview();
    const begun = timingStemBeginClear(view.operations);
    if (!begun.ok) {
      toast(begun.reason, true);
      return;
    }
    view.operations = begun.state;
    render();
    try {
      setStatus("Moving Timing Stems to a timestamped backup...");
      const result = await postJson("/vrgdg/music_builder/timing_stems/clear", {
        project_folder: projectFolder,
        confirm: true,
      }, 120000);
      // Clear moves the whole timing_stems folder to a backup, so no per-crop delete and no
      // refine_prepare runs here.
      view.whisperxCandidates = timingStemCandidateStore();
      view.candidateUi = timingStemCandidateUiState();
      view.refineResults = {};
      view.defaultStemId = "";
      view.lineOverrides = {};
      view.preview = null;
      view.lineDrafts = {};
      view.lineSelection = {};
      view.lineUi = timingStemLineUiState();
      view.lineDraftRefreshers = {};
      view.linePendingRebases = {};
      destroyVisualEditors();
      view.clearConfirm = false;
      await loadState();
      let saveWarning = "";
      if (options.saveSession) {
        try {
          await options.saveSession({ quiet: true, throwOnError: true, deferDerived: true });
        } catch (error) {
          saveWarning = ` The active stems were cleared, but the Builder session could not be saved: ${String(error?.message || error)}`;
        }
      }
      toast(
        result.already_empty
          ? "Timing Stems is already empty."
          : `Cleared ${result.cleared_stem_count || 0} timing stem(s) and any approval. Backup: ${result.backup_path || "(not created)"}. Main audio, project SRT, scenes and renders were not changed.${saveWarning}`,
        Boolean(saveWarning),
      );
    } catch (error) {
      toast(String(error?.message || error), true);
    } finally {
      view.operations = timingStemEndClear(view.operations);
      setStatus("");
      render();
    }
  }

  async function generateTiming(stem) {
    const expectedSourceHash = String(stem?.source_hash || "");
    // Captured before the long generation so a save/refinement from another tab during it is rejected
    // rather than overwritten by this result. A stem with no timing yet sends the backend's explicit
    // "no_timing" token, so another initial generation that produces timing while this one runs is
    // rejected too.
    const expectedSrtHash = stem?.timing
      ? String(stem.timing.srt_hash || "")
      : TIMING_STEM_NO_TIMING_TOKEN;
    const lyrics = String(view.lyrics || "").trim();
    if (!lyrics) {
      toast("Paste the reference lyrics first. The same lyrics are used for every stem.", true);
      return;
    }
    if (!beginStemOperation(stem.id, "generate")) return;
    render();
    const settings = {
      segment_mode: "exact_reference_lines",
      include_instrumental_gaps: false,
      instrumental_text: "[instrumental]",
      min_gap_seconds: 0.5,
      min_scene_seconds: 1.0,
      max_scene_seconds: 60.0,
      vocal_tail_padding_seconds: 0.0,
      unload_after: true,
      language: "english",
      model_name: view.modelName,
      ...timingStemGapSettings({
        adjustGaps: view.adjustGaps,
        durationThreshold: view.gapDurationThreshold,
        oneSection: view.gapOneSection,
      }),
    };
    // A newly generated SRT invalidates every earlier candidate for this stem, and the panel clears
    // them all (accepted history included), so every prepared crop is abandoned once the new result
    // is saved. They are captured now and deleted best-effort after.
    const abandonedCandidates = timingStemCandidatesFor(view.whisperxCandidates, stem.id)
      .filter((entry) => entry?.candidate);
    let autoRefine = null;
    try {
      setStatus(`Building the Stable-ts timing workflow for ${stem.label || stem.id}...`);
      const built = await postJson("/vrgdg/workflow_runner/build_timestamped_transcribe_prompt", {
        audio_path: stem.file_path,
        reference_lyrics: lyrics,
        language: settings.language,
        segment_mode: settings.segment_mode,
        include_instrumental_gaps: settings.include_instrumental_gaps,
        instrumental_text: settings.instrumental_text,
        min_gap_seconds: settings.min_gap_seconds,
        min_scene_seconds: settings.min_scene_seconds,
        max_scene_seconds: settings.max_scene_seconds,
        vocal_tail_padding_seconds: settings.vocal_tail_padding_seconds,
        adjust_gaps: settings.adjust_gaps,
        duration_threshold: settings.duration_threshold,
        one_section: settings.one_section,
        model_name: settings.model_name,
        unload_after: settings.unload_after,
      }, 60000);
      setStatus(`Queueing timing for ${stem.label || stem.id}...`);
      const queued = await queueWorkflowPrompt(built.prompt, {
        onStatus: (message) => setStatus(message),
        idleTimeoutMs: 10 * 60 * 1000,
      });
      if (!queued.prompt_id) throw new Error("ComfyUI queued the timing workflow but did not return a prompt_id.");
      const textValues = await waitForText(
        queued.prompt_id,
        (message) => setStatus(`${message}\nPrompt ID: ${queued.prompt_id}`),
        () => false,
        45 * 60 * 1000,
      );
      const payload = parseTimestampedLyricsOutput(textValues.join("\n"));
      setStatus("Saving the generated SRT and word timings...");
      const saved = await postJson("/vrgdg/music_builder/timing_stems/save_result", {
        project_folder: projectFolder,
        ...timingStemSaveResultPayload({
          stemId: stem.id,
          payload,
          referenceLyrics: lyrics,
          expectedSourceHash,
          expectedSrtHash,
          settings,
          durationSeconds: stem.duration_seconds,
          modelName: settings.model_name,
        }),
      }, 120000);
      const warnings = Array.isArray(saved.warnings) ? saved.warnings : [];
      // A newly generated SRT invalidates every earlier candidate for this stem.
      view.whisperxCandidates = { ...view.whisperxCandidates, [String(stem.id)]: [] };
      view.candidateUi = timingStemCandidateUiSync(view.candidateUi, stem.id, []);
      await loadState();
      if (abandonedCandidates.length) {
        void deleteCandidateCrops(stem.id, abandonedCandidates, { allowAccepted: true }).then((cleanup) => {
          const cleanupMessage = cropCleanupMessage(cleanup);
          if (cleanupMessage) toast(cleanupMessage, true);
        });
      }
      if (view.autoRefineAfterGeneration && Number(saved.cue_count || 0) > 0) {
        const freshStem = (view.data?.stems || []).find((item) => String(item.id) === String(stem.id)) || stem;
        const lines = Array.from({ length: Number(saved.cue_count) }, (_, index) => index + 1);
        autoRefine = { stem: freshStem, lines };
      } else {
        toast(
          `Saved ${saved.cue_count || 0} estimated timed line(s) for ${stem.label || stem.id}.`
          + (warnings.length ? `\n${warnings.join("\n")}` : ""),
          false,
        );
      }
    } catch (error) {
      const message = String(error?.message || error);
      try {
        await postJson("/vrgdg/music_builder/timing_stems/error", { project_folder: projectFolder, stem_id: stem.id, error: message });
      } catch {
        // The error is still shown in the panel and the toast.
      }
      setStatus("");
      toast(message, true);
    } finally {
      // Generation ends before the optional auto-refinement starts: it takes the collect guard itself.
      endStemOperation(stem.id);
      render();
    }
    if (autoRefine) {
      await runWhisperxCandidates(autoRefine.stem, autoRefine.lines, TIMING_STEM_REFINE_DEFAULT_PADDING, true);
    }
  }

  // Both refine paths take the one per-stem guard before they touch the stem's files, so generation,
  // Accept, collection, refinement and Clear can never overlap.
  async function runRefineSelection(stem, lineNumbers, padding, adjustGaps) {
    const openDraft = view.lineDrafts[String(stem.id)];
    if (openDraft && timingStemDraftHasNewLines(openDraft.lines)) {
      toast(`${timingStemNewLineSaveReason(openDraft.lines)} Refinement aligns the saved SRT.`, true);
      return null;
    }
    if (!beginStemOperation(stem.id, "refine")) return null;
    render();
    try {
      return await refineSelectedLines(stem, lineNumbers, padding, adjustGaps);
    } finally {
      endStemOperation(stem.id);
      render();
    }
  }

  async function runWhisperxCandidates(stem, lineNumbers, padding, autoAccept = false) {
    const openDraft = view.lineDrafts[String(stem.id)];
    if (openDraft && timingStemDraftHasNewLines(openDraft.lines)) {
      toast(`${timingStemNewLineSaveReason(openDraft.lines)} Alignment works on the saved SRT.`, true);
      return null;
    }
    if (!beginStemOperation(stem.id, "collect")) return null;
    render();
    try {
      return await collectWhisperxCandidates(stem, lineNumbers, padding, autoAccept);
    } finally {
      endStemOperation(stem.id);
      render();
    }
  }

  // Stable-ts refinement returns review candidates, exactly like WhisperX. It prepares each crop,
  // transcribes it with the existing Stable-ts workflow, and stores the mapped result as a candidate.
  // Nothing is applied here: the shared candidate store, accordions and Accept path do the rest, and a
  // candidate's own engine (stable-ts) is carried into refine_apply when the person accepts it.
  async function refineSelectedLines(stem, lineNumbers, padding, adjustGaps) {
    // A collection rewrites (or starts) the entries it touches; an open review belongs to an entry that is
    // about to be replaced, so it closes before any workflow is queued.
    if (view.audioReview) closeAudioReview();
    const baseline = view.whisperxCandidates;
    const results = [];
    for (const line of lineNumbers) {
      let prepared = null;
      try {
        setStatus(`Preparing a crop for line ${line}...`);
        prepared = await postJson("/vrgdg/music_builder/timing_stems/refine_prepare", {
          project_folder: projectFolder,
          ...timingStemRefinePreparePayload({
            stemId: stem.id,
            line,
            padding,
            expectedSourceHash: stem.source_hash,
          }),
        }, 120000);
        const settings = {
          segment_mode: "exact_reference_lines",
          include_instrumental_gaps: false,
          instrumental_text: "[instrumental]",
          min_gap_seconds: 0.0,
          min_scene_seconds: 1.0,
          max_scene_seconds: 60.0,
          vocal_tail_padding_seconds: 0.0,
          unload_after: true,
          language: "english",
          model_name: view.modelName,
          refinement: true,
          padding_seconds: prepared.padding_seconds,
          ...timingStemGapSettings({
            adjustGaps,
            durationThreshold: view.gapDurationThreshold,
            oneSection: view.gapOneSection,
          }),
        };
        setStatus(`Building the refinement workflow for line ${line}...`);
        const built = await postJson("/vrgdg/workflow_runner/build_timestamped_transcribe_prompt", {
          audio_path: prepared.crop_path,
          reference_lyrics: prepared.reference_lyric,
          language: settings.language,
          segment_mode: settings.segment_mode,
          include_instrumental_gaps: settings.include_instrumental_gaps,
          instrumental_text: settings.instrumental_text,
          min_gap_seconds: settings.min_gap_seconds,
          min_scene_seconds: settings.min_scene_seconds,
          max_scene_seconds: settings.max_scene_seconds,
          vocal_tail_padding_seconds: settings.vocal_tail_padding_seconds,
          adjust_gaps: settings.adjust_gaps,
          duration_threshold: settings.duration_threshold,
          one_section: settings.one_section,
          model_name: settings.model_name,
          unload_after: settings.unload_after,
        }, 60000);
        setStatus(`Queueing the refinement for line ${line}...`);
        const queued = await queueWorkflowPrompt(built.prompt, {
          onStatus: (message) => setStatus(message),
          idleTimeoutMs: 10 * 60 * 1000,
        });
        if (!queued.prompt_id) throw new Error("ComfyUI queued the refinement but did not return a prompt_id.");
        const textValues = await waitForText(
          queued.prompt_id,
          (message) => setStatus(`${message}\nPrompt ID: ${queued.prompt_id}`),
          () => false,
          45 * 60 * 1000,
        );
        const payload = parseTimestampedLyricsOutput(textValues.join("\n"));
        setStatus(`Preparing the Stable-ts review candidate for line ${line}...`);
        const candidate = await postJson("/vrgdg/music_builder/timing_stems/refine_stablets_candidate", {
          project_folder: projectFolder,
          ...timingStemStabletsCandidatePayload({
            stemId: stem.id,
            line,
            prepared,
            payload,
            modelName: settings.model_name,
            settings,
          }),
        }, 120000);
        results.push({ line, ok: true, candidate });
      } catch (error) {
        // The crop was prepared before the workflow ran. If no candidate could be produced, that crop has
        // no review to belong to, so remove it best-effort instead of leaving an unreachable WAV.
        let cleanupError = "";
        if (prepared?.crop_token && prepared?.crop_sha256) {
          const cleanup = await deleteCandidateCrop(stem.id, { line, candidate: prepared });
          if (cleanup.attempted && !cleanup.deleted) cleanupError = ` (the unused prepared crop could not be removed: ${cleanup.error})`;
        }
        results.push({
          line,
          ok: false,
          engine: TIMING_STEM_ENGINE,
          error: `${String(error?.message || error)}${cleanupError}`,
          cue: timingStemSavedCue(stem, line),
        });
      }
    }
    view.whisperxCandidates = timingStemMergeCollectedCandidates(view.whisperxCandidates, stem.id, baseline, results);
    // A fresh crop for a line replaces the prepared crop it held before. Only a real token change
    // abandons the earlier crop, which is review-only audio and is deleted best-effort after the batch.
    const replacedCrops = [];
    for (const entry of results) {
      const before = timingStemCandidateEntryFor(baseline, stem.id, entry.line);
      if (!before || !before.candidate) continue;
      const after = timingStemCandidateEntryFor(view.whisperxCandidates, stem.id, entry.line);
      const beforeToken = String(before.candidate.crop_token || before.candidate.crop_sha256 || "");
      const afterToken = String(after?.candidate?.crop_token || after?.candidate?.crop_sha256 || "");
      if (beforeToken && beforeToken !== afterToken) replacedCrops.push(before);
    }
    setStatus("");
    render();
    const cleanup = replacedCrops.length
      ? await deleteCandidateCrops(stem.id, replacedCrops, { allowAccepted: true })
      : null;
    const created = results.filter((entry) => entry.ok);
    const failed = results.filter((entry) => !entry.ok);
    const conflictCount = created.reduce(
      (total, entry) => total + (Array.isArray(entry.candidate?.conflicts) ? entry.candidate.conflicts.length : 0),
      0,
    );
    const cleanupMessage = cropCleanupMessage(cleanup);
    const message = [
      created.length
        ? `${created.length} Stable-ts candidate(s) for ${stem.label || stem.id}. Review each one and Accept or Reject it; nothing was applied.`
        : "",
      conflictCount
        ? `${conflictCount} candidate(s) moved more than 0.15s and are reported for review.`
        : "",
      failed.length
        ? `${failed.length} line(s) could not be refined: ${failed.map((entry) => `line ${entry.line}: ${entry.error}`).join("; ")}`
        : "",
      cleanupMessage || "",
    ].filter(Boolean).join("\n");
    toast(message, failed.length > 0 || Boolean(cleanupMessage));
    return results;
  }

  async function autoRefineWhisperxLines(stem, lineNumbers, padding) {
    // Crops the auto path replaces are deleted after the batch, not mid-flight.
    const replacedCrops = [];
    // The store at batch start: an alignment failure only displaces the entry that was already on
    // the line then. A newer candidate that landed during the batch survives and keeps its crop.
    const baseline = view.whisperxCandidates;
    const rememberReplaced = (replaced, candidate) => {
      if (!replaced || !replaced.candidate) return;
      const before = String(replaced.candidate.crop_token || replaced.candidate.crop_sha256 || "");
      const after = String(candidate?.crop_token || candidate?.crop_sha256 || "");
      if (before && before !== after) replacedCrops.push(replaced);
    };
    const summary = await timingStemAutoRefineLines({
      lines: lineNumbers,
      alignLine: async (line) => {
        setStatus(`Aligning line ${line} of ${lineNumbers.length} with WhisperX...`);
        return postJson("/vrgdg/music_builder/timing_stems/refine_whisperx", {
          project_folder: projectFolder,
          ...timingStemWhisperxCandidatePayload({
            stemId: stem.id,
            line,
            padding,
            expectedSourceHash: stem.source_hash,
            vadGuided: view.vadGuidedWhisperx,
          }),
        }, 300000);
      },
      // A candidate the backend gate held stays in the panel so it can be reviewed and accepted by hand.
      // Its generated cue is not touched; only a manual Accept would apply it.
      holdCandidate: (candidate) => {
        const replaced = timingStemCandidateEntryFor(view.whisperxCandidates, stem.id, candidate.line);
        view.whisperxCandidates = timingStemStoreCandidate(view.whisperxCandidates, stem.id, {
          line: candidate.line, ok: true, held: true, candidate,
        });
        rememberReplaced(replaced, candidate);
      },
      // Auto paths ask the backend to enforce the quality gate itself, not just trust the candidate flag.
      // The fresh candidate replaces whatever stale failed/pending entry the line still held *before*
      // the accept is planned, so a successful auto Accept records accepted history instead of leaving
      // the stale entry (or arriving with no entry to mark) on screen. This Accept runs inside the
      // collection's own operation, so it does not take a second per-stem guard.
      acceptLine: (candidate) => {
        const freshEntry = timingStemFreshCandidateEntry(candidate);
        const replaced = timingStemCandidateEntryFor(view.whisperxCandidates, stem.id, candidate.line);
        view.whisperxCandidates = timingStemStoreCandidate(view.whisperxCandidates, stem.id, freshEntry);
        rememberReplaced(replaced, candidate);
        return acceptWhisperxCandidate(stem, freshEntry, { notify: false, requireQuality: true, withinOperation: true });
      },
    });
    // Alignment failures have no candidate, so they remain their own collapsed failed cards. A
    // prepare/apply failure keeps its candidate (marked with operationError by the accept path) and is
    // reported separately; it never replaces the entry with a "no candidate produced" failure.
    for (const failure of summary.failed) {
      const current = timingStemCandidateEntryFor(view.whisperxCandidates, stem.id, failure.line);
      const wasPresent = timingStemCandidateEntryFor(baseline, stem.id, failure.line);
      // A replacement candidate that landed during the batch stays displayed (and keeps its crop).
      if (current !== wasPresent) continue;
      // The failure card does not carry the displaced pending/accepted candidate, so its prepared crop
      // is abandoned: remember it for best-effort deletion.
      if (current?.candidate) replacedCrops.push(current);
      view.whisperxCandidates = timingStemStoreCandidate(view.whisperxCandidates, stem.id, {
        line: failure.line, ok: false, error: failure.error, cue: timingStemSavedCue(stem, failure.line),
      });
    }
    setStatus("");
    render();
    const cleanup = replacedCrops.length
      ? await deleteCandidateCrops(stem.id, replacedCrops, { allowAccepted: true })
      : null;
    const cleanupMessage = cropCleanupMessage(cleanup);
    const heldLines = summary.held.map((entry) => `line ${entry.line}`).join(", ");
    const acceptFailures = Array.isArray(summary.acceptFailed) ? summary.acceptFailed : [];
    toast(
      `WhisperX auto-refinement finished: accepted ${summary.accepted.length} of ${lineNumbers.length} candidate(s).`
      + (summary.held.length
        ? `\nHeld ${summary.held.length} low-confidence candidate(s) for manual review and did not apply them (${heldLines}). Their generated cues are unchanged.`
        : "")
      + (summary.failed.length
        ? `\n${summary.failed.length} line(s) could not be aligned and were not applied: ${summary.failed.map((entry) => `line ${entry.line}: ${entry.error}`).join("; ")}`
        : "")
      + (acceptFailures.length
        ? `\n${acceptFailures.length} candidate(s) were kept for retry after a prepare/apply error: ${acceptFailures.map((entry) => `line ${entry.line}: ${entry.error}`).join("; ")}`
        : "")
      + (summary.warnings.length
        ? `\nApplied-line refresh warning(s): ${summary.warnings.map((entry) => `line ${entry.line}: ${entry.error}`).join("; ")}`
        : "")
      + (cleanupMessage ? `\n${cleanupMessage}` : "")
      + "\nOnly quality-passing lines were accepted; the timing is still estimated, so review it and approve the timing again.",
      summary.failed.length > 0 || acceptFailures.length > 0 || summary.held.length > 0 || summary.warnings.length > 0 || Boolean(cleanupMessage),
    );
    return summary;
  }

  async function collectWhisperxCandidates(stem, lineNumbers, padding, autoAccept = false) {
    // A collection rewrites (or starts) the entries it touches; an open review belongs to the entry
    // that is about to be replaced, so it closes before anything is aligned.
    if (view.audioReview) closeAudioReview();
    if (autoAccept) return autoRefineWhisperxLines(stem, lineNumbers, padding);
    // The store as it is before the aligns: used to decide whether a line was touched while the batch
    // was in flight, so a stale result never overwrites accepted history or a newer candidate.
    const baseline = view.whisperxCandidates;
    const results = [];
    for (const line of lineNumbers) {
      try {
        setStatus(`Aligning line ${line} with WhisperX...`);
        const candidate = await postJson("/vrgdg/music_builder/timing_stems/refine_whisperx", {
          project_folder: projectFolder,
          ...timingStemWhisperxCandidatePayload({
            stemId: stem.id,
            line,
            padding,
            expectedSourceHash: stem.source_hash,
            vadGuided: view.vadGuidedWhisperx,
          }),
        }, 300000);
        results.push({ line, ok: true, candidate });
      } catch (error) {
        results.push({ line, ok: false, error: String(error?.message || error), cue: timingStemSavedCue(stem, line) });
      }
    }
    view.whisperxCandidates = timingStemMergeCollectedCandidates(view.whisperxCandidates, stem.id, baseline, results);
    // A fresh crop for a line replaces the prepared crop the line held before, including an accepted
    // history entry that is being replaced by a new candidate. Only a real token change abandons it.
    const replacedCrops = [];
    for (const entry of results) {
      const before = timingStemCandidateEntryFor(baseline, stem.id, entry.line);
      if (!before || !before.candidate) continue;
      const after = timingStemCandidateEntryFor(view.whisperxCandidates, stem.id, entry.line);
      const beforeToken = String(before.candidate.crop_token || before.candidate.crop_sha256 || "");
      const afterToken = String(after?.candidate?.crop_token || after?.candidate?.crop_sha256 || "");
      if (beforeToken && beforeToken !== afterToken) replacedCrops.push(before);
    }
    setStatus("");
    render();
    const cleanup = replacedCrops.length
      ? await deleteCandidateCrops(stem.id, replacedCrops, { allowAccepted: true })
      : null;
    const aligned = results.filter((entry) => entry.ok);
    const failed = results.filter((entry) => !entry.ok);
    const message = [
      aligned.length
        ? `${aligned.length} WhisperX candidate(s) for ${stem.label || stem.id}. Review each one and Accept or Reject it; nothing was applied.`
        : "",
      failed.length
        ? `${failed.length} line(s) could not be aligned: ${failed.map((entry) => `line ${entry.line}: ${entry.error}`).join("; ")}`
        : "",
    ].filter(Boolean).join("\n");
    const cleanupMessage = cropCleanupMessage(cleanup);
    toast(cleanupMessage ? `${message}\n${cleanupMessage}` : message, failed.length > 0 || Boolean(cleanupMessage));
  }

  async function acceptWhisperxCandidate(stem, entry, { notify = true, requireQuality = false, withinOperation = false } = {}) {
    const candidate = entry?.candidate;
    if (!candidate) return;
    const acceptedLine = Number(candidate.line ?? entry?.line);
    const engineLabel = timingStemEngineLabel(candidate.engine);
    const openDraft = view.lineDrafts[String(stem.id)];
    if (!withinOperation && openDraft && timingStemDraftHasNewLines(openDraft.lines)) {
      const reason = timingStemNewLineSaveReason(openDraft.lines);
      if (notify) toast(`${reason} Accepting a candidate would renumber the unsaved draft.`, true);
      return { ok: false, error: reason };
    }
    // One per-stem guard: Accept refuses while generation/collection/refinement runs and vice versa.
    // Auto-accept runs inside the collection's own operation, so it does not take a second guard.
    const ownsOperation = !withinOperation;
    if (ownsOperation) {
      const begun = timingStemBeginOperation(view.operations, stem.id, "accept", { line: acceptedLine });
      if (!begun.ok) {
        if (notify) toast(begun.reason, true);
        return { ok: false, error: begun.reason };
      }
      view.operations = begun.state;
    }
    // Accepting rewrites the SRT the other candidates are bound to, so any open review stops first.
    if (view.audioReview) closeAudioReview();
    setStatus(`Applying the ${engineLabel} candidate for line ${acceptedLine}...`);
    render();
    const refreshErrors = [];
    const raceNotes = [];
    const changes = [];
    let queuedRebind = 0;
    let workingEntry = entry;
    const replacedHistoryEntries = [];
    try {
      // A candidate belongs to the saved cue it was aligned against. A manual line edit (lyric text or
      // start/end) changes that cue, so the prepared crop can neither be re-bound nor applied, and a
      // fresh prepare would write a crop for a line the candidate never saw. Refuse before any prepare
      // and say plainly that a new candidate is required.
      const savedCue = timingStemSavedCue(stem, acceptedLine);
      if (timingStemCandidateCueChanged(candidate, savedCue)) {
        const message = `Line ${acceptedLine}'s saved lyric or timing changed after this ${engineLabel} candidate was ${engineLabel === "Stable-ts" ? "created" : "aligned"}, so it cannot be re-bound or applied. Discard it and refine the line again.`;
        view.whisperxCandidates = timingStemApplyCandidateChanges(view.whisperxCandidates, stem.id, [{
          line: acceptedLine,
          expectedEntry: entry,
          entry: {
            ...entry, ok: true, needsRebind: false, rebindBlocked: true, operationError: message,
          },
        }]);
        setStatus("");
        if (notify) toast(message, true);
        return { ok: false, error: message };
      }
      // An earlier re-prepare failed (or raced another tab) and was recorded as blocked. Clicking Accept
      // again must not start another prepare: the candidate needs a new alignment.
      if (entry.rebindBlocked === true) {
        const message = String(entry.operationError || "").trim()
          || `Line ${acceptedLine}'s ${engineLabel} candidate could not be re-bound to the saved SRT. Discard it and refine the line again.`;
        setStatus("");
        if (notify) toast(message, true);
        return { ok: false, error: message };
      }
      // Lazy rebind: a candidate prepared before another line was accepted is bound to an older SRT.
      // Prepare only this line now, once, preserving its payload and original-range snapshot.
      if (entry.needsRebind === true) {
        setStatus(`Re-preparing line ${acceptedLine} against the updated SRT...`);
        const previousCandidate = candidate;
        let prepared;
        try {
          prepared = await postJson("/vrgdg/music_builder/timing_stems/refine_prepare", {
            project_folder: projectFolder,
            ...timingStemRefinePreparePayload({
              stemId: stem.id,
              line: acceptedLine,
              padding: candidate.padding_seconds,
              expectedSourceHash: candidate.expected_source_hash,
            }),
          }, 120000);
        } catch (error) {
          const message = `Line ${acceptedLine} could not be re-prepared against the updated SRT: ${String(error?.message || error)}. Discard this candidate and refine the line again; Accept will not prepare another crop for it.`;
          // The prepare refused before returning a binding, so there is no fresh crop token to clean up.
          // Keep the candidate reviewable, but do not leave it marked for another automatic re-prepare:
          // retrying cannot repair it and only produced new crops.
          view.whisperxCandidates = timingStemApplyCandidateChanges(view.whisperxCandidates, stem.id, [{
            line: acceptedLine,
            expectedEntry: entry,
            entry: {
              ...entry, ok: true, needsRebind: false, rebindBlocked: true, operationError: message,
            },
          }]);
          setStatus("");
          if (notify) toast(message, true);
          return { ok: false, error: message };
        }
        // New-crop race protection: a newer crop for this line may have displaced the entry while the
        // prepare was in flight. The newer candidate wins; this one is never applied, and the fresh crop
        // the prepare wrote for it is dropped so it cannot leak.
        const current = timingStemCandidateEntryFor(view.whisperxCandidates, stem.id, acceptedLine);
        if (!current || !timingStemSameCandidateEntry(current, entry)) {
          const message = `Line ${acceptedLine} already has a newer ${engineLabel} candidate; the stale candidate was not applied.`;
          const cleanup = await deleteCandidateCrop(stem.id, { line: acceptedLine, candidate: prepared });
          if (cleanup.attempted && !cleanup.deleted) {
            refreshErrors.push(`The unused prepared crop for line ${acceptedLine} could not be removed: ${cleanup.error}`);
          }
          setStatus("");
          if (notify) toast([message, ...refreshErrors].join("\n"), true);
          return { ok: false, error: message };
        }
        let reboundEntry;
        try {
          reboundEntry = timingStemReboundCandidateEntry(entry, prepared);
        } catch (error) {
          // The cue changed while the prepare was in flight (another tab saved it). The new crop is
          // fresh but describes a line this candidate was never aligned against.
          const message = `Line ${acceptedLine}'s saved lyric or timing changed while it was being re-prepared, so this ${engineLabel} candidate no longer matches the saved line. Discard it and refine the line again.`;
          const cleanup = await deleteCandidateCrop(stem.id, { line: acceptedLine, candidate: prepared });
          if (cleanup.attempted && !cleanup.deleted) {
            refreshErrors.push(`The unused prepared crop for line ${acceptedLine} could not be removed: ${cleanup.error}`);
          }
          view.whisperxCandidates = timingStemApplyCandidateChanges(view.whisperxCandidates, stem.id, [{
            line: acceptedLine,
            expectedEntry: entry,
            entry: {
              ...entry, ok: true, needsRebind: false, rebindBlocked: true, operationError: message,
            },
          }]);
          setStatus("");
          if (notify) toast([message, ...refreshErrors].join("\n"), true);
          return { ok: false, error: message };
        }
        workingEntry = reboundEntry;
        view.whisperxCandidates = timingStemApplyCandidateChanges(view.whisperxCandidates, stem.id, [{
          line: acceptedLine,
          expectedEntry: entry,
          entry: workingEntry,
        }]);
        render();
        // The old prepared crop is unbound now; remove it best-effort (never the new one).
        if (previousCandidate && previousCandidate.crop_token !== workingEntry.candidate.crop_token) {
          const cleanup = await deleteCandidateCrop(stem.id, { line: acceptedLine, candidate: previousCandidate });
          if (cleanup.attempted && !cleanup.deleted) {
            refreshErrors.push(`The previous prepared crop for line ${acceptedLine} could not be removed: ${cleanup.error}`);
          }
        }
      }
      const workingCandidate = workingEntry?.candidate;
      if (!workingCandidate) return { ok: false, error: "There is no candidate to apply." };
      const applied = await postJson("/vrgdg/music_builder/timing_stems/refine_apply", {
        project_folder: projectFolder,
        ...timingStemWhisperxAcceptPayload(workingCandidate, {
          requireQuality,
          candidateWarnings: Array.isArray(workingCandidate.warnings) ? workingCandidate.warnings : [],
        }),
      }, 120000);
      // The accepted entry may have been replaced while refine_apply was running. Decide against the
      // store as it is now: the entry this call accepted is kept as accepted history only while it is
      // still the one on that line; a newer candidate is kept, marked for re-prepare, and never marked
      // accepted.
      const acceptance = timingStemAcceptedCandidateChange(view.whisperxCandidates, stem.id, workingEntry, applied);
      const plan = acceptance.plan;
      changes.push(...acceptance.changes);
      if (plan.currentIsAcceptedHistory && plan.currentEntry?.candidate) {
        replacedHistoryEntries.push(plan.currentEntry);
      }
      if (plan.preserveCurrent) {
        raceNotes.push(
          `Line ${acceptedLine} was replaced by a newer candidate while it was being accepted; the newer candidate was kept and marked for re-preparation instead of being discarded, and it is not marked accepted.`,
        );
      }
      const pendingEntries = [...plan.pendingEntries];
      if (plan.preserveCurrent && plan.currentEntry?.candidate) pendingEntries.push(plan.currentEntry);
      // Lazy rebind: the accepted line changed the SRT every surviving candidate is bound to, so mark
      // them. No sibling is prepared here; each line prepares itself once, when it is accepted. That
      // removes the old O(n²) prepare calls and their extra WAV writes. Accepted history is excluded.
      const marks = timingStemRebindMarks(pendingEntries);
      changes.push(...marks);
      queuedRebind = marks.length;
      // Conditional application: a candidate that arrived during the awaits is never overwritten or
      // deleted, because its entry no longer matches the one each change was planned for.
      view.whisperxCandidates = timingStemApplyCandidateChanges(view.whisperxCandidates, stem.id, changes);
      // Older accepted history for this line was just replaced and is no longer displayed. Its crop is
      // review-only, so delete it best-effort now (the new accepted crop is retained).
      const acceptedToken = String(acceptance.acceptedEntry?.candidate?.crop_token || "");
      const staleHistory = replacedHistoryEntries
        .filter((history) => String(history.candidate?.crop_token || "") !== acceptedToken);
      if (staleHistory.length) {
        const cleanup = await deleteCandidateCrops(stem.id, staleHistory, { allowAccepted: true });
        const cleanupMessage = cropCleanupMessage(cleanup);
        if (cleanupMessage) refreshErrors.push(cleanupMessage);
      }
      // The accepted entry stays as history, so its accordion can stay expanded showing "Accepted".
      setStatus("");
      try {
        await loadState();
      } catch (error) {
        // refine_apply already committed. Keep the accepted result and report only the refresh problem.
        refreshErrors.push(`Line ${acceptedLine} was applied, but the panel could not refresh: ${String(error?.message || error)}`);
      }
      const warnings = Array.isArray(applied.warnings) ? applied.warnings : [];
      if (notify) {
        toast(
          `Accepted the ${engineLabel} candidate for line ${acceptedLine}. The timing is still estimated, and any existing approval is stale until you approve it again.`
          + (queuedRebind ? `\n${queuedRebind} other candidate(s) now need re-preparation; each is prepared once, when you accept it. Nothing else was prepared now.` : "")
          + (raceNotes.length ? `\n${raceNotes.join("\n")}` : "")
          + (warnings.length ? `\n${warnings.join("\n")}` : "")
          + (refreshErrors.length ? `\n${refreshErrors.join("\n")}` : ""),
          refreshErrors.length > 0,
        );
      }
      return { ...applied, refresh_errors: refreshErrors };
    } catch (error) {
      setStatus("");
      const raw = String(error?.message || error);
      const message = `The ${engineLabel} candidate for line ${acceptedLine} could not be applied: ${raw}`;
      // Apply failures keep the candidate: it stays reviewable and can be retried. This is not an
      // alignment failure, so it must not become a "no candidate produced" card. A saved-SRT revision
      // mismatch is recoverable by preparing a fresh binding on the next Accept; other errors are not.
      const needsRebind = Boolean(workingEntry?.needsRebind) || timingStemApplyNeedsRebind(raw);
      if (workingEntry) {
        view.whisperxCandidates = timingStemApplyCandidateChanges(view.whisperxCandidates, stem.id, [{
          line: acceptedLine,
          expectedEntry: workingEntry,
          entry: { ...workingEntry, ok: true, needsRebind, operationError: message },
        }]);
      }
      if (notify) toast(message, true);
      return { ok: false, error: message };
    } finally {
      if (ownsOperation) endStemOperation(stem.id);
      render();
    }
  }

  async function rejectWhisperxCandidate(stem, entry) {
    // A running generation/collection/accept/refine is about to rewrite or replace this entry; a
    // discard would race it, so the guard refuses even if a synthetic click bypasses `disabled`.
    if (stemOperationBlocked(stem.id)) {
      toast(`${stemOperationBlockedTitle(stem.id)} The candidate was not discarded.`, true);
      return { removed: false };
    }
    const line = Number(entry?.line ?? entry?.candidate?.line);
    const engineLabel = timingStemEngineLabel(entry?.candidate?.engine);
    if (view.audioReview
      && String(view.audioReview.stemId) === String(stem.id)
      && Number(view.audioReview.line) === line) {
      closeAudioReview();
    }
    const result = timingStemRemoveCandidateIfCurrent(view.whisperxCandidates, stem.id, entry);
    view.whisperxCandidates = result.store;
    // Reject never persists the accordion/log: the discarded candidate (or the newer replacement) is
    // shown collapsed if it comes back.
    view.candidateUi = timingStemCandidateUiForget(view.candidateUi, stem.id, line);
    render();
    if (!result.removed) {
      // A newer candidate replaced this card's entry after it rendered; keep that one.
      toast(`Line ${line} already has a newer ${engineLabel} candidate. The newer candidate was kept, not discarded.`);
      return { removed: false };
    }
    if (entry?.accepted === true) {
      // Accepted history is a record of what was applied. Hiding it never touches the SRT or word
      // timings. Its prepared crop is review-only (render never uses it) and is not displayed any
      // more, so it may be deleted now; a failure is reported without claiming removal.
      toast(`Hid the accepted candidate history for line ${line}. The applied timing is unchanged.`);
      const cleanup = await deleteCandidateCrop(stem.id, entry, { allowAccepted: true });
      if (cleanup.attempted && !cleanup.deleted) {
        toast(
          `The review-only crop for accepted line ${line} could not be removed: ${cleanup.error}. The history entry was still dismissed and the SRT is unchanged.`,
          true,
        );
      }
      return { removed: true, cropDeleted: cleanup.deleted };
    }
    if (entry?.ok === false) {
      toast(`Dismissed the failed alignment for line ${line}. The SRT and word timings were not changed.`);
      return { removed: true, cropDeleted: false };
    }
    toast(`Discarded the ${engineLabel} candidate for line ${line}. The SRT and word timings were not changed.`);
    // The crop is abandoned now. Delete it best-effort; a failure is reported and never claims removal.
    const cleanup = await deleteCandidateCrop(stem.id, entry);
    if (cleanup.attempted && !cleanup.deleted) {
      toast(
        `The prepared crop for line ${line} could not be removed: ${cleanup.error}. The candidate was still discarded and the SRT is unchanged.`,
        true,
      );
    }
    return { removed: true, cropDeleted: cleanup.deleted };
  }

  // Save the complete edited line list against the revision it was read from. The server refuses a stale
  // revision (a generation/refinement/save landed since), so a newer timing is never overwritten. Any
  // surviving candidate was prepared against the old SRT and is only marked for lazy rebind: nothing is
  // re-prepared here, and each line prepares itself once when it is next accepted.
  async function saveStemLines(stem) {
    if (stemOperationBlocked(stem.id)) {
      toast(`${stemOperationBlockedTitle(stem.id)} The edited lines were not saved.`, true);
      return { ok: false };
    }
    const draft = lineDraftFor(stem);
    if (draft.conflict) {
      toast("The saved SRT was changed elsewhere and these edits were not applied to it. Discard the edits before saving.", true);
      return { ok: false };
    }
    // The exact lines and the draft version being saved. Anything edited after this snapshot is a newer
    // change that the save must not report as clean.
    const snapshotVersion = Number(draft.version) || 0;
    const snapshotLines = draft.lines.map((line) => ({ ...line }));
    let payload;
    try {
      payload = timingStemSaveLinesPayload({
        stemId: stem.id,
        expectedSrtHash: draft.hash,
        lines: snapshotLines,
      });
    } catch (error) {
      toast(String(error?.message || error), true);
      return { ok: false };
    }
    // A marker from an earlier committed save that could not be reloaded yet must survive a refused
    // resave; only this attempt's own marker (none exists yet) would be meaningless.
    const hadPendingRebase = Boolean(view.linePendingRebases[String(stem.id)]);
    if (!beginStemOperation(stem.id, "save")) return { ok: false };
    render();
    try {
      setStatus(`Saving ${payload.lines.length} edited timing line(s) for ${stem.label || stem.id}...`);
      let result;
      try {
        result = await postJson("/vrgdg/music_builder/timing_stems/save_lines", {
          project_folder: projectFolder,
          ...payload,
        }, 120000);
      } catch (error) {
        // The save itself failed (validation or a stale revision): reconcile against the saved SRT and
        // keep no marker for a write that did not happen, but never drop an older marker from a save
        // that did commit and is still waiting to be reloaded.
        setStatus("");
        if (!hadPendingRebase) delete view.linePendingRebases[String(stem.id)];
        toast(String(error?.message || error), true);
        try {
          await loadState();
        } catch {
          // The error toast already explains the failure; the draft stays as it was.
        }
        return { ok: false, error: String(error?.message || error) };
      }
      // The saved SRT has a new revision, so every candidate still bound to the old one needs a fresh
      // prepare. Accepted history is a record of what was already applied and is excluded.
      const marks = timingStemRebindMarks(timingStemCandidatesFor(view.whisperxCandidates, stem.id));
      if (marks.length) {
        view.whisperxCandidates = timingStemApplyCandidateChanges(view.whisperxCandidates, stem.id, marks);
      }
      setStatus("");
      // Only a draft that was not edited again while the request was in flight is clean now. A draft
      // edited during the save keeps its edits, and the exact revision the server committed is recorded
      // so the reload can prove the lines it returns are the ones this save stored before merging by index.
      const afterSave = lineDraftFor(stem);
      const afterVersion = Number(afterSave.version) || 0;
      if (afterVersion !== snapshotVersion) {
        view.linePendingRebases[String(stem.id)] = {
          committedHash: String(result?.srt_hash || ""),
          version: afterVersion,
          snapshotLines,
        };
      } else {
        afterSave.dirty = false;
        view.lineDrafts[String(stem.id)] = afterSave;
      }
      // The save is committed from here on. A failed reload must not delete the newer edits or the
      // pending rebase marker: the next successful reload applies them to the committed revision (or
      // reports a conflict).
      let refreshError = "";
      try {
        await loadState();
      } catch (error) {
        refreshError = String(error?.message || error);
      }
      const cueCount = Number(result?.cue_count ?? payload.lines.length);
      const warnings = Array.isArray(result?.manual_warnings) ? result.manual_warnings : [];
      toast(
        `Saved ${cueCount} edited timing line(s) for ${stem.label || stem.id}. The timing is still estimated; review it and approve the timing again.`
        + (marks.length ? `\n${marks.length} candidate(s) were prepared against the old SRT and will be re-prepared once, when each is accepted.` : "")
        + (warnings.length ? `\n${warnings.join("\n")}` : "")
        + (refreshError ? `\nThe lines were saved, but the panel could not reload the timing state: ${refreshError}. Your later edits were kept.` : ""),
        warnings.length > 0 || Boolean(refreshError),
      );
      return { ok: true, result, refreshError };
    } finally {
      endStemOperation(stem.id);
      render();
    }
  }

  // Accepted history is already applied, so an edited range must not run refine_apply again. Build the
  // save request from the CURRENT saved cues plus only this accepted line's new range, then reuse the
  // normal save_lines route (which shifts/scales its words transactionally and enforces the revision
  // guard). Unrelated unsaved draft lines are preserved across the commit, never saved with it.
  async function applyAcceptedCandidateTiming(stem, entry, edited) {
    const line = Number(entry?.line ?? edited?.line);
    const range = edited?.candidate && typeof edited.candidate === "object" ? edited.candidate : null;
    const rawStart = Number(range?.start);
    const rawEnd = Number(range?.end);
    if (!Number.isFinite(rawStart) || !Number.isFinite(rawEnd) || rawEnd <= rawStart) {
      toast("Enter a valid start and end for this accepted line before applying the edit.", true);
      return { ok: false };
    }
    const start = Math.round(rawStart * 1000) / 1000;
    const end = Math.round(rawEnd * 1000) / 1000;
    if (stemOperationBlocked(stem.id)) {
      toast(`${stemOperationBlockedTitle(stem.id)} The edited accepted timing was not saved.`, true);
      return { ok: false };
    }
    const key = String(stem.id);
    const existingDraft = view.lineDrafts[key];
    if (existingDraft && timingStemDraftHasNewLines(existingDraft.lines)) {
      toast(`${timingStemNewLineSaveReason(existingDraft.lines)} Applying an accepted timing edit would renumber the unsaved draft.`, true);
      return { ok: false };
    }
    if (existingDraft?.conflict) {
      toast(
        "The saved SRT was changed elsewhere and this edit was not applied to it. Discard the edits or reload before editing the accepted line again.",
        true,
      );
      return { ok: false };
    }
    // The save request comes from the current saved cues, never from the (possibly dirty) panel draft.
    const saved = timingStemLineDraftFromSrt(stem?.timing?.srt_text || "", String(stem?.timing?.srt_hash || ""));
    const savedLine = saved.lines.find((item) => Number(item.index) === line);
    if (!savedLine) {
      toast(`Line ${line} is no longer in the saved SRT, so the accepted edit was not applied. Reload the timing.`, true);
      return { ok: false };
    }
    // A same-line change (another tab or a refinement) invalidates the historical range even when the SRT
    // hash itself matches. Changes on other lines do not block this edit.
    const acceptedCue = entry?.acceptedCue;
    if (acceptedCue && typeof acceptedCue === "object") {
      const sameLine = String(acceptedCue.text ?? "") === String(savedLine.text ?? "")
        && Math.abs(Number(acceptedCue.start) - Number(savedLine.start)) <= 0.001
        && Math.abs(Number(acceptedCue.end) - Number(savedLine.end)) <= 0.001;
      if (!sameLine) {
        toast(
          `Line ${line} changed since it was accepted (another tab or refinement edited the saved cue), so the historical range was not saved. Review that line again before applying an edit.`,
          true,
        );
        return { ok: false, stale: true };
      }
    }
    const saveLines = saved.lines.map((item) => ({ ...item }));
    const target = saveLines.find((item) => Number(item.index) === line);
    target.start = start;
    target.end = end;
    target.startText = start.toFixed(3);
    target.endText = end.toFixed(3);
    let payload;
    try {
      payload = timingStemSaveLinesPayload({ stemId: stem.id, expectedSrtHash: saved.hash, lines: saveLines });
    } catch (error) {
      toast(String(error?.message || error), true);
      return { ok: false };
    }
    const existingVersion = existingDraft ? Number(existingDraft.version) || 0 : 0;
    // Stop review edits before the request starts: the review is rebuilt from the committed range on
    // success, so no later edit can be overwritten by this request's start/end.
    if (view.audioReview) closeAudioReview();
    if (!beginStemOperation(stem.id, "save")) return { ok: false };
    render();
    try {
      setStatus(`Saving the edited accepted timing for line ${line}...`);
      let result;
      try {
        result = await postJson("/vrgdg/music_builder/timing_stems/save_lines", {
          project_folder: projectFolder,
          ...payload,
        }, 120000);
      } catch (error) {
        setStatus("");
        toast(String(error?.message || error), true);
        try {
          await loadState();
        } catch {
          // The error toast already explains the failure.
        }
        return { ok: false, error: String(error?.message || error) };
      }
      // Preserve unrelated draft edits on the committed revision. Updating the accepted line first means
      // the rebase does not treat it as a post-save edit and revert it to the historical range.
      const committedHash = String(result?.srt_hash || "");
      if (existingDraft) {
        const draftLine = existingDraft.lines.find((item) => Number(item.index) === line);
        if (draftLine) {
          draftLine.start = start;
          draftLine.end = end;
          draftLine.startText = start.toFixed(3);
          draftLine.endText = end.toFixed(3);
        }
        existingDraft.version = existingVersion + 1;
        view.linePendingRebases[key] = { committedHash, version: existingDraft.version, snapshotLines: saveLines };
        view.lineDrafts[key] = existingDraft;
      }
      // Surviving candidates prepared against the old SRT need a lazy rebind; accepted history is excluded.
      const marks = timingStemRebindMarks(timingStemCandidatesFor(view.whisperxCandidates, stem.id));
      if (marks.length) {
        view.whisperxCandidates = timingStemApplyCandidateChanges(view.whisperxCandidates, stem.id, marks);
      }
      // Keep the accepted history entry, at the committed range, with a Cancel snapshot of that range.
      if (entry?.candidate && typeof entry.candidate === "object") {
        entry.candidate.candidate = { start, end };
        if (entry.applied && typeof entry.applied === "object") {
          entry.applied.refined = { start, end };
        }
        entry.acceptedCue = {
          start,
          end,
          text: String(entry.candidate.reference_lyric || entry.candidate.expected_cue?.text || savedLine.text || ""),
        };
        entry.audioReviewOriginal = timingStemAcceptedAudioReviewSnapshot(entry.candidate, entry.applied);
      }
      setStatus("");
      let refreshError = "";
      try {
        await loadState();
      } catch (error) {
        refreshError = String(error?.message || error);
      }
      toast(
        `Saved the edited timing for accepted line ${line}: ${start.toFixed(3)}-${end.toFixed(3)}s. The entry stays accepted history; the timing is still estimated.`
        + (refreshError ? `\nThe range was saved, but the panel could not reload the timing state: ${refreshError}.` : ""),
        Boolean(refreshError),
      );
      return { ok: true, result, refreshError };
    } finally {
      endStemOperation(stem.id);
      render();
    }
  }

  // Export is a plain client-side download of the current saved SRT, with a filename that names the stem.
  // It never applies scenes, starts a render or writes anything server-side.
  function exportStemSrt(stem) {
    if (stemOperationBlocked(stem.id)) {
      toast(`${stemOperationBlockedTitle(stem.id)} The SRT was not exported.`, true);
      return false;
    }
    const plan = timingSrtExportPlan(stem);
    if (!plan.text.trim()) {
      toast("There is no saved SRT to export yet. Generate or save the timing lines first.", true);
      return false;
    }
    try {
      const blob = new Blob([plan.text], { type: "application/x-subrip;charset=utf-8" });
      const url = URL.createObjectURL(blob);
      const anchor = document.createElement("a");
      anchor.href = url;
      anchor.download = plan.fileName;
      anchor.style.display = "none";
      (document.body || document.documentElement).append(anchor);
      anchor.click();
      anchor.remove();
      if (typeof setTimeout === "function") {
        setTimeout(() => {
          try {
            URL.revokeObjectURL(url);
          } catch {
            // The download already started; revoking is best-effort.
          }
        }, 0);
      }
      toast(`Exported the current saved SRT as ${plan.fileName}. Scenes, timing and renders were not changed.`);
      return true;
    } catch (error) {
      toast(`The SRT could not be exported: ${String(error?.message || error)}. The saved timing is unchanged.`, true);
      return false;
    }
  }

  async function approve(defaultStemId, lineOverrides) {
    try {
      const overrides = resolveLineSourceOverrides(view.data?.stems || [], defaultStemId, lineOverrides, timingCueCount((view.data?.stems || []).find((stem) => String(stem.id) === String(defaultStemId))));
      const result = await postJson("/vrgdg/music_builder/timing_stems/approve", {
        project_folder: projectFolder,
        stem_id: defaultStemId,
        line_sources: overrides,
        audio_path: getAudioPath(),
        main_audio_duration_seconds: getDuration(),
      });
      view.defaultStemId = defaultStemId;
      view.lineOverrides = overrides;
      view.preview = null;
      await loadState();
      const conflicts = Array.isArray(result.conflicts) ? result.conflicts : [];
      toast(
        `Approved ${result.cue_count || 0} estimated timed line(s).`
        + (conflicts.length ? `\n${conflicts.length} cue boundary(ies) cut a timed word; review the conflicts before applying.` : ""),
        false,
      );
    } catch (error) {
      toast(String(error?.message || error), true);
    }
  }

  async function previewApply(mode) {
    try {
      const preview = await postJson("/vrgdg/music_builder/timing_stems/preview_apply", {
        project_folder: projectFolder,
        mode,
        segments: getSegments(),
        overlay_segments: getOverlaySegments(),
        audio_path: getAudioPath(),
        main_audio_duration_seconds: getDuration(),
      });
      view.preview = preview;
      view.applyConfirm = false;
      view.acknowledgeConflicts = false;
      view.acknowledgeOverlays = false;
      view.acknowledgeInvalidatedVideos = false;
      setStatus("");
      render();
    } catch (error) {
      view.preview = null;
      render();
      toast(String(error?.message || error), true);
    }
  }

  async function applyPreview(mode) {
    try {
      const result = await postJson("/vrgdg/music_builder/timing_stems/apply", {
        project_folder: projectFolder,
        mode,
        segments: getSegments(),
        overlay_segments: getOverlaySegments(),
        audio_path: getAudioPath(),
        main_audio_duration_seconds: getDuration(),
        confirm: true,
        acknowledge_replace: view.applyConfirm,
        acknowledge_conflicts: view.acknowledgeConflicts,
        acknowledge_overlays: view.acknowledgeOverlays,
        acknowledge_invalidated_videos: view.acknowledgeInvalidatedVideos,
      }, 120000);
      await applyTiming(result, { mode });
      view.preview = null;
      setStatus("");
      await loadState();
      toast(
        `${mode === "create" ? "Created" : "Realigned"} ${result.scene_count || result.cue_count || 0} scene(s) from the approved timing. `
        + (mode === "realign"
          ? "Scene content and the main audio were not changed; overlay clips stay in place."
          : "The main audio was not changed."),
        false,
      );
    } catch (error) {
      toast(String(error?.message || error), true);
    }
  }

  function render() {
    ensureCandidateAccordionStyles();
    // The review panel is moved out of the old DOM first so routine renders never restart its audio
    // download or playback. A review whose candidate is gone is destroyed before the rebuild.
    if (view.audioReviewController && typeof view.audioReviewController.detach === "function") {
      view.audioReviewController.detach();
    }
    if (view.audioReview) {
      const entry = audioReviewEntry(view.audioReview.stemId, view.audioReview.line);
      if (!entry) {
        closeAudioReview();
      } else if (view.audioReviewController
        && typeof view.audioReviewController.getCandidate === "function"
        && view.audioReviewController.getCandidate() !== entry.candidate) {
        // The same line was re-prepared or replaced: the old controller belongs to another candidate.
        destroyAudioReviewController();
      }
    }
    body.replaceChildren();
    // Focus target for the render that follows an Add/Remove line: the new lyric field, or the row that
    // took the removed line's place. Captured while the DOM is built and focused after it is connected.
    let pendingFocusElement = null;
    // Stems that disappeared or whose audio changed lose their editor before the new DOM is built.
    pruneVisualEditors();
    const data = view.data || {};
    const whisperxState = data.whisperx && typeof data.whisperx === "object" ? data.whisperx : {};
    const whisperxAvailable = whisperxState.available !== false;
    const whisperxAvailabilityNote = whisperxAvailable
      ? `WhisperX ${whisperxState.version ? `${whisperxState.version} ` : ""}is available; alignment model ${whisperxState.alignment_model || TIMING_STEM_WHISPERX_ALIGNMENT_MODEL} on ${whisperxState.device || "cpu"}. The first use downloads the model.`
      : `WhisperX is not installed, so WhisperX candidates are unavailable. ${whisperxState.install_hint || "pip install --no-deps whisperx==3.8.6 nltk"}`;
    const refinementEngineOptions = TIMING_STEM_REFINEMENT_ENGINES.map((engine) => (
      engine.value === TIMING_STEM_WHISPERX_ENGINE && !whisperxAvailable
        ? { value: engine.value, label: `${engine.label} — not installed` }
        : engine
    ));
    body.append(note(
      `${TIMING_STEM_ESTIMATED_NOTE}\nThe main project audio stays the render and final-mux source. `
      + "Adding a stem, generating timing or applying it never replaces the main audio, and existing scene prompts, references and media are kept.",
    ));

    if (data.approval) {
      const approval = data.approval;
      const conflicts = Array.isArray(approval.conflicts) ? approval.conflicts : [];
      body.append(section("Approved timing", [
        note(
          `${approval.cue_count || 0} timed line(s), estimated timing, approved. `
          + (approval.line_sources && Object.keys(approval.line_sources).length
            ? `${Object.keys(approval.line_sources).length} line(s) come from another stem.`
            : "Every line comes from the default stem."),
        ),
        conflicts.length ? note(`${conflicts.length} approved cue boundary(ies) cut through a timed word. They are shown again before applying.`, "warn") : note("No word-splitting conflicts were found in the approved timing."),
        ...(approval.stale ? [note(`This approval is stale: ${approval.stale_reason || "a stem's timing changed after approval"}. Approve the timing again before applying.`, "warn")] : []),
      ]));
    }

    // Add a stem
    const labelInput = makeInput("");
    labelInput.placeholder = "e.g. Lead vocal";
    const roleSelect = makeSelect(TIMING_STEM_ROLES.map((role) => ({ value: role.value, label: role.label })), "lead_vocal");
    const sources = Array.isArray(data.available_sources) ? data.available_sources : [];
    const sourceSelect = makeSelect(
      [{ value: "", label: "Upload a new audio file..." }, ...sources.map((source) => ({ value: source.path, label: `${source.name} (${source.kind === "project_stem" ? "project stem" : "project audio"})` }))],
      "",
    );
    const fileInput = makeInput("", "file");
    fileInput.accept = "audio/*";
    fileInput.style.display = sources.length ? "none" : "block";
    sourceSelect.addEventListener("change", () => {
      fileInput.style.display = sourceSelect.value ? "none" : "block";
    });
    const replaceControl = makeCheckbox("Replace an existing stem with the same label and role", false);
    const replaceCheckbox = replaceControl.input;
    const addButton = makeButton("Add timing stem", "primary");
    addButton.onclick = async () => {
      addButton.disabled = true;
      try {
        const sourcePath = String(sourceSelect.value || "").trim();
        if (sourcePath) {
          await addStem(timingStemUploadPayload({ label: labelInput.value, role: roleSelect.value, sourcePath, replace: replaceCheckbox.checked }));
          return;
        }
        const file = fileInput.files && fileInput.files[0];
        if (!file) throw new Error("Choose a stem audio file first.");
        const dataUrl = await new Promise((resolve, reject) => {
          const reader = new FileReader();
          reader.onload = () => resolve(String(reader.result || ""));
          reader.onerror = () => reject(new Error("Could not read the stem audio file."));
          reader.readAsDataURL(file);
        });
        await addStem(timingStemUploadPayload({
          label: labelInput.value || file.name.replace(/\.[^.]+$/, ""),
          role: roleSelect.value,
          fileName: file.name,
          dataUrl,
          replace: replaceCheckbox.checked,
        }));
      } catch (error) {
        toast(String(error?.message || error), true);
      } finally {
        addButton.disabled = false;
      }
    };
    const addRow = document.createElement("div");
    addRow.style.cssText = "display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:8px;";
    addRow.append(makeField("Stem label", labelInput), makeField("Role", roleSelect));
    body.append(section("Add a timing stem", [addRow, makeField("Use audio already in the project", sourceSelect), fileInput, replaceControl.wrapper, addButton]));

    // Reference lyrics, shared by every stem. The lyrics and Whisper model stay in the main flow; the
    // optional auto-refine/VAD/gap settings and their long notes are grouped into one collapsed
    // disclosure so the primary path (paste lyrics, choose model, generate) stays usable.
    const lyricsArea = textarea(view.lyrics, 6);
    lyricsArea.placeholder = "Paste the same reference lyrics used for the song's lyric timing.";
    lyricsArea.addEventListener("input", () => { view.lyrics = lyricsArea.value; });
    const modelSelect = makeSelect(TIMING_STEM_MODEL_OPTIONS.map((name) => ({ value: name, label: name })), view.modelName);
    modelSelect.addEventListener("change", () => {
      view.modelName = modelSelect.value || TIMING_STEM_MODEL;
      void persistTimingSettings();
    });
    const autoRefineAfterGenerationControl = makeCheckbox(
      "Auto-refine all lines with WhisperX after generation (quality-gated)",
      view.autoRefineAfterGeneration,
    );
    autoRefineAfterGenerationControl.input.addEventListener("change", () => {
      view.autoRefineAfterGeneration = autoRefineAfterGenerationControl.input.checked;
      void persistTimingSettings();
    });
    const gapControl = makeCheckbox("Adjust gap timings with Stable-ts (optional)", view.adjustGaps);
    gapControl.input.addEventListener("change", () => {
      view.adjustGaps = gapControl.input.checked;
      void persistTimingSettings();
    });
    const vadGuidedControl = makeCheckbox(
      "Use VAD/energy-guided crop selection for WhisperX",
      view.vadGuidedWhisperx,
    );
    vadGuidedControl.input.addEventListener("change", () => {
      view.vadGuidedWhisperx = vadGuidedControl.input.checked;
      void persistTimingSettings();
    });
    const gapThresholdInput = makeInput(String(view.gapDurationThreshold), "number");
    gapThresholdInput.min = "0";
    gapThresholdInput.max = "1";
    gapThresholdInput.step = "0.05";
    const readGapThreshold = () => {
      const number = Number(gapThresholdInput.value);
      view.gapDurationThreshold = Number.isFinite(number) ? Math.min(1, Math.max(0, number)) : TIMING_STEM_GAP_DEFAULT_THRESHOLD;
    };
    // Typing updates the panel only; the save happens on change/blur instead of on every keystroke.
    gapThresholdInput.addEventListener("input", readGapThreshold);
    gapThresholdInput.addEventListener("change", () => {
      readGapThreshold();
      void persistTimingSettings();
    });
    const gapOneSectionControl = makeCheckbox("Use one nonspeech section per gap", view.gapOneSection);
    gapOneSectionControl.input.addEventListener("change", () => {
      view.gapOneSection = gapOneSectionControl.input.checked;
      void persistTimingSettings();
    });
    const timingSettings = disclosure("Timing settings", [
      autoRefineAfterGenerationControl.wrapper,
      note(
        "When auto-refinement is enabled, Generate timing also aligns every saved line with WhisperX using 0.5 s padding. "
        + "Only candidates that pass the quality gate are auto-accepted before the next line is prepared; low-confidence candidates are held in the panel for manual Accept or Reject "
        + "and their generated cues stay unchanged. Failures keep the generated cue and are reported. "
        + "Not every line is guaranteed to improve. The result remains estimated and requires review/reapproval; no scenes are applied or rendered."
      ),
      vadGuidedControl.wrapper,
      note(
        "VAD guidance is off by default and affects manual candidates and both auto paths when enabled. "
        + "Silero VAD (CPU) analyses the unchanged prepared crop, then WhisperX aligns only the most likely vocal region plus a small context pad; word times stay relative to the original crop. "
        + "It is conservative: several similarly overlapping regions, no detected speech, weak detection or no clear nearest region mark the selection uncertain, the full original crop is aligned, "
        + "and the candidate is never auto-accepted. Silero can be wrong on singing, so review every candidate. "
        + "The first use needs the optional Silero VAD package and downloads its small model; install with --no-deps to keep the existing torch stack."
      ),
      // Stable-ts gap adjustment is legacy/experimental beside WhisperX/VAD, not a recommended peer.
      disclosure("Legacy / experimental settings", [
        gapControl.wrapper,
        makeField("Gap adjustment duration threshold (0-1)", gapThresholdInput),
        gapOneSectionControl.wrapper,
        note(
          "Gap adjustment replaces segment timestamps with detected nonspeech sections and stays an estimate, never exact. "
          + "It is off by default, changes only the next generation or refinement, and is never applied to timing that already exists.",
        ),
      ]),
      note(
        "Every stem is transcribed with the same reference lyrics so its lines can be approved line by line. "
        + "The model and gap adjustment change only the next generation or refinement; each saved result keeps its own settings.",
      ),
    ]);
    body.append(section("Reference lyrics for timing", [
      lyricsArea,
      makeField("Whisper model", modelSelect),
      timingSettings,
    ]));

    // Stems
    const stems = Array.isArray(data.stems) ? data.stems : [];
    const stemChildren = [];
    // A "Timing lines" click scrolls to that stem's unified list once this render is in the DOM.
    let pendingScroll = null;
    // Waveform/keyboard/detail selection likewise reveals its highlighted row once the list is connected.
    let pendingLineScroll = null;
    if (!stems.length) {
      stemChildren.push(note("No timing stems yet. Nothing about the current project changes until you add one."));
    }
    for (const stem of stems) {
      const badge = timingStemBadge(stem);
      const row = document.createElement("div");
      row.style.cssText = "border:1px solid #334155;border-radius:7px;background:#0b1220;padding:8px 10px;display:flex;flex-direction:column;gap:6px;";
      const title = document.createElement("div");
      title.textContent = timingStemRowText(stem);
      title.style.cssText = `font-size:12px;font-weight:700;color:${badge.tone === "error" ? "#fecaca" : badge.tone === "approved" ? "#bbf7d0" : "#e2e8f0"};`;
      const path = note(String(stem.file_path || ""));
      row.append(title, path);
      if (stem.last_error) row.append(note(`Last generation error: ${stem.last_error}`, "error"));
      // Accumulated timing warnings are kept together in one collapsed disclosure so a stem with many
      // warnings does not push the actions off-screen. The badge already carries the error/stale tone.
      const stemWarnings = [];
      if (stem.timing?.stale) stemWarnings.push("This stem's audio changed after its timing was generated, so the timing is stale.");
      if (timingStemNeedsRegeneration(stem) && stem.timing) stemWarnings.push("Approval is disabled until this stem's timing is generated again.");
      if (Array.isArray(stem.timing?.warnings)) {
        stem.timing.warnings.forEach((warning) => stemWarnings.push(String(warning)));
      }
      if (stemWarnings.length) {
        row.append(disclosure(`Timing warnings (${stemWarnings.length})`, [
          ...stemWarnings.map((warning) => note(warning, "warn")),
        ], { tone: "warn" }));
      }
      const actions = document.createElement("div");
      actions.style.cssText = "display:flex;gap:6px;flex-wrap:wrap;";
      const generate = makeButton(stem.timing ? "Generate timing again" : "Generate timing", "primary");
      const generateBlocked = stemOperationBlocked(stem.id);
      generate.disabled = generateBlocked;
      generate.title = generateBlocked
        ? `${stemOperationBlockedTitle(stem.id)} Generate timing cannot start until it finishes.`
        : "Build an estimated SRT for this stem with Stable-ts. The main audio is not changed.";
      generate.onclick = () => generateTiming(stem);
      actions.append(generate);
      if (stem.timing) {
        const timingLines = makeButton("Timing lines");
        timingLines.title = "Open the saved timing lines: edit lyric text and ranges, refine one or selected lines, then save or export the SRT.";
        timingLines.onclick = () => {
          view.focusLinesStemId = String(stem.id);
          render();
        };
        const approveThis = makeButton("Approve as default source");
        approveThis.disabled = timingStemNeedsRegeneration(stem);
        approveThis.title = approveThis.disabled
          ? "Generate this stem's timing again before approving it."
          : "Approve this stem as the default timing source.";
        approveThis.onclick = () => approve(String(stem.id), view.lineOverrides);
        actions.append(timingLines, approveThis);
      }
      row.append(actions);
      if (stem.timing) {
        // One unified list replaces both the whole-SRT textarea and the separate "Refine selected
        // lines" panel: every saved cue is a row, refinement starts from the row or the toolbar, and
        // the toolbar saves or exports the SRT.
        const draft = lineDraftFor(stem);
        const lineCount = draft.lines.length;
        view.lineUi = timingStemLineUiSync(view.lineUi, stem.id, lineCount);
        const stemBusyOperation = stemOperation(stem.id);
        const stemCandidateBlocked = Boolean(stemBusyOperation) || view.operations.clear;
        const stemCandidateBlockedTitle = stemOperationBlockedTitle(stem.id);
        // Candidates address saved 1-based lines. While the draft holds an unsaved added line the list
        // numbers may not match the saved SRT, so every candidate mutation waits for Save SRT (or the
        // removal of the new line). Draft-only editing and Save SRT itself stay available.
        const newLineReason = timingStemNewLineSaveReason(draft.lines);
        const candidateMutationBlocked = stemCandidateBlocked || Boolean(newLineReason);
        const candidateMutationTitle = newLineReason || stemCandidateBlockedTitle;
        const whisperxMode = view.refineEngine === TIMING_STEM_WHISPERX_ENGINE;
        const regenerating = timingStemNeedsRegeneration(stem);
        const selection = lineSelectionFor(stem);
        for (const value of [...selection]) {
          if (Number(value) < 1 || Number(value) > lineCount) selection.delete(Number(value));
        }
        const selectedLines = timingStemSelectedLineNumbers(selection, lineCount);

        const engineSelect = makeSelect(refinementEngineOptions, view.refineEngine);
        engineSelect.addEventListener("change", () => {
          view.refineEngine = normalizeRefinementEngine(engineSelect.value);
          void persistTimingSettings();
          render();
        });
        const refinePaddingInput = makeInput(String(view.refinePadding), "number");
        refinePaddingInput.min = String(TIMING_STEM_REFINE_MIN_PADDING);
        refinePaddingInput.max = String(TIMING_STEM_REFINE_MAX_PADDING);
        refinePaddingInput.step = "0.05";
        const readRefinePadding = () => { view.refinePadding = refinePaddingSeconds(refinePaddingInput.value); };
        // Typing updates the panel only; the save happens on change/blur instead of on every keystroke.
        refinePaddingInput.addEventListener("input", readRefinePadding);
        refinePaddingInput.addEventListener("change", () => {
          readRefinePadding();
          void persistTimingSettings();
        });
        const refineGapControl = makeCheckbox("Adjust gap timings during refinement (optional)", view.refineAdjustGaps);
        refineGapControl.input.addEventListener("change", () => {
          view.refineAdjustGaps = refineGapControl.input.checked;
          void persistTimingSettings();
        });
        const autoAcceptControl = makeCheckbox("Auto-accept quality-passing WhisperX candidates after getting them", view.autoAcceptWhisperx);
        autoAcceptControl.input.addEventListener("change", () => {
          view.autoAcceptWhisperx = autoAcceptControl.input.checked;
          void persistTimingSettings();
          render();
        });

        // Refinement aligns the *saved* SRT, so unsaved line edits must be saved first. The same guard
        // keeps a generation/accept/refine/clear from overlapping a second refinement.
        const refineBlockedReason = () => {
          if (regenerating) return "Generate this stem's timing again before refining its lines.";
          if (draft.conflict) return "The saved SRT changed elsewhere and these edits were not applied to it. Discard the edits before refining.";
          if (timingStemDraftHasNewLines(draft.lines)) return timingStemNewLineSaveReason(draft.lines);
          if (draft.dirty) return "Save the edited lines first: refinement aligns the saved SRT, not the unsaved edits.";
          if (stemCandidateBlocked) return stemCandidateBlockedTitle;
          if (!selectedLines.length) return "Select one or more saved lines to refine.";
          return "";
        };
        const refineTitle = whisperxMode
          ? "Align the selected saved lines on padded crops and show review candidates. Nothing is applied."
          : "Create Stable-ts review candidates from padded crops of the selected saved lines. Nothing is applied until you Accept each candidate.";
        // Disabled states depend on whether the draft is dirty; an input event updates them in place so
        // typing never re-renders (and never steals focus).
        const guardRefresh = [];
        const refineSelected = makeButton("Refine selected", "primary");
        refineSelected.disabled = Boolean(refineBlockedReason());
        refineSelected.title = refineBlockedReason() || refineTitle;
        guardRefresh.push({ button: refineSelected, title: refineTitle, reason: refineBlockedReason });
        refineSelected.onclick = async () => {
          if (stemCandidateBlocked) { toast(`${stemCandidateBlockedTitle} Refinement cannot start now.`, true); return; }
          if (timingStemDraftHasNewLines(draft.lines)) { toast(timingStemNewLineSaveReason(draft.lines), true); return; }
          if (draft.dirty) { toast("Save the edited lines first: refinement aligns the saved SRT.", true); return; }
          const lines = timingStemSelectedLineNumbers(lineSelectionFor(stem), lineCount);
          if (!lines.length) { toast("Choose one or more saved lines to refine.", true); return; }
          const padding = refinePaddingSeconds(refinePaddingInput.value);
          view.refinePadding = padding;
          if (whisperxMode) await runWhisperxCandidates(stem, lines, padding, autoAcceptControl.input.checked);
          else await runRefineSelection(stem, lines, padding, refineGapControl.input.checked);
        };

        const selectAll = makeButton("Select all");
        selectAll.disabled = stemCandidateBlocked || !lineCount;
        selectAll.onclick = () => {
          const next = new Set();
          for (const line of lineDraftFor(stem).lines) next.add(Number(line.index));
          view.lineSelection[String(stem.id)] = next;
          render();
        };
        const clearSelection = makeButton("Clear");
        clearSelection.disabled = stemCandidateBlocked || !selectedLines.length;
        clearSelection.title = "Clear the line selection.";
        clearSelection.onclick = () => {
          view.lineSelection[String(stem.id)] = new Set();
          render();
        };
        const selectionNote = document.createElement("span");
        selectionNote.textContent = `${selectedLines.length} of ${lineCount} line(s) selected`;
        selectionNote.style.cssText = "font-size:12px;color:#a1a1aa;";

        const saveButton = makeButton("Save SRT", "primary");
        saveButton.disabled = stemCandidateBlocked || Boolean(draft.conflict);
        saveButton.title = draft.conflict
          ? "The saved SRT changed elsewhere after this save, so these edits cannot be saved over it. Use Discard edits to load the saved lines."
          : saveButton.disabled
            ? stemCandidateBlockedTitle
            : "Save the complete edited line list against the SRT revision these lines were read from. A newer generation or refinement is never overwritten.";
        saveButton.onclick = () => { void saveStemLines(stem); };
        const exportButton = makeButton("Export SRT");
        exportButton.disabled = stemCandidateBlocked;
        exportButton.title = exportButton.disabled
          ? stemCandidateBlockedTitle
          : "Download the current saved SRT as a file. Scenes and renders are not changed.";
        exportButton.onclick = () => { exportStemSrt(stem); };

        const draftNotice = note("", "warn");
        draftNotice.style.display = "none";
        let conflictNotice = null;
        const selectionRow = document.createElement("div");
        selectionRow.style.cssText = "display:flex;gap:6px;flex-wrap:wrap;align-items:center;";
        selectionRow.append(selectAll, clearSelection, selectionNote);
        const engineRow = document.createElement("div");
        engineRow.style.cssText = "display:grid;grid-template-columns:minmax(0,0.9fr) minmax(0,1.1fr);gap:8px;";
        engineRow.append(makeField("Refinement engine", engineSelect), makeField("Padding (0.25-1.0 s)", refinePaddingInput));
        const actionRow = document.createElement("div");
        actionRow.style.cssText = "display:flex;gap:6px;flex-wrap:wrap;align-items:center;";
        actionRow.append(refineSelected, saveButton, exportButton);
        if (draft.conflict) {
          // The reload showed a revision this save did not store, so the edits cannot be merged. Keep
          // them visible and give an explicit, server-free way to drop them for the saved lines.
          const discardEdits = makeButton("Discard edits");
          discardEdits.title = "Drop these unsaved line edits and show the current saved lines. Nothing is written to the server.";
          discardEdits.onclick = () => { discardLineDraft(stem); };
          actionRow.append(discardEdits);
          const committed = String(draft.conflict.committedHash || "");
          const loaded = String(draft.conflict.loadedHash || "");
          conflictNotice = note(
            "The saved SRT was changed somewhere else after this save, so your unsaved line edits were kept "
            + "but were not applied to that other revision "
            + `(saved revision ${committed ? committed.slice(0, 8) : "unknown"}, now ${loaded ? loaded.slice(0, 8) : "unknown"}). `
            + "Copy your edits out if you need them, then use Discard edits to load the saved lines.",
            "error",
          );
        }
        const toolbarRows = [
          selectionRow,
          engineRow,
          ...(whisperxMode
            ? [autoAcceptControl.wrapper]
            // Stable-ts gap adjustment is legacy/experimental beside an alignment engine: it stays out
            // of the primary path inside its own collapsed disclosure.
            : [disclosure("Legacy / experimental settings", [
              refineGapControl.wrapper,
              note(
                "Gap adjustment replaces segment timestamps with detected nonspeech sections. It is "
                + "off by default, applies only to this refinement, and is still an estimate.",
              ),
            ])]),
          actionRow,
        ];
        const draftProblems = timingStemLineDraftProblems(draft.lines);
        if (draftProblems.length) toolbarRows.push(note(draftProblems.join("\n"), "error"));
        if (conflictNotice) toolbarRows.push(conflictNotice);
        toolbarRows.push(draftNotice);
        if (whisperxMode) toolbarRows.push(note(TIMING_STEM_WHISPERX_NOTE, "muted"));
        if (whisperxMode && !whisperxAvailable) toolbarRows.push(note(whisperxAvailabilityNote, "warn"));
        const refineResults = view.refineResults[String(stem.id)];
        if (Array.isArray(refineResults) && refineResults.length) {
          refineResults.forEach((result) => {
            if (result && result.ok) {
              toolbarRows.push(note(timingStemRefineNotice(result).join("\n"), (Array.isArray(result.conflicts) && result.conflicts.length) ? "warn" : "muted"));
            } else if (result) {
              toolbarRows.push(note(`Line ${result.line} was not refined: ${result.error || "unknown error"}`, "error"));
            }
          });
        }

        const candidateEntries = timingStemCandidatesFor(view.whisperxCandidates, stem.id);
        // Reconcile the candidate accordion/log state with what this render actually shows: a gone
        // candidate is dropped, a candidate replaced by a new crop starts collapsed, and an intentional
        // expansion or open log survives routine renders. Nothing here restarts audio.
        view.candidateUi = timingStemCandidateUiSync(view.candidateUi, stem.id, candidateEntries);
        const candidateAccordions = [];
        const orphanBody = document.createElement("div");
        orphanBody.style.cssText = "display:flex;flex-direction:column;gap:6px;";
        const candidateReviewLine = view.audioReview && String(view.audioReview.stemId) === String(stem.id)
          ? Number(view.audioReview.line) : 0;
        const reviewEntry = candidateReviewLine
          ? candidateEntries.find((entry) => entry?.ok !== false
            && Number(entry?.line ?? entry?.candidate?.line) === candidateReviewLine)
          : null;
        if (reviewEntry) {
          // The inline reviewer lives inside its expanded line and candidate, so both are open.
          view.candidateUi = timingStemCandidateUiOpen(view.candidateUi, stem.id, candidateReviewLine);
        }

        // The saved lines as a compact selectable list beside the waveform. This is the accessible,
        // non-waveform path: every cue is a button (keyboard reachable), its checkbox drives batch
        // refinement, and its status is the same state the waveform colour shows. It is a list, not an
        // accordion: the selected line's fields, refine action and candidates live in the single detail
        // panel below, so only one editor is ever on screen.
        const selectedLine = (() => {
          if (candidateReviewLine && draft.lines.some((line) => Number(line.index) === candidateReviewLine)) {
            // The audio review belongs to one line; keep that line selected so its card (and the live
            // controller inside it) is in the detail panel rather than a collapsed group.
            view.lineUi = timingStemLineUiOpen(view.lineUi, stem.id, candidateReviewLine);
            return candidateReviewLine;
          }
          const open = draft.lines.find((line) => timingStemLineUiIsOpen(view.lineUi, stem.id, line.index));
          if (open) return Number(open.index);
          const first = draft.lines.length ? Number(draft.lines[0].index) : 0;
          if (first) view.lineUi = timingStemLineUiOpen(view.lineUi, stem.id, first);
          return first;
        })();
        const lineStates = {};
        const lineRows = [];
        draft.lines.forEach((line) => {
          const index = Number(line.index);
          const status = timingStemDraftLineStatus(line, timingStemCandidateEntryFor(view.whisperxCandidates, stem.id, index));
          lineStates[index] = status.status;
          const start = Number(line.start);
          const end = Number(line.end);
          const rangeText = Number.isFinite(start) && Number.isFinite(end)
            ? `${start.toFixed(3)}-${end.toFixed(3)}s`
            : "Time range unavailable";
          const row = document.createElement("div");
          row.className = "vrgdg-timing-line";
          row.dataset.lineIndex = String(index);
          if (index === selectedLine) row.dataset.selected = "true";
          row.style.cssText = "display:flex;align-items:center;gap:6px;";
          const summaryRow = document.createElement("div");
          summaryRow.className = "vrgdg-timing-line-summary";
          summaryRow.setAttribute("role", "button");
          summaryRow.tabIndex = 0;
          summaryRow.setAttribute("aria-pressed", index === selectedLine ? "true" : "false");
          summaryRow.setAttribute("aria-label", `Line ${index}, ${rangeText}, ${status.text}. Select this line for editing.`);
          summaryRow.style.cssText = `flex:1 1 auto;display:flex;flex-wrap:wrap;align-items:baseline;gap:4px 10px;padding:5px 7px;border:1px solid ${index === selectedLine ? "#38bdf8" : "#334155"};border-radius:6px;background:${index === selectedLine ? "#0f2233" : "#0b1220"};cursor:pointer;font-size:12px;line-height:1.4;color:#e2e8f0;`;
          const selectControl = makeCheckbox("", selection.has(index));
          selectControl.wrapper.style.cssText = "display:flex;align-items:center;gap:0;";
          selectControl.input.setAttribute("aria-label", `Select line ${index} for refinement`);
          selectControl.input.title = `Select line ${index} for refinement`;
          // The checkbox selects the line for a batch refinement; it must not also select the line.
          selectControl.input.addEventListener("click", (event) => { event.stopPropagation?.(); });
          selectControl.input.addEventListener("change", () => {
            const next = lineSelectionFor(stem);
            if (selectControl.input.checked) next.add(index);
            else next.delete(index);
            view.lineSelection[String(stem.id)] = next;
            render();
          });
          const indexEl = document.createElement("span");
          indexEl.className = "vrgdg-timing-line-index";
          indexEl.textContent = `Line ${index}`;
          const lyricEl = document.createElement("span");
          lyricEl.className = "vrgdg-timing-line-lyric";
          lyricEl.textContent = String(line.text || "").trim() || "(no lyric text)";
          lyricEl.title = lyricEl.textContent;
          const rangeEl = document.createElement("span");
          rangeEl.className = "vrgdg-timing-line-range";
          rangeEl.textContent = rangeText;
          const statusEl = document.createElement("span");
          statusEl.className = "vrgdg-timing-line-status";
          statusEl.dataset.tone = status.status;
          statusEl.textContent = status.text;
          summaryRow.append(selectControl.wrapper, indexEl, lyricEl, rangeEl, statusEl);
          const chooseLine = (source = "pointer") => { selectTimingLine(stem, index, { focus: source === "keyboard" }); };
          summaryRow.addEventListener("click", () => chooseLine("pointer"));
          summaryRow.addEventListener("keydown", (event) => {
            if (event.key !== "Enter" && event.key !== " ") return;
            event.preventDefault?.();
            chooseLine("keyboard");
          });
          if (pendingLineRowFocus && String(pendingLineRowFocus.stemId) === String(stem.id)
            && Number(pendingLineRowFocus.index) === index) {
            pendingFocusElement = summaryRow;
          }
          row.append(summaryRow);
          lineRows.push(row);
        });

        // The one line detail panel. It is re-rendered for the selected line only, and every draft edit
        // here (text, start, end, nudges) touches the draft, never the server.
        const selectedDraftLine = draft.lines.find((line) => Number(line.index) === Number(selectedLine)) || null;
        const detailPanel = document.createElement("div");
        detailPanel.setAttribute("data-slot", "timing-line-detail");
        detailPanel.dataset.lineIndex = String(selectedLine);
        detailPanel.style.cssText = "display:flex;flex-direction:column;gap:8px;padding:8px 9px;border:1px solid #1e3a5f;border-radius:7px;background:#0f172a;";
        if (selectedDraftLine) {
          const index = Number(selectedDraftLine.index);
          const status = timingStemDraftLineStatus(selectedDraftLine, timingStemCandidateEntryFor(view.whisperxCandidates, stem.id, index));
          const start = Number(selectedDraftLine.start);
          const end = Number(selectedDraftLine.end);
          const detailHeader = document.createElement("div");
          detailHeader.className = "vrgdg-timing-line-detail-header";
          detailHeader.style.cssText = "display:flex;flex-wrap:wrap;align-items:baseline;gap:4px 10px;font-size:12px;line-height:1.4;color:#e2e8f0;";
          const headerIndex = document.createElement("span");
          headerIndex.className = "vrgdg-timing-line-index";
          headerIndex.textContent = `Line ${index}`;
          const headerLyric = document.createElement("span");
          headerLyric.className = "vrgdg-timing-line-lyric";
          headerLyric.textContent = String(selectedDraftLine.text || "").trim() || "(no lyric text)";
          const headerRange = document.createElement("span");
          headerRange.className = "vrgdg-timing-line-range";
          headerRange.textContent = Number.isFinite(start) && Number.isFinite(end)
            ? `${start.toFixed(3)}-${end.toFixed(3)}s`
            : "Time range unavailable";
          const headerStatus = document.createElement("span");
          headerStatus.className = "vrgdg-timing-line-status";
          headerStatus.dataset.tone = status.status;
          headerStatus.textContent = status.text;
          detailHeader.append(headerIndex, headerLyric, headerRange, headerStatus);

          // Keyboard line navigation: the same step rule the waveform's Up/Down keys use.
          const navRow = document.createElement("div");
          navRow.style.cssText = "display:flex;gap:6px;flex-wrap:wrap;align-items:center;";
          const previousLine = makeButton("Previous line");
          previousLine.title = "Select the previous saved line (keyboard: Up arrow on the waveform).";
          previousLine.disabled = timingVisualSelectionStep({ selected: index, lineCount: draft.lines.length, direction: "prev" }) === index;
          previousLine.onclick = () => {
            selectTimingLine(stem, timingVisualSelectionStep({ selected: index, lineCount: draft.lines.length, direction: "prev" }), { focus: true });
          };
          const nextLine = makeButton("Next line");
          nextLine.title = "Select the next saved line (keyboard: Down arrow on the waveform).";
          nextLine.disabled = timingVisualSelectionStep({ selected: index, lineCount: draft.lines.length, direction: "next" }) === index;
          nextLine.onclick = () => {
            selectTimingLine(stem, timingVisualSelectionStep({ selected: index, lineCount: draft.lines.length, direction: "next" }), { focus: true });
          };
          const navNote = document.createElement("span");
          navNote.textContent = `Line ${index} of ${draft.lines.length}`;
          navNote.style.cssText = "font-size:11px;color:#94a3b8;";
          navRow.append(previousLine, nextLine, navNote);

          const textInput = makeInput(String(selectedDraftLine.text || ""));
          textInput.placeholder = "Lyric text for this line";
          textInput.addEventListener("input", () => { updateDraftLine(stem, index, { text: textInput.value }); });
          if (pendingLyricFocus && String(pendingLyricFocus.stemId) === String(stem.id)
            && String(pendingLyricFocus.draftId) === String(selectedDraftLine.draftId)) {
            pendingFocusElement = textInput;
          }
          const startInput = makeInput(String(selectedDraftLine.startText || ""), "number");
          startInput.min = "0";
          startInput.step = "0.001";
          startInput.setAttribute("aria-label", `Line ${index} start time in seconds`);
          startInput.addEventListener("input", () => { updateDraftLine(stem, index, { startText: startInput.value }); });
          const endInput = makeInput(String(selectedDraftLine.endText || ""), "number");
          endInput.min = "0";
          endInput.step = "0.001";
          endInput.setAttribute("aria-label", `Line ${index} end time in seconds`);
          endInput.addEventListener("input", () => { updateDraftLine(stem, index, { endText: endInput.value }); });
          // A running per-stem operation (save included) owns the saved SRT this draft is based on.
          // Disabling the fields shows that; the draft version guard still protects a queued edit.
          for (const draftInput of [textInput, startInput, endInput]) {
            draftInput.disabled = stemCandidateBlocked;
            if (stemCandidateBlocked) draftInput.title = stemCandidateBlockedTitle;
          }
          // Nudges are the keyboard/button alternative to dragging a handle, so they use the same
          // boundary rule: growing an abutting pair moves it together, shrinking and every other
          // boundary leave the neighbour fixed.
          const nudge = (edge, delta) => {
            if (stemCandidateBlocked) {
              toast(`${stemCandidateBlockedTitle} The nudge was not applied to the draft.`, true);
              return;
            }
            const lineNow = lineDraftFor(stem).lines.find((line) => Number(line.index) === index);
            if (!lineNow) return;
            const current = Number(edge === "start" ? lineNow.start : lineNow.end);
            if (!Number.isFinite(current)) return;
            const duration = Number(stem.duration_seconds) > 0 ? Number(stem.duration_seconds) : Number(getDuration()) || 0;
            const result = timingVisualBoundaryEdit({
              lines: lineDraftFor(stem).lines,
              line: index,
              edge,
              time: current + delta,
              duration,
            });
            if (result.ok) applyVisualLineChanges(stem, result.changed);
          };
          const startNudges = document.createElement("div");
          startNudges.style.cssText = "display:flex;gap:4px;";
          const startMinus = makeButton("−0.05s");
          const startPlus = makeButton("+0.05s");
          startMinus.title = "Move the line start earlier by 0.05s (same shared-boundary rule as the handle).";
          startPlus.title = "Move the line start later by 0.05s (same shared-boundary rule as the handle).";
          startMinus.onclick = () => nudge("start", -0.05);
          startPlus.onclick = () => nudge("start", 0.05);
          startNudges.append(startMinus, startPlus);
          const endNudges = document.createElement("div");
          endNudges.style.cssText = "display:flex;gap:4px;";
          const endMinus = makeButton("−0.05s");
          const endPlus = makeButton("+0.05s");
          endMinus.title = "Move the line end earlier by 0.05s (same shared-boundary rule as the handle).";
          endPlus.title = "Move the line end later by 0.05s (same shared-boundary rule as the handle).";
          endMinus.onclick = () => nudge("end", -0.05);
          endPlus.onclick = () => nudge("end", 0.05);
          endNudges.append(endMinus, endPlus);
          const timeRow = document.createElement("div");
          timeRow.style.cssText = "display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:8px;";
          const startField = makeField("Start (s)", startInput);
          const endField = makeField("End (s)", endInput);
          startField.append(startNudges);
          endField.append(endNudges);
          timeRow.append(startField, endField);

          const refineLineReason = () => {
            if (regenerating) return "Generate this stem's timing again before refining this line.";
            if (draft.conflict) return "The saved SRT changed elsewhere and these edits were not applied to it. Discard the edits before refining.";
            if (timingStemDraftHasNewLines(draft.lines)) return timingStemNewLineSaveReason(draft.lines);
            if (draft.dirty) return "Save the edited lines first: refinement aligns the saved SRT, not the unsaved edits.";
            if (stemCandidateBlocked) return stemCandidateBlockedTitle;
            return "";
          };
          const refineLineTitle = whisperxMode
            ? "Align this saved line on a padded crop and show a review candidate. Nothing is applied."
            : "Create a Stable-ts review candidate from a padded crop of this saved line. Nothing is applied until you Accept it.";
          const refineLine = makeButton("Refine line");
          refineLine.disabled = Boolean(refineLineReason());
          refineLine.title = refineLineReason() || refineLineTitle;
          guardRefresh.push({ button: refineLine, title: refineLineTitle, reason: refineLineReason });
          refineLine.onclick = async () => {
            if (stemCandidateBlocked) { toast(`${stemCandidateBlockedTitle} Refinement cannot start now.`, true); return; }
            if (timingStemDraftHasNewLines(draft.lines)) { toast(timingStemNewLineSaveReason(draft.lines), true); return; }
            if (draft.dirty) { toast("Save the edited lines first: refinement aligns the saved SRT.", true); return; }
            const padding = refinePaddingSeconds(refinePaddingInput.value);
            view.refinePadding = padding;
            if (whisperxMode) await runWhisperxCandidates(stem, [index], padding, autoAcceptControl.input.checked);
            else await runRefineSelection(stem, [index], padding, refineGapControl.input.checked);
          };
          const lineActions = document.createElement("div");
          lineActions.style.cssText = "display:flex;gap:6px;flex-wrap:wrap;align-items:center;";
          lineActions.append(refineLine);
          if (selectedDraftLine.isNew === true) {
            const removeNewLine = makeButton("Remove new line");
            removeNewLine.title = "Remove this unsaved new line from the draft. Saved cues are never deleted. It is disabled while a timing operation, including Save SRT, is running.";
            removeNewLine.disabled = stemCandidateBlocked;
            if (stemCandidateBlocked) removeNewLine.title = stemCandidateBlockedTitle;
            removeNewLine.onclick = () => { removeDraftLine(stem, selectedDraftLine.draftId); };
            lineActions.append(removeNewLine);
          }
          detailPanel.append(detailHeader, navRow, makeField("Lyric text", textInput), timeRow, lineActions);
          if (selectedDraftLine.isNew === true) {
            detailPanel.append(note(
              "New line: this cue exists only in the draft and has no candidate or aligned words yet. "
              + "Type its lyric, adjust the times if needed, then Save SRT. Refinement and candidate actions wait until it is saved; removing it never deletes a saved cue.",
              "warn",
            ));
          } else if (!timingStemCandidateEntryFor(view.whisperxCandidates, stem.id, index)) {
            detailPanel.append(note(
              "Not refined. Use Refine line, or tick lines in the list and use Refine selected. Manual edits here never re-align the audio.",
              "muted",
            ));
          }
        } else {
          detailPanel.append(note("This stem has no saved lines yet. Generate timing first.", "muted"));
        }

        // Candidates for lines other than the selected one stay reachable in one collapsed disclosure:
        // selecting their line moves the card into the detail panel above.
        const otherCandidates = document.createElement("div");
        otherCandidates.style.cssText = "display:flex;flex-direction:column;gap:6px;";
        const detailCandidateTarget = document.createElement("div");
        detailCandidateTarget.style.cssText = "display:flex;flex-direction:column;gap:6px;padding-top:2px;";
        detailPanel.append(detailCandidateTarget);
        const lineBodyFor = (line) => (Number(line) === Number(selectedLine) ? detailCandidateTarget : otherCandidates);


        // One place that keeps the draft-dependent controls honest: refine is refused (and Save is not)
        // while edits are unsaved, because refinement aligns the saved SRT.
        const refreshDraftGuards = () => {
          for (const item of guardRefresh) {
            const reason = item.reason();
            item.button.disabled = Boolean(reason);
            item.button.title = reason || item.title;
          }
          const draftNow = lineDraftFor(stem);
          const problemsNow = timingStemLineDraftProblems(draftNow.lines);
          // Which lines actually differ from the saved SRT. Save SRT still sends the complete list, so
          // naming the edited lines makes "what will change" explicit before the save.
          const changedNow = draftNow.dirty
            ? timingVisualChangedLines(
              timingStemLineDraftFromSrt(stem?.timing?.srt_text || "", "").lines,
              draftNow.lines,
            )
            : [];
          const changedLabel = changedNow.length
            ? ` Edited line(s): ${changedNow.map((entry) => entry.index).join(", ")}.`
            : "";
          const message = problemsNow.length
            ? problemsNow.join("\n")
            : draftNow.conflict
              // The conflict notice already explains this state; do not stack a generic "not saved" line.
              ? ""
              : draftNow.dirty === true
                ? `Edited lines are not saved yet.${changedLabel} Save SRT stores the complete list against the revision it was read from.`
                : "";
          draftNotice.textContent = message;
          draftNotice.style.display = message ? "block" : "none";
        };
        refreshDraftGuards();
        view.lineDraftRefreshers[String(stem.id)] = refreshDraftGuards;

        candidateEntries.forEach((entry) => {
          const line = Number(entry?.line ?? entry?.candidate?.line);
          // The selected line's candidates live in its detail panel; other lines' cards stay in the
          // collapsed group below so nothing is lost when the selection moves. A candidate whose line is
          // no longer in the saved SRT goes to the unmatched area.
          const savedLine = draft.lines.some((item) => Number(item.index) === line);
          const target = savedLine ? lineBodyFor(line) : orphanBody;
          const hasCandidate = Boolean(entry?.candidate && typeof entry.candidate === "object");
          // Only a failed entry may show without a candidate; anything else without one has nothing to
          // render. Failed alignments are accordions too, so they are not skipped here.
          if (entry?.ok !== false && !hasCandidate) return;
          const candidate = hasCandidate ? entry.candidate : {};
          const summary = timingStemCandidateSummary(entry);
          const failed = summary.failed;
          const accepted = summary.accepted;
          const hasWarnings = Array.isArray(candidate.warnings) && candidate.warnings.length;
          const qualityReasons = Array.isArray(candidate.quality_reasons) ? candidate.quality_reasons : [];
          const heldForReview = summary.held;
          const reviewIsOpen = !failed && candidateReviewLine === line;
          const details = document.createElement("details");
          details.className = "vrgdg-timing-candidate";
          details.dataset.held = heldForReview ? "true" : "false";
          details.dataset.status = summary.status;
          details.dataset.candidateLine = String(line);
          details.open = timingStemCandidateUiIsOpen(view.candidateUi, stem.id, line) || reviewIsOpen;
          const summaryEl = document.createElement("summary");
          const lineEl = document.createElement("span");
          lineEl.className = "vrgdg-timing-candidate-line";
          lineEl.textContent = `Line ${summary.line}`;
          const lyricEl = document.createElement("span");
          lyricEl.className = "vrgdg-timing-candidate-lyric";
          lyricEl.textContent = summary.lyric || "(no lyric text)";
          lyricEl.title = summary.lyric || "";
          const metaEl = document.createElement("span");
          metaEl.className = "vrgdg-timing-candidate-meta";
          metaEl.textContent = [summary.rangeText, summary.meanText, summary.minText].filter(Boolean).join(" · ");
          const statusEl = document.createElement("span");
          statusEl.className = "vrgdg-timing-candidate-status";
          statusEl.dataset.tone = failed ? "failed" : accepted ? "accepted" : heldForReview ? "held" : "ready";
          statusEl.textContent = summary.statusText;
          summaryEl.append(lineEl, lyricEl, metaEl, statusEl);
          // One candidate accordion per stem (accepted history and failures included): opening this one
          // closes the others in place rather than re-rendering, so a review controller elsewhere is
          // torn down instead of playing behind a closed panel, and nothing else is rebuilt.
          details.addEventListener("toggle", () => {
            // A toggle queued for an element this render already replaced must not move state.
            if (details.isConnected === false) return;
            const reviewLine = () => (view.audioReview && String(view.audioReview.stemId) === String(stem.id)
              ? Number(view.audioReview.line) : 0);
            if (details.open) {
              for (const other of candidateAccordions) {
                if (other.line === line || !other.details.open) continue;
                other.details.open = false;
                if (reviewLine() === other.line) closeAudioReview();
              }
              view.candidateUi = timingStemCandidateUiOpen(view.candidateUi, stem.id, line);
              return;
            }
            view.candidateUi = timingStemCandidateUiClose(view.candidateUi, stem.id, line);
            if (reviewLine() === line) closeAudioReview();
          });
          const candidateActions = document.createElement("div");
          candidateActions.style.cssText = "display:flex;gap:6px;flex-wrap:wrap;";
          const actionButtons = [];
          const dismiss = makeButton("Dismiss");
          dismiss.onclick = () => { if (!stemCandidateBlocked) void rejectWhisperxCandidate(stem, entry); };
          let reviewAudio = null;
          if (failed) {
            // A failed alignment has no prepared candidate: no audio review, no Accept/Reject, only
            // Dismiss and the error log below.
            actionButtons.push(dismiss);
          } else if (accepted) {
            // Accepted history is already applied: there is no second Accept and no Reject-as-undo. Its
            // audio review is editable, and "Apply edited timing" there saves the range through save_lines.
            // Dismiss only hides the record.
            reviewAudio = makeButton("Review audio");
            reviewAudio.title = "Open this accepted candidate's prepared crop. Its timing is already applied, but you can edit the line start/end and use Apply edited timing to save the new range. Dismiss only hides this history entry.";
            reviewAudio.onclick = () => { if (!stemCandidateBlocked) openAudioReview(stem, entry); };
            actionButtons.push(reviewAudio, dismiss);
          } else {
            const accept = makeButton(heldForReview ? "Accept held candidate" : "Accept candidate", "primary");
            if (summary.rebindBlocked) {
              // The saved cue changed or the re-prepare failed: applying this candidate cannot succeed and
              // preparing again only writes another crop. Refining the line is the only way forward.
              accept.disabled = true;
              accept.title = summary.operationError || "This candidate's saved line changed; discard it and refine the line again.";
            } else if (summary.operationError) {
              accept.title = `Retry the last prepare/apply attempt for this line. ${summary.operationError}`;
            } else if (summary.needsRebind) {
              accept.title = "The saved SRT changed after this candidate was prepared. Accept re-prepares this line once against the current SRT, then applies it through the existing refinement writer.";
            } else if (heldForReview) {
              accept.title = "Accept this held candidate manually after reviewing its quality reasons. It still goes through the existing source, SRT and crop checks.";
            }
            accept.onclick = () => { if (!stemCandidateBlocked) void acceptWhisperxCandidate(stem, entry); };
            const reject = makeButton("Reject candidate");
            reject.onclick = () => { if (!stemCandidateBlocked) void rejectWhisperxCandidate(stem, entry); };
            reviewAudio = makeButton("Review audio");
            reviewAudio.title = heldForReview
              ? "Open the inline audio review for this held candidate. Listening can justify a manual Accept that overrides the quality hold; warnings are kept."
              : "Open the inline audio review for this candidate.";
            reviewAudio.onclick = () => { if (!stemCandidateBlocked) openAudioReview(stem, entry); };
            actionButtons.push(accept, reject, reviewAudio);
          }
          // Accept, accepted-history Apply and Review audio can write or re-prepare against the saved
          // SRT, so they wait for a per-stem operation and for Save SRT/removal of an unsaved new line.
          // Dismiss only drops the panel-local record, so an operation guard is enough for it.
          for (const button of actionButtons) {
            if (button === dismiss) {
              if (stemCandidateBlocked) {
                button.disabled = true;
                button.title = stemCandidateBlockedTitle;
              }
              continue;
            }
            if (candidateMutationBlocked) {
              button.disabled = true;
              button.title = button === reviewAudio
                ? `${candidateMutationTitle} Another review cannot open until then.`
                : candidateMutationTitle;
            }
          }
          candidateActions.append(...actionButtons);
          const candidateBody = document.createElement("div");
          candidateBody.className = "vrgdg-timing-candidate-body";
          candidateBody.append(candidateActions);
          if (summary.operationError) {
            candidateBody.append(note(
              `The last prepare/apply attempt failed: ${summary.operationError} The candidate was kept, so Review audio and Accept can be used to retry.`,
              "warn",
            ));
          }
          if (summary.needsRebind) {
            candidateBody.append(note(
              "The saved SRT changed after this candidate was prepared. Accept will re-prepare this line once against the current SRT before applying it; its words and review snapshot are kept.",
              "warn",
            ));
          }
          if (reviewIsOpen) {
            if (!view.audioReviewController) {
              try {
                view.audioReviewController = createTimingAudioReviewPanel({
                  projectFolder,
                  stemId: stem.id,
                  line,
                  candidate,
                  originalCandidate: entry.audioReviewOriginal,
                  // Accepted history is editable too: the same start/end fields, nudges, drag handles,
                  // Cancel and playback are built. Its explicit action saves the edited range through the
                  // normal SRT save instead of the refinement writer; it never creates a second refinement.
                  acceptedHistory: accepted,
                  // Edits mutate the real candidate object this entry and the card's Accept button hold.
                  // Re-rendering keeps the card's own old-vs-candidate text in step; the panel is moved,
                  // not rebuilt, so audio and playback are not restarted.
                  onCandidateChange: (edited, { rerender = true } = {}) => {
                    entry.candidate = edited;
                    if (rerender) render();
                  },
                  // Pending/held candidates reuse the existing accept path with the quality hold overridden.
                  onAccept: (edited) => {
                    // Stop the audio, then reuse the existing accept path with the quality hold overridden.
                    closeAudioReview();
                    void acceptWhisperxCandidate(stem, { ...entry, candidate: edited }, { requireQuality: false });
                  },
                  // Accepted history must not call refine_apply again: save the edited range through the
                  // normal SRT save and keep the accepted history entry (never marked for lazy rebind).
                  onApplyEdited: (edited) => {
                    void applyAcceptedCandidateTiming(stem, entry, edited);
                  },
                  onReject: () => {
                    closeAudioReview();
                    void rejectWhisperxCandidate(stem, entry);
                  },
                  onClose: () => {
                    // Closing only closes the review; the candidate (and any edits) stays.
                    closeAudioReview();
                    render();
                  },
                });
              } catch (error) {
                view.audioReview = null;
                toast(`The audio review could not open: ${String(error?.message || error)}`, true);
              }
            }
            if (view.audioReviewController) candidateBody.append(view.audioReviewController.element);
          }
          // The verbose engine/VAD/word-time/quality/movement notice lives in its own disclosure below
          // the actions, collapsed by default and independent of the candidate accordion. Opening or
          // closing it only updates the stored state, never the DOM, so audio is not touched. Accepted
          // history and failures get their own log text; failures have no candidate to describe.
          const logDetails = document.createElement("details");
          logDetails.className = "vrgdg-timing-log";
          logDetails.open = timingStemCandidateUiLogOpen(view.candidateUi, stem.id, line);
          const logSummary = document.createElement("summary");
          logSummary.textContent = failed
            ? "Error details"
            : accepted
              ? "Accepted details"
              : "Candidate details / alignment log";
          const logBody = document.createElement("div");
          logBody.className = "vrgdg-timing-log-body";
          if (failed) {
            logBody.append(note(timingStemFailedCandidateNotice(entry).join("\n"), "error"));
          } else if (accepted) {
            logBody.append(note(timingStemAcceptedCandidateNotice(entry).join("\n"), "muted"));
          } else {
            logBody.append(note(
              timingStemWhisperxCandidateNotice(candidate).join("\n"),
              (heldForReview || hasWarnings) ? "warn" : "muted",
            ));
            if (heldForReview && !qualityReasons.length) {
              logBody.append(note("Held for review: not auto-accepted.", "warn"));
            }
          }
          logDetails.append(logSummary, logBody);
          logDetails.addEventListener("toggle", () => {
            if (logDetails.isConnected === false) return;
            view.candidateUi = timingStemCandidateUiSetLog(view.candidateUi, stem.id, line, logDetails.open);
          });
          candidateBody.append(logDetails);
          details.append(summaryEl, candidateBody);
          candidateAccordions.push({ line, details });
          target.append(details);
        });

        const visual = visualEditorFor(
          stem,
          draft,
          selectedLine,
          lineStates,
          stemCandidateBlocked || Boolean(draft.conflict),
        );
        const lineList = document.createElement("div");
        lineList.setAttribute("data-slot", "timing-line-list");
        lineList.style.cssText = "display:flex;flex-direction:column;gap:4px;max-height:210px;overflow:auto;";
        lineList.append(...lineRows);
        if (view.lineScrollRequest?.stemId === String(stem.id)) {
          pendingLineScroll = lineRows.find((lineRow) => (
            Number(lineRow.dataset.lineIndex) === Number(view.lineScrollRequest.line)
          )) || null;
        }
        const otherCandidateCount = otherCandidates.children.length;
        const timingSection = section(`Timing lines (${lineCount})`, [
          ...toolbarRows,
          visual.element
            ? visual.element
            : note(
              `The full-song waveform is unavailable: ${visual.error || "no stem audio source hash"}. `
              + "The line list, numeric fields, refinement and saving still work.",
              "warn",
            ),
          ...(lineRows.length
            ? [lineList]
            : [note("This stem has no saved lines yet. Generate timing first.", "muted")]),
          detailPanel,
          ...(otherCandidateCount
            ? [disclosure(`Candidates on other lines (${otherCandidateCount})`, [
              otherCandidates,
              note("Selecting a line moves its candidate card into the detail panel above. Accept, Reject and Review audio work here too."),
            ])]
            : []),
          ...(orphanBody.children.length ? [orphanBody] : []),
        ]);
        if (view.focusLinesStemId === String(stem.id)) {
          pendingScroll = timingSection;
        }
        row.append(timingSection);
      }
      stemChildren.push(row);
    }
    body.append(section("Stems", stemChildren));
    if (view.focusLinesStemId) {
      view.focusLinesStemId = "";
      if (pendingScroll) {
        try {
          pendingScroll.scrollIntoView?.({ block: "start" });
        } catch {
          // A host without scrolling still shows the list; nothing to do.
        }
      }
    }
    view.lineScrollRequest = null;
    if (pendingLineScroll) {
      try {
        // nearest moves the list only as much as needed and never changes focus to the row.
        pendingLineScroll.scrollIntoView?.({ block: "nearest", inline: "nearest" });
      } catch {
        // Selection and editing still work in a host without element scrolling.
      }
    }
    if (pendingFocusElement) {
      pendingLyricFocus = null;
      pendingLineRowFocus = null;
      try {
        pendingFocusElement.focus?.();
        if (typeof pendingFocusElement.select === "function") pendingFocusElement.select();
      } catch {
        // A host without focus support still shows the new selection.
      }
    }

    const clearChildren = [
      note("Clearing moves the active stems, generated timing, candidates and approval into a timestamped backup. Main audio, project SRT, scenes and renders stay unchanged."),
    ];
    if (!view.clearConfirm) {
      const clearButton = makeButton("Clear Timing Stems…");
      clearButton.disabled = timingStemOperationBusy(view.operations) || (!stems.length && !data.approval);
      clearButton.title = clearButton.disabled && timingStemOperationBusy(view.operations)
        ? "Wait for the active timing operation to finish before clearing Timing Stems."
        : "Move all active Timing Stems data to a backup. A confirmation follows.";
      clearButton.onclick = () => {
        view.clearConfirm = true;
        render();
      };
      clearChildren.push(clearButton);
    } else {
      const confirmClear = makeButton("Confirm clear — move to backup", "primary");
      confirmClear.disabled = timingStemOperationBusy(view.operations);
      confirmClear.onclick = clearTimingStems;
      const cancelClear = makeButton("Cancel");
      cancelClear.disabled = view.operations.clear;
      cancelClear.onclick = () => {
        view.clearConfirm = false;
        render();
      };
      clearChildren.push(note("Confirm only if you want to clear every active timing stem and approval. No applied scene timing will be undone.", "warn"));
      const actions = document.createElement("div");
      actions.style.cssText = "display:flex;gap:6px;flex-wrap:wrap;";
      actions.append(confirmClear, cancelClear);
      clearChildren.push(actions);
    }
    body.append(section("Clear Timing Stems", clearChildren));

    // Per-line approval when more than one stem has current timing
    const timedStems = timingStemsApprovable(stems);
    if (!timedStems.length && stems.some((stem) => stem.timing)) {
      body.append(section("Approve timing (one source per line)", [
        note("No stem has current timing. Generate the timing again for a stale stem before approving it.", "warn"),
      ]));
    }
    if (timedStems.length) {
      const defaultStem = timedStems.find((stem) => String(stem.id) === String(view.defaultStemId)) || timedStems[0];
      view.defaultStemId = String(defaultStem.id);
      const defaultSelect = makeSelect(
        timedStems.map((stem) => ({ value: String(stem.id), label: `${stem.label || stem.id} (${stem.role})` })),
        String(defaultStem.id),
      );
      defaultSelect.addEventListener("change", () => {
        view.defaultStemId = defaultSelect.value;
        view.lineOverrides = {};
        render();
      });
      const children = [makeField("Default timing source", defaultSelect)];
      if (timedStems.length > 1) {
        const cueCandidates = parseTimingSrtCues(defaultStem.timing?.srt_text || "");
        const lineRows = document.createElement("div");
        lineRows.style.cssText = "display:flex;flex-direction:column;gap:6px;max-height:220px;overflow:auto;";
        cueCandidates.forEach((cue, index) => {
          const lineSelect = makeSelect(
            timedStems.map((stem) => ({ value: String(stem.id), label: `${stem.label || stem.id} (${timingCueCount(stem)} lines)` })),
            String(view.lineOverrides[index] || defaultStem.id),
          );
          lineSelect.addEventListener("change", () => {
            if (lineSelect.value === String(defaultStem.id)) delete view.lineOverrides[index];
            else view.lineOverrides[index] = lineSelect.value;
          });
          const row = document.createElement("div");
          row.style.cssText = "display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:8px;align-items:center;";
          row.append(note(`Line ${index + 1}: ${String(cue.text || "").slice(0, 80)}`), lineSelect);
          lineRows.append(row);
        });
        children.push(lineRows, note("Pick a different stem for any line. All stems must have been generated with the same reference lyrics."));
      }
      const approveButton = makeButton("Approve this timing", "primary");
      approveButton.onclick = () => approve(String(defaultStem.id), view.lineOverrides);
      children.push(approveButton);
      body.append(section("Approve timing (one source per line)", children));
    }

    // Apply
    const applyChildren = [];
    if (!data.approval) {
      applyChildren.push(note("Approve timing first. Applying is only available for approved timing."));
    } else {
      const modeSelect = makeSelect([
        { value: "create", label: "Create scenes from the approved SRT" },
        { value: "realign", label: "Move existing scene boundaries onto the approved SRT" },
      ], view.preview?.mode || "create");
      const previewButton = makeButton("Preview apply", "primary");
      previewButton.onclick = () => previewApply(modeSelect.value);
      applyChildren.push(makeField("Apply mode", modeSelect), previewButton);
      if (view.preview) {
        const preview = view.preview;
        const conflicts = Array.isArray(preview.conflicts) ? preview.conflicts : [];
        const lines = timingStemsApplyNotice(preview);
        if (conflicts.length) {
          lines.push(`${conflicts.length} boundary conflict(s):`);
          conflicts.slice(0, 12).forEach((conflict) => {
            lines.push(`  Line ${conflict.cue_index} ${conflict.edge}: "${conflict.word}" ${Number(conflict.word_start).toFixed(3)}s-${Number(conflict.word_end).toFixed(3)}s, boundary ${Number(conflict.boundary_seconds).toFixed(3)}s.`);
          });
        }
        applyChildren.push(note(lines.join("\n"), (conflicts.length || preview.invalidated_video_count || preview.overlay_count) ? "warn" : "muted"));
        const applyButton = makeButton(
          preview.mode === "create" ? "Create scenes from approved timing" : "Realign scene boundaries",
          "primary",
        );
        const syncApplyEnabled = () => {
          applyButton.disabled = !view.applyConfirm
            || (Boolean(preview.needs_conflict_acknowledgement) && !view.acknowledgeConflicts)
            || (Boolean(preview.needs_overlay_acknowledgement) && !view.acknowledgeOverlays)
            || (Boolean(preview.needs_video_acknowledgement) && !view.acknowledgeInvalidatedVideos);
        };
        if (conflicts.length) {
          const ackControl = makeCheckbox("I reviewed the word-splitting conflicts and want to apply anyway", view.acknowledgeConflicts);
          ackControl.input.addEventListener("change", () => {
            view.acknowledgeConflicts = ackControl.input.checked;
            syncApplyEnabled();
          });
          applyChildren.push(ackControl.wrapper);
        }
        if (preview.needs_overlay_acknowledgement) {
          const overlayControl = makeCheckbox(
            `I understand the ${preview.overlay_count} overlay clip(s) are cleared by creating scenes`,
            view.acknowledgeOverlays,
          );
          overlayControl.input.addEventListener("change", () => {
            view.acknowledgeOverlays = overlayControl.input.checked;
            syncApplyEnabled();
          });
          applyChildren.push(overlayControl.wrapper);
        }
        if (preview.needs_video_acknowledgement) {
          const videoControl = makeCheckbox(
            `I understand ${preview.invalidated_video_count} rendered scene(s) are marked for rerender; their videos and history are kept`,
            view.acknowledgeInvalidatedVideos,
          );
          videoControl.input.addEventListener("change", () => {
            view.acknowledgeInvalidatedVideos = videoControl.input.checked;
            syncApplyEnabled();
          });
          applyChildren.push(videoControl.wrapper);
        }
        const confirmControl = makeCheckbox("I understand applying changes the timeline timing", view.applyConfirm);
        confirmControl.input.addEventListener("change", () => {
          view.applyConfirm = confirmControl.input.checked;
          syncApplyEnabled();
        });
        applyButton.onclick = () => applyPreview(preview.mode);
        syncApplyEnabled();
        applyChildren.push(confirmControl.wrapper, applyButton);
      }
    }
    body.append(section("Apply approved timing", applyChildren));
  }

  loadState().catch((error) => {
    setStatus("");
    toast(String(error?.message || error), true);
  });
  return { close: () => closeTimingStemsPanel(), reload: () => loadState() };
}
