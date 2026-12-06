import { postJson, queueWorkflowPrompt, waitForText } from "./comfy_api.mjs";
import { makeButton, makeCheckbox, makeField, makeInput, makeSelect, toast } from "./controls.mjs";
import { parseTimestampedLyricsOutput } from "./lyric_transcription.mjs";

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
export const TIMING_STEM_WHISPERX_NOTE = "WhisperX aligns the exact saved lyric text with a wav2vec2 phoneme model. It does not use the selected Whisper checkpoint. It returns review candidates only; nothing is applied automatically.";
export const TIMING_STEM_ESTIMATED_NOTE = "Estimated from Stable-ts word timings. Review and approve before applying.";
export const TIMING_STEM_REFINE_DEFAULT_PADDING = 0.5;
export const TIMING_STEM_REFINE_MIN_PADDING = 0.25;
export const TIMING_STEM_REFINE_MAX_PADDING = 1.0;
export const TIMING_STEM_GAP_DEFAULT_THRESHOLD = 0.75;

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
// hash are sent. An empty device lets the server use VRGDG_WHISPERX_DEVICE or CPU.
export function timingStemWhisperxCandidatePayload({
  stemId, line, padding, expectedSourceHash, device, alignmentModel, language,
} = {}) {
  return {
    stem_id: String(stemId || ""),
    line: Number(line),
    padding_seconds: refinePaddingSeconds(padding),
    expected_source_hash: String(expectedSourceHash || ""),
    alignment_model: String(alignmentModel || TIMING_STEM_WHISPERX_ALIGNMENT_MODEL),
    alignment_language: String(language || "en"),
    device: String(device || ""),
  };
}

// Accept reuses the existing refinement writer, so a WhisperX word payload goes through the same source
// hash, SRT revision, crop token and crop hash checks as a Stable-ts result. It never writes by itself.
export function timingStemWhisperxAcceptPayload(candidate = {}) {
  const alignmentModel = String(candidate.alignment_model || TIMING_STEM_WHISPERX_ALIGNMENT_MODEL);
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
      modelName: alignmentModel,
      settings: {
        refinement: true,
        engine: TIMING_STEM_WHISPERX_ENGINE,
        alignment_model: alignmentModel,
        adjust_gaps: false,
      },
      durationSeconds: candidate.crop_duration_seconds,
    }),
    engine: TIMING_STEM_WHISPERX_ENGINE,
    alignment_model: alignmentModel,
    word_scores: Array.isArray(candidate.word_scores) ? candidate.word_scores : [],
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
    throw new Error(`Line ${candidate.line} changed after its WhisperX candidate was prepared. Generate a new candidate.`);
  }
  return { ...candidate, ...prepared, payload: candidate.payload };
}

// Candidates stay in the panel until the person accepts or rejects them. These store helpers never
// touch the server: Reject only drops the entry, and the SRT/word payload stay as they were.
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
  next[key] = (Array.isArray(next[key]) ? next[key] : []).filter((item) => Number(item?.line) !== wanted);
  return next;
}

export function timingStemCandidatesFor(store, stemId) {
  const key = String(stemId || "");
  const list = store && typeof store === "object" && Array.isArray(store[key]) ? store[key] : [];
  return [...list].sort((left, right) => Number(left?.line) - Number(right?.line));
}

function timingStemSeconds(value) {
  const number = Number(value);
  return Number.isFinite(number) ? number.toFixed(3) : "?";
}

// Old vs candidate full-song timing, every word's time and score, and the score warnings. Accept and
// Reject stay explicit; the text always says the candidate is estimated and has not been applied.
export function timingStemWhisperxCandidateNotice(candidate = {}) {
  const lines = [];
  const number = Number(candidate.line || 0);
  const old = candidate.old || {};
  const next = candidate.candidate || {};
  lines.push(
    `Line ${number} WhisperX candidate: ${timingStemSeconds(old.start)}-${timingStemSeconds(old.end)}s `
    + `becomes ${timingStemSeconds(next.start)}-${timingStemSeconds(next.end)}s (full song).`,
  );
  lines.push(
    `Engine: WhisperX ${candidate.alignment_model || TIMING_STEM_WHISPERX_ALIGNMENT_MODEL} `
    + `(${candidate.device || "cpu"}). It aligns the exact saved lyric text and ignores the selected Whisper checkpoint.`,
  );
  const words = Array.isArray(candidate.words) ? candidate.words : [];
  if (words.length) {
    lines.push(
      "Words: " + words.map((word) => {
        const score = Number(word?.score);
        const scoreText = word?.score === null || word?.score === undefined || !Number.isFinite(score)
          ? "no score"
          : score.toFixed(3);
        return `"${String(word?.text || "")}" ${timingStemSeconds(word?.start)}-${timingStemSeconds(word?.end)}s (${scoreText})`;
      }).join(" | "),
    );
  }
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
  const warnings = Array.isArray(candidate.warnings) ? candidate.warnings : [];
  warnings.forEach((warning) => lines.push(String(warning)));
  lines.push("Estimated, never exact. Accept applies this candidate through the existing refinement and makes any approval stale; Reject discards it and changes nothing.");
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
export function timingStemSaveResultPayload({ stemId, payload, referenceLyrics, expectedSourceHash, settings, durationSeconds, modelName } = {}) {
  const config = settings && typeof settings === "object" ? settings : {};
  const gapSettings = timingStemGapSettings({
    adjustGaps: config.adjust_gaps,
    durationThreshold: config.duration_threshold,
    oneSection: config.one_section,
  });
  const recordedSettings = { ...config, ...gapSettings };
  return {
    stem_id: String(stemId || ""),
    payload,
    reference_lyrics: String(referenceLyrics || ""),
    expected_source_hash: String(expectedSourceHash || ""),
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

  const view = {
    data: null,
    lyrics: String(getReferenceLyrics() || ""),
    modelName: String(options.defaultModel || TIMING_STEM_MODEL),
    editingStemId: "",
    editingText: "",
    status: "",
    preview: null,
    lineOverrides: {},
    defaultStemId: "",
    applyConfirm: false,
    acknowledgeConflicts: false,
    acknowledgeOverlays: false,
    acknowledgeInvalidatedVideos: false,
    adjustGaps: false,
    gapDurationThreshold: TIMING_STEM_GAP_DEFAULT_THRESHOLD,
    gapOneSection: false,
    refineInputs: {},
    refinePadding: TIMING_STEM_REFINE_DEFAULT_PADDING,
    refineAdjustGaps: false,
    refineResults: {},
    refiningStemId: "",
    refineEngine: TIMING_STEM_DEFAULT_REFINEMENT_ENGINE,
    whisperxCandidates: timingStemCandidateStore(),
  };

  const backdrop = document.createElement("div");
  backdrop.style.cssText = "position:fixed;inset:0;z-index:100040;background:rgba(0,0,0,.62);display:flex;align-items:center;justify-content:center;padding:18px;box-sizing:border-box;";
  const box = document.createElement("div");
  box.style.cssText = "width:min(1080px,calc(100vw - 36px));max-height:calc(100vh - 36px);display:flex;flex-direction:column;border:1px solid #155e75;border-radius:10px;background:#0f172a;color:#f8fafc;box-shadow:0 24px 80px rgba(0,0,0,.6);overflow:hidden;";
  const header = document.createElement("div");
  header.style.cssText = "display:flex;align-items:center;justify-content:space-between;gap:12px;padding:14px 16px;border-bottom:1px solid #155e75;background:#083f4f;";
  const heading = document.createElement("div");
  heading.textContent = "Vocal Timing Stems";
  heading.style.cssText = "font-size:16px;font-weight:900;color:#cffafe;";
  const close = makeButton("Close");
  close.onclick = () => backdrop.remove();
  header.append(heading, close);
  const body = document.createElement("div");
  body.style.cssText = "padding:14px 16px;display:flex;flex-direction:column;gap:12px;overflow:auto;";
  const status = document.createElement("div");
  status.style.cssText = "min-height:18px;color:#a5f3fc;font-size:12px;white-space:pre-wrap;";
  box.append(header, body, status);
  backdrop.append(box);
  document.body.append(backdrop);
  backdrop.addEventListener("pointerdown", (event) => {
    if (event.target === backdrop) backdrop.remove();
  });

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

  async function loadState() {
    setStatus("Loading timing stems...");
    const data = await postJson("/vrgdg/music_builder/timing_stems/state", { project_folder: projectFolder });
    view.data = data;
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

  async function generateTiming(stem) {
    const expectedSourceHash = String(stem?.source_hash || "");
    const lyrics = String(view.lyrics || "").trim();
    if (!lyrics) {
      toast("Paste the reference lyrics first. The same lyrics are used for every stem.", true);
      return;
    }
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
          settings,
          durationSeconds: stem.duration_seconds,
          modelName: settings.model_name,
        }),
      }, 120000);
      const warnings = Array.isArray(saved.warnings) ? saved.warnings : [];
      await loadState();
      toast(
        `Saved ${saved.cue_count || 0} estimated timed line(s) for ${stem.label || stem.id}.`
        + (warnings.length ? `\n${warnings.join("\n")}` : ""),
        false,
      );
    } catch (error) {
      const message = String(error?.message || error);
      try {
        await postJson("/vrgdg/music_builder/timing_stems/error", { project_folder: projectFolder, stem_id: stem.id, error: message });
      } catch {
        // The error is still shown in the panel and the toast.
      }
      setStatus("");
      render();
      toast(message, true);
    }
  }

  async function refineSelectedLines(stem, lineNumbers, padding, adjustGaps) {
    const results = [];
    for (const line of lineNumbers) {
      try {
        setStatus(`Preparing a crop for line ${line}...`);
        const prepared = await postJson("/vrgdg/music_builder/timing_stems/refine_prepare", {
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
        setStatus(`Applying the refined timing for line ${line}...`);
        const applied = await postJson("/vrgdg/music_builder/timing_stems/refine_apply", {
          project_folder: projectFolder,
          ...timingStemRefineApplyPayload({
            stemId: stem.id,
            line,
            cropPath: prepared.crop_path,
            cropToken: prepared.crop_token,
            cropSha256: prepared.crop_sha256,
            cropStart: prepared.crop_start,
            cropEnd: prepared.crop_end,
            referenceLyric: prepared.reference_lyric,
            expectedSourceHash: prepared.expected_source_hash,
            expectedSrtHash: prepared.expected_srt_hash,
            expectedCue: prepared.expected_cue,
            payload,
            modelName: settings.model_name,
            settings,
            durationSeconds: prepared.crop_duration_seconds,
          }),
        }, 120000);
        results.push(applied);
      } catch (error) {
        results.push({ ok: false, line, error: String(error?.message || error) });
      }
    }
    view.refineResults[stem.id] = results;
    setStatus("");
    await loadState();
    const failed = results.filter((result) => !result.ok);
    const applied = results.filter((result) => result.ok);
    const conflictCount = applied.reduce((total, result) => total + (Array.isArray(result.conflicts) ? result.conflicts.length : 0), 0);
    const message = [
      applied.length ? `Refined ${applied.length} line(s) in ${stem.label || stem.id}. The timing is still estimated; review it and approve the timing again.` : "",
      conflictCount ? `${conflictCount} refined line(s) moved more than 0.15s and are reported for review.` : "",
      failed.length ? `${failed.length} line(s) could not be refined: ${failed.map((item) => `line ${item.line}: ${item.error}`).join("; ")}` : "",
    ].filter(Boolean).join("\n");
    toast(message, failed.length > 0);
  }

  async function collectWhisperxCandidates(stem, lineNumbers, padding) {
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
          }),
        }, 300000);
        results.push({ line, ok: true, candidate });
      } catch (error) {
        results.push({ line, ok: false, error: String(error?.message || error) });
      }
    }
    let store = view.whisperxCandidates;
    for (const entry of results) store = timingStemStoreCandidate(store, stem.id, entry);
    view.whisperxCandidates = store;
    setStatus("");
    render();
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
    toast(message, failed.length > 0);
  }

  async function acceptWhisperxCandidate(stem, entry) {
    const candidate = entry?.candidate;
    if (!candidate) return;
    try {
      setStatus(`Applying the WhisperX candidate for line ${candidate.line}...`);
      const applied = await postJson("/vrgdg/music_builder/timing_stems/refine_apply", {
        project_folder: projectFolder,
        ...timingStemWhisperxAcceptPayload(candidate),
      }, 120000);
      const remaining = timingStemCandidatesFor(view.whisperxCandidates, stem.id)
        .filter((item) => item?.ok && item.candidate && Number(item.candidate.line) !== Number(candidate.line));
      let store = timingStemRejectCandidate(view.whisperxCandidates, stem.id, candidate.line);
      const refreshErrors = [];
      for (const item of remaining) {
        const pending = item.candidate;
        try {
          setStatus(`Rebinding the WhisperX candidate for line ${pending.line} to the updated SRT...`);
          const prepared = await postJson("/vrgdg/music_builder/timing_stems/refine_prepare", {
            project_folder: projectFolder,
            ...timingStemRefinePreparePayload({
              stemId: stem.id,
              line: pending.line,
              padding: pending.padding_seconds,
              expectedSourceHash: pending.expected_source_hash,
            }),
          }, 120000);
          const rebound = timingStemRebindWhisperxCandidate(pending, prepared);
          store = timingStemStoreCandidate(store, stem.id, { line: pending.line, ok: true, candidate: rebound });
        } catch (error) {
          const message = `Line ${pending.line} needs a new WhisperX candidate: ${String(error?.message || error)}`;
          refreshErrors.push(message);
          store = timingStemStoreCandidate(store, stem.id, { line: pending.line, ok: false, error: message });
        }
      }
      view.whisperxCandidates = store;
      setStatus("");
      await loadState();
      const warnings = Array.isArray(applied.warnings) ? applied.warnings : [];
      toast(
        `Accepted the WhisperX candidate for line ${candidate.line}. The timing is still estimated, and any existing approval is stale until you approve it again.`
        + (remaining.length ? `\nRe-prepared ${remaining.length - refreshErrors.length} remaining candidate(s) for the updated SRT; their alignments were not rerun.` : "")
        + (warnings.length ? `\n${warnings.join("\n")}` : "")
        + (refreshErrors.length ? `\n${refreshErrors.join("\n")}` : ""),
        refreshErrors.length > 0,
      );
    } catch (error) {
      setStatus("");
      toast(String(error?.message || error), true);
    }
  }

  function rejectWhisperxCandidate(stem, entry) {
    const line = Number(entry?.line ?? entry?.candidate?.line);
    view.whisperxCandidates = timingStemRejectCandidate(view.whisperxCandidates, stem.id, line);
    toast(`Discarded the WhisperX candidate for line ${line}. The SRT and word timings were not changed.`);
    render();
  }

  async function saveEditedSrt(stem) {
    try {
      await postJson("/vrgdg/music_builder/timing_stems/review", {
        project_folder: projectFolder,
        stem_id: stem.id,
        srt_text: view.editingText,
        review_status: "needs_review",
      });
      view.editingStemId = "";
      view.editingText = "";
      await loadState();
      toast("Edited SRT saved. The timing is still estimated.");
    } catch (error) {
      toast(String(error?.message || error), true);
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
    body.replaceChildren();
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

    // Reference lyrics, shared by every stem
    const lyricsArea = textarea(view.lyrics, 6);
    lyricsArea.placeholder = "Paste the same reference lyrics used for the song's lyric timing.";
    lyricsArea.addEventListener("input", () => { view.lyrics = lyricsArea.value; });
    const modelSelect = makeSelect(TIMING_STEM_MODEL_OPTIONS.map((name) => ({ value: name, label: name })), view.modelName);
    modelSelect.addEventListener("change", () => { view.modelName = modelSelect.value || TIMING_STEM_MODEL; });
    const gapControl = makeCheckbox("Adjust gap timings with Stable-ts (optional)", view.adjustGaps);
    gapControl.input.addEventListener("change", () => { view.adjustGaps = gapControl.input.checked; });
    const gapThresholdInput = makeInput(String(view.gapDurationThreshold), "number");
    gapThresholdInput.min = "0";
    gapThresholdInput.max = "1";
    gapThresholdInput.step = "0.05";
    gapThresholdInput.addEventListener("input", () => {
      const number = Number(gapThresholdInput.value);
      view.gapDurationThreshold = Number.isFinite(number) ? Math.min(1, Math.max(0, number)) : TIMING_STEM_GAP_DEFAULT_THRESHOLD;
    });
    const gapOneSectionControl = makeCheckbox("Use one nonspeech section per gap", view.gapOneSection);
    gapOneSectionControl.input.addEventListener("change", () => { view.gapOneSection = gapOneSectionControl.input.checked; });
    body.append(section("Reference lyrics for timing", [
      lyricsArea,
      makeField("Whisper model", modelSelect),
      gapControl.wrapper,
      makeField("Gap adjustment duration threshold (0-1)", gapThresholdInput),
      gapOneSectionControl.wrapper,
      note(
        "Every stem is transcribed with the same reference lyrics so its lines can be approved line by line. "
        + "The model and gap adjustment change only the next generation or refinement; each saved result keeps its own settings. "
        + "Gap adjustment replaces segment timestamps with detected nonspeech sections and stays an estimate, never exact. "
        + "It is off by default and is never applied to timing that already exists.",
      ),
    ]));

    // Stems
    const stems = Array.isArray(data.stems) ? data.stems : [];
    const stemChildren = [];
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
      if (stem.timing?.stale) row.append(note("This stem's audio changed after its timing was generated, so the timing is stale.", "warn"));
      if (timingStemNeedsRegeneration(stem) && stem.timing) row.append(note("Approval is disabled until this stem's timing is generated again.", "warn"));
      if (Array.isArray(stem.timing?.warnings) && stem.timing.warnings.length) row.append(note(stem.timing.warnings.join("\n"), "warn"));
      const actions = document.createElement("div");
      actions.style.cssText = "display:flex;gap:6px;flex-wrap:wrap;";
      const generate = makeButton(stem.timing ? "Generate timing again" : "Generate timing", "primary");
      generate.onclick = () => generateTiming(stem);
      actions.append(generate);
      if (stem.timing) {
        const edit = makeButton("Review / edit SRT");
        edit.onclick = () => {
          view.editingStemId = String(stem.id);
          view.editingText = String(stem.timing?.srt_text || "");
          render();
        };
        const approveThis = makeButton("Approve as default source");
        approveThis.disabled = timingStemNeedsRegeneration(stem);
        approveThis.title = approveThis.disabled
          ? "Generate this stem's timing again before approving it."
          : "Approve this stem as the default timing source.";
        approveThis.onclick = () => approve(String(stem.id), view.lineOverrides);
        actions.append(edit, approveThis);
      }
      row.append(actions);
      if (stem.timing) {
        const cueCount = timingCueCount(stem) || parseTimingSrtCues(stem.timing?.srt_text || "").length;
        const refineWrap = document.createElement("div");
        refineWrap.style.cssText = "border:1px solid #1e3a5f;border-radius:7px;background:#081520;padding:8px;display:flex;flex-direction:column;gap:6px;";
        const refineTitle = document.createElement("div");
        refineTitle.textContent = "Refine selected lines (local second pass)";
        refineTitle.style.cssText = "font-size:12px;font-weight:800;color:#bae6fd;";
        const engineSelect = makeSelect(refinementEngineOptions, view.refineEngine);
        engineSelect.addEventListener("change", () => {
          view.refineEngine = normalizeRefinementEngine(engineSelect.value);
          render();
        });
        const whisperxMode = view.refineEngine === TIMING_STEM_WHISPERX_ENGINE;
        const refineLineInput = makeInput(view.refineInputs[String(stem.id)] || "");
        refineLineInput.placeholder = "1-based SRT line numbers, e.g. 2, 5-7";
        refineLineInput.addEventListener("input", () => { view.refineInputs[String(stem.id)] = refineLineInput.value; });
        const refinePaddingInput = makeInput(String(view.refinePadding), "number");
        refinePaddingInput.min = String(TIMING_STEM_REFINE_MIN_PADDING);
        refinePaddingInput.max = String(TIMING_STEM_REFINE_MAX_PADDING);
        refinePaddingInput.step = "0.05";
        refinePaddingInput.addEventListener("input", () => { view.refinePadding = refinePaddingSeconds(refinePaddingInput.value); });
        const refineGapControl = makeCheckbox("Adjust gap timings during refinement (optional)", view.refineAdjustGaps);
        refineGapControl.input.addEventListener("change", () => { view.refineAdjustGaps = refineGapControl.input.checked; });
        const refineButton = makeButton(whisperxMode ? "Get WhisperX candidates" : "Refine selected lines", "primary");
        refineButton.disabled = view.refiningStemId === String(stem.id) || timingStemNeedsRegeneration(stem);
        refineButton.title = refineButton.disabled
          ? (timingStemNeedsRegeneration(stem)
            ? "Generate this stem's timing again before refining its lines."
            : "Refinement is already running for this stem.")
          : (whisperxMode
            ? "Align the selected saved lyric lines on padded crops and show review candidates. Nothing is applied."
            : "Re-run the selected saved lyric lines from a padded crop of this stem's audio.");
        refineButton.onclick = async () => {
          let lines;
          let padding;
          let adjustGaps;
          try {
            lines = parseRefineLines(refineLineInput.value, cueCount);
            padding = refinePaddingSeconds(refinePaddingInput.value);
            adjustGaps = refineGapControl.input.checked;
          } catch (error) {
            toast(String(error?.message || error), true);
            return;
          }
          view.refineInputs[String(stem.id)] = refineLineInput.value;
          view.refinePadding = padding;
          view.refineAdjustGaps = adjustGaps;
          view.refiningStemId = String(stem.id);
          render();
          if (whisperxMode) {
            await collectWhisperxCandidates(stem, lines, padding);
          } else {
            await refineSelectedLines(stem, lines, padding, adjustGaps);
          }
          view.refiningStemId = "";
          render();
        };
        const refineGrid = document.createElement("div");
        refineGrid.style.cssText = "display:grid;grid-template-columns:minmax(0,0.9fr) minmax(0,1.1fr);gap:8px;";
        refineGrid.append(makeField("Refinement engine", engineSelect), makeField("Lines to refine", refineLineInput));
        const refinePaddingRow = makeField("Padding (0.25-1.0 s)", refinePaddingInput);
        refineWrap.append(
          refineTitle,
          refineGrid,
          refinePaddingRow,
          ...(whisperxMode ? [] : [refineGapControl.wrapper]),
          refineButton,
          note(
            whisperxMode
              ? `${TIMING_STEM_WHISPERX_NOTE} Each selected line is prepared as a padded crop, aligned on its exact saved text, and shown as `
                + "old vs candidate full-song timing with every word's time and score. Accept sends the candidate through the existing "
                + "refinement writer (which makes any approval stale); Reject only discards the candidate. Nothing is ever applied automatically."
              : `Each selected line is queued separately with the current Whisper model and that line's exact saved text, then mapped back to the full song. `
                + `The selected cue is replaced and the other lines are kept. A difference over ${0.15}s is reported for review, the timing stays estimated, `
                + "and any existing approval becomes stale until you approve it again.",
          ),
          ...(whisperxMode ? [note(whisperxAvailabilityNote, whisperxAvailable ? "muted" : "warn")] : []),
        );
        const refineResults = view.refineResults[String(stem.id)];
        if (Array.isArray(refineResults) && refineResults.length) {
          refineResults.forEach((result) => {
            if (result && result.ok) {
              refineWrap.append(note(timingStemRefineNotice(result).join("\n"), (Array.isArray(result.conflicts) && result.conflicts.length) ? "warn" : "muted"));
            } else if (result) {
              refineWrap.append(note(`Line ${result.line} was not refined: ${result.error || "unknown error"}`, "error"));
            }
          });
        }
        const candidateEntries = timingStemCandidatesFor(view.whisperxCandidates, stem.id);
        candidateEntries.forEach((entry) => {
          const line = Number(entry?.line ?? entry?.candidate?.line);
          if (entry?.ok && entry.candidate) {
            const candidate = entry.candidate;
            const hasWarnings = Array.isArray(candidate.warnings) && candidate.warnings.length;
            const candidateWrap = document.createElement("div");
            candidateWrap.style.cssText = "border:1px solid #164e63;border-radius:7px;background:#06131c;padding:8px;display:flex;flex-direction:column;gap:6px;";
            candidateWrap.append(note(timingStemWhisperxCandidateNotice(candidate).join("\n"), hasWarnings ? "warn" : "muted"));
            const candidateActions = document.createElement("div");
            candidateActions.style.cssText = "display:flex;gap:6px;flex-wrap:wrap;";
            const accept = makeButton("Accept candidate", "primary");
            accept.onclick = () => acceptWhisperxCandidate(stem, entry);
            const reject = makeButton("Reject candidate");
            reject.onclick = () => rejectWhisperxCandidate(stem, entry);
            candidateActions.append(accept, reject);
            candidateWrap.append(candidateActions);
            refineWrap.append(candidateWrap);
            return;
          }
          const failedWrap = document.createElement("div");
          failedWrap.style.cssText = "display:flex;flex-direction:column;gap:6px;";
          failedWrap.append(note(`Line ${line} was not aligned with WhisperX: ${entry?.error || "unknown error"}`, "error"));
          const dismiss = makeButton("Dismiss");
          dismiss.onclick = () => rejectWhisperxCandidate(stem, entry);
          failedWrap.append(dismiss);
          refineWrap.append(failedWrap);
        });
        row.append(refineWrap);
      }
      if (view.editingStemId === String(stem.id)) {
        const editor = textarea(view.editingText, 12);
        editor.addEventListener("input", () => { view.editingText = editor.value; });
        const editorActions = document.createElement("div");
        editorActions.style.cssText = "display:flex;gap:6px;";
        const save = makeButton("Save edited SRT", "primary");
        save.onclick = () => saveEditedSrt(stem);
        const cancel = makeButton("Cancel");
        cancel.onclick = () => {
          view.editingStemId = "";
          view.editingText = "";
          render();
        };
        editorActions.append(save, cancel);
        row.append(editor, editorActions);
        const check = validateTimingCues(parseTimingSrtCues(editor.value), stem.duration_seconds);
        row.append(note(check.ok ? "Timing cues are valid (finite, increasing, no overlaps)." : check.problems.join("\n"), check.ok ? "muted" : "error"));
      }
      stemChildren.push(row);
    }
    body.append(section("Stems", stemChildren));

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
  return { close: () => backdrop.remove(), reload: () => loadState() };
}
