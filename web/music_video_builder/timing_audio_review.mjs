import { postJson } from "./comfy_api.mjs";
import { makeButton, makeField, makeInput } from "./controls.mjs";

// Inline audio-review workspace for a held WhisperX timing candidate. It plays the candidate's prepared
// crop (never the main project audio), shows the old cue and the proposed line in full-song time, and
// lets the reviewer move only the line start/end before a manual Accept. Word times and scores stay
// read-only evidence. The module owns its audio element, animation frames, timers and listeners; the
// caller must call ``destroy()`` when the panel closes or the candidate goes away.

export const TIMING_AUDIO_REVIEW_MIN_DURATION_SECONDS = 0.05;
export const TIMING_AUDIO_REVIEW_MAX_ZOOM = 32;
export const TIMING_AUDIO_REVIEW_DEFAULT_MAX_POINTS = 2400;
export const TIMING_AUDIO_REVIEW_NUDGE_SECONDS = 0.05;

const REVIEW_AUDIO_ROUTE = "/vrgdg/music_builder/timing_stems/review_audio";
const REVIEW_PEAKS_ROUTE = "/vrgdg/music_builder/timing_stems/review_peaks";
const ROUND_DIGITS = 3;
const EPSILON = 0.0005;

// Canvas palette matches the Builder's dark surface. Ranges are told apart by colour and by their own
// start/end lines, never by nesting another card inside the candidate card.
const COLORS = {
  surface: "#0b1220",
  grid: "rgba(148, 163, 184, 0.16)",
  peak: "#38bdf8",
  old: "#f59e0b",
  oldFill: "rgba(245, 158, 11, 0.16)",
  candidate: "#22d3ee",
  candidateFill: "rgba(34, 211, 238, 0.14)",
  vad: "#a78bfa",
  vadFill: "rgba(167, 139, 250, 0.14)",
  playhead: "#f8fafc",
  word: "#e2e8f0",
  label: "#cbd5e1",
  muted: "#94a3b8",
};

function finite(value, fallback = NaN) {
  const number = Number(value);
  return Number.isFinite(number) ? number : fallback;
}

function roundTime(value) {
  const number = Number(value);
  if (!Number.isFinite(number)) return 0;
  return Math.round(number * (10 ** ROUND_DIGITS)) / (10 ** ROUND_DIGITS);
}

function deepClone(value) {
  if (typeof structuredClone === "function") return structuredClone(value);
  return JSON.parse(JSON.stringify(value));
}

// Full-song seconds to crop-local seconds and back. The crop-local value is what the candidate payload
// stores; the full-song value is what the reviewer sees and what ``candidate.candidate`` stores.
export function timingReviewToLocal(fullSeconds, cropStart) {
  const full = finite(fullSeconds);
  const start = finite(cropStart);
  if (!Number.isFinite(full) || !Number.isFinite(start)) return NaN;
  return roundTime(full - start);
}

export function timingReviewToFull(localSeconds, cropStart) {
  const local = finite(localSeconds);
  const start = finite(cropStart);
  if (!Number.isFinite(local) || !Number.isFinite(start)) return NaN;
  return roundTime(start + local);
}

// Clamp a line range inside the prepared crop and keep a small positive duration. The edited range may
// become shorter than one word; word times are evidence, not boundaries, and are never rewritten.
export function clampTimingReviewRange(
  start,
  end,
  cropStart,
  cropEnd,
  minDuration = TIMING_AUDIO_REVIEW_MIN_DURATION_SECONDS,
) {
  const cropFrom = finite(cropStart);
  const cropTo = finite(cropEnd);
  if (!Number.isFinite(cropFrom) || !Number.isFinite(cropTo) || cropTo <= cropFrom) {
    throw new Error("The prepared crop has no usable range, so the line cannot be edited.");
  }
  const minimum = Math.max(0, Math.min(finite(minDuration, TIMING_AUDIO_REVIEW_MIN_DURATION_SECONDS), cropTo - cropFrom));
  let low = finite(start, cropFrom);
  let high = finite(end, cropTo);
  low = Math.min(Math.max(low, cropFrom), cropTo);
  high = Math.min(Math.max(high, cropFrom), cropTo);
  if (high - low < minimum) {
    if (low + minimum <= cropTo) high = low + minimum;
    else {
      high = cropTo;
      low = Math.max(cropFrom, cropTo - minimum);
    }
  }
  return { start: roundTime(low), end: roundTime(high) };
}

function clampBoundary(value, minimum, maximum) {
  const number = finite(value, minimum);
  return roundTime(Math.min(Math.max(number, minimum), maximum));
}

// Query for GET review_audio. The prepared crop hash is the cache version, so reopening the same
// candidate reuses the same URL (and the browser's copy) instead of restarting the download.
export function timingReviewAudioUrl({
  projectFolder,
  stemId,
  line,
  cropToken,
  cropSha256,
} = {}) {
  const folder = String(projectFolder || "").trim();
  const stem = String(stemId || "").trim();
  const token = String(cropToken || "").trim();
  const sha = String(cropSha256 || "").trim();
  const number = Number(line);
  if (!folder) throw new Error("The review audio needs a project folder.");
  if (!stem) throw new Error("The review audio needs a timing stem.");
  if (!Number.isInteger(number) || number < 1) throw new Error("The review audio needs a 1-based line number.");
  if (!token) throw new Error("The prepared crop token is missing. Prepare the crop again.");
  if (!sha) throw new Error("The prepared crop hash is missing. Prepare the crop again.");
  const query = [
    ["project_folder", folder],
    ["stem_id", stem],
    ["line", String(number)],
    ["crop_token", token],
    ["crop_sha256", sha],
  ].map(([key, value]) => `${key}=${encodeURIComponent(value)}`).join("&");
  return `${REVIEW_AUDIO_ROUTE}?${query}`;
}

// Body for POST review_peaks. ``max_points`` bounds the returned waveform; the canvas asks for enough
// columns for a wide panel and no more.
export function timingReviewPeaksRequest({
  projectFolder,
  stemId,
  line,
  cropToken,
  cropSha256,
  cropStart,
  cropEnd,
  maxPoints = TIMING_AUDIO_REVIEW_DEFAULT_MAX_POINTS,
} = {}) {
  const folder = String(projectFolder || "").trim();
  const stem = String(stemId || "").trim();
  const token = String(cropToken || "").trim();
  const sha = String(cropSha256 || "").trim();
  const number = Number(line);
  if (!folder) throw new Error("The peaks request needs a project folder.");
  if (!stem) throw new Error("The peaks request needs a timing stem.");
  if (!Number.isInteger(number) || number < 1) throw new Error("The peaks request needs a 1-based line number.");
  if (!token) throw new Error("The prepared crop token is missing. Prepare the crop again.");
  if (!sha) throw new Error("The prepared crop hash is missing. Prepare the crop again.");
  const points = Math.min(20000, Math.max(100, Math.round(finite(maxPoints, TIMING_AUDIO_REVIEW_DEFAULT_MAX_POINTS))));
  const request = {
    project_folder: folder,
    stem_id: stem,
    line: number,
    crop_token: token,
    crop_sha256: sha,
    max_points: points,
  };
  if (cropStart !== undefined && cropEnd !== undefined) {
    request.crop_start = finite(cropStart);
    request.crop_end = finite(cropEnd);
  }
  return request;
}

export function timingReviewCandidateSnapshot(candidate) {
  return deepClone(candidate && typeof candidate === "object" ? candidate : {});
}

// Copy the line range into the real candidate: ``candidate.candidate`` carries full-song seconds and the
// payload segments carry crop-local seconds, because that is what refine_apply maps back. Words, scores,
// the source/SRT hashes, the prepared cue and every crop binding are left exactly as prepared.
export function applyTimingReviewRange(candidate, start, end) {
  if (!candidate || typeof candidate !== "object") throw new Error("There is no candidate to edit.");
  const cropStart = finite(candidate.crop_start);
  const cropEnd = finite(candidate.crop_end);
  const range = clampTimingReviewRange(start, end, cropStart, cropEnd);
  const localStart = timingReviewToLocal(range.start, cropStart);
  const localEnd = timingReviewToLocal(range.end, cropStart);
  const target = candidate.candidate && typeof candidate.candidate === "object" ? candidate.candidate : {};
  target.start = roundTime(range.start);
  target.end = roundTime(range.end);
  candidate.candidate = target;
  const old = candidate.old && typeof candidate.old === "object" ? candidate.old : null;
  if (old && Number.isFinite(finite(old.start))) candidate.start_delta = roundTime(target.start - finite(old.start));
  if (old && Number.isFinite(finite(old.end))) candidate.end_delta = roundTime(target.end - finite(old.end));
  const segments = candidate.payload && Array.isArray(candidate.payload.segments)
    ? candidate.payload.segments.filter((segment) => segment && typeof segment === "object")
    : [];
  if (segments.length) {
    if (segments.length === 1) {
      segments[0].start = localStart;
      segments[0].end = localEnd;
    } else {
      // WhisperX candidates normally have one segment. If a payload ever carries several, keep their
      // internal order, move the outer boundaries, and keep every segment inside the edited range so
      // refine_apply cannot reject the candidate for running outside the crop.
      const first = segments[0];
      const last = segments[segments.length - 1];
      first.start = roundTime(Math.min(localStart, localEnd));
      last.end = roundTime(Math.max(localStart, localEnd));
      segments.forEach((segment, index) => {
        const from = index === 0 ? first.start : finite(segment.start, localStart);
        const to = index === segments.length - 1 ? last.end : finite(segment.end, localEnd);
        segment.start = roundTime(Math.min(Math.max(from, localStart), localEnd));
        segment.end = roundTime(Math.min(Math.max(to, segment.start), localEnd));
      });
    }
  }
  return candidate;
}

// Cancel edits: put the original line range and the original payload segment bounds back, without
// touching words or any prepared binding (they were never editable).
export function restoreTimingReviewCandidate(candidate, snapshot) {
  if (!candidate || typeof candidate !== "object") throw new Error("There is no candidate to restore.");
  if (!snapshot || typeof snapshot !== "object") throw new Error("There is no original candidate range to restore.");
  const target = candidate.candidate && typeof candidate.candidate === "object" ? candidate.candidate : {};
  const original = snapshot.candidate && typeof snapshot.candidate === "object" ? snapshot.candidate : {};
  ["start", "end"].forEach((key) => {
    if (Number.isFinite(finite(original[key]))) target[key] = roundTime(original[key]);
  });
  candidate.candidate = target;
  if (Number.isFinite(finite(snapshot.start_delta))) candidate.start_delta = snapshot.start_delta;
  else delete candidate.start_delta;
  if (Number.isFinite(finite(snapshot.end_delta))) candidate.end_delta = snapshot.end_delta;
  else delete candidate.end_delta;
  const segments = candidate.payload && Array.isArray(candidate.payload.segments) ? candidate.payload.segments : [];
  const originalSegments = snapshot.payload && Array.isArray(snapshot.payload.segments)
    ? snapshot.payload.segments
    : [];
  segments.forEach((segment, index) => {
    const source = originalSegments[index];
    if (!segment || typeof segment !== "object" || !source || typeof source !== "object") return;
    if (Number.isFinite(finite(source.start))) segment.start = roundTime(source.start);
    if (Number.isFinite(finite(source.end))) segment.end = roundTime(source.end);
  });
  return candidate;
}

// Old cue, proposed line, VAD selection and words, all in full-song seconds for one consistent axis.
export function timingReviewRanges(candidate = {}) {
  const cropStart = finite(candidate.crop_start);
  const cropEnd = finite(candidate.crop_end);
  const oldRange = candidate.old && Number.isFinite(finite(candidate.old.start)) && Number.isFinite(finite(candidate.old.end))
    ? { start: roundTime(candidate.old.start), end: roundTime(candidate.old.end) }
    : null;
  const next = candidate.candidate || {};
  const candidateRange = Number.isFinite(finite(next.start)) && Number.isFinite(finite(next.end))
    ? { start: roundTime(next.start), end: roundTime(next.end) }
    : null;
  let vadRange = null;
  const selection = candidate.crop_selection;
  if (selection && selection.enabled === true && selection.local && Number.isFinite(finite(cropStart))) {
    const localStart = finite(selection.local.start);
    const localEnd = finite(selection.local.end);
    if (Number.isFinite(localStart) && Number.isFinite(localEnd)) {
      vadRange = {
        start: timingReviewToFull(localStart, cropStart),
        end: timingReviewToFull(localEnd, cropStart),
        confident: selection.confident === true,
      };
    }
  }
  return {
    cropStart,
    cropEnd,
    cropDuration: Number.isFinite(cropStart) && Number.isFinite(cropEnd) ? roundTime(cropEnd - cropStart) : NaN,
    oldRange,
    candidateRange,
    vadRange,
    words: timingReviewWordMarkers(candidate),
  };
}

export function timingReviewWordMarkers(candidate = {}) {
  const cropStart = finite(candidate.crop_start);
  const words = Array.isArray(candidate.words) ? candidate.words : [];
  const markers = [];
  for (const word of words) {
    if (!word || typeof word !== "object") continue;
    const localStart = finite(word.local_start);
    const localEnd = finite(word.local_end);
    const start = Number.isFinite(localStart) && Number.isFinite(cropStart)
      ? timingReviewToFull(localStart, cropStart)
      : finite(word.start);
    const end = Number.isFinite(localEnd) && Number.isFinite(cropStart)
      ? timingReviewToFull(localEnd, cropStart)
      : finite(word.end);
    if (!Number.isFinite(start) || !Number.isFinite(end)) continue;
    const score = word.score === null || word.score === undefined ? NaN : finite(word.score);
    markers.push({
      text: String(word.text || ""),
      start: roundTime(start),
      end: roundTime(end),
      score: Number.isFinite(score) ? score : null,
    });
  }
  return markers;
}

// Visible crop-local window for the canvas. Zoom 1 is the whole crop; above that the window centres on
// the edited line and stays inside the crop.
export function timingReviewVisibleWindow({
  zoom = 1,
  cropDuration = 0,
  focusStart = 0,
  focusEnd = 0,
  minSpan = 0,
} = {}) {
  const total = Math.max(0, finite(cropDuration, 0));
  const factor = Math.min(TIMING_AUDIO_REVIEW_MAX_ZOOM, Math.max(1, finite(zoom, 1)));
  if (total <= 0) return { start: 0, end: 0, duration: 0, zoom: factor };
  // A zoomed window never gets narrower than ``minSpan`` (the caller passes the edited line plus a
  // margin), so the drag handles for a long line cannot disappear off-screen.
  const width = Math.max(total / factor, Math.min(total, Math.max(0, finite(minSpan, 0))));
  const from = finite(focusStart, total / 2);
  const to = finite(focusEnd, total / 2);
  const center = Math.min(Math.max((from + to) / 2, 0), total);
  const start = Math.min(Math.max(center - (width / 2), 0), total - width);
  return {
    start: roundTime(start),
    end: roundTime(start + width),
    duration: roundTime(width),
    zoom: factor,
  };
}

// One value per canvas column, read from the server's peak array. Accepts a plain amplitude list or
// [left, right] pairs and never returns NaN.
export function timingReviewPeakColumns(peaks, columns) {
  const list = Array.isArray(peaks) ? peaks : [];
  const width = Math.max(1, Math.round(finite(columns, 1)));
  const values = new Float32Array(width);
  if (!list.length) return values;
  for (let column = 0; column < width; column += 1) {
    const index = Math.min(list.length - 1, Math.floor((column / width) * list.length));
    const entry = list[index];
    let value;
    if (Array.isArray(entry)) {
      value = Math.max(Math.abs(finite(entry[0], 0)), Math.abs(finite(entry[1], 0)));
    } else {
      value = Math.abs(finite(entry, 0));
    }
    values[column] = Math.min(1, value);
  }
  return values;
}

// The peaks that belong to the visible crop-local window. Zoom changes only the window, so the waveform
// must be sliced to it; drawing the whole crop inside a zoomed window would show peaks from the wrong
// times. ``cropDuration`` is the full crop length the peak array spans.
export function timingReviewPeakSlice(peaks, { windowStart = 0, windowEnd = 0, cropDuration = 0 } = {}) {
  const list = Array.isArray(peaks) ? peaks : [];
  if (!list.length) return [];
  const total = finite(cropDuration, 0);
  if (!(total > 0)) return list.slice();
  const from = Math.min(Math.max(finite(windowStart, 0), 0), total);
  const to = Math.min(Math.max(finite(windowEnd, total), 0), total);
  if (!(to > from)) return list.slice();
  const first = Math.min(list.length - 1, Math.floor((from / total) * list.length));
  const last = Math.min(list.length, Math.max(first + 1, Math.ceil((to / total) * list.length)));
  return list.slice(first, last);
}

// Full-song clock for labels, the playhead readout and the numeric fields: m:ss.mmm, or h:mm:ss.mmm.
export function timingReviewFormatTime(seconds) {
  const totalMs = Math.max(0, Math.round(finite(seconds, 0) * 1000));
  const ms = totalMs % 1000;
  const totalSeconds = Math.floor(totalMs / 1000);
  const sec = totalSeconds % 60;
  const totalMinutes = Math.floor(totalSeconds / 60);
  const min = totalMinutes % 60;
  const hours = Math.floor(totalMinutes / 60);
  const base = `${min}:${String(sec).padStart(2, "0")}.${String(ms).padStart(3, "0")}`;
  return hours > 0 ? `${hours}:${String(min).padStart(2, "0")}:${String(sec).padStart(2, "0")}.${String(ms).padStart(3, "0")}` : base;
}

function secondsLabel(value) {
  return `${Number(value).toFixed(3)}s`;
}

// Builds the inline panel. The returned object keeps the audio element alive across parent re-renders:
// ``detach()`` takes the panel out of the DOM without pausing, and ``destroy()`` is the only thing that
// stops audio, animation frames, timers and listeners. Callers must destroy it on close, candidate
// switch, Accept/Reject and before the parent throws its DOM away for good.
export function createTimingAudioReviewPanel(options = {}) {
  const candidate = options.candidate;
  if (!candidate || typeof candidate !== "object") throw new Error("There is no candidate to review.");
  const projectFolder = String(options.projectFolder || "").trim();
  const request = typeof options.postJson === "function" ? options.postJson : postJson;
  const stemId = String(options.stemId || candidate.stem_id || "").trim();
  const line = Number(options.line ?? candidate.line);
  // Accepted history used to be a read-only review. It is now editable too: the same line start/end
  // fields, nudges, drag handles and Cancel are built, and an explicit "Apply edited timing" action
  // updates the saved SRT through the normal save_lines path instead of the refinement writer. The
  // flag only changes the action label and the explanatory text; it never disables editing.
  const acceptedHistory = options.acceptedHistory === true || options.readOnly === true;
  const cropStart = finite(candidate.crop_start);
  const cropEnd = finite(candidate.crop_end);
  const cropDuration = cropEnd - cropStart;
  if (!projectFolder) throw new Error("The audio review needs a project folder.");
  if (!Number.isFinite(cropStart) || !Number.isFinite(cropEnd) || cropDuration <= EPSILON) {
    throw new Error("This candidate has no prepared crop to review. Prepare the crop again.");
  }
  const original = timingReviewCandidateSnapshot(options.originalCandidate || candidate);
  const initial = candidate.candidate && Number.isFinite(finite(candidate.candidate.start)) && Number.isFinite(finite(candidate.candidate.end))
    ? clampTimingReviewRange(candidate.candidate.start, candidate.candidate.end, cropStart, cropEnd)
    : clampTimingReviewRange(cropStart, cropEnd, cropStart, cropEnd);
  let editStart = initial.start;
  let editEnd = initial.end;
  // The text last written into the numeric fields. A deferred `change` echo is ignored when the field
  // still shows this value, so a late event cannot replay an edit after Cancel/Close/Accept/Reject.
  let appliedStartText = editStart.toFixed(3);
  let appliedEndText = editEnd.toFixed(3);
  let suppressRangeInputChange = false;
  let zoom = 1;
  let loop = false;
  let playing = false;
  let destroyed = false;
  let playheadLocal = Math.max(0, Math.min(cropDuration, editStart - cropStart));
  let lastWindow = timingReviewVisibleWindow({ zoom, cropDuration, focusStart: editStart - cropStart, focusEnd: editEnd - cropStart });
  let activeRange = null;
  let rafId = null;
  let guardTimer = null;
  const audioListeners = [];
  const disposers = [];
  let peaks = [];
  let peaksState = "loading";
  let audioInfo = "";
  let audioInfoRate = 0;
  let audioInfoChannels = 0;
  let cropMismatch = false;
  let urlError = "";
  let pendingPlay = null;
  let resizeObserver = null;

  const element = document.createElement("div");
  element.setAttribute("data-slot", "timing-audio-review");
  element.style.cssText = "display:flex;flex-direction:column;gap:8px;padding:8px 0 0;border-top:1px dashed #1e3a5f;";

  const header = document.createElement("div");
  header.style.cssText = "display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;";
  const title = document.createElement("div");
  title.textContent = `Audio review — line ${line}`;
  title.style.cssText = "font-size:12px;font-weight:800;color:#bae6fd;";
  const closeButton = makeButton("Close review");
  closeButton.title = "Close the audio review without discarding the candidate or its edits.";
  header.append(title, closeButton);

  const summary = document.createElement("div");
  summary.style.cssText = "font-size:11px;line-height:1.5;color:#cbd5e1;white-space:pre-wrap;";
  const status = document.createElement("div");
  status.setAttribute("role", "status");
  status.setAttribute("aria-live", "polite");
  status.style.cssText = "font-size:11px;line-height:1.45;color:#a5f3fc;min-height:14px;white-space:pre-wrap;";

  const canvasWrap = document.createElement("div");
  canvasWrap.style.cssText = "position:relative;width:100%;";
  const canvas = document.createElement("canvas");
  canvas.tabIndex = 0;
  canvas.setAttribute("role", "img");
  canvas.setAttribute("aria-label", `Waveform of the prepared crop for line ${line}. Use the arrow keys to seek.`);
  canvas.style.cssText = "display:block;width:100%;height:196px;border:1px solid #334155;border-radius:6px;background:#0b1220;touch-action:none;cursor:crosshair;outline-offset:2px;";
  canvasWrap.append(canvas);

  const legend = document.createElement("div");
  legend.style.cssText = "display:flex;flex-wrap:wrap;gap:10px;font-size:11px;color:#cbd5e1;";
  function legendItem(color, text) {
    const item = document.createElement("span");
    item.style.cssText = "display:inline-flex;align-items:center;gap:5px;";
    const swatch = document.createElement("span");
    swatch.style.cssText = `display:inline-block;width:10px;height:10px;border-radius:2px;background:${color};`;
    const label = document.createElement("span");
    label.textContent = text;
    item.append(swatch, label);
    return item;
  }
  const oldLegend = legendItem(COLORS.old, "Old cue");
  const candidateLegend = legendItem(COLORS.candidate, "Candidate / edited line");
  const vadLegend = legendItem(COLORS.vad, "VAD selection");
  const playheadLegend = legendItem(COLORS.playhead, "Playhead");
  legend.append(oldLegend, candidateLegend);
  if (timingReviewRanges(candidate).vadRange) legend.append(vadLegend);
  legend.append(playheadLegend);

  const transport = document.createElement("div");
  transport.style.cssText = "display:flex;flex-wrap:wrap;gap:6px;align-items:center;";
  const playButton = makeButton("Play", "primary");
  playButton.title = "Play from the playhead to the end of the edited line. Playback never starts by itself.";
  const stopButton = makeButton("Stop");
  const playEditedButton = makeButton("Play edited range");
  const playCropButton = makeButton("Play whole crop");
  const loopButton = makeButton("Loop: off");
  loopButton.setAttribute("aria-pressed", "false");
  loopButton.title = "Loop the range that was last played (the edited line by default).";
  const zoomOutButton = makeButton("Zoom −");
  const zoomInButton = makeButton("Zoom +");
  transport.append(playButton, stopButton, playEditedButton, playCropButton, loopButton, zoomOutButton, zoomInButton);

  const editRow = document.createElement("div");
  editRow.style.cssText = "display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:8px;align-items:end;";
  const startInput = makeInput(editStart.toFixed(3), "number");
  startInput.min = String(roundTime(cropStart));
  startInput.max = String(roundTime(cropEnd));
  startInput.step = "0.001";
  startInput.setAttribute("aria-label", `Line ${line} start in full-song seconds`);
  const endInput = makeInput(editEnd.toFixed(3), "number");
  endInput.min = String(roundTime(cropStart));
  endInput.max = String(roundTime(cropEnd));
  endInput.step = "0.001";
  endInput.setAttribute("aria-label", `Line ${line} end in full-song seconds`);
  const startNudgeRow = document.createElement("div");
  startNudgeRow.style.cssText = "display:flex;gap:4px;";
  const startMinus = makeButton(`−${TIMING_AUDIO_REVIEW_NUDGE_SECONDS}s`);
  startMinus.title = "Move the line start earlier by 0.05s.";
  const startPlus = makeButton(`+${TIMING_AUDIO_REVIEW_NUDGE_SECONDS}s`);
  startPlus.title = "Move the line start later by 0.05s.";
  startNudgeRow.append(startMinus, startPlus);
  const endNudgeRow = document.createElement("div");
  endNudgeRow.style.cssText = "display:flex;gap:4px;";
  const endMinus = makeButton(`−${TIMING_AUDIO_REVIEW_NUDGE_SECONDS}s`);
  endMinus.title = "Move the line end earlier by 0.05s.";
  const endPlus = makeButton(`+${TIMING_AUDIO_REVIEW_NUDGE_SECONDS}s`);
  endPlus.title = "Move the line end later by 0.05s.";
  endNudgeRow.append(endMinus, endPlus);
  const startFieldRow = document.createElement("div");
  startFieldRow.style.cssText = "display:flex;flex-direction:column;gap:4px;";
  startFieldRow.append(makeField("Start (full-song seconds)", startInput), startNudgeRow);
  const endFieldRow = document.createElement("div");
  endFieldRow.style.cssText = "display:flex;flex-direction:column;gap:4px;";
  endFieldRow.append(makeField("End (full-song seconds)", endInput), endNudgeRow);
  const restoreButton = makeButton("Cancel edits");
  restoreButton.title = "Restore the candidate's original line range. Words and scores were never edited.";
  editRow.append(startFieldRow, endFieldRow, restoreButton);

  const actions = document.createElement("div");
  actions.style.cssText = "display:flex;flex-wrap:wrap;gap:6px;align-items:center;";
  const acceptButton = makeButton(acceptedHistory ? "Apply edited timing" : "Accept reviewed candidate", "primary");
  acceptButton.title = acceptedHistory
    ? "Save this line's edited start/end through the normal SRT save with the current revision. This does not create a new refinement, does not call refine_apply, and keeps the accepted history entry."
    : "Apply this line through the existing refinement writer with the quality hold overridden. Warnings are retained.";
  const rejectButton = makeButton("Reject candidate");
  rejectButton.title = "Discard this candidate. The SRT and word timings are not changed.";
  // Accepted history is already applied, so it has no Reject-as-undo: Dismiss in the candidate list hides
  // the history entry, and "Apply edited timing" saves a new range without a second refinement.
  actions.append(acceptButton, ...(acceptedHistory ? [] : [rejectButton]));

  const detail = document.createElement("div");
  detail.style.cssText = "font-size:11px;line-height:1.5;color:#94a3b8;white-space:pre-wrap;";

  element.append(
    header,
    summary,
    status,
    canvasWrap,
    legend,
    transport,
    editRow,
    actions,
    detail,
  );

  const audio = new Audio();
  audio.preload = "auto";
  audio.setAttribute("aria-label", `Prepared crop audio for line ${line}`);
  audio.style.display = "none";
  element.append(audio);
  try {
    audio.src = timingReviewAudioUrl({
      projectFolder,
      stemId,
      line,
      cropToken: candidate.crop_token,
      cropSha256: candidate.crop_sha256,
    });
  } catch (error) {
    urlError = String(error?.message || error);
    cropMismatch = true;
    setStatus(urlError, "error");
    acceptButton.disabled = true;
    playButton.disabled = true;
    playEditedButton.disabled = true;
    playCropButton.disabled = true;
  }

  function on(target, type, handler, opts) {
    target.addEventListener(type, handler, opts);
    audioListeners.push(() => target.removeEventListener(type, handler, opts));
  }

  function setStatus(text, tone = "info") {
    if (destroyed) return;
    status.textContent = String(text || "");
    status.style.color = tone === "error" ? "#fecaca" : tone === "warn" ? "#fde68a" : "#a5f3fc";
  }

  function currentRange() {
    return clampTimingReviewRange(editStart, editEnd, cropStart, cropEnd);
  }

  function syncSummary() {
    const localStart = editStart - cropStart;
    const localEnd = editEnd - cropStart;
    const ranges = timingReviewRanges(candidate);
    const parts = [
      `Old cue ${ranges.oldRange ? `${secondsLabel(ranges.oldRange.start)}–${secondsLabel(ranges.oldRange.end)}` : "not available"} · `
      + `candidate line ${secondsLabel(editStart)}–${secondsLabel(editEnd)} (full song).`,
      `Prepared crop ${secondsLabel(cropStart)}–${secondsLabel(cropEnd)} (${secondsLabel(cropDuration)}). `
      + `Crop-local ${secondsLabel(localStart)}–${secondsLabel(localEnd)}.`,
    ];
    if (ranges.vadRange) {
      parts.push(`VAD selection ${secondsLabel(ranges.vadRange.start)}–${secondsLabel(ranges.vadRange.end)}${ranges.vadRange.confident ? "" : " (uncertain)"}.`);
    }
    if (audioInfo) parts.push(audioInfo);
    if (acceptedHistory) parts.push("Accepted history editing: playback, seek, zoom and the same line start/end edits as a pending candidate. Apply edited timing saves the new range through the normal SRT save; Cancel edits restores the applied range.");
    summary.textContent = parts.join("\n");
    canvas.setAttribute(
      "aria-label",
      `Waveform of the prepared crop for line ${line}. Candidate ${secondsLabel(editStart)} to ${secondsLabel(editEnd)} full song. `
      + (acceptedHistory
        ? "Accepted history. Arrow keys seek; the numeric fields edit only the line start and end before Apply edited timing."
        : "Arrow keys seek; the numeric fields edit only the line start and end."),
    );
  }

  function syncDetail() {
    const warnings = Array.isArray(candidate.warnings) ? candidate.warnings : [];
    const reasons = Array.isArray(candidate.quality_reasons) ? candidate.quality_reasons : [];
    const words = Array.isArray(candidate.words) ? candidate.words : [];
    const mean = candidate.mean_word_score === null || candidate.mean_word_score === undefined
      ? NaN : finite(candidate.mean_word_score);
    const lowest = candidate.min_word_score === null || candidate.min_word_score === undefined
      ? NaN : finite(candidate.min_word_score);
    const lines = [
      `${words.length} word(s)${Number.isFinite(mean) ? `, mean score ${mean.toFixed(3)}` : ""}${Number.isFinite(lowest) ? `, lowest ${lowest.toFixed(3)}` : ""}. Word markers are read-only.`,
    ];
    if (acceptedHistory) {
      lines.push("Accepted history: edit the line start/end and use Apply edited timing to save the range through the normal SRT save. Dismiss in the candidate list only hides this entry and never undoes the timing.");
    }
    if (candidate.auto_acceptable === false) {
      lines.push("Held for review: listening and a manual Accept may override the quality hold; warnings stay with the accepted record.");
    }
    reasons.slice(0, 4).forEach((reason) => lines.push(`Quality gate: ${String(reason)}`));
    warnings.slice(0, 4).forEach((warning) => lines.push(String(warning)));
    if (warnings.length > 4) lines.push(`…and ${warnings.length - 4} more warning(s).`);
    detail.textContent = lines.join("\n");
    detail.style.color = candidate.auto_acceptable === false || warnings.length ? "#fde68a" : "#94a3b8";
  }

  function syncInputs() {
    if (document.activeElement !== startInput) {
      startInput.value = editStart.toFixed(3);
      appliedStartText = startInput.value;
    }
    if (document.activeElement !== endInput) {
      endInput.value = editEnd.toFixed(3);
      appliedEndText = endInput.value;
    }
    startInput.max = String(roundTime(editEnd - TIMING_AUDIO_REVIEW_MIN_DURATION_SECONDS));
    endInput.min = String(roundTime(editStart + TIMING_AUDIO_REVIEW_MIN_DURATION_SECONDS));
  }

  function syncTransport() {
    playButton.textContent = playing ? "Pause" : "Play";
    loopButton.textContent = loop ? "Loop: on" : "Loop: off";
    loopButton.setAttribute("aria-pressed", loop ? "true" : "false");
    zoomOutButton.disabled = zoom <= 1;
    zoomInButton.disabled = zoom >= TIMING_AUDIO_REVIEW_MAX_ZOOM;
    const blocked = cropMismatch;
    playButton.disabled = blocked;
    playEditedButton.disabled = blocked;
    playCropButton.disabled = blocked;
    acceptButton.disabled = blocked;
  }

  function localToX(local) {
    if (!lastWindow.duration) return 0;
    return ((local - lastWindow.start) / lastWindow.duration) * canvas.clientWidth;
  }

  function xToLocal(clientX) {
    const rect = canvas.getBoundingClientRect();
    if (!rect.width) return 0;
    const fraction = Math.min(1, Math.max(0, (clientX - rect.left) / rect.width));
    return lastWindow.start + fraction * lastWindow.duration;
  }

  function draw() {
    if (destroyed) return;
    const width = Math.max(240, Math.round(canvas.clientWidth || canvasWrap.clientWidth || 480));
    const height = 196;
    const dpr = typeof window !== "undefined" && Number(window.devicePixelRatio) ? Number(window.devicePixelRatio) : 1;
    if (canvas.width !== Math.round(width * dpr) || canvas.height !== Math.round(height * dpr)) {
      canvas.width = Math.round(width * dpr);
      canvas.height = Math.round(height * dpr);
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);
    ctx.fillStyle = COLORS.surface;
    ctx.fillRect(0, 0, width, height);
    lastWindow = timingReviewVisibleWindow({
      zoom,
      cropDuration,
      focusStart: (editStart - cropStart),
      focusEnd: (editEnd - cropStart),
      minSpan: Math.max(0, (editEnd - editStart)) * 1.2,
    });
    const rulerHeight = 18;
    const waveTop = rulerHeight + 4;
    const waveBottom = height - 14;
    const mid = waveTop + ((waveBottom - waveTop) / 2);
    const waveHeight = waveBottom - waveTop;
    const localStart = editStart - cropStart;
    const localEnd = editEnd - cropStart;

    // Old cue and VAD bands sit behind the waveform so the peaks stay readable.
    const ranges = timingReviewRanges(candidate);
    function band(range, fill) {
      if (!range) return;
      const from = localToX(range.start - cropStart);
      const to = localToX(range.end - cropStart);
      ctx.fillStyle = fill;
      ctx.fillRect(Math.min(from, to), waveTop, Math.max(1, Math.abs(to - from)), waveHeight);
    }
    band(ranges.oldRange, COLORS.oldFill);
    band(ranges.vadRange, COLORS.vadFill);

    // Peaks, or a readable message when the server could not supply them. Only the peaks inside the
    // visible window are drawn, so a zoomed waveform matches the ruler, handles and playhead.
    if (peaks.length) {
      const windowPeaks = timingReviewPeakSlice(peaks, {
        windowStart: lastWindow.start,
        windowEnd: lastWindow.end,
        cropDuration,
      });
      const columns = timingReviewPeakColumns(windowPeaks, width);
      ctx.fillStyle = COLORS.peak;
      for (let x = 0; x < width; x += 1) {
        const level = columns[x] || 0;
        const half = Math.max(0.5, level * (waveHeight / 2 - 2));
        ctx.fillRect(x, mid - half, 1, half * 2);
      }
    } else {
      ctx.fillStyle = COLORS.muted;
      ctx.font = "12px sans-serif";
      const message = peaksState === "error"
        ? "Waveform peaks unavailable; playback still works."
        : peaksState === "empty"
          ? "The peaks response had no points; playback still works."
          : "Loading waveform…";
      ctx.fillText(message, 10, mid);
    }

    // Candidate / edited range on top of the peaks.
    const editFrom = localToX(localStart);
    const editTo = localToX(localEnd);
    ctx.fillStyle = COLORS.candidateFill;
    ctx.fillRect(Math.min(editFrom, editTo), waveTop, Math.max(1, Math.abs(editTo - editFrom)), waveHeight);
    ctx.fillStyle = COLORS.candidate;
    ctx.fillRect(Math.min(editFrom, editTo), waveTop, 2, waveHeight);
    ctx.fillRect(Math.max(editFrom, editTo) - 2, waveTop, 2, waveHeight);
    // Old cue edges are drawn after the bands so they remain visible at any zoom.
    if (ranges.oldRange) {
      [ranges.oldRange.start, ranges.oldRange.end].forEach((full) => {
        const x = localToX(full - cropStart);
        if (x < -1 || x > width + 1) return;
        ctx.fillStyle = COLORS.old;
        ctx.fillRect(x, waveTop, 1, waveHeight);
      });
    }
    if (ranges.vadRange) {
      [ranges.vadRange.start, ranges.vadRange.end].forEach((full) => {
        const x = localToX(full - cropStart);
        if (x < -1 || x > width + 1) return;
        ctx.fillStyle = COLORS.vad;
        ctx.fillRect(x, waveTop, 1, waveHeight);
      });
    }

    // Ruler: full-song time labels across the visible window.
    ctx.font = "10px sans-serif";
    ctx.fillStyle = COLORS.label;
    ctx.strokeStyle = COLORS.grid;
    ctx.lineWidth = 1;
    const ticks = 6;
    for (let tick = 0; tick <= ticks; tick += 1) {
      const local = lastWindow.start + (lastWindow.duration * (tick / ticks));
      const x = localToX(local);
      ctx.beginPath();
      ctx.moveTo(x, waveBottom);
      ctx.lineTo(x, waveBottom + 4);
      ctx.stroke();
      const text = timingReviewFormatTime(cropStart + local);
      const textWidth = ctx.measureText(text).width;
      const textX = Math.min(Math.max(x - (textWidth / 2), 2), width - textWidth - 2);
      ctx.fillText(text, textX, height - 2);
    }

    // Word markers, text and scores. They are evidence and never draggable.
    ctx.font = "9px sans-serif";
    ranges.words.forEach((word, index) => {
      const from = localToX(word.start - cropStart);
      const to = localToX(word.end - cropStart);
      if (to < 0 || from > width) return;
      ctx.fillStyle = "rgba(226, 232, 240, 0.55)";
      ctx.fillRect(Math.min(from, to), waveTop, Math.max(1, Math.abs(to - from)), 4);
      ctx.fillStyle = COLORS.word;
      const label = word.text.length > 12 ? `${word.text.slice(0, 11)}…` : word.text;
      const y = waveTop + 12 + ((index % 2) * 10);
      ctx.fillText(label, Math.min(Math.max(from, 2), Math.max(2, width - 40)), y);
      if (word.score !== null) {
        ctx.fillStyle = COLORS.muted;
        ctx.fillText(word.score.toFixed(2), Math.min(Math.max(from, 2), Math.max(2, width - 24)), y + 9);
      }
    });

    // Drag handles for line start/end. Accepted history is editable too, so it has the same handles.
    {
      const handleY = height - 12;
      [editFrom, editTo].forEach((x) => {
        ctx.fillStyle = COLORS.candidate;
        ctx.fillRect(x - 3, handleY, 6, 10);
      });
    }

    // Playhead and its full-song time.
    const playX = localToX(Math.min(Math.max(playheadLocal, 0), cropDuration));
    ctx.fillStyle = COLORS.playhead;
    ctx.fillRect(playX, waveTop, 1.5, waveHeight);
    const playText = timingReviewFormatTime(cropStart + playheadLocal);
    ctx.font = "bold 10px sans-serif";
    const playWidth = ctx.measureText(playText).width;
    const playLabelX = Math.min(Math.max(playX + 4, 2), Math.max(2, width - playWidth - 2));
    ctx.fillStyle = "rgba(9, 9, 11, 0.72)";
    ctx.fillRect(playLabelX - 2, waveTop + 1, playWidth + 4, 13);
    ctx.fillStyle = COLORS.playhead;
    ctx.fillText(playText, playLabelX, waveTop + 11);
  }

  function syncAll() {
    if (destroyed) return;
    syncSummary();
    syncDetail();
    syncInputs();
    syncTransport();
    draw();
  }

  function commitEdit({ rerender = true } = {}) {
    const range = currentRange();
    editStart = range.start;
    editEnd = range.end;
    applyTimingReviewRange(candidate, editStart, editEnd);
    if (typeof options.onCandidateChange === "function") options.onCandidateChange(candidate, { rerender });
    syncAll();
  }

  function setRange(nextStart, nextEnd, { commit = true, rerender = true } = {}) {
    const range = clampTimingReviewRange(nextStart, nextEnd, cropStart, cropEnd);
    editStart = range.start;
    editEnd = range.end;
    if (commit) commitEdit({ rerender }); else syncAll();
  }

  function nudgeStart(delta) {
    const next = clampBoundary(editStart + delta, cropStart, editEnd - TIMING_AUDIO_REVIEW_MIN_DURATION_SECONDS);
    setRange(next, editEnd);
  }

  function nudgeEnd(delta) {
    const next = clampBoundary(editEnd + delta, editStart + TIMING_AUDIO_REVIEW_MIN_DURATION_SECONDS, cropEnd);
    setRange(editStart, next);
  }

  function applyStartInputValue(raw = startInput.value) {
    const wanted = clampBoundary(raw, cropStart, editEnd - TIMING_AUDIO_REVIEW_MIN_DURATION_SECONDS);
    // A blur-triggered change must not detach the button currently being clicked. The candidate is
    // updated immediately; the panel itself stays mounted and explicit actions still rerender.
    setRange(wanted, editEnd, { rerender: false });
  }

  function applyEndInputValue(raw = endInput.value) {
    const wanted = clampBoundary(raw, editStart + TIMING_AUDIO_REVIEW_MIN_DURATION_SECONDS, cropEnd);
    setRange(editStart, wanted, { rerender: false });
  }

  // A focused number input fires `change` when it loses focus. If that happens after the button action,
  // the old text would overwrite Cancel or leave stale edits after Close/Accept/Reject. Find the field(s)
  // whose text differs from what was last applied (focused or already blurred), blur them, then either
  // apply their values now or mark them accounted for so a deferred echo does nothing.
  function flushActiveRangeInput({ apply = true } = {}) {
    const active = document.activeElement;
    const pending = [];
    if (startInput.value !== appliedStartText) pending.push(startInput);
    if (endInput.value !== appliedEndText) pending.push(endInput);
    if ((active === startInput || active === endInput) && !pending.includes(active)) pending.push(active);
    if (!pending.length) return false;
    const startValue = startInput.value;
    const endValue = endInput.value;
    const startChanged = startValue !== appliedStartText;
    const endChanged = endValue !== appliedEndText;
    suppressRangeInputChange = true;
    try {
      pending.forEach((field) => {
        if (field === document.activeElement) field.blur();
      });
    } finally {
      suppressRangeInputChange = false;
    }
    if (!apply) {
      // Cancel/restore rewrites these fields next; marking the text as applied makes any late change
      // echo compare equal and do nothing.
      appliedStartText = startValue;
      appliedEndText = endValue;
      return true;
    }
    // Apply from the captured text: the first setRange updates both fields, which would otherwise hide
    // a second pending value.
    if (startChanged) applyStartInputValue(startValue);
    if (endChanged) applyEndInputValue(endValue);
    return true;
  }

  function restoreOriginalRange() {
    restoreTimingReviewCandidate(candidate, original);
    editStart = Number(candidate.candidate?.start);
    editEnd = Number(candidate.candidate?.end);
    if (!Number.isFinite(editStart) || !Number.isFinite(editEnd)) {
      editStart = cropStart;
      editEnd = cropEnd;
    }
    if (typeof options.onCandidateChange === "function") options.onCandidateChange(candidate);
    setStatus("Edits discarded; the candidate's original line range is restored.");
    syncAll();
  }

  function clearPlayGuards() {
    if (rafId != null) {
      window.cancelAnimationFrame(rafId);
      rafId = null;
    }
    if (guardTimer != null) {
      window.clearTimeout(guardTimer);
      guardTimer = null;
    }
  }

  function seekLocal(local) {
    const target = Math.min(Math.max(finite(local, 0), 0), cropDuration);
    playheadLocal = target;
    if (audio.readyState >= 1) {
      try {
        audio.currentTime = target;
      } catch {
        // Some browsers reject a seek while metadata is still settling; the next seek will land.
      }
    }
    draw();
  }

  function clearPendingPlay() {
    if (pendingPlay && typeof pendingPlay.cancel === "function") pendingPlay.cancel();
    pendingPlay = null;
  }

  function withMetadata(action) {
    if (audio.readyState >= 1) {
      action();
      return;
    }
    clearPendingPlay();
    setStatus("Loading the prepared crop audio…");
    let settled = false;
    const cleanup = () => {
      if (settled) return;
      settled = true;
      audio.removeEventListener("loadedmetadata", onReady);
      audio.removeEventListener("error", onError);
      audio.removeEventListener("abort", cleanup);
      if (pendingPlay && pendingPlay.cleanup === cleanup) pendingPlay = null;
    };
    const onReady = () => {
      cleanup();
      if (!destroyed) action();
    };
    const onError = () => {
      cleanup();
      if (!destroyed) setStatus("The prepared crop audio could not be loaded. The candidate is unchanged.", "error");
    };
    audio.addEventListener("loadedmetadata", onReady);
    audio.addEventListener("error", onError);
    audio.addEventListener("abort", cleanup);
    pendingPlay = { cleanup, cancel: cleanup };
    try {
      audio.load();
    } catch {
      // Loading is already in progress; the listeners above still fire.
    }
  }

  function handleBoundary() {
    clearPlayGuards();
    const range = activeRange;
    if (!range) {
      audio.pause();
      return;
    }
    if (loop && !destroyed) {
      // Pause first so the play event fires again and arms a fresh boundary guard.
      audio.pause();
      seekLocal(range.start - cropStart);
      const promise = audio.play();
      if (promise && typeof promise.catch === "function") {
        promise.catch((error) => {
          setStatus(`Playback could not continue: ${String(error?.message || error)}`, "error");
        });
      }
      armPlayGuard();
      return;
    }
    audio.pause();
    seekLocal(range.end - cropStart);
  }

  function armPlayGuard() {
    clearPlayGuards();
    const range = activeRange;
    if (!range) return;
    const endLocal = range.end - cropStart;
    const startLocal = range.start - cropStart;
    const remaining = Math.max(0.02, endLocal - audio.currentTime);
    guardTimer = window.setTimeout(handleBoundary, (remaining * 1000) + 250);
    const tick = () => {
      if (destroyed || !activeRange) return;
      if (audio.currentTime >= endLocal - 0.012) {
        handleBoundary();
        return;
      }
      playheadLocal = Math.min(Math.max(audio.currentTime, 0), cropDuration);
      draw();
      rafId = window.requestAnimationFrame(tick);
    };
    rafId = window.requestAnimationFrame(tick);
    playheadLocal = Math.min(Math.max(audio.currentTime, Math.max(0, startLocal)), cropDuration);
  }

  function playRange(fullStart, fullEnd) {
    if (destroyed || cropMismatch) return;
    const range = clampTimingReviewRange(fullStart, fullEnd, cropStart, cropEnd);
    activeRange = range;
    withMetadata(() => {
      if (destroyed) return;
      seekLocal(range.start - cropStart);
      const promise = audio.play();
      if (promise && typeof promise.catch === "function") {
        promise.catch((error) => {
          playing = false;
          setStatus(`Playback could not start: ${String(error?.message || error)}`, "error");
          syncTransport();
          draw();
        });
      }
    });
  }

  function stopPlayback({ reset = true } = {}) {
    clearPlayGuards();
    clearPendingPlay();
    try {
      audio.pause();
    } catch {
      // A detached element has nothing playing.
    }
    activeRange = null;
    playing = false;
    if (reset) seekLocal(Math.max(0, editStart - cropStart));
    syncTransport();
    draw();
  }

  function togglePlay() {
    if (!audio.paused) {
      audio.pause();
      return;
    }
    const current = audio.currentTime;
    const startLocal = editStart - cropStart;
    const endLocal = editEnd - cropStart;
    if (current >= startLocal && current < endLocal - 0.02) {
      playRange(cropStart + current, editEnd);
    } else {
      playRange(editStart, editEnd);
    }
  }

  // Events: one place owns pause/play/error/timeupdate so loops and stop guards cannot double-fire.
  on(audio, "play", () => {
    if (destroyed) return;
    playing = true;
    if (!activeRange) activeRange = currentRange();
    syncTransport();
    armPlayGuard();
  });
  on(audio, "pause", () => {
    if (destroyed) return;
    playing = false;
    clearPlayGuards();
    playheadLocal = Math.min(Math.max(audio.currentTime, 0), cropDuration);
    syncTransport();
    draw();
  });
  on(audio, "timeupdate", () => {
    if (destroyed) return;
    if (activeRange && audio.currentTime >= activeRange.end - cropStart - 0.012) {
      handleBoundary();
      return;
    }
    playheadLocal = Math.min(Math.max(audio.currentTime, 0), cropDuration);
    draw();
  });
  on(audio, "loadedmetadata", () => {
    if (destroyed) return;
    const duration = finite(audio.duration);
    if (Number.isFinite(duration) && Math.abs(duration - cropDuration) > 0.06) {
      cropMismatch = true;
      setStatus(
        `The prepared crop audio is ${duration.toFixed(3)}s but this candidate expects ${cropDuration.toFixed(3)}s. `
        + "The candidate is stale; reject it and prepare the crop again.",
        "error",
      );
    }
    const rate = finite(audioInfoRate, 0);
    if (!audioInfo) {
      audioInfo = [rate ? `${Math.round(rate)} Hz` : "", audioInfoChannels ? `${audioInfoChannels} channel(s)` : ""]
        .filter(Boolean).join(", ");
    }
    syncAll();
  });
  on(audio, "error", () => {
    if (destroyed) return;
    setStatus("The prepared crop audio could not be loaded. Playback is unavailable; the candidate can still be accepted or rejected.", "error");
  });

  // Canvas seek and drag handles. Keyboard seeking stays available on the same element.
  let dragEdge = null;
  let dragPointerId = null;
  function handlePointerDown(event) {
    if (destroyed || cropMismatch || event.button !== 0) return;
    const rect = canvas.getBoundingClientRect();
    const x = event.clientX - rect.left;
    const startX = localToX(editStart - cropStart);
    const endX = localToX(editEnd - cropStart);
    if (Math.abs(x - startX) <= 8) dragEdge = "start";
    else if (Math.abs(x - endX) <= 8) dragEdge = "end";
    if (dragEdge) {
      dragPointerId = event.pointerId;
      try {
        canvas.setPointerCapture(event.pointerId);
      } catch {
        // Pointer capture is an enhancement; dragging still works without it.
      }
      event.preventDefault();
      return;
    }
    // Seeking is always available.
    seekLocal(xToLocal(event.clientX));
  }
  function handlePointerMove(event) {
    if (destroyed) return;
    if (dragEdge) {
      const local = xToLocal(event.clientX);
      if (dragEdge === "start") {
        editStart = clampBoundary(cropStart + local, cropStart, editEnd - TIMING_AUDIO_REVIEW_MIN_DURATION_SECONDS);
      } else {
        editEnd = clampBoundary(cropStart + local, editStart + TIMING_AUDIO_REVIEW_MIN_DURATION_SECONDS, cropEnd);
      }
      syncInputs();
      draw();
      event.preventDefault();
      return;
    }
    const rect = canvas.getBoundingClientRect();
    const x = event.clientX - rect.left;
    const near = Math.abs(x - localToX(editStart - cropStart)) <= 8 || Math.abs(x - localToX(editEnd - cropStart)) <= 8;
    canvas.style.cursor = near ? "ew-resize" : "crosshair";
  }
  function finishDrag(event) {
    if (!dragEdge) return;
    const edge = dragEdge;
    dragEdge = null;
    if (dragPointerId != null && event && event.pointerId === dragPointerId) {
      try {
        canvas.releasePointerCapture(dragPointerId);
      } catch {
        // Already released.
      }
    }
    dragPointerId = null;
    if (edge) commitEdit();
  }
  on(canvas, "pointerdown", handlePointerDown);
  on(canvas, "pointermove", handlePointerMove);
  on(canvas, "pointerup", finishDrag);
  on(canvas, "pointercancel", finishDrag);
  on(canvas, "keydown", (event) => {
    if (destroyed) return;
    if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
      const step = (event.shiftKey ? 0.5 : TIMING_AUDIO_REVIEW_NUDGE_SECONDS) * (event.key === "ArrowLeft" ? -1 : 1);
      seekLocal(playheadLocal + step);
      event.preventDefault();
    } else if (event.key === "Home") {
      seekLocal(0);
      event.preventDefault();
    } else if (event.key === "End") {
      seekLocal(cropDuration);
      event.preventDefault();
    } else if (event.key === " " || event.key === "Enter") {
      togglePlay();
      event.preventDefault();
    }
  });

  // Controls
  closeButton.onclick = () => {
    // Apply the focused field's pending edit first; Close keeps the intended latest values.
    flushActiveRangeInput();
    stopPlayback();
    if (typeof options.onClose === "function") options.onClose();
    else destroy();
  };
  playButton.onclick = togglePlay;
  stopButton.onclick = () => stopPlayback();
  playEditedButton.onclick = () => playRange(editStart, editEnd);
  playCropButton.onclick = () => playRange(cropStart, cropEnd);
  loopButton.onclick = () => {
    loop = !loop;
    if (loop && !playing) {
      activeRange = currentRange();
      setStatus("Loop is on. The edited line is the default loop range.");
    }
    syncTransport();
  };
  zoomOutButton.onclick = () => {
    zoom = Math.max(1, zoom / 2);
    draw();
    syncTransport();
  };
  zoomInButton.onclick = () => {
    zoom = Math.min(TIMING_AUDIO_REVIEW_MAX_ZOOM, zoom * 2);
    draw();
    syncTransport();
  };
  startMinus.onclick = () => nudgeStart(-TIMING_AUDIO_REVIEW_NUDGE_SECONDS);
  startPlus.onclick = () => nudgeStart(TIMING_AUDIO_REVIEW_NUDGE_SECONDS);
  endMinus.onclick = () => nudgeEnd(-TIMING_AUDIO_REVIEW_NUDGE_SECONDS);
  endPlus.onclick = () => nudgeEnd(TIMING_AUDIO_REVIEW_NUDGE_SECONDS);
  // Cancel must discard the focused field's pending text, not let its deferred change reapply it after
  // the original range has been restored.
  restoreButton.onclick = () => {
    flushActiveRangeInput({ apply: false });
    restoreOriginalRange();
  };
  startInput.addEventListener("change", () => {
    if (suppressRangeInputChange) return;
    if (startInput.value === appliedStartText) return;
    applyStartInputValue();
  });
  endInput.addEventListener("change", () => {
    if (suppressRangeInputChange) return;
    if (endInput.value === appliedEndText) return;
    applyEndInputValue();
  });
  acceptButton.onclick = () => {
    if (destroyed || cropMismatch) return;
    // Accept/Apply use the latest intended values even when the field was still focused.
    flushActiveRangeInput();
    stopPlayback();
    const range = currentRange();
    applyTimingReviewRange(candidate, range.start, range.end);
    if (acceptedHistory) {
      if (typeof options.onApplyEdited === "function") options.onApplyEdited(candidate);
      else if (typeof options.onAccept === "function") options.onAccept(candidate);
      return;
    }
    if (typeof options.onAccept === "function") options.onAccept(candidate);
  };
  rejectButton.onclick = () => {
    if (acceptedHistory || destroyed) return;
    // Flush first so a late change cannot race the discard and leave a stale candidate behind.
    flushActiveRangeInput();
    stopPlayback();
    if (typeof options.onReject === "function") options.onReject(candidate);
  };

  function destroy() {
    if (destroyed) return;
    destroyed = true;
    clearPlayGuards();
    clearPendingPlay();
    try {
      audio.pause();
    } catch {
      // Nothing to stop.
    }
    audioListeners.splice(0).forEach((remove) => {
      try {
        remove();
      } catch {
        // A listener that is already gone is fine.
      }
    });
    disposers.splice(0).forEach((dispose) => {
      try {
        dispose();
      } catch {
        // ResizeObserver teardown is best effort.
      }
    });
    try {
      audio.removeAttribute("src");
      audio.load();
    } catch {
      // Detached media elements may reject load(); the source is gone either way.
    }
    if (element.parentNode) element.parentNode.removeChild(element);
  }

  function detach() {
    if (element.parentNode) element.parentNode.removeChild(element);
  }

  // Peaks come from the server; playback is still possible without them.
  setStatus(urlError || "Loading waveform peaks…", urlError ? "error" : "info");
  syncAll();
  Promise.resolve()
    .then(() => request(REVIEW_PEAKS_ROUTE, timingReviewPeaksRequest({
      projectFolder,
      stemId,
      line,
      cropToken: candidate.crop_token,
      cropSha256: candidate.crop_sha256,
      cropStart: candidate.crop_start,
      cropEnd: candidate.crop_end,
    }), 60000))
    .then((response) => {
      if (destroyed) return;
      const data = response && typeof response === "object" ? response : {};
      peaks = Array.isArray(data.peaks) ? data.peaks : [];
      const serverCropStart = finite(data.crop_start);
      const serverCropEnd = finite(data.crop_end);
      if (Number.isFinite(serverCropStart) && Number.isFinite(serverCropEnd)
        && (Math.abs(serverCropStart - cropStart) > 0.01 || Math.abs(serverCropEnd - cropEnd) > 0.01)) {
        cropMismatch = true;
        setStatus(
          "The review audio belongs to a different crop than this candidate. Reject it and prepare the crop again.",
          "error",
        );
      }
      audioInfoRate = finite(data.sample_rate, 0);
      audioInfoChannels = finite(data.channels, 0);
      audioInfo = [
        audioInfoRate ? `${Math.round(audioInfoRate)} Hz` : "",
        audioInfoChannels ? `${audioInfoChannels} channel(s)` : "",
        Number.isFinite(finite(data.duration)) ? `${finite(data.duration).toFixed(3)}s audio` : "",
      ].filter(Boolean).join(", ");
      peaksState = peaks.length ? "ready" : "empty";
      if (!cropMismatch && !urlError) {
        setStatus(peaks.length ? "" : "Waveform peaks were empty; playback and editing still work.", peaks.length ? "info" : "warn");
      }
      syncAll();
    })
    .catch((error) => {
      if (destroyed) return;
      peaksState = "error";
      const message = String(error?.message || error);
      if (!cropMismatch && !urlError) {
        setStatus(`Waveform peaks could not be loaded: ${message}. Playback and editing still work.`, "warn");
      }
      syncAll();
    });

  if (typeof ResizeObserver === "function") {
    resizeObserver = new ResizeObserver(() => {
      if (!destroyed) draw();
    });
    resizeObserver.observe(canvasWrap);
    disposers.push(() => resizeObserver.disconnect());
  } else if (typeof window !== "undefined" && typeof window.addEventListener === "function") {
    const redraw = () => { if (!destroyed) draw(); };
    window.addEventListener("resize", redraw);
    disposers.push(() => window.removeEventListener("resize", redraw));
  }

  const onElementKeydown = (event) => {
    if (event.key === "Escape" && !destroyed) {
      event.stopPropagation();
      closeButton.click();
    }
  };
  element.addEventListener("keydown", onElementKeydown);
  disposers.push(() => element.removeEventListener("keydown", onElementKeydown));

  return {
    element,
    detach,
    destroy,
    getCandidate: () => candidate,
    isDestroyed: () => destroyed,
    // Accepted history is editable now; kept for callers/tests that still ask about the old mode.
    isReadOnly: () => false,
    isAcceptedHistory: () => acceptedHistory,
  };
}
