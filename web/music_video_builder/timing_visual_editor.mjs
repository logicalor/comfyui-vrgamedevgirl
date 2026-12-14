import { postJson } from "./comfy_api.mjs";
import { makeButton } from "./controls.mjs";

// Full-song visual line editor for timing stems. The selected stem's whole song is drawn once from a
// cached peak array and every saved SRT cue is a range rectangle on that axis. Clicking a line selects
// it for the detail panel, and dragging the selected line's start/end handles creates a manual SRT edit
// in the current draft: nothing is written until Save SRT, and no re-alignment is started.
//
// The module owns its audio element, canvas animation frames, timers and listeners. The caller keeps
// one editor per stem across routine re-renders (detach/append, like the audio-review panel, so a
// re-render never restarts playback or refetches peaks) and must call ``destroy()`` when the stem
// changes, disappears or the panel closes.

export const TIMING_VISUAL_ABUT_TOLERANCE_SECONDS = 0.001;
export const TIMING_VISUAL_MIN_LINE_SECONDS = 0.05;
export const TIMING_VISUAL_MAX_ZOOM = 1024;
export const TIMING_VISUAL_DEFAULT_MAX_POINTS = 8000;
export const TIMING_VISUAL_NUDGE_SECONDS = 0.05;
export const TIMING_VISUAL_MAX_NEW_LINE_SECONDS = 1;
export const TIMING_VISUAL_AUDIO_ROUTE = "/vrgdg/music_builder/timing_stems/stem_audio";
export const TIMING_VISUAL_PEAKS_ROUTE = "/vrgdg/music_builder/timing_stems/stem_peaks";
export const TIMING_VISUAL_STATES = ["none", "pending", "held", "accepted", "failed", "new"];

const TIMING_VISUAL_ROUND_DIGITS = 3;

// Canvas palette matches the Builder's dark surface. Every line state has its own colour; the selected
// line is the only one with drag handles, so "what will move" is visible before the drag starts.
const TIMING_VISUAL_COLORS = {
  surface: "#0b1220",
  grid: "rgba(148, 163, 184, 0.16)",
  peak: "#38bdf8",
  peakMuted: "#1e40af",
  playhead: "#f8fafc",
  label: "#cbd5e1",
  muted: "#94a3b8",
  selected: "#f8fafc",
  handle: "#fbbf24",
  rows: ["rgba(148, 163, 184, 0.07)", "rgba(148, 163, 184, 0.03)"],
  states: {
    none: { fill: "rgba(100, 116, 139, 0.34)", edge: "#94a3b8" },
    pending: { fill: "rgba(34, 211, 238, 0.30)", edge: "#22d3ee" },
    held: { fill: "rgba(245, 158, 11, 0.30)", edge: "#f59e0b" },
    accepted: { fill: "rgba(34, 197, 94, 0.30)", edge: "#22c55e" },
    failed: { fill: "rgba(239, 68, 68, 0.30)", edge: "#ef4444" },
    // An unsaved draft cue added in this session. It is deliberately distinct from "Not refined": it
    // has no saved SRT line and no candidate yet, so it cannot be aligned until Save SRT.
    new: { fill: "rgba(168, 85, 247, 0.30)", edge: "#a855f7" },
  },
};

function timingVisualFinite(value, fallback = NaN) {
  const number = Number(value);
  return Number.isFinite(number) ? number : fallback;
}

function timingVisualRound(value, digits = TIMING_VISUAL_ROUND_DIGITS) {
  const number = Number(value);
  if (!Number.isFinite(number)) return 0;
  const factor = 10 ** digits;
  return Math.round(number * factor) / factor;
}

// GET stem_audio. The source hash is the cache version: replacing a stem's audio changes the hash, so a
// reopened editor never plays a stale file, and the browser can reuse the same URL for an unchanged one.
export function timingVisualStemAudioUrl({ projectFolder, stemId, sourceHash } = {}) {
  const folder = String(projectFolder || "").trim();
  const stem = String(stemId || "").trim();
  const hash = String(sourceHash || "").trim();
  if (!folder) throw new Error("The stem audio needs a project folder.");
  if (!stem) throw new Error("The stem audio needs a timing stem.");
  if (!hash) throw new Error("The stem audio needs the stem's source hash. Generate the timing again.");
  const query = [
    ["project_folder", folder],
    ["stem_id", stem],
    ["source_hash", hash],
  ].map(([key, value]) => `${key}=${encodeURIComponent(value)}`).join("&");
  return `${TIMING_VISUAL_AUDIO_ROUTE}?${query}`;
}

// Body for POST stem_peaks. The full song is requested once at a fixed point count and then sliced per
// zoom window, so zooming and re-rendering never decode the audio again.
export function timingVisualStemPeaksRequest({
  projectFolder,
  stemId,
  sourceHash,
  maxPoints = TIMING_VISUAL_DEFAULT_MAX_POINTS,
} = {}) {
  const folder = String(projectFolder || "").trim();
  const stem = String(stemId || "").trim();
  const hash = String(sourceHash || "").trim();
  if (!folder) throw new Error("The peaks request needs a project folder.");
  if (!stem) throw new Error("The peaks request needs a timing stem.");
  if (!hash) throw new Error("The peaks request needs the stem's source hash.");
  const points = Math.min(20000, Math.max(100, Math.round(timingVisualFinite(maxPoints, TIMING_VISUAL_DEFAULT_MAX_POINTS))));
  return {
    project_folder: folder,
    stem_id: stem,
    source_hash: hash,
    max_points: points,
  };
}

// m:ss.mmm or h:mm:ss.mmm, the same clock the audio review uses.
export function timingVisualFormatTime(seconds) {
  const totalMs = Math.max(0, Math.round(timingVisualFinite(seconds, 0) * 1000));
  const ms = totalMs % 1000;
  const totalSeconds = Math.floor(totalMs / 1000);
  const sec = totalSeconds % 60;
  const totalMinutes = Math.floor(totalSeconds / 60);
  const min = totalMinutes % 60;
  const hours = Math.floor(totalMinutes / 60);
  const base = `${min}:${String(sec).padStart(2, "0")}.${String(ms).padStart(3, "0")}`;
  return hours > 0
    ? `${hours}:${String(min).padStart(2, "0")}:${String(sec).padStart(2, "0")}.${String(ms).padStart(3, "0")}`
    : base;
}

// Width of the visible window for a zoom level, before it is positioned. Zoom 1 is the whole song and
// ``minSpan`` keeps a long selected line's handles on screen. Extracted so manual panning and zoom
// changes can compute the new span without duplicating the formula.
export function timingVisualWindowWidth({ duration = 0, zoom = 1, minSpan = 0 } = {}) {
  const total = Math.max(0, timingVisualFinite(duration, 0));
  const factor = Math.min(TIMING_VISUAL_MAX_ZOOM, Math.max(1, timingVisualFinite(zoom, 1)));
  if (!(total > 0)) return 0;
  return Math.max(total / factor, Math.min(total, Math.max(0, timingVisualFinite(minSpan, 0))));
}

// How far a zoomed window can be panned: 0 at the song start, ``duration - visibleSpan`` at the end.
export function timingVisualPanLimit({ duration = 0, span = 0 } = {}) {
  const total = Math.max(0, timingVisualFinite(duration, 0));
  const visible = Math.min(total, Math.max(0, timingVisualFinite(span, 0)));
  return timingVisualRound(Math.max(0, total - visible));
}

// Clamp a wanted visible start into the song and round it to the SRT's millisecond precision.
export function timingVisualPanStart({ duration = 0, span = 0, start = 0 } = {}) {
  const limit = timingVisualPanLimit({ duration, span });
  return timingVisualRound(Math.min(Math.max(timingVisualFinite(start, 0), 0), limit));
}

// Pan buttons move by a quarter of the visible span, which keeps a few lines on screen per press.
export function timingVisualPanStep({ span = 0 } = {}) {
  return timingVisualRound(Math.max(0, timingVisualFinite(span, 0)) * 0.25);
}

// The range input's own domain. Step gives roughly 2000 positions across the pan range with a 1 ms
// floor, so the slider is usable at every zoom without ever collapsing to zero-sized steps.
export function timingVisualPanRange({ duration = 0, span = 0 } = {}) {
  const max = timingVisualPanLimit({ duration, span });
  const step = max > 0 ? Math.max(0.001, Math.min(0.05, timingVisualRound(max / 2000))) : 0.001;
  return { min: 0, max, step };
}

// The visible time window. Zoom 1 is the whole song; above that the window centres on the selected line
// (or on ``panStart`` when the user has manually panned) and stays inside the song. ``minSpan`` keeps a
// long selected line's handles on screen. Passing a finite ``panStart`` switches from focus-following to
// a fixed manual pan; the start is clamped so the window never leaves the song.
export function timingVisualWindow({
  duration = 0,
  zoom = 1,
  focusStart = 0,
  focusEnd = 0,
  minSpan = 0,
  panStart = undefined,
} = {}) {
  const total = Math.max(0, timingVisualFinite(duration, 0));
  const factor = Math.min(TIMING_VISUAL_MAX_ZOOM, Math.max(1, timingVisualFinite(zoom, 1)));
  if (!(total > 0)) return { start: 0, end: 0, duration: 0, zoom: factor };
  const width = timingVisualWindowWidth({ duration: total, zoom: factor, minSpan });
  const manual = timingVisualFinite(panStart, NaN);
  let start;
  if (Number.isFinite(manual)) {
    start = timingVisualPanStart({ duration: total, span: width, start: manual });
  } else {
    const from = timingVisualFinite(focusStart, total / 2);
    const to = timingVisualFinite(focusEnd, total / 2);
    const center = Math.min(Math.max((from + to) / 2, 0), total);
    start = Math.min(Math.max(center - (width / 2), 0), total - width);
  }
  return {
    start: timingVisualRound(start),
    end: timingVisualRound(start + width),
    duration: timingVisualRound(width),
    zoom: factor,
  };
}

// Time to canvas x and back. Both are pure so the drag mapping and the drawing share one definition,
// and so a zoomed window can be tested without a DOM.
export function timingVisualTimeToX({ time, window: view = {}, width = 0 } = {}) {
  const pixels = Math.max(0, timingVisualFinite(width, 0));
  const span = timingVisualFinite(view?.duration, 0);
  if (!(span > 0) || !pixels) return 0;
  const start = timingVisualFinite(view?.start, 0);
  return ((timingVisualFinite(time, start) - start) / span) * pixels;
}

export function timingVisualXToTime({ x, window: view = {}, width = 0 } = {}) {
  const pixels = Math.max(0, timingVisualFinite(width, 0));
  const span = timingVisualFinite(view?.duration, 0);
  const start = timingVisualFinite(view?.start, 0);
  if (!(span > 0) || !pixels) return start;
  const fraction = Math.min(1, Math.max(0, timingVisualFinite(x, 0) / pixels));
  return timingVisualRound(start + (fraction * span));
}

// Only the peaks inside the visible window are drawn. Zoom changes the window, so drawing the whole
// song inside it would show peaks from the wrong times.
export function timingVisualPeakSlice(peaks, { windowStart = 0, windowEnd = 0, duration = 0 } = {}) {
  const list = Array.isArray(peaks) ? peaks : [];
  if (!list.length) return [];
  const total = timingVisualFinite(duration, 0);
  if (!(total > 0)) return list.slice();
  const from = Math.min(Math.max(timingVisualFinite(windowStart, 0), 0), total);
  const to = Math.min(Math.max(timingVisualFinite(windowEnd, total), 0), total);
  if (!(to > from)) return list.slice();
  const first = Math.min(list.length - 1, Math.floor((from / total) * list.length));
  const last = Math.min(list.length, Math.max(first + 1, Math.ceil((to / total) * list.length)));
  return list.slice(first, last);
}

// One amplitude value per canvas column. Accepts a plain list or [left, right] pairs and never NaN.
export function timingVisualPeakColumns(peaks, columns) {
  const list = Array.isArray(peaks) ? peaks : [];
  const width = Math.max(1, Math.round(timingVisualFinite(columns, 1)));
  const values = new Float32Array(width);
  if (!list.length) return values;
  for (let column = 0; column < width; column += 1) {
    const index = Math.min(list.length - 1, Math.floor((column / width) * list.length));
    const entry = list[index];
    const value = Array.isArray(entry)
      ? Math.max(Math.abs(timingVisualFinite(entry[0], 0)), Math.abs(timingVisualFinite(entry[1], 0)))
      : Math.abs(timingVisualFinite(entry, 0));
    values[column] = Math.min(1, value);
  }
  return values;
}

// Ruler ticks for the visible window. One tick step is chosen so at most ``maxTicks`` labels fit, and
// the step is a "round" duration rather than an arbitrary fraction of the zoom.
export function timingVisualRulerTicks({ window: view = {}, maxTicks = 7 } = {}) {
  const span = timingVisualFinite(view?.duration, 0);
  const start = timingVisualFinite(view?.start, 0);
  const limit = Math.max(2, Math.round(timingVisualFinite(maxTicks, 7)));
  if (!(span > 0)) return [];
  const steps = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600];
  const step = steps.find((candidate) => span / candidate <= limit) || steps[steps.length - 1];
  const ticks = [];
  const first = Math.ceil(start / step) * step;
  for (let time = first; time <= start + span + (step * 0.0001); time += step) {
    ticks.push({ time: timingVisualRound(time), label: timingVisualFormatTime(time) });
    if (ticks.length > limit + 2) break;
  }
  return ticks;
}

// Saved lines as drawable rectangles. Rows keep short overlapping-free cues readable when a song has
// many lines in a small window; non-overlapping cues simply take row 0.
export function timingVisualLineRects({
  lines = [],
  window: view = {},
  width = 0,
  selectedLine = 0,
  maxRows = 3,
} = {}) {
  const rows = Math.max(1, Math.round(timingVisualFinite(maxRows, 3)));
  const rowEnds = new Array(rows).fill(-Infinity);
  const items = (Array.isArray(lines) ? lines : [])
    .filter((line) => line && Number.isFinite(timingVisualFinite(line.start)) && Number.isFinite(timingVisualFinite(line.end)))
    .map((line) => ({
      index: Number(line.index),
      start: timingVisualRound(line.start),
      end: timingVisualRound(line.end),
    }))
    .sort((left, right) => (left.start - right.start) || (left.index - right.index));
  const rects = [];
  for (const line of items) {
    let row = rowEnds.findIndex((end) => end <= line.start + TIMING_VISUAL_ABUT_TOLERANCE_SECONDS);
    if (row < 0) {
      // Every row is occupied at this time: reuse the earliest-ending one (cues never overlap in a
      // valid SRT, so this only happens with a hand-edited list).
      row = rowEnds.indexOf(Math.min(...rowEnds));
    }
    rowEnds[row] = Math.max(rowEnds[row], line.end);
    const from = timingVisualTimeToX({ time: line.start, window: view, width });
    const to = timingVisualTimeToX({ time: line.end, window: view, width });
    rects.push({
      index: line.index,
      start: line.start,
      end: line.end,
      row,
      left: Math.min(from, to),
      rectWidth: Math.max(1, Math.abs(to - from)),
      selected: Number(line.index) === Number(selectedLine),
    });
  }
  return rects;
}

// What a pointer at ``x`` is over. The selected line's two edges win over the line body so a thin cue
// can still be resized, and an empty area seeks instead of editing.
export function timingVisualHitTest({
  lines = [],
  window: view = {},
  width = 0,
  x = 0,
  selectedLine = 0,
  handlePixels = 8,
} = {}) {
  const selected = (Array.isArray(lines) ? lines : [])
    .find((line) => line && Number(line.index) === Number(selectedLine));
  const reach = Math.max(2, timingVisualFinite(handlePixels, 8));
  if (selected && Number.isFinite(timingVisualFinite(selected.start)) && Number.isFinite(timingVisualFinite(selected.end))) {
    const startX = timingVisualTimeToX({ time: selected.start, window: view, width });
    const endX = timingVisualTimeToX({ time: selected.end, window: view, width });
    if (Math.abs(x - startX) <= reach) return { type: "handle", line: Number(selected.index), edge: "start" };
    if (Math.abs(x - endX) <= reach) return { type: "handle", line: Number(selected.index), edge: "end" };
  }
  const time = timingVisualXToTime({ x, window: view, width });
  const hit = (Array.isArray(lines) ? lines : []).find((line) => {
    const start = timingVisualFinite(line?.start);
    const end = timingVisualFinite(line?.end);
    return Number.isFinite(start) && Number.isFinite(end) && time >= start - TIMING_VISUAL_ABUT_TOLERANCE_SECONDS && time <= end + TIMING_VISUAL_ABUT_TOLERANCE_SECONDS;
  });
  if (hit) return { type: "line", line: Number(hit.index), time };
  return { type: "empty", time };
}

// The one boundary-edit rule. Dragging a line's start or end edits only that line. A boundary shared
// with the neighbouring cue (A.end == B.start within the SRT's 1 ms precision) moves both cues only
// while the line grows: dragging A.end later carries B.start with it, and dragging A.start earlier
// carries B.end. Shrinking the line leaves the neighbour exactly where it was, so a gap opens at the
// old shared boundary instead of the neighbour being pushed. Nothing cascades past that pair, no other
// boundary moves, the edit is clamped to the song duration and a positive minimum duration, and a line
// can never be dragged over its neighbour. The caller passes the lines captured at pointerdown, so
// abutment is decided once per gesture and a preview that merely reaches the neighbour stays independent.
export function timingVisualBoundaryEdit({
  lines = [],
  line = 0,
  edge = "end",
  time = 0,
  duration = 0,
  minDuration = TIMING_VISUAL_MIN_LINE_SECONDS,
  tolerance = TIMING_VISUAL_ABUT_TOLERANCE_SECONDS,
} = {}) {
  const items = (Array.isArray(lines) ? lines : []).map((item) => ({
    index: Number(item?.index),
    start: timingVisualRound(item?.start),
    end: timingVisualRound(item?.end),
  }));
  const position = items.findIndex((item) => item.index === Number(line));
  if (position < 0) {
    return { ok: false, reason: "That line is not in the saved list.", lines: items, changed: [], shared: false, clamped: false };
  }
  const wanted = timingVisualFinite(time);
  if (!Number.isFinite(wanted)) {
    return { ok: false, reason: "That drop position is not a time.", lines: items, changed: [], shared: false, clamped: false };
  }
  const current = items[position];
  const previous = position > 0 ? items[position - 1] : null;
  const next = position < items.length - 1 ? items[position + 1] : null;
  const total = timingVisualFinite(duration) > 0 ? timingVisualFinite(duration) : Infinity;
  const minimum = Math.max(0.001, timingVisualFinite(minDuration, TIMING_VISUAL_MIN_LINE_SECONDS));
  const limit = (value) => Math.min(value, total);
  let clamped = false;
  let shared = false;
  const changed = [];

  if (edge === "end") {
    const lower = current.start + minimum;
    // A later end grows the line forward; an earlier end shrinks it. Only growth may carry the
    // neighbour, and the abutting pair is read from the pointerdown snapshot, never from a preview.
    const grows = wanted > current.end;
    const abutting = Boolean(next) && Math.abs(next.start - current.end) <= tolerance;
    let upper = limit(total);
    if (next) {
      // Growth of an abutting pair moves the shared boundary and still has to leave the next cue a
      // positive duration. Every other end stops at the next cue's start so the cues never overlap;
      // a shrinking end moves away from it, so that neighbour keeps its own timestamp.
      upper = abutting && grows ? limit(Math.min(next.end - minimum, total)) : limit(Math.min(next.start, total));
    }
    shared = abutting && grows;
    if (!(upper >= lower)) {
      // No room between the line start and its neighbour: leave the boundary where it is.
      return { ok: true, lines: items, changed: [], shared: false, clamped: true };
    }
    // A forward drag must never push the boundary backwards (that would silently shrink this line when
    // the neighbour is already at its minimum). Leave it alone instead.
    if (grows && upper < current.end) {
      return { ok: true, lines: items, changed: [], shared: false, clamped: true };
    }
    let value = wanted;
    if (value < lower) {
      value = lower;
      clamped = true;
    }
    if (value > upper) {
      value = upper;
      clamped = true;
    }
    const rounded = timingVisualRound(value);
    current.end = rounded;
    changed.push({ index: current.index, start: current.start, end: current.end });
    if (shared && next) {
      next.start = rounded;
      changed.push({ index: next.index, start: next.start, end: next.end });
    }
    return { ok: true, lines: items, changed, shared, clamped };
  }

  const upper = current.end - minimum;
  // An earlier start grows the line backward; a later start shrinks it. Only growth may carry the
  // previous cue's end, and abutment comes from the pointerdown snapshot.
  const grows = wanted < current.start;
  const abutting = Boolean(previous) && Math.abs(current.start - previous.end) <= tolerance;
  let lower = 0;
  if (previous) {
    lower = abutting && grows ? Math.max(0, previous.start + minimum) : Math.max(0, previous.end);
  }
  shared = abutting && grows;
  if (!(upper >= lower)) {
    return { ok: true, lines: items, changed: [], shared: false, clamped: true };
  }
  // Symmetric guard: a backwards drag must not push this line's start forwards.
  if (grows && lower > current.start) {
    return { ok: true, lines: items, changed: [], shared: false, clamped: true };
  }
  let value = wanted;
  if (value < lower) {
    value = lower;
    clamped = true;
  }
  if (value > upper) {
    value = upper;
    clamped = true;
  }
  const rounded = timingVisualRound(value);
  current.start = rounded;
  changed.push({ index: current.index, start: current.start, end: current.end });
  if (shared && previous) {
    previous.end = rounded;
    changed.push({ index: previous.index, start: previous.start, end: previous.end });
  }
  return { ok: true, lines: items, changed, shared, clamped };
}

// Which lines actually differ between the saved cues and the current draft. Save SRT still sends the
// complete list (the save_lines contract), but this is what the panel reports as edited and what marks
// the affected candidates for a fresh prepare.
export function timingVisualChangedLines(baselineLines = [], draftLines = [], tolerance = TIMING_VISUAL_ABUT_TOLERANCE_SECONDS) {
  const baseline = new Map();
  for (const line of Array.isArray(baselineLines) ? baselineLines : []) {
    baseline.set(Number(line?.index), line);
  }
  const changed = [];
  for (const line of Array.isArray(draftLines) ? draftLines : []) {
    const index = Number(line?.index);
    const before = baseline.get(index);
    const beyond = (left, right) => Math.abs(timingVisualFinite(left, 0) - timingVisualFinite(right, 0)) > tolerance;
    if (!before) {
      changed.push({ index, fields: ["start", "end", "text"] });
      continue;
    }
    const fields = [];
    if (beyond(line.start, before.start)) fields.push("start");
    if (beyond(line.end, before.end)) fields.push("end");
    if (String(line.text ?? "").trim() !== String(before.text ?? "").trim()) fields.push("text");
    if (fields.length) changed.push({ index, fields });
  }
  return changed;
}

// Keyboard line navigation: one step from the selected line, clamped into the saved range. A selection
// that is no longer valid (a regeneration returned fewer cues) restarts from the first or last line.
export function timingVisualSelectionStep({ selected = 0, lineCount = 0, direction = "next" } = {}) {
  const count = Math.max(0, Math.round(timingVisualFinite(lineCount, 0)));
  if (!count) return 0;
  const current = Math.round(timingVisualFinite(selected, 0));
  const valid = current >= 1 && current <= count;
  if (direction === "first") return 1;
  if (direction === "last") return count;
  if (direction === "prev") return valid ? Math.max(1, current - 1) : count;
  return valid ? Math.min(count, current + 1) : 1;
}

// Where a new draft cue would go. The playhead must sit in an empty gap: the new cue is centred on it,
// is at most ``maxDuration`` long (1 s by default), and is clamped into the gap so it never moves or
// overlaps an existing cue. A cue shorter than the SRT's minimum is refused, as is a playhead inside a
// cue or a stem whose length is not known yet. Times are rounded to the SRT's millisecond precision.
// Pure so the editor's button state and the panel's insertion share one definition and can be tested
// without a DOM.
export function timingVisualNewLinePlacement({
  lines = [],
  time = 0,
  duration = 0,
  minDuration = TIMING_VISUAL_MIN_LINE_SECONDS,
  maxDuration = TIMING_VISUAL_MAX_NEW_LINE_SECONDS,
  tolerance = TIMING_VISUAL_ABUT_TOLERANCE_SECONDS,
} = {}) {
  const total = timingVisualFinite(duration, 0);
  if (!(total > 0)) {
    return { ok: false, reason: "The song length is not known yet, so a new line cannot be placed.", time: 0, start: 0, end: 0 };
  }
  const minimum = Math.max(0.001, timingVisualFinite(minDuration, TIMING_VISUAL_MIN_LINE_SECONDS));
  const maximum = Math.max(minimum, timingVisualFinite(maxDuration, TIMING_VISUAL_MAX_NEW_LINE_SECONDS));
  const wanted = timingVisualRound(Math.min(Math.max(timingVisualFinite(time, 0), 0), total));
  const items = (Array.isArray(lines) ? lines : [])
    .filter((line) => line && Number.isFinite(timingVisualFinite(line.start)) && Number.isFinite(timingVisualFinite(line.end)))
    .map((line) => ({
      index: Number(line.index),
      start: timingVisualRound(line.start),
      end: timingVisualRound(line.end),
    }))
    .sort((left, right) => (left.start - right.start) || (left.index - right.index));
  const inside = items.find((line) => wanted >= line.start && wanted <= line.end);
  if (inside) {
    return {
      ok: false,
      reason: `The playhead is inside line ${inside.index} (${timingVisualFormatTime(inside.start)}-${timingVisualFormatTime(inside.end)}). Click an empty part of the waveform first.`,
      time: wanted,
      start: 0,
      end: 0,
    };
  }
  // The empty gap around the playhead: the nearest cue end at or before it, and the nearest cue start
  // at or after it. Before the first cue the gap starts at 0; after the last cue it ends at the song end.
  let gapStart = 0;
  let gapEnd = total;
  for (const line of items) {
    if (line.end <= wanted) {
      gapStart = Math.max(gapStart, line.end);
    } else if (line.start >= wanted) {
      gapEnd = Math.min(gapEnd, line.start);
      break;
    }
  }
  const gapLength = timingVisualRound(Math.max(0, gapEnd - gapStart));
  if (!(gapLength > 0)) {
    return { ok: false, reason: "There is no empty gap at the playhead.", time: wanted, start: 0, end: 0, gapStart, gapEnd, gapLength };
  }
  if (gapLength + tolerance < minimum) {
    return {
      ok: false,
      reason: `The gap at the playhead is ${gapLength.toFixed(3)}s, shorter than the ${minimum.toFixed(3)}s minimum line length.`,
      time: wanted,
      start: 0,
      end: 0,
      gapStart,
      gapEnd,
      gapLength,
    };
  }
  const length = Math.min(maximum, gapLength);
  let start = Math.min(Math.max(wanted - (length / 2), gapStart), gapEnd - length);
  start = timingVisualRound(start);
  let end = timingVisualRound(start + length);
  if (end > gapEnd + tolerance) {
    end = timingVisualRound(gapEnd);
    start = timingVisualRound(gapEnd - length);
  }
  if (start < gapStart - tolerance) {
    start = timingVisualRound(gapStart);
    end = timingVisualRound(start + length);
  }
  if (!(end > start) || timingVisualRound(end - start) + tolerance < minimum) {
    return {
      ok: false,
      reason: `The gap at the playhead is too short for a ${minimum.toFixed(3)}s line.`,
      time: wanted,
      start: 0,
      end: 0,
      gapStart,
      gapEnd,
      gapLength,
    };
  }
  // Rounding and a hand-edited list must never produce an overlap: the result is re-checked against
  // every cue, allowing abutment within the SRT tolerance.
  const overlaps = items.some((line) => start < line.end - tolerance && end > line.start + tolerance);
  if (overlaps) {
    return {
      ok: false,
      reason: "There is no empty gap at the playhead.",
      time: wanted,
      start: 0,
      end: 0,
      gapStart,
      gapEnd,
      gapLength,
    };
  }
  return {
    ok: true,
    reason: "",
    time: wanted,
    start,
    end,
    gapStart,
    gapEnd: timingVisualRound(gapEnd),
    gapLength,
    length: timingVisualRound(end - start),
  };
}

// Two playback ranges describe the same window within the SRT's millisecond precision. Used to decide
// whether a routine re-render changed the selected line underneath an armed playback guard.
function timingVisualRangesEqual(left, right, tolerance = TIMING_VISUAL_ABUT_TOLERANCE_SECONDS) {
  if (!left && !right) return true;
  if (!left || !right) return false;
  return Math.abs(Number(left.start) - Number(right.start)) <= tolerance
    && Math.abs(Number(left.end) - Number(right.end)) <= tolerance;
}

// Detach a node in any DOM (a real browser, or a minimal test DOM that only has ``remove()``).
function timingVisualRemove(node) {
  if (!node) return;
  if (typeof node.remove === "function") {
    node.remove();
    return;
  }
  if (node.parentNode && typeof node.parentNode.removeChild === "function") node.parentNode.removeChild(node);
}

function timingVisualStateColor(state) {
  const key = TIMING_VISUAL_STATES.includes(String(state)) ? String(state) : "none";
  return TIMING_VISUAL_COLORS.states[key];
}

function timingVisualRect(element) {
  if (element && typeof element.getBoundingClientRect === "function") {
    const rect = element.getBoundingClientRect();
    return {
      left: timingVisualFinite(rect?.left, 0),
      width: Math.max(0, timingVisualFinite(rect?.width, 0)),
    };
  }
  const width = Math.max(0, timingVisualFinite(element?.clientWidth, 0));
  return { left: 0, width };
}

// Builds the editor. ``update()`` pushes new lines/selection/states into an existing instance without
// rebuilding it, so a parent re-render preserves zoom, playback and peaks.
export function createTimingVisualEditor(options = {}) {
  const projectFolder = String(options.projectFolder || "").trim();
  const stemId = String(options.stemId || "").trim();
  const sourceHash = String(options.sourceHash || "").trim();
  const request = typeof options.postJson === "function" ? options.postJson : postJson;
  const peaksCache = options.peaksCache && typeof options.peaksCache.get === "function" ? options.peaksCache : null;
  const maxPoints = Math.min(20000, Math.max(100, Math.round(
    timingVisualFinite(options.maxPoints, TIMING_VISUAL_DEFAULT_MAX_POINTS),
  )));
  if (!projectFolder) throw new Error("The visual timing editor needs a project folder.");
  if (!stemId) throw new Error("The visual timing editor needs a timing stem.");

  let lines = Array.isArray(options.lines) ? options.lines.map((line) => ({ ...line })) : [];
  let selectedLine = Number(options.selectedLine) || 0;
  let states = options.states && typeof options.states === "object" ? { ...options.states } : {};
  // ``metadataDuration`` is what the panel knows from the stem record (or the main audio as a last
  // resort). ``duration`` is the axis actually used for drawing, seeking and editing: it is replaced by
  // the decoded stem duration as soon as peaks or the audio element report one, because that is the real
  // media length. The metadata value is then only the baseline for a mismatch warning.
  let metadataDuration = Math.max(0, timingVisualFinite(options.duration, 0));
  let duration = metadataDuration;
  let decodedDuration = NaN;
  let disabled = options.disabled === true;
  let disabledReason = String(options.disabledReason || "").trim();
  let zoom = 1;
  // Manual pan start in seconds. ``null`` means the window follows the selected line (the original
  // behaviour). Any pan sets an absolute start; selecting a line or showing the full song clears it.
  let panStart = null;
  let loop = false;
  let playing = false;
  let destroyed = false;
  let playhead = 0;
  let peaks = [];
  let peaksState = "idle";
  let peaksMessage = "";
  let sourceInfo = "";
  let durationWarning = "";
  let audioDuration = NaN;
  let lastWindow = timingVisualWindow({ duration, zoom });
  let dragEdge = null;
  let dragLine = 0;
  // Lines as they were when the drag started. Every pointermove re-runs the boundary rule against this
  // snapshot, so abutment is decided once from the saved lines and a non-abutting drag that reaches the
  // neighbour can never turn into a shared edit on a later move.
  let dragOrigin = null;
  let dragPreview = null;
  let dragPointerId = null;
  let rafId = null;
  let guardTimer = null;
  let activeRange = null;
  let pendingPlay = null;
  let resizeObserver = null;
  const disposers = [];
  const listeners = [];

  const element = document.createElement("div");
  element.setAttribute("data-slot", "timing-visual-editor");
  element.style.cssText = "display:flex;flex-direction:column;gap:8px;padding:8px;border:1px solid #1e3a5f;border-radius:7px;background:#0b1220;";

  const header = document.createElement("div");
  header.style.cssText = "display:flex;align-items:baseline;justify-content:space-between;gap:8px;flex-wrap:wrap;";
  const title = document.createElement("div");
  title.textContent = "Full-song timing lines";
  title.style.cssText = "font-size:12px;font-weight:800;color:#bae6fd;";
  const hint = document.createElement("div");
  hint.textContent = "Click a line to select it. Drag the selected line's edges to edit its range; the edit is saved only by Save SRT.";
  hint.style.cssText = "font-size:11px;color:#94a3b8;";
  header.append(title, hint);

  const transport = document.createElement("div");
  transport.style.cssText = "display:flex;flex-wrap:wrap;gap:6px;align-items:center;";
  const playButton = makeButton("Play line", "primary");
  playButton.title = "Play the selected line's current draft range from the playhead. Playback never starts by itself.";
  const stopButton = makeButton("Stop");
  stopButton.title = "Stop playback and put the playhead at the selected line's start.";
  const loopButton = makeButton("Loop: off");
  loopButton.setAttribute("aria-pressed", "false");
  loopButton.title = "Loop the selected line's draft range.";
  const zoomOutButton = makeButton("Zoom −");
  zoomOutButton.title = "Zoom out on the full-song waveform.";
  const zoomInButton = makeButton("Zoom +");
  zoomInButton.title = "Zoom in around the selected line.";
  const fullSongButton = makeButton("Full song");
  fullSongButton.title = "Show the whole song again.";
  const addLineButton = makeButton("+ Add line");
  addLineButton.setAttribute("data-slot", "timing-visual-add-line");
  addLineButton.title = "Add a draft line at the playhead. It is saved only by Save SRT.";
  const positionLabel = document.createElement("span");
  positionLabel.style.cssText = "font-size:11px;color:#cbd5e1;font-variant-numeric:tabular-nums;";
  positionLabel.textContent = "0:00.000";
  transport.append(playButton, stopButton, loopButton, zoomOutButton, zoomInButton, fullSongButton, addLineButton, positionLabel);

  // Horizontal panning, only meaningful above zoom 1. The buttons step by a quarter of the visible span
  // and the range maps the visible start from 0 to duration-visibleSpan; both simply move the view, never
  // the lines, the selection, the draft or playback.
  const panRow = document.createElement("div");
  panRow.setAttribute("data-slot", "timing-visual-pan");
  panRow.style.cssText = "display:flex;flex-wrap:wrap;gap:6px;align-items:center;";
  const panLeftButton = makeButton("Pan left");
  panLeftButton.title = "Move the visible waveform window left by a quarter of its width.";
  const panRange = document.createElement("input");
  panRange.type = "range";
  panRange.setAttribute("aria-label", "Waveform horizontal scroll");
  panRange.title = "Scroll the visible waveform window across the full song.";
  panRange.min = "0";
  panRange.max = "0";
  panRange.step = "0.001";
  panRange.value = "0";
  panRange.style.cssText = "flex:1 1 200px;min-width:140px;";
  const panRightButton = makeButton("Pan right");
  panRightButton.title = "Move the visible waveform window right by a quarter of its width.";
  panRow.append(panLeftButton, panRange, panRightButton);

  const canvasWrap = document.createElement("div");
  canvasWrap.style.cssText = "position:relative;width:100%;";
  const canvas = document.createElement("canvas");
  canvas.tabIndex = 0;
  canvas.setAttribute("role", "img");
  canvas.setAttribute("data-slot", "timing-visual-canvas");
  canvas.style.cssText = "display:block;width:100%;height:210px;border:1px solid #334155;border-radius:6px;background:#0b1220;touch-action:none;cursor:pointer;outline-offset:2px;";
  canvasWrap.append(canvas);

  const legend = document.createElement("div");
  legend.style.cssText = "display:flex;flex-wrap:wrap;gap:10px;font-size:11px;color:#cbd5e1;";
  function legendItem(state, text) {
    const item = document.createElement("span");
    item.style.cssText = "display:inline-flex;align-items:center;gap:5px;";
    const swatch = document.createElement("span");
    swatch.style.cssText = `display:inline-block;width:10px;height:10px;border-radius:2px;background:${timingVisualStateColor(state).edge};`;
    const label = document.createElement("span");
    label.textContent = text;
    item.append(swatch, label);
    return item;
  }
  legend.append(
    legendItem("new", "New (unsaved)"),
    legendItem("none", "Not refined"),
    legendItem("pending", "Pending"),
    legendItem("held", "Held"),
    legendItem("accepted", "Accepted"),
    legendItem("failed", "Failed"),
  );

  const status = document.createElement("div");
  status.setAttribute("role", "status");
  status.setAttribute("aria-live", "polite");
  status.style.cssText = "font-size:11px;line-height:1.45;color:#a5f3fc;min-height:14px;white-space:pre-wrap;";

  element.append(header, transport, panRow, canvasWrap, legend, status);

  let audio = null;
  if (typeof Audio === "function") {
    audio = new Audio();
    audio.preload = "auto";
    audio.setAttribute("aria-label", `Full-song timing stem audio for ${stemId}`);
    audio.style.display = "none";
    element.append(audio);
  }

  function on(target, type, handler, opts) {
    if (!target || typeof target.addEventListener !== "function") return;
    target.addEventListener(type, handler, opts);
    listeners.push(() => target.removeEventListener(type, handler, opts));
  }

  function setStatus(text, tone = "info") {
    if (destroyed) return;
    status.textContent = String(text || "");
    status.style.color = tone === "error" ? "#fecaca" : tone === "warn" ? "#fde68a" : "#a5f3fc";
  }

  function selectedDraftLine() {
    return lines.find((line) => Number(line.index) === Number(selectedLine)) || null;
  }

  function currentWindow() {
    const selected = selectedDraftLine();
    return timingVisualWindow({
      duration,
      zoom,
      focusStart: selected ? Number(selected.start) : duration / 2,
      focusEnd: selected ? Number(selected.end) : duration / 2,
      // Interactive zoom always narrows the view, even when a long selected line no longer fits whole.
      // Horizontal panning reaches its off-screen boundaries; a selection-length floor would silently
      // make Zoom + stop working long before the actual zoom limit.
      panStart: panStart == null ? undefined : panStart,
    });
  }

  function syncPositionLabel() {
    positionLabel.textContent = `${timingVisualFormatTime(playhead)} / ${timingVisualFormatTime(duration)}`;
    // The media axis actually in use (decoded when the server answered). Exposed for the panel's tests
    // and for browser verification of the duration handoff.
    element.setAttribute("data-media-duration", duration > 0 ? duration.toFixed(3) : "");
  }

  function syncTransport() {
    playButton.textContent = playing ? "Pause line" : "Play line";
    playButton.disabled = disabled || !lines.length || !audio;
    playButton.setAttribute("aria-pressed", playing ? "true" : "false");
    playButton.title = !audio
      ? "This environment has no audio element, so range playback is unavailable."
      : disabled
        ? "Wait for the running timing operation to finish before playing."
        : "Play the selected line's current draft range from the playhead. Playback never starts by itself.";
    stopButton.disabled = !audio;
    loopButton.textContent = loop ? "Loop: on" : "Loop: off";
    loopButton.setAttribute("aria-pressed", loop ? "true" : "false");
    zoomOutButton.disabled = zoom <= 1;
    zoomInButton.disabled = zoom >= TIMING_VISUAL_MAX_ZOOM;
    fullSongButton.disabled = zoom === 1;
    syncAddLineButton();
    element.setAttribute("data-playing", playing ? "true" : "false");
  }

  // The Add line button is usable only while the playhead sits in a gap that can hold a legal cue and
  // no timing operation owns the draft. The reason is exposed as the title/aria-label, so a disabled
  // button (or a click on a stale render) explains itself instead of doing nothing.
  function syncAddLineButton() {
    const placement = timingVisualNewLinePlacement({ lines, time: playhead, duration });
    const operationReason = disabled ? (disabledReason || "Wait for the running timing operation to finish.") : "";
    const reason = operationReason || placement.reason || "";
    addLineButton.disabled = Boolean(reason);
    addLineButton.title = reason
      || `Add a draft line up to ${TIMING_VISUAL_MAX_NEW_LINE_SECONDS}s at the playhead (${timingVisualFormatTime(playhead)}). `
        + "It is saved only by Save SRT.";
    addLineButton.setAttribute("aria-label", reason ? `Add line unavailable: ${reason}` : "Add line at the playhead");
    element.setAttribute("data-add-line", reason ? "blocked" : "ready");
    element.setAttribute("data-add-line-reason", reason);
  }

  // Where a zoom change should keep the view: the current window centre when the user has panned, the
  // selected line's centre otherwise, and the song centre with no selection. The result is clamped, so a
  // centre near an edge simply lands on that edge.
  function zoomFocusCenter() {
    if (panStart != null) return timingVisualFinite(lastWindow?.start, 0) + (timingVisualFinite(lastWindow?.duration, 0) / 2);
    const selected = selectedDraftLine();
    if (selected) return (Number(selected.start) + Number(selected.end)) / 2;
    return duration / 2;
  }

  function applyZoom(nextZoom) {
    const clamped = Math.min(TIMING_VISUAL_MAX_ZOOM, Math.max(1, timingVisualFinite(nextZoom, zoom)));
    if (clamped === zoom) {
      syncAll();
      return;
    }
    const center = zoomFocusCenter();
    zoom = clamped;
    if (zoom === 1) {
      // The full song shows everything, so there is nothing left to pan.
      panStart = null;
    } else {
      // Use the actual zoom width rather than a selected-line minimum: at close zoom the line may extend
      // beyond the viewport, and the existing pan controls are how its two boundaries are reached.
      const span = timingVisualWindowWidth({ duration, zoom });
      panStart = span > 0 ? timingVisualPanStart({ duration, span, start: center - (span / 2) }) : null;
    }
    syncAll();
  }

  // Move only the visible window. This never touches lines, selection, draft state, playback or the
  // audio element's currentTime: it is a viewport change, not a seek.
  function panTo(start) {
    const view = lastWindow;
    const span = timingVisualFinite(view?.duration, 0);
    if (!(span > 0) || !(duration > 0)) return;
    panStart = timingVisualPanStart({ duration, span, start });
    draw();
    syncPanControls();
  }

  function panByStep(direction) {
    if (zoom <= 1) return;
    const view = lastWindow;
    if (!(view.duration > 0)) return;
    panTo(view.start + (timingVisualPanStep({ span: view.duration }) * direction));
  }

  // Shift+wheel or a horizontal trackpad swipe pans the zoomed window. Only horizontal intent is taken:
  // a plain vertical wheel still scrolls the page, and a listener never calls preventDefault at zoom 1.
  function handleWheel(event) {
    if (destroyed || disabled || zoom <= 1) return;
    const deltaX = timingVisualFinite(event?.deltaX, 0);
    const deltaY = timingVisualFinite(event?.deltaY, 0);
    const horizontal = Boolean(event?.shiftKey) || Math.abs(deltaX) > Math.abs(deltaY);
    if (!horizontal) return;
    const delta = Math.abs(deltaX) >= Math.abs(deltaY) ? deltaX : deltaY;
    if (!delta) return;
    const view = lastWindow;
    const span = timingVisualFinite(view?.duration, 0);
    if (!(span > 0)) return;
    event?.preventDefault?.();
    const { width } = timingVisualRect(canvas);
    const drawWidth = Math.max(240, Math.round(width || canvasWrap.clientWidth || 640));
    // Wheel deltas are pixels in Chrome; Firefox can report lines or pages, so normalise them.
    const mode = timingVisualFinite(event?.deltaMode, 0);
    const pixelScale = mode === 1 ? 16 : mode === 2 ? 200 : 1;
    panTo(view.start + (delta * pixelScale * (span / drawWidth)));
  }

  // Keep the pan controls in step with the visible window: hidden and disabled at zoom 1, and with the
  // range bounded to the real pannable domain for the current span.
  function syncPanControls() {
    const zoomed = zoom > 1;
    const view = lastWindow && lastWindow.duration > 0 ? lastWindow : currentWindow();
    const span = timingVisualFinite(view?.duration, 0);
    const range = timingVisualPanRange({ duration, span });
    panRow.style.display = zoomed ? "flex" : "none";
    panRow.hidden = !zoomed;
    panRow.setAttribute("aria-hidden", zoomed ? "false" : "true");
    panRange.min = String(range.min);
    panRange.max = String(range.max);
    panRange.step = String(range.step);
    panRange.value = String(timingVisualPanStart({ duration, span, start: view?.start }));
    panRange.disabled = !zoomed || disabled;
    const atStart = Number(view?.start || 0) <= range.min + 1e-9;
    const atEnd = Number(view?.start || 0) >= range.max - 1e-9;
    panLeftButton.disabled = !zoomed || disabled || range.max <= 0 || atStart;
    panRightButton.disabled = !zoomed || disabled || range.max <= 0 || atEnd;
    element.setAttribute("data-pan", panStart == null ? "auto" : "manual");
    element.setAttribute("data-pan-start", view && view.duration > 0 ? Number(view.start).toFixed(3) : "");
  }

  function lineState(index) {
    const key = String(states[Number(index)] ?? "none");
    return TIMING_VISUAL_STATES.includes(key) ? key : "none";
  }

  function draw() {
    if (destroyed) return;
    // The window must be computed even when there is no canvas context (a harness or a blocked
    // canvas): pointer mapping and hit testing use it, and they still work without drawing.
    const view = currentWindow();
    lastWindow = view;
    const { width } = timingVisualRect(canvas);
    const drawWidth = Math.max(240, Math.round(width || canvasWrap.clientWidth || 640));
    const height = 210;
    const dpr = typeof window !== "undefined" && Number(window.devicePixelRatio) ? Number(window.devicePixelRatio) : 1;
    if (canvas.width !== Math.round(drawWidth * dpr) || canvas.height !== Math.round(height * dpr)) {
      canvas.width = Math.round(drawWidth * dpr);
      canvas.height = Math.round(height * dpr);
    }
    const context = typeof canvas.getContext === "function" ? canvas.getContext("2d") : null;
    if (!context) {
      // No 2D context (a test harness or a blocked canvas): the controls, the line list below and the
      // numeric fields still work, so nothing is lost beyond the drawing.
      return;
    }
    context.setTransform(dpr, 0, 0, dpr, 0, 0);
    context.clearRect(0, 0, drawWidth, height);
    context.fillStyle = TIMING_VISUAL_COLORS.surface;
    context.fillRect(0, 0, drawWidth, height);

    const rulerHeight = 18;
    const waveTop = rulerHeight + 6;
    const waveBottom = height - 12;
    const mid = waveTop + ((waveBottom - waveTop) / 2);
    const waveHeight = waveBottom - waveTop;
    const drawingLines = dragPreview || lines;

    // Row backgrounds keep the line bands readable without another card per cue.
    const rows = 3;
    for (let row = 0; row < rows; row += 1) {
      context.fillStyle = TIMING_VISUAL_COLORS.rows[row % TIMING_VISUAL_COLORS.rows.length];
      context.fillRect(0, waveTop + ((waveHeight / rows) * row), drawWidth, waveHeight / rows);
    }

    if (peaks.length) {
      const windowPeaks = timingVisualPeakSlice(peaks, {
        windowStart: view.start,
        windowEnd: view.end,
        duration,
      });
      const columns = timingVisualPeakColumns(windowPeaks, drawWidth);
      context.fillStyle = TIMING_VISUAL_COLORS.peakMuted;
      for (let x = 0; x < drawWidth; x += 1) {
        const level = columns[x] || 0;
        const half = Math.max(0.5, level * ((waveHeight / 2) - 3));
        context.fillRect(x, mid - half, 1, half * 2);
      }
    } else {
      context.fillStyle = TIMING_VISUAL_COLORS.muted;
      context.font = "12px sans-serif";
      const message = peaksState === "error"
        ? (peaksMessage || "Waveform peaks unavailable; the line list and playback still work.")
        : peaksState === "empty"
          ? "The peaks response had no points; the line list and playback still work."
          : peaksState === "loading"
            ? "Loading the full-song waveform…"
            : "Waveform peaks are loading when the stem audio is ready.";
      context.fillText(message, 10, mid);
    }

    // Every saved cue is a range rectangle, coloured by its review state.
    const rects = timingVisualLineRects({
      lines: drawingLines,
      window: view,
      width: drawWidth,
      selectedLine,
      maxRows: rows,
    });
    const rowHeight = waveHeight / rows;
    rects.forEach((rect) => {
      const tone = timingVisualStateColor(lineState(rect.index));
      const top = waveTop + (rect.row * rowHeight) + 2;
      const bandHeight = Math.max(8, rowHeight - 4);
      context.fillStyle = tone.fill;
      context.fillRect(rect.left, top, rect.rectWidth, bandHeight);
      context.fillStyle = tone.edge;
      context.fillRect(rect.left, top, Math.min(2, rect.rectWidth), bandHeight);
      if (rect.rectWidth > 3) context.fillRect(rect.left + rect.rectWidth - 1.5, top, 1.5, bandHeight);
      if (rect.selected) {
        context.strokeStyle = TIMING_VISUAL_COLORS.selected;
        context.lineWidth = 1.5;
        context.strokeRect(rect.left, top, Math.max(1, rect.rectWidth), bandHeight);
        context.fillStyle = TIMING_VISUAL_COLORS.handle;
        context.fillRect(rect.left - 3, top, 6, bandHeight);
        context.fillRect(rect.left + rect.rectWidth - 3, top, 6, bandHeight);
      }
      if (rect.rectWidth > 26 && bandHeight >= 12) {
        context.fillStyle = TIMING_VISUAL_COLORS.label;
        context.font = "10px sans-serif";
        const label = `L${rect.index}`;
        context.fillText(label, Math.min(rect.left + 4, drawWidth - 18), top + 11);
      }
    });

    // Ruler with full-song times.
    context.strokeStyle = TIMING_VISUAL_COLORS.grid;
    context.fillStyle = TIMING_VISUAL_COLORS.label;
    context.lineWidth = 1;
    context.font = "10px sans-serif";
    for (const tick of timingVisualRulerTicks({ window: view })) {
      const x = timingVisualTimeToX({ time: tick.time, window: view, width: drawWidth });
      if (x < -1 || x > drawWidth + 1) continue;
      context.beginPath();
      context.moveTo(x, waveBottom);
      context.lineTo(x, waveBottom + 4);
      context.stroke();
      const textWidth = context.measureText(tick.label).width;
      context.fillText(tick.label, Math.min(Math.max(x - (textWidth / 2), 2), Math.max(2, drawWidth - textWidth - 2)), height - 1);
    }

    // Playhead and its full-song time.
    const playX = timingVisualTimeToX({ time: Math.min(Math.max(playhead, 0), duration), window: view, width: drawWidth });
    context.fillStyle = TIMING_VISUAL_COLORS.playhead;
    context.fillRect(playX, waveTop, 1.5, waveHeight);
    const playText = timingVisualFormatTime(playhead);
    context.font = "bold 10px sans-serif";
    const playWidth = context.measureText(playText).width;
    const labelX = Math.min(Math.max(playX + 4, 2), Math.max(2, drawWidth - playWidth - 2));
    context.fillStyle = "rgba(9, 9, 11, 0.72)";
    context.fillRect(labelX - 2, waveTop + 1, playWidth + 4, 13);
    context.fillStyle = TIMING_VISUAL_COLORS.playhead;
    context.fillText(playText, labelX, waveTop + 11);
  }

  function syncAria() {
    const selected = selectedDraftLine();
    const parts = [`Full-song waveform for ${stemId} with ${lines.length} saved line(s).`];
    if (duration > 0) parts.push(`Song length ${timingVisualFormatTime(duration)}.`);
    if (selected) {
      parts.push(`Selected line ${selected.index}: ${Number(selected.start).toFixed(3)} to ${Number(selected.end).toFixed(3)} seconds.`);
    }
    parts.push("Up and Down arrows select a line; Left and Right seek; Space plays the selected line.");
    canvas.setAttribute("aria-label", parts.join(" "));
    canvas.style.cursor = disabled ? "default" : "pointer";
  }

  function syncAll() {
    if (destroyed) return;
    syncTransport();
    syncPositionLabel();
    syncAria();
    draw();
    syncPanControls();
  }

  function localDuration() {
    if (duration > 0) return duration;
    if (Number.isFinite(audioDuration) && audioDuration > 0) return audioDuration;
    return 0;
  }

  function seek(time, { redraw = true } = {}) {
    const total = localDuration();
    const target = Math.min(Math.max(timingVisualFinite(time, 0), 0), total > 0 ? total : 0);
    playhead = timingVisualRound(target);
    if (audio && audio.readyState >= 1) {
      try {
        audio.currentTime = playhead;
      } catch {
        // A seek during metadata settling is retried by the next one.
      }
    }
    syncPositionLabel();
    syncAddLineButton();
    if (redraw) draw();
  }

  function clearPlayGuards() {
    if (rafId != null && typeof window !== "undefined" && typeof window.cancelAnimationFrame === "function") {
      window.cancelAnimationFrame(rafId);
    }
    rafId = null;
    if (guardTimer != null) {
      if (typeof clearTimeout === "function") clearTimeout(guardTimer);
      guardTimer = null;
    }
  }

  function clearPendingPlay() {
    if (pendingPlay && typeof pendingPlay.cancel === "function") pendingPlay.cancel();
    pendingPlay = null;
  }

  function selectedRange() {
    const selected = selectedDraftLine();
    if (!selected) return null;
    const start = Math.max(0, timingVisualFinite(selected.start, 0));
    const end = Math.max(start, timingVisualFinite(selected.end, start));
    if (!(end > start)) return null;
    return { start, end };
  }

  function withMetadata(action) {
    if (!audio) return;
    if (audio.readyState >= 1) {
      action();
      return;
    }
    clearPendingPlay();
    setStatus("Loading the stem audio…");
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
      if (!destroyed) setStatus("The stem audio could not be loaded. The waveform and numeric editing still work.", "error");
    };
    audio.addEventListener("loadedmetadata", onReady);
    audio.addEventListener("error", onError);
    audio.addEventListener("abort", cleanup);
    pendingPlay = { cleanup, cancel: cleanup };
    try {
      audio.load();
    } catch {
      // Loading was already in progress; the listeners above still fire.
    }
  }

  function handleBoundary() {
    clearPlayGuards();
    const range = activeRange;
    if (!audio) return;
    if (!range) {
      audio.pause();
      return;
    }
    if (loop && !destroyed) {
      audio.pause();
      seek(range.start, { redraw: false });
      const promise = audio.play();
      if (promise && typeof promise.catch === "function") {
        promise.catch((error) => setStatus(`Playback could not continue: ${String(error?.message || error)}`, "error"));
      }
      armPlayGuard();
      return;
    }
    audio.pause();
    seek(range.end);
  }

  function armPlayGuard() {
    clearPlayGuards();
    const range = activeRange;
    if (!range || !audio) return;
    const remaining = Math.max(0.02, range.end - audio.currentTime);
    guardTimer = setTimeout(handleBoundary, (remaining * 1000) + 250);
    const tick = () => {
      if (destroyed || !activeRange) return;
      if (audio.currentTime >= activeRange.end - 0.012) {
        handleBoundary();
        return;
      }
      playhead = Math.min(Math.max(audio.currentTime, 0), localDuration());
      syncPositionLabel();
      syncAddLineButton();
      draw();
      if (typeof window !== "undefined" && typeof window.requestAnimationFrame === "function") {
        rafId = window.requestAnimationFrame(tick);
      }
    };
    playhead = Math.min(Math.max(audio.currentTime, 0), localDuration());
    if (typeof window !== "undefined" && typeof window.requestAnimationFrame === "function") {
      rafId = window.requestAnimationFrame(tick);
    }
  }

  function playRange(start, end) {
    if (destroyed || disabled || !audio) return;
    const total = localDuration();
    const from = Math.min(Math.max(timingVisualFinite(start, 0), 0), total);
    const to = Math.min(Math.max(timingVisualFinite(end, from), from), total);
    if (!(to > from)) return;
    activeRange = { start: from, end: to };
    withMetadata(() => {
      if (destroyed) return;
      seek(from, { redraw: false });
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
    if (audio) {
      try {
        audio.pause();
      } catch {
        // Detached media elements have nothing to pause.
      }
    }
    activeRange = null;
    playing = false;
    if (reset) {
      const range = selectedRange();
      seek(range ? range.start : 0, { redraw: false });
    }
    syncTransport();
    draw();
  }

  function togglePlay() {
    if (!audio || disabled) return;
    if (!audio.paused) {
      audio.pause();
      return;
    }
    const range = selectedRange();
    if (!range) {
      setStatus("Select a line with a time range before playing.", "warn");
      return;
    }
    if (playhead >= range.start && playhead < range.end - 0.02) playRange(playhead, range.end);
    else playRange(range.start, range.end);
  }

  // Events: one place owns pause/play/timeupdate so loop and stop guards cannot double-fire.
  on(audio, "play", () => {
    if (destroyed) return;
    playing = true;
    if (!activeRange) activeRange = selectedRange();
    syncTransport();
    armPlayGuard();
  });
  on(audio, "pause", () => {
    if (destroyed) return;
    playing = false;
    clearPlayGuards();
    if (Number.isFinite(audio.currentTime)) playhead = Math.min(Math.max(audio.currentTime, 0), localDuration());
    syncTransport();
    syncPositionLabel();
    syncAddLineButton();
    draw();
  });
  on(audio, "timeupdate", () => {
    if (destroyed) return;
    if (activeRange && audio.currentTime >= activeRange.end - 0.012) {
      handleBoundary();
      return;
    }
    playhead = Math.min(Math.max(audio.currentTime, 0), localDuration());
    syncPositionLabel();
    syncAddLineButton();
    draw();
  });
  on(audio, "loadedmetadata", () => {
    if (destroyed) return;
    const seconds = timingVisualFinite(audio.duration);
    if (Number.isFinite(seconds) && seconds > 0) {
      audioDuration = seconds;
      // When the peaks answer already gave a decoded length, the drawing was built on it, so it stays the
      // axis and the element only supplies the playable length. Without peaks, the element's own decoded
      // duration becomes the axis. Metadata stays a warning baseline either way.
      if (!(decodedDuration > 0)) {
        decodedDuration = seconds;
        duration = seconds;
        if (!durationWarning && metadataDuration > 0 && Math.abs(seconds - metadataDuration) > 0.25) {
          durationWarning = `The decoded stem audio is ${seconds.toFixed(3)}s but the saved timing metadata says `
            + `${metadataDuration.toFixed(3)}s. The waveform, seek and drag mapping use the decoded length; `
            + "lines outside it are clamped when edited.";
        }
      }
    }
    syncDimensionNotes();
    syncAll();
  });
  on(audio, "error", () => {
    if (destroyed) return;
    setStatus("The stem audio could not be loaded. The waveform and numeric editing still work; Save SRT and Export SRT are unaffected.", "warn");
  });

  function syncDimensionNotes() {
    const notes = [];
    if (sourceInfo) notes.push(sourceInfo);
    if (durationWarning) notes.push(durationWarning);
    if (notes.length && peaksState === "ready") setStatus(notes.join("\n"), durationWarning ? "warn" : "info");
  }

  // Pointer editing. A click on a line selects it; a drag from the selected line's handle previews the
  // boundary edit locally and is committed to the parent draft only on pointerup.
  function pointerX(event) {
    const rect = timingVisualRect(canvas);
    return timingVisualFinite(event?.clientX, 0) - rect.left;
  }

  function handlePointerDown(event) {
    if (destroyed || disabled || (event && event.button !== undefined && event.button !== 0)) return;
    const { width } = timingVisualRect(canvas);
    const drawWidth = Math.max(240, Math.round(width || canvasWrap.clientWidth || 640));
    const x = pointerX(event);
    const hit = timingVisualHitTest({
      lines,
      window: lastWindow,
      width: drawWidth,
      x,
      selectedLine,
    });
    if (hit.type === "handle") {
      dragEdge = hit.edge;
      dragLine = hit.line;
      dragOrigin = lines.map((line) => ({ index: Number(line.index), start: Number(line.start), end: Number(line.end) }));
      dragPreview = dragOrigin.map((line) => ({ ...line }));
      dragPointerId = event?.pointerId;
      if (dragPointerId != null && typeof canvas.setPointerCapture === "function") {
        try {
          canvas.setPointerCapture(dragPointerId);
        } catch {
          // Pointer capture is an enhancement; dragging still works without it.
        }
      }
      event?.preventDefault?.();
      return;
    }
    if (hit.type === "line") {
      if (Number(hit.line) !== Number(selectedLine)) {
        selectLine(Number(hit.line));
      } else {
        // A click inside the already selected line seeks instead of doing nothing, so the playhead is
        // reachable without a keyboard.
        seek(hit.time);
      }
      event?.preventDefault?.();
      return;
    }
    seek(hit.time);
    event?.preventDefault?.();
  }

  function handlePointerMove(event) {
    if (destroyed) return;
    const { width } = timingVisualRect(canvas);
    const drawWidth = Math.max(240, Math.round(width || canvasWrap.clientWidth || 640));
    if (dragEdge) {
      const time = timingVisualXToTime({ x: pointerX(event), window: lastWindow, width: drawWidth });
      const result = timingVisualBoundaryEdit({
        lines: dragOrigin || lines,
        line: dragLine,
        edge: dragEdge,
        time,
        duration,
      });
      if (result.ok && result.changed.length) {
        dragPreview = result.lines;
        draw();
      }
      event?.preventDefault?.();
      return;
    }
    const hit = timingVisualHitTest({
      lines,
      window: lastWindow,
      width: drawWidth,
      x: pointerX(event),
      selectedLine,
    });
    canvas.style.cursor = disabled ? "default" : hit.type === "handle" ? "ew-resize" : hit.type === "line" ? "pointer" : "crosshair";
  }

  function finishDrag(event) {
    if (!dragEdge) return;
    const line = dragLine;
    const preview = dragPreview;
    dragEdge = null;
    dragLine = 0;
    const origin = dragOrigin;
    dragOrigin = null;
    dragPreview = null;
    if (dragPointerId != null && typeof canvas.releasePointerCapture === "function") {
      try {
        canvas.releasePointerCapture(dragPointerId);
      } catch {
        // Already released.
      }
    }
    dragPointerId = null;
    if (!preview) {
      draw();
      return;
    }
    // Only lines whose start/end actually moved become draft edits; a click that did not move an edge
    // must not mark the draft dirty.
    const changed = [];
    const baseline = origin || lines;
    for (const item of preview) {
      const before = baseline.find((entry) => Number(entry.index) === Number(item.index));
      if (!before) continue;
      const startMoved = Math.abs(Number(before.start) - Number(item.start)) > TIMING_VISUAL_ABUT_TOLERANCE_SECONDS;
      const endMoved = Math.abs(Number(before.end) - Number(item.end)) > TIMING_VISUAL_ABUT_TOLERANCE_SECONDS;
      if (!startMoved && !endMoved) continue;
      changed.push({ index: Number(item.index), start: Number(item.start), end: Number(item.end) });
    }
    if (!changed.length) {
      draw();
      return;
    }
    lines = lines.map((item) => {
      const update = changed.find((entry) => Number(entry.index) === Number(item.index));
      return update ? { ...item, start: update.start, end: update.end } : item;
    });
    if (typeof options.onLinesChange === "function") {
      options.onLinesChange(changed);
    }
    syncAll();
  }

  function selectLine(line, source = "pointer") {
    const wanted = Number(line);
    if (!Number.isFinite(wanted) || wanted <= 0) return;
    if (wanted === Number(selectedLine)) {
      syncAll();
      return;
    }
    selectedLine = wanted;
    // Selecting a line leaves manual pan and focuses that line again, so its handles and range are in view.
    panStart = null;
    // A selection change stops the previous line's playback: the transport always describes the
    // selected line, and nothing keeps playing behind a different selection.
    stopPlayback();
    // The source lets the caller restore keyboard focus to the canvas after its re-render; a pointer
    // click has no focus to keep.
    if (typeof options.onSelectLine === "function") options.onSelectLine(wanted, { source });
    else syncAll();
  }

  on(canvas, "pointerdown", handlePointerDown);
  on(canvas, "pointermove", handlePointerMove);
  on(canvas, "pointerup", finishDrag);
  on(canvas, "pointercancel", finishDrag);
  // Non-passive so a panning wheel gesture can stop the page from scrolling underneath the waveform.
  on(canvas, "wheel", handleWheel, { passive: false });
  on(canvas, "keydown", (event) => {
    if (destroyed) return;
    const key = String(event?.key || "");
    if (key === "ArrowDown" || key === "ArrowUp") {
      const direction = key === "ArrowDown" ? "next" : "prev";
      const next = timingVisualSelectionStep({ selected: selectedLine, lineCount: lines.length, direction });
      if (next && next !== selectedLine) selectLine(next, "keyboard");
      event?.preventDefault?.();
      return;
    }
    if (key === "Home") {
      const next = timingVisualSelectionStep({ lineCount: lines.length, direction: "first" });
      if (next) selectLine(next, "keyboard");
      event?.preventDefault?.();
      return;
    }
    if (key === "End") {
      const next = timingVisualSelectionStep({ lineCount: lines.length, direction: "last" });
      if (next) selectLine(next, "keyboard");
      event?.preventDefault?.();
      return;
    }
    if (key === "ArrowLeft" || key === "ArrowRight") {
      const step = (event?.shiftKey ? 0.5 : TIMING_VISUAL_NUDGE_SECONDS) * (key === "ArrowLeft" ? -1 : 1);
      seek(playhead + step);
      event?.preventDefault?.();
      return;
    }
    if (key === " " || key === "Enter") {
      togglePlay();
      event?.preventDefault?.();
    }
  });

  playButton.onclick = togglePlay;
  stopButton.onclick = () => stopPlayback();
  loopButton.onclick = () => {
    loop = !loop;
    if (loop && !playing) setStatus("Loop is on. The selected line's draft range is the loop range.");
    syncTransport();
  };
  zoomOutButton.onclick = () => applyZoom(zoom / 2);
  zoomInButton.onclick = () => applyZoom(zoom * 2);
  fullSongButton.onclick = () => applyZoom(1);
  addLineButton.onclick = () => {
    if (destroyed) return;
    if (disabled) {
      setStatus(disabledReason || "Wait for the running timing operation to finish before adding a line.", "warn");
      return;
    }
    const placement = timingVisualNewLinePlacement({ lines, time: playhead, duration });
    if (!placement.ok) {
      setStatus(placement.reason, "warn");
      syncAddLineButton();
      return;
    }
    // Adding a line is a draft-only action in the panel: it never saves, refines or moves the playhead.
    if (typeof options.onAddLine === "function") {
      options.onAddLine({
        time: placement.time,
        start: placement.start,
        end: placement.end,
        gapStart: placement.gapStart,
        gapEnd: placement.gapEnd,
      });
    } else {
      setStatus("This editor cannot add a line because its panel did not provide an add handler.", "warn");
    }
  };
  panLeftButton.onclick = () => panByStep(-1);
  panRightButton.onclick = () => panByStep(1);
  panRange.oninput = () => {
    const value = Number(panRange.value);
    if (!Number.isFinite(value)) return;
    panTo(value);
  };

  // Peaks: cached by stem + source hash + point count, so reopening the panel or re-rendering the stem
  // never decodes the full song again.
  function loadPeaks() {
    const key = `stem|${stemId}|${sourceHash}|${maxPoints}`;
    let record = peaksCache ? peaksCache.get(key) : null;
    if (record && record.data) {
      applyPeaks(record.data);
      return;
    }
    if (record && record.promise) {
      peaksState = "loading";
      syncAll();
      record.promise.then((data) => {
        if (!destroyed) applyPeaks(data);
      }).catch((error) => {
        if (!destroyed) failPeaks(error);
      });
      return;
    }
    record = { data: null, promise: null, state: "loading" };
    if (peaksCache) peaksCache.set(key, record);
    peaksState = "loading";
    syncAll();
    let body;
    try {
      body = timingVisualStemPeaksRequest({ projectFolder, stemId, sourceHash, maxPoints });
    } catch (error) {
      failPeaks(error);
      return;
    }
    record.promise = Promise.resolve()
      .then(() => request(TIMING_VISUAL_PEAKS_ROUTE, body, 60000))
      .then((data) => {
        record.promise = null;
        record.data = data && typeof data === "object" ? data : {};
        record.state = "ready";
        return record.data;
      })
      .catch((error) => {
        record.promise = null;
        record.state = "error";
        record.error = String(error?.message || error);
        if (peaksCache) peaksCache.delete(key);
        throw error;
      });
    record.promise.then((data) => {
      if (!destroyed) applyPeaks(data);
    }).catch((error) => {
      if (!destroyed) failPeaks(error);
    });
  }

  function applyPeaks(data) {
    if (destroyed) return;
    const payload = data && typeof data === "object" ? data : {};
    peaks = Array.isArray(payload.peaks) ? payload.peaks : [];
    const serverDuration = timingVisualFinite(payload.duration);
    if (Number.isFinite(serverDuration) && serverDuration > 0) {
      // Peaks come from the decoded stem, so this is the real media length: waveform, seek, drag and
      // clamp mapping all use it. The stem record's duration (or the main audio as a last resort) is
      // only the warning baseline, never the axis once the server has answered.
      decodedDuration = serverDuration;
      duration = serverDuration;
    }
    const rate = timingVisualFinite(payload.sample_rate, 0);
    const channels = timingVisualFinite(payload.channels, 0);
    sourceInfo = [
      rate ? `${Math.round(rate)} Hz` : "",
      channels ? `${channels} channel(s)` : "",
      Number.isFinite(serverDuration) ? `${serverDuration.toFixed(3)}s stem audio` : "",
    ].filter(Boolean).join(", ");
    durationWarning = Number.isFinite(serverDuration) && metadataDuration > 0
      && Math.abs(serverDuration - metadataDuration) > 0.25
      ? `The decoded stem audio is ${serverDuration.toFixed(3)}s but the saved timing metadata says ${metadataDuration.toFixed(3)}s. `
        + "The waveform, seek and drag mapping use the decoded length; lines outside it are clamped when edited."
      : "";
    peaksState = peaks.length ? "ready" : "empty";
    setStatus(
      peaks.length
        ? (sourceInfo || "")
        : "The waveform peaks were empty. The line list, numeric editing and playback still work.",
      peaks.length ? "info" : "warn",
    );
    if (durationWarning) setStatus([sourceInfo, durationWarning].filter(Boolean).join("\n"), "warn");
    syncAll();
  }

  function failPeaks(error) {
    if (destroyed) return;
    peaksState = "error";
    peaksMessage = `Waveform peaks could not be loaded: ${String(error?.message || error)}.`;
    setStatus(`${peaksMessage} The line list, numeric editing and playback still work.`, "warn");
    draw();
  }

  function setAudioSource() {
    if (!audio) return;
    let url = "";
    try {
      url = timingVisualStemAudioUrl({ projectFolder, stemId, sourceHash });
    } catch (error) {
      setStatus(String(error?.message || error), "warn");
      return;
    }
    try {
      audio.src = url;
    } catch {
      setStatus("The stem audio URL could not be set.", "warn");
    }
  }

  function destroy() {
    if (destroyed) return;
    destroyed = true;
    clearPlayGuards();
    clearPendingPlay();
    if (audio) {
      try {
        audio.pause();
      } catch {
        // Nothing to stop.
      }
      try {
        audio.removeAttribute("src");
        audio.load();
      } catch {
        // Detached media elements may reject load(); the source is gone either way.
      }
    }
    listeners.splice(0).forEach((remove) => {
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
    timingVisualRemove(element);
  }

  function detach() {
    timingVisualRemove(element);
  }

  function pause() {
    if (audio && !audio.paused) {
      try {
        audio.pause();
      } catch {
        // Nothing to pause.
      }
    }
  }

  function update(next = {}) {
    if (destroyed) return;
    // The range a guard is currently armed for, captured before the new props land.
    const beforeRange = selectedRange();
    const wasPlaying = playing || Boolean(activeRange);
    if (Array.isArray(next.lines)) lines = next.lines.map((line) => ({ ...line }));
    if (next.selectedLine !== undefined) {
      const wanted = Number(next.selectedLine) || 0;
      // A parent-driven selection change (click, keyboard, next/prev buttons) is the same manual-pan
      // exit as selecting on the canvas. A routine re-render passes the same line and keeps the pan.
      if (wanted !== Number(selectedLine)) panStart = null;
      selectedLine = wanted;
    }
    if (next.states && typeof next.states === "object") states = { ...next.states };
    if (next.duration !== undefined) {
      const wanted = Math.max(0, timingVisualFinite(next.duration, 0));
      if (wanted > 0) {
        metadataDuration = wanted;
        // Only pre-decode does the metadata stand in for the axis; a decoded length always wins.
        if (!(decodedDuration > 0)) duration = wanted;
        else duration = decodedDuration;
      }
    }
    if (next.disabled !== undefined) disabled = next.disabled === true;
    if (next.disabledReason !== undefined) disabledReason = String(next.disabledReason || "").trim();
    if (disabled && dragEdge) {
      dragEdge = null;
      dragPreview = null;
      dragLine = 0;
      dragOrigin = null;
    }
    // A reload or a numeric edit that changes the selected line's range while it is playing must not
    // leave a guard armed for times that no longer exist: stop instead of playing into the old window.
    // Routine renders that do not change the range keep playing.
    if (wasPlaying && !timingVisualRangesEqual(beforeRange, selectedRange())) {
      stopPlayback();
    }
    syncAll();
  }

  if (audio) setAudioSource();
  else setStatus("Audio playback is unavailable in this environment; the waveform, selection and numeric editing still work.", "warn");
  // The playhead starts on the selected line (never playing): opening the editor must not autoplay.
  const initialRange = selectedRange();
  if (initialRange) seek(initialRange.start, { redraw: false });
  syncAll();
  loadPeaks();

  if (typeof ResizeObserver === "function") {
    resizeObserver = new ResizeObserver(() => {
      if (!destroyed) draw();
    });
    resizeObserver.observe(canvasWrap);
    disposers.push(() => resizeObserver.disconnect());
  } else if (typeof window !== "undefined" && typeof window.addEventListener === "function") {
    const redraw = () => {
      if (!destroyed) draw();
    };
    window.addEventListener("resize", redraw);
    disposers.push(() => window.removeEventListener("resize", redraw));
  }

  return {
    element,
    update,
    detach,
    destroy,
    pause,
    // Restoring keyboard focus after the parent re-renders its DOM: the canvas node itself survives a
    // render (the editor is moved, not rebuilt), so it can be focused again.
    focus: () => {
      if (destroyed) return;
      try {
        canvas.focus();
      } catch {
        // A detached canvas cannot take focus; the panel's own controls still work.
      }
    },
    isPlaying: () => playing || Boolean(activeRange),
    getActiveRange: () => (activeRange ? { ...activeRange } : null),
    isDestroyed: () => destroyed,
    getZoom: () => zoom,
    setZoom: (value) => applyZoom(value),
    getPanStart: () => panStart,
    getPanLimit: () => timingVisualPanLimit({ duration, span: timingVisualFinite(lastWindow?.duration, 0) }),
    getWindow: () => lastWindow,
    getLines: () => lines.map((line) => ({ ...line })),
  };
}
