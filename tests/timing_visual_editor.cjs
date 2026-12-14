const assert = require("node:assert/strict");
const vm = require("node:vm");
const { test } = require("node:test");
const { readBuilderModule } = require("./builder_source.cjs");

// The visual editor is a separate module. Its drawing and audio lived inside functions, so evaluating
// the module text in an empty context only defines the pure helpers used here.
const context = vm.createContext({ console });
vm.runInContext(readBuilderModule("timing_visual_editor.mjs"), context);
const run = (code) => vm.runInContext(code, context);
const plain = (value) => JSON.parse(JSON.stringify(value));
const call = (name, args) => plain(run(`${name}(${JSON.stringify(args)})`));

const window1 = (args) => call("timingVisualWindow", args);
const toX = (args) => run(`timingVisualTimeToX(${JSON.stringify(args)})`);
const toTime = (args) => run(`timingVisualXToTime(${JSON.stringify(args)})`);
const boundaryEdit = (args) => call("timingVisualBoundaryEdit", args);
const hitTest = (args) => call("timingVisualHitTest", args);

const lines = (...ranges) => ranges.map(([start, end], index) => ({ index: index + 1, start, end, text: `line ${index + 1}` }));

test("zoom mapping: full song, focus window, clamping and the minimum span", () => {
  const full = window1({ duration: 240, zoom: 1 });
  assert.deepEqual(full, { start: 0, end: 240, duration: 240, zoom: 1 });

  // Zoom 4 around the selected line keeps a 60s window centred on it.
  const zoomed = window1({ duration: 240, zoom: 4, focusStart: 118, focusEnd: 122 });
  assert.equal(zoomed.duration, 60);
  assert.equal(zoomed.start, 90);
  assert.equal(zoomed.end, 150);

  // A window never leaves the song.
  assert.deepEqual(window1({ duration: 240, zoom: 8, focusStart: 0, focusEnd: 1 }), { start: 0, end: 30, duration: 30, zoom: 8 });
  assert.deepEqual(window1({ duration: 240, zoom: 8, focusStart: 239, focusEnd: 240 }), { start: 210, end: 240, duration: 30, zoom: 8 });

  // A long selected line sets a floor on the window width so its handles stay on screen.
  const wide = window1({ duration: 240, zoom: 32, focusStart: 10, focusEnd: 110, minSpan: 120 });
  assert.equal(wide.duration, 120, "the minimum span wins over the zoom width");

  // Close zoom reaches 1024x for sub-second editing on a full-length song.
  assert.equal(run("TIMING_VISUAL_MAX_ZOOM"), 1024);
  const close = window1({ duration: 240, zoom: 1024, focusStart: 10, focusEnd: 20 });
  assert.equal(close.zoom, 1024);
  assert.equal(close.duration, 0.234);

  // Zoom is clamped into range, and a zero-length song has no window.
  assert.equal(window1({ duration: 100, zoom: 9999 }).zoom, run("TIMING_VISUAL_MAX_ZOOM"));
  assert.equal(window1({ duration: 100, zoom: 0.1 }).zoom, 1);
  assert.deepEqual(window1({ duration: 0, zoom: 4 }), { start: 0, end: 0, duration: 0, zoom: 4 });
});

test("window width is extracted so zoom and pan share one span formula", () => {
  assert.equal(run("timingVisualWindowWidth({ duration: 240, zoom: 4 })"), 60);
  assert.equal(run("timingVisualWindowWidth({ duration: 240, zoom: 1 })"), 240);
  assert.equal(run("timingVisualWindowWidth({ duration: 240, zoom: 32, minSpan: 120 })"), 120, "the minimum span still wins");
  assert.equal(run("timingVisualWindowWidth({ duration: 0, zoom: 4 })"), 0);
});

test("manual pan start is used inside the song and clamped at both edges", () => {
  // Zoom 4 over 240s is a 60s window; a manual start between 0 and 180 is honoured exactly.
  assert.deepEqual(window1({ duration: 240, zoom: 4, panStart: 40 }), { start: 40, end: 100, duration: 60, zoom: 4 });
  assert.deepEqual(window1({ duration: 240, zoom: 4, panStart: -50 }), { start: 0, end: 60, duration: 60, zoom: 4 });
  assert.deepEqual(window1({ duration: 240, zoom: 4, panStart: 1000 }), { start: 180, end: 240, duration: 60, zoom: 4 });
  // Focus arguments are ignored once a manual pan is active.
  assert.equal(window1({ duration: 240, zoom: 4, focusStart: 200, focusEnd: 201, panStart: 10 }).start, 10);
  // Panning never changes the visible span.
  const span = window1({ duration: 240, zoom: 8, panStart: 30 }).duration;
  assert.equal(span, 30);
  assert.equal(window1({ duration: 240, zoom: 8, panStart: 90 }).duration, 30);
});

test("pan helpers clamp the start, bound the range and step by a quarter span", () => {
  const num = (code) => run(code);
  assert.equal(num("timingVisualPanLimit({ duration: 240, span: 60 })"), 180);
  assert.equal(num("timingVisualPanLimit({ duration: 240, span: 0 })"), 240, "a zero-width window pans across the whole song");
  assert.equal(num("timingVisualPanLimit({ duration: 240, span: 500 })"), 0, "a full-song span cannot pan");
  assert.equal(num("timingVisualPanStart({ duration: 240, span: 60, start: -10 })"), 0);
  assert.equal(num("timingVisualPanStart({ duration: 240, span: 60, start: 999 })"), 180);
  assert.equal(num("timingVisualPanStart({ duration: 240, span: 60, start: 42.1234 })"), 42.123);
  assert.equal(num("timingVisualPanStep({ span: 60 })"), 15, "a button step is a quarter of the visible span");

  // The range spans visible start 0..duration-visibleSpan, with a bounded positive step.
  assert.deepEqual(call("timingVisualPanRange", { duration: 240, span: 60 }), { min: 0, max: 180, step: 0.05 });
  const tight = call("timingVisualPanRange", { duration: 10, span: 9.5 });
  assert.deepEqual(tight, { min: 0, max: 0.5, step: 0.001 }, "the step never collapses to zero on a tiny pan range");
  assert.deepEqual(call("timingVisualPanRange", { duration: 240, span: 240 }), { min: 0, max: 0, step: 0.001 });
});

test("new-line placement centres in a gap and clamps at cue and song edges", () => {
  const gapLines = lines([1, 2], [4, 5]);
  assert.deepEqual(call("timingVisualNewLinePlacement", { lines: gapLines, time: 3, duration: 10 }), {
    ok: true, reason: "", time: 3, start: 2.5, end: 3.5, gapStart: 2, gapEnd: 4, gapLength: 2, length: 1,
  });
  assert.equal(call("timingVisualNewLinePlacement", { lines: gapLines, time: 2.05, duration: 10 }).start, 2);
  assert.equal(call("timingVisualNewLinePlacement", { lines: gapLines, time: 3.95, duration: 10 }).end, 4);
  assert.deepEqual(call("timingVisualNewLinePlacement", { lines: lines([2, 3]), time: 0.2, duration: 10 }), {
    ok: true, reason: "", time: 0.2, start: 0, end: 1, gapStart: 0, gapEnd: 2, gapLength: 2, length: 1,
  });
  const afterLast = call("timingVisualNewLinePlacement", { lines: lines([1, 2]), time: 9.8, duration: 10 });
  assert.equal(afterLast.start, 9);
  assert.equal(afterLast.end, 10);
  const shortGap = call("timingVisualNewLinePlacement", { lines: lines([1, 2], [2.4, 3]), time: 2.2, duration: 10 });
  assert.equal(shortGap.start, 2);
  assert.equal(shortGap.end, 2.4);
  const exactMinimum = call("timingVisualNewLinePlacement", { lines: lines([1, 2], [2.05, 3]), time: 2.025, duration: 10 });
  assert.equal(exactMinimum.ok, true);
  assert.equal(exactMinimum.length, 0.05);
});

test("new-line placement refuses an occupied, missing or unusable range", () => {
  const occupied = call("timingVisualNewLinePlacement", { lines: lines([1, 2]), time: 1.5, duration: 10 });
  assert.equal(occupied.ok, false);
  assert.match(occupied.reason, /inside line 1/);
  assert.equal(call("timingVisualNewLinePlacement", { lines: [], time: 1, duration: 0 }).ok, false);
  const tooSmall = call("timingVisualNewLinePlacement", { lines: lines([1, 2], [2.048, 3]), time: 2.02, duration: 10 });
  assert.equal(tooSmall.ok, false);
  assert.match(tooSmall.reason, /shorter than the 0\.050s minimum/);
  const empty = call("timingVisualNewLinePlacement", { lines: [], time: 5, duration: 10 });
  assert.equal(empty.ok, true);
  assert.equal(empty.start, 4.5);
  assert.equal(empty.end, 5.5);
  const rounded = call("timingVisualNewLinePlacement", { lines: [], time: 5.1236, duration: 10 });
  assert.equal(rounded.start, 4.624, "placement is rounded to SRT milliseconds");
  assert.equal(rounded.end, 5.624);
});

test("time to x and back is stable and stays inside the visible window", () => {
  const window = { start: 90, end: 150, duration: 60 };
  assert.equal(toX({ time: 90, window, width: 600 }), 0);
  assert.equal(toX({ time: 120, window, width: 600 }), 300);
  assert.equal(toX({ time: 150, window, width: 600 }), 600);
  // A click outside the rectangle maps to the nearest edge instead of a time from another window.
  assert.equal(toTime({ x: -40, window, width: 600 }), 90);
  assert.equal(toTime({ x: 900, window, width: 600 }), 150);
  assert.equal(toTime({ x: 300, window, width: 600 }), 120);
  // Round trip at a zoomed scale.
  const zoomed = window1({ duration: 240, zoom: 16, focusStart: 50, focusEnd: 51 });
  const x = toX({ time: 50.5, window: zoomed, width: 800 });
  assert.equal(toTime({ x, window: zoomed, width: 800 }), 50.5);
});

test("peaks are sliced to the visible window so zoom shows the right audio", () => {
  const peaks = Array.from({ length: 100 }, (_, index) => index / 100);
  const full = plain(run(`timingVisualPeakSlice(${JSON.stringify(peaks)}, ${JSON.stringify({ windowStart: 0, windowEnd: 100, duration: 100 })})`));
  assert.equal(full.length, 100);
  const quarter = plain(run(`timingVisualPeakSlice(${JSON.stringify(peaks)}, ${JSON.stringify({ windowStart: 50, windowEnd: 75, duration: 100 })})`));
  assert.deepEqual(quarter, peaks.slice(50, 75), "the zoomed window draws only its own peaks");
  // Columns collapse a pair array to one amplitude per column and never produce NaN.
  const columns = Array.from(run(`timingVisualPeakColumns([[0.2, -0.9], [0.1, 0.3]], 2)`));
  assert.ok(Math.abs(columns[0] - 0.9) < 1e-6, "the louder channel of a pair wins");
  assert.ok(Math.abs(columns[1] - 0.3) < 1e-6);
  const empty = Array.from(run(`timingVisualPeakColumns([], 3)`));
  assert.deepEqual(empty, [0, 0, 0]);
});

test("ruler ticks are round steps inside the window", () => {
  const full = plain(run(`timingVisualRulerTicks(${JSON.stringify({ window: { start: 0, end: 240, duration: 240 } })})`));
  assert.ok(full.length >= 4 && full.length <= 9);
  assert.equal(full[0].time, 0);
  full.forEach((tick) => assert.match(tick.label, /^\d+:\d{2}\.\d{3}$/));
  const zoomed = plain(run(`timingVisualRulerTicks(${JSON.stringify({ window: { start: 100, end: 106, duration: 6 } })})`));
  assert.ok(zoomed.every((tick) => tick.time >= 100 && tick.time <= 106));
  assert.equal(zoomed[0].time, 100);
});

test("line rectangles follow the window, keep rows apart and mark the selection", () => {
  const window = { start: 0, end: 10, duration: 10 };
  const rects = plain(run(`timingVisualLineRects(${JSON.stringify({
    lines: lines([1, 2], [3, 4], [5, 6]),
    window,
    width: 1000,
    selectedLine: 2,
  })})`));
  assert.deepEqual(rects.map((rect) => rect.index), [1, 2, 3]);
  assert.deepEqual(rects.map((rect) => rect.left), [100, 300, 500]);
  assert.deepEqual(rects.map((rect) => rect.rectWidth), [100, 100, 100]);
  assert.deepEqual(rects.map((rect) => rect.row), [0, 0, 0], "non-overlapping cues share a row");
  assert.deepEqual(rects.map((rect) => rect.selected), [false, true, false]);

  // A zoomed window clips rectangles to its own axis: 5.0-6.0 sits at the right edge of a 4-6s window.
  const zoomed = plain(run(`timingVisualLineRects(${JSON.stringify({
    lines: lines([1, 2], [5, 6]),
    window: { start: 4, end: 6, duration: 2 },
    width: 400,
    selectedLine: 1,
  })})`));
  assert.equal(zoomed[0].left, -600, "a line before the window is drawn off-screen, not rescaled");
  assert.equal(zoomed[1].left, 200);
  assert.equal(zoomed[1].rectWidth, 200);
});

test("hit testing prefers the selected line's handles, then a line, then seeking", () => {
  const window = { start: 0, end: 10, duration: 10 };
  const list = lines([1, 2], [3, 4], [5, 6]);
  // Line 2 is 3.0-4.0s, so its handles sit at x=300 and x=400 in a 0-10s window 1000px wide.
  const handle = hitTest({ lines: list, window, width: 1000, x: 403, selectedLine: 2 });
  assert.deepEqual(handle, { type: "handle", line: 2, edge: "end" });
  const startHandle = hitTest({ lines: list, window, width: 1000, x: 298, selectedLine: 2 });
  assert.deepEqual(startHandle, { type: "handle", line: 2, edge: "start" });
  const lineHit = hitTest({ lines: list, window, width: 1000, x: 150, selectedLine: 2 });
  assert.equal(lineHit.type, "line");
  assert.equal(lineHit.line, 1);
  const empty = hitTest({ lines: list, window, width: 1000, x: 800, selectedLine: 2 });
  assert.equal(empty.type, "empty");
  assert.equal(empty.time, 8);
  // An edge of a line that is not selected is not a handle: it selects that line instead.
  const neighbourEdge = hitTest({ lines: list, window, width: 1000, x: 503, selectedLine: 2 });
  assert.equal(neighbourEdge.type, "line");
  assert.equal(neighbourEdge.line, 3, "line 3's edge is a hit on line 3, not a handle of the selected line");
});

test("boundary edit moves only the dragged edge and clamps to duration and minimum duration", () => {
  const list = lines([1, 2], [3, 4], [5, 6]);

  const endOnly = boundaryEdit({ lines: list, line: 2, edge: "end", time: 4.5, duration: 10 });
  assert.deepEqual(endOnly.changed, [{ index: 2, start: 3, end: 4.5 }]);
  assert.equal(endOnly.lines[0].end, 2, "the previous line is untouched");
  assert.equal(endOnly.lines[2].start, 5, "the next line is untouched");

  const startOnly = boundaryEdit({ lines: list, line: 2, edge: "start", time: 2.5, duration: 10 });
  assert.deepEqual(startOnly.changed, [{ index: 2, start: 2.5, end: 4 }]);

  // Never past the neighbour: a line cannot overlap the next cue.
  const clampedByNeighbour = boundaryEdit({ lines: list, line: 2, edge: "end", time: 9, duration: 10 });
  assert.equal(clampedByNeighbour.changed[0].end, 5, "the end stops at the next line's start");
  assert.equal(clampedByNeighbour.clamped, true);

  // Never past the song duration (the last line has no neighbour to stop it).
  const clampedByDuration = boundaryEdit({ lines: list, line: 3, edge: "end", time: 30, duration: 10 });
  assert.equal(clampedByDuration.changed[0].end, 10);
  assert.equal(clampedByDuration.clamped, true);

  // Positive minimum duration from both directions.
  const minEnd = boundaryEdit({ lines: list, line: 2, edge: "end", time: 3.0001, duration: 10 });
  assert.equal(minEnd.changed[0].end, 3.05, "the end cannot reach its own start");
  const minStart = boundaryEdit({ lines: list, line: 2, edge: "start", time: 4.4, duration: 10 });
  assert.equal(minStart.changed[0].start, 3.95);
  // No room at all (an abutting pair whose second line is already at its minimum) leaves the lines alone.
  const tight = boundaryEdit({ lines: lines([1.97, 2], [2, 2.03]), line: 1, edge: "end", time: 3.5, duration: 10 });
  assert.deepEqual(tight.changed, []);
  assert.equal(tight.clamped, true);

  // Bad input changes nothing.
  assert.equal(boundaryEdit({ lines: list, line: 9, edge: "end", time: 1, duration: 10 }).ok, false);
  assert.equal(boundaryEdit({ lines: list, line: 1, edge: "end", time: "later", duration: 10 }).ok, false);
});

test("abutting boundaries move together only while the line grows; shrinking leaves a gap", () => {
  // Growth forward: A.end later than the saved end carries B.start to the new time.
  const abutting = lines([1, 2], [2, 3], [5, 6]);
  const sharedEnd = boundaryEdit({ lines: abutting, line: 1, edge: "end", time: 2.5, duration: 10 });
  assert.equal(sharedEnd.shared, true);
  assert.deepEqual(sharedEnd.changed, [
    { index: 1, start: 1, end: 2.5 },
    { index: 2, start: 2.5, end: 3 },
  ]);
  assert.equal(sharedEnd.lines[2].start, 5, "the third line does not cascade");
  assert.equal(sharedEnd.lines[2].end, 6);

  // Growth backward: A.start earlier than the saved start carries B.end to the new time.
  const sharedStart = boundaryEdit({ lines: abutting, line: 2, edge: "start", time: 1.75, duration: 10 });
  assert.equal(sharedStart.shared, true);
  assert.deepEqual(sharedStart.changed, [
    { index: 2, start: 1.75, end: 3 },
    { index: 1, start: 1, end: 1.75 },
  ]);

  // Shrink forward: A.end earlier than the saved end leaves B.start exactly where it was.
  const shrunkEnd = boundaryEdit({ lines: abutting, line: 1, edge: "end", time: 1.5, duration: 10 });
  assert.equal(shrunkEnd.shared, false);
  assert.deepEqual(shrunkEnd.changed, [{ index: 1, start: 1, end: 1.5 }]);
  assert.equal(shrunkEnd.lines[1].start, 2, "the gap opens in front of the untouched neighbour");
  assert.equal(shrunkEnd.lines[1].end, 3);
  assert.equal(shrunkEnd.lines[0].end, 1.5);

  // Shrink backward: A.start later than the saved start leaves B.end exactly where it was.
  const shrunkStart = boundaryEdit({ lines: abutting, line: 2, edge: "start", time: 2.4, duration: 10 });
  assert.equal(shrunkStart.shared, false);
  assert.deepEqual(shrunkStart.changed, [{ index: 2, start: 2.4, end: 3 }]);
  assert.equal(shrunkStart.lines[0].end, 2, "the previous line keeps its end");
  assert.equal(shrunkStart.lines[0].start, 1);

  // Within 1 ms still counts; 2 ms apart does not.
  const withinTolerance = boundaryEdit({ lines: lines([1, 2], [2.001, 3]), line: 1, edge: "end", time: 2.4, duration: 10 });
  assert.equal(withinTolerance.shared, true);
  assert.equal(withinTolerance.changed.length, 2);
  const separate = boundaryEdit({ lines: lines([1, 2], [2.5, 3]), line: 1, edge: "end", time: 2.4, duration: 10 });
  assert.equal(separate.shared, false);
  assert.deepEqual(separate.changed, [{ index: 1, start: 1, end: 2.4 }]);
  assert.equal(separate.lines[1].start, 2.5, "the neighbour stays exactly where it was");
  // A gap smaller than the drop still stops the edge at the neighbour instead of overlapping it.
  const gap = boundaryEdit({ lines: lines([1, 2], [2.002, 3]), line: 1, edge: "end", time: 2.4, duration: 10 });
  assert.deepEqual(gap.changed, [{ index: 1, start: 1, end: 2.002 }]);
  assert.equal(gap.clamped, true);

  // A shared boundary still respects both lines' minimum duration.
  const sharedClamped = boundaryEdit({ lines: lines([1, 2], [2, 2.04]), line: 1, edge: "end", time: 2.3, duration: 10 });
  assert.deepEqual(sharedClamped.changed, [], "no room for the second line: the shared boundary does not move backwards");
  assert.equal(sharedClamped.clamped, true);
});

test("repeated movement is decided by the gesture's captured lines, so only growth is shared", () => {
  // Origin is non-abutting: growing onto the neighbour never becomes a shared edit of line 2.
  const separate = lines([1, 2], [2.5, 3]);
  const reached = boundaryEdit({ lines: separate, line: 1, edge: "end", time: 2.5, duration: 10 });
  assert.equal(reached.shared, false);
  assert.deepEqual(reached.changed, [{ index: 1, start: 1, end: 2.5 }]);
  const again = boundaryEdit({ lines: separate, line: 1, edge: "end", time: 2.5, duration: 10 });
  assert.equal(again.shared, false);
  assert.deepEqual(again.changed, [{ index: 1, start: 1, end: 2.5 }]);
  assert.equal(again.lines[1].start, 2.5, "the neighbour never follows a non-abutting gesture");
  const back = boundaryEdit({ lines: separate, line: 1, edge: "end", time: 2.2, duration: 10 });
  assert.equal(back.shared, false);
  assert.deepEqual(back.changed, [{ index: 1, start: 1, end: 2.2 }]);
  assert.equal(back.lines[1].start, 2.5, "the neighbour stays at its saved start after the shrink");

  // Origin is abutting: every move is measured from those captured lines, so shrink-then-grow in the
  // same gesture leaves the neighbour at its saved start until the drag really grows past it.
  const abutting = lines([1, 2], [2, 3]);
  const shrinkFirst = boundaryEdit({ lines: abutting, line: 1, edge: "end", time: 1.5, duration: 10 });
  assert.equal(shrinkFirst.lines[1].start, 2);
  const growAfter = boundaryEdit({ lines: abutting, line: 1, edge: "end", time: 2.5, duration: 10 });
  assert.equal(growAfter.shared, true);
  assert.equal(growAfter.lines[0].end, 2.5);
  assert.equal(growAfter.lines[1].start, 2.5, "growth carries the neighbour from its saved start");
  // A move back to the saved end is not growth: the pair stays exactly as saved.
  const released = boundaryEdit({ lines: abutting, line: 1, edge: "end", time: 2, duration: 10 });
  assert.equal(released.shared, false);
  assert.equal(released.lines[0].end, 2);
  assert.equal(released.lines[1].start, 2);
  // Mirror on the start edge: shrink later, then grow earlier across the saved start.
  const startShrink = boundaryEdit({ lines: abutting, line: 2, edge: "start", time: 2.4, duration: 10 });
  assert.equal(startShrink.shared, false);
  assert.equal(startShrink.lines[0].end, 2);
  const startGrow = boundaryEdit({ lines: abutting, line: 2, edge: "start", time: 1.5, duration: 10 });
  assert.equal(startGrow.shared, true);
  assert.equal(startGrow.lines[0].end, 1.5);
  assert.equal(startGrow.lines[1].start, 1.5);
});

test("changed-line diff names only the lines the edit touched", () => {
  const baseline = lines([1, 2], [3, 4], [5, 6]);
  const draft = [
    { index: 1, start: 1, end: 2, text: "line 1" },
    { index: 2, start: 3.5, end: 4, text: "line 2" },
    { index: 3, start: 5, end: 6, text: "rewritten line 3" },
  ];
  const changed = plain(run(`timingVisualChangedLines(${JSON.stringify(baseline)}, ${JSON.stringify(draft)})`));
  assert.deepEqual(changed, [
    { index: 2, fields: ["start"] },
    { index: 3, fields: ["text"] },
  ]);
  // Values inside the 1 ms tolerance are not edits.
  const unchanged = plain(run(`timingVisualChangedLines(
    ${JSON.stringify([{ index: 1, start: 1, end: 2, text: "a" }])},
    ${JSON.stringify([{ index: 1, start: 1.0005, end: 2, text: " a " }])}
  )`));
  assert.deepEqual(unchanged, []);
});

test("selection navigation steps, clamps and recovers from a stale selection", () => {
  const step = (args) => run(`timingVisualSelectionStep(${JSON.stringify(args)})`);
  assert.equal(step({ selected: 2, lineCount: 5, direction: "next" }), 3);
  assert.equal(step({ selected: 5, lineCount: 5, direction: "next" }), 5);
  assert.equal(step({ selected: 1, lineCount: 5, direction: "prev" }), 1);
  assert.equal(step({ selected: 3, lineCount: 5, direction: "first" }), 1);
  assert.equal(step({ selected: 3, lineCount: 5, direction: "last" }), 5);
  // A regeneration that returned fewer cues must not leave navigation pointing outside the list.
  assert.equal(step({ selected: 9, lineCount: 4, direction: "next" }), 1);
  assert.equal(step({ selected: 9, lineCount: 4, direction: "prev" }), 4);
  assert.equal(step({ selected: 2, lineCount: 0, direction: "next" }), 0);
  assert.equal(step({ lineCount: 3, direction: "next" }), 1, "no selection starts at the first line");
});

test("stem audio and peaks requests carry the identifier and hash, never a path", () => {
  const url = run(`timingVisualStemAudioUrl(${JSON.stringify({ projectFolder: "C:/project", stemId: "lead", sourceHash: "abc123" })})`);
  assert.equal(url, "/vrgdg/music_builder/timing_stems/stem_audio?project_folder=C%3A%2Fproject&stem_id=lead&source_hash=abc123");
  assert.throws(() => run(`timingVisualStemAudioUrl({ projectFolder: "C:/p", stemId: "lead" })`), /source hash/);
  assert.throws(() => run(`timingVisualStemAudioUrl({ stemId: "lead", sourceHash: "a" })`), /project folder/);

  const body = call("timingVisualStemPeaksRequest", { projectFolder: "C:/project", stemId: "lead", sourceHash: "abc123", maxPoints: 5000 });
  assert.deepEqual(body, { project_folder: "C:/project", stem_id: "lead", source_hash: "abc123", max_points: 5000 });
  // Point count is bounded so a huge canvas cannot ask the server for a full decode at any resolution.
  assert.equal(call("timingVisualStemPeaksRequest", { projectFolder: "p", stemId: "s", sourceHash: "h", maxPoints: 999999 }).max_points, 20000);
  assert.equal(call("timingVisualStemPeaksRequest", { projectFolder: "p", stemId: "s", sourceHash: "h", maxPoints: 1 }).max_points, 100);
  assert.throws(() => call("timingVisualStemPeaksRequest", { projectFolder: "p", stemId: "s", sourceHash: "" }), /source hash/);
});

test("the playhead clock shows full-song time at millisecond precision", () => {
  const format = (value) => run(`timingVisualFormatTime(${JSON.stringify(value)})`);
  assert.equal(format(0), "0:00.000");
  assert.equal(format(65.4321), "1:05.432");
  assert.equal(format(3725.5), "1:02:05.500");
  assert.equal(format(-4), "0:00.000");
});
