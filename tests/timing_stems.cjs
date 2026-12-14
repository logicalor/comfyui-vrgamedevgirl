const assert = require("node:assert/strict");
const vm = require("node:vm");
const { test } = require("node:test");
const { functionSource, readBuilderModule } = require("./builder_source.cjs");

// Load the module as plain script text (imports and exports are stripped by readBuilderModule) and
// evaluate it in an empty context. Everything that needs a DOM lives inside functions.
const context = vm.createContext({ console });
vm.runInContext(readBuilderModule("timing_stems.mjs"), context);
const run = (code) => vm.runInContext(code, context);
const applyBoundary = vm.runInContext("applyTimingWithSaveBoundary", context);
const plain = (value) => JSON.parse(JSON.stringify(value));

// The audio-review helpers are loaded separately so a rebind can be followed by a Cancel restore.
const audioContext = vm.createContext({ console, structuredClone });
vm.runInContext(readBuilderModule("timing_audio_review.mjs"), audioContext);

// selectedSegmentVideoPath is where the export, stitch and Render All decisions meet. Load it alone.
const mediaContext = vm.createContext({});
const mediaSource = readBuilderModule("selection_preview.mjs");
mediaContext.normalizeSegmentVideoHistory = (segment) => segment.video_history || [];
vm.runInContext(functionSource(mediaSource, "isLikelyVideoPath"), mediaContext);
vm.runInContext(functionSource(mediaSource, "selectedSegmentVideoPath"), mediaContext);
vm.runInContext(functionSource(mediaSource, "hasUsableMiniMaxDraft"), mediaContext);

// Explicit video restore lives in timeline_state and must clear the realign invalidation flag.
const restoreContext = vm.createContext({ Date: { now: () => 1234 } });
restoreContext.normalizeSegmentVideoHistory = (segment) => {
  segment.video_history = segment.video_history || [];
  segment.video_thumbnail_history = segment.video_thumbnail_history || [];
  segment.video_history_index = Math.max(0, segment.video_history.length - 1);
  return segment.video_history;
};
restoreContext.refreshEditorThumbnailUrl = () => {};
restoreContext.mediaPathKey = (value) => String(value || "").replace(/\\/g, "/").toLowerCase();
const stateSource = readBuilderModule("timeline_state.mjs");
vm.runInContext(functionSource(stateSource, "activateSegmentVideoPath"), restoreContext);
vm.runInContext(functionSource(stateSource, "applyRestoredSegmentVideo"), restoreContext);

const stems = [
  { id: "lead", label: "Lead vocal", role: "lead_vocal", timing: { cue_count: 2, srt_exists: true }, review_status: "needs_review" },
  { id: "backing", label: "Backing vocal", role: "backing_vocal", timing: { cue_count: 2, srt_exists: true }, review_status: "approved" },
  { id: "drums", label: "Drums", role: "other", timing: null, review_status: "no_timing" },
];

test("upload metadata: label and role are normalized and the request names the source", () => {
  const fromPath = run(`timingStemUploadPayload({ label: "  Lead Vocal  ", role: "Lead-Vocal", sourcePath: "C:/song/vocals.wav" })`);
  assert.deepEqual(JSON.parse(JSON.stringify(fromPath)), {
    label: "Lead Vocal", role: "lead_vocal", source_path: "C:/song/vocals.wav", replace: false,
  });
  const fromFile = run(`timingStemUploadPayload({ label: "Backing", role: "backing vocal", fileName: "backing.flac", dataUrl: "data:audio/flac;base64,AAAA" })`);
  assert.equal(fromFile.role, "backing_vocal");
  assert.equal(fromFile.audio_name, "backing.flac");
  assert.equal(fromFile.audio_data, "data:audio/flac;base64,AAAA");
  assert.throws(() => run(`timingStemUploadPayload({ label: "", sourcePath: "x.wav" })`), /label/);
  assert.throws(() => run(`timingStemUploadPayload({ label: "Lead", role: "drums", sourcePath: "x.wav" })`), /role/);
  assert.throws(() => run(`timingStemUploadPayload({ label: "Lead" })`), /audio file/);
});

test("SRT parsing and validation: finite, increasing, non-overlapping cues", () => {
  const text = "1\n00:00:00,500 --> 00:00:02,000\nfirst line\n\n2\n00:00:02,000 --> 00:00:03,800\nsecond line\n";
  const cues = run(`parseTimingSrtCues(${JSON.stringify(text)})`);
  assert.deepEqual(Array.from(cues, (cue) => [cue.start, cue.end, cue.text]), [[0.5, 2, "first line"], [2, 3.8, "second line"]]);
  assert.equal(run(`validateTimingCues(${JSON.stringify(cues)}, 4).ok`), true);

  const overlapping = run(`parseTimingSrtCues(${JSON.stringify("1\n00:00:02,000 --> 00:00:04,000\na\n\n2\n00:00:01,000 --> 00:00:03,000\nb\n")})`);
  const overlapCheck = run(`validateTimingCues(${JSON.stringify(overlapping)})`);
  assert.equal(overlapCheck.ok, false);
  assert.match(overlapCheck.problems.join(" "), /overlaps/);

  const reversed = run(`validateTimingCues([{ start: 2, end: 1 }])`);
  assert.equal(reversed.ok, false);
  const nonFinite = run(`validateTimingCues([{ start: 0, end: "x" }])`);
  assert.equal(nonFinite.ok, false);
  assert.match(nonFinite.problems.join(" "), /non-numeric/);
  const late = run(`validateTimingCues([{ start: 0, end: 5 }], 4)`);
  assert.equal(late.ok, true);
  assert.match(late.warnings.join(" "), /after the stem audio/);
});

test("whisper model selection is saved in generation metadata", () => {
  const result = run(`timingStemSaveResultPayload({ stemId: "lead", payload: { segments: [] }, expectedSourceHash: "abc", modelName: "small" })`);
  assert.equal(result.model_name, "small");
  const fallback = run(`timingStemSaveResultPayload({ stemId: "lead", payload: { segments: [] }, expectedSourceHash: "abc" })`);
  assert.equal(fallback.model_name, "large-v3");
  assert.deepEqual(JSON.parse(JSON.stringify(run("TIMING_STEM_MODEL_OPTIONS"))), ["large-v3", "large-v2", "medium", "small", "base", "tiny"]);
});

test("multiple-stem source choice: only overrides that differ from the default are kept", () => {
  const overrides = run(`resolveLineSourceOverrides(${JSON.stringify(stems)}, "lead", { 0: "lead", 1: "backing" }, 2)`);
  assert.deepEqual(JSON.parse(JSON.stringify(overrides)), { 1: "backing" });
  assert.throws(() => run(`resolveLineSourceOverrides(${JSON.stringify(stems)}, "", {}, 2)`), /Choose the timing stem/);
  assert.throws(() => run(`resolveLineSourceOverrides(${JSON.stringify(stems)}, "lead", { 2: "backing" }, 2)`), /outside/);
  const shortStem = [{ ...stems[0] }, { id: "short", label: "Short", timing: { cue_count: 1, srt_exists: true } }];
  assert.throws(
    () => run(`resolveLineSourceOverrides(${JSON.stringify(shortStem)}, "lead", { 1: "short" }, 2)`),
    /same reference lyrics/,
  );
});

test("estimated vs approved state is always labelled estimated", () => {
  const badges = run(`(${JSON.stringify(stems)}).map((stem) => timingStemBadge(stem))`);
  assert.deepEqual(Array.from(badges, (badge) => badge.tone), ["review", "approved", "none"]);
  assert.ok(Array.from(badges).every((badge) => badge.estimated === true));
  assert.match(badges[1].text, /Estimated|estimated/);
  const errorBadge = run(`timingStemBadge({ review_status: "error" })`);
  assert.equal(errorBadge.tone, "error");
});

test("apply behavior: create normalizes scenes and realign keeps existing scene content", () => {
  const createResult = {
    applied: true, mode: "create", timing_frozen: true, srt_path: "C:/p/builder_segments.srt",
    segments: [{ start: 0.5, end: 2, label: "line one" }],
  };
  const applied = run(`buildAppliedState(${JSON.stringify(createResult)}, {
    normalizeSegments: (segments) => segments.map((segment) => ({ ...segment, normalized: true })),
    ensureRuntimeFields: (segment) => segment,
  })`);
  assert.equal(applied.timingFrozen, true);
  assert.equal(applied.srtMode, true);
  assert.equal(applied.srtPath, "C:/p/builder_segments.srt");
  assert.equal(applied.segments[0].normalized, true);

  const realignResult = {
    applied: true, mode: "realign", timing_frozen: true,
    segments: [{ id: "a", start: 0.5, end: 2, t2i_prompt: "castle", ref_image_path: "/a.png", lyric_text: "one" }],
  };
  const realigned = run(`buildAppliedState(${JSON.stringify(realignResult)}, {
    normalizeSegments: () => { throw new Error("realign must not re-normalize imported SRT scenes"); },
    ensureRuntimeFields: (segment) => ({ ...segment, runtime: true }),
  })`);
  assert.equal(realigned.segments[0].id, "a");
  assert.equal(realigned.segments[0].t2i_prompt, "castle");
  assert.equal(realigned.segments[0].ref_image_path, "/a.png");
  assert.equal(realigned.segments[0].runtime, true);

  assert.throws(() => run(`buildAppliedState({ applied: false, segments: [] })`), /did not return timing scenes/);
  assert.throws(() => run(`buildAppliedState({ applied: true, mode: "create", segments: [] })`), /no scenes/);
});

test("no-stem compatibility: sessions and panels stay empty without deciding anything", () => {
  const empty = run(`timingStemsSessionSnapshot({ stems: [], approval: null })`);
  assert.deepEqual(Array.from(empty.stems), []);
  assert.equal(empty.approval, null);
  const snapshot = run(`timingStemsSessionSnapshot({
    stems: [{ id: "lead", label: "Lead", role: "lead_vocal", source_hash: "abc", review_status: "approved",
      timing: { srt_text: "1\\n...", cue_count: 2, conflicts: [] } }],
    approval: { status: "approved", default_stem_id: "lead", line_sources: {}, cue_count: 2, srt_path: "x.srt", conflicts: [] },
  })`);
  assert.equal(snapshot.stems[0].timing.srt_text, undefined);
  assert.equal(snapshot.approval.status, "approved");
  assert.equal(run(`timingStemsWithTiming([]).length`), 0);
  assert.equal(run(`timingStemsWithTiming(${JSON.stringify(stems)}).length`), 2);
  assert.equal(run(`timingCueCount(${JSON.stringify(stems[0])})`), 2);
});


test("approval is limited to stems whose timing belongs to their current audio", () => {
  const candidates = [
    { id: "current", label: "Current", source_hash: "aaa", timing: { cue_count: 2, srt_exists: true, source_hash: "aaa" } },
    { id: "stale", label: "Stale", source_hash: "bbb", timing: { cue_count: 2, srt_exists: true, source_hash: "bbb", stale: true } },
    { id: "mismatch", label: "Mismatch", source_hash: "ccc", timing: { cue_count: 2, srt_exists: true, source_hash: "ddd" } },
    { id: "none", label: "None", timing: null },
  ];
  assert.deepEqual(Array.from(run(`timingStemsApprovable(${JSON.stringify(candidates)})`), (stem) => stem.id), ["current"]);
  assert.equal(run(`timingStemNeedsRegeneration(${JSON.stringify(candidates[1])})`), true);
  assert.equal(run(`timingStemNeedsRegeneration(${JSON.stringify(candidates[2])})`), true);
  assert.equal(run(`timingStemNeedsRegeneration(${JSON.stringify(candidates[0])})`), false);
  assert.match(run(`timingStemBadge(${JSON.stringify(candidates[1])}).text`), /Generate timing again/);
  assert.throws(
    () => run(`resolveLineSourceOverrides(${JSON.stringify(candidates)}, "current", { 1: "stale" }, 2)`),
    /not found/,
  );
});

test("realign keeps overlays, create clears them, and the preview says so", () => {
  const overlays = [{ id: "o1" }, { id: "o2" }];
  assert.deepEqual(Array.from(run(`timingStemsNextOverlays({ mode: "realign" }, ${JSON.stringify(overlays)})`), (item) => item.id), ["o1", "o2"]);
  assert.deepEqual(Array.from(run(`timingStemsNextOverlays({ mode: "create" }, ${JSON.stringify(overlays)})`)), []);

  const realignNotice = Array.from(run(`timingStemsApplyNotice(${JSON.stringify({
    mode: "realign", cue_count: 2, changes: [{ id: "a" }, { id: "b" }], overlay_count: 2,
    invalidated_video_count: 1, custom_audio_note: "Custom scene audio keeps its own length; only its timeline start moves.",
  })})`));
  assert.ok(realignNotice.some((line) => /Overlay clips stay in place/.test(line)));
  assert.ok(realignNotice.some((line) => /marked for rerender/.test(line)));
  assert.ok(realignNotice.some((line) => /keeps its own length/.test(line)));

  const createNotice = Array.from(run(`timingStemsApplyNotice(${JSON.stringify({
    mode: "create", cue_count: 2, overlay_count: 2, would_replace_existing_scenes: false,
  })})`));
  assert.ok(createNotice.some((line) => /Clears 2 overlay clip/.test(line)));
  assert.ok(createNotice.some((line) => /main audio is never replaced/.test(line)));
});

test("apply state carries invalidation, overlay and accurate scene count metadata", () => {
  const result = {
    applied: true, mode: "realign", timing_frozen: true, scene_count: 2,
    segments: [{ id: "a", start: 0.5, end: 2, video_status: "none", video_timing_invalidated: true }],
    invalidated_video_scene_ids: ["a"],
  };
  const applied = run(`buildAppliedState(${JSON.stringify(result)}, { normalizeSegments: (s) => s, ensureRuntimeFields: (s) => s })`);
  assert.equal(applied.sceneCount, 2);
  assert.equal(applied.overlaysCleared, false);
  assert.deepEqual(Array.from(applied.invalidatedVideoIds), ["a"]);
  assert.equal(applied.segments[0].video_status, "none");
  assert.equal(applied.segments[0].video_timing_invalidated, true);
});

test("an invalidated scene video is not selected for export or stitching", () => {
  const scene = { video_path: "/p/a.mp4", video_history: ["/p/a.mp4"], video_history_index: 0 };
  assert.equal(mediaContext.selectedSegmentVideoPath(scene), "/p/a.mp4");
  scene.video_timing_invalidated = true;
  assert.equal(mediaContext.selectedSegmentVideoPath(scene), "");
  delete scene.video_timing_invalidated;
  assert.equal(mediaContext.selectedSegmentVideoPath(scene), "/p/a.mp4");
});


test("a stale pass-1 draft cannot be finalized after realign", () => {
  const scene = { video_timing_invalidated: true, minimax_h3_draft: { id: "draft-1", video_path: "/p/a.mp4" } };
  assert.equal(mediaContext.hasUsableMiniMaxDraft(scene), false);
  scene.video_timing_invalidated = false;
  assert.equal(mediaContext.hasUsableMiniMaxDraft(scene), true);
  scene.minimax_h3_draft = null;
  assert.equal(mediaContext.hasUsableMiniMaxDraft(scene), false);
});

test("an explicit video restore clears the realign invalidation flag", () => {
  const scene = {
    video_timing_invalidated: true, video_status: "none", video_path: "/p/old.mp4",
    video_history: ["/p/old.mp4"], preview_mode: "image",
  };
  const restored = restoreContext.applyRestoredSegmentVideo(scene, {
    video_path: "/p/restored.mp4", thumbnail_path: "/p/restored.png", video_folder: "/p",
  });
  assert.equal(restored.video_timing_invalidated, false);
  assert.equal(restored.video_status, "done");
  assert.equal(restored.preview_mode, "video");
  assert.equal(restored.video_path, "/p/restored.mp4");
  assert.equal(restored.video_cache_bust, 1234);
});

test("the generation save request carries the source hash captured before generation", () => {
  const request = run(`timingStemSaveResultPayload({
    stemId: "lead", payload: { segments: [] }, referenceLyrics: "one two",
    expectedSourceHash: "abc123", settings: { segment_mode: "exact_reference_lines", language: "english" },
    durationSeconds: 12.5,
  })`);
  assert.equal(request.stem_id, "lead");
  assert.equal(request.expected_source_hash, "abc123");
  assert.equal(request.reference_lyrics, "one two");
  assert.equal(request.duration_seconds, 12.5);
  assert.equal(request.segment_mode, "exact_reference_lines");
});

test("the preview notice discloses invalidated MiniMax drafts", () => {
  const lines = Array.from(run(`timingStemsApplyNotice(${JSON.stringify({
    mode: "realign", cue_count: 2, changes: [{ id: "a" }, { id: "b" }], invalidated_draft_count: 1,
  })})`));
  assert.ok(lines.some((line) => /pass-1 draft/.test(line)));
});

function saveBoundaryHarness(overrides = {}) {
  const events = [];
  const options = {
    expectedSceneCount: 2,
    applyState: async () => { events.push("apply"); return { sceneCount: 2 }; },
    restoreState: async () => { events.push("restore"); },
    saveSession: async () => { events.push("save"); return { ok: true, revision: 4 }; },
    commitSrt: async () => { events.push("commit"); return { ok: true, scene_count: 2, srt_path: "project/builder_segments.srt" }; },
    rollbackSession: async () => { events.push("rollback"); return ""; },
    onCommitted: async () => { events.push("committed"); },
    runDerived: async () => { events.push("derived"); },
    invalidateLatents: async () => { events.push("latents"); },
    ...overrides,
  };
  return { events, options };
}

test("apply order is state, session, SRT, derived notes, then latents", async () => {
  const { events, options } = saveBoundaryHarness();
  const result = await applyBoundary(options);
  assert.equal(result.scene_count, 2);
  assert.deepEqual(events, ["apply", "save", "commit", "committed", "derived", "latents"]);
});

test("a stale session save restores the snapshot and never writes the SRT", async () => {
  const { events, options } = saveBoundaryHarness({ saveSession: async () => { events.push("save"); return { stale: true }; } });
  await assert.rejects(applyBoundary(options), /modified elsewhere/);
  assert.deepEqual(events, ["apply", "save", "restore"]);
});

test("a failed session save restores the snapshot and never writes the SRT", async () => {
  const { events, options } = saveBoundaryHarness({ saveSession: async () => { events.push("save"); throw new Error("network down"); } });
  await assert.rejects(applyBoundary(options), /session could not be saved.*network down/);
  assert.deepEqual(events, ["apply", "save", "restore"]);
});

test("a failed SRT write restores the snapshot and rolls the session back", async () => {
  const { events, options } = saveBoundaryHarness({ commitSrt: async () => { events.push("commit"); throw new Error("disk full"); } });
  await assert.rejects(applyBoundary(options), /SRT could not be written.*disk full/);
  assert.deepEqual(events, ["apply", "save", "commit", "restore", "rollback"]);
});

test("an SRT scene-count mismatch restores and never runs derived work", async () => {
  const { events, options } = saveBoundaryHarness({ commitSrt: async () => { events.push("commit"); return { ok: true, scene_count: 1 }; } });
  await assert.rejects(applyBoundary(options), /did not match the applied timeline/);
  assert.deepEqual(events, ["apply", "save", "commit", "restore", "rollback"]);
});

test("derived-note failure is reported after the committed session/SRT and skips latents", async () => {
  const { events, options } = saveBoundaryHarness({ runDerived: async () => { events.push("derived"); throw new Error("notes failed"); } });
  await assert.rejects(applyBoundary(options), /derived notes could not be updated.*notes failed/);
  assert.deepEqual(events, ["apply", "save", "commit", "committed", "derived"]);
});

test("gap adjustment is off by default, normalized, and recorded with the generation", () => {
  const off = run(`timingStemGapSettings()`);
  assert.equal(off.adjust_gaps, false);
  assert.equal(off.duration_threshold, 0.75);
  assert.equal(off.one_section, false);
  const on = run(`timingStemGapSettings({ adjustGaps: true, durationThreshold: 0.32, oneSection: true })`);
  assert.equal(on.adjust_gaps, true);
  assert.equal(on.duration_threshold, 0.32);
  assert.equal(on.one_section, true);
  assert.equal(run(`timingStemGapSettings({ durationThreshold: 5 }).duration_threshold`), 1);
  assert.equal(run(`timingStemGapSettings({ durationThreshold: -1 }).duration_threshold`), 0);
  assert.equal(run(`timingStemGapSettings({ durationThreshold: "x" }).duration_threshold`), 0.75);
  const request = run(`timingStemSaveResultPayload({
    stemId: "lead", payload: { segments: [] }, settings: { adjust_gaps: true, duration_threshold: 0.4, one_section: true },
  })`);
  assert.equal(request.settings.adjust_gaps, true);
  assert.equal(request.settings.duration_threshold, 0.4);
  assert.equal(request.settings.one_section, true);
  const defaults = run(`timingStemSaveResultPayload({ stemId: "lead", payload: { segments: [] } })`);
  assert.equal(defaults.settings.adjust_gaps, false);
  assert.equal(defaults.settings.duration_threshold, 0.75);
});

test("refinement line selection accepts ranges and rejects values outside the saved cues", () => {
  assert.deepEqual(Array.from(run(`parseRefineLines("2, 5-7, 2", 8)`)), [2, 5, 6, 7]);
  assert.deepEqual(Array.from(run(`parseRefineLines("3 1", 8)`)), [1, 3]);
  assert.throws(() => run(`parseRefineLines("", 8)`), /Choose one or more/);
  assert.throws(() => run(`parseRefineLines("0", 8)`), /start at 1/);
  assert.throws(() => run(`parseRefineLines("9", 8)`), /outside/);
  assert.throws(() => run(`parseRefineLines("abc", 8)`), /Invalid line number/);
  assert.throws(() => run(`parseRefineLines("5-2", 8)`), /Invalid line range/);
});

test("refinement padding defaults to 0.5 s and is clamped to 0.25-1.0 s", () => {
  assert.equal(run(`refinePaddingSeconds(undefined)`), 0.5);
  assert.equal(run(`refinePaddingSeconds(0.1)`), 0.25);
  assert.equal(run(`refinePaddingSeconds(2)`), 1);
  assert.equal(run(`refinePaddingSeconds(0.75)`), 0.75);
});

test("timing lines: every saved cue becomes one editable line carrying the revision it was read from", () => {
  const text = "1\n00:00:01,000 --> 00:00:02,000\nfirst line\n\n2\n00:00:03,500 --> 00:00:04,250\nsecond line\n";
  const draft = plain(run(`timingStemLineDraftFromSrt(${JSON.stringify(text)}, "srt-rev-1")`));
  assert.equal(draft.hash, "srt-rev-1");
  assert.equal(draft.dirty, false);
  assert.deepEqual(draft.lines.map((line) => line.index), [1, 2]);
  assert.deepEqual(draft.lines.map((line) => [line.start, line.end, line.text]), [[1, 2, "first line"], [3.5, 4.25, "second line"]]);
  assert.deepEqual(draft.lines.map((line) => [line.startText, line.endText]), [["1.000", "2.000"], ["3.500", "4.250"]]);

  const empty = plain(run(`timingStemLineDraftFromSrt("", "rev")`));
  assert.deepEqual(empty.lines, []);

  // A typed field that is not a number becomes NaN (a validation problem), never 0.
  assert.equal(run(`timingStemLineTimeValue("2.125")`), 2.125);
  assert.equal(Number.isNaN(run(`timingStemLineTimeValue("")`)), true);
  assert.equal(Number.isNaN(run(`timingStemLineTimeValue("abc")`)), true);
});

test("save_lines payload: complete, contiguous, rounded, and refused when a line is missing", () => {
  const lines = [
    { index: 1, source_index: 1, start: 1.0004, end: 2.0004, text: "  first line  " },
    { index: 2, source_index: 2, start: 3.5, end: 4.25, text: "second line" },
  ];
  const payload = plain(run(`timingStemSaveLinesPayload({ stemId: "lead", expectedSrtHash: "srt-rev-1", lines: ${JSON.stringify(lines)} })`));
  assert.deepEqual(payload, {
    stem_id: "lead",
    expected_srt_hash: "srt-rev-1",
    lines: [
      { index: 1, source_index: 1, start: 1, end: 2, text: "first line" },
      { index: 2, source_index: 2, start: 3.5, end: 4.25, text: "second line" },
    ],
  });

  // The list must be every saved line in 1..N order; gaps, duplicates and bad times are refused.
  assert.equal(plain(run(`timingStemLineDraftProblems(${JSON.stringify(lines)})`)).length, 0);
  assert.match(run(`timingStemLineDraftProblems([${JSON.stringify(lines[1])}]).join(" ")`), /Line 1 is missing its line number or is out of order/);
  assert.match(run(`timingStemLineDraftProblems([${JSON.stringify(lines[0])}, ${JSON.stringify({ ...lines[1], index: 3 })}]).join(" ")`), /Line 2 is missing its line number or is out of order/);
  assert.match(run(`timingStemLineDraftProblems([{ index: 1, source_index: 1, start: "x", end: 2, text: "a" }]).join(" ")`), /numeric start and end/);
  assert.match(run(`timingStemLineDraftProblems([{ index: 1, source_index: 1, start: 2, end: 1, text: "a" }]).join(" ")`), /must end after it starts/);
  assert.match(run(`timingStemLineDraftProblems([{ index: 1, source_index: 1, start: 1, end: 2, text: "   " }]).join(" ")`), /needs lyric text/);
  assert.match(run(`timingStemLineDraftProblems([]).join(" ")`), /no saved timing lines/);
  assert.throws(() => run(`timingStemSaveLinesPayload({ stemId: "lead", expectedSrtHash: "rev", lines: [] })`), /no saved timing lines/);
});

test("a new draft line carries a stable id, no source index, and renumbers saved lines by position", () => {
  const text = "1\n00:00:01,000 --> 00:00:02,000\nfirst line\n\n2\n00:00:03,500 --> 00:00:04,250\nsecond line\n";
  const draft = plain(run(`timingStemLineDraftFromSrt(${JSON.stringify(text)}, "rev")`));
  assert.deepEqual(draft.lines.map((line) => [line.index, line.sourceIndex, line.isNew, line.draftId]), [
    [1, 1, false, "saved-1"],
    [2, 2, false, "saved-2"],
  ]);

  const middle = plain(run(`timingStemInsertDraftLine(${JSON.stringify(draft.lines)}, { draftId: "new-1", start: 2.5, end: 3.0 })`));
  assert.deepEqual(middle.lines.map((line) => [line.index, line.sourceIndex, line.isNew]), [
    [1, 1, false],
    [2, null, true],
    [3, 2, false],
  ]);
  assert.equal(middle.lines[1].text, "", "a new line starts blank so Save SRT requires a lyric");
  assert.equal(middle.lines[1].startText, "2.500");
  assert.equal(middle.lines[1].endText, "3.000");

  const beginning = plain(run(`timingStemInsertDraftLine(${JSON.stringify(draft.lines)}, { draftId: "new-2", start: 0.1, end: 0.6 })`));
  assert.deepEqual(beginning.lines.map((line) => [line.index, line.sourceIndex, line.isNew]), [
    [1, null, true],
    [2, 1, false],
    [3, 2, false],
  ]);
  const end = plain(run(`timingStemInsertDraftLine(${JSON.stringify(draft.lines)}, { draftId: "new-3", start: 5, end: 5.5 })`));
  assert.deepEqual(end.lines.map((line) => [line.index, line.sourceIndex, line.isNew]), [
    [1, 1, false],
    [2, 2, false],
    [3, null, true],
  ]);

  // Blank text is refused before the request is sent, just like any other draft line.
  const blankProblems = run(`timingStemLineDraftProblems(${JSON.stringify(middle.lines)}).join(" ")`);
  assert.match(blankProblems, /Line 2 needs lyric text/);
  assert.throws(() => run(`timingStemSaveLinesPayload({ stemId: "lead", expectedSrtHash: "rev", lines: ${JSON.stringify(middle.lines)} })`), /Line 2 needs lyric text/);
});

test("Save SRT payload names each saved source index and sends null only for a new line", () => {
  const lines = [
    { index: 1, draftId: "saved-1", sourceIndex: 1, isNew: false, start: 1, end: 2, text: "first" },
    { index: 2, draftId: "new-1", sourceIndex: null, isNew: true, start: 2.5, end: 3, text: "inserted" },
    { index: 3, draftId: "saved-2", sourceIndex: 2, isNew: false, start: 3.5, end: 4, text: "second" },
  ];
  const payload = plain(run(`timingStemSaveLinesPayload({ stemId: "lead", expectedSrtHash: "rev", lines: ${JSON.stringify(lines)} })`));
  assert.deepEqual(payload.lines, [
    { index: 1, source_index: 1, start: 1, end: 2, text: "first" },
    { index: 2, source_index: null, start: 2.5, end: 3, text: "inserted" },
    { index: 3, source_index: 2, start: 3.5, end: 4, text: "second" },
  ], "the complete list is sent exactly once, in new timeline order");
  // Legacy same-count calls without the field still fall back to the position.
  const legacy = plain(run(`timingStemSaveLinesPayload({ stemId: "lead", expectedSrtHash: "rev", lines: [
    { index: 1, start: 1, end: 2, text: "first" },
    { index: 2, start: 3.5, end: 4, text: "second" },
  ] })`));
  assert.deepEqual(legacy.lines.map((line) => line.source_index), [1, 2]);
});

test("only a new draft line can be removed, and removal restores the saved numbering", () => {
  const base = [
    { index: 1, draftId: "saved-1", sourceIndex: 1, isNew: false, start: 1, end: 2, text: "first" },
    { index: 2, draftId: "saved-2", sourceIndex: 2, isNew: false, start: 3, end: 4, text: "second" },
  ];
  const inserted = plain(run(`timingStemInsertDraftLine(${JSON.stringify(base)}, { draftId: "new-1", start: 2.5, end: 2.9 })`));
  const removed = plain(run(`timingStemRemoveDraftLine(${JSON.stringify(inserted.lines)}, "new-1")`));
  assert.equal(removed.ok, true);
  assert.deepEqual(removed.lines.map((line) => [line.index, line.sourceIndex, line.isNew]), [[1, 1, false], [2, 2, false]]);
  assert.equal(removed.position, 1);

  const savedAttempt = plain(run(`timingStemRemoveDraftLine(${JSON.stringify(base)}, "saved-1")`));
  assert.equal(savedAttempt.ok, false);
  assert.match(savedAttempt.reason, /Saved cues are never deleted/);
  assert.equal(plain(run(`timingStemRemoveDraftLine(${JSON.stringify(base)}, "missing")`)).ok, false);
});

test("candidate entries and UI state follow their cue through client renumbering by draftId", () => {
  const base = [
    { index: 1, draftId: "saved-1", sourceIndex: 1, isNew: false, start: 1, end: 2, text: "first" },
    { index: 2, draftId: "saved-2", sourceIndex: 2, isNew: false, start: 3, end: 4, text: "second" },
    { index: 3, draftId: "saved-3", sourceIndex: 3, isNew: false, start: 5, end: 6, text: "third" },
  ];
  const inserted = plain(run(`timingStemInsertDraftLine(${JSON.stringify(base)}, { draftId: "new-1", start: 2.4, end: 2.8 })`));
  const mapping = plain(run(`timingStemDraftLineMap(${JSON.stringify(base)}, ${JSON.stringify(inserted.lines)})`));
  assert.deepEqual(mapping, { 1: 1, 2: 3, 3: 4 });

  const store = {
    lead: [
      {
        line: 2, ok: true, accepted: true,
        applied: { line: 2, mean_word_score: 0.9 },
        candidate: {
          line: 2, crop_token: "tok-2", crop_path: "/p/refine/line-0002-tok.wav",
          expected_cue: { index: 2, line: 2, start: 3, end: 4, text: "second" },
          payload: { line: 2, segments: [{ index: 1, line: 2, text: "second" }] },
        },
      },
      { line: 3, ok: false, error: "alignment failed", cue: { line: 3, start: 5, end: 6 } },
    ],
    backing: [{ line: 2, ok: true, candidate: { line: 2 } }],
  };
  const shifted = plain(run(`timingStemRemapCandidateStore(${JSON.stringify(store)}, "lead", ${JSON.stringify(mapping)})`));
  const accepted = shifted.lead.find((entry) => entry.accepted === true);
  assert.equal(accepted.line, 3);
  assert.equal(accepted.candidate.line, 3);
  assert.equal(accepted.candidate.expected_cue.line, 3);
  assert.equal(accepted.candidate.payload.line, 3);
  assert.equal(accepted.candidate.payload.segments[0].line, 3);
  assert.equal(accepted.applied.line, 3, "accepted nested line fields follow the cue");
  assert.equal(accepted.candidate.crop_token, "tok-2", "crop token is not renamed");
  assert.equal(accepted.candidate.crop_path, "/p/refine/line-0002-tok.wav", "crop path is not renamed");
  const failed = shifted.lead.find((entry) => entry.ok === false);
  assert.equal(failed.line, 4, "a failed alignment follows the same cue");
  assert.equal(failed.cue.line, 4);
  assert.equal(shifted.backing[0].line, 2, "another stem is untouched");

  // The UI selection/open state follows the same mapping.
  const ui = plain(run(`(() => {
    let candidateUi = timingStemCandidateUiSync(timingStemCandidateUiState(), "lead", [
      { line: 2, ok: true, candidate: { crop_token: "tok-2" } },
    ]);
    candidateUi = timingStemCandidateUiOpen(candidateUi, "lead", 2);
    candidateUi = timingStemCandidateUiSetLog(candidateUi, "lead", 2, true);
    const lineUi = timingStemLineUiOpen(timingStemLineUiState(), "lead", 3);
    return {
      candidateUi: timingStemRemapCandidateUi(candidateUi, "lead", ${JSON.stringify(mapping)}),
      lineUi: timingStemRemapLineUi(lineUi, "lead", ${JSON.stringify(mapping)}),
      selection: [...timingStemRemapLineNumbers(new Set([2, 3]), ${JSON.stringify(mapping)})],
    };
  })()`));
  assert.equal(Number(ui.candidateUi.stems.lead.openLine), 3);
  assert.equal(run(`timingStemCandidateUiLogOpen(${JSON.stringify(ui.candidateUi)}, "lead", 3)`), true, "the moved candidate keeps its open log");
  assert.equal(Number(ui.lineUi.stems.lead.openLine), 4);
  assert.deepEqual(Array.from(ui.selection), [3, 4]);

  // Removing the insertion maps everything back, so accepted history and pending candidates keep their
  // original saved cues.
  const backMapping = plain(run(`timingStemDraftLineMap(${JSON.stringify(inserted.lines)}, ${JSON.stringify(base)})`));
  const restored = plain(run(`timingStemRemapCandidateStore(${JSON.stringify(shifted)}, "lead", ${JSON.stringify(backMapping)})`));
  assert.deepEqual(restored.lead.map((entry) => entry.line), [2, 3]);
  assert.equal(restored.lead[0].candidate.payload.segments[0].line, 2);
  assert.equal(restored.lead[0].candidate.crop_token, "tok-2");
});

test("new draft cues say New and block candidate mutations until Save SRT", () => {
  const base = [
    { index: 1, draftId: "saved-1", sourceIndex: 1, isNew: false, start: 1, end: 2, text: "first" },
  ];
  const inserted = plain(run(`timingStemInsertDraftLine(${JSON.stringify(base)}, { draftId: "new-1", start: 2.5, end: 3 })`));
  const status = plain(run(`timingStemDraftLineStatus(${JSON.stringify(inserted.lines[1])}, null)`));
  assert.deepEqual(status, { status: "new", text: "New — not saved" });
  assert.deepEqual(plain(run(`timingStemDraftLineStatus(${JSON.stringify(base[0])}, null)`)), { status: "none", text: "Not refined" });
  assert.equal(run(`timingStemDraftHasNewLines(${JSON.stringify(inserted.lines)})`), true);
  assert.equal(run(`timingStemNewLineSaveReason(${JSON.stringify(inserted.lines)})`), "Save SRT or remove the new line first.");
  const saved = plain(run(`timingStemLineDraftFromSrt("1\\n00:00:01,000 --> 00:00:02,000\\nfirst\\n")`));
  assert.equal(run(`timingStemDraftHasNewLines(${JSON.stringify(saved.lines)})`), false);
  assert.equal(run(`timingStemNewLineSaveReason(${JSON.stringify(saved.lines)})`), "");
});

test("a candidate knows when its saved cue changed, so it is never re-bound to a different line", () => {
  const candidate = { expected_cue: { index: 1, start: 1, end: 2, text: "line 1 lyrics" } };
  const changed = (cue) => run(`timingStemCandidateCueChanged(${JSON.stringify(candidate)}, ${JSON.stringify(cue)})`);
  assert.equal(changed({ start: 1, end: 2, text: "line 1 lyrics" }), false);
  assert.equal(changed({ start: 1, end: 2, text: "  line 1 lyrics  " }), false, "surrounding whitespace is not a change");
  assert.equal(changed({ start: 1, end: 2, text: "rewritten line" }), true);
  assert.equal(changed({ start: 1.5, end: 2, text: "line 1 lyrics" }), true);
  assert.equal(changed({ start: 1, end: 2.5, text: "line 1 lyrics" }), true);
  assert.equal(Number.isNaN(changed({ start: "x", end: 2, text: "line 1 lyrics" })), false, "unusable saved times count as changed");
  assert.equal(changed({ start: "x", end: 2, text: "line 1 lyrics" }), true);
  assert.equal(run(`timingStemCandidateCueChanged({}, { start: 1, end: 2, text: "x" })`), false, "no expected cue means nothing to compare");
  assert.equal(run(`timingStemCandidateCueChanged(${JSON.stringify(candidate)}, null)`), true, "a missing saved line needs a new candidate");
});

test("the generation save request carries the SRT revision it started from, or the explicit no_timing token", () => {
  const withHash = run(`timingStemSaveResultPayload({ stemId: "lead", payload: { segments: [] }, expectedSrtHash: "srt-rev-1" })`);
  assert.equal(withHash.expected_srt_hash, "srt-rev-1");
  assert.equal(run(`TIMING_STEM_NO_TIMING_TOKEN`), "no_timing");
  const firstGeneration = run(`timingStemSaveResultPayload({ stemId: "lead", payload: { segments: [] }, expectedSrtHash: "no_timing" })`);
  assert.equal(firstGeneration.expected_srt_hash, "no_timing", "a stem with no timing sends the rejectable token");
  const omitted = run(`timingStemSaveResultPayload({ stemId: "lead", payload: { segments: [] } })`);
  assert.equal(Object.prototype.hasOwnProperty.call(omitted, "expected_srt_hash"), false, "callers that pass nothing still omit it");
});

test("line selection maps to ascending unique saved line numbers for one batch refinement", () => {
  assert.deepEqual(Array.from(run(`timingStemSelectedLineNumbers(new Set([3, 1, 3, 2]), 3)`)), [1, 2, 3]);
  assert.deepEqual(Array.from(run(`timingStemSelectedLineNumbers([2, 9, 0], 3)`)), [2], "out-of-range selections are dropped");
  assert.deepEqual(Array.from(run(`timingStemSelectedLineNumbers(undefined, 3)`)), []);
  assert.deepEqual(Array.from(run(`timingStemSelectedLineNumbers(new Set([1]), 0)`)), [1], "no line count means no upper bound");
});

test("a saved line reports its candidate state in plain terms and the export plan uses the saved SRT", () => {
  const statuses = plain(run(`[
    timingStemLineCandidateStatus(null),
    timingStemLineCandidateStatus({ ok: true, candidate: { auto_acceptable: true } }),
    timingStemLineCandidateStatus({ ok: true, held: true, candidate: { auto_acceptable: false } }),
    timingStemLineCandidateStatus({ ok: true, accepted: true, candidate: {} }),
    timingStemLineCandidateStatus({ ok: false, error: "boom" }),
  ]`));
  assert.deepEqual(statuses.map((entry) => entry.status), ["none", "pending", "held", "accepted", "failed"]);
  assert.deepEqual(statuses.map((entry) => entry.text), ["Not refined", "Pending", "Held for review", "Accepted", "Failed"]);

  const plan = plain(run(`timingSrtExportPlan({ id: "lead", label: "Lead Vocal", timing: { srt_text: "SAVED SRT\\n" } })`));
  assert.equal(plan.fileName, "lead-vocal-timing.srt");
  assert.equal(plan.text, "SAVED SRT\n");
  assert.equal(run(`timingStemSrtFileName({ id: "backing_2", label: "" })`), "backing-2-timing.srt");
  assert.equal(run(`timingStemSrtFileName({})`), "timing-timing.srt");
});

test("line accordion state keeps one line open per stem and drops a line that no longer exists", () => {
  const state = run(`timingStemLineUiState()`);
  const opened = run(`timingStemLineUiOpen(${JSON.stringify(state)}, "lead", 2)`);
  assert.equal(run(`timingStemLineUiIsOpen(${JSON.stringify(opened)}, "lead", 2)`), true);
  assert.equal(run(`timingStemLineUiIsOpen(${JSON.stringify(opened)}, "lead", 1)`), false);
  assert.equal(run(`timingStemLineUiIsOpen(${JSON.stringify(opened)}, "backing", 2)`), false, "state is per stem");
  const other = run(`timingStemLineUiOpen(${JSON.stringify(opened)}, "lead", 3)`);
  assert.equal(run(`timingStemLineUiIsOpen(${JSON.stringify(other)}, "lead", 3)`), true);
  assert.equal(run(`timingStemLineUiIsOpen(${JSON.stringify(other)}, "lead", 2)`), false);
  const closed = run(`timingStemLineUiClose(${JSON.stringify(other)}, "lead", 2)`);
  assert.equal(run(`timingStemLineUiIsOpen(${JSON.stringify(closed)}, "lead", 3)`), true, "closing a sibling keeps the open line");
  const synced = run(`timingStemLineUiSync(${JSON.stringify(other)}, "lead", 2)`);
  assert.equal(run(`timingStemLineUiIsOpen(${JSON.stringify(synced)}, "lead", 3)`), false, "a shorter saved SRT drops the open line");
});

test("refinement requests carry the crop, the exact line and the prepared source hash", () => {
  const prepare = run(`timingStemRefinePreparePayload({ stemId: "lead", line: 2, padding: 0.6, expectedSourceHash: "abc" })`);
  assert.deepEqual(JSON.parse(JSON.stringify(prepare)), {
    stem_id: "lead", line: 2, padding_seconds: 0.6, expected_source_hash: "abc",
  });
  const applied = run(`timingStemRefineApplyPayload({
    stemId: "lead", line: 2, cropPath: "/p/refine/line-0002-abc123.wav", cropToken: "abc123",
    cropSha256: "f".repeat(64), cropStart: 1.7, cropEnd: 4.3,
    referenceLyric: "second line", expectedSourceHash: "abc", expectedSrtHash: "def",
    expectedCue: { index: 2, start: 2.2, end: 3.8, text: "second line" }, payload: { segments: [] },
    modelName: "small", settings: { adjust_gaps: true, duration_threshold: 0.3, one_section: false }, durationSeconds: 2.6,
  })`);
  assert.equal(applied.stem_id, "lead");
  assert.equal(applied.crop_token, "abc123");
  assert.equal(applied.crop_sha256, "f".repeat(64));
  assert.equal(applied.crop_start, 1.7);
  assert.equal(applied.crop_end, 4.3);
  assert.equal(applied.reference_lyric, "second line");
  assert.equal(applied.expected_source_hash, "abc");
  assert.equal(applied.expected_srt_hash, "def");
  assert.deepEqual(JSON.parse(JSON.stringify(applied.expected_cue)), {
    index: 2, start: 2.2, end: 3.8, text: "second line",
  });
  assert.equal(applied.model_name, "small");
  assert.equal(applied.settings.adjust_gaps, true);
  assert.equal(applied.duration_seconds, 2.6);
});

test("the refinement notice reports old vs refined timing and stays estimated", () => {
  const lines = Array.from(run(`timingStemRefineNotice(${JSON.stringify({
    line: 2, old: { start: 2.2, end: 3.8 }, refined: { start: 2.5, end: 3.0 },
    conflicts: [{ line: 2, kind: "refine_disagreement" }],
    warnings: ["Line 2 moved more than 0.15s: 2.200-3.800s became 2.500-3.000s. Review it; neither timing is exact.", "extra note"],
    approval_stale: true,
  })})`));
  assert.ok(lines.some((line) => /2\.200-3\.800s became 2\.500-3\.000s/.test(line)));
  assert.ok(lines.some((line) => /not exact/.test(line)));
  assert.ok(lines.some((line) => /moved more than 0\.15s/.test(line)));
  assert.ok(lines.some((line) => /approval is now stale/.test(line)));
  assert.ok(lines.some((line) => /extra note/.test(line)));
});


test("the refinement engine list defaults to Stable-ts and normalizes WhisperX", () => {
  const engines = Array.from(run(`TIMING_STEM_REFINEMENT_ENGINES`), (engine) => [engine.value, engine.label]);
  assert.deepEqual(engines, [
    ["stable-ts", "Stable-ts (Whisper)"],
    ["whisperx", "WhisperX (wav2vec2 phoneme)"],
  ]);
  assert.equal(run(`TIMING_STEM_DEFAULT_REFINEMENT_ENGINE`), "stable-ts");
  assert.equal(run(`normalizeRefinementEngine("WhisperX")`), "whisperx");
  assert.equal(run(`normalizeRefinementEngine("stable-ts")`), "stable-ts");
  assert.equal(run(`normalizeRefinementEngine("nonsense")`), "stable-ts");
  assert.equal(run(`normalizeRefinementEngine(undefined)`), "stable-ts");
});

test("WhisperX candidate requests name the line, padding and prepared source hash", () => {
  const request = run(`timingStemWhisperxCandidatePayload({
    stemId: "lead", line: "2", padding: 0.1, expectedSourceHash: "abc",
  })`);
  assert.deepEqual(JSON.parse(JSON.stringify(request)), {
    stem_id: "lead",
    line: 2,
    padding_seconds: 0.25,
    expected_source_hash: "abc",
    alignment_model: "WAV2VEC2_ASR_BASE_960H",
    alignment_language: "en",
    device: "",
    vad_guided: false,
  });
});

test("accepting a WhisperX candidate reuses every prepared binding field and the local payload", () => {
  const candidate = {
    stem_id: "lead", line: 2, crop_path: "/p/refine/line-0002-abc.wav", crop_token: "abc",
    crop_sha256: "f".repeat(64), crop_start: 1.7, crop_end: 4.3, crop_duration_seconds: 2.6,
    reference_lyric: "second line", expected_source_hash: "abc", expected_srt_hash: "def",
    expected_cue: { index: 2, start: 2.2, end: 3.8, text: "second line" },
    alignment_model: "WAV2VEC2_ASR_BASE_960H", engine: "whisperx",
    word_scores: [0.9, 0.8],
    payload: { segments: [{ start: 0.4, end: 1.2, text: "second line", words: [] }] },
  };
  const request = run(`timingStemWhisperxAcceptPayload(${JSON.stringify(candidate)})`);
  assert.equal(request.stem_id, "lead");
  assert.equal(request.line, 2);
  assert.equal(request.crop_path, candidate.crop_path);
  assert.equal(request.crop_token, "abc");
  assert.equal(request.crop_sha256, candidate.crop_sha256);
  assert.equal(request.crop_start, 1.7);
  assert.equal(request.crop_end, 4.3);
  assert.equal(request.reference_lyric, "second line");
  assert.equal(request.expected_source_hash, "abc");
  assert.equal(request.expected_srt_hash, "def");
  assert.deepEqual(JSON.parse(JSON.stringify(request.expected_cue)), candidate.expected_cue);
  assert.deepEqual(JSON.parse(JSON.stringify(request.payload)), candidate.payload);
  assert.equal(request.engine, "whisperx");
  assert.equal(request.alignment_model, "WAV2VEC2_ASR_BASE_960H");
  // word_scores is not a request field: refine_apply derives the scores from the payload, so the
  // frontend does not send a redundant copy (and cannot send a stale one).
  assert.equal(request.word_scores, undefined);
  assert.equal(request.settings.engine, "whisperx");
  assert.equal(request.settings.adjust_gaps, false);
});

test("the WhisperX candidate notice shows old vs candidate timing, word scores and warnings", () => {
  const lines = Array.from(run(`timingStemWhisperxCandidateNotice(${JSON.stringify({
    line: 2,
    old: { start: 2.2, end: 3.8 },
    candidate: { start: 2.1, end: 2.9 },
    alignment_model: "WAV2VEC2_ASR_BASE_960H",
    device: "cpu",
    words: [
      { text: "second", start: 2.1, end: 2.5, score: 0.2 },
      { text: "line", start: 2.6, end: 2.9, score: 0.9 },
    ],
    mean_word_score: 0.55,
    min_word_score: 0.2,
    warnings: ["1 word(s) scored below 0.50: \"second\" 2.100-2.500s score 0.200."],
  })})`));
  assert.ok(lines.some((line) => /2\.200-3\.800s becomes 2\.100-2\.900s/.test(line)));
  assert.ok(lines.some((line) => /WAV2VEC2_ASR_BASE_960H/.test(line)));
  assert.ok(lines.some((line) => /"second" 2\.100-2\.500s \(0\.200\)/.test(line)));
  assert.ok(lines.some((line) => /mean 0\.550/.test(line)));
  assert.ok(lines.some((line) => /scored below 0\.50/.test(line)));
  assert.ok(lines.some((line) => /Estimated, never exact/.test(line)));
  assert.ok(lines.some((line) => /Reject discards it and changes nothing/.test(line)));
});

test("the WhisperX notice does not turn missing scores into zero confidence", () => {
  const lines = Array.from(run(`timingStemWhisperxCandidateNotice({
    line: 2, old: { start: 2.2, end: 3.8 }, candidate: { start: 2.1, end: 2.9 },
    words: [{ text: "second", start: 2.1, end: 2.5, score: null }],
    mean_word_score: null, min_word_score: null,
  })`));
  assert.ok(lines.some((line) => /no scores returned/.test(line)));
  assert.ok(lines.some((line) => /no score/.test(line)));
  assert.ok(!lines.some((line) => /mean 0\.000|lowest 0\.000/.test(line)));
});

test("Stable-ts candidate requests carry the prepared binding, crop result and model", () => {
  const prepared = {
    crop_path: "/p/refine/line-0002-abc.wav", crop_token: "abc", crop_sha256: "f".repeat(64),
    crop_start: 1.7, crop_end: 4.3, crop_duration_seconds: 2.6, padding_seconds: 0.5,
    reference_lyric: "second line", expected_source_hash: "abc", expected_srt_hash: "def",
    expected_cue: { index: 2, start: 2.2, end: 3.8, text: "second line" },
  };
  const payload = { segments: [{ type: "vocal", start: 0.4, end: 1.2, text: "second line", words: [] }] };
  const request = run(`timingStemStabletsCandidatePayload(${JSON.stringify({
    stemId: "lead", line: 2, prepared, payload, modelName: "large-v3", settings: { refinement: true },
  })})`);
  assert.equal(request.stem_id, "lead");
  assert.equal(request.line, 2);
  assert.equal(request.crop_path, prepared.crop_path);
  assert.equal(request.crop_token, "abc");
  assert.equal(request.crop_sha256, prepared.crop_sha256);
  assert.equal(request.crop_start, 1.7);
  assert.equal(request.crop_end, 4.3);
  assert.equal(request.expected_source_hash, "abc");
  assert.equal(request.expected_srt_hash, "def");
  assert.deepEqual(JSON.parse(JSON.stringify(request.expected_cue)), prepared.expected_cue);
  assert.deepEqual(JSON.parse(JSON.stringify(request.payload)), payload);
  assert.equal(request.model_name, "large-v3");
  assert.equal(request.padding_seconds, 0.5);
  assert.equal(request.duration_seconds, 2.6);
});

test("a Stable-ts candidate Accept preserves its engine in the payload and settings", () => {
  const candidate = {
    stem_id: "lead", line: 2, engine: "stable-ts", model_name: "large-v3",
    crop_path: "/p/refine/line-0002-abc.wav", crop_token: "abc", crop_sha256: "f".repeat(64),
    crop_start: 1.7, crop_end: 4.3, crop_duration_seconds: 2.6,
    reference_lyric: "second line", expected_source_hash: "abc", expected_srt_hash: "def",
    expected_cue: { index: 2, start: 2.2, end: 3.8, text: "second line" },
    payload: { segments: [{ start: 0.4, end: 1.2, text: "second line", words: [] }] },
  };
  const request = run(`timingStemWhisperxAcceptPayload(${JSON.stringify(candidate)})`);
  assert.equal(request.engine, "stable-ts");
  assert.equal(request.settings.engine, "stable-ts");
  assert.equal(request.model_name, "large-v3");
  assert.equal(request.alignment_model, "", "Stable-ts does not claim a wav2vec2 alignment model");
  assert.equal(request.require_quality, false, "Stable-ts candidates are never auto-accepted");
  assert.equal(request.expected_source_hash, "abc");
  assert.equal(request.expected_srt_hash, "def");
  assert.equal(request.crop_token, "abc");
  assert.equal(request.crop_sha256, "f".repeat(64));
  assert.deepEqual(JSON.parse(JSON.stringify(request.payload)), candidate.payload);
});

test("a Stable-ts Accept keeps its gap settings while a WhisperX Accept still forces gaps off", () => {
  const base = {
    stem_id: "lead", line: 2, model_name: "large-v3",
    crop_path: "/p/refine/line-0002-abc.wav", crop_token: "abc", crop_sha256: "f".repeat(64),
    crop_start: 1.7, crop_end: 4.3, crop_duration_seconds: 2.6,
    reference_lyric: "second line", expected_source_hash: "abc", expected_srt_hash: "def",
    expected_cue: { index: 2, start: 2.2, end: 3.8, text: "second line" },
    payload: { segments: [{ start: 0.4, end: 1.2, text: "second line", words: [] }] },
    settings: { adjust_gaps: true, duration_threshold: 0.3, one_section: true, padding_seconds: 0.5 },
  };
  const stable = run(`timingStemWhisperxAcceptPayload(${JSON.stringify({ ...base, engine: "stable-ts" })})`);
  assert.equal(stable.settings.adjust_gaps, true, "Stable-ts keeps its gap adjustment");
  assert.equal(stable.settings.duration_threshold, 0.3);
  assert.equal(stable.settings.one_section, true);
  assert.equal(stable.settings.padding_seconds, 0.5);
  assert.equal(stable.settings.engine, "stable-ts");
  const whisper = run(`timingStemWhisperxAcceptPayload(${JSON.stringify({
    ...base, engine: "whisperx", alignment_model: "WAV2VEC2_ASR_BASE_960H",
  })})`);
  assert.equal(whisper.settings.adjust_gaps, false, "WhisperX still forces gap adjustment off");
  assert.equal(whisper.settings.engine, "whisperx");
});

test("the Stable-ts candidate summary and notice avoid scores, wav2vec2 and auto-accept", () => {
  const candidate = {
    engine: "stable-ts", line: 2, model_name: "large-v3",
    old: { start: 2.2, end: 3.8 }, candidate: { start: 2.1, end: 2.9 },
    words: [{ text: "second", start: 2.1, end: 2.5 }, { text: "line", start: 2.6, end: 2.9 }],
    auto_acceptable: true, quality_reasons: [],
  };
  const summary = run(`timingStemCandidateSummary(${JSON.stringify({ ok: true, candidate })})`);
  assert.equal(summary.statusText, "Ready to accept");
  assert.equal(summary.meanScore, null);
  assert.equal(summary.meanText, "");
  assert.equal(summary.minText, "");
  const lines = Array.from(run(`timingStemWhisperxCandidateNotice(${JSON.stringify(candidate)})`));
  assert.ok(lines.some((line) => /Line 2 Stable-ts candidate/.test(line)));
  assert.ok(lines.some((line) => /Stable-ts large-v3/.test(line)));
  assert.ok(lines.some((line) => /Manual candidate/.test(line)));
  assert.ok(!lines.some((line) => /wav2vec2|Whisper checkpoint|Word confidence|mean score|lowest /i.test(line)));
  assert.ok(!lines.some((line) => /auto switch|Quality gate/i.test(line)));
});

test("the failed Stable-ts candidate summary and notice use refinement wording", () => {
  const summary = run(`timingStemCandidateSummary(${JSON.stringify({ ok: false, engine: "stable-ts", error: "boom" })})`);
  assert.equal(summary.statusText, "Refinement failed");
  const lines = Array.from(run(`timingStemFailedCandidateNotice(${JSON.stringify({ line: 2, engine: "stable-ts", error: "boom" })})`));
  assert.ok(lines.some((line) => /could not be refined with Stable-ts/.test(line)));
  assert.ok(!lines.some((line) => /aligned with WhisperX/.test(line)));
});

test("accepting another line can rebind an unchanged candidate without rerunning its alignment", () => {
  const candidate = {
    line: 3, reference_lyric: "third line", expected_cue: { index: 3, start: 4.0, end: 5.0, text: "third line" },
    expected_srt_hash: "old-revision", crop_token: "old-crop", padding_seconds: 0.5,
    payload: { segments: [{ text: "third line", start: 0.4, end: 1.2, words: [] }] },
    words: [{ text: "third", start: 4.4, end: 4.8, score: 0.9 }],
  };
  const prepared = {
    line: 3, reference_lyric: "third line", expected_cue: { index: 3, start: 4.0, end: 5.0, text: "third line" },
    expected_srt_hash: "new-revision", crop_token: "new-crop", crop_path: "/new/crop.wav",
  };
  const rebound = run(`timingStemRebindWhisperxCandidate(${JSON.stringify(candidate)}, ${JSON.stringify(prepared)})`);
  assert.equal(rebound.expected_srt_hash, "new-revision");
  assert.equal(rebound.crop_token, "new-crop");
  assert.deepEqual(JSON.parse(JSON.stringify(rebound.payload)), candidate.payload);
  assert.deepEqual(JSON.parse(JSON.stringify(rebound.words)), candidate.words);
  const changed = { ...prepared, expected_cue: { ...prepared.expected_cue, end: 5.2 } };
  assert.throws(() => run(`timingStemRebindWhisperxCandidate(${JSON.stringify(candidate)}, ${JSON.stringify(changed)})`), /changed after/);
});

test("Reject removes only its candidate; Accept is never implied by storing a candidate", () => {
  const stored = run(`(() => {
    let store = timingStemCandidateStore();
    store = timingStemStoreCandidate(store, "lead", { line: 2, ok: true, candidate: { line: 2 } });
    store = timingStemStoreCandidate(store, "lead", { line: 5, ok: true, candidate: { line: 5 } });
    store = timingStemStoreCandidate(store, "backing", { line: 1, ok: true, candidate: { line: 1 } });
    return store;
  })()`);
  assert.deepEqual(Array.from(stored.lead, (entry) => entry.line), [2, 5]);
  assert.deepEqual(Array.from(stored.backing, (entry) => entry.line), [1]);
  const after = run(`(() => {
    const before = ${JSON.stringify(stored)};
    return { before, after: timingStemRejectCandidate(before, "lead", 2) };
  })()`);
  assert.deepEqual(Array.from(after.after.lead, (entry) => entry.line), [5]);
  assert.deepEqual(Array.from(after.after.backing, (entry) => entry.line), [1]);
  assert.deepEqual(Array.from(after.before.lead, (entry) => entry.line), [2, 5]);
  const candidates = run(`timingStemCandidatesFor(${JSON.stringify(after.after)}, "lead")`);
  assert.deepEqual(Array.from(candidates, (entry) => entry.line), [5]);
  assert.deepEqual(Array.from(run(`timingStemCandidatesFor({}, "missing")`)), []);
});

test("auto refinement aligns and accepts one line before preparing the next", async () => {
  const result = await run(`(async () => {
    const events = [];
    const summary = await timingStemAutoRefineLines({
      lines: [1, 2, 3],
      alignLine: async (line) => {
        events.push(["align", line]);
        if (line === 3) throw new Error("alignment failed");
        return { line, expected_srt_hash: "rev-" + line };
      },
      acceptLine: async (candidate) => {
        events.push(["accept", candidate.line, candidate.expected_srt_hash]);
        return candidate.line === 2 ? { ok: false, error: "apply failed" } : { ok: true };
      },
    });
    return { summary, events };
  })()`);
  assert.deepEqual(JSON.parse(JSON.stringify(result.events)), [
    ["align", 1], ["accept", 1, "rev-1"],
    ["align", 2], ["accept", 2, "rev-2"],
    ["align", 3],
  ]);
  assert.deepEqual(Array.from(result.summary.accepted), [1]);
  assert.deepEqual(JSON.parse(JSON.stringify(result.summary.failed)), [
    { line: 3, error: "alignment failed" },
  ]);
  assert.deepEqual(JSON.parse(JSON.stringify(result.summary.acceptFailed)), [
    { line: 2, error: "apply failed" },
  ]);
});

test("a post-apply refresh failure stays an accepted-line warning", async () => {
  const result = await run(`timingStemAutoRefineLines({
    lines: [1],
    alignLine: async () => ({ line: 1, auto_acceptable: true }),
    acceptLine: async () => ({ ok: true, refresh_errors: ["applied, but refresh failed"] }),
  })`);
  assert.deepEqual(Array.from(result.accepted), [1]);
  assert.deepEqual(Array.from(result.failed), []);
  assert.deepEqual(JSON.parse(JSON.stringify(result.warnings)), [{ line: 1, error: "applied, but refresh failed" }]);
});

test("auto refinement holds low-quality candidates for manual review and never accepts them", async () => {
  const result = await run(`(async () => {
    const events = [];
    let store = timingStemCandidateStore();
    const summary = await timingStemAutoRefineLines({
      lines: [1, 2, 3, 4],
      alignLine: async (line) => {
        events.push(["align", line]);
        if (line === 4) throw new Error("alignment failed");
        if (line === 2) {
          return {
            line,
            auto_acceptable: false,
            quality_reasons: ["The mean word score 0.525 is below 0.60."],
            warnings: ["1 word(s) scored below 0.50."],
          };
        }
        return { line, auto_acceptable: true };
      },
      acceptLine: async (candidate) => {
        events.push(["accept", candidate.line]);
        return candidate.line === 3 ? { ok: false, error: "apply failed" } : { ok: true };
      },
      holdCandidate: (candidate) => {
        store = timingStemStoreCandidate(store, "lead", { line: candidate.line, ok: true, held: true, candidate });
      },
    });
    return {
      summary,
      events,
      stored: timingStemCandidatesFor(store, "lead").map((entry) => ({ line: entry.line, held: entry.held })),
    };
  })()`);
  // Line 2 is held, so no accept call is made for it; line 4 fails alignment.
  assert.deepEqual(JSON.parse(JSON.stringify(result.events)), [
    ["align", 1], ["accept", 1],
    ["align", 2],
    ["align", 3], ["accept", 3],
    ["align", 4],
  ]);
  assert.deepEqual(Array.from(result.summary.accepted), [1]);
  assert.deepEqual(JSON.parse(JSON.stringify(result.summary.held)), [
    { line: 2, reasons: ["The mean word score 0.525 is below 0.60."] },
  ]);
  // An apply failure keeps its candidate and is reported separately from an alignment failure.
  assert.deepEqual(JSON.parse(JSON.stringify(result.summary.failed)), [
    { line: 4, error: "alignment failed" },
  ]);
  assert.deepEqual(JSON.parse(JSON.stringify(result.summary.acceptFailed)), [
    { line: 3, error: "apply failed" },
  ]);
  assert.deepEqual(JSON.parse(JSON.stringify(result.stored)), [{ line: 2, held: true }]);
});

test("auto accept asks the backend for the quality gate and carries candidate warnings", () => {
  const candidate = {
    stem_id: "lead", line: 2, crop_path: "/p/crop.wav", crop_token: "tok",
    crop_sha256: "f".repeat(64), crop_start: 1.7, crop_end: 4.3,
    reference_lyric: "second line", expected_source_hash: "abc", expected_srt_hash: "def",
    expected_cue: { start: 2.2, end: 3.8, text: "second line" },
    payload: { segments: [] }, word_scores: [0.9],
    warnings: ["mean word score 0.525 is below 0.60.", "mean word score 0.525 is below 0.60.", "1 word(s) scored below 0.50."],
  };
  const auto = run(`timingStemWhisperxAcceptPayload(${JSON.stringify(candidate)}, { requireQuality: true })`);
  assert.equal(auto.require_quality, true);
  assert.deepEqual(Array.from(auto.candidate_warnings), [
    "mean word score 0.525 is below 0.60.",
    "1 word(s) scored below 0.50.",
  ]);
  const manual = run(`timingStemWhisperxAcceptPayload(${JSON.stringify(candidate)})`);
  assert.equal(manual.require_quality, false);
  assert.deepEqual(Array.from(manual.candidate_warnings), Array.from(auto.candidate_warnings));
});

test("the WhisperX candidate notice marks a held candidate and shows the quality reasons", () => {
  const lines = Array.from(run(`timingStemWhisperxCandidateNotice(${JSON.stringify({
    line: 2,
    old: { start: 2.2, end: 3.8 },
    candidate: { start: 2.1, end: 2.9 },
    auto_acceptable: false,
    quality_reasons: ["The mean word score 0.525 is below 0.60."],
    warnings: ["1 word(s) scored below 0.50."],
    mean_word_score: 0.525,
    min_word_score: 0.2,
  })})`));
  assert.ok(lines.some((line) => /Held for review/.test(line)));
  assert.ok(lines.some((line) => /Quality gate: The mean word score 0\.525/.test(line)));
  assert.ok(lines.some((line) => /scored below 0\.50/.test(line)));
  const passed = Array.from(run(`timingStemWhisperxCandidateNotice({ line: 1, auto_acceptable: true })`));
  assert.ok(passed.some((line) => /Quality gate: passed/.test(line)));
});

test("VAD guidance is opt-in: the candidate payload defaults to false and carries true only when requested", () => {
  const off = run(`timingStemWhisperxCandidatePayload({ stemId: "lead", line: 2, expectedSourceHash: "abc" })`);
  assert.equal(off.vad_guided, false);
  const on = run(`timingStemWhisperxCandidatePayload({ stemId: "lead", line: 2, expectedSourceHash: "abc", vadGuided: true })`);
  assert.equal(on.vad_guided, true);
});

test("accepting a VAD-guided candidate sends its selection reasons with the quality gate", () => {
  const candidate = {
    stem_id: "lead", line: 2, crop_path: "/p/crop.wav", crop_token: "tok",
    crop_sha256: "f".repeat(64), crop_start: 1.7, crop_end: 4.3,
    reference_lyric: "second line", expected_source_hash: "abc", expected_srt_hash: "def",
    expected_cue: { start: 2.2, end: 3.8, text: "second line" },
    payload: { segments: [] }, word_scores: [0.9], dropped_words: 0,
    selection_quality_reasons: [
      "Silero VAD found 2 speech region(s) that overlap similarly.",
      "Silero VAD found 2 speech region(s) that overlap similarly.",
      "   ",
    ],
  };
  const auto = run(`timingStemWhisperxAcceptPayload(${JSON.stringify(candidate)}, { requireQuality: true })`);
  assert.equal(auto.require_quality, true);
  assert.deepEqual(Array.from(auto.selection_quality_reasons), [
    "Silero VAD found 2 speech region(s) that overlap similarly.",
  ]);
  const manual = run(`timingStemWhisperxAcceptPayload(${JSON.stringify(candidate)})`);
  assert.equal(manual.require_quality, false);
  assert.deepEqual(Array.from(manual.selection_quality_reasons), Array.from(auto.selection_quality_reasons));
});

test("the WhisperX candidate notice shows VAD guidance, the selected range and uncertainty", () => {
  const confident = Array.from(run(`timingStemWhisperxCandidateNotice(${JSON.stringify({
    line: 2,
    old: { start: 2.2, end: 3.8 },
    candidate: { start: 2.1, end: 2.9 },
    auto_acceptable: true,
    crop_selection: {
      enabled: true,
      method: "silero",
      confident: true,
      changed: true,
      local: { start: 0.39, end: 2.21 },
      full_song: { start: 2.09, end: 3.91 },
      alignment: { start: 0.39, end: 2.21 },
      detected_sections: [{ start: 0.45, end: 2.15 }],
      warnings: [],
    },
  })})`));
  assert.ok(confident.some((line) => /VAD-guided crop selection \(silero\)/.test(line)));
  assert.ok(confident.some((line) => /0\.390-2\.210s of the prepared crop/.test(line)));
  assert.ok(confident.some((line) => /2\.090-3\.910s full song/.test(line)));
  assert.ok(confident.some((line) => /Crop selection: confident/.test(line)));

  const uncertain = Array.from(run(`timingStemWhisperxCandidateNotice(${JSON.stringify({
    line: 2,
    old: { start: 2.2, end: 3.8 },
    candidate: { start: 2.1, end: 2.9 },
    auto_acceptable: false,
    quality_reasons: ["Two regions overlap similarly.", "The mean word score 0.550 is below 0.60."],
    selection_quality_reasons: ["Two regions overlap similarly."],
    crop_selection: {
      enabled: true,
      method: "silero",
      confident: false,
      changed: true,
      local: { start: 1.3, end: 2.3 },
      full_song: { start: 3.0, end: 4.0 },
      alignment: { start: 0, end: 2.6 },
      detected_sections: [{ start: 0.2, end: 1.2 }, { start: 1.3, end: 2.3 }],
      warnings: ["VAD-guided crop selection was uncertain."],
    },
  })})`));
  assert.ok(uncertain.some((line) => /Crop selection: uncertain/.test(line)));
  assert.ok(uncertain.some((line) => /never auto-accepted/.test(line)));
  assert.ok(uncertain.some((line) => /Detected speech regions: 0\.200-1\.200s, 1\.300-2\.300s/.test(line)));
  // The selection reason is shown once, not duplicated as a quality-gate reason.
  assert.equal(uncertain.filter((line) => /Two regions overlap similarly\./.test(line)).length, 1);
  assert.ok(uncertain.some((line) => /Quality gate: The mean word score/.test(line)));

  const off = Array.from(run(`timingStemWhisperxCandidateNotice({ line: 1, auto_acceptable: true })`));
  assert.ok(!off.some((line) => /VAD-guided crop selection/.test(line)));
});

test("storing a candidate replaces the same line and keeps the rest sorted", () => {
  const stored = run(`(() => {
    let store = timingStemCandidateStore();
    store = timingStemStoreCandidate(store, "lead", { line: 5, ok: false, error: "boom" });
    store = timingStemStoreCandidate(store, "lead", { line: 2, ok: true, candidate: { line: 2 } });
    store = timingStemStoreCandidate(store, "lead", { line: 5, ok: true, candidate: { line: 5 } });
    return store;
  })()`);
  assert.deepEqual(Array.from(stored.lead, (entry) => entry.line), [2, 5]);
  assert.equal(stored.lead[1].ok, true);
  assert.equal(stored.lead[1].error, undefined);
});

test("a newer candidate for the accepted line survives an accept race", () => {
  const result = plain(run(`(() => {
    const oldEntry = { line: 4, held: true, candidate: { line: 4, crop_token: "old-token" } };
    const newerEntry = {
      line: 4, held: true, candidate: { line: 4, crop_token: "new-token" },
      audioReviewOriginal: { candidate: { start: 11.2, end: 14.8 } },
    };
    let store = timingStemStoreCandidate(timingStemCandidateStore(), "lead", oldEntry);
    store = timingStemStoreCandidate(store, "lead", newerEntry);
    const plan = timingStemPostAcceptPlan(store, "lead", oldEntry);
    const afterAccept = timingStemApplyCandidateChanges(store, "lead", plan.acceptedIsCurrent
      ? [{ line: 4, expectedEntry: oldEntry, remove: true }]
      : []);
    const staleRemoval = timingStemRemoveCandidateIfCurrent(afterAccept, "lead", oldEntry);
    // A rebind change prepared for the old entry must not overwrite the newer one either.
    const rebind = timingStemApplyCandidateChanges(afterAccept, "lead", [{
      line: 4, expectedEntry: oldEntry,
      entry: { line: 4, ok: true, candidate: { line: 4, crop_token: "rebound-old" } },
    }]);
    return { plan, afterAccept, staleRemoval, rebind };
  })()`));
  assert.equal(result.plan.acceptedIsCurrent, false);
  assert.equal(result.plan.preserveCurrent, true);
  assert.deepEqual(result.afterAccept.lead.map((entry) => entry.candidate.crop_token), ["new-token"]);
  assert.equal(result.staleRemoval.removed, false);
  assert.deepEqual(result.staleRemoval.store.lead.map((entry) => entry.candidate.crop_token), ["new-token"]);
  assert.deepEqual(result.rebind.lead.map((entry) => entry.candidate.crop_token), ["new-token"]);
  assert.deepEqual(result.afterAccept.lead[0].audioReviewOriginal, { candidate: { start: 11.2, end: 14.8 } });
});

test("a successful Accept keeps the entry as accepted history and never re-prepares it", () => {
  const result = plain(run(`(() => {
    const entry = {
      line: 2, held: true,
      candidate: {
        line: 2, crop_token: "current", mean_word_score: 0.62, min_word_score: 0.41,
        reference_lyric: "second line", candidate: { start: 2.1, end: 3.4 },
        auto_acceptable: false, quality_reasons: ["held manually"],
        warnings: ["1 word(s) scored below 0.50."],
      },
      audioReviewOriginal: { candidate: { start: 2.2, end: 3.8 } },
    };
    let store = timingStemStoreCandidate(timingStemCandidateStore(), "lead", entry);
    store = timingStemStoreCandidate(store, "lead", {
      line: 5, ok: true, candidate: { line: 5, crop_token: "five" },
    });
    const applied = { ok: true, line: 2, old: { start: 2.2, end: 3.8 }, refined: { start: 2.1, end: 3.4 }, warnings: ["applied warning"] };
    const acceptance = timingStemAcceptedCandidateChange(store, "lead", entry, applied);
    const afterAccept = timingStemApplyCandidateChanges(store, "lead", acceptance.changes);
    // A second accept path plans against the accepted history: the line is not handed back for rebinding.
    const planAfterAccept = timingStemPostAcceptPlan(afterAccept, "lead", afterAccept.lead[0]);
    return { acceptance, afterAccept, planAfterAccept, acceptedEntry: afterAccept.lead[0] };
  })()`));
  // The accepted entry is retained with its candidate data, applied result and review snapshot.
  assert.equal(result.acceptedEntry.accepted, true);
  assert.equal(result.acceptedEntry.held, true);
  assert.equal(result.acceptedEntry.candidate.crop_token, "current");
  assert.deepEqual(result.acceptedEntry.applied, {
    ok: true, line: 2, old: { start: 2.2, end: 3.8 }, refined: { start: 2.1, end: 3.4 }, warnings: ["applied warning"],
  });
  assert.deepEqual(result.acceptedEntry.audioReviewOriginal.candidate, { start: 2.1, end: 3.4 },
    "the review snapshot is reset to the committed range");
  assert.equal(result.acceptedEntry.audioReviewOriginal.reference_lyric, "second line");
  // The accepted line is still the entry for line 2, and the other pending line is untouched.
  assert.deepEqual(result.afterAccept.lead.map((entry) => entry.candidate.crop_token), ["current", "five"]);
  // Accepted history is excluded from future rebind/prepare work: only line 5 is pending.
  assert.equal(result.planAfterAccept.acceptedIsCurrent, true);
  assert.deepEqual(result.planAfterAccept.pendingEntries.map((entry) => entry.line), [5]);
});

test("a newer candidate that replaced the accepted line is never marked accepted", () => {
  const result = plain(run(`(() => {
    const oldEntry = { line: 4, ok: true, candidate: { line: 4, crop_token: "old-token" } };
    const newerEntry = { line: 4, ok: true, held: true, candidate: { line: 4, crop_token: "new-token" } };
    let store = timingStemStoreCandidate(timingStemCandidateStore(), "lead", oldEntry);
    store = timingStemStoreCandidate(store, "lead", newerEntry);
    const acceptance = timingStemAcceptedCandidateChange(store, "lead", oldEntry, { ok: true });
    const after = timingStemApplyCandidateChanges(store, "lead", acceptance.changes);
    return { acceptance, after };
  })()`));
  // The change was planned for the old entry, so the identity guard refuses to overwrite the newer one.
  assert.equal(result.acceptance.plan.acceptedIsCurrent, false);
  assert.equal(result.acceptance.plan.preserveCurrent, true);
  assert.deepEqual(result.acceptance.changes, []);
  assert.deepEqual(result.after.lead.map((entry) => entry.candidate.crop_token), ["new-token"]);
  assert.equal(result.after.lead[0].accepted, undefined, "the newer candidate is not accepted");
});

test("a newer accept replaces older accepted history for the same line", () => {
  const result = plain(run(`(() => {
    const history = {
      line: 3, ok: true, accepted: true,
      candidate: { line: 3, crop_token: "old-history" }, applied: { ok: true },
    };
    const fresh = { line: 3, ok: true, candidate: { line: 3, crop_token: "fresh" } };
    let store = timingStemStoreCandidate(timingStemCandidateStore(), "lead", history);
    const acceptance = timingStemAcceptedCandidateChange(store, "lead", fresh, { ok: true, refined: { start: 1, end: 2 } });
    const after = timingStemApplyCandidateChanges(store, "lead", acceptance.changes);
    return { plan: acceptance.plan, after };
  })()`));
  assert.equal(result.plan.currentIsAcceptedHistory, true);
  assert.equal(result.plan.preserveCurrent, false);
  assert.deepEqual(result.after.lead.map((entry) => entry.candidate.crop_token), ["fresh"]);
  assert.equal(result.after.lead[0].accepted, true);
  assert.deepEqual(result.after.lead[0].applied, { ok: true, refined: { start: 1, end: 2 } });
});

test("auto accept stores the fresh candidate first so stale failed/pending entries become accepted history", () => {
  const result = plain(run(`(() => {
    const applyFresh = (store, candidate) => {
      const storedEntry = timingStemFreshCandidateEntry(candidate);
      const withFresh = timingStemStoreCandidate(store, "lead", storedEntry);
      const acceptance = timingStemAcceptedCandidateChange(withFresh, "lead", storedEntry, { ok: true, line: candidate.line });
      return timingStemApplyCandidateChanges(withFresh, "lead", acceptance.changes);
    };
    const failedCandidate = { line: 3, crop_token: "fresh-failed", auto_acceptable: true, candidate: { start: 4, end: 5 } };
    const pendingCandidate = { line: 3, crop_token: "fresh-pending", auto_acceptable: true, candidate: { start: 4.1, end: 5.1 } };
    const failedStore = timingStemStoreCandidate(timingStemCandidateStore(), "lead", {
      line: 3, ok: false, error: "alignment failed", cue: { text: "line 3", start: 4, end: 5 },
    });
    const pendingStore = timingStemStoreCandidate(timingStemCandidateStore(), "lead", {
      line: 3, ok: true, held: true, candidate: { line: 3, crop_token: "stale-pending" },
    });
    // Without the store-first step, the stale entry blocks the accepted change: that is the bug.
    const withoutStoreFirst = timingStemAcceptedCandidateChange(failedStore, "lead",
      { line: 3, ok: true, candidate: failedCandidate }, { ok: true });
    return {
      withoutStoreFirst: withoutStoreFirst.changes,
      freshEntry: timingStemFreshCandidateEntry(failedCandidate),
      failedRetry: applyFresh(failedStore, failedCandidate),
      pendingRetry: applyFresh(pendingStore, pendingCandidate),
    };
  })()`));
  assert.deepEqual(result.withoutStoreFirst, [], "the stale entry would swallow the accepted history");
  assert.deepEqual(result.freshEntry, {
    line: 3,
    ok: true,
    held: false,
    candidate: { line: 3, crop_token: "fresh-failed", auto_acceptable: true, candidate: { start: 4, end: 5 } },
  });
  for (const retried of [result.failedRetry, result.pendingRetry]) {
    assert.equal(retried.lead.length, 1, "the fresh candidate replaces the stale entry on that line");
    assert.equal(retried.lead[0].accepted, true, "a successful auto Accept records accepted history");
    assert.equal(retried.lead[0].error, "");
    assert.equal(retried.lead[0].candidate.auto_acceptable, true);
  }
  assert.equal(result.failedRetry.lead[0].candidate.crop_token, "fresh-failed");
  assert.equal(result.pendingRetry.lead[0].candidate.crop_token, "fresh-pending");
});

test("a stale collected batch cannot replace accepted history or a newer candidate", () => {
  const result = plain(run(`(() => {
    const startEntry = { line: 2, ok: true, held: true, candidate: { line: 2, crop_token: "batch-start" } };
    const untouchedEntry = { line: 5, ok: true, candidate: { line: 5, crop_token: "five-start" } };
    let baseline = timingStemStoreCandidate(timingStemCandidateStore(), "lead", startEntry);
    baseline = timingStemStoreCandidate(baseline, "lead", untouchedEntry);
    // While the batch is aligning, line 2 is accepted (a different object) and line 5 is untouched.
    const store = timingStemStoreCandidate(baseline, "lead", timingStemAcceptedCandidateEntry(startEntry, { ok: true }));
    const merged = timingStemMergeCollectedCandidates(store, "lead", baseline, [
      { line: 2, ok: true, candidate: { line: 2, crop_token: "stale-batch" } },
      { line: 5, ok: true, candidate: { line: 5, crop_token: "five-fresh" } },
      { line: 8, ok: false, error: "alignment failed", cue: { text: "line 8", start: 9, end: 10 } },
    ]);
    return {
      merged,
      baselineLines: timingStemCandidatesFor(baseline, "lead").map((entry) => entry.line),
    };
  })()`));
  const line2 = result.merged.lead.find((entry) => entry.line === 2);
  const line5 = result.merged.lead.find((entry) => entry.line === 5);
  const line8 = result.merged.lead.find((entry) => entry.line === 8);
  assert.equal(line2.accepted, true, "accepted history survives the stale batch result");
  assert.equal(line2.candidate.crop_token, "batch-start");
  assert.equal(line5.candidate.crop_token, "five-fresh", "an untouched line still takes the batch result");
  assert.equal(line8.ok, false, "a failed align still lands on an untouched line");
  assert.deepEqual(result.baselineLines, [2, 5], "the baseline store is never mutated");
});

test("rebinding another line keeps the review snapshot so Cancel restores the original range", () => {
  const candidate = {
    line: 4,
    crop_token: "tok",
    crop_start: 10,
    crop_end: 16,
    reference_lyric: "hello world",
    expected_cue: { index: 4, start: 11, end: 15, text: "hello world" },
    candidate: { start: 11.2, end: 14.8 },
    payload: {
      segments: [{
        start: 1.2,
        end: 4.8,
        text: "hello world",
        words: [{ text: "hello", start: 1.2, end: 1.6 }],
      }],
    },
  };
  const original = {
    candidate: { start: 11.2, end: 14.8 },
    payload: { segments: [{ start: 1.2, end: 4.8 }] },
  };
  const entry = { line: 4, held: true, candidate, audioReviewOriginal: original };
  const prepared = {
    line: 4,
    crop_token: "tok2",
    crop_sha256: "h",
    crop_start: 10,
    crop_end: 16,
    reference_lyric: "hello world",
    expected_cue: { index: 4, start: 11, end: 15, text: "hello world" },
  };
  const rebound = run(`timingStemReboundCandidateEntry(${JSON.stringify(entry)}, ${JSON.stringify(prepared)})`);
  assert.deepEqual(plain(rebound.audioReviewOriginal), original);
  assert.deepEqual(plain(rebound.candidate.candidate), candidate.candidate);

  // Simulate reopening the review, editing the line, then Cancel: the carried snapshot restores it.
  audioContext.applyTimingReviewRange(rebound.candidate, 10.4, 15.7);
  assert.deepEqual(plain(rebound.candidate.candidate), { start: 10.4, end: 15.7 });
  audioContext.restoreTimingReviewCandidate(rebound.candidate, rebound.audioReviewOriginal);
  assert.deepEqual(plain(rebound.candidate.candidate), { start: 11.2, end: 14.8 });
  assert.deepEqual(plain(rebound.candidate.payload.segments[0]), {
    start: 1.2,
    end: 4.8,
    text: "hello world",
    words: [{ text: "hello", start: 1.2, end: 1.6 }],
  });
});

// --- Candidate accordion: collapsed title summary and disclosure/log state ---------------------

// The accordion helpers are pure, so they are driven from the same vm context as the rest of the
// module. State is passed through JSON to keep every call cross-realm safe.
const uiSync = (state, stemId, entries) => plain(run(
  `timingStemCandidateUiSync(${JSON.stringify(state)}, ${JSON.stringify(stemId)}, ${JSON.stringify(entries)})`,
));
const uiOpen = (state, stemId, line) => plain(run(
  `timingStemCandidateUiOpen(${JSON.stringify(state)}, ${JSON.stringify(stemId)}, ${JSON.stringify(line)})`,
));
const uiClose = (state, stemId, line) => plain(run(
  `timingStemCandidateUiClose(${JSON.stringify(state)}, ${JSON.stringify(stemId)}, ${JSON.stringify(line)})`,
));
const uiToggle = (state, stemId, line) => plain(run(
  `timingStemCandidateUiToggle(${JSON.stringify(state)}, ${JSON.stringify(stemId)}, ${JSON.stringify(line)})`,
));
const uiForget = (state, stemId, line) => plain(run(
  `timingStemCandidateUiForget(${JSON.stringify(state)}, ${JSON.stringify(stemId)}, ${JSON.stringify(line)})`,
));
const uiSetLog = (state, stemId, line, open) => plain(run(
  `timingStemCandidateUiSetLog(${JSON.stringify(state)}, ${JSON.stringify(stemId)}, ${JSON.stringify(line)}, ${JSON.stringify(Boolean(open))})`,
));
const uiIsOpen = (state, stemId, line) => run(
  `timingStemCandidateUiIsOpen(${JSON.stringify(state)}, ${JSON.stringify(stemId)}, ${JSON.stringify(line)})`,
);
const uiLogOpen = (state, stemId, line) => run(
  `timingStemCandidateUiLogOpen(${JSON.stringify(state)}, ${JSON.stringify(stemId)}, ${JSON.stringify(line)})`,
);
const uiStem = (state, stemId) => state.stems[String(stemId)] || { openLine: 0, candidates: {} };
const uiSummary = (entry) => plain(run(`timingStemCandidateSummary(${JSON.stringify(entry)})`));
const candidateEntry = (line, cropToken, extra = {}) => ({ line, ok: true, candidate: { line, crop_token: cropToken }, ...extra });

test("collapsed candidate title: line, lyric, full-song range, mean/min word score and held status", () => {
  const held = uiSummary({
    line: 3,
    held: true,
    candidate: {
      line: 3,
      reference_lyric: "  hello   world \n again ",
      candidate: { start: 11.2, end: 14.8 },
      mean_word_score: 0.69,
      min_word_score: 0.44,
      auto_acceptable: false,
    },
  });
  assert.equal(held.line, 3);
  assert.equal(held.lyric, "hello world again");
  assert.equal(held.rangeText, "11.200-14.800s full song");
  assert.equal(held.meanText, "mean score 0.690");
  assert.equal(held.minText, "min 0.440");
  assert.equal(held.statusText, "Review suggested");
  assert.equal(held.held, true);

  // A good candidate is not badged as held, and never uses calibrated-confidence wording.
  const ready = uiSummary({
    line: 4,
    candidate: {
      line: 4,
      expected_cue: { text: "the next line" },
      candidate: { start: 15, end: 18 },
      mean_word_score: 0.93,
      min_word_score: 0.88,
      auto_acceptable: true,
    },
  });
  assert.equal(ready.lyric, "the next line");
  assert.equal(ready.statusText, "Ready to accept");
  assert.equal(ready.held, false);
  assert.ok(!/Review suggested|held/i.test(ready.statusText));
  assert.ok(!/confidence/i.test(ready.meanText));

  // Missing fields degrade instead of throwing: payload text is the last lyric fallback, and scores
  // only appear when the candidate returned them.
  const sparse = uiSummary({ candidate: { line: 9, payload: { segments: [{ text: "from payload" }] } } });
  assert.equal(sparse.lyric, "from payload");
  assert.equal(sparse.rangeText, "time range unavailable");
  assert.equal(sparse.meanText, "");
  assert.equal(sparse.minText, "");
  assert.equal(sparse.held, false);
  assert.equal(sparse.status, "pending");
  assert.equal(sparse.accepted, false);
  assert.equal(sparse.failed, false);
});

test("candidate summary distinguishes accepted history and failed alignments", () => {
  const accepted = uiSummary({
    line: 2,
    ok: true,
    accepted: true,
    candidate: {
      line: 2,
      reference_lyric: "second line",
      candidate: { start: 2.1, end: 3.4 },
      mean_word_score: 0.71,
      min_word_score: 0.55,
    },
    applied: { ok: true, refined: { start: 2.1, end: 3.4 } },
  });
  assert.equal(accepted.status, "accepted");
  assert.equal(accepted.statusText, "Accepted");
  assert.equal(accepted.accepted, true);
  assert.equal(accepted.failed, false);
  assert.equal(accepted.lyric, "second line");
  assert.equal(accepted.rangeText, "2.100-3.400s full song");
  assert.equal(accepted.meanText, "mean score 0.710");
  assert.equal(accepted.minText, "min 0.550");

  // A failure has no candidate: its lyric/time come from the saved cue it was aligned against, and
  // there are no word scores to show.
  const failed = uiSummary({
    line: 4,
    ok: false,
    error: "alignment failed",
    cue: { text: "  the failed   line ", start: 12.5, end: 15.25 },
  });
  assert.equal(failed.status, "failed");
  assert.equal(failed.statusText, "Alignment failed");
  assert.equal(failed.failed, true);
  assert.equal(failed.accepted, false);
  assert.equal(failed.lyric, "the failed line");
  assert.equal(failed.rangeText, "12.500-15.250s full song");
  assert.equal(failed.meanText, "");
  assert.equal(failed.minText, "");
  assert.equal(failed.minScore, null);

  // Without a saved cue the failure still degrades instead of throwing.
  const bare = uiSummary({ line: 8, ok: false, error: "boom" });
  assert.equal(bare.statusText, "Alignment failed");
  assert.equal(bare.rangeText, "time range unavailable");
  assert.equal(bare.lyric, "");
});

test("the saved cue of a failed line comes from the stem's SRT", () => {
  const srt = "1\n00:00:00,500 --> 00:00:02,000\nfirst line\n\n2\n00:00:02,000 --> 00:00:03,800\nsecond line\n";
  const cue = plain(run(`timingStemSavedCue(${JSON.stringify({ timing: { srt_text: srt } })}, 2)`));
  assert.deepEqual(cue, { text: "second line", start: 2, end: 3.8 });
  assert.equal(run(`timingStemSavedCue(${JSON.stringify({ timing: { srt_text: srt } })}, 9)`), null);
  assert.equal(run(`timingStemSavedCue({}, 1)`), null);
});

test("accepted and failed details logs explain what happened without offering Accept", () => {
  const accepted = Array.from(run(`timingStemAcceptedCandidateNotice(${JSON.stringify({
    line: 2,
    ok: true,
    accepted: true,
    candidate: { line: 2, candidate: { start: 2.1, end: 3.4 }, mean_word_score: 0.71, min_word_score: 0.55 },
    applied: { ok: true, old: { start: 2.2, end: 3.8 }, refined: { start: 2.1, end: 3.4 } },
  })})`));
  assert.ok(accepted.some((line) => /accepted and applied/.test(line)));
  assert.ok(accepted.some((line) => /2\.200-3\.800s became 2\.100-3\.400s/.test(line)));
  assert.ok(accepted.some((line) => /Dismiss hides this entry/.test(line)));
  assert.ok(!accepted.some((line) => /Accept applies this candidate/.test(line)));

  const failed = Array.from(run(`timingStemFailedCandidateNotice(${JSON.stringify({
    line: 4, ok: false, error: "alignment failed", cue: { text: "the line", start: 12.5, end: 15.25 },
  })})`));
  assert.ok(failed.some((line) => /Saved cue for line 4: 12\.500-15\.250s, "the line"/.test(line)));
  assert.ok(failed.some((line) => /alignment failed/.test(line)));
  assert.ok(failed.some((line) => /nothing was applied/.test(line)));
});

test("candidate accordion: all start collapsed, one open per stem, log independent and closed by default", () => {
  const entries = [candidateEntry(2, "tok-2"), candidateEntry(5, "tok-5")];
  let state = uiSync(run(`timingStemCandidateUiState()`), "lead", entries);

  assert.equal(uiIsOpen(state, "lead", 2), false);
  assert.equal(uiIsOpen(state, "lead", 5), false);
  assert.equal(uiLogOpen(state, "lead", 2), false);
  assert.equal(uiLogOpen(state, "lead", 5), false);

  // Opening one closes the other; only one candidate is expanded per stem.
  state = uiOpen(state, "lead", 2);
  assert.equal(uiIsOpen(state, "lead", 2), true);
  state = uiOpen(state, "lead", 5);
  assert.equal(uiIsOpen(state, "lead", 2), false);
  assert.equal(uiIsOpen(state, "lead", 5), true);

  // A sibling closing itself must not clear the candidate the person just opened.
  state = uiClose(state, "lead", 2);
  assert.equal(uiIsOpen(state, "lead", 5), true);
  state = uiClose(state, "lead", 5);
  assert.equal(uiIsOpen(state, "lead", 5), false);

  // Toggle is open-then-close on the same line.
  state = uiToggle(state, "lead", 2);
  assert.equal(uiIsOpen(state, "lead", 2), true);
  state = uiToggle(state, "lead", 2);
  assert.equal(uiIsOpen(state, "lead", 2), false);

  // The log is per candidate and is not implied by, nor changed by, the accordion open state.
  state = uiSetLog(state, "lead", 5, true);
  assert.equal(uiLogOpen(state, "lead", 5), true);
  assert.equal(uiLogOpen(state, "lead", 2), false);
  state = uiOpen(state, "lead", 2);
  assert.equal(uiLogOpen(state, "lead", 5), true);
  assert.equal(uiLogOpen(state, "lead", 2), false);
  state = uiSetLog(state, "lead", 5, false);
  assert.equal(uiLogOpen(state, "lead", 5), false);

  // One open slot per stem: another stem's accordion does not close this stem's candidate.
  state = uiSync(state, "backing", [candidateEntry(1, "back-1")]);
  state = uiOpen(state, "lead", 2);
  state = uiOpen(state, "backing", 1);
  assert.equal(uiIsOpen(state, "lead", 2), true);
  assert.equal(uiIsOpen(state, "backing", 1), true);
  assert.deepEqual(Object.keys(uiStem(state, "lead").candidates).map(Number).sort((a, b) => a - b), [2, 5]);
});

test("candidate accordion state: routine renders keep it; Accept/Reject/close and a new crop reset it", () => {
  const entries = [candidateEntry(2, "tok-2"), candidateEntry(5, "tok-5")];
  let state = uiSync(run(`timingStemCandidateUiState()`), "lead", entries);
  state = uiOpen(state, "lead", 2);
  state = uiSetLog(state, "lead", 2, true);

  // A routine parent render with the same prepared crops keeps the expansion and the open log.
  state = uiSync(state, "lead", entries);
  assert.equal(uiIsOpen(state, "lead", 2), true);
  assert.equal(uiLogOpen(state, "lead", 2), true);

  // The same line replaced by a new prepared crop (new token) starts collapsed with its log closed.
  const replaced = uiSync(state, "lead", [candidateEntry(2, "tok-2-new"), candidateEntry(5, "tok-5")]);
  assert.equal(uiIsOpen(replaced, "lead", 2), false);
  assert.equal(uiLogOpen(replaced, "lead", 2), false);
  assert.equal(uiIsOpen(replaced, "lead", 5), false);

  // A log stays closed on a candidate that was never opened, even when another candidate is expanded.
  let closedLog = uiSync(run(`timingStemCandidateUiState()`), "lead", entries);
  closedLog = uiOpen(closedLog, "lead", 5);
  assert.equal(uiLogOpen(closedLog, "lead", 5), false);

  // Reject/Accept forget the line: a later candidate for it must not inherit the old expansion/log.
  const forgotten = uiForget(state, "lead", 2);
  assert.equal(uiIsOpen(forgotten, "lead", 2), false);
  assert.equal(uiLogOpen(forgotten, "lead", 2), false);
  const reappeared = uiSync(uiForget(state, "lead", 2), "lead", entries);
  assert.equal(uiIsOpen(reappeared, "lead", 2), false);
  assert.equal(uiLogOpen(reappeared, "lead", 2), false);

  // Forgetting a line that is not the open one leaves the open candidate alone.
  const other = uiForget(state, "lead", 5);
  assert.equal(uiIsOpen(other, "lead", 2), true);

  // A candidate that disappears is dropped by the next render, closing its slot.
  const pruned = uiSync(state, "lead", [candidateEntry(5, "tok-5")]);
  assert.equal(uiIsOpen(pruned, "lead", 2), false);
  assert.equal(uiLogOpen(pruned, "lead", 2), false);
  assert.deepEqual(uiStem(pruned, "lead").candidates[2], undefined);

  // Closing the panel discards the state entirely: a fresh one has nothing open.
  const fresh = plain(run(`timingStemCandidateUiState()`));
  assert.deepEqual(fresh, { stems: {} });

  // The crop token identifies the prepared candidate; the SHA is the fallback.
  assert.equal(run(`timingStemCandidateToken(${JSON.stringify({ candidate: { crop_token: " tok ", crop_sha256: "sha" } })})`), "tok");
  assert.equal(run(`timingStemCandidateToken(${JSON.stringify({ candidate: { crop_sha256: "sha" } })})`), "sha");
  assert.equal(run(`timingStemCandidateToken({})`), "");
});

test("candidate accordion state includes accepted history and failed alignments", () => {
  const acceptedEntry = candidateEntry(2, "tok-2", { accepted: true, applied: { ok: true } });
  const failedEntry = { line: 5, ok: false, error: "alignment failed", cue: { text: "line 5", start: 9, end: 12 } };
  let state = uiSync(run(`timingStemCandidateUiState()`), "lead", [acceptedEntry, failedEntry]);

  // Both are accordions: they get a slot and start collapsed with a closed log.
  assert.ok(uiStem(state, "lead").candidates[2], "accepted history is reconciled");
  assert.ok(uiStem(state, "lead").candidates[5], "failed alignment is reconciled");
  assert.equal(uiIsOpen(state, "lead", 2), false);
  assert.equal(uiIsOpen(state, "lead", 5), false);
  assert.equal(uiLogOpen(state, "lead", 5), false);

  // One open slot per stem spans all candidate kinds.
  state = uiOpen(state, "lead", 2);
  state = uiOpen(state, "lead", 5);
  assert.equal(uiIsOpen(state, "lead", 2), false);
  assert.equal(uiIsOpen(state, "lead", 5), true);

  // Accepted history keeps its expansion across a routine render because it is the same entry.
  state = uiOpen(state, "lead", 2);
  state = uiSetLog(state, "lead", 2, true);
  state = uiSync(state, "lead", [acceptedEntry, failedEntry]);
  assert.equal(uiIsOpen(state, "lead", 2), true);
  assert.equal(uiLogOpen(state, "lead", 2), true);

  // A different failure for the same line starts collapsed; the log follows it.
  const reFailed = { line: 5, ok: false, error: "a different error", cue: failedEntry.cue };
  const replacedFailure = uiSync(state, "lead", [acceptedEntry, reFailed]);
  assert.equal(uiIsOpen(replacedFailure, "lead", 5), false);
  assert.equal(uiLogOpen(replacedFailure, "lead", 5), false);
  assert.equal(uiIsOpen(replacedFailure, "lead", 2), true);

  // Dismissing (forgetting) the accepted line drops its expansion and log like any other candidate.
  const dismissed = uiForget(replacedFailure, "lead", 2);
  assert.equal(uiIsOpen(dismissed, "lead", 2), false);
  assert.equal(uiLogOpen(dismissed, "lead", 2), false);

  // A new generation / Clear / panel close resets everything, including accepted and failed slots.
  const reset = uiSync(replacedFailure, "lead", []);
  assert.deepEqual(uiStem(reset, "lead"), { openLine: 0, candidates: {} });
});

// --- Fake DOM integration: the real panel renders the candidate accordion ----------------------

// Minimal element/document used only by the panel harness below. The panel is DOM-heavy, so this
// keeps the surface to what openTimingStemsPanel actually exercises.
class PanelElement {
  constructor(tagName) {
    this.tagName = String(tagName).toUpperCase();
    this.children = [];
    this.style = { cssText: "" };
    this.dataset = {};
    this.listeners = {};
    this.ownText = "";
    this.parent = null;
    this.value = "";
    this.placeholder = "";
    this.open = false;
    this.disabled = false;
    this.checked = false;
    this.type = "";
    this.rows = 0;
  }
  append(...nodes) {
    for (const node of nodes) {
      const child = typeof node === "string"
        ? Object.assign(new PanelElement("#text"), { ownText: node })
        : node;
      child.parent = this;
      this.children.push(child);
    }
  }
  appendChild(node) { this.append(node); return node; }
  // A real browser blurs the active element when its subtree leaves the document; the fake must model
  // that or focus-restoration bugs are invisible to tests.
  detachFocusWithin() {
    const document = this.ownerDocument;
    if (!document || !document.activeElement || document.activeElement === document.body) return;
    if (this.all().includes(document.activeElement)) document.activeElement = document.body;
  }
  replaceChildren(...nodes) { this.detachFocusWithin(); this.children = []; this.append(...nodes); }
  remove() {
    this.detachFocusWithin();
    if (this.parent) this.parent.children = this.parent.children.filter((child) => child !== this);
  }
  set textContent(value) { this.children = []; this.ownText = String(value); }
  get textContent() { return this.ownText + this.children.map((child) => child.textContent).join(""); }
  get options() { return this.children.filter((child) => child.tagName === "OPTION"); }
  // Real DOM traversal fields; the fake keeps `.parent` internally and exposes both aliases.
  get parentElement() { return this.parent; }
  get parentNode() { return this.parent; }
  addEventListener(name, handler) { (this.listeners[name] ||= []).push(handler); }
  removeEventListener() {}
  // The "Timing lines" button scrolls the unified list into view; record the call instead of scrolling.
  scrollIntoView(options) { (this.ownerDocument?.scrollCalls || []).push({ element: this, options }); }
  setAttribute(name, value) { this[name] = value; }
  querySelector() { return null; }
  querySelectorAll() { return []; }
  closest() { return null; }
  // The full-song waveform maps pointer x to time through the canvas rectangle. A fixed rectangle keeps
  // that mapping deterministic in tests; getContext returns null so drawing is skipped.
  getBoundingClientRect() { return { left: 0, top: 0, right: 640, bottom: 210, width: 640, height: 210 }; }
  getContext() { return null; }
  setPointerCapture() {}
  releasePointerCapture() {}
  focus() { if (this.ownerDocument) this.ownerDocument.activeElement = this; }
  click() { return this.onclick?.(); }
  fire(name, event = {}) { for (const handler of this.listeners[name] || []) handler({ target: this, preventDefault() {}, ...event }); }
  all() { return [this, ...this.children.flatMap((child) => child.all())]; }
}

function panelDocument() {
  const body = new PanelElement("body");
  const head = new PanelElement("head");
  const document = {
    body,
    head,
    activeElement: body,
    createElement: (tag) => {
      const element = new PanelElement(tag);
      element.ownerDocument = document;
      return element;
    },
    createTextNode: (text) => Object.assign(new PanelElement("#text"), { ownText: String(text) }),
    scrollCalls: [],
    getElementById: () => null,
    addEventListener() {},
  };
  return document;
}

function panelHarness(stems, {
  failLines = [],
  gateAligns = false,
  gateApply = false,
  gatePrepare = false,
  gateSave = false,
  failCropDeletes = false,
  failApply = false,
  applyFailureMessage = "",
  failPrepare = false,
  failReview = "",
} = {}) {
  const document = panelDocument();
  const calls = [];
  const toasts = [];
  const downloads = [];
  let cropGeneration = 1;
  let failingLines = new Set(failLines.map((line) => Number(line)));
  let applyFails = Boolean(failApply);
  let applyFailure = String(applyFailureMessage || "");
  let prepareFails = Boolean(failPrepare);
  let reviewFailure = String(failReview || "");
  let reviewVersion = 0;
  const alignGates = [];
  const applyGates = [];
  const prepareGates = [];
  const saveGates = [];
  const peaksRequests = [];
  const timers = [];
  let peaksDuration = null;
  // Reload fault injection: a failing /state request, a stale /state answer for one request, or a third
  // party changing the SRT right after the save is stored.
  let stateFailures = 0;
  const stateOverrides = [];
  let revisionAfterSave = null;
  const leadStem = () => stems.find((stem) => String(stem.id) === "lead") || stems[0] || null;
  const savedCue = (line) => parseSrtCues(leadStem()?.timing?.srt_text || "")[Number(line) - 1] || null;
  const currentSrtHash = () => String(leadStem()?.timing?.srt_hash || "");
  // A candidate is always bound to the cue and revision the stem really has, so the panel's saved-cue
  // checks see the same data the real backend would.
  const candidateFor = (line) => {
    const cue = savedCue(line) || { start: 9 + line, end: 12 + line, text: `line ${line} lyrics` };
    const text = String(cue.text || `line ${line} lyrics`);
    const start = Number(cue.start);
    const end = Number(cue.end);
    return {
      stem_id: "lead",
      line,
      crop_token: `crop-${line}-${cropGeneration}`,
      crop_sha256: `sha-${line}-${cropGeneration}`,
      crop_start: 0,
      crop_end: 6,
      crop_duration_seconds: 6,
      expected_source_hash: "source-hash",
      expected_srt_hash: currentSrtHash() || "srt-hash",
      expected_cue: { index: line, start, end, text },
      reference_lyric: text,
      old: { start, end },
      candidate: { start: Math.round((start + 0.1) * 1000) / 1000, end: Math.round((end - 0.1) * 1000) / 1000 },
      words: [{ text: "line", start: start + 0.1, end: start + 0.6, score: line === 2 ? 0.31 : 0.88 }],
      mean_word_score: line === 2 ? 0.31 : 0.88,
      min_word_score: line === 2 ? 0.31 : 0.8,
      auto_acceptable: line !== 2,
      quality_reasons: line === 2 ? ["The mean word score is too low for automatic acceptance."] : [],
      payload: { segments: [{ text, words: [] }] },
    };
  };
  const prepareResponse = (line) => {
    const cue = savedCue(line);
    const text = cue ? String(cue.text || "") : `line ${line} lyrics`;
    return {
      line,
      crop_token: `rebind-${line}-${cropGeneration}`,
      crop_sha256: `rebind-sha-${line}-${cropGeneration}`,
      crop_start: 0,
      crop_end: 6,
      crop_duration_seconds: 6,
      reference_lyric: text,
      expected_cue: cue
        ? { index: line, start: cue.start, end: cue.end, text }
        : { index: line, start: 9 + line, end: 12 + line, text },
      expected_srt_hash: currentSrtHash(),
    };
  };
  // A Stable-ts candidate the backend would return for a queued crop result: prepared binding plus a
  // full-song old/candidate range, full-song words with no scores, and a crop-local payload for Accept.
  const stabletsCandidateFor = (body) => {
    const line = Number(body.line);
    const cue = savedCue(line) || { start: 9 + line, end: 12 + line, text: `line ${line} lyrics` };
    const text = String(body.reference_lyric || cue.text || `line ${line} lyrics`);
    const cropStart = Number(body.crop_start ?? 0);
    const cropEnd = Number(body.crop_end ?? 6);
    const start = Math.round((Number(cue.start) + 0.1) * 1000) / 1000;
    const end = Math.round((Number(cue.end) - 0.1) * 1000) / 1000;
    const tokens = text.split(/\s+/).filter(Boolean);
    const span = Math.max(0.001, (end - start) / Math.max(1, tokens.length));
    const words = tokens.map((token, index) => ({
      text: token,
      local_start: Math.round((start - cropStart + index * span) * 1000) / 1000,
      local_end: Math.round((start - cropStart + (index + 1) * span) * 1000) / 1000,
      start: Math.round((start + index * span) * 1000) / 1000,
      end: Math.round((start + (index + 1) * span) * 1000) / 1000,
    }));
    return {
      ok: true,
      engine: "stable-ts",
      stem_id: "lead",
      line,
      cue: { index: line, start: Number(cue.start), end: Number(cue.end), text },
      expected_cue: body.expected_cue || { index: line, start: Number(cue.start), end: Number(cue.end), text },
      reference_lyric: text,
      model_name: body.model_name || "large-v3",
      crop_start: cropStart,
      crop_end: cropEnd,
      crop_duration_seconds: Math.round((cropEnd - cropStart) * 1000) / 1000,
      crop_path: String(body.crop_path || ""),
      crop_token: String(body.crop_token || ""),
      crop_sha256: String(body.crop_sha256 || ""),
      expected_source_hash: String(body.expected_source_hash || ""),
      expected_srt_hash: String(body.expected_srt_hash || ""),
      old: { start: Number(cue.start), end: Number(cue.end) },
      candidate: { start, end },
      words,
      local_words: words.map((word) => ({ text: word.text, start: word.local_start, end: word.local_end })),
      payload: {
        engine: "stable-ts",
        segments: [{ type: "vocal", start: Math.round((start - cropStart) * 1000) / 1000, end: Math.round((end - cropStart) * 1000) / 1000, text, words: [] }],
      },
      auto_acceptable: true,
      quality_reasons: [],
      warnings: [],
      conflicts: [],
      requires_accept: true,
      applies_automatically: false,
      applied: false,
      estimated: true,
      exact: false,
    };
  };
  // The real save_lines route: refuse a stale revision, store the complete list, bump the revision,
  // and return the committed revision hash the panel keys its rebase on.
  const storeSave = (body) => {
    if (reviewFailure) throw new Error(reviewFailure);
    const stemRecord = stems.find((stem) => String(stem.id) === String(body.stem_id));
    if (!stemRecord?.timing) throw new Error("Generate timing for this stem before editing its lines.");
    if (String(body.expected_srt_hash || "") !== String(stemRecord.timing.srt_hash || "")) {
      throw new Error("The saved SRT changed while you were editing it, so the lines were not saved. Reload and edit the current SRT.");
    }
    const lines = Array.isArray(body.lines) ? body.lines : [];
    if (!lines.length) throw new Error("There are no saved timing lines to save.");
    const srtText = lines.map((line, position) => `${position + 1}\n${srtTime(line.start)} --> ${srtTime(line.end)}\n${String(line.text || "")}`).join("\n\n") + "\n";
    reviewVersion += 1;
    stemRecord.timing.srt_text = srtText;
    stemRecord.timing.srt_hash = `srt-saved-${reviewVersion}`;
    stemRecord.timing.cue_count = lines.length;
    const response = {
      ok: true,
      srt_hash: stemRecord.timing.srt_hash,
      srt_text: srtText,
      cues: lines,
      cue_count: lines.length,
      edited: true,
      manual_warnings: [],
      estimated: true,
      exact: false,
    };
    // A third party saves its own revision right after this one, before the panel reloads.
    if (revisionAfterSave) {
      stemRecord.timing.srt_text = revisionAfterSave.srt_text;
      stemRecord.timing.srt_hash = revisionAfterSave.srt_hash;
      revisionAfterSave = null;
    }
    return response;
  };
  const context = vm.createContext({
    console,
    structuredClone,
    document,
    // Export SRT is a client-side download: record the blob instead of touching a real browser.
    Blob: class MockBlob {
      constructor(parts, options = {}) {
        this.parts = parts;
        this.type = options.type;
      }
    },
    URL: {
      createObjectURL: (blob) => {
        const url = `blob:mock-${downloads.length + 1}`;
        downloads.push({ blob, url });
        return url;
      },
      revokeObjectURL: () => {},
    },
    // Playback guards are timers. Queue them so a test can decide when they fire; a queued timer that
    // is cleared simply never runs (the app's own export uses setTimeout only to revoke a blob URL).
    setTimeout: (callback) => { timers.push({ callback, cancelled: false }); return timers.length; },
    clearTimeout: (id) => {
      const timer = timers[Number(id) - 1];
      if (timer) timer.cancelled = true;
    },
    // Minimal media element for the full-song waveform: no decoding, but real play/pause/seek state and
    // event dispatch, so range playback and its guards can be exercised.
    Audio: class MockAudio extends PanelElement {
      constructor() {
        super("audio");
        this.readyState = 1;
        this.paused = true;
        this.currentTime = 0;
        // The element decodes the same stem the peaks route reports, unless a test overrides it.
        this.duration = peaksDuration === null ? 40 : Number(peaksDuration);
        this.preload = "";
        this.src = "";
      }
      setAttribute(name, value) { this[name] = value; this.attributes = { ...(this.attributes || {}), [name]: value }; }
      removeAttribute(name) { if (this.attributes) delete this.attributes[name]; }
      addEventListener(name, handler) { (this.listeners[name] ||= []).push(handler); }
      removeEventListener(name, handler) {
        this.listeners[name] = (this.listeners[name] || []).filter((entry) => entry !== handler);
      }
      fireEvent(name) {
        for (const handler of [...(this.listeners[name] || [])]) handler({ type: name, target: this });
      }
      load() { this.fireEvent("loadedmetadata"); }
      play() {
        this.paused = false;
        this.fireEvent("play");
        return Promise.resolve();
      }
      pause() {
        if (this.paused) return;
        this.paused = true;
        this.fireEvent("pause");
      }
    },
    // Stable-ts refinement runs the real ComfyUI workflow in production. The harness stubs the queue,
    // polling and parsing so the panel's prepare → transcribe → candidate flow can be exercised.
    queueWorkflowPrompt: async () => ({ prompt_id: "stablets-prompt-1" }),
    waitForText: async () => ["stable-ts timestamped result"],
    parseTimestampedLyricsOutput: () => ({
      segments: [{ type: "vocal", start: 0.1, end: 0.9, text: "line lyrics", words: [] }],
    }),
    // Stub the audio review bridge: the real panel (and its editing) is tested in timing_audio_review.cjs.
    // Here we only need its action contract so the panel's accepted-history Apply edited timing path is
    // exercised without a real Audio element or canvas.
    timingReviewCandidateSnapshot: (candidate) => JSON.parse(JSON.stringify(candidate || {})),
    createTimingAudioReviewPanel: (options = {}) => {
      const element = document.createElement("div");
      element.setAttribute("data-slot", "timing-audio-review-stub");
      const apply = document.createElement("button");
      apply.textContent = "Apply edited timing";
      apply.onclick = () => {
        const edited = JSON.parse(JSON.stringify(options.candidate || {}));
        edited.candidate = {
          start: Number(edited.candidate?.start),
          end: Math.round((Number(edited.candidate?.end) + 0.2) * 1000) / 1000,
        };
        if (typeof options.onApplyEdited === "function") options.onApplyEdited(edited);
        else if (typeof options.onAccept === "function") options.onAccept(edited);
      };
      const accept = document.createElement("button");
      accept.textContent = "Accept reviewed candidate";
      accept.onclick = () => { if (typeof options.onAccept === "function") options.onAccept(options.candidate); };
      element.append(apply, accept);
      return {
        element,
        destroy() {},
        detach() {},
        isDestroyed: () => false,
        isReadOnly: () => false,
        isAcceptedHistory: () => options.acceptedHistory === true,
        getCandidate: () => options.candidate,
      };
    },
    postJson: async (url, body) => {
      calls.push({ url, body });
      if (url.endsWith("/workflow_runner/build_timestamped_transcribe_prompt")) {
        return { prompt: { stub: true }, audio_path: body?.audio_path };
      }
      if (url.endsWith("/timing_stems/refine_stablets_candidate")) {
        const line = Number(body.line);
        if (failingLines.has(line)) throw new Error(`refinement failed for line ${line}`);
        return stabletsCandidateFor(body);
      }
      if (url.endsWith("/timing_stems/state")) {
        if (stateFailures > 0) {
          stateFailures -= 1;
          throw new Error("The timing state could not be loaded.");
        }
        const override = stateOverrides.shift();
        const responseStems = override
          ? stems.map((stem) => (String(stem.id) === String(override.stem_id || "lead")
            ? { ...stem, timing: { ...stem.timing, srt_text: override.srt_text, srt_hash: override.srt_hash } }
            : stem))
          : stems;
        return { stems: responseStems, whisperx: { available: true, version: "3.8.6", model: "large-v3", device: "cpu" }, available_sources: [], approval: null };
      }
      if (url.endsWith("/timing_stems/refine_whisperx")) {
        const line = Number(body.line);
        if (failingLines.has(line)) throw new Error(`alignment failed for line ${line}`);
        const candidate = candidateFor(line);
        if (gateAligns) {
          return new Promise((resolve) => {
            alignGates.push({ line, resolve: () => resolve(candidate) });
          });
        }
        return candidate;
      }
      if (url.endsWith("/timing_stems/refine_prepare")) {
        const line = Number(body.line);
        if (prepareFails) throw new Error(`prepare failed for line ${line}`);
        // Gate the response so a test can change the saved cue while the prepare is in flight.
        if (gatePrepare) {
          return new Promise((resolve) => {
            prepareGates.push({ line, resolve: () => resolve(prepareResponse(line)) });
          });
        }
        return prepareResponse(line);
      }
      if (url.endsWith("/timing_stems/refine_apply")) {
        const line = Number(body.line);
        if (applyFails) throw new Error(applyFailure || `apply failed for line ${line}`);
        const cue = savedCue(line) || { start: 9 + line, end: 12 + line };
        const segments = Array.isArray(body?.payload?.segments) ? body.payload.segments : [];
        const cropStart = Number(body?.crop_start || 0);
        const starts = segments.map((segment) => Number(segment?.start) + cropStart).filter((value) => Number.isFinite(value));
        const ends = segments.map((segment) => Number(segment?.end) + cropStart).filter((value) => Number.isFinite(value));
        const hasTimes = starts.length > 0 && ends.length > 0;
        const refined = hasTimes
          ? { start: Math.round(Math.min(...starts) * 1000) / 1000, end: Math.round(Math.max(...ends) * 1000) / 1000 }
          : { start: 9.1 + line, end: 11.9 + line };
        const result = {
          ok: true,
          line,
          old: { start: Number(cue.start), end: Number(cue.end) },
          refined,
          warnings: [],
          conflicts: [],
        };
        // Stable-ts candidates carry crop-local times, so the real writer would move this saved line. Keep
        // the stem's SRT text in step (the hash is unchanged because several tests assert its revision) so
        // accepted-history editing compares its committed range against the current saved cue.
        if (hasTimes) {
          const stemRecord = leadStem();
          const cues = parseSrtCues(stemRecord?.timing?.srt_text || "");
          if (cues[line - 1]) {
            cues[line - 1].start = refined.start;
            cues[line - 1].end = refined.end;
            stemRecord.timing.srt_text = cues
              .map((item, index) => `${index + 1}\n${srtTime(item.start)} --> ${srtTime(item.end)}\n${String(item.text || "")}`)
              .join("\n\n") + "\n";
          }
        }
        if (gateApply) {
          return new Promise((resolve) => {
            applyGates.push({ line, body, resolve: () => resolve(result) });
          });
        }
        return result;
      }
      if (url.endsWith("/timing_stems/save_lines")) {
        if (gateSave) {
          return new Promise((resolve, reject) => {
            saveGates.push({
              body,
              resolve: () => {
                try {
                  resolve(storeSave(body));
                } catch (error) {
                  reject(error);
                }
              },
              reject: (message) => reject(new Error(String(message))),
            });
          });
        }
        return storeSave(body);
      }
      if (url.endsWith("/timing_stems/review_crop/delete")) {
        if (failCropDeletes) throw new Error("crop delete failed");
        return { ok: true, deleted: true };
      }
      // Full-song waveform peaks for the visual editor. A deterministic ramp is enough: the panel only
      // draws them, and the pure window/slice mapping is tested in timing_visual_editor.cjs.
      if (url.endsWith("/timing_stems/stem_peaks")) {
        peaksRequests.push(body);
        // ``peaksDuration`` lets a test model a decoded stem that differs from the saved metadata.
        const duration = peaksDuration === null ? Number(leadStem()?.duration_seconds || 40) : Number(peaksDuration);
        const peaks = Array.from({ length: 400 }, (_, index) => Math.abs(Math.sin(index / 7)) * 0.9);
        return { ok: true, peaks, duration, sample_rate: 44100, channels: 2 };
      }
      throw new Error(`unexpected POST ${url}`);
    },
    toast: (message, isError) => toasts.push({ message: String(message), isError: Boolean(isError) }),
    makeButton: (label) => { const button = document.createElement("button"); button.textContent = label; return button; },
    makeInput: (value = "", type = "text") => { const input = document.createElement("input"); input.type = type; input.value = value; return input; },
    makeSelect: (options = [], value = "") => {
      const select = document.createElement("select");
      for (const option of options) {
        const element = document.createElement("option");
        element.value = String(option?.value ?? option?.label ?? option);
        element.textContent = String(option?.label ?? option?.value ?? option);
        select.append(element);
      }
      select.value = value;
      return select;
    },
    makeCheckbox: (label, checked = false) => {
      const wrapper = document.createElement("label");
      const input = document.createElement("input");
      input.type = "checkbox";
      input.checked = Boolean(checked);
      input.labelText = String(label || "");
      wrapper.append(input);
      wrapper.labelText = String(label || "");
      return { wrapper, input };
    },
    makeField: (label, control) => { const wrapper = document.createElement("label"); wrapper.append(control); return wrapper; },
  });
  // The full-song visual editor is a separate module; the panel imports it, and the harness evaluates
  // modules as plain scripts, so it has to be loaded before the panel that calls it.
  vm.runInContext(readBuilderModule("timing_visual_editor.mjs"), context);
  vm.runInContext(readBuilderModule("timing_stems.mjs"), context);
  return {
    context,
    document,
    calls,
    toasts,
    peaksRequests,
    // Tick a saved line's selection checkbox through its own change handler. Every change re-renders,
    // so each box is looked up again after the previous one was replaced.
    selectLines: (lines) => {
      for (const number of Array.isArray(lines) ? lines : [lines]) {
        const box = document.body.all().find((element) => element.tagName === "INPUT"
          && element["aria-label"] === `Select line ${number} for refinement`);
        if (!box) throw new Error(`line ${number} has no selection checkbox`);
        box.checked = true;
        box.fire("change");
      }
    },
    nextCropGeneration: (value) => { cropGeneration = value; },
    // Decoded stem duration the peaks route should report (null keeps the stem's own duration).
    setPeaksDuration: (value) => { peaksDuration = value === null ? null : Number(value); },
    // Run queued setTimeout callbacks now (playback guards). Returns how many ran.
    runTimers: () => {
      let ran = 0;
      for (const timer of timers.splice(0)) {
        if (timer.cancelled) continue;
        timer.callback();
        ran += 1;
      }
      return ran;
    },
    setFailLines: (lines) => { failingLines = new Set((Array.isArray(lines) ? lines : []).map((line) => Number(line))); },
    setApplyFails: (value) => { applyFails = Boolean(value); },
    setApplyFailureMessage: (value) => { applyFailure = String(value || ""); },
    setPrepareFails: (value) => { prepareFails = Boolean(value); },
    setReviewFailure: (value) => { reviewFailure = String(value || ""); },
    pendingAlignLines: () => alignGates.map((gate) => gate.line),
    releaseAlign: (line) => {
      const index = alignGates.findIndex((gate) => gate.line === Number(line));
      if (index < 0) return false;
      const [gate] = alignGates.splice(index, 1);
      gate.resolve();
      return true;
    },
    pendingApplyLines: () => applyGates.map((gate) => gate.line),
    releaseApply: (line) => {
      const index = applyGates.findIndex((gate) => gate.line === Number(line));
      if (index < 0) return false;
      const [gate] = applyGates.splice(index, 1);
      gate.resolve();
      return true;
    },
    pendingPrepareLines: () => prepareGates.map((gate) => gate.line),
    releasePrepare: (line) => {
      const index = prepareGates.findIndex((gate) => Number(gate.line) === Number(line));
      if (index < 0) return false;
      const [gate] = prepareGates.splice(index, 1);
      gate.resolve();
      return true;
    },
    failStateOnce: () => { stateFailures += 1; },
    setNextStateTiming: (timing) => { stateOverrides.push(timing); },
    setRevisionAfterSave: (timing) => { revisionAfterSave = timing; },
    pendingSaveCalls: () => saveGates.map((gate) => gate.body),
    releaseSave: () => {
      const [gate] = saveGates.splice(0, 1);
      if (!gate) return false;
      gate.resolve();
      return true;
    },
    rejectSave: (message) => {
      const [gate] = saveGates.splice(0, 1);
      if (!gate) return false;
      gate.reject(message || "save failed");
      return true;
    },
    cropDeleteCalls: () => calls.filter((call) => call.url.endsWith("/timing_stems/review_crop/delete")),
    downloads: () => downloads,
  };
}

const flush = () => new Promise((resolve) => setImmediate(resolve));

test("panel renders candidate accordions collapsed, one-open, with an independent default-collapsed log", async () => {
  const stem = {
    id: "lead",
    label: "Lead vocal",
    role: "lead_vocal",
    file_path: "C:/project/vocals.wav",
    source_hash: "source-hash",
    duration_seconds: 40,
    review_status: "needs_review",
    timing: { cue_count: 2, srt_exists: true, model_name: "large-v3", srt_text: "1\n00:00:01,000 --> 00:00:02,000\nline 1 lyrics\n\n2\n00:00:03,000 --> 00:00:04,000\nline 2 lyrics\n" },
  };
  const harness = panelHarness([stem]);
  const panel = harness.context.openTimingStemsPanel({ projectFolder: () => "C:/project" });
  await flush();

  const all = () => harness.document.body.all();
  const findButton = (label) => all().find((element) => element.tagName === "BUTTON" && element.textContent === label);
  const candidateDetails = () => all().filter((element) => element.tagName === "DETAILS" && element.className === "vrgdg-timing-candidate");
  const byLine = (line) => candidateDetails().find((element) => element.dataset.candidateLine === String(line));
  const logOf = (details) => details.all().find((element) => element.tagName === "DETAILS" && element.className === "vrgdg-timing-log");

  // Get real candidates through the panel's own WhisperX flow.
  const engine = all().find((element) => element.tagName === "SELECT" && element.children.some((option) => option.value === "whisperx"));
  engine.value = "whisperx";
  engine.fire("change");
  harness.selectLines([1, 2]);
  findButton("Refine selected").click();
  await flush();

  assert.equal(candidateDetails().length, 2);
  for (const details of candidateDetails()) {
    assert.equal(details.open, false, "every candidate starts collapsed");
    assert.equal(logOf(details).open, false, "the alignment log starts collapsed");
  }

  // Collapsed titles carry line, lyric, full-song range, word scores and the held indicator.
  const summaryOf = (details) => details.children[0];
  const first = byLine(1);
  assert.match(summaryOf(first).all().find((element) => element.className === "vrgdg-timing-candidate-line").textContent, /^Line 1$/);
  assert.match(summaryOf(first).textContent, /line 1 lyrics/);
  assert.match(summaryOf(first).textContent, /1\.100-1\.900s full song/);
  assert.match(summaryOf(first).textContent, /mean score 0\.880/);
  assert.match(summaryOf(first).textContent, /min 0\.800/);
  assert.match(summaryOf(byLine(2)).textContent, /Review suggested/);
  assert.match(summaryOf(first).textContent, /Ready to accept/);
  assert.doesNotMatch(summaryOf(first).textContent, /Review suggested|held/i);

  // Opening one closes the other in place; no re-render, so the element identities are unchanged.
  const firstDetails = byLine(1);
  const secondDetails = byLine(2);
  secondDetails.open = true;
  secondDetails.fire("toggle");
  firstDetails.open = true;
  firstDetails.fire("toggle");
  assert.equal(secondDetails.open, false);
  assert.equal(firstDetails.open, true);
  assert.equal(byLine(1), firstDetails, "toggling does not rebuild the panel");

  // The log opens independently, without a re-render and without touching the other candidate's log.
  const firstLog = logOf(firstDetails);
  firstLog.open = true;
  firstLog.fire("toggle");
  assert.equal(logOf(firstDetails).open, true);
  assert.equal(logOf(secondDetails).open, false);
  assert.equal(byLine(1), firstDetails, "opening the log does not rebuild the panel");

  // A routine parent render keeps the expansion and the open log.
  await panel.reload();
  await flush();
  assert.equal(byLine(1).open, true);
  assert.equal(byLine(2).open, false);
  assert.equal(logOf(byLine(1)).open, true);
  assert.equal(logOf(byLine(2)).open, false);

  // A new prepared crop for the same lines replaces the candidates and starts collapsed again.
  harness.nextCropGeneration(2);
  harness.selectLines([1, 2]);
  findButton("Refine selected").click();
  await flush();
  assert.equal(candidateDetails().length, 2);
  assert.equal(byLine(1).open, false, "a replaced crop starts collapsed");
  assert.equal(logOf(byLine(1)).open, false, "a replaced crop starts with its log collapsed");
  assert.equal(byLine(2).open, false);

  // Reject removes the candidate for that line and re-renders without it.
  const reject = byLine(2).all().find((element) => element.tagName === "BUTTON" && element.textContent === "Reject candidate");
  reject.click();
  await flush();
  assert.equal(byLine(2), undefined);
  assert.equal(candidateDetails().length, 1);
  assert.ok(harness.toasts.some((entry) => /Discarded the WhisperX candidate for line 2/.test(entry.message)));

  panel.close();
});

test("panel keeps accepted candidates as history and renders failed alignments as accordions", async () => {
  const stem = {
    id: "lead",
    label: "Lead vocal",
    role: "lead_vocal",
    file_path: "C:/project/vocals.wav",
    source_hash: "source-hash",
    duration_seconds: 40,
    review_status: "needs_review",
    timing: { cue_count: 3, srt_exists: true, model_name: "large-v3", srt_text: "1\n00:00:01,000 --> 00:00:02,000\nline 1 lyrics\n\n2\n00:00:03,000 --> 00:00:04,000\nline 2 lyrics\n\n3\n00:00:05,000 --> 00:00:06,000\nline 3 lyrics\n" },
  };
  const harness = panelHarness([stem], { failLines: [3] });
  const panel = harness.context.openTimingStemsPanel({ projectFolder: () => "C:/project" });
  await flush();

  const all = () => harness.document.body.all();
  const findButton = (label) => all().find((element) => element.tagName === "BUTTON" && element.textContent === label);
  const candidateDetails = () => all().filter((element) => element.tagName === "DETAILS" && element.className === "vrgdg-timing-candidate");
  const byLine = (line) => candidateDetails().find((element) => element.dataset.candidateLine === String(line));
  const logOf = (details) => details.all().find((element) => element.tagName === "DETAILS" && element.className === "vrgdg-timing-log");
  const buttonIn = (details, label) => details.all().find((element) => element.tagName === "BUTTON" && element.textContent === label);
  const summaryOf = (details) => details.children[0];
  const applyCalls = () => harness.calls.filter((call) => call.url.endsWith("/timing_stems/refine_apply"));
  const prepareCalls = () => harness.calls.filter((call) => call.url.endsWith("/timing_stems/refine_prepare"));

  const engine = all().find((element) => element.tagName === "SELECT" && element.children.some((option) => option.value === "whisperx"));
  engine.value = "whisperx";
  engine.fire("change");
  harness.selectLines([1, 2, 3]);
  findButton("Refine selected").click();
  await flush();

  // Pending, held and failed lines are all accordions.
  assert.equal(candidateDetails().length, 3);
  assert.match(summaryOf(byLine(1)).textContent, /Ready to accept/);
  assert.match(summaryOf(byLine(2)).textContent, /Review suggested/);
  assert.match(summaryOf(byLine(3)).textContent, /Alignment failed/);
  assert.doesNotMatch(summaryOf(byLine(3)).textContent, /mean score|min 0\./);

  // The failed card has Dismiss and a default-collapsed error log; no audio review and no Accept.
  assert.ok(buttonIn(byLine(3), "Dismiss"));
  assert.equal(buttonIn(byLine(3), "Review audio"), undefined);
  assert.equal(buttonIn(byLine(3), "Accept candidate"), undefined);
  const failedDetails = byLine(3);
  const failedLog = logOf(failedDetails);
  assert.equal(failedDetails.open, false, "a failed accordion starts collapsed");
  assert.equal(failedLog.open, false, "the failed log starts collapsed");
  failedLog.open = true;
  failedLog.fire("toggle");
  assert.match(failedLog.textContent, /alignment failed for line 3/);
  assert.equal(byLine(3), failedDetails, "opening the failed log does not rebuild the panel");

  // Expand the pending candidate first: an accepted entry may stay expanded showing "Accepted".
  const firstDetails = byLine(1);
  firstDetails.open = true;
  firstDetails.fire("toggle");

  // Accept line 1: it stays as accepted history. Nobody else is prepared: line 2 is only marked as
  // needing re-preparation, which removes the old one-prepare-per-sibling (O(n²)) behaviour.
  buttonIn(byLine(1), "Accept candidate").click();
  await flush();
  assert.equal(applyCalls().length, 1);
  assert.equal(applyCalls()[0].body.line, 1);
  assert.deepEqual(prepareCalls().map((call) => call.body.line), [], "no sibling is prepared during Accept");
  const acceptedDetails = byLine(1);
  assert.ok(acceptedDetails, "the accepted candidate stays in the store");
  assert.equal(acceptedDetails.open, true, "the accepted entry stays expanded");
  assert.match(summaryOf(acceptedDetails).textContent, /Accepted/);
  assert.equal(buttonIn(acceptedDetails, "Accept candidate"), undefined);
  assert.equal(buttonIn(acceptedDetails, "Reject candidate"), undefined);
  assert.ok(buttonIn(acceptedDetails, "Review audio"));
  assert.ok(buttonIn(acceptedDetails, "Dismiss"));
  assert.equal(logOf(acceptedDetails).open, false, "the accepted log stays default-collapsed");
  assert.match(logOf(acceptedDetails).textContent, /accepted and applied/);
  // Line 2 is still pending/held, now marked as needing a re-prepare when it is accepted.
  assert.match(summaryOf(byLine(2)).textContent, /Needs re-prepare/);
  assert.match(byLine(2).textContent, /will re-prepare this line once/);
  assert.equal(applyCalls().length, 1);

  // Dismiss hides accepted history only: no second apply, no timing mutation, no re-preparation.
  buttonIn(acceptedDetails, "Dismiss").click();
  await flush();
  assert.equal(byLine(1), undefined);
  assert.equal(applyCalls().length, 1);
  assert.deepEqual(prepareCalls().map((call) => call.body.line), [], "dismissing accepted history never prepares");
  assert.ok(harness.toasts.some((entry) => /Hid the accepted candidate history for line 1/.test(entry.message)));

  // A failed alignment dismisses just as cleanly, with nothing applied.
  buttonIn(byLine(3), "Dismiss").click();
  await flush();
  assert.equal(byLine(3), undefined);
  assert.equal(applyCalls().length, 1);
  assert.ok(harness.toasts.some((entry) => /Dismissed the failed alignment for line 3/.test(entry.message)));

  panel.close();
});

test("auto accept replaces a stale failed entry, then a stale pending entry, with accepted history", async () => {
  const stem = {
    id: "lead",
    label: "Lead vocal",
    role: "lead_vocal",
    file_path: "C:/project/vocals.wav",
    source_hash: "source-hash",
    duration_seconds: 40,
    review_status: "needs_review",
    timing: { cue_count: 3, srt_exists: true, model_name: "large-v3", srt_text: "1\n00:00:01,000 --> 00:00:02,000\nline 1 lyrics\n\n2\n00:00:03,000 --> 00:00:04,000\nline 2 lyrics\n\n3\n00:00:05,000 --> 00:00:06,000\nline 3 lyrics\n" },
  };
  const harness = panelHarness([stem], { failLines: [1] });
  const panel = harness.context.openTimingStemsPanel({ projectFolder: () => "C:/project" });
  await flush();

  const all = () => harness.document.body.all();
  const findButton = (label) => all().find((element) => element.tagName === "BUTTON" && element.textContent === label);
  const autoAcceptInput = () => all().find((element) => element.tagName === "INPUT"
    && element.type === "checkbox"
    && element.labelText === "Auto-accept quality-passing WhisperX candidates after getting them");
  const candidateDetails = () => all().filter((element) => element.tagName === "DETAILS" && element.className === "vrgdg-timing-candidate");
  const byLine = (line) => candidateDetails().find((element) => element.dataset.candidateLine === String(line));
  const summaryOf = (details) => details.children[0];
  const applyCalls = () => harness.calls.filter((call) => call.url.endsWith("/timing_stems/refine_apply"));
  const setAutoAccept = (value) => {
    const input = autoAcceptInput();
    input.checked = value;
    input.fire("change");
  };

  const engine = all().find((element) => element.tagName === "SELECT" && element.children.some((option) => option.value === "whisperx"));
  engine.value = "whisperx";
  engine.fire("change");

  // Run 1: the align fails, leaving a failed entry on line 1.
  setAutoAccept(true);
  harness.selectLines([1]);
  findButton("Refine selected").click();
  await flush();
  assert.equal(byLine(1).dataset.status, "failed");
  assert.match(summaryOf(byLine(1)).textContent, /Alignment failed/);
  assert.equal(applyCalls().length, 0);

  // Run 2: the retry succeeds. The fresh candidate replaces the failed entry before the accept, so the
  // accepted entry is recorded instead of the stale failure staying on screen.
  harness.setFailLines([]);
  findButton("Refine selected").click();
  await flush();
  assert.equal(byLine(1).dataset.status, "accepted");
  assert.match(summaryOf(byLine(1)).textContent, /Accepted/);
  assert.doesNotMatch(summaryOf(byLine(1)).textContent, /Alignment failed/);
  assert.equal(applyCalls().length, 1);
  assert.equal(applyCalls()[0].body.line, 1);

  // Run 3: a manual batch replaces the accepted entry with a pending candidate.
  setAutoAccept(false);
  harness.nextCropGeneration(2);
  findButton("Refine selected").click();
  await flush();
  assert.equal(byLine(1).dataset.status, "pending");
  assert.match(summaryOf(byLine(1)).textContent, /Ready to accept/);

  // Run 4: a successful auto accept replaces that pending entry with accepted history too.
  setAutoAccept(true);
  findButton("Refine selected").click();
  await flush();
  assert.equal(byLine(1).dataset.status, "accepted");
  assert.doesNotMatch(summaryOf(byLine(1)).textContent, /Ready to accept/);
  assert.equal(applyCalls().length, 2);
  assert.equal(applyCalls()[1].body.line, 1);

  panel.close();
});

test("candidate actions are blocked while a WhisperX collection is running", async () => {
  const stem = {
    id: "lead",
    label: "Lead vocal",
    role: "lead_vocal",
    file_path: "C:/project/vocals.wav",
    source_hash: "source-hash",
    duration_seconds: 40,
    review_status: "needs_review",
    timing: { cue_count: 3, srt_exists: true, model_name: "large-v3", srt_text: "1\n00:00:01,000 --> 00:00:02,000\nline 1 lyrics\n\n2\n00:00:03,000 --> 00:00:04,000\nline 2 lyrics\n\n3\n00:00:05,000 --> 00:00:06,000\nline 3 lyrics\n" },
  };
  const harness = panelHarness([stem], { gateAligns: true });
  const panel = harness.context.openTimingStemsPanel({ projectFolder: () => "C:/project" });
  await flush();

  const all = () => harness.document.body.all();
  const findButton = (label) => all().find((element) => element.tagName === "BUTTON" && element.textContent === label);
  const candidateDetails = () => all().filter((element) => element.tagName === "DETAILS" && element.className === "vrgdg-timing-candidate");
  const byLine = (line) => candidateDetails().find((element) => element.dataset.candidateLine === String(line));
  const buttonIn = (details, label) => details.all().find((element) => element.tagName === "BUTTON" && element.textContent === label);
  const applyCalls = () => harness.calls.filter((call) => call.url.endsWith("/timing_stems/refine_apply"));

  const engine = all().find((element) => element.tagName === "SELECT" && element.children.some((option) => option.value === "whisperx"));
  engine.value = "whisperx";
  engine.fire("change");
  harness.selectLines([1]);
  findButton("Refine selected").click();
  await flush();
  assert.deepEqual(harness.pendingAlignLines(), [1], "the first align is gated");
  harness.releaseAlign(1);
  await flush();
  assert.ok(byLine(1), "the first candidate is installed");

  // Start a second collection for the same line and hold it in flight.
  findButton("Refine selected").click();
  await flush();
  assert.deepEqual(harness.pendingAlignLines(), [1], "the second align is in flight");

  // Candidate actions are disabled, and a synthetic click (which ignores `disabled`) still refuses.
  const blockedAccept = buttonIn(byLine(1), "Accept candidate");
  assert.equal(blockedAccept.disabled, true, "Accept is disabled while collecting");
  blockedAccept.click();
  await flush();
  assert.equal(applyCalls().length, 0, "a click during collection cannot accept");

  const blockedDismiss = buttonIn(byLine(1), "Reject candidate");
  assert.equal(blockedDismiss.disabled, true, "Reject is disabled while collecting");
  blockedDismiss.click();
  await flush();
  assert.ok(byLine(1), "a click during collection cannot remove the entry");

  const blockedReview = buttonIn(byLine(1), "Review audio");
  assert.equal(blockedReview.disabled, true, "Review is disabled while collecting");

  // Once the batch finishes, the entry can be acted on again.
  harness.releaseAlign(1);
  await flush();
  const after = buttonIn(byLine(1), "Accept candidate");
  assert.equal(after.disabled, false, "the action unlocks after the collection ends");
  after.click();
  await flush();
  assert.equal(applyCalls().length, 1, "accept works after the collection ends");

  panel.close();
});

// --- One per-stem operation guard --------------------------------------------------------------------

test("one per-stem operation guard serializes generate, collect, refine, accept and clear", () => {
  const guard = (code) => plain(run(code));
  let state = guard("timingStemOperationGuard()");
  assert.deepEqual(state, { clear: false, stems: {} });

  const collected = plain(run(`timingStemBeginOperation(${JSON.stringify(state)}, "lead", "collect", { line: 0 })`));
  assert.equal(collected.ok, true);
  state = collected.state;
  assert.deepEqual(plain(run(`timingStemOperationFor(${JSON.stringify(state)}, "lead")`)), { kind: "collect", line: 0 });

  // Generate refuses while a collection is in flight; another collection refuses too.
  const generate = plain(run(`timingStemBeginOperation(${JSON.stringify(state)}, "lead", "generate")`));
  assert.equal(generate.ok, false);
  assert.match(generate.reason, /collection/i);
  assert.equal(plain(run(`timingStemBeginOperation(${JSON.stringify(state)}, "lead", "collect")`)).ok, false);

  // The guard is per stem: another stem may start its own operation.
  const backing = plain(run(`timingStemBeginOperation(${JSON.stringify(state)}, "backing", "accept", { line: 4 })`));
  assert.equal(backing.ok, true);
  state = backing.state;

  // Clear is project-wide and refuses while any stem is busy.
  const clearWhileBusy = plain(run(`timingStemBeginClear(${JSON.stringify(state)})`));
  assert.equal(clearWhileBusy.ok, false);
  assert.match(clearWhileBusy.reason, /Cannot clear Timing Stems while/);

  // Generate vs Accept is refused in both directions.
  const accepting = plain(run(`timingStemBeginOperation(${JSON.stringify(state)}, "backing", "generate")`));
  assert.equal(accepting.ok, false);
  assert.match(accepting.reason, /being accepted/);
  state = plain(run(`timingStemEndOperation(${JSON.stringify(state)}, "backing")`));
  state = plain(run(`timingStemEndOperation(${JSON.stringify(state)}, "lead")`));
  assert.deepEqual(plain(run(`timingStemOperationFor(${JSON.stringify(state)}, "lead")`)), null);
  assert.equal(run(`timingStemOperationBusy(${JSON.stringify(state)})`), false);

  // Clear now starts, and every new operation (including generation and Accept) refuses while clearing.
  const clear = plain(run(`timingStemBeginClear(${JSON.stringify(state)})`));
  assert.equal(clear.ok, true);
  state = clear.state;
  const generateWhileClear = plain(run(`timingStemBeginOperation(${JSON.stringify(state)}, "lead", "generate")`));
  assert.equal(generateWhileClear.ok, false);
  assert.match(generateWhileClear.reason, /being cleared/);
  assert.equal(plain(run(`timingStemBeginOperation(${JSON.stringify(state)}, "lead", "accept", { line: 1 })`)).ok, false);
  assert.equal(plain(run(`timingStemBeginClear(${JSON.stringify(state)})`)).ok, false);
  state = plain(run(`timingStemEndClear(${JSON.stringify(state)})`));
  assert.equal(run(`timingStemOperationBusy(${JSON.stringify(state)})`), false);
});

test("rebind marks exclude accepted history, failures and already-marked candidates", () => {
  const marks = plain(run(`timingStemRebindMarks([
    { line: 1, ok: true, candidate: { line: 1, crop_token: "pending" } },
    { line: 2, ok: true, accepted: true, candidate: { line: 2, crop_token: "history" } },
    { line: 3, ok: false, error: "alignment failed" },
    { line: 4, ok: true, needsRebind: true, candidate: { line: 4, crop_token: "already" } },
  ])`));
  assert.equal(marks.length, 1);
  assert.equal(marks[0].line, 1);
  assert.equal(marks[0].entry.needsRebind, true);
  assert.equal(marks[0].expectedEntry.candidate.crop_token, "pending");
});

test("the crop-delete request carries only manifest bindings, and is absent without a valid binding", () => {
  const request = plain(run(`timingStemCropDeleteRequest({
    projectFolder: "C:/project", stemId: "lead", line: 3,
    candidate: { crop_token: "abc", crop_sha256: "f".repeat(64), line: 3 },
  })`));
  assert.deepEqual(request, {
    project_folder: "C:/project",
    stem_id: "lead",
    line: 3,
    crop_token: "abc",
    crop_sha256: "f".repeat(64),
  });
  assert.equal(run(`timingStemCropDeleteRequest({ projectFolder: "p", stemId: "lead", line: 3, candidate: { crop_sha256: "f" } })`), null);
  assert.equal(run(`timingStemCropDeleteRequest({ projectFolder: "p", stemId: "lead", line: 3, candidate: { crop_token: "a" } })`), null);
  assert.equal(run(`timingStemCropDeleteRequest({ projectFolder: "", stemId: "lead", line: 3, candidate: { crop_token: "a", crop_sha256: "f" } })`), null);
  assert.equal(run(`timingStemCropDeleteRequest({ projectFolder: "p", stemId: "lead", line: 0, candidate: { crop_token: "a", crop_sha256: "f" } })`), null);
});

// --- Panel: lazy rebind, operation guard, crop cleanup, disclosures, dialog --------------------------

const srtSeconds = (value) => {
  const match = String(value || "").trim().match(/^(\d+):(\d{2}):(\d{2})[,.](\d{1,3})$/);
  if (!match) return NaN;
  const millis = Number(String(match[4] || "0").padEnd(3, "0").slice(0, 3));
  return Number(match[1]) * 3600 + Number(match[2]) * 60 + Number(match[3]) + millis / 1000;
};

// Same blocks the module parses, so the fake routes can answer with the stem's real saved cue.
const parseSrtCues = (text) => String(text || "").replace(/\r\n?/g, "\n").trim()
  .split(/\n{2,}/).filter((block) => block.trim())
  .map((block) => {
    const lines = block.split("\n").map((line) => line.trim()).filter(Boolean);
    const timingIndex = lines.findIndex((line) => line.includes("-->"));
    if (timingIndex < 0) return null;
    const [left, right] = lines[timingIndex].split("-->");
    return { start: srtSeconds(left), end: srtSeconds(right), text: lines.slice(timingIndex + 1).join(" ") };
  })
  .filter(Boolean);

const srtTime = (seconds) => {
  const totalMs = Math.max(0, Math.round(Number(seconds || 0) * 1000));
  const ms = String(totalMs % 1000).padStart(3, "0");
  const total = Math.floor(totalMs / 1000);
  const sec = String(total % 60).padStart(2, "0");
  const min = String(Math.floor(total / 60) % 60).padStart(2, "0");
  const hours = String(Math.floor(total / 3600)).padStart(2, "0");
  return `${hours}:${min}:${sec},${ms}`;
};

function stemFixture(extraTiming = {}) {
  return {
    id: "lead",
    label: "Lead vocal",
    role: "lead_vocal",
    file_path: "C:/project/vocals.wav",
    source_hash: "source-hash",
    duration_seconds: 40,
    review_status: "needs_review",
    timing: {
      cue_count: 3,
      srt_exists: true,
      model_name: "large-v3",
      srt_text: "1\n00:00:01,000 --> 00:00:02,000\nline 1 lyrics\n\n2\n00:00:03,000 --> 00:00:04,000\nline 2 lyrics\n\n3\n00:00:05,000 --> 00:00:06,000\nline 3 lyrics\n",
      srt_hash: "srt-rev-1",
      ...extraTiming,
    },
  };
}

test("only the accepted line is prepared once when it needs a rebind; siblings are only marked", async () => {
  const harness = panelHarness([stemFixture()]);
  const panel = harness.context.openTimingStemsPanel({ projectFolder: () => "C:/project" });
  await flush();

  const all = () => harness.document.body.all();
  const findButton = (label) => all().find((element) => element.tagName === "BUTTON" && element.textContent === label);
  const candidateDetails = () => all().filter((element) => element.tagName === "DETAILS" && element.className === "vrgdg-timing-candidate");
  const byLine = (line) => candidateDetails().find((element) => element.dataset.candidateLine === String(line));
  const buttonIn = (details, label) => details.all().find((element) => element.tagName === "BUTTON" && element.textContent === label);
  const summaryOf = (details) => details.children[0];
  const applyCalls = () => harness.calls.filter((call) => call.url.endsWith("/timing_stems/refine_apply"));
  const prepareCalls = () => harness.calls.filter((call) => call.url.endsWith("/timing_stems/refine_prepare"));

  const engine = all().find((element) => element.tagName === "SELECT" && element.children.some((option) => option.value === "whisperx"));
  engine.value = "whisperx";
  engine.fire("change");
  harness.selectLines([1, 2]);
  findButton("Refine selected").click();
  await flush();

  // Accept line 1: line 2 is marked, nothing is prepared for it.
  buttonIn(byLine(1), "Accept candidate").click();
  await flush();
  assert.equal(applyCalls().length, 1);
  assert.deepEqual(prepareCalls(), []);
  assert.match(summaryOf(byLine(2)).textContent, /Needs re-prepare/);
  assert.ok(harness.toasts.some((entry) => /other candidate\(s\) now need re-preparation/.test(entry.message)));

  // Accept line 2: it is prepared once first, then applied with the same payload.
  buttonIn(byLine(2), "Accept held candidate").click();
  await flush();
  assert.deepEqual(prepareCalls().map((call) => call.body.line), [2]);
  assert.equal(prepareCalls()[0].body.padding_seconds, 0.5);
  assert.equal(applyCalls().length, 2);
  assert.equal(applyCalls()[1].body.line, 2);
  assert.equal(applyCalls()[1].body.crop_token, "rebind-2-1", "the apply uses the freshly prepared binding");
  assert.equal(applyCalls()[1].body.payload.segments[0].text, "line 2 lyrics", "the candidate payload is preserved");
  assert.equal(prepareCalls().filter((call) => call.body.line === 1).length, 0, "accepted history is never prepared");

  // The accepted line 1 remains history; line 2 is now accepted too.
  assert.match(summaryOf(byLine(1)).textContent, /Accepted/);
  assert.match(summaryOf(byLine(2)).textContent, /Accepted/);
  panel.close();
});

test("generation and Clear refuse while Accept is in flight, and Accept unlocks when it finishes", async () => {
  const harness = panelHarness([stemFixture()], { gateApply: true });
  const panel = harness.context.openTimingStemsPanel({
    projectFolder: () => "C:/project",
    getReferenceLyrics: () => "line 1 lyrics\nline 2 lyrics\nline 3 lyrics",
  });
  await flush();

  const all = () => harness.document.body.all();
  const findButton = (label) => all().find((element) => element.tagName === "BUTTON" && element.textContent === label);
  const candidateDetails = () => all().filter((element) => element.tagName === "DETAILS" && element.className === "vrgdg-timing-candidate");
  const byLine = (line) => candidateDetails().find((element) => element.dataset.candidateLine === String(line));
  const buttonIn = (details, label) => details.all().find((element) => element.tagName === "BUTTON" && element.textContent === label);

  const engine = all().find((element) => element.tagName === "SELECT" && element.children.some((option) => option.value === "whisperx"));
  engine.value = "whisperx";
  engine.fire("change");
  harness.selectLines([1]);
  findButton("Refine selected").click();
  await flush();

  buttonIn(byLine(1), "Accept candidate").click();
  await flush();
  assert.deepEqual(harness.pendingApplyLines(), [1], "the accept is held in flight");

  // Generate refuses with the guard's message and never reaches the workflow builder.
  findButton("Generate timing again").click();
  await flush();
  assert.ok(harness.toasts.some((entry) => /Generate timing must wait: the WhisperX candidate for line 1 is being accepted/.test(entry.message)));
  assert.equal(harness.calls.some((call) => call.url.includes("/workflow_runner/")), false, "generation never started");

  // Clear refuses all active work: the button is disabled and its title explains why.
  const clearButton = findButton("Clear Timing Stems…");
  assert.equal(clearButton.disabled, true);
  assert.match(String(clearButton.title), /active timing operation/);

  // Candidate actions stay disabled and a synthetic click is still refused by the guard.
  const blockedAccept = buttonIn(byLine(1), "Accept candidate");
  assert.equal(blockedAccept.disabled, true);

  harness.releaseApply(1);
  await flush();
  assert.equal(buttonIn(byLine(1), "Review audio").disabled, false, "actions unlock after the accept finishes");
  panel.close();
});

test("Reject/Dismiss deletes an abandoned crop best-effort and reports failure without claiming removal", async () => {
  const harness = panelHarness([stemFixture()]);
  const panel = harness.context.openTimingStemsPanel({ projectFolder: () => "C:/project" });
  await flush();

  const all = () => harness.document.body.all();
  const findButton = (label) => all().find((element) => element.tagName === "BUTTON" && element.textContent === label);
  const candidateDetails = () => all().filter((element) => element.tagName === "DETAILS" && element.className === "vrgdg-timing-candidate");
  const byLine = (line) => candidateDetails().find((element) => element.dataset.candidateLine === String(line));
  const buttonIn = (details, label) => details.all().find((element) => element.tagName === "BUTTON" && element.textContent === label);

  const engine = all().find((element) => element.tagName === "SELECT" && element.children.some((option) => option.value === "whisperx"));
  engine.value = "whisperx";
  engine.fire("change");
  harness.selectLines([1, 2]);
  findButton("Refine selected").click();
  await flush();

  buttonIn(byLine(2), "Reject candidate").click();
  await flush();
  assert.equal(byLine(2), undefined);
  const deletes = harness.cropDeleteCalls();
  assert.equal(deletes.length, 1);
  assert.deepEqual(JSON.parse(JSON.stringify(deletes[0].body)), {
    project_folder: "C:/project",
    stem_id: "lead",
    line: 2,
    crop_token: "crop-2-1",
    crop_sha256: "sha-2-1",
  });
  const discardToast = harness.toasts.find((entry) => /Discarded the WhisperX candidate for line 2/.test(entry.message));
  assert.ok(discardToast);
  assert.doesNotMatch(discardToast.message, /crop.*removed|removed the crop/i, "the discard never claims the crop was removed");
  panel.close();

  // A failing delete must not block the discard, and it is reported honestly.
  const failing = panelHarness([stemFixture()], { failCropDeletes: true });
  const failingPanel = failing.context.openTimingStemsPanel({ projectFolder: () => "C:/project" });
  await flush();
  const failingAll = () => failing.document.body.all();
  const failingEngine = failingAll().find((element) => element.tagName === "SELECT" && element.children.some((option) => option.value === "whisperx"));
  failingEngine.value = "whisperx";
  failingEngine.fire("change");
  failing.selectLines([1]);
  failingAll().find((element) => element.tagName === "BUTTON" && element.textContent === "Refine selected").click();
  await flush();
  const failingDetails = failingAll().filter((element) => element.tagName === "DETAILS" && element.className === "vrgdg-timing-candidate");
  failingDetails[0].all().find((element) => element.tagName === "BUTTON" && element.textContent === "Reject candidate").click();
  await flush();
  assert.equal(failingAll().filter((element) => element.tagName === "DETAILS" && element.className === "vrgdg-timing-candidate").length, 0, "the candidate was still discarded");
  assert.ok(failing.toasts.some((entry) => /could not be removed: crop delete failed/.test(entry.message)));
  assert.ok(failing.toasts.some((entry) => /candidate was still discarded and the SRT is unchanged/.test(entry.message)));
  failingPanel.close();
});

test("a replaced crop deletes the previous prepared crop, and Dismiss deletes the accepted review-only crop", async () => {
  const harness = panelHarness([stemFixture()]);
  const panel = harness.context.openTimingStemsPanel({ projectFolder: () => "C:/project" });
  await flush();

  const all = () => harness.document.body.all();
  const findButton = (label) => all().find((element) => element.tagName === "BUTTON" && element.textContent === label);
  const candidateDetails = () => all().filter((element) => element.tagName === "DETAILS" && element.className === "vrgdg-timing-candidate");
  const byLine = (line) => candidateDetails().find((element) => element.dataset.candidateLine === String(line));
  const buttonIn = (details, label) => details.all().find((element) => element.tagName === "BUTTON" && element.textContent === label);

  const engine = all().find((element) => element.tagName === "SELECT" && element.children.some((option) => option.value === "whisperx"));
  engine.value = "whisperx";
  engine.fire("change");
  harness.selectLines([1]);
  findButton("Refine selected").click();
  await flush();

  // A new crop for the same line replaces the prepared crop; the old one is deleted.
  harness.nextCropGeneration(2);
  findButton("Refine selected").click();
  await flush();
  assert.deepEqual(harness.cropDeleteCalls().map((call) => call.body.crop_token), ["crop-1-1"]);

  // Accept the replacement. Its crop is retained while the accepted history entry is displayed.
  buttonIn(byLine(1), "Accept candidate").click();
  await flush();
  assert.deepEqual(harness.cropDeleteCalls().map((call) => call.body.crop_token), ["crop-1-1"]);
  const acceptedToken = "crop-1-2";

  // Dismiss removes the displayed entry, so its review-only crop can be deleted now; render never uses it.
  buttonIn(byLine(1), "Dismiss").click();
  await flush();
  const deletes = harness.cropDeleteCalls();
  assert.equal(deletes.length, 2, "dismissing accepted history deletes its review-only crop");
  assert.equal(deletes[1].body.crop_token, acceptedToken);
  assert.equal(byLine(1), undefined);
  panel.close();
});

test("Timing settings, Legacy gap settings and Timing warnings are collapsed disclosures and the primary fields stay usable", async () => {
  const harness = panelHarness([stemFixture({ warnings: ["Line 3 ends after the stem audio (39.500s of 40.000s)."] })]);
  const panel = harness.context.openTimingStemsPanel({ projectFolder: () => "C:/project" });
  await flush();

  const all = () => harness.document.body.all();
  const detailsList = () => all().filter((element) => element.tagName === "DETAILS");
  const detailsBySummary = (text) => detailsList().find((element) => String(element.children[0]?.textContent || "") === text);
  const ancestors = (element) => {
    const chain = [];
    for (let node = element?.parentElement || element?.parentNode; node; node = node.parentElement || node.parentNode) chain.push(node);
    return chain;
  };

  const settings = detailsBySummary("Timing settings");
  assert.ok(settings, "Timing settings is a disclosure");
  assert.equal(settings.open, false, "Timing settings is collapsed by default");
  const autoRefine = all().find((element) => element.tagName === "INPUT"
    && element.labelText === "Auto-refine all lines with WhisperX after generation (quality-gated)");
  assert.ok(autoRefine, "the auto-refine setting is inside the disclosure");
  assert.ok(ancestors(autoRefine).includes(settings), "auto-refine lives inside Timing settings");

  const legacy = detailsBySummary("Legacy / experimental settings");
  assert.ok(legacy, "the Stable-ts gap setting has its own legacy/experimental disclosure");
  assert.equal(legacy.open, false, "the legacy disclosure is collapsed by default");
  assert.ok(ancestors(legacy).includes(settings), "legacy settings are nested under Timing settings");
  const gapControl = all().find((element) => element.tagName === "INPUT"
    && element.labelText === "Adjust gap timings with Stable-ts (optional)");
  assert.ok(gapControl);
  assert.ok(ancestors(gapControl).includes(legacy), "the gap-adjustment control is inside the legacy disclosure");

  const warnings = detailsBySummary("Timing warnings (1)");
  assert.ok(warnings, "accumulated stem warnings have their own disclosure");
  assert.equal(warnings.open, false, "warnings are collapsed by default");
  assert.match(warnings.textContent, /ends after the stem audio/);

  // The primary fields are outside the settings disclosure and remain directly usable.
  const modelSelect = all().find((element) => element.tagName === "SELECT" && element.children.some((option) => option.value === "large-v3"));
  assert.ok(modelSelect, "the Whisper model stays in the main flow");
  assert.equal(ancestors(modelSelect).includes(settings), false);
  const lyricsArea = all().find((element) => element.tagName === "TEXTAREA");
  assert.ok(lyricsArea, "the lyrics textarea stays in the main flow");
  assert.equal(ancestors(lyricsArea).includes(settings), false);
  panel.close();
});

test("the Timing Stems overlay is a labelled dialog with initial focus, Escape close and focus restoration", async () => {
  const harness = panelHarness([stemFixture()]);
  const trigger = harness.document.createElement("button");
  trigger.textContent = "Timing Stems";
  harness.document.body.append(trigger);
  harness.document.activeElement = trigger;

  const panel = harness.context.openTimingStemsPanel({ projectFolder: () => "C:/project" });
  await flush();

  const all = () => harness.document.body.all();
  const dialog = all().find((element) => element.role === "dialog");
  assert.ok(dialog, "the overlay has dialog semantics");
  assert.equal(dialog["aria-modal"], "true");
  const labelId = dialog["aria-labelledby"];
  const label = all().find((element) => element.id === labelId);
  assert.equal(label?.textContent, "Vocal Timing Stems", "the dialog is labelled by its heading");

  // Initial focus moved inside the dialog (the Close button).
  const close = all().find((element) => element.tagName === "BUTTON" && element.textContent === "Close");
  assert.equal(harness.document.activeElement, close);

  // Escape closes the overlay and restores focus to the opener.
  const backdrop = all().find((element) => element["data-slot"] === "timing-stems-dialog");
  assert.ok(backdrop);
  backdrop.fire("keydown", { key: "Escape" });
  assert.equal(harness.document.body.children.includes(backdrop), false, "Escape removes the dialog");
  assert.equal(harness.document.activeElement, trigger, "focus returns to the Timing Stems trigger");

  // Closing twice is safe (the audio-review cleanup is idempotent with the dialog's own close).
  panel.close();
  assert.equal(harness.document.body.children.includes(backdrop), false);
});

// --- Cleanup review: close guard, operation-error cards, crop lifecycle, focus, SRT editor ----------

const panelAll = (harness) => harness.document.body.all();
const panelButton = (harness, label) => panelAll(harness).find((element) => element.tagName === "BUTTON" && element.textContent === label);
const panelCandidateDetails = (harness) => panelAll(harness)
  .filter((element) => element.tagName === "DETAILS" && element.className === "vrgdg-timing-candidate");
// Booleanize absence checks: on failure Node's assertion formatter can recursively inspect this cyclic
// fake-DOM object and allocate enormous diagnostic strings instead of reporting the actual behavior bug.
const panelByLine = (harness, line) => panelCandidateDetails(harness)
  .find((element) => element.dataset.candidateLine === String(line));
const panelButtonIn = (details, label) => details.all().find((element) => element.tagName === "BUTTON" && element.textContent === label);
const panelSummaryOf = (details) => details.children[0];
// Every saved line is a selectable row (a div, not an accordion) in the list beside the waveform, and
// exactly one line at a time has its fields, refine action and candidates in the detail panel. Selecting
// a line is what the old "open the line" step did, so the helpers below keep the same call shape.
const panelLineDetails = (harness) => panelAll(harness)
  .filter((element) => element.className === "vrgdg-timing-line");
const panelLineDetailPanel = (harness, index) => panelAll(harness)
  .find((element) => element["data-slot"] === "timing-line-detail"
    && String(element.dataset.lineIndex) === String(index));
const panelLine = (harness, index) => {
  const row = panelLineDetails(harness).find((element) => element.dataset.lineIndex === String(index));
  if (!row) throw new Error(`line ${index} is not listed in the timing lines list`);
  if (row.dataset.selected !== "true") row.children[0].fire("click");
  const panel = panelLineDetailPanel(harness, index);
  if (!panel) throw new Error(`line ${index} has no detail panel`);
  return panel;
};
const panelOpenLine = (harness, index) => panelLine(harness, index);
const panelLineButton = (details, label) => details.all()
  .find((element) => element.tagName === "BUTTON" && element.textContent === label);
const panelLineInput = (details, match) => details.all()
  .find((element) => element.tagName === "INPUT" && match(element));
const panelLineTextInput = (details) => panelLineInput(details, (element) => element.placeholder === "Lyric text for this line");
const panelLineTimeInput = (details, which) => panelLineInput(details,
  (element) => element["aria-label"] === `Line ${details.dataset.lineIndex} ${which} time in seconds`);
const panelSectionLabel = (harness, label) => panelAll(harness)
  .find((element) => element.tagName === "DIV" && element.ownText === label)?.parent;

function panelPendingSaveText(harness) {
  const pending = harness.pendingSaveCalls();
  const lines = pending.length ? pending[0].lines : [];
  return lines.length ? String(lines[0].text) : "";
}

async function openWhisperxCandidates(harness, lines = "1") {
  const engine = panelAll(harness).find((element) => element.tagName === "SELECT"
    && element.children.some((option) => option.value === "whisperx"));
  engine.value = "whisperx";
  engine.fire("change");
  // Every saved line is listed in the unified Timing lines list: line choice is a selection checkbox,
  // not a line-number input, and the one batch action refines whatever is selected.
  const wanted = Array.isArray(lines) ? lines : String(lines).split(/[,\s]+/).filter(Boolean).map(Number);
  harness.selectLines(wanted);
  panelButton(harness, "Refine selected").click();
  await flush();
}

test("Close, backdrop click and Escape are refused while an operation is active, then work", async () => {
  const harness = panelHarness([stemFixture()], { gateApply: true });
  const panel = harness.context.openTimingStemsPanel({ projectFolder: () => "C:/project" });
  await flush();
  await openWhisperxCandidates(harness, "1");

  panelButtonIn(panelByLine(harness, 1), "Accept candidate").click();
  await flush();
  assert.deepEqual(harness.pendingApplyLines(), [1], "the accept is in flight");

  const dialog = panelAll(harness).find((element) => element.role === "dialog");
  const backdrop = panelAll(harness).find((element) => element["data-slot"] === "timing-stems-dialog");
  const close = panelButton(harness, "Close");

  close.click();
  await flush();
  assert.ok(panelAll(harness).includes(dialog), "Close is refused while the operation runs");
  assert.ok(harness.toasts.some((entry) => /currently being accepted/.test(entry.message) && /Closing now/.test(entry.message)));

  backdrop.fire("keydown", { key: "Escape" });
  await flush();
  assert.ok(panelAll(harness).includes(dialog), "Escape is refused while the operation runs");

  backdrop.fire("pointerdown", { target: backdrop });
  await flush();
  assert.ok(panelAll(harness).includes(dialog), "backdrop click is refused while the operation runs");

  harness.releaseApply(1);
  await flush();
  assert.equal(panelButtonIn(panelByLine(harness, 1), "Review audio").disabled, false, "the operation finished");

  close.click();
  await flush();
  assert.equal(panelAll(harness).includes(dialog), false, "Close works after the operation finishes");
  panel.close();
});

test("a failed re-prepare blocks the candidate instead of looping and preparing more crops", async () => {
  const harness = panelHarness([stemFixture()], { failPrepare: true });
  const panel = harness.context.openTimingStemsPanel({ projectFolder: () => "C:/project" });
  await flush();
  await openWhisperxCandidates(harness, "1,2");

  // Accept line 1 so line 2 is marked for a lazy rebind.
  panelButtonIn(panelByLine(harness, 1), "Accept candidate").click();
  await flush();
  const applyCalls = () => harness.calls.filter((call) => call.url.endsWith("/timing_stems/refine_apply"));
  const prepareCalls = () => harness.calls.filter((call) => call.url.endsWith("/timing_stems/refine_prepare"));
  assert.equal(applyCalls().length, 1);
  assert.match(panelSummaryOf(panelByLine(harness, 2)).textContent, /Needs re-prepare/);

  // The prepare failure must not become a "no candidate produced" card, and it must not leave the entry
  // marked for another automatic prepare.
  panelButtonIn(panelByLine(harness, 2), "Accept held candidate").click();
  await flush();
  const blocked = panelByLine(harness, 2);
  assert.ok(blocked, "the candidate is preserved after a prepare failure");
  assert.notEqual(blocked.dataset.status, "failed", "a prepare failure is not an alignment failure");
  assert.match(panelSummaryOf(blocked).textContent, /Needs a new candidate/, "the candidate is not retryable");
  assert.match(blocked.textContent, /could not be re-prepared against the updated SRT/);
  assert.match(blocked.textContent, /Accept will not prepare another crop/);
  assert.ok(panelButtonIn(blocked, "Review audio"), "the preserved candidate stays reviewable");
  assert.ok(panelButtonIn(blocked, "Reject candidate"), "the preserved candidate can still be dismissed");
  assert.equal(panelButtonIn(blocked, "Accept held candidate").disabled, true, "Accept is disabled for a blocked candidate");
  assert.equal(applyCalls().length, 1, "nothing was applied");

  // Accepting again is refused without preparing anything: the loop that wrote a crop per click is gone.
  harness.setPrepareFails(false);
  panelButtonIn(panelByLine(harness, 2), "Accept held candidate").click();
  await flush();
  assert.deepEqual(prepareCalls().map((call) => call.body.line), [2], "only the one failed prepare ever ran");
  assert.equal(applyCalls().length, 1);
  assert.ok(harness.toasts.some((entry) => /could not be re-prepared/.test(entry.message)));
  assert.equal(harness.cropDeleteCalls().length, 0, "a refused prepare returns no crop to clean up");
  panel.close();
});

test("an apply failure keeps the candidate reviewable and retry applies it", async () => {
  const harness = panelHarness([stemFixture()], { failApply: true });
  const panel = harness.context.openTimingStemsPanel({ projectFolder: () => "C:/project" });
  await flush();
  await openWhisperxCandidates(harness, "1");

  panelButtonIn(panelByLine(harness, 1), "Accept candidate").click();
  await flush();
  const kept = panelByLine(harness, 1);
  assert.ok(kept, "the candidate survives an apply failure");
  assert.notEqual(kept.dataset.status, "failed", "an apply failure is not an alignment failure");
  assert.match(panelSummaryOf(kept).textContent, /Ready to accept/);
  assert.match(kept.textContent, /could not be applied/);
  assert.ok(panelButtonIn(kept, "Review audio"), "Review audio remains available");
  assert.ok(panelButtonIn(kept, "Reject candidate"), "Dismiss remains available");
  assert.ok(harness.toasts.some((entry) => /could not be applied/.test(entry.message)));

  harness.setApplyFails(false);
  panelButtonIn(panelByLine(harness, 1), "Accept candidate").click();
  await flush();
  assert.match(panelSummaryOf(panelByLine(harness, 1)).textContent, /Accepted/);
  assert.equal(harness.calls.filter((call) => call.url.endsWith("/timing_stems/refine_apply")).length, 2);
  panel.close();
});

test("Stable-ts refinement collects review candidates and never applies directly", async () => {
  const harness = panelHarness([stemFixture()]);
  const panel = harness.context.openTimingStemsPanel({ projectFolder: () => "C:/project" });
  await flush();

  harness.selectLines([1]);
  panelButton(harness, "Refine selected").click();
  await flush();

  const prepareCalls = harness.calls.filter((call) => call.url.endsWith("/timing_stems/refine_prepare"));
  const candidateCalls = harness.calls.filter((call) => call.url.endsWith("/timing_stems/refine_stablets_candidate"));
  const applyCalls = harness.calls.filter((call) => call.url.endsWith("/timing_stems/refine_apply"));
  assert.equal(prepareCalls.length, 1, "the crop is prepared first");
  assert.equal(candidateCalls.length, 1, "the crop result becomes a review candidate");
  assert.equal(applyCalls.length, 0, "collecting a Stable-ts candidate never calls refine_apply");

  const card = panelByLine(harness, 1);
  assert.ok(card, "the Stable-ts candidate uses the shared candidate store and accordions");
  assert.equal(card.dataset.status, "pending");
  assert.match(panelSummaryOf(card).textContent, /Ready to accept/);
  assert.doesNotMatch(panelSummaryOf(card).textContent, /mean score|min 0\./);
  assert.match(card.textContent, /Stable-ts large-v3/);
  assert.doesNotMatch(card.textContent, /wav2vec2|ignores the selected Whisper checkpoint|Word confidence/i);
  assert.ok(harness.toasts.some((entry) => /Stable-ts candidate\(s\).*nothing was applied/i.test(entry.message)));
  panel.close();
});

test("accepting a Stable-ts candidate applies once through refine_apply with its own engine", async () => {
  const harness = panelHarness([stemFixture()]);
  const panel = harness.context.openTimingStemsPanel({ projectFolder: () => "C:/project" });
  await flush();
  harness.selectLines([1]);
  panelButton(harness, "Refine selected").click();
  await flush();

  panelButtonIn(panelByLine(harness, 1), "Accept candidate").click();
  await flush();

  const applyCalls = harness.calls.filter((call) => call.url.endsWith("/timing_stems/refine_apply"));
  assert.equal(applyCalls.length, 1, "Accept applies exactly once");
  assert.equal(applyCalls[0].body.engine, "stable-ts");
  assert.equal(applyCalls[0].body.settings.engine, "stable-ts");
  assert.equal(applyCalls[0].body.model_name, "large-v3");
  assert.equal(applyCalls[0].body.alignment_model, "");
  assert.equal(applyCalls[0].body.require_quality, false, "Stable-ts is never auto-accepted");
  const card = panelByLine(harness, 1);
  assert.equal(card.dataset.status, "accepted");
  assert.match(panelSummaryOf(card).textContent, /Accepted/);
  assert.ok(harness.toasts.some((entry) => /Accepted the Stable-ts candidate for line 1/.test(entry.message)));
  assert.equal(panelButtonIn(card, "Accept candidate"), undefined, "accepted history has no duplicate Accept");
  assert.equal(panelButtonIn(card, "Accept held candidate"), undefined);
  panel.close();
});

test("accepted Stable-ts history edits save through save_lines, not a second refine_apply", async () => {
  const stem = stemFixture();
  const harness = panelHarness([stem]);
  const panel = harness.context.openTimingStemsPanel({ projectFolder: () => "C:/project" });
  await flush();
  harness.selectLines([1]);
  panelButton(harness, "Refine selected").click();
  await flush();
  panelButtonIn(panelByLine(harness, 1), "Accept candidate").click();
  await flush();

  const applyCalls = () => harness.calls.filter((call) => call.url.endsWith("/timing_stems/refine_apply"));
  const saveCalls = () => harness.calls.filter((call) => call.url.endsWith("/timing_stems/save_lines"));
  assert.equal(applyCalls().length, 1);
  assert.equal(saveCalls().length, 0);

  const acceptedCard = panelByLine(harness, 1);
  assert.equal(acceptedCard.dataset.status, "accepted");
  assert.equal(panelButtonIn(acceptedCard, "Accept candidate"), undefined, "accepted history offers no second Accept");
  panelButtonIn(acceptedCard, "Review audio").click();
  await flush();
  const review = panelAll(harness).find((element) => element["data-slot"] === "timing-audio-review-stub");
  assert.ok(review, "the accepted card opens the shared audio review");
  const applyEdited = review.all().find((element) => element.tagName === "BUTTON" && element.textContent === "Apply edited timing");
  assert.ok(applyEdited, "accepted history offers Apply edited timing");
  assert.equal(review.all().some((element) => element.tagName === "BUTTON" && element.textContent === "Reject candidate"), false);

  const beforeHash = stem.timing.srt_hash;
  applyEdited.click();
  await flush();

  assert.equal(applyCalls().length, 1, "Apply edited timing never calls refine_apply again");
  assert.equal(saveCalls().length, 1, "Apply edited timing saves the edited line through save_lines");
  const body = saveCalls()[0].body;
  assert.equal(body.expected_srt_hash, beforeHash, "save_lines uses the current displayed revision");
  const editedLine = body.lines.find((item) => Number(item.index) === 1);
  assert.ok(editedLine, "the complete SRT list carries line 1");
  assert.equal(editedLine.start, 1.1);
  assert.equal(editedLine.end, 2.1, "the edited full-song end is saved");
  assert.ok(String(stem.timing.srt_text).includes("00:00:02,100"), "save_lines wrote the shifted line");

  const after = panelByLine(harness, 1);
  assert.equal(after.dataset.status, "accepted", "the entry stays accepted history");
  assert.match(panelSummaryOf(after).textContent, /Accepted/);
  assert.match(panelSummaryOf(after).textContent, /1\.100-2\.100s full song/);
  assert.doesNotMatch(after.textContent, /Needs re-prepare|Needs a new candidate/);
  assert.equal(panelButtonIn(after, "Accept candidate"), undefined, "still no duplicate Accept");
  panel.close();
});

test("an accepted-history edit refuses to overwrite a newer saved revision", async () => {
  const stem = stemFixture();
  const harness = panelHarness([stem], { gateSave: true });
  const panel = harness.context.openTimingStemsPanel({ projectFolder: () => "C:/project" });
  await flush();
  harness.selectLines([1]);
  panelButton(harness, "Refine selected").click();
  await flush();
  panelButtonIn(panelByLine(harness, 1), "Accept candidate").click();
  await flush();

  const applyCalls = () => harness.calls.filter((call) => call.url.endsWith("/timing_stems/refine_apply"));
  const saveCalls = () => harness.calls.filter((call) => call.url.endsWith("/timing_stems/save_lines"));
  const appliedCount = applyCalls().length;
  const acceptedCard = panelByLine(harness, 1);
  panelButtonIn(acceptedCard, "Review audio").click();
  await flush();
  const review = panelAll(harness).find((element) => element["data-slot"] === "timing-audio-review-stub");
  const applyEdited = review.all().find((element) => element.tagName === "BUTTON" && element.textContent === "Apply edited timing");

  // The save is built against the displayed revision; while it is in flight another session commits a
  // newer revision. The backend's revision guard must reject the stale request and nothing is overwritten.
  const newerText = stem.timing.srt_text;
  applyEdited.click();
  await flush();
  assert.equal(saveCalls().length, 1);
  assert.equal(saveCalls()[0].body.expected_srt_hash, "srt-rev-1", "it used the revision the card was showing");
  stem.timing.srt_hash = "srt-rev-2";
  harness.releaseSave();
  await flush();

  assert.equal(stem.timing.srt_text, newerText, "the newer saved SRT was not overwritten");
  assert.equal(applyCalls().length, appliedCount, "no second refinement was attempted");
  const after = panelByLine(harness, 1);
  assert.equal(after.dataset.status, "accepted", "the accepted history entry is kept");
  assert.ok(harness.toasts.some((entry) => /changed while you were editing|changed somewhere else|already accepted|discarded/i.test(entry.message)));
  panel.close();
});

test("an accepted-history edit rejects a changed same-line cue but not changes on other lines", async () => {
  const stem = stemFixture();
  const harness = panelHarness([stem]);
  const panel = harness.context.openTimingStemsPanel({ projectFolder: () => "C:/project" });
  await flush();
  harness.selectLines([1]);
  panelButton(harness, "Refine selected").click();
  await flush();
  panelButtonIn(panelByLine(harness, 1), "Accept candidate").click();
  await flush();

  const saveCalls = () => harness.calls.filter((call) => call.url.endsWith("/timing_stems/save_lines"));
  // Another tab moves line 2 only. Line 1's accepted cue is unchanged, so the accepted edit proceeds and the
  // save request carries the current saved line 2 (not an old draft).
  stem.timing.srt_text = "1\n00:00:01,100 --> 00:00:01,900\nline 1 lyrics\n\n2\n00:00:03,200 --> 00:00:04,200\nline 2 changed\n\n3\n00:00:05,000 --> 00:00:06,000\nline 3 lyrics\n";
  stem.timing.srt_hash = "srt-other-lines";
  panelButtonIn(panelByLine(harness, 1), "Review audio").click();
  await flush();
  let review = panelAll(harness).find((element) => element["data-slot"] === "timing-audio-review-stub");
  review.all().find((element) => element.tagName === "BUTTON" && element.textContent === "Apply edited timing").click();
  await flush();
  assert.equal(saveCalls().length, 1, "a change on another line does not block the accepted edit");
  assert.equal(saveCalls()[0].body.expected_srt_hash, "srt-other-lines");
  const savedLine2 = saveCalls()[0].body.lines.find((line) => Number(line.index) === 2);
  assert.equal(savedLine2.text, "line 2 changed", "the save uses the current saved cue");

  // Now line 1 itself changes: the historical accepted range must not be saved even though a hash exists.
  stem.timing.srt_text = "1\n00:00:01,300 --> 00:00:02,300\nline 1 lyrics\n\n2\n00:00:03,200 --> 00:00:04,200\nline 2 changed\n\n3\n00:00:05,000 --> 00:00:06,000\nline 3 lyrics\n";
  stem.timing.srt_hash = "srt-same-line";
  harness.nextCropGeneration(2);
  panelButtonIn(panelByLine(harness, 1), "Review audio").click();
  await flush();
  review = panelAll(harness).find((element) => element["data-slot"] === "timing-audio-review-stub");
  review.all().find((element) => element.tagName === "BUTTON" && element.textContent === "Apply edited timing").click();
  await flush();
  assert.equal(saveCalls().length, 1, "a changed same-line cue is not saved over");
  assert.ok(harness.toasts.some((entry) => /changed since it was accepted/.test(entry.message)));
  assert.equal(panelByLine(harness, 1).dataset.status, "accepted", "the accepted history entry is kept");
  panel.close();
});

test("an accepted-history edit saves only its line and preserves other dirty draft edits", async () => {
  const stem = stemFixture();
  const harness = panelHarness([stem]);
  const panel = harness.context.openTimingStemsPanel({ projectFolder: () => "C:/project" });
  await flush();
  harness.selectLines([1]);
  panelButton(harness, "Refine selected").click();
  await flush();
  panelButtonIn(panelByLine(harness, 1), "Accept candidate").click();
  await flush();

  // Make an unrelated unsaved draft edit on line 3 through the unified line editor.
  const line3 = panelOpenLine(harness, 3);
  const line3Input = panelLineTextInput(line3);
  line3Input.value = "line 3 local edit";
  line3Input.fire("input");
  await flush();

  const saveCalls = () => harness.calls.filter((call) => call.url.endsWith("/timing_stems/save_lines"));
  panelButtonIn(panelByLine(harness, 1), "Review audio").click();
  await flush();
  const review = panelAll(harness).find((element) => element["data-slot"] === "timing-audio-review-stub");
  review.all().find((element) => element.tagName === "BUTTON" && element.textContent === "Apply edited timing").click();
  await flush();

  assert.equal(saveCalls().length, 1);
  const body = saveCalls()[0].body;
  const savedLine3 = body.lines.find((line) => Number(line.index) === 3);
  assert.equal(savedLine3.text, "line 3 lyrics", "the unrelated dirty draft line is not committed");
  const savedLine1 = body.lines.find((line) => Number(line.index) === 1);
  assert.equal(savedLine1.end, 2.1, "only the accepted line changed");

  // The unrelated edit survives on the committed revision for the normal Save SRT path.
  const reloadedLine3 = panelOpenLine(harness, 3);
  assert.equal(panelLineTextInput(reloadedLine3).value, "line 3 local edit");
  panel.close();
});

test("accepted-history save closes the review so no edit lands during the request", async () => {
  const stem = stemFixture();
  const harness = panelHarness([stem], { gateSave: true });
  const panel = harness.context.openTimingStemsPanel({ projectFolder: () => "C:/project" });
  await flush();
  harness.selectLines([1]);
  panelButton(harness, "Refine selected").click();
  await flush();
  panelButtonIn(panelByLine(harness, 1), "Accept candidate").click();
  await flush();

  panelButtonIn(panelByLine(harness, 1), "Review audio").click();
  await flush();
  const review = panelAll(harness).find((element) => element["data-slot"] === "timing-audio-review-stub");
  review.all().find((element) => element.tagName === "BUTTON" && element.textContent === "Apply edited timing").click();
  await flush();

  assert.equal(harness.pendingSaveCalls().length, 1, "the save is in flight");
  assert.equal(
    panelAll(harness).some((element) => element["data-slot"] === "timing-audio-review-stub"),
    false,
    "the review is closed while the save is in flight, so no later edit can be overwritten",
  );
  const savingLine = harness.pendingSaveCalls()[0].lines.find((line) => Number(line.index) === 1);
  assert.equal(savingLine.end, 2.1);

  harness.releaseSave();
  await flush();
  const after = panelByLine(harness, 1);
  assert.equal(after.dataset.status, "accepted");
  assert.match(panelSummaryOf(after).textContent, /1\.100-2\.100s full song/);
  panel.close();
});

test("accepted history keeps the held flag and explains gate and selection reasons without score-warning bands", () => {
  const candidate = {
    line: 2,
    auto_acceptable: false,
    mean_word_score: 0.55,
    min_word_score: 0.55,
    warnings: [],
    quality_reasons: ["The mean word score 0.550 is below 0.60, so the aligner may have locked onto a nearby phrase."],
    selection_quality_reasons: ["Silero VAD found 2 speech region(s) that overlap similarly."],
    candidate: { start: 2.1, end: 3.4 },
  };
  const result = plain(run(`(() => {
    const entry = timingStemAcceptedCandidateEntry({ line: 2, ok: true, held: false, candidate: ${JSON.stringify(candidate)} }, { ok: true });
    return { entry, summary: timingStemCandidateSummary(entry), notice: timingStemAcceptedCandidateNotice(entry) };
  })()`));
  assert.equal(result.entry.held, true, "a candidate held by the gate stays held in accepted history");
  assert.equal(result.summary.statusText, "Accepted");
  assert.equal(result.summary.held, true);
  assert.ok(result.notice.some((line) => /Held for review when it was produced/.test(line)));
  assert.ok(result.notice.some((line) => /Quality gate: The mean word score 0\.550 is below 0\.60/.test(line)));
  assert.ok(result.notice.some((line) => /Crop selection: Silero VAD/.test(line)));
  assert.ok(!result.notice.some((line) => /scored below 0\.50/.test(line)), "the fixture has no score-warning band");
});

test("an accepted entry resets its review snapshot and acceptedCue to the committed range", () => {
  const candidate = {
    line: 1, engine: "stable-ts", crop_start: 0, crop_end: 6,
    reference_lyric: "line 1 lyrics",
    expected_cue: { index: 1, start: 1.0, end: 2.0, text: "line 1 lyrics" },
    // A pre-Accept edit that was never applied: the committed range is different.
    candidate: { start: 1.2, end: 1.8 },
    payload: { segments: [{ start: 1.2, end: 1.8, text: "line 1 lyrics", words: [] }] },
  };
  const result = plain(run(`(() => {
    const entry = timingStemAcceptedCandidateEntry(
      ${JSON.stringify({ line: 1, ok: true, candidate })},
      { ok: true, refined: { start: 1.1, end: 1.9 } },
    );
    return { entry };
  })()`));
  assert.deepEqual(result.entry.candidate.candidate, { start: 1.1, end: 1.9 });
  assert.deepEqual(result.entry.acceptedCue, { start: 1.1, end: 1.9, text: "line 1 lyrics" });
  assert.deepEqual(
    result.entry.audioReviewOriginal.candidate,
    { start: 1.1, end: 1.9 },
    "Cancel restores the committed range, not the pre-Accept edit",
  );
  assert.deepEqual(
    [result.entry.audioReviewOriginal.payload.segments[0].start, result.entry.audioReviewOriginal.payload.segments[0].end],
    [1.1, 1.9],
    "the payload outer bounds match the committed range",
  );
});

test("replacing accepted history deletes its review-only crop; the new accepted crop is retained", async () => {
  const harness = panelHarness([stemFixture()]);
  const panel = harness.context.openTimingStemsPanel({ projectFolder: () => "C:/project" });
  await flush();
  await openWhisperxCandidates(harness, "1");

  panelButtonIn(panelByLine(harness, 1), "Accept candidate").click();
  await flush();
  assert.match(panelSummaryOf(panelByLine(harness, 1)).textContent, /Accepted/);
  assert.equal(harness.cropDeleteCalls().length, 0, "accepted history keeps its crop while displayed");

  harness.nextCropGeneration(2);
  await openWhisperxCandidates(harness, "1");
  assert.deepEqual(harness.cropDeleteCalls().map((call) => call.body.crop_token), ["crop-1-1"],
    "the accepted history entry that is being replaced is no longer displayed, so its crop is deleted");
  panel.close();
});

test("focus containment skips hidden, disabled and closed-details focusables and wraps both ways", async () => {
  const harness = panelHarness([stemFixture()]);
  const panel = harness.context.openTimingStemsPanel({ projectFolder: () => "C:/project" });
  await flush();

  const all = () => panelAll(harness);
  const dialog = all().find((element) => element.role === "dialog");
  const backdrop = all().find((element) => element["data-slot"] === "timing-stems-dialog");
  const collectFocusables = (root) => {
    const tags = new Set(["button", "input", "select", "textarea", "a", "summary"]);
    const parentOf = (node) => node.parentElement || node.parentNode || null;
    const visible = (element) => {
      for (let node = element; node && node !== root; node = parentOf(node)) {
        if (node.style && node.style.display === "none") return false;
        if (node.hidden === true) return false;
        if (node.getAttribute && node.getAttribute("aria-hidden") === "true") return false;
      }
      return true;
    };
    const summaryOf = (details) => (details.children || [])
      .find((child) => String(child.tagName || "").toLowerCase() === "summary");
    const inside = (element, ancestor) => {
      for (let node = parentOf(element); node; node = parentOf(node)) {
        if (node === ancestor) return true;
        if (node === root) return false;
      }
      return false;
    };
    const inClosedDetails = (element) => {
      for (let node = parentOf(element); node && node !== root; node = parentOf(node)) {
        if (String(node.tagName || "").toLowerCase() !== "details" || node.open) continue;
        // A closed details keeps its own summary reachable, including controls inside the summary.
        const summary = summaryOf(node);
        if (!summary) return true;
        if (element !== summary && !inside(element, summary)) return true;
      }
      return false;
    };
    const reachable = (element) => {
      const tag = String(element.tagName || "").toLowerCase();
      if (!tags.has(tag)) return false;
      if (element.disabled === true) return false;
      if (tag === "input" && String(element.type || "").toLowerCase() === "hidden") return false;
      if (tag === "a" && !element.href) return false;
      if (String(element.getAttribute?.("tabindex") ?? "") === "-1") return false;
      return visible(element) && !inClosedDetails(element);
    };
    const found = [];
    const walk = (element) => {
      for (const child of element.children || []) {
        if (reachable(child)) found.push(child);
        walk(child);
      }
    };
    walk(root);
    return found;
  };

  const settings = all().find((element) => element.tagName === "DETAILS"
    && String(element.children[0]?.textContent || "") === "Timing settings");
  const autoRefine = all().find((element) => element.tagName === "INPUT"
    && element.labelText === "Auto-refine all lines with WhisperX after generation (quality-gated)");
  assert.equal(settings.open, false);
  assert.equal(collectFocusables(dialog).includes(autoRefine), false, "closed-details descendants are skipped");

  // A control inside a collapsed line's summary stays reachable: selecting a line must not require
  // expanding it first.
  const lineBox = all().find((element) => element.tagName === "INPUT" && element["aria-label"] === "Select line 1 for refinement");
  assert.ok(lineBox, "each saved line has a selection checkbox in its summary");
  const lineDetails = lineBox.parent.parent;
  lineDetails.open = false;
  assert.equal(collectFocusables(dialog).includes(lineBox), true, "a checkbox inside a closed line's summary is reachable");

  // A display:none control and a disabled control are skipped too.
  const fileInput = all().find((element) => element.tagName === "INPUT" && element.type === "file");
  fileInput.style.display = "none";
  const generate = all().find((element) => element.tagName === "BUTTON" && /^Generate timing/.test(element.textContent));
  generate.disabled = true;
  const focusables = collectFocusables(dialog);
  assert.equal(focusables.includes(fileInput), false, "display:none controls are skipped");
  assert.equal(focusables.includes(generate), false, "disabled controls are skipped");
  fileInput.style.display = "block";
  generate.disabled = false;

  // Opening the disclosure makes its controls reachable again.
  settings.open = true;
  assert.equal(collectFocusables(dialog).includes(autoRefine), true);
  settings.open = false;

  const ordered = collectFocusables(dialog);
  assert.ok(ordered.length >= 2);
  const first = ordered[0];
  const last = ordered[ordered.length - 1];

  harness.document.activeElement = last;
  backdrop.fire("keydown", { key: "Tab" });
  assert.equal(harness.document.activeElement, first, "Tab from the last visible control wraps to the first");

  harness.document.activeElement = first;
  backdrop.fire("keydown", { key: "Tab", shiftKey: true });
  assert.equal(harness.document.activeElement, last, "Shift+Tab from the first visible control wraps to the last");
  panel.close();
});

test("the unified Timing lines list shows every saved cue and replaces the old textarea and refine panel", async () => {
  const stem = stemFixture();
  const harness = panelHarness([stem]);
  const panel = harness.context.openTimingStemsPanel({ projectFolder: () => "C:/project" });
  await flush();

  const all = () => panelAll(harness);

  // Every saved cue is listed as a selectable row (not an accordion) with its number, lyric, current
  // range and status.
  const lines = panelLineDetails(harness);
  assert.equal(lines.length, 3, "all three saved cues are listed");
  assert.deepEqual(lines.map((line) => line.dataset.lineIndex), ["1", "2", "3"]);
  assert.equal(lines.every((line) => line.tagName === "DIV"), true, "a saved line is a row, not a details/accordion");
  assert.equal(all().some((element) => element.tagName === "DETAILS" && element.className === "vrgdg-timing-line"), false, "no line accordion");
  for (const line of lines) {
    assert.match(line.children[0].textContent, /Line \d/);
    assert.match(line.children[0].textContent, /\d\.\d{3}-\d\.\d{3}s/);
    assert.match(line.children[0].textContent, /Not refined/, "a line with no candidate says so");
  }
  assert.match(lines[0].children[0].textContent, /line 1 lyrics/);

  // The unified list replaces, rather than hides, the old whole-SRT editor and refine panel.
  assert.equal(all().some((element) => element.tagName === "TEXTAREA" && element.rows === 12), false, "no whole-SRT textarea");
  assert.equal(panelButton(harness, "Review / edit SRT"), undefined);
  assert.equal(panelButton(harness, "Save edited SRT"), undefined);
  assert.equal(all().some((element) => element.tagName === "INPUT" && String(element.placeholder || "").startsWith("1-based")), false, "no line-number input");
  assert.equal(all().some((element) => /Refine selected lines \(local second pass\)/.test(element.ownText || "")), false, "no separate refine panel");
  for (const label of ["Select all", "Clear", "Refine selected", "Save SRT", "Export SRT"]) {
    assert.ok(panelButton(harness, label), `${label} is on the toolbar`);
  }
  // The full-song waveform is the primary surface; the list stays as the accessible path.
  assert.ok(all().some((element) => element["data-slot"] === "timing-visual-editor"), "the full-song editor is rendered");
  assert.ok(all().some((element) => element["data-slot"] === "timing-visual-canvas"), "the waveform canvas is rendered");

  // The list lives in the Timing lines (N) section; the stem's button opens/scrolls to it.
  const timingSection = panelSectionLabel(harness, "Timing lines (3)");
  assert.ok(timingSection, "the unified section is labelled with the saved cue count");
  assert.ok(timingSection.all().includes(lines[0]));
  panelButton(harness, "Timing lines").click();
  await flush();
  assert.equal(harness.document.scrollCalls.length, 1, "Timing lines scrolls to the unified list");
  assert.ok(
    harness.document.scrollCalls[0].element.all().includes(panelLineDetailPanel(harness, 1)),
    "the scroll target holds the line detail panel",
  );
  assert.equal(all().some((element) => element.tagName === "TEXTAREA" && element.rows === 12), false, "opening the list never opens a textarea");

  // Exactly one line detail panel exists, and selecting another line moves it in place.
  assert.equal(all().filter((element) => element["data-slot"] === "timing-line-detail").length, 1, "one detail panel");
  assert.equal(panelLineDetailPanel(harness, 1)?.dataset.lineIndex, "1", "the first line is selected by default");
  panelOpenLine(harness, 2);
  assert.equal(panelLineDetailPanel(harness, 2)?.dataset.lineIndex, "2", "selecting line 2 moves the detail panel");
  assert.equal(panelLineDetailPanel(harness, 1), undefined, "only the selected line has a detail panel");
  assert.equal(panelLineDetails(harness).find((line) => line.dataset.lineIndex === "2").dataset.selected, "true");
  assert.equal(panelOpenLine(harness, 2), panelLineDetailPanel(harness, 2), "re-selecting the line keeps its panel");

  panel.close();
});

test("line text and range edits save the complete contiguous list against the revision they were read from", async () => {
  const stem = stemFixture();
  const harness = panelHarness([stem]);
  const panel = harness.context.openTimingStemsPanel({ projectFolder: () => "C:/project" });
  await flush();
  const saveCalls = () => harness.calls.filter((call) => call.url.endsWith("/timing_stems/save_lines"));

  const line1 = panelOpenLine(harness, 1);
  const text = panelLineTextInput(line1);
  text.value = "edited first line";
  text.fire("input");
  const start = panelLineTimeInput(line1, "start");
  start.value = "1.250";
  start.fire("input");
  const end = panelLineTimeInput(line1, "end");
  end.value = "2.750";
  end.fire("input");

  // Unsaved edits disable refinement: refinement aligns the saved SRT, not the draft.
  const perLine = panelLineButton(panelLine(harness, 2), "Refine line");
  assert.equal(perLine.disabled, true);
  assert.match(String(perLine.title), /Save the edited lines first/);

  panelButton(harness, "Save SRT").click();
  await flush();
  assert.equal(saveCalls().length, 1);
  const body = saveCalls()[0].body;
  assert.equal(body.project_folder, "C:/project");
  assert.equal(body.stem_id, "lead");
  assert.equal(body.expected_srt_hash, "srt-rev-1", "the revision the lines were read from is sent");
  assert.equal(body.lines.length, 3, "the complete list is sent, not only the edited line");
  assert.deepEqual(Array.from(body.lines, (line) => line.index), [1, 2, 3], "the lines stay contiguous 1..N");
  assert.deepEqual(JSON.parse(JSON.stringify(body.lines[0])), { index: 1, source_index: 1, start: 1.25, end: 2.75, text: "edited first line" });
  assert.equal(body.lines[1].text, "line 2 lyrics", "an untouched line is sent unchanged");
  assert.equal(typeof body.srt_text, "undefined", "the old whole-SRT field is gone");

  // Success reloads the state: the list shows the saved text and no stale-edit warning is raised.
  assert.equal(stem.timing.srt_hash, "srt-saved-1");
  assert.match(panelLine(harness, 1).children[0].textContent, /edited first line/);
  assert.equal(harness.toasts.some((entry) => /unsaved line edits were discarded/.test(entry.message)), false);
  assert.ok(harness.toasts.some((entry) => /Saved 3 edited timing line\(s\)/.test(entry.message)));

  panel.close();
});

test("Export SRT downloads the current saved SRT client-side and never applies, posts or writes", async () => {
  const stem = stemFixture();
  const harness = panelHarness([stem]);
  const panel = harness.context.openTimingStemsPanel({ projectFolder: () => "C:/project" });
  await flush();
  const savedText = stem.timing.srt_text;
  const callsBefore = harness.calls.length;

  // An unsaved draft never leaks into the download: export uses the saved SRT.
  const line1 = panelOpenLine(harness, 1);
  const text = panelLineTextInput(line1);
  text.value = "unsaved draft text";
  text.fire("input");
  panelButton(harness, "Export SRT").click();
  await flush();
  assert.equal(harness.downloads().length, 1);
  assert.equal(harness.downloads()[0].blob.parts[0], savedText, "the saved SRT is exported, not unsaved edits");
  assert.match(String(harness.downloads()[0].blob.type), /subrip/);
  assert.equal(harness.calls.length, callsBefore, "export posts nothing");
  assert.ok(harness.toasts.some((entry) => /lead-vocal-timing\.srt/.test(entry.message)));

  // After Save succeeds, Export uses the newly saved SRT (still with no request of its own).
  panelButton(harness, "Save SRT").click();
  await flush();
  const callsAfterSave = harness.calls.length;
  panelButton(harness, "Export SRT").click();
  await flush();
  assert.equal(harness.downloads().length, 2);
  assert.equal(harness.downloads()[1].blob.parts[0], stem.timing.srt_text);
  assert.match(harness.downloads()[1].blob.parts[0], /unsaved draft text/, "the newly saved text is exported");
  assert.equal(harness.calls.length, callsAfterSave, "export is client-side only");

  panel.close();
});

test("a newer saved revision is never overwritten: a stale save is refused, reloaded and discarded", async () => {
  const stem = stemFixture();
  const harness = panelHarness([stem]);
  const panel = harness.context.openTimingStemsPanel({ projectFolder: () => "C:/project" });
  await flush();
  const saveCalls = () => harness.calls.filter((call) => call.url.endsWith("/timing_stems/save_lines"));

  const line3 = panelOpenLine(harness, 3);
  const text = panelLineTextInput(line3);
  text.value = "stale edit";
  text.fire("input");

  // A generation/refinement/save lands between reading the lines and saving them.
  stem.timing.srt_text = "1\n00:00:01,000 --> 00:00:02,000\nline 1 newer\n\n2\n00:00:03,000 --> 00:00:04,000\nline 2 newer\n\n3\n00:00:05,000 --> 00:00:06,000\nline 3 newer\n";
  stem.timing.srt_hash = "srt-rev-2";

  panelButton(harness, "Save SRT").click();
  await flush();
  assert.equal(saveCalls().length, 1, "the stale save was attempted once");
  assert.equal(saveCalls()[0].body.expected_srt_hash, "srt-rev-1", "with the revision the lines were read from");
  assert.match(String(stem.timing.srt_text), /line 3 newer/, "the newer timing is intact");
  assert.match(panelLine(harness, 3).children[0].textContent, /line 3 newer/, "the list reloads the newer lines");
  assert.ok(harness.toasts.some((entry) => /unsaved line edits were discarded/.test(entry.message)), "the discard is explicit");
  assert.equal(harness.toasts.some((entry) => /Saved .*edited timing line/.test(entry.message)), false, "nothing was reported as saved");
  assert.equal(String(panelLineTextInput(panelOpenLine(harness, 3)).value), "line 3 newer", "the edit field shows the winning revision");

  panel.close();
});

test("line selection drives per-line and batch refinement mapping", async () => {
  const stem = stemFixture();
  const harness = panelHarness([stem]);
  const panel = harness.context.openTimingStemsPanel({ projectFolder: () => "C:/project" });
  await flush();

  const engine = panelAll(harness).find((element) => element.tagName === "SELECT"
    && element.children.some((option) => option.value === "whisperx"));
  engine.value = "whisperx";
  engine.fire("change");
  const alignLines = () => harness.calls.filter((call) => call.url.endsWith("/timing_stems/refine_whisperx")).map((call) => call.body.line);

  // Nothing selected: the batch action explains what it needs and refuses to start.
  assert.equal(panelButton(harness, "Refine selected").disabled, true);
  assert.match(String(panelButton(harness, "Refine selected").title), /Select one or more saved lines/);

  // A per-line refine maps to exactly that saved line.
  panelLineButton(panelLine(harness, 2), "Refine line").click();
  await flush();
  assert.deepEqual(alignLines(), [2]);

  // Select all ticks every saved line; the batch refines them all, once, in SRT order.
  panelButton(harness, "Select all").click();
  await flush();
  const boxes = () => panelLineDetails(harness).map((line) => line.children[0].all()
    .find((element) => element.tagName === "INPUT" && element.type === "checkbox"));
  assert.deepEqual(boxes().map((box) => box.checked), [true, true, true]);
  harness.nextCropGeneration(2);
  panelButton(harness, "Refine selected").click();
  await flush();
  assert.deepEqual(alignLines().slice(1), [1, 2, 3], "every selected line is refined in ascending order");

  // Clear empties the selection: the batch action is disabled again.
  panelButton(harness, "Clear").click();
  await flush();
  assert.equal(panelButton(harness, "Refine selected").disabled, true);
  assert.deepEqual(boxes().map((box) => box.checked), [false, false, false]);

  panel.close();
});

test("Save SRT and Export SRT are disabled while a per-stem operation is active", async () => {
  const harness = panelHarness([stemFixture()], { gateApply: true });
  const panel = harness.context.openTimingStemsPanel({ projectFolder: () => "C:/project" });
  await flush();
  await openWhisperxCandidates(harness, "1");

  panelButtonIn(panelByLine(harness, 1), "Accept candidate").click();
  await flush();
  assert.deepEqual(harness.pendingApplyLines(), [1], "the accept is in flight");
  assert.equal(panelButton(harness, "Save SRT").disabled, true);
  assert.equal(panelButton(harness, "Export SRT").disabled, true);
  assert.match(String(panelButton(harness, "Save SRT").title), /currently being accepted/);

  harness.releaseApply(1);
  await flush();
  assert.equal(panelButton(harness, "Save SRT").disabled, false);
  assert.equal(panelButton(harness, "Export SRT").disabled, false);
  panel.close();
});

test("saving edited lines marks candidate bindings for lazy rebind and prepares nothing", async () => {
  const harness = panelHarness([stemFixture()]);
  const panel = harness.context.openTimingStemsPanel({ projectFolder: () => "C:/project" });
  await flush();
  await openWhisperxCandidates(harness, "2");
  assert.ok(panelByLine(harness, 2), "line 2 holds a candidate");

  const line1 = panelOpenLine(harness, 1);
  const text = panelLineTextInput(line1);
  text.value = "edited first line";
  text.fire("input");
  panelButton(harness, "Save SRT").click();
  await flush();

  // The saved SRT has a new revision: the candidate is only marked, never re-prepared up front.
  assert.deepEqual(harness.calls.filter((call) => call.url.endsWith("/timing_stems/refine_prepare")), []);
  assert.match(panelSummaryOf(panelByLine(harness, 2)).textContent, /Needs re-prepare/);
  assert.ok(harness.toasts.some((entry) => /will be re-prepared once, when each is accepted/.test(entry.message)));
  panel.close();
});

test("a draft edited while Save SRT is in flight stays dirty and is preserved after the reload", async () => {
  const stem = stemFixture();
  const harness = panelHarness([stem], { gateSave: true });
  const panel = harness.context.openTimingStemsPanel({ projectFolder: () => "C:/project" });
  await flush();
  const saveCalls = () => harness.calls.filter((call) => call.url.endsWith("/timing_stems/save_lines"));

  // First edit is what the save sends.
  const line1 = panelOpenLine(harness, 1);
  const text = panelLineTextInput(line1);
  text.value = "saved text";
  text.fire("input");
  panelButton(harness, "Save SRT").click();
  await flush();
  assert.equal(harness.pendingSaveCalls().length, 1, "the save is in flight");
  assert.deepEqual(Array.from(harness.pendingSaveCalls()[0].lines, (line) => line.text), ["saved text", "line 2 lyrics", "line 3 lyrics"]);
  assert.equal(panelLineTextInput(panelLine(harness, 1)).disabled, true, "draft inputs are disabled during the save");

  // A queued/racing edit lands while the request is still pending.
  const duringSave = panelLineTextInput(panelLine(harness, 1));
  duringSave.value = "edited during save";
  duringSave.fire("input");

  harness.releaseSave();
  await flush();

  // The saved revision is loaded, but the newer edit is neither reported as saved nor discarded.
  assert.equal(stem.timing.srt_hash, "srt-saved-1");
  assert.match(panelLine(harness, 1).children[0].textContent, /edited during save/);
  assert.equal(panelLineTextInput(panelLine(harness, 1)).value, "edited during save");
  assert.equal(harness.toasts.some((entry) => /unsaved line edits were discarded/.test(entry.message)), false);
  assert.equal(panelLineTextInput(panelLine(harness, 1)).disabled, false, "inputs are usable again");

  // Still dirty: the next save sends the newer text against the revision that was just stored.
  panelButton(harness, "Save SRT").click();
  await flush();
  assert.equal(harness.pendingSaveCalls().length, 1, "a second save is pending");
  assert.equal(harness.pendingSaveCalls()[0].expected_srt_hash, "srt-saved-1");
  assert.equal(panelPendingSaveText(harness), "edited during save");
  harness.releaseSave();
  await flush();
  assert.equal(stem.timing.srt_hash, "srt-saved-2");
  panel.close();
});

test("a stale reload keeps the newer edits and the pending rebase until the committed revision appears", async () => {
  const stem = stemFixture();
  const oldText = stem.timing.srt_text;
  const harness = panelHarness([stem], { gateSave: true });
  const panel = harness.context.openTimingStemsPanel({ projectFolder: () => "C:/project" });
  await flush();

  const line1 = panelOpenLine(harness, 1);
  const text = panelLineTextInput(line1);
  text.value = "saved text";
  text.fire("input");
  panelButton(harness, "Save SRT").click();
  await flush();
  const duringSave = panelLineTextInput(panelLine(harness, 1));
  duringSave.value = "edited during save";
  duringSave.fire("input");

  // The reload right after the save still reports the old revision (a stale read). The newer edits must
  // survive and the pending rebase must not be thrown away.
  harness.setNextStateTiming({ srt_text: oldText, srt_hash: "srt-rev-1" });
  harness.releaseSave();
  await flush();
  assert.equal(stem.timing.srt_hash, "srt-saved-1", "the save committed a new revision");
  assert.match(panelLine(harness, 1).children[0].textContent, /edited during save/, "the stale read never overwrites the edits");
  assert.equal(harness.toasts.some((entry) => /unsaved line edits were discarded/.test(entry.message)), false);
  assert.equal(panelButton(harness, "Save SRT").disabled, false, "the draft is still usable");

  // The next reload returns the committed revision: the edits are rebased onto exactly that revision.
  await panel.reload();
  await flush();
  assert.match(panelLine(harness, 1).children[0].textContent, /edited during save/);
  assert.equal(panelLineTextInput(panelLine(harness, 1)).value, "edited during save");
  assert.ok(harness.toasts.some((entry) => /Saved 3 edited timing line\(s\)/.test(entry.message)));
  panelButton(harness, "Save SRT").click();
  await flush();
  assert.equal(harness.pendingSaveCalls()[0].expected_srt_hash, "srt-saved-1", "the rebased draft targets the committed revision");
  harness.releaseSave();
  await flush();
  panel.close();
});

test("a failed reload after a committed save keeps the newer edits and rebases them later", async () => {
  const stem = stemFixture();
  const harness = panelHarness([stem], { gateSave: true });
  const panel = harness.context.openTimingStemsPanel({ projectFolder: () => "C:/project" });
  await flush();

  const line1 = panelOpenLine(harness, 1);
  const text = panelLineTextInput(line1);
  text.value = "saved text";
  text.fire("input");
  panelButton(harness, "Save SRT").click();
  await flush();
  const duringSave = panelLineTextInput(panelLine(harness, 1));
  duringSave.value = "edited during save";
  duringSave.fire("input");

  harness.failStateOnce();
  harness.releaseSave();
  await flush();
  assert.equal(stem.timing.srt_hash, "srt-saved-1", "the save committed");
  assert.ok(harness.toasts.some((entry) => /could not reload the timing state/.test(entry.message)));
  assert.ok(harness.toasts.some((entry) => /Your later edits were kept/.test(entry.message)));
  assert.match(panelLine(harness, 1).children[0].textContent, /edited during save/, "the draft is still on screen");
  assert.equal(harness.toasts.some((entry) => /unsaved line edits were discarded/.test(entry.message)), false);

  // The next successful reload proves the edits were kept and rebases them onto the committed revision.
  await panel.reload();
  await flush();
  assert.match(panelLine(harness, 1).children[0].textContent, /edited during save/);
  panelButton(harness, "Save SRT").click();
  await flush();
  assert.equal(harness.pendingSaveCalls()[0].expected_srt_hash, "srt-saved-1");
  harness.releaseSave();
  await flush();
  panel.close();
});

test("a refused resave after a failed reload keeps the pending rebase instead of losing the edits", async () => {
  const stem = stemFixture();
  const harness = panelHarness([stem], { gateSave: true });
  const panel = harness.context.openTimingStemsPanel({ projectFolder: () => "C:/project" });
  await flush();

  const line1 = panelOpenLine(harness, 1);
  const text = panelLineTextInput(line1);
  text.value = "saved text";
  text.fire("input");
  panelButton(harness, "Save SRT").click();
  await flush();
  const duringSave = panelLineTextInput(panelLine(harness, 1));
  duringSave.value = "edited during save";
  duringSave.fire("input");
  harness.failStateOnce();
  harness.releaseSave();
  await flush();
  assert.equal(stem.timing.srt_hash, "srt-saved-1");

  // The user saves again before the panel could reload. The server refuses the stale revision; that
  // refusal must not delete the pending rebase from the committed save.
  panelButton(harness, "Save SRT").click();
  await flush();
  assert.equal(harness.pendingSaveCalls().length, 1);
  assert.equal(harness.pendingSaveCalls()[0].expected_srt_hash, "srt-rev-1");
  harness.releaseSave();
  await flush();
  assert.ok(harness.toasts.some((entry) => /changed while you were editing it/.test(entry.message)));
  assert.match(panelLine(harness, 1).children[0].textContent, /edited during save/, "the edits survive the refused resave");
  assert.equal(harness.toasts.some((entry) => /unsaved line edits were discarded/.test(entry.message)), false);

  // The reconciliation rebased them onto the committed revision; the next save targets it.
  panelButton(harness, "Save SRT").click();
  await flush();
  assert.equal(harness.pendingSaveCalls().length, 1);
  assert.equal(harness.pendingSaveCalls()[0].expected_srt_hash, "srt-saved-1");
  harness.releaseSave();
  await flush();
  assert.equal(stem.timing.srt_hash, "srt-saved-2");
  panel.close();
});

test("a third-party revision after the save is a conflict: edits are kept, not merged by line index", async () => {
  const stem = stemFixture();
  const thirdPartyText = "1\n00:00:01,000 --> 00:00:02,000\nthird party line one\n\n2\n00:00:03,000 --> 00:00:04,000\nline 2 lyrics\n\n3\n00:00:05,000 --> 00:00:06,000\nline 3 lyrics\n";
  const harness = panelHarness([stem], { gateSave: true });
  const panel = harness.context.openTimingStemsPanel({ projectFolder: () => "C:/project" });
  await flush();

  const line1 = panelOpenLine(harness, 1);
  const text = panelLineTextInput(line1);
  text.value = "saved text";
  text.fire("input");
  panelButton(harness, "Save SRT").click();
  await flush();
  const duringSave = panelLineTextInput(panelLine(harness, 1));
  duringSave.value = "edited during save";
  duringSave.fire("input");

  // Another session saves its own revision before this panel reloads.
  harness.setRevisionAfterSave({ srt_text: thirdPartyText, srt_hash: "srt-third" });
  harness.releaseSave();
  await flush();

  // The panel keeps the newer edits, refuses to merge them into the other revision, and says so.
  assert.equal(stem.timing.srt_hash, "srt-third");
  assert.match(String(stem.timing.srt_text), /third party line one/, "the other revision is untouched");
  assert.match(panelLine(harness, 1).children[0].textContent, /edited during save/, "the edits are preserved, not replaced by the third-party lines");
  assert.doesNotMatch(panelLine(harness, 1).children[0].textContent, /third party line one/);
  assert.ok(harness.toasts.some((entry) => /changed somewhere else after this save/.test(entry.message)));
  const conflictNotice = panelAll(harness).find((element) => /changed somewhere else after this save/.test(element.ownText || ""));
  assert.ok(conflictNotice, "the conflict is surfaced in the panel");
  assert.match(conflictNotice.ownText, /saved revision srt-save/, "the committed revision is named");
  assert.match(conflictNotice.ownText, /now srt-thir/, "the other revision is named");
  assert.equal(panelButton(harness, "Save SRT").disabled, true, "the edits cannot be saved over the other revision");

  // The conflict survives a routine reload until it is explicitly discarded.
  await panel.reload();
  await flush();
  assert.match(panelLine(harness, 1).children[0].textContent, /edited during save/);

  panelButton(harness, "Discard edits").click();
  await flush();
  assert.match(panelLine(harness, 1).children[0].textContent, /third party line one/, "the saved lines are shown again");
  assert.equal(panelButton(harness, "Save SRT").disabled, false);
  assert.equal(panelAll(harness).some((element) => /changed somewhere else after this save/.test(element.ownText || "")), false);
  panel.close();
});

test("a candidate whose saved cue changed is not re-prepared and needs a new candidate", async () => {
  const stem = stemFixture();
  const harness = panelHarness([stem]);
  const panel = harness.context.openTimingStemsPanel({ projectFolder: () => "C:/project" });
  await flush();
  await openWhisperxCandidates(harness, "1");

  // Edit the line the candidate was aligned against, then save it.
  const line1 = panelOpenLine(harness, 1);
  const text = panelLineTextInput(line1);
  text.value = "rewritten line one";
  text.fire("input");
  panelButton(harness, "Save SRT").click();
  await flush();
  assert.match(panelSummaryOf(panelByLine(harness, 1)).textContent, /Needs re-prepare/);

  const prepareCalls = () => harness.calls.filter((call) => call.url.endsWith("/timing_stems/refine_prepare"));
  const applyCalls = () => harness.calls.filter((call) => call.url.endsWith("/timing_stems/refine_apply"));
  panelButtonIn(panelByLine(harness, 1), "Accept candidate").click();
  await flush();

  // No crop is prepared for a cue this candidate never saw, and nothing is applied or deleted.
  assert.deepEqual(prepareCalls(), []);
  assert.deepEqual(applyCalls(), []);
  assert.equal(harness.cropDeleteCalls().length, 0);
  const blocked = panelByLine(harness, 1);
  assert.ok(blocked, "the candidate is kept for review");
  assert.match(panelSummaryOf(blocked).textContent, /Needs a new candidate/);
  assert.match(blocked.textContent, /saved lyric or timing changed after this WhisperX candidate was aligned/);
  assert.equal(panelButtonIn(blocked, "Accept candidate").disabled, true, "Accept is disabled for a candidate that needs a new alignment");
  assert.ok(harness.toasts.some((entry) => /Discard it and refine the line again/.test(entry.message)));
  panel.close();
});

test("a cue that changes during re-prepare deletes the unused crop and blocks the candidate", async () => {
  const stem = stemFixture();
  const harness = panelHarness([stem], { gatePrepare: true });
  const panel = harness.context.openTimingStemsPanel({ projectFolder: () => "C:/project" });
  await flush();
  await openWhisperxCandidates(harness, "1,2");

  // Accept line 1 so line 2 is marked for a lazy rebind.
  panelButtonIn(panelByLine(harness, 1), "Accept candidate").click();
  await flush();
  assert.match(panelSummaryOf(panelByLine(harness, 2)).textContent, /Needs re-prepare/);

  panelButtonIn(panelByLine(harness, 2), "Accept held candidate").click();
  await flush();
  assert.deepEqual(harness.pendingPrepareLines(), [2], "the re-prepare is in flight");

  // Another tab saves a rewritten lyric for line 2 while the prepare is in flight.
  stem.timing.srt_text = "1\n00:00:01,000 --> 00:00:02,000\nline 1 lyrics\n\n2\n00:00:03,000 --> 00:00:04,000\nline 2 rewritten elsewhere\n\n3\n00:00:05,000 --> 00:00:06,000\nline 3 lyrics\n";
  stem.timing.srt_hash = "srt-rev-cross-tab";
  harness.releasePrepare(2);
  await flush();

  // The fresh crop is deleted best-effort, nothing is applied, and the candidate is not retryable.
  assert.deepEqual(harness.cropDeleteCalls().map((call) => call.body.crop_token), ["rebind-2-1"]);
  assert.deepEqual(harness.calls.filter((call) => call.url.endsWith("/timing_stems/refine_apply")).map((call) => call.body.line), [1]);
  const blocked = panelByLine(harness, 2);
  assert.ok(blocked, "the candidate is kept, without its leaked crop");
  assert.match(panelSummaryOf(blocked).textContent, /Needs a new candidate/);
  assert.match(blocked.textContent, /changed while it was being re-prepared/);
  assert.ok(harness.toasts.some((entry) => /changed while it was being re-prepared/.test(entry.message)));
  assert.equal(panelButtonIn(blocked, "Accept held candidate").disabled, true);
  panel.close();
});

test("an apply failure caused by a changed saved SRT marks the candidate for a fresh rebind", async () => {
  const harness = panelHarness([stemFixture()], {
    failApply: true,
    applyFailureMessage: "The saved SRT for 'Lead vocal' changed while this refinement was queued, so the result was not applied.",
  });
  const panel = harness.context.openTimingStemsPanel({ projectFolder: () => "C:/project" });
  await flush();
  await openWhisperxCandidates(harness, "1");

  panelButtonIn(panelByLine(harness, 1), "Accept candidate").click();
  await flush();
  const kept = panelByLine(harness, 1);
  assert.ok(kept, "the candidate is preserved");
  assert.notEqual(kept.dataset.status, "failed", "an apply failure is not an alignment failure");
  assert.match(panelSummaryOf(kept).textContent, /Needs re-prepare/, "the revision mismatch asks for a fresh binding");
  assert.match(kept.textContent, /could not be applied/);
  assert.ok(panelButtonIn(kept, "Review audio"));
  assert.ok(panelButtonIn(kept, "Reject candidate"));

  // The next Accept prepares a fresh binding first, then applies successfully.
  harness.setApplyFails(false);
  harness.setApplyFailureMessage("");
  panelButtonIn(panelByLine(harness, 1), "Accept candidate").click();
  await flush();
  assert.deepEqual(harness.calls.filter((call) => call.url.endsWith("/timing_stems/refine_prepare")).map((call) => call.body.line), [1]);
  assert.equal(harness.calls.filter((call) => call.url.endsWith("/timing_stems/refine_apply")).length, 2);
  assert.match(panelSummaryOf(panelByLine(harness, 1)).textContent, /Accepted/);
  assert.deepEqual(harness.cropDeleteCalls().map((call) => call.body.crop_token), ["crop-1-1"],
    "the old binding is replaced and its crop deleted");
  panel.close();
});

test("an auto alignment failure deletes the pending or accepted crop it displaces", async () => {
  const enableAutoAccept = (harness) => {
    const auto = panelAll(harness).find((element) => element.tagName === "INPUT"
      && element.labelText === "Auto-accept quality-passing WhisperX candidates after getting them");
    auto.checked = true;
    auto.fire("change");
  };

  // Pending candidate displaced by the failure card.
  const pendingHarness = panelHarness([stemFixture()]);
  const pendingPanel = pendingHarness.context.openTimingStemsPanel({ projectFolder: () => "C:/project" });
  await flush();
  await openWhisperxCandidates(pendingHarness, "1");
  assert.match(panelSummaryOf(panelByLine(pendingHarness, 1)).textContent, /Ready to accept/);
  pendingHarness.setFailLines([1]);
  enableAutoAccept(pendingHarness);
  panelButton(pendingHarness, "Refine selected").click();
  await flush();
  assert.equal(panelByLine(pendingHarness, 1).dataset.status, "failed");
  assert.deepEqual(pendingHarness.cropDeleteCalls().map((call) => call.body.crop_token), ["crop-1-1"],
    "the displaced pending crop is deleted");
  pendingPanel.close();

  // Accepted history displaced by the failure card.
  const acceptedHarness = panelHarness([stemFixture()]);
  const acceptedPanel = acceptedHarness.context.openTimingStemsPanel({ projectFolder: () => "C:/project" });
  await flush();
  await openWhisperxCandidates(acceptedHarness, "1");
  panelButtonIn(panelByLine(acceptedHarness, 1), "Accept candidate").click();
  await flush();
  assert.match(panelSummaryOf(panelByLine(acceptedHarness, 1)).textContent, /Accepted/);
  acceptedHarness.setFailLines([1]);
  enableAutoAccept(acceptedHarness);
  panelButton(acceptedHarness, "Refine selected").click();
  await flush();
  assert.equal(panelByLine(acceptedHarness, 1).dataset.status, "failed");
  assert.deepEqual(acceptedHarness.cropDeleteCalls().map((call) => call.body.crop_token), ["crop-1-1"],
    "the displaced accepted-history crop is deleted");
  acceptedPanel.close();
});

// --- Timing Stems settings persistence -----------------------------------------------------------
// The panel's options (engine, padding, model, auto/VAD/gap switches) are saved with the Builder
// session under `timing_stem_settings`, beside the `timing_stems` stem/approval snapshot.

const settingsDefaults = JSON.parse(JSON.stringify(run("TIMING_STEM_SETTINGS_DEFAULTS")));
const normalizeSettings = (value) => JSON.parse(JSON.stringify(run(`normalizeTimingStemSettings(${JSON.stringify(value ?? null)})`)));
const settingsFromSession = (session) => JSON.parse(JSON.stringify(run(`timingStemSettingsFromSession(${JSON.stringify(session ?? null)})`)));

test("timing stem settings: defaults, saved-value merge and old-session compatibility", () => {
  assert.deepEqual(settingsDefaults, {
    refineEngine: "stable-ts",
    refinePadding: 0.5,
    modelName: "large-v3",
    autoRefineAfterGeneration: false,
    autoAcceptWhisperx: false,
    vadGuidedWhisperx: false,
    adjustGaps: false,
    gapDurationThreshold: 0.75,
    gapOneSection: false,
    refineAdjustGaps: false,
    sceneLengthSettings: { minSeconds: 1, targetSeconds: 8, varianceSeconds: 2 },
  });
  assert.deepEqual(normalizeSettings(null), settingsDefaults);
  assert.deepEqual(normalizeSettings({}), settingsDefaults);
  // Every session saved before this object existed opens on the defaults.
  assert.deepEqual(settingsFromSession({}), settingsDefaults);
  assert.deepEqual(settingsFromSession(null), settingsDefaults);
  assert.deepEqual(settingsFromSession({ timing_stems: { stems: [] } }), settingsDefaults);

  // Saved values win; every other control keeps its default.
  const saved = {
    refineEngine: "whisperx",
    refinePadding: 0.8,
    modelName: "medium",
    autoRefineAfterGeneration: true,
    autoAcceptWhisperx: true,
    vadGuidedWhisperx: true,
    adjustGaps: true,
    gapDurationThreshold: 0.4,
    gapOneSection: true,
    refineAdjustGaps: true,
  };
  const merged = settingsFromSession({ timing_stem_settings: saved });
  assert.deepEqual(merged, { ...settingsDefaults, ...saved });
  // A partial object (a newer build adding a setting) merges over the defaults.
  assert.deepEqual(normalizeSettings({ refineEngine: "whisperx" }), { ...settingsDefaults, refineEngine: "whisperx" });

  // Values this build no longer accepts fall back instead of breaking a control.
  const cleaned = normalizeSettings({ refineEngine: "bogus", refinePadding: 9, modelName: "not-a-model", gapDurationThreshold: -3, autoAcceptWhisperx: "yes" });
  assert.equal(cleaned.refineEngine, "stable-ts");
  assert.equal(cleaned.refinePadding, 1);
  assert.equal(cleaned.modelName, "large-v3");
  assert.equal(cleaned.gapDurationThreshold, 0);
  assert.equal(cleaned.autoAcceptWhisperx, false);

  // Scene-length settings are shared, read-only in the planner and editable in Transcribe Lyrics.
  assert.deepEqual(normalizeSettings({ sceneLengthSettings: { minSeconds: 2, targetSeconds: 6.5, varianceSeconds: 1.5 } }).sceneLengthSettings, {
    minSeconds: 2, targetSeconds: 6.5, varianceSeconds: 1.5,
  });
  assert.deepEqual(normalizeSettings({ sceneLengthSettings: { minSeconds: "bad", targetSeconds: -1, varianceSeconds: "bad" } }).sceneLengthSettings, {
    minSeconds: 1, targetSeconds: 1, varianceSeconds: 2,
  });
  assert.deepEqual(normalizeSettings({ sceneLengthSettings: { minSeconds: 12, targetSeconds: 8, varianceSeconds: 2 } }).sceneLengthSettings, {
    minSeconds: 12, targetSeconds: 12, varianceSeconds: 2,
  });
  assert.deepEqual(settingsFromSession({ timing_stem_settings: { sceneLengthSettings: { minSeconds: 3, targetSeconds: 7, varianceSeconds: 0.5 } } }).sceneLengthSettings, {
    minSeconds: 3, targetSeconds: 7, varianceSeconds: 0.5,
  });

  // Unknown keys ride through, so a setting a newer build saved is not dropped by this one.
  assert.equal(normalizeSettings({ futureFlag: true }).futureFlag, true);

  // A save/load roundtrip is lossless.
  assert.deepEqual(normalizeSettings(JSON.parse(JSON.stringify(merged))), merged);
});

test("session save/load carries timing_stem_settings beside the stem snapshot", () => {
  // The session factory needs the whole Builder UI, so the write/read wiring is asserted at source
  // level here; the merge and default behavior above is tested for real.
  const source = readBuilderModule("session.mjs");
  assert.match(source, /timing_stem_settings: normalizeTimingStemSettings\(state\.timingStemSettings\)/);
  assert.equal(
    (source.match(/state\.timingStemSettings = timingStemSettingsFromSession\(/g) || []).length,
    2,
    "both the refresh-from-saved-session path and the project load path hydrate the settings",
  );
  assert.match(source, /timing_stems: state\.timingStems \|\| null/, "the stem/approval snapshot stays its own key");
});

const findSettingsSelect = (harness, optionValue) => harness.document.body.all()
  .find((element) => element.tagName === "SELECT" && element.children.some((option) => option.value === optionValue));
const findSettingsCheckbox = (harness, label) => harness.document.body.all()
  .find((element) => element.tagName === "INPUT" && String(element.labelText || "").startsWith(label));
const findNumberInput = (harness, min) => harness.document.body.all()
  .find((element) => element.tagName === "INPUT" && element.type === "number" && String(element.min) === String(min));

async function openSettingsPanel(settings, onChange) {
  const harness = panelHarness([stemFixture()]);
  const changes = [];
  const panel = harness.context.openTimingStemsPanel({
    projectFolder: () => "C:/project",
    settings,
    onSettingsChange: (next) => {
      changes.push(JSON.parse(JSON.stringify(next)));
      return onChange ? onChange(next) : { ok: true };
    },
  });
  await flush();
  return { harness, panel, changes };
}

test("panel opens on the saved timing settings instead of the defaults", async () => {
  const saved = {
    refineEngine: "whisperx",
    refinePadding: 0.8,
    modelName: "medium",
    autoRefineAfterGeneration: true,
    autoAcceptWhisperx: true,
    vadGuidedWhisperx: true,
    adjustGaps: true,
    gapDurationThreshold: 0.4,
    gapOneSection: true,
  };
  const { harness, panel } = await openSettingsPanel(saved);
  assert.equal(findSettingsSelect(harness, "whisperx").value, "whisperx");
  assert.equal(findSettingsSelect(harness, "large-v3").value, "medium");
  assert.equal(findNumberInput(harness, "0.25").value, "0.8");
  assert.equal(findNumberInput(harness, "0").value, "0.4");
  assert.equal(findSettingsCheckbox(harness, "Auto-refine all lines").checked, true);
  assert.equal(findSettingsCheckbox(harness, "Auto-accept quality-passing").checked, true);
  assert.equal(findSettingsCheckbox(harness, "Use VAD/energy-guided").checked, true);
  assert.equal(findSettingsCheckbox(harness, "Adjust gap timings with Stable-ts").checked, true);
  assert.equal(findSettingsCheckbox(harness, "Use one nonspeech section").checked, true);
  panel.close();

  // A panel with no saved object still opens on today's defaults.
  const fresh = await openSettingsPanel();
  assert.equal(findSettingsSelect(fresh.harness, "whisperx").value, "stable-ts");
  assert.equal(findSettingsSelect(fresh.harness, "large-v3").value, "large-v3");
  assert.equal(findNumberInput(fresh.harness, "0.25").value, "0.5");
  assert.equal(findNumberInput(fresh.harness, "0").value, "0.75");
  assert.equal(findSettingsCheckbox(fresh.harness, "Auto-accept quality-passing"), undefined, "auto-accept stays WhisperX-only");
  assert.equal(findSettingsCheckbox(fresh.harness, "Auto-refine all lines").checked, false);
  assert.equal(findSettingsCheckbox(fresh.harness, "Use VAD/energy-guided").checked, false);
  assert.equal(findSettingsCheckbox(fresh.harness, "Adjust gap timings with Stable-ts").checked, false);
  assert.equal(findSettingsCheckbox(fresh.harness, "Use one nonspeech section").checked, false);
  assert.equal(findSettingsCheckbox(fresh.harness, "Adjust gap timings during refinement").checked, false);
  fresh.panel.close();
});

test("each setting control reports the updated object, with every other setting preserved", async () => {
  const cases = [
    {
      name: "Whisper model",
      apply: (harness) => { const control = findSettingsSelect(harness, "large-v3"); control.value = "small"; control.fire("change"); },
      expect: { modelName: "small" },
    },
    {
      name: "auto-refine after generation",
      apply: (harness) => { const control = findSettingsCheckbox(harness, "Auto-refine all lines"); control.checked = true; control.fire("change"); },
      expect: { autoRefineAfterGeneration: true },
    },
    {
      name: "Stable-ts gap adjustment",
      apply: (harness) => { const control = findSettingsCheckbox(harness, "Adjust gap timings with Stable-ts"); control.checked = true; control.fire("change"); },
      expect: { adjustGaps: true },
    },
    {
      name: "VAD-guided WhisperX",
      apply: (harness) => { const control = findSettingsCheckbox(harness, "Use VAD/energy-guided"); control.checked = true; control.fire("change"); },
      expect: { vadGuidedWhisperx: true },
    },
    {
      name: "gap duration threshold",
      apply: (harness) => { const control = findNumberInput(harness, "0"); control.value = "0.4"; control.fire("change"); },
      expect: { gapDurationThreshold: 0.4 },
    },
    {
      name: "one nonspeech section per gap",
      apply: (harness) => { const control = findSettingsCheckbox(harness, "Use one nonspeech section"); control.checked = true; control.fire("change"); },
      expect: { gapOneSection: true },
    },
    {
      name: "adjust gaps during refinement",
      apply: (harness) => { const control = findSettingsCheckbox(harness, "Adjust gap timings during refinement"); control.checked = true; control.fire("change"); },
      expect: { refineAdjustGaps: true },
    },
    {
      name: "refinement padding",
      apply: (harness) => { const control = findNumberInput(harness, "0.25"); control.value = "0.9"; control.fire("change"); },
      expect: { refinePadding: 0.9 },
    },
    {
      name: "refinement engine",
      apply: (harness) => { const control = findSettingsSelect(harness, "whisperx"); control.value = "whisperx"; control.fire("change"); },
      expect: { refineEngine: "whisperx" },
    },
    {
      name: "auto-accept WhisperX candidates",
      settings: { refineEngine: "whisperx" },
      apply: (harness) => { const control = findSettingsCheckbox(harness, "Auto-accept quality-passing"); control.checked = true; control.fire("change"); },
      expect: { autoAcceptWhisperx: true },
    },
  ];
  for (const item of cases) {
    const { harness, panel, changes } = await openSettingsPanel(item.settings);
    item.apply(harness);
    await flush();
    assert.equal(changes.length, 1, `${item.name} persists once`);
    assert.deepEqual(
      normalizeSettings(changes[0]),
      { ...settingsDefaults, ...(item.settings || {}), ...item.expect },
      `${item.name} sends the whole object with the new value`,
    );
    panel.close();
  }
});

test("number settings update on typing but save on change only", async () => {
  const { harness, panel, changes } = await openSettingsPanel();
  const padding = findNumberInput(harness, "0.25");
  padding.value = "0.7";
  padding.fire("input");
  await flush();
  assert.deepEqual(changes, [], "typing alone does not write the session");
  padding.fire("change");
  await flush();
  assert.deepEqual(changes.map((change) => change.refinePadding), [0.7]);
  panel.close();
});

test("a reopened panel reuses the last saved settings (panel-close / reload case)", async () => {
  const first = await openSettingsPanel();
  const engine = findSettingsSelect(first.harness, "whisperx");
  engine.value = "whisperx";
  engine.fire("change");
  const padding = findNumberInput(first.harness, "0.25");
  padding.value = "0.9";
  padding.fire("change");
  await flush();
  const saved = first.changes[first.changes.length - 1];
  first.panel.close();

  const second = await openSettingsPanel(saved);
  assert.equal(findSettingsSelect(second.harness, "whisperx").value, "whisperx");
  assert.equal(findNumberInput(second.harness, "0.25").value, "0.9");
  second.panel.close();
});

test("a failed settings save warns instead of pretending the setting persisted", async () => {
  const failing = await openSettingsPanel({}, async () => ({ ok: false, message: "The timing settings could not be saved with the project." }));
  const control = findSettingsCheckbox(failing.harness, "Use VAD/energy-guided");
  control.checked = true;
  control.fire("change");
  await flush();
  assert.equal(failing.changes.length, 1);
  assert.equal(failing.harness.toasts.length, 1);
  assert.equal(failing.harness.toasts[0].isError, true);
  assert.match(failing.harness.toasts[0].message, /could not be saved/);
  failing.panel.close();

  // A rejected save is reported too, and the same value can be retried.
  let attempts = 0;
  const rejecting = await openSettingsPanel({}, () => {
    attempts += 1;
    if (attempts === 1) throw new Error("the server is offline");
    return { ok: true };
  });
  const retried = findSettingsCheckbox(rejecting.harness, "Use VAD/energy-guided");
  retried.checked = true;
  retried.fire("change");
  await flush();
  assert.equal(rejecting.harness.toasts.length, 1);
  assert.match(rejecting.harness.toasts[0].message, /server is offline/);
  retried.fire("change");
  await flush();
  assert.equal(attempts, 2, "a failed save can be retried with the same value");
  rejecting.panel.close();
});

// --- Full-song visual editor: waveform drags, keyboard navigation and lifecycle -------------------

const panelVisualCanvas = (harness) => panelAll(harness)
  .find((element) => element["data-slot"] === "timing-visual-canvas");
const panelVisualEditor = (harness) => panelAll(harness)
  .find((element) => element["data-slot"] === "timing-visual-editor");

// The fake canvas is 640px wide over the stem's 40s song, so one second is 16px.
const visualX = (seconds) => Math.round(Number(seconds) * 16);

function dragVisualHandle(harness, { from, to }) {
  const canvas = panelVisualCanvas(harness);
  assert.ok(canvas, "the waveform canvas is rendered");
  canvas.fire("pointerdown", { clientX: visualX(from), button: 0, pointerId: 7 });
  canvas.fire("pointermove", { clientX: visualX(to), pointerId: 7 });
  canvas.fire("pointerup", { clientX: visualX(to), pointerId: 7 });
}

test("dragging the selected line's edge edits the draft only and Save SRT sends just that change", async () => {
  const stem = stemFixture();
  const harness = panelHarness([stem]);
  const panel = harness.context.openTimingStemsPanel({ projectFolder: () => "C:/project" });
  await flush();

  const saveCalls = () => harness.calls.filter((call) => call.url.endsWith("/timing_stems/save_lines"));
  const refineCalls = () => harness.calls.filter((call) => call.url.endsWith("/timing_stems/refine_whisperx")
    || call.url.endsWith("/timing_stems/refine_stablets_candidate"));

  dragVisualHandle(harness, { from: 2, to: 2.5 });
  await flush();

  // The drag is a draft edit: no request, and the selected line's end field shows the new time.
  assert.equal(saveCalls().length, 0, "a drag never saves by itself");
  assert.equal(refineCalls().length, 0, "a drag never re-aligns the audio");
  const detail = panelLineDetailPanel(harness, 1);
  assert.equal(panelLineTimeInput(detail, "end").value, "2.500", "the dragged time lands in the draft");
  assert.equal(panelLineTimeInput(detail, "start").value, "1.000", "the other edge is untouched");
  assert.match(panelAll(harness).map((element) => element.textContent).find((text) => /Edited lines are not saved yet/.test(text)) || "", /Edited line\(s\): 1/, "only line 1 is reported as edited");

  // Saving sends the complete contiguous list, with only line 1 changed.
  panelButton(harness, "Save SRT").click();
  await flush();
  assert.equal(saveCalls().length, 1);
  const body = saveCalls()[0].body;
  assert.deepEqual(JSON.parse(JSON.stringify(body.lines[0])), { index: 1, source_index: 1, start: 1, end: 2.5, text: "line 1 lyrics" });
  assert.deepEqual(JSON.parse(JSON.stringify(body.lines[1])), { index: 2, source_index: 2, start: 3, end: 4, text: "line 2 lyrics" });
  assert.deepEqual(JSON.parse(JSON.stringify(body.lines[2])), { index: 3, source_index: 3, start: 5, end: 6, text: "line 3 lyrics" });
  panel.close();
});

test("dragging an abutting boundary moves exactly the two touching lines", async () => {
  // Lines 1 and 2 touch at 2.000s (A.end == B.start); line 3 is separate.
  const stem = stemFixture({
    srt_text: "1\n00:00:01,000 --> 00:00:02,000\nline 1 lyrics\n\n2\n00:00:02,000 --> 00:00:03,000\nline 2 lyrics\n\n3\n00:00:05,000 --> 00:00:06,000\nline 3 lyrics\n",
  });
  const harness = panelHarness([stem]);
  const panel = harness.context.openTimingStemsPanel({ projectFolder: () => "C:/project" });
  await flush();

  // Drag line 1's end (the shared boundary) from 2.0s to 2.5s.
  dragVisualHandle(harness, { from: 2, to: 2.5 });
  await flush();

  panelButton(harness, "Save SRT").click();
  await flush();
  const save = harness.calls.filter((call) => call.url.endsWith("/timing_stems/save_lines"))[0];
  assert.deepEqual(JSON.parse(JSON.stringify(save.body.lines)), [
    { index: 1, source_index: 1, start: 1, end: 2.5, text: "line 1 lyrics" },
    { index: 2, source_index: 2, start: 2.5, end: 3, text: "line 2 lyrics" },
    { index: 3, source_index: 3, start: 5, end: 6, text: "line 3 lyrics" },
  ], "the shared boundary moves both lines and nothing cascades to line 3");

  // The same drag on a non-abutting line moves only that line.
  panel.close();
});

test("shrinking an abutting line's end leaves the next line's start unchanged", async () => {
  const stem = stemFixture({
    srt_text: "1\n00:00:01,000 --> 00:00:02,000\nline 1 lyrics\n\n2\n00:00:02,000 --> 00:00:03,000\nline 2 lyrics\n\n3\n00:00:05,000 --> 00:00:06,000\nline 3 lyrics\n",
  });
  const harness = panelHarness([stem]);
  const panel = harness.context.openTimingStemsPanel({ projectFolder: () => "C:/project" });
  await flush();

  // Line 1 ends at 2.0s where line 2 starts; drag it earlier to 1.5s. Only line 1 shrinks.
  dragVisualHandle(harness, { from: 2, to: 1.5 });
  await flush();
  assert.match(panelVisualCanvas(harness)["aria-label"], /Selected line 1: 1\.000 to 1\.500 seconds/);

  panelButton(harness, "Save SRT").click();
  await flush();
  const save = harness.calls.filter((call) => call.url.endsWith("/timing_stems/save_lines"))[0];
  assert.deepEqual(JSON.parse(JSON.stringify(save.body.lines)), [
    { index: 1, source_index: 1, start: 1, end: 1.5, text: "line 1 lyrics" },
    { index: 2, source_index: 2, start: 2, end: 3, text: "line 2 lyrics" },
    { index: 3, source_index: 3, start: 5, end: 6, text: "line 3 lyrics" },
  ], "the gap opens at 1.5s and line 2 stays at its saved start");
  panel.close();
});

test("growing an abutting line's start earlier moves the previous line's end", async () => {
  const stem = stemFixture({
    srt_text: "1\n00:00:01,000 --> 00:00:02,000\nline 1 lyrics\n\n2\n00:00:02,000 --> 00:00:03,000\nline 2 lyrics\n\n3\n00:00:05,000 --> 00:00:06,000\nline 3 lyrics\n",
  });
  const harness = panelHarness([stem]);
  const panel = harness.context.openTimingStemsPanel({ projectFolder: () => "C:/project" });
  await flush();

  panelOpenLine(harness, 2);
  // Line 2 starts at 2.0s where line 1 ends; drag it earlier to 1.5s. The pair stays touching.
  dragVisualHandle(harness, { from: 2, to: 1.5 });
  await flush();
  assert.match(panelVisualCanvas(harness)["aria-label"], /Selected line 2: 1\.500 to 3\.000 seconds/);

  panelButton(harness, "Save SRT").click();
  await flush();
  const save = harness.calls.filter((call) => call.url.endsWith("/timing_stems/save_lines"))[0];
  assert.deepEqual(JSON.parse(JSON.stringify(save.body.lines)), [
    { index: 1, source_index: 1, start: 1, end: 1.5, text: "line 1 lyrics" },
    { index: 2, source_index: 2, start: 1.5, end: 3, text: "line 2 lyrics" },
    { index: 3, source_index: 3, start: 5, end: 6, text: "line 3 lyrics" },
  ], "the shared boundary moves both touching lines and line 3 is untouched");
  panel.close();
});

test("shrinking an abutting line's start later leaves the previous line's end unchanged", async () => {
  const stem = stemFixture({
    srt_text: "1\n00:00:01,000 --> 00:00:02,000\nline 1 lyrics\n\n2\n00:00:02,000 --> 00:00:03,000\nline 2 lyrics\n\n3\n00:00:05,000 --> 00:00:06,000\nline 3 lyrics\n",
  });
  const harness = panelHarness([stem]);
  const panel = harness.context.openTimingStemsPanel({ projectFolder: () => "C:/project" });
  await flush();

  panelOpenLine(harness, 2);
  // Line 2 starts at 2.0s where line 1 ends; drag it later to 2.5s. Only line 2 shrinks.
  dragVisualHandle(harness, { from: 2, to: 2.5 });
  await flush();
  assert.match(panelVisualCanvas(harness)["aria-label"], /Selected line 2: 2\.500 to 3\.000 seconds/);

  panelButton(harness, "Save SRT").click();
  await flush();
  const save = harness.calls.filter((call) => call.url.endsWith("/timing_stems/save_lines"))[0];
  assert.deepEqual(JSON.parse(JSON.stringify(save.body.lines)), [
    { index: 1, source_index: 1, start: 1, end: 2, text: "line 1 lyrics" },
    { index: 2, source_index: 2, start: 2.5, end: 3, text: "line 2 lyrics" },
    { index: 3, source_index: 3, start: 5, end: 6, text: "line 3 lyrics" },
  ], "line 1 keeps its saved end while line 2 shrinks");
  panel.close();
});

test("one abutting drag that grows and then shrinks leaves the neighbour at its saved value", async () => {
  const stem = stemFixture({
    srt_text: "1\n00:00:01,000 --> 00:00:02,000\nline 1 lyrics\n\n2\n00:00:02,000 --> 00:00:03,000\nline 2 lyrics\n\n3\n00:00:05,000 --> 00:00:06,000\nline 3 lyrics\n",
  });
  const harness = panelHarness([stem]);
  const panel = harness.context.openTimingStemsPanel({ projectFolder: () => "C:/project" });
  await flush();

  const canvas = panelVisualCanvas(harness);
  // Abutment is captured at pointerdown; the preview grows to 2.5s (line 2 would follow), then the
  // drag shrinks to 1.5s. Only the dragged line is committed, at the final position.
  canvas.fire("pointerdown", { clientX: visualX(2), button: 0, pointerId: 11 });
  canvas.fire("pointermove", { clientX: visualX(2.5), pointerId: 11 });
  canvas.fire("pointermove", { clientX: visualX(1.5), pointerId: 11 });
  canvas.fire("pointerup", { clientX: visualX(1.5), pointerId: 11 });
  await flush();

  panelButton(harness, "Save SRT").click();
  await flush();
  const save = harness.calls.filter((call) => call.url.endsWith("/timing_stems/save_lines"))[0];
  assert.deepEqual(JSON.parse(JSON.stringify(save.body.lines)), [
    { index: 1, source_index: 1, start: 1, end: 1.5, text: "line 1 lyrics" },
    { index: 2, source_index: 2, start: 2, end: 3, text: "line 2 lyrics" },
    { index: 3, source_index: 3, start: 5, end: 6, text: "line 3 lyrics" },
  ], "the preview never leaks into the committed neighbour start");
  panel.close();
});

test("dragging a non-abutting neighbour does not move the other line", async () => {
  const stem = stemFixture();
  const harness = panelHarness([stem]);
  const panel = harness.context.openTimingStemsPanel({ projectFolder: () => "C:/project" });
  await flush();

  panelOpenLine(harness, 2);
  dragVisualHandle(harness, { from: 4, to: 4.5 });
  await flush();

  panelButton(harness, "Save SRT").click();
  await flush();
  const save = harness.calls.filter((call) => call.url.endsWith("/timing_stems/save_lines"))[0];
  assert.deepEqual(JSON.parse(JSON.stringify(save.body.lines)), [
    { index: 1, source_index: 1, start: 1, end: 2, text: "line 1 lyrics" },
    { index: 2, source_index: 2, start: 3, end: 4.5, text: "line 2 lyrics" },
    { index: 3, source_index: 3, start: 5, end: 6, text: "line 3 lyrics" },
  ], "the previous line's end stays fixed when the cues do not abut");
  panel.close();
});

test("a drag cannot overlap the next line and keeps the rest of the phrasing intact", async () => {
  const stem = stemFixture();
  const harness = panelHarness([stem]);
  const panel = harness.context.openTimingStemsPanel({ projectFolder: () => "C:/project" });
  await flush();

  // Drag line 1's end well past line 2's start (3.0s): it stops at 3.0s, never overlapping.
  dragVisualHandle(harness, { from: 2, to: 9 });
  await flush();
  assert.equal(panelLineTimeInput(panelLineDetailPanel(harness, 1), "end").value, "3.000");
  panel.close();
});

test("keyboard navigation on the waveform selects the previous and next saved line", async () => {
  const harness = panelHarness([stemFixture()]);
  const panel = harness.context.openTimingStemsPanel({ projectFolder: () => "C:/project" });
  await flush();

  assert.equal(panelLineDetailPanel(harness, 1).dataset.lineIndex, "1", "the first line starts selected");
  panelVisualCanvas(harness).fire("keydown", { key: "ArrowDown" });
  assert.equal(panelLineDetailPanel(harness, 2)?.dataset.lineIndex, "2", "Down selects the next line");
  panelVisualCanvas(harness).fire("keydown", { key: "ArrowUp" });
  assert.equal(panelLineDetailPanel(harness, 1)?.dataset.lineIndex, "1", "Up selects the previous line");
  panelVisualCanvas(harness).fire("keydown", { key: "End" });
  assert.equal(panelLineDetailPanel(harness, 3)?.dataset.lineIndex, "3", "End selects the last line");
  const reveal = harness.document.scrollCalls.at(-1);
  assert.equal(reveal?.element.dataset.lineIndex, "3", "waveform selection reveals the highlighted list row");
  assert.deepEqual(JSON.parse(JSON.stringify(reveal?.options)), { block: "nearest", inline: "nearest" });
  assert.equal(harness.document.activeElement, panelVisualCanvas(harness), "revealing the row does not take waveform focus");
  panelVisualCanvas(harness).fire("keydown", { key: "Home" });
  assert.equal(panelLineDetailPanel(harness, 1)?.dataset.lineIndex, "1", "Home selects the first line");

  // The detail panel's own buttons apply the same step rule.
  panelButton(harness, "Next line").click();
  assert.equal(panelLineDetailPanel(harness, 2)?.dataset.lineIndex, "2");
  panel.close();
});

test("pointer selection in the waveform reveals its highlighted row once, not on later renders", async () => {
  const harness = panelHarness([stemFixture()]);
  const panel = harness.context.openTimingStemsPanel({ projectFolder: () => "C:/project" });
  await flush();

  const before = harness.document.scrollCalls.length;
  const canvas = panelVisualCanvas(harness);
  // Line 3 occupies 5-6s. Clicking its body selects it rather than seeking the previously selected line.
  canvas.fire("pointerdown", { clientX: visualX(5.5), button: 0, pointerId: 17 });
  canvas.fire("pointerup", { clientX: visualX(5.5), pointerId: 17 });
  assert.equal(panelLineDetailPanel(harness, 3)?.dataset.lineIndex, "3");
  assert.equal(harness.document.scrollCalls.length, before + 1);
  const reveal = harness.document.scrollCalls.at(-1);
  assert.equal(reveal.element.dataset.lineIndex, "3");
  assert.equal(reveal.element.dataset.selected, "true", "the revealed row is the highlighted one");

  // A checkbox render is unrelated to selection and must not move the list back to that row again.
  harness.selectLines([1]);
  assert.equal(harness.document.scrollCalls.length, before + 1);
  panel.close();
});

test("the waveform and its peaks survive re-renders and are destroyed with the panel", async () => {
  const harness = panelHarness([stemFixture()]);
  const panel = harness.context.openTimingStemsPanel({ projectFolder: () => "C:/project" });
  await flush();

  const editor = panelVisualEditor(harness);
  assert.ok(editor, "the editor is rendered");
  assert.equal(harness.peaksRequests.length, 1, "the full-song peaks are requested once");
  assert.deepEqual(JSON.parse(JSON.stringify(harness.peaksRequests[0])), {
    project_folder: "C:/project",
    stem_id: "lead",
    source_hash: "source-hash",
    max_points: 8000,
  });

  // Selecting another line, ticking a checkbox and typing all re-render; the editor element is moved,
  // not rebuilt, so peaks are not refetched and playback/zoom are not reset.
  panelOpenLine(harness, 3);
  harness.selectLines([1]);
  const text = panelLineTextInput(panelLineDetailPanel(harness, 3));
  text.value = "line 3 edited";
  text.fire("input");
  assert.equal(panelVisualEditor(harness), editor, "the same editor element is reused");
  assert.equal(harness.peaksRequests.length, 1, "peaks are cached across re-renders");

  panel.close();
  assert.equal(harness.document.body.children.includes(editor), false, "closing the panel removes the editor");
});

// --- Visual editor regressions: drag abutment, live numeric sync, decoded duration, focus, guards ---

const visualEditorOf = (harness) => panelVisualEditor(harness);
const playRangeButton = (harness) => panelButton(harness, "Play line") || panelButton(harness, "Pause line");
const visualEditorText = (harness) => panelVisualEditor(harness).all().map((element) => element.ownText).join("\n");

test("a non-abutting drag stays independent even after it reaches the neighbour", async () => {
  const stem = stemFixture(); // line 1 ends at 2.000s, line 2 starts at 3.000s: not abutting
  const harness = panelHarness([stem]);
  const panel = harness.context.openTimingStemsPanel({ projectFolder: () => "C:/project" });
  await flush();

  const canvas = panelVisualCanvas(harness);
  // Drag line 1's end onto the neighbour and back again. Abutment is captured at pointerdown from the
  // saved lines, so the repeated moves never become a shared edit of line 2.
  canvas.fire("pointerdown", { clientX: visualX(2), button: 0, pointerId: 9 });
  canvas.fire("pointermove", { clientX: visualX(3), pointerId: 9 });
  canvas.fire("pointermove", { clientX: visualX(3), pointerId: 9 });
  canvas.fire("pointermove", { clientX: visualX(2.5), pointerId: 9 });
  canvas.fire("pointerup", { clientX: visualX(2.5), pointerId: 9 });
  await flush();

  panelButton(harness, "Save SRT").click();
  await flush();
  const save = harness.calls.filter((call) => call.url.endsWith("/timing_stems/save_lines"))[0];
  assert.deepEqual(JSON.parse(JSON.stringify(save.body.lines)), [
    { index: 1, source_index: 1, start: 1, end: 2.5, text: "line 1 lyrics" },
    { index: 2, source_index: 2, start: 3, end: 4, text: "line 2 lyrics" },
    { index: 3, source_index: 3, start: 5, end: 6, text: "line 3 lyrics" },
  ], "line 2's start stays exactly where it was; only line 1 changed");
  panel.close();
});

test("a numeric edit reaches the waveform immediately without rebuilding the focused field", async () => {
  const harness = panelHarness([stemFixture()]);
  const panel = harness.context.openTimingStemsPanel({ projectFolder: () => "C:/project" });
  await flush();

  const canvas = panelVisualCanvas(harness);
  assert.match(canvas["aria-label"], /Selected line 1: 1\.000 to 2\.000 seconds/);
  const detail = panelLineDetailPanel(harness, 1);
  const startInput = panelLineTimeInput(detail, "start");
  const peaksBefore = harness.peaksRequests.length;

  startInput.value = "1.500";
  startInput.fire("input");

  // No re-render: the same panel and the same focused field survive, and nothing is refetched.
  assert.equal(panelLineDetailPanel(harness, 1), detail, "the detail panel is not rebuilt");
  assert.equal(panelLineTimeInput(panelLineDetailPanel(harness, 1), "start"), startInput, "the typed field keeps its identity");
  assert.equal(harness.peaksRequests.length, peaksBefore, "a numeric edit never reloads peaks");
  // The waveform's own copy of the line now uses the typed range, so the canvas, handles and playback
  // all describe 1.500-2.000s.
  assert.match(canvas["aria-label"], /Selected line 1: 1\.500 to 2\.000 seconds/);

  // Playback starts from the edited start (the playhead seeks there), proving the range is the live one.
  playRangeButton(harness).click();
  assert.equal(visualEditorOf(harness)["data-playing"], "true");
  const position = panelVisualEditor(harness).all().find((element) => /^0:01\.500 \/ 0:40\.000$/.test(element.ownText));
  assert.ok(position, "the playhead seeks to the edited line start");
  harness.runTimers();
  panel.close();
});

test("the decoded stem duration is the media axis and the metadata only warns", async () => {
  const stem = stemFixture(); // metadata says 40s
  const harness = panelHarness([stem]);
  harness.setPeaksDuration(38); // decoded audio is 38s
  const panel = harness.context.openTimingStemsPanel({ projectFolder: () => "C:/project" });
  await flush();

  const editor = visualEditorOf(harness);
  assert.equal(editor["data-media-duration"], "38.000", "the waveform axis uses the decoded duration");
  assert.match(visualEditorText(harness), /decoded stem audio is 38\.000s but the saved timing metadata says 40\.000s/);

  // Clamping follows the decoded length: dragging the last line's end past the audio stops at 38s, not 40s.
  panelOpenLine(harness, 3);
  const xFor = (seconds) => Math.round((Number(seconds) / 38) * 640);
  const canvas = panelVisualCanvas(harness);
  canvas.fire("pointerdown", { clientX: xFor(6), button: 0, pointerId: 3 });
  canvas.fire("pointermove", { clientX: xFor(39), pointerId: 3 });
  canvas.fire("pointerup", { clientX: xFor(39), pointerId: 3 });
  assert.equal(panelLineTimeInput(panelLineDetailPanel(harness, 3), "end").value, "38.000");
  panel.close();
});

test("keyboard line navigation keeps focus on the waveform across the re-render", async () => {
  const harness = panelHarness([stemFixture()]);
  const panel = harness.context.openTimingStemsPanel({ projectFolder: () => "C:/project" });
  await flush();

  const canvas = panelVisualCanvas(harness);
  canvas.focus();
  assert.ok(harness.document.activeElement === canvas, "the canvas takes focus");

  canvas.fire("keydown", { key: "ArrowDown" });
  await flush();
  assert.equal(panelLineDetailPanel(harness, 2)?.dataset.lineIndex, "2", "the detail panel follows the keyboard");
  assert.ok(harness.document.activeElement === canvas, "focus is restored to the canvas after the re-render");

  canvas.fire("keydown", { key: "ArrowDown" });
  await flush();
  assert.ok(harness.document.activeElement === canvas, "focus stays on the canvas");
  canvas.fire("keydown", { key: "ArrowUp" });
  await flush();
  assert.equal(panelLineDetailPanel(harness, 2)?.dataset.lineIndex, "2");
  assert.ok(harness.document.activeElement === canvas, "focus stays on the canvas");
  canvas.fire("keydown", { key: "Home" });
  await flush();
  assert.ok(harness.document.activeElement === canvas, "Home/End also keep focus");
  panel.close();
});

test("playback stops when the selected range changes and keeps playing on an unchanged render", async () => {
  const harness = panelHarness([stemFixture()]);
  const panel = harness.context.openTimingStemsPanel({ projectFolder: () => "C:/project" });
  await flush();

  playRangeButton(harness).click();
  assert.equal(visualEditorOf(harness)["data-playing"], "true", "playback started for the selected line");

  // A routine render that does not change the range must not interrupt playback.
  harness.selectLines([1]);
  assert.equal(visualEditorOf(harness)["data-playing"], "true", "an unchanged render keeps playing");

  // Editing the selected range invalidates the armed guard: playback stops instead of running into it.
  const end = panelLineTimeInput(panelLineDetailPanel(harness, 1), "end");
  end.value = "1.800";
  end.fire("input");
  assert.equal(visualEditorOf(harness)["data-playing"], "false", "a changed range stops playback");

  // A reload that replaces the range while playing stops it too.
  playRangeButton(harness).click();
  assert.equal(visualEditorOf(harness)["data-playing"], "true");
  harness.selectLines([2]);
  assert.equal(visualEditorOf(harness)["data-playing"], "true", "an unrelated render still keeps playing");
  panel.close();
  // Closing the panel destroys the media element, so nothing can keep playing or fire a later guard.
  assert.equal(visualEditorOf(harness), undefined);
});

// --- Full-song visual editor: horizontal panning at zoom > 1 --------------------------------

const panRowOf = (harness) => panelAll(harness)
  .find((element) => element["data-slot"] === "timing-visual-pan");
const panRangeOf = (harness) => panelAll(harness)
  .find((element) => element.tagName === "INPUT" && element["aria-label"] === "Waveform horizontal scroll");
const panStartOf = (harness) => Number(panelVisualEditor(harness)["data-pan-start"]);
const panStateOf = (harness) => panelVisualEditor(harness)["data-pan"];
const positionLabels = (harness) => panelVisualEditor(harness).all()
  .map((element) => element.ownText)
  .filter((text) => /^\d+:\d{2}\.\d{3} \/ \d+:\d{2}\.\d{3}$/.test(text));

test("interactive zoom reaches 1024x even when the selected line is long", async () => {
  const stem = stemFixture({
    srt_text: "1\n00:00:01,000 --> 00:00:20,000\nlong selected line\n\n2\n00:00:21,000 --> 00:00:22,000\nline 2 lyrics\n\n3\n00:00:23,000 --> 00:00:24,000\nline 3 lyrics\n",
  });
  const harness = panelHarness([stem]);
  const panel = harness.context.openTimingStemsPanel({ projectFolder: () => "C:/project" });
  await flush();

  // A 19s selected line used to impose a 22.8s minimum window, making Zoom + appear to do nothing.
  // Five presses now reach 32x with a real 1.25s window, and remain enabled for closer editing.
  for (let press = 0; press < 5; press += 1) panelButton(harness, "Zoom +").click();
  assert.equal(panRangeOf(harness).max, "38.75");
  assert.equal(panelButton(harness, "Zoom +").disabled, false);

  for (let press = 5; press < 10; press += 1) panelButton(harness, "Zoom +").click();
  assert.equal(panelButton(harness, "Zoom +").disabled, true, "1024x is the explicit maximum");
  assert.equal(panRangeOf(harness).max, "39.961", "40s / 1024 rounds to a 0.039s visible window");
  panelButton(harness, "Full song").click();
  assert.equal(panRangeOf(harness).max, "0");
  panel.close();
});

test("pan controls appear only above zoom 1 and full song hides them again", async () => {
  const harness = panelHarness([stemFixture()]);
  const panel = harness.context.openTimingStemsPanel({ projectFolder: () => "C:/project" });
  await flush();

  // Zoom 1 shows the whole song, so there is nothing to pan: the row is hidden and its controls disabled.
  assert.equal(panRowOf(harness).style.display, "none", "zoom 1 hides the pan row");
  assert.equal(panRangeOf(harness).disabled, true);
  assert.equal(panRangeOf(harness)["aria-label"], "Waveform horizontal scroll", "the range is labelled for screen readers");
  assert.equal(panelButton(harness, "Pan left").disabled, true);
  assert.equal(panelButton(harness, "Pan right").disabled, true);

  // Zooming in over the 40s song gives a 20s window, pannable from 0 to 20s.
  panelButton(harness, "Zoom +").click();
  assert.notEqual(panRowOf(harness).style.display, "none", "zooming in reveals the pan row");
  assert.equal(panRangeOf(harness).disabled, false);
  assert.equal(panRangeOf(harness).min, "0");
  assert.equal(panRangeOf(harness).max, "20");

  panelButton(harness, "Full song").click();
  assert.equal(panRowOf(harness).style.display, "none", "full song hides the row and resets the pan");
  assert.equal(panStateOf(harness), "auto");
  panel.close();
});

test("pan buttons step a quarter of the visible span and the range jumps directly", async () => {
  const harness = panelHarness([stemFixture()]);
  const panel = harness.context.openTimingStemsPanel({ projectFolder: () => "C:/project" });
  await flush();
  panelButton(harness, "Zoom +").click();
  const before = positionLabels(harness);
  assert.equal(panStartOf(harness), 0, "the zoomed window starts at the song start near line 1");

  const left = () => panelButton(harness, "Pan left");
  const right = () => panelButton(harness, "Pan right");
  assert.equal(left().disabled, true, "at the start edge Pan left is disabled");
  assert.equal(right().disabled, false);

  right().click();
  assert.equal(panStartOf(harness), 5, "one press moves a quarter of the 20s window");
  assert.equal(panRangeOf(harness).value, "5", "the range follows the pan");
  left().click();
  assert.equal(panStartOf(harness), 0, "Pan left returns to the start");

  // The range jumps straight to its value rather than by a step.
  const range = panRangeOf(harness);
  range.value = "12.5";
  range.oninput();
  assert.equal(panStartOf(harness), 12.5);
  assert.equal(panRangeOf(harness).value, "12.5");

  // Panning never changes the selected line, the playhead, the draft, or the saved SRT.
  assert.deepEqual(positionLabels(harness), before, "panning is not a seek");
  assert.match(panelVisualCanvas(harness)["aria-label"], /Selected line 1: 1\.000 to 2\.000 seconds/);
  assert.equal(panelLineTimeInput(panelLineDetailPanel(harness, 1), "end").value, "2.000");
  assert.equal(harness.calls.filter((call) => call.url.endsWith("/timing_stems/save_lines")).length, 0);
  panel.close();
});

test("shift or horizontal wheel pans only above zoom 1 and leaves the playhead alone", async () => {
  const harness = panelHarness([stemFixture()]);
  const panel = harness.context.openTimingStemsPanel({ projectFolder: () => "C:/project" });
  await flush();
  const canvas = panelVisualCanvas(harness);
  let prevented = 0;
  const consume = () => { prevented += 1; };

  // At zoom 1 the listener must not steal the page scroll and must not pan.
  canvas.fire("wheel", { shiftKey: true, deltaY: 320, preventDefault: consume });
  assert.equal(prevented, 0, "zoom 1 leaves the wheel alone");
  assert.equal(panStateOf(harness), "auto");

  panelButton(harness, "Zoom +").click();
  const before = positionLabels(harness);
  // 320px of shift-wheel over the 640px canvas at a 20s window is 10s of pan.
  canvas.fire("wheel", { shiftKey: true, deltaY: 320, preventDefault: consume });
  assert.equal(prevented, 1, "a panning wheel is consumed");
  assert.equal(panStartOf(harness), 10);
  // A horizontal trackpad swipe (deltaX dominant) pans by its own delta.
  canvas.fire("wheel", { deltaX: 64, deltaY: 1, preventDefault: consume });
  assert.equal(panStartOf(harness), 12);
  // A plain vertical wheel scrolls the page instead of panning.
  canvas.fire("wheel", { deltaY: 320, preventDefault: consume });
  assert.equal(prevented, 2, "the vertical wheel is not consumed");
  assert.equal(panStartOf(harness), 12);
  // Panning never seeks or changes the selected line.
  assert.deepEqual(positionLabels(harness), before, "the playhead did not move");
  assert.match(panelVisualCanvas(harness)["aria-label"], /Selected line 1: 1\.000 to 2\.000 seconds/);
  panel.close();
});

test("manual pan survives routine renders, is exited by selection, and leaves playback and draft intact", async () => {
  const harness = panelHarness([stemFixture()]);
  const panel = harness.context.openTimingStemsPanel({ projectFolder: () => "C:/project" });
  await flush();
  panelButton(harness, "Zoom +").click();
  panelButton(harness, "Pan right").click();
  assert.equal(panStartOf(harness), 5);
  assert.equal(panStateOf(harness), "manual");

  playRangeButton(harness).click();
  assert.equal(visualEditorOf(harness)["data-playing"], "true");
  const peaksBefore = harness.peaksRequests.length;
  const positionBefore = positionLabels(harness);

  // A routine re-render that does not change the selection keeps the manual pan, playback and peaks.
  harness.selectLines([1]);
  assert.equal(panStartOf(harness), 5, "the manual pan survives a routine re-render");
  assert.equal(visualEditorOf(harness)["data-playing"], "true", "a routine render keeps playing");
  assert.equal(harness.peaksRequests.length, peaksBefore, "panning never reloads peaks");

  // Panning again while playing does not seek or stop playback.
  panelButton(harness, "Pan right").click();
  assert.equal(panStartOf(harness), 10);
  assert.equal(visualEditorOf(harness)["data-playing"], "true", "panning while playing keeps playing");
  assert.deepEqual(positionLabels(harness), positionBefore, "playing position is unchanged by pan");

  // The draft line is untouched and nothing has been saved.
  assert.equal(panelLineTimeInput(panelLineDetailPanel(harness, 1), "end").value, "2.000");
  assert.equal(harness.calls.filter((call) => call.url.endsWith("/timing_stems/save_lines")).length, 0);

  // Selecting another line exits manual pan and focuses that line.
  panelVisualCanvas(harness).fire("keydown", { key: "ArrowDown" });
  assert.equal(panStateOf(harness), "auto", "selection exits manual pan");
  assert.equal(panStartOf(harness), 0, "the window refocuses on line 2 near the song start");
  assert.match(panelVisualCanvas(harness)["aria-label"], /Selected line 2: 3\.000 to 4\.000 seconds/);
  harness.runTimers();
  panel.close();
});

// --- Add/remove a draft line: placement, focus, New state, save payload and candidate guards ------

const saveLineCalls = (harness) => harness.calls.filter((call) => call.url.endsWith("/timing_stems/save_lines"));
const refineLineCalls = (harness) => harness.calls.filter((call) => call.url.endsWith("/timing_stems/refine_whisperx")
  || call.url.endsWith("/timing_stems/refine_stablets_candidate"));

test("Add line places a cue in the gap, focuses the lyric field, blocks candidate writes and saves source_index", async () => {
  const harness = panelHarness([stemFixture()]);
  const panel = harness.context.openTimingStemsPanel({ projectFolder: () => "C:/project" });
  await flush();
  await openWhisperxCandidates(harness, "1,2");
  assert.ok(panelByLine(harness, 2), "a candidate exists for saved line 2 before the insertion");
  const refineBefore = refineLineCalls(harness).length;

  // Click empty waveform in the 2.0-3.0s gap, clear of the selected line end's 8px handle reach;
  // 2.5s is only 8px from that handle and correctly starts a drag instead of moving the playhead.
  panelVisualCanvas(harness).fire("pointerdown", { clientX: visualX(2.75), button: 0, pointerId: 3 });
  const addLine = panelButton(harness, "+ Add line");
  assert.ok(addLine, "Add line lives in the waveform transport");
  assert.equal(addLine.disabled, false);
  addLine.click();

  // The new cue is selected, revealed in the list, marked New and its lyric field has focus.
  const detail = panelLineDetailPanel(harness, 2);
  assert.ok(detail, "the new line is selected in the detail panel");
  assert.match(panelVisualCanvas(harness)["aria-label"], /Selected line 2: 2\.000 to 3\.000 seconds/);
  assert.equal(panelLineTimeInput(detail, "start").value, "2.000");
  assert.equal(panelLineTimeInput(detail, "end").value, "3.000");
  const lyric = panelLineTextInput(detail);
  assert.equal(harness.document.activeElement, lyric, "the new line's lyric field takes focus");
  assert.equal(panelLineDetails(harness).length, 4);
  const row2 = panelLineDetails(harness).find((row) => row.dataset.lineIndex === "2");
  assert.match(row2.textContent, /New — not saved/);
  assert.ok(harness.document.scrollCalls.some((call) => call.element?.dataset?.lineIndex === "2"), "the new line's row is revealed");
  assert.match(detail.textContent, /New — not saved/);
  assert.equal(panelVisualEditor(harness)["data-add-line"], "blocked");
  assert.equal(saveLineCalls(harness).length, 0, "Add line never saves");
  assert.equal(refineLineCalls(harness).length, refineBefore, "Add line never refines");

  // The saved line 2 candidate followed its cue to line 3; nothing was attached to the new line.
  assert.equal(Boolean(panelByLine(harness, 2)), false, "no candidate is attached to the new line");
  const movedCandidate = panelByLine(harness, 3);
  assert.ok(movedCandidate, "the saved line's candidate moved with it");
  const accept = panelButtonIn(movedCandidate, "Accept held candidate");
  assert.equal(accept.disabled, true);
  assert.match(accept.title, /Save SRT or remove the new line first/);
  assert.equal(panelButtonIn(movedCandidate, "Review audio").disabled, true);
  const refineSelected = panelButton(harness, "Refine selected");
  assert.equal(refineSelected.disabled, true);
  assert.match(refineSelected.title, /Save SRT or remove the new line first/);

  // Blank lyric blocks Save SRT (no request), then the typed lyric allows it.
  panelButton(harness, "Save SRT").click();
  await flush();
  assert.equal(saveLineCalls(harness).length, 0);
  assert.ok(harness.toasts.some((entry) => /Line 2 needs lyric text/.test(entry.message)));
  lyric.value = "inserted line lyrics";
  lyric.fire("input");
  panelButton(harness, "Save SRT").click();
  await flush();

  assert.equal(saveLineCalls(harness).length, 1);
  assert.equal(refineLineCalls(harness).length, refineBefore, "Save SRT never starts a refinement");
  assert.deepEqual(JSON.parse(JSON.stringify(saveLineCalls(harness)[0].body.lines)), [
    { index: 1, source_index: 1, start: 1, end: 2, text: "line 1 lyrics" },
    { index: 2, source_index: null, start: 2, end: 3, text: "inserted line lyrics" },
    { index: 3, source_index: 2, start: 3, end: 4, text: "line 2 lyrics" },
    { index: 4, source_index: 3, start: 5, end: 6, text: "line 3 lyrics" },
  ], "the exact complete list is sent in new timeline order");

  // After the save the added cue is an ordinary saved line: no New state, no candidate, refine allowed.
  const savedRow2 = panelLineDetails(harness).find((row) => row.dataset.lineIndex === "2");
  assert.match(savedRow2.textContent, /Not refined/);
  assert.doesNotMatch(savedRow2.textContent, /New/);
  const rebindAccept = panelButtonIn(panelByLine(harness, 3), "Accept held candidate");
  assert.equal(rebindAccept.disabled, false, "Accept remains available to re-prepare once after the save");
  assert.match(rebindAccept.title, /re-prepares this line once against the current SRT/);
  panelOpenLine(harness, 2);
  const refineAgain = refineLineCalls(harness).length;
  const engine = panelAll(harness).find((element) => element.tagName === "SELECT"
    && element.children.some((option) => option.value === "whisperx"));
  engine.value = "whisperx";
  engine.fire("change");
  panelButtonIn(panelLineDetailPanel(harness, 2), "Refine line").click();
  await flush();
  assert.equal(refineLineCalls(harness).length, refineAgain + 1, "post-save refinement is allowed");
  assert.equal(Number(refineLineCalls(harness)[refineAgain].body.line), 2);
  panel.close();
});

test("Remove new line deletes only the draft cue and puts candidates back on their saved lines", async () => {
  const harness = panelHarness([stemFixture()]);
  const panel = harness.context.openTimingStemsPanel({ projectFolder: () => "C:/project" });
  await flush();
  await openWhisperxCandidates(harness, "1,2");
  assert.ok(panelByLine(harness, 2), "candidate for saved line 2 before insertion");
  const refineBefore = refineLineCalls(harness).length;

  panelVisualCanvas(harness).fire("pointerdown", { clientX: visualX(2.75), button: 0, pointerId: 4 });
  panelButton(harness, "+ Add line").click();
  assert.ok(panelByLine(harness, 3), "insertion moved the saved line 2 candidate to line 3");
  assert.equal(Boolean(panelByLine(harness, 2)), false, "no candidate is attached to the new line");

  assert.ok(panelButtonIn(panelLineDetailPanel(harness, 2), "Remove new line"), "only a new line offers removal");
  panelButtonIn(panelLineDetailPanel(harness, 2), "Remove new line").click();

  // The draft is back to its three saved lines, and the candidate is back on line 2, not line 3.
  assert.equal(panelLineDetails(harness).length, 3);
  assert.equal(panelLineDetailPanel(harness, 2)?.dataset.lineIndex, "2", "selection falls to the cue in the removed slot");
  assert.ok(panelByLine(harness, 2), "the saved candidate returns to its saved line");
  assert.equal(Boolean(panelByLine(harness, 3)), false, "no candidate remains on the old occupied line");
  assert.equal(panelButtonIn(panelByLine(harness, 2), "Accept held candidate").disabled, false, "the candidate is usable again");
  assert.doesNotMatch(panelButton(harness, "Refine selected").title, /Save the edited lines first/, "removing the only addition leaves the draft clean");
  assert.equal(saveLineCalls(harness).length, 0, "removal never saves");
  assert.equal(refineLineCalls(harness).length, refineBefore, "removal never refines");
  panel.close();
});

test("Add and Remove new line are refused while Save SRT owns the draft", async () => {
  const harness = panelHarness([stemFixture()], { gateSave: true });
  const panel = harness.context.openTimingStemsPanel({ projectFolder: () => "C:/project" });
  await flush();

  panelVisualCanvas(harness).fire("pointerdown", { clientX: visualX(2.75), button: 0, pointerId: 5 });
  panelButton(harness, "+ Add line").click();
  const lyric = panelLineTextInput(panelLineDetailPanel(harness, 2));
  lyric.value = "saved later";
  lyric.fire("input");
  panelButton(harness, "Save SRT").click();
  await flush();
  assert.equal(harness.pendingSaveCalls().length, 1, "the save is in flight");

  const add = panelButton(harness, "+ Add line");
  assert.equal(add.disabled, true, "Add line is disabled during Save SRT");
  assert.match(add.title, /edited timing lines to finish saving|Wait for/i);
  const remove = panelLineButton(panelLineDetailPanel(harness, 2), "Remove new line");
  assert.equal(remove.disabled, true, "Remove new line is disabled during Save SRT");
  assert.match(remove.title, /edited timing lines to finish saving|Wait for/i);

  // Even a synthetic click cannot make a structural change mid-save.
  add.click();
  remove.click();
  assert.equal(panelLineDetails(harness).length, 4);
  assert.equal(harness.pendingSaveCalls()[0].lines.length, 4, "the in-flight payload is the complete list");

  harness.releaseSave();
  await flush();
  assert.equal(panelLineDetails(harness).length, 4, "the saved revision contains the added line");
  assert.match(panelLineDetails(harness).find((row) => row.dataset.lineIndex === "2").textContent, /Not refined/);
  panel.close();
});

test("discarding a conflicted draft puts candidates back on saved lines, not shifted numbers", async () => {
  const thirdPartyText = "1\n00:00:01,000 --> 00:00:02,000\nthird party line one\n\n2\n00:00:03,000 --> 00:00:04,000\nline 2 lyrics\n\n3\n00:00:05,000 --> 00:00:06,000\nline 3 lyrics\n";
  const harness = panelHarness([stemFixture()], { gateSave: true });
  const panel = harness.context.openTimingStemsPanel({ projectFolder: () => "C:/project" });
  await flush();
  await openWhisperxCandidates(harness, "1,2");

  panelVisualCanvas(harness).fire("pointerdown", { clientX: visualX(2.75), button: 0, pointerId: 6 });
  panelButton(harness, "+ Add line").click();
  assert.ok(panelByLine(harness, 3), "the insertion moved the saved line 2 candidate to line 3");
  const lyric = panelLineTextInput(panelLineDetailPanel(harness, 2));
  lyric.value = "inserted during conflict test";
  lyric.fire("input");
  panelButton(harness, "Save SRT").click();
  await flush();
  const duringSave = panelLineTextInput(panelLineDetailPanel(harness, 2));
  duringSave.value = "edited while saving";
  duringSave.fire("input");

  harness.setRevisionAfterSave({ srt_text: thirdPartyText, srt_hash: "srt-third" });
  harness.releaseSave();
  await flush();
  assert.ok(panelButton(harness, "Discard edits"), "the save conflicted and offers Discard edits");
  assert.ok(panelByLine(harness, 3), "the draft still shows the shifted candidate while conflicted");

  panelButton(harness, "Discard edits").click();
  await flush();

  // The fresh saved draft has three lines and the candidate is back on line 2, never left on line 3.
  assert.equal(panelLineDetails(harness).length, 3);
  assert.ok(panelByLine(harness, 2), "the candidate returns to its saved line");
  assert.equal(panelByLine(harness, 3), undefined);
  assert.match(panelByLine(harness, 2).children[0].textContent, /line 2 lyrics/, "the same saved cue's candidate is kept");
  assert.match(panelByLine(harness, 2).children[0].textContent, /Needs re-prepare/, "the save still marks the old binding for a lazy rebind");
  panel.close();
});
