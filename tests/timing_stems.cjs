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
  assert.deepEqual(Array.from(request.word_scores), [0.9, 0.8]);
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
