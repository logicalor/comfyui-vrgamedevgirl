const assert = require("node:assert/strict");
const vm = require("node:vm");
const { test } = require("node:test");
const { readBuilderModule, readBuilderSource } = require("./builder_source.cjs");

// Provenance: the scene planner's compiled cue-map fields must survive Builder runtime normalization.
const timelineContext = vm.createContext({
  console,
  isInstrumentalLyricText: (value) => /^\[?\s*instrumental\s*\]?$/i.test(String(value || "").trim()),
});
vm.runInContext(readBuilderModule("timeline_state.mjs"), timelineContext);
const runTimeline = (code) => vm.runInContext(code, timelineContext);
const plain = (value) => JSON.parse(JSON.stringify(value));

// The shared save boundary is loaded as a script, like the timing-stems tests.
const timingContext = vm.createContext({ console, structuredClone });
vm.runInContext(readBuilderModule("timing_stems.mjs"), timingContext);
const applyBoundary = vm.runInContext("applyTimingWithSaveBoundary", timingContext);

const plannerContext = vm.createContext({ console });
vm.runInContext(readBuilderModule("scene_planner.mjs"), plannerContext);
const plannerRun = (code) => vm.runInContext(code, plannerContext);

test("compiled cue-map provenance and exact microseconds survive runtime normalization", () => {
  const compiled = {
    type: "vocal",
    text: "one two",
    action_note: "",
    singer_id: "",
    singer_name: "",
    start: 0.25,
    end: 1.75,
    vocal_start: 0.25,
    vocal_end: 1.5,
    start_us: 250000,
    end_us: 1750000,
    vocal_start_us: 250000,
    vocal_end_us: 1500000,
    source_cue_id: "c0001",
    source_fragment_id: "f_c0001_p1",
    source_word_ids: ["c0001:w0001", "c0001:w0002"],
    words: [
      { source_word_id: "c0001:w0001", text: "one", start: 0.25, end: 0.75, start_us: 250000, end_us: 750000 },
      { source_word_id: "c0001:w0002", text: "two", start: 1.0, end: 1.5, start_us: 1000000, end_us: 1500000 },
    ],
  };
  const normalized = plain(runTimeline(`normalizeSegmentLyricCueMap(${JSON.stringify([compiled])})`))[0];
  for (const key of [
    "start_us", "end_us", "vocal_start_us", "vocal_end_us",
    "source_cue_id", "source_fragment_id", "source_word_ids",
  ]) {
    assert.deepEqual(normalized[key], compiled[key], key);
  }
  assert.deepEqual(normalized.words, compiled.words);
  assert.equal(normalized.type, "vocal");
  assert.equal(normalized.text, "one two");
  // Singers stay empty: the planner never assigns a singer.
  assert.equal(normalized.singer_id, "");
  assert.equal(normalized.singer_name, "");
});

test("instrumental scene marker normalizes no-lip-sync flags without affecting lyric scenes", () => {
  const instrumental = plain(runTimeline(`normalizeSegmentInstrumentalFields(${JSON.stringify({
    lyric_text: "[instrumental]", lyric_cue_map: [],
  })})`));
  assert.equal(instrumental.lyric_no_lip_sync, true);
  assert.equal(instrumental.lyric_instrumental, true);
  assert.deepEqual(instrumental.lyric_cue_map, []);

  const lyric = plain(runTimeline(`normalizeSegmentInstrumentalFields(${JSON.stringify({
    lyric_text: "sung line", lyric_no_lip_sync: true,
  })})`));
  assert.equal(lyric.lyric_no_lip_sync, true);
  assert.equal(lyric.lyric_instrumental, false);
});

test("legacy cue maps keep their old shape and gain no optional microsecond keys", () => {
  const legacy = { type: "vocal", text: "line", start: 1, end: 2, singer_name: "Lead" };
  const normalized = plain(runTimeline(`normalizeSegmentLyricCueMap(${JSON.stringify([legacy])})`))[0];
  assert.deepEqual(normalized, {
    type: "vocal",
    text: "line",
    action_note: "",
    singer_id: "",
    singer_name: "Lead",
    start: 1,
    end: 2,
    vocal_start: null,
    vocal_end: null,
  });
  assert.equal(Object.prototype.hasOwnProperty.call(normalized, "start_us"), false);
  assert.equal(Object.prototype.hasOwnProperty.call(normalized, "words"), false);
});

test("instrumental and action-note entries are retained; empty entries are dropped", () => {
  const normalized = plain(runTimeline(`normalizeSegmentLyricCueMap(${JSON.stringify([
    { type: "instrumental", text: "", action_note: "[instrumental]", start: 0, end: 2 },
    { type: "vocal", text: "", action_note: "", start: 2, end: 3 },
  ])})`));
  assert.equal(normalized.length, 1);
  assert.equal(normalized[0].type, "instrumental");
  assert.equal(normalized[0].action_note, "[instrumental]");
});

test("runtime normalization is idempotent for compiled provenance", () => {
  const compiled = [{
    type: "vocal", text: "x", start: 0, end: 1, start_us: 0, end_us: 1000000,
    source_cue_id: "c1", source_fragment_id: "f1", source_word_ids: ["w1"],
    words: [{ source_word_id: "w1", text: "x", start: 0, end: 1, start_us: 0, end_us: 1000000 }],
  }];
  const once = plain(runTimeline(`normalizeSegmentLyricCueMap(${JSON.stringify(compiled)})`));
  const twice = plain(runTimeline(`normalizeSegmentLyricCueMap(${JSON.stringify(once)})`));
  assert.deepEqual(twice, once);
});

test("ensureSegmentRuntimeFields routes cue maps through the provenance-preserving normalizer", () => {
  const source = readBuilderModule("timeline_state.mjs");
  assert.match(source, /segment\.lyric_cue_map = normalizeSegmentLyricCueMap\(segment\.lyric_cue_map\)/);
  assert.match(source, /segment\.lyric_shot_word_timing_enabled = Boolean\(segment\.lyric_shot_word_timing_enabled\)/);
});

test("the apply-commit payload carries the token and saved revision and no browser timing", () => {
  const payload = plain(plannerRun(`scenePlannerApplyCommitPayload({
    projectFolder: "/p", planId: "plan_x", planHash: "h".repeat(64), applyToken: "token_x", expectedSaveRevision: 9,
    guidance: "g", useBeats: false
  })`));
  assert.deepEqual(payload, {
    project_folder: "/p",
    plan_id: "plan_x",
    plan_hash: "h".repeat(64),
    apply_token: "token_x",
    expected_save_revision: 9,
    guidance: "g",
    use_beats: false,
  });
  assert.equal(Object.prototype.hasOwnProperty.call(payload, "start"), false);
  assert.equal(Object.prototype.hasOwnProperty.call(payload, "scenes"), false);
});

test("apply boundary prevents commit when the client save fails, is stale or is null", async () => {
  for (const outcome of ["throws", "null", "stale"]) {
    const calls = { apply: 0, save: 0, commit: 0, restore: 0, rollback: 0, committed: 0 };
    const saveSession = async () => {
      calls.save += 1;
      if (outcome === "throws") throw new Error("network down");
      if (outcome === "null") return null;
      return { stale: true };
    };
    await assert.rejects(
      () => applyBoundary({
        expectedSceneCount: 2,
        applyState: async () => { calls.apply += 1; return { sceneCount: 2 }; },
        restoreState: async () => { calls.restore += 1; },
        saveSession,
        commitSrt: async () => { calls.commit += 1; return { scene_count: 2 }; },
        rollbackSession: async () => { calls.rollback += 1; return ""; },
        onCommitted: async () => { calls.committed += 1; },
      }),
      outcome === "stale" ? /modified elsewhere/ : /not applied/,
    );
    assert.equal(calls.apply, 1, outcome);
    assert.equal(calls.save, 1, outcome);
    assert.equal(calls.commit, 0, outcome);
    assert.equal(calls.restore, 1, outcome);
    assert.equal(calls.committed, 0, outcome);
  }
});

test("apply boundary rolls the session back when the commit fails or returns the wrong count", async () => {
  for (const outcome of ["throws", "count"]) {
    const calls = { restore: 0, rollback: 0, committed: 0 };
    await assert.rejects(
      () => applyBoundary({
        expectedSceneCount: 3,
        applyState: async () => ({ sceneCount: 3 }),
        restoreState: async () => { calls.restore += 1; },
        saveSession: async () => ({ stale: false, revision: 5 }),
        commitSrt: async () => {
          if (outcome === "throws") throw new Error("backend refused");
          return { scene_count: 2 };
        },
        rollbackSession: async () => { calls.rollback += 1; return ""; },
        onCommitted: async () => { calls.committed += 1; },
      }),
      outcome === "throws" ? /SRT could not be written/ : /did not match/,
    );
    assert.equal(calls.restore, 1, outcome);
    assert.equal(calls.rollback, 1, outcome);
    assert.equal(calls.committed, 0, outcome);
  }
});

test("apply boundary commits in order and only runs derived work after a matching commit", async () => {
  const order = [];
  const result = await applyBoundary({
    expectedSceneCount: 2,
    applyState: async () => { order.push("apply"); return { sceneCount: 2 }; },
    restoreState: async () => { order.push("restore"); },
    saveSession: async () => { order.push("save"); return { stale: false, revision: 7 }; },
    commitSrt: async () => { order.push("commit"); return { scene_count: 2, srt_path: "/p/builder_segments.srt" }; },
    rollbackSession: async () => { order.push("rollback"); return ""; },
    onCommitted: async (committed) => { order.push(`committed:${committed.srt_path}`); },
  });
  assert.deepEqual(order, ["apply", "save", "commit", "committed:/p/builder_segments.srt"]);
  assert.equal(result.srt_path, "/p/builder_segments.srt");
});

test("the Builder hook uses the server scenes, the save boundary and apply_commit only", () => {
  const source = readBuilderSource();
  const start = source.indexOf("const applyScenePlan = async");
  const end = source.indexOf("const openTimingStemsModal", start);
  assert.ok(start >= 0 && end > start);
  const hook = source.slice(start, end);
  assert.match(hook, /await whenBuilderSessionSavesIdle\(\)/);
  assert.match(hook, /\/apply_preview/);
  assert.match(hook, /\/apply`/);
  assert.match(hook, /\/apply_commit/);
  assert.match(hook, /scenes\.map\(\(scene\) => ensureSegmentRuntimeFields\(cloneForApply\(scene\)\)\)/);
  assert.match(hook, /state\.segments = compiledSegments/);
  assert.match(hook, /applyTimingWithSaveBoundary\(/);
  assert.match(hook, /scenePlannerApplyCommitPayload\(/);
  assert.match(hook, /expectedSaveRevision: savedRevision/);
  assert.match(hook, /acknowledge_overlays: confirmation\.acknowledge_overlays === true/);
  assert.match(hook, /guidance: String\(guidance \|\| ""\)/);
  assert.match(hook, /use_beats: Boolean\(useBeats\)/);
  assert.match(hook, /state\.overlaySegments = \[\]/);
  assert.match(hook, /state\.overlayTrack = normalizeOverlayTrackState\(\)/);
  assert.match(hook, /state\.overlayLayerTrack = normalizeOverlayLayerTrack\(\{ enabled: false \}\)/);
  assert.match(hook, /state\.overlayLayers = \[\]/);
  assert.match(hook, /overlaySegments: cloneForApply\(state\.overlaySegments\)/);
  assert.match(hook, /state\.overlaySegments = snapshot\.overlaySegments/);
  // Compiled scenes carry no prompts or rendered media: no derived prompt sync or latent deletion.
  assert.equal(hook.includes("syncPromptJsonFromSegments"), false);
  assert.equal(hook.includes("syncI2VMotionJsonFromSegments"), false);
  assert.equal(hook.includes("deleteStaleSceneLatents"), false);
});
