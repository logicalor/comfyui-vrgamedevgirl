const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const { pathToFileURL } = require("node:url");
const { test } = require("node:test");

const storyboardModule = import(pathToFileURL(path.join(__dirname, "../web/storyboard_builder/scenes.mjs")).href);

const cue = {
  type: "vocal",
  text: "first line",
  action_note: "",
  singer_id: "",
  singer_name: "",
  start: 0,
  end: 2,
  vocal_start: 0.1,
  vocal_end: 1.9,
  start_us: 0,
  end_us: 2000000,
  vocal_start_us: 100000,
  vocal_end_us: 1900000,
  source_cue_id: "c0001",
  source_fragment_id: "f_c0001_whole",
  source_word_ids: ["c0001:w0001", "c0001:w0002"],
  words: [
    { source_word_id: "c0001:w0001", text: "first", start: 0.1, end: 0.9, start_us: 100000, end_us: 900000 },
    { source_word_id: "c0001:w0002", text: "line", start: 1, end: 1.9, start_us: 1000000, end_us: 1900000 },
  ],
};

function plannerScene() {
  return {
    id: "seg_p_consumer_001",
    label: "Open",
    lyrics: "first line",
    lyric_text: "first line",
    lyric_performance_mode: "cue_map",
    lyric_shot_word_timing_enabled: false,
    lyric_singers: [],
    lyric_cue_map: [JSON.parse(JSON.stringify(cue))],
    source: "scene_plan",
    scene_plan: { plan_id: "plan_consumer", scene_kind: "lyric" },
    timeline_start: 0,
    timeline_end: 2,
  };
}

test("storyboard normalizeScene preserves additive cue-map provenance and planner bits", async () => {
  const { normalizeScene } = await storyboardModule;
  const scene = plannerScene();
  const normalized = normalizeScene(scene, 0);
  assert.deepEqual(JSON.parse(JSON.stringify(normalized.lyric_cue_map)), [cue]);
  assert.equal(normalized.lyric_shot_word_timing_enabled, false);
  assert.equal(normalized.lyric_performance_mode, "cue_map");
  assert.deepEqual(JSON.parse(JSON.stringify(normalized.lyric_singers)), []);
  assert.deepEqual(JSON.parse(JSON.stringify(scene.scene_plan)), { plan_id: "plan_consumer", scene_kind: "lyric" });
  // Round-trip extras: normalizing the normalized card does not drop them.
  const twice = normalizeScene(normalized, 0);
  assert.deepEqual(JSON.parse(JSON.stringify(twice.lyric_cue_map)), [cue]);
});

test("storyboard keeps an intentional instrumental scene non-singing", async () => {
  const { normalizeScene } = await storyboardModule;
  const scene = plannerScene();
  scene.lyric_cue_map = [];
  scene.lyrics = "[instrumental]";
  scene.lyric_text = "[instrumental]";
  scene.lyric_no_lip_sync = true;
  scene.lyric_instrumental = true;
  scene.lyric_singers = [];
  const normalized = normalizeScene(scene, 0);
  assert.equal(normalized.lyric_instrumental, true);
  assert.equal(normalized.lyric_no_lip_sync, true);
  assert.deepEqual(JSON.parse(JSON.stringify(normalized.lyric_cue_map)), []);
  assert.equal(normalized.lyrics, "[instrumental]");
});


function loadCueNormalizer() {
  const source = fs.readFileSync(path.join(__dirname, "../web/music_video_builder/lyric_cues.mjs"), "utf8");
  const start = source.indexOf("function normalizeLyricCueMapForSegment");
  const end = source.indexOf("function singerCueRelativePlayheadTime", start);
  assert.ok(start >= 0 && end > start);
  const context = vm.createContext({
    console,
    state: { fluxReferenceBuilder: { subjects: [] } },
    normalizeFluxReferenceBuilder: (value) => value || { subjects: [] },
    selectedPerformerSubjectsForSegment: () => [],
    flattenLyricForPrompt: (value) => String(value || "").trim(),
    lyricCueTextParts: () => [],
  });
  vm.runInContext(source.slice(start, end), context);
  return { normalize: vm.runInContext("normalizeLyricCueMapForSegment", context), context };
}

test("prompt cue normalization keeps valid rows and may drop additive provenance", () => {
  const { normalize } = loadCueNormalizer();
  const scene = plannerScene();
  const rows = normalize(scene);
  assert.equal(rows.length, 1);
  assert.equal(rows[0].type, "vocal");
  assert.equal(rows[0].text, "first line");
  assert.equal(rows[0].start, 0);
  assert.equal(rows[0].end, 2);
  assert.equal(rows[0].singer_id, "");
  assert.equal(rows[0].singer_name, "");
  assert.equal(Object.prototype.hasOwnProperty.call(rows[0], "source_cue_id"), false);
  assert.equal(Object.prototype.hasOwnProperty.call(rows[0], "words"), false);
  // Dropping provenance for prompt rows does not alter the scene-level planner metadata.
  assert.deepEqual(JSON.parse(JSON.stringify(scene.scene_plan)), { plan_id: "plan_consumer", scene_kind: "lyric" });
});
