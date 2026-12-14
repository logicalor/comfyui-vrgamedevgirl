import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import path from "node:path";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const source = readFileSync(path.join(root, "web/music_video_builder/scene_planner.mjs"), "utf8");
const timingSource = readFileSync(path.join(root, "web/music_video_builder/timing_stems.mjs"), "utf8");
const builderSource = readFileSync(path.join(root, "web/music_video_builder/builder.mjs"), "utf8");
const apiSource = readFileSync(path.join(root, "web/music_video_builder/comfy_api.mjs"), "utf8");
const lyricSource = readFileSync(path.join(root, "web/music_video_builder/lyric_transcription.mjs"), "utf8");
const lyricMappingSource = readFileSync(path.join(root, "web/music_video_builder/lyric_mapping.mjs"), "utf8");

test("static accessibility: status and error live regions, labels, focus target and native controls", () => {
  assert.match(source, /setAttribute\("role", "status"\)/);
  assert.match(source, /setAttribute\("aria-live", "polite"\)/);
  assert.match(source, /setAttribute\("role", "alert"\)/);
  assert.match(source, /setAttribute\("aria-label", "Planning guidance"\)/);
  assert.match(source, /setAttribute\("aria-label", "Choose a scene to inspect"\)/);
  assert.match(source, /setAttribute\("aria-label", `Alternative cut for boundary/);
  assert.match(source, /heading\.tabIndex = -1/);
  assert.match(source, /document\.createElement\("textarea"\)/);
  assert.match(source, /ui\.makeSelect/);
  // The review must not depend on canvas or pointer-only interaction.
  assert.equal(/getContext\("2d"\)|createElement\("canvas"\)/.test(source), false);
  assert.match(source, /Invalid alternatives:/);
  // Planner review carries boundaries, provenance, notices and beats only. Narrative belongs to Story Builder.
  assert.equal(source.includes("scene.intent"), false);
  assert.equal(source.includes("scene.rationale"), false);
  assert.equal(source.includes('"Intent", "Rationale"'), false);
});

test("planner lives in Line Mapping Step 1 and is gone from Timing Stems", () => {
  assert.match(lyricMappingSource, /import \{ createScenePlannerPanel \} from "\.\/scene_planner\.mjs"/);
  assert.equal(timingSource.includes("createScenePlannerPanel"), false);
  assert.equal(timingSource.includes("appendScenePlanner"), false);
  assert.equal(timingSource.includes("scenePlanner"), false);
  assert.match(lyricMappingSource, /Option 3: Approved SRT \(Timing Stems\)/);
  assert.match(lyricMappingSource, /Option 4: Import SRT file/);
  assert.match(lyricMappingSource, /plannerHost\.dataset\.scenePlannerHost = "full-width"/);
  assert.match(lyricMappingSource, /plannerHost\.append\(planner\.element\)/);
  assert.match(lyricMappingSource, /pane\.append\(title, copy, actions, plannerHost, utilityActions\)/);
  assert.equal(lyricMappingSource.includes("approvedCard.append(planner.element)"), false);
  assert.match(lyricMappingSource, /if \(options\.manualOnly\) return null/);
  assert.match(lyricMappingSource, /destroyScenePlanner\(\)/);
  assert.match(source, /if \(planChangingBlocked\(\)\) return;/);
});

test("builder passes the existing planner dependencies through Line Mapping", () => {
  assert.match(apiSource, /export function getBuilderSessionSaveRevision\(\)/);
  const call = builderSource.slice(
    builderSource.indexOf("createLyricMapping({"),
    builderSource.indexOf("});", builderSource.indexOf("createLyricMapping({")),
  );
  assert.match(call, /activeProjectFolderForSave/);
  assert.match(call, /applyScenePlan/);
  assert.match(call, /getBuilderSaveRevision: getBuilderSessionSaveRevision/);
  assert.match(call, /waitForSaveIdle: whenBuilderSessionSavesIdle/);
  assert.match(lyricMappingSource, /getExpectedSaveRevision: typeof getBuilderSaveRevision === "function"/);
  assert.match(lyricMappingSource, /onApply: typeof applyScenePlan === "function"/);
});

test("sceneLengthSettings persist through the existing timing-stem settings chain", () => {
  assert.match(timingSource, /sceneLengthSettings: normalizeTimingStemSceneLengthSettings/);
  assert.match(timingSource, /sceneLengthSettings: TIMING_STEM_SCENE_LENGTH_DEFAULTS/);
  assert.match(lyricSource, /export function timestampedSceneLengthSettings/);
  assert.match(lyricSource, /const savedSceneLengths = timestampedSceneLengthSettings/);
  assert.equal(lyricSource.includes("sceneLengthSettings,"), true);
  assert.equal(lyricSource.includes("state.timingStemSettings"), true);
});
