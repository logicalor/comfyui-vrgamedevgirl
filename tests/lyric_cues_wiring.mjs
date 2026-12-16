import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import vm from 'node:vm';
import { storyboardCutPlanForDuration } from '../web/storyboard_builder/scenes.mjs';
import { protectVocalCuts } from '../web/music_video_builder/timed_vocal_shots.mjs';

test('Builder wires effective scene settings into the real lyric-cue planner', async () => {
  const builder = await readFile(new URL('../web/music_video_builder/builder.mjs', import.meta.url), 'utf8');
  const wiring = builder.match(/\} = createLyricCues\(\{([\s\S]*?)\n  \}\);/);
  assert.ok(wiring, 'Builder lyric-cue wiring exists');
  assert.match(wiring[1], /miniMaxH3SettingsForSegment:\s*\(\.\.\.args\)\s*=>\s*miniMaxH3SettingsForSegment\(\.\.\.args\)/);
  const source = await readFile(new URL('../web/music_video_builder/lyric_cues.mjs', import.meta.url), 'utf8');
  const context = vm.createContext({
    storyboardCutPlanForDuration, protectVocalCuts,
    normalizeFluxReferenceBuilder: () => ({}), flattenLyricForPrompt: text => text || '',
    segmentUsesNoLipSyncPerformance: () => false,
    storyboardCutStyleValue: value => value, miniMaxH3ApplyCutStyle: value => value,
    miniMaxH3OfficialCutPlanInstruction: () => '',
  });
  vm.runInContext(source.replace(/^import\s+[\s\S]*?from\s+["'][^"']+["'];\s*/gm, '').replace(/^export\s+/gm, ''), context);
  let audioMode = 'input_audio';
  const controller = context.createLyricCues({
    state: { videoType: 'speaking', builderStoryboardDefaults: { minimax_h3_cut_frequency: 4 } },
    miniMaxH3SettingsForSegment: () => ({ audio_mode: audioMode }),
    miniMaxH3FrameContinuityPromptEnabled: () => false,
    isMiniMaxBuiltInSpeakerAssignmentMode: () => false,
    isMiniMaxSingerAssignmentMode: () => false,
    logicalSubjectIdsForScene: () => [], logicalReferenceSubjects: () => [],
    sceneReferenceMapArray: () => [],
    segmentIndexInfo: () => ({ index: 0 }),
  });
  const scene = { start: 0, end: 9.636, performance_mode: 'speaking', lyric_performance_mode: 'cue_map',
    lyric_cue_map: [{ type: 'vocal', text: 'At the beginning', start: 3.774, end: 4.838, vocal_start: 3.82, vocal_end: 4.34 }] };
  assert.deepEqual(controller.miniMaxH3CutPlanForSegment(scene).cut_times_seconds, [1.927, 3.62, 5.782, 7.709]);
  scene.scene_plan = { source_snapshot_hash: 'test', source_fragments: [
    { kind: 'whole', text: 'At the beginning.', start_us: 3774000, end_us: 4838000 },
  ] };
  const promptCue = () => controller.normalizeLyricCueMapForSegment(scene, undefined, { forPerformance: true })[0];
  assert.equal(promptCue().vocal_start, 3.774);
  assert.equal(promptCue().vocal_end, 4.838);
  assert.equal(controller.normalizeLyricCueMapForSegment(scene)[0].vocal_end, 4.34);
  assert.equal(scene.lyric_cue_map[0].vocal_end, 4.34);
  assert.equal(controller.miniMaxH3CutPlanForSegment(scene).cut_times_seconds[1], 3.574);
  scene.lyric_cue_map[0].text = 'Changed lyrics';
  assert.equal(promptCue().vocal_end, 4.34);
  scene.lyric_cue_map[0].text = 'At the beginning';
  scene.lyric_cue_map[0].end = 5.782;
  assert.equal(promptCue().vocal_end, 4.34);
  audioMode = 'built_in_audio';
  assert.deepEqual(controller.miniMaxH3CutPlanForSegment(scene).cut_times_seconds, [1.927, 3.854, 5.782, 7.709]);
});
