const assert = require('node:assert/strict');
(async () => {
  const { stampStory, storyStaleness, fillStoryStamps } = await import('../web/music_video_builder/story_staleness.mjs');
  const input = { layer: {}, refs: {}, segments: [{ id: 's1', story_beat: 'action', minimax_h3_prompt: 'shot' }],
    promptKey: 'minimax_h3_prompt', sceneDefaults: { camera_motion_speed: 5 } };
  input.layer.story_stamps = stampStory(input, { beats: true, prompts: true });
  assert.deepEqual(storyStaleness(input).beats, {});
  const changed = { ...input, sceneDefaults: { camera_motion_speed: 7 } };
  assert.ok(storyStaleness(changed).beats.s1.includes('scene defaults changed'));
  assert.ok(storyStaleness(changed).prompts.s1.includes('scene defaults changed'));
  delete input.layer.story_stamps.beats.s1.defaults;
  const baseline = fillStoryStamps(input);
  assert.ok(baseline.beats.s1.defaults);
  console.log('scene defaults staleness tests passed');
})().catch((error) => { console.error(error); process.exitCode = 1; });
