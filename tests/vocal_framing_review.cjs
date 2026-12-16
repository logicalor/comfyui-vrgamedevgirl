const assert = require('node:assert/strict');
(async () => {
  const { reviewVocalFraming } = await import('../web/music_video_builder/vocal_framing_review.mjs');
  const rule = 'For every shot in which a performer visibly sings or lip-syncs, use a medium close-up or close-up; do not pull back to a wide shot during the cue.';
  const scene = { performance_mode: 'singing', shot_type: 'wide cinematic master shot', story_beat: 'A balanced wide master looks down the corridor.' };
  const findings = reviewVocalFraming(scene, rule);
  assert.deepEqual(findings.map((f) => f.source), ['Shot type', 'Story beat']);
  assert.deepEqual(reviewVocalFraming(scene, ''), []);
  assert.deepEqual(reviewVocalFraming({ ...scene, performance_mode: 'instrumental' }, rule), []);
  assert.deepEqual(reviewVocalFraming({ ...scene, lyric_no_lip_sync: true }, rule), []);
  assert.equal(reviewVocalFraming({ performance_mode: 'instrumental', story_beat: 'A wide shot shows the singer singing.' }, rule).length, 1);
  assert.deepEqual(reviewVocalFraming({ performance_mode: 'singing', story_beat: 'Avoid wide shots. The singer is in close-up.' }, rule), []);
  const mixed = reviewVocalFraming({ performance_mode: 'singing', minimax_h3_prompt: '[Shot 1] Wide shot of the empty room. [Shot 2] Close-up: the singer sings.' }, rule);
  assert.equal(mixed.length, 1);
  assert.equal(mixed[0].explicitVocal, false); // Flagged for human timing review, not declared a conflict.
  assert.equal(reviewVocalFraming({ performance_mode: 'singing', minimax_h3_prompt: '[Shot 1] Wide shot as the singer sings.' }, rule)[0].explicitVocal, true);
  console.log('vocal framing review tests passed');
})().catch((error) => { console.error(error); process.exitCode = 1; });
