const assert = require('node:assert/strict');
(async () => {
  const { snapshotSceneNotes, applyGeneratedSceneNotes } = await import('../web/music_video_builder/story_plan_notes.mjs');
  const a = { id: 'a', timeline_note: 'old', i2v_notes: 'old video', notes: 'old planning' };
  const b = { id: 'b', timeline_note: 'other', i2v_notes: '', notes: '' };
  const c = { id: 'c', timeline_note: 'keep', i2v_notes: '', notes: '' };
  const scenes = [a, b, c];
  const before = snapshotSceneNotes(scenes, ['a', 'b']);
  b.notes = 'edited while waiting';
  const result = applyGeneratedSceneNotes(scenes, {
    a: { timeline_note: 'new', i2v_notes: 'motion', notes: 'context' },
    b: { timeline_note: 'new', i2v_notes: 'motion', notes: 'context' },
    c: { timeline_note: 'new', i2v_notes: 'motion', notes: 'context' },
  }, before);
  assert.deepEqual(result, { changed: ['a'], skipped: ['b'] });
  assert.deepEqual([a.timeline_note, a.i2v_notes, a.notes], ['new', 'motion', 'context']);
  assert.equal(b.notes, 'edited while waiting');
  assert.equal(c.timeline_note, 'keep');
  const next = snapshotSceneNotes(scenes, ['a']);
  assert.deepEqual(applyGeneratedSceneNotes(scenes, { a: { timeline_note: '', i2v_notes: 'x', notes: 'y' } }, next), { changed: [], skipped: ['a'] });
  console.log('story plan notes tests passed');
})().catch((err) => { console.error(err); process.exitCode = 1; });
