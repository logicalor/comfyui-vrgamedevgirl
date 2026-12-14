const assert = require('node:assert/strict');
const vm = require('node:vm');
const { test } = require('node:test');
const { functionSource, readBuilderModule } = require('./builder_source.cjs');

const cueSource = readBuilderModule('lyric_cues.mjs');
const batchSource = readBuilderModule('approved_timing_batch.mjs');
const transcriptionSource = readBuilderModule('lyric_transcription.mjs');
const CUTS = [1.927, 3.62, 5.782, 7.709];

function snapshot() {
  return {
    schema_version: 1,
    cues: [
      { source_cue_id: 'c0001', start_us: 3774000, end_us: 4838000, text: 'At the beginning', words: [
        { source_word_id: 'c0001:w0001', start_us: 3820000, end_us: 3940000, text: 'At' },
        { source_word_id: 'c0001:w0002', start_us: 3940000, end_us: 4040000, text: 'the' },
        { source_word_id: 'c0001:w0003', start_us: 4040000, end_us: 4340000, text: 'beginning' },
      ] },
      { source_cue_id: 'c0002', start_us: 8161000, end_us: 9448000, text: 'there was a number.', words: [
        { source_word_id: 'c0002:w0001', start_us: 8161000, end_us: 8261000, text: 'there' },
        { source_word_id: 'c0002:w0002', start_us: 8261000, end_us: 8421000, text: 'was' },
        { source_word_id: 'c0002:w0003', start_us: 8421000, end_us: 8581000, text: 'a' },
        { source_word_id: 'c0002:w0004', start_us: 8581000, end_us: 8981000, text: 'number.' },
      ] },
    ],
  };
}

function scene() {
  return {
    id: 'scene1', start: 0, end: 9.636,
    lyric_text: 'At the beginning there was a number',
    lyric_performance_mode: 'cue_map', lyric_shot_word_timing_enabled: true,
    lyric_cue_map: [{ type: 'vocal', text: 'At the beginning there was a number', start: null, end: null }],
    scene_plan: {
      source_snapshot_hash: 'approved-hash',
      source_fragments: [
        { source_cue_id: 'c0001', start_us: 3774000, end_us: 4838000, text: 'At the beginning', source_word_ids: ['c0001:w0001', 'c0001:w0002', 'c0001:w0003'] },
        { source_cue_id: 'c0002', start_us: 8161000, end_us: 9448000, text: 'there was a number.', source_word_ids: ['c0002:w0001', 'c0002:w0002', 'c0002:w0003', 'c0002:w0004'] },
      ],
    },
  };
}

function legacyCueMap() {
  return [
    { type: 'instrumental', text: '', action_note: '', singer_id: 'singer', singer_name: 'The Misprint', start: 0, end: 1.927, vocal_start: null, vocal_end: null },
    { type: 'instrumental', text: '', action_note: '', singer_id: 'singer', singer_name: 'The Misprint', start: 1.927, end: 3.62, vocal_start: null, vocal_end: null },
    { type: 'vocal', text: 'At the beginning', action_note: '', singer_id: 'singer', singer_name: 'The Misprint', start: 3.62, end: 5.782, vocal_start: 3.72, vocal_end: 4.48 },
    { type: 'instrumental', text: '', action_note: '', singer_id: 'singer', singer_name: 'The Misprint', start: 5.782, end: 7.709, vocal_start: null, vocal_end: null },
    { type: 'vocal', text: 'there was a number', action_note: '', singer_id: 'singer', singer_name: 'The Misprint', start: 7.709, end: 9.636, vocal_start: 7.709, vocal_end: 8.86 },
  ];
}

function autoPayload() {
  return { segments: [
    { type: 'instrumental', start: 0, end: 3.72, text: '[instrumental]', words: [] },
    { type: 'vocal', start: 3.72, end: 8.86, text: 'At the beginning there was a number', words: [
      { text: 'At', start: 3.72, end: 3.82 }, { text: 'the', start: 3.82, end: 4.02 },
      { text: 'beginning', start: 4.02, end: 4.48 }, { text: 'there', start: 7.44, end: 8.14 },
      { text: 'was', start: 8.16, end: 8.42 }, { text: 'a', start: 8.42, end: 8.58 },
      { text: 'number', start: 8.58, end: 8.86 },
    ] },
    { type: 'instrumental', start: 8.86, end: 9.636, text: '[instrumental]', words: [] },
  ] };
}

function context(overrides = {}) {
  const c = vm.createContext({
    flattenLyricForPrompt: text => String(text || '').replace(/\s+/g, ' ').trim(),
    timelineSegmentDuration: segment => Number(segment.end) - Number(segment.start),
    state: { builderStoryboardDefaults: { minimax_h3_cut_frequency: 4 }, projectFolder: '/project' },
    storyboardCutPlanForDuration: () => ({ cut_times_seconds: CUTS.slice() }),
    projectInput: { value: '/project' },
    ...overrides,
  });
  for (const name of ['snapCutsToVocalGaps', 'approvedTimingComparableText', 'approvedTimingError',
    'approvedTimingPayloadForSegment', 'buildShotAlignedSingerCueMap', 'timestampedCueSegments']) {
    vm.runInContext(functionSource(cueSource, name), c);
  }
  loadBatch(c);
  return c;
}

test('approved words retain exact scene-relative timing and produce the corrected scene 1 cue map', () => {
  const c = context();
  const source = snapshot();
  const before = JSON.stringify(source);
  const payload = c.approvedTimingPayloadForSegment(source, scene());
  assert.equal(payload.segments[1].start, 8.161);
  assert.equal(payload.segments[1].words[0].start, 8.161);
  assert.equal(payload.segments[1].words.at(-1).end, 8.981);
  const cues = c.buildShotAlignedSingerCueMap(scene(), c.timestampedCueSegments(payload), { id: 'singer', name: 'The Misprint' });
  assert.equal(cues.length, 5);
  assert.deepEqual(Array.from(cues, cue => cue.start), [0, 1.927, 3.62, 5.782, 7.709]);
  assert.equal(cues[4].vocal_start, 8.161);
  assert.equal(cues[4].vocal_end, 8.981);
  assert.equal(cues[4].text, 'there was a number.');
  assert.equal(JSON.stringify(source), before);
});

test('short-gap auto timing moves the cut before the word instead of clamping its onset', () => {
  const c = context();
  const cues = c.buildShotAlignedSingerCueMap(scene(), c.timestampedCueSegments(autoPayload()), { id: 'singer', name: 'Singer' });
  assert.equal(cues[4].start, 7.36);
  assert.equal(cues[4].vocal_start, 7.44);
  assert.equal(cues[4].vocal_end, 8.86);
  assert.equal(cues[3].type, 'instrumental');
});

test('an impossible cut is rejected rather than silently clipping a sustained word', () => {
  const c = context({ storyboardCutPlanForDuration: () => ({ cut_times_seconds: [1.2] }) });
  const oneWord = { duration: 4, segments: [{ type: 'vocal', start: 0, end: 4, text: 'held', words: [{ text: 'held', start: 0, end: 3 }] }] };
  assert.throws(() => c.buildShotAlignedSingerCueMap({ start: 0, end: 4 }, c.timestampedCueSegments(oneWord), {}), /cuts through a sung word/);
});

test('mismatched lyrics or missing approved words do not borrow approved timing', () => {
  const c = context();
  const changed = { ...scene(), scene_plan: undefined, lyric_text: 'Different words' };
  assert.equal(c.approvedTimingPayloadForSegment(snapshot(), changed), null);
  const missing = snapshot();
  missing.cues[1].words = [];
  const withoutPlanner = { ...scene(), scene_plan: undefined };
  assert.equal(c.approvedTimingPayloadForSegment(missing, withoutPlanner), null);
});

function autoFixture(plannerResult, fallbackPayload = autoPayload()) {
  const messages = [];
  const saves = [];
  const fallbackCalls = [];
  const c = context({
    createProgressWindow: () => ({ set: (text, percent) => messages.push({ text, percent }), close: () => {} }),
    normalizeLyricCueMapForSegment: segment => segment.lyric_cue_map || [],
    selectedPerformerSubjectsForSegment: () => [{ id: 'singer', name: 'The Misprint' }],
    isInstrumentalLyricText: text => text === '[instrumental]',
    prepareSceneAudioClipForTimestamping: async () => { fallbackCalls.push('prepare'); return 'scene.wav'; },
    runTimestampedCueWorkflow: async () => { fallbackCalls.push('transcribe'); return fallbackPayload; },
    rebuildSingerCueMapFromTimestampedSegments: () => { throw new Error('not expected'); },
    pushHistory: () => {}, syncLyricTextFromCueMap: () => {}, renderMiniMaxSpeakerAssignmentPanel: () => {},
    syncInspector: () => {}, render: () => {}, autoSaveSessionQuiet: async label => saves.push(label),
    toast: () => {},
    postJson: async (url, payload) => {
      assert.equal(url, '/vrgdg/music_builder/timing_stems/planner/state');
      assert.equal(payload.include_source, true);
      return plannerResult;
    },
  });
  for (const name of ['approvedTimestampedPayloadForProjectScene', 'autoTimeMiniMaxSingerCuesForSegment']) {
    vm.runInContext(functionSource(transcriptionSource, name), c);
  }
  return { c, messages, saves, fallbackCalls };
}

test('browser Auto Time uses approved words and never prepares or queues Stable-ts', async () => {
  const source = snapshot();
  const f = autoFixture({ snapshot_ready: true, source_snapshot_hash: 'approved-hash', source });
  const target = scene();
  assert.equal(await f.c.autoTimeMiniMaxSingerCuesForSegment(target), true);
  assert.deepEqual(f.fallbackCalls, []);
  assert.equal(target.lyric_cue_map[4].vocal_start, 8.161);
  assert.equal(target.lyric_cue_map[4].vocal_end, 8.981);
  assert.equal(f.saves.length, 1);
  assert.match(f.messages.at(-1).text, /approved vocal-stem words \(no new transcription\)/);
});

test('browser Auto Time falls back only when no approval exists', async () => {
  const f = autoFixture({ snapshot_ready: false, approval: { exists: false }, blocking_reason: { code: 'NO_APPROVAL', error: 'none' } });
  const target = scene();
  assert.equal(await f.c.autoTimeMiniMaxSingerCuesForSegment(target), true);
  assert.deepEqual(f.fallbackCalls, ['prepare', 'transcribe']);
  assert.equal(target.lyric_cue_map[4].vocal_start, 7.44);
});

test('stale approval stops Auto Time instead of silently using the scene mix', async () => {
  const f = autoFixture({ snapshot_ready: false, approval: { exists: true }, blocking_reason: { code: 'APPROVAL_STALE', error: 'approval is stale' } });
  const target = scene();
  assert.equal(await f.c.autoTimeMiniMaxSingerCuesForSegment(target), false);
  assert.deepEqual(f.fallbackCalls, []);
  assert.equal(f.saves.length, 0);
  assert.match(f.messages.at(-1).text, /APPROVAL_STALE/);
});

test('a changed scene-plan source hash stops Auto Time before transcription', async () => {
  const f = autoFixture({ snapshot_ready: true, source_snapshot_hash: 'different-hash', source: snapshot() });
  const target = scene();
  assert.equal(await f.c.autoTimeMiniMaxSingerCuesForSegment(target), false);
  assert.deepEqual(f.fallbackCalls, []);
  assert.match(f.messages.at(-1).text, /source has changed/);
});

function loadBatch(c, names = ['cleanCues', 'signature', 'newSignature', 'vocalSummary', 'shotSummary', 'changeText', 'sceneLabel',
  'approvedTimingSignatureForSegment', 'buildApprovedTimingRefreshPlan', 'applyApprovedTimingRefreshPlan']) {
  c.CUE_SIGNATURE_FIELDS = ['type', 'text', 'action_note', 'singer_id', 'singer_name', 'start', 'end', 'vocal_start', 'vocal_end'];
  for (const name of names) vm.runInContext(functionSource(batchSource, name), c);
}

function batchConfig(c, segments, extra = {}) {
  loadBatch(c);
  return {
    segments,
    source: snapshot(),
    sourceSnapshotHash: 'approved-hash',
    normalizeVideoType: value => value,
    isInstrumentalLyricText: text => text === '[instrumental]',
    flattenLyricForPrompt: text => String(text || '').trim(),
    approvedTimingPayloadForSegment: c.approvedTimingPayloadForSegment,
    buildShotAlignedSingerCueMap: c.buildShotAlignedSingerCueMap,
    normalizeLyricCueMapForSegment: segment => segment.lyric_cue_map || [],
    selectedPerformerSubjectsForSegment: segment => segment.noSinger ? [] : [{ id: 'singer', name: 'The Misprint' }],
    sceneDisplayName: segment => segment.id,
    segmentIndexInfo: () => ({ index: 0 }),
    videoType: 'singing',
    ...extra,
  };
}

test('batch preview classifies every scene and includes complete older maps', () => {
  const c = context();
  const first = { ...scene(), lyric_cue_map: legacyCueMap() };
  const second = { ...scene(), id: 'scene2' };
  const initial = c.buildApprovedTimingRefreshPlan(batchConfig(c, [first, second]));
  second.lyric_cue_map = initial.rows[1].cues;
  second.lyric_performance_mode = 'cue_map';
  second.lyric_shot_word_timing_enabled = true;
  const custom = { ...scene(), id: 'custom', custom_audio_path: 'custom.wav' };
  const mismatch = { ...scene(), id: 'mismatch', lyric_text: 'Different lyrics', scene_plan: undefined };
  const noSinger = { ...scene(), id: 'no-singer', noSinger: true };
  const stale = { ...scene(), id: 'stale', scene_plan: { ...scene().scene_plan, source_snapshot_hash: 'old-hash' } };
  const instrumental = { ...scene(), id: 'instrumental', lyric_text: '[instrumental]' };
  const plan = c.buildApprovedTimingRefreshPlan(batchConfig(c, [first, second, custom, mismatch, noSinger, stale, instrumental]));
  assert.deepEqual(Object.fromEntries(plan.rows.map(row => [row.sceneId, row.status])), {
    scene1: 'ready', scene2: 'unchanged', custom: 'custom_audio', mismatch: 'needs_review',
    'no-singer': 'needs_review', stale: 'needs_review', instrumental: 'not_eligible',
  });
  assert.equal(plan.summary.ready, 1);
  assert.equal(plan.summary.unchanged, 1);
  assert.equal(plan.summary.custom_audio, 1);
  assert.equal(plan.summary.needs_review, 3);
  assert.equal(plan.summary.not_eligible, 1);
  assert.match(plan.rows[0].changeText, /7\.709–8\.860s/);
  assert.match(plan.rows[0].changeText, /8\.161–8\.981s/);
});

test('batch diff explains shot-map changes even when vocal times are unchanged', () => {
  const c = context();
  const target = {
    ...scene(),
    lyric_shot_word_timing_enabled: false,
    lyric_cue_map: [
      { type: 'vocal', text: 'At the beginning', start: 3.774, end: 4.838, vocal_start: 3.82, vocal_end: 4.34 },
      { type: 'vocal', text: 'there was a number.', start: 8.161, end: 9.448, vocal_start: 8.161, vocal_end: 8.981 },
    ],
  };
  const plan = c.buildApprovedTimingRefreshPlan(batchConfig(c, [target]));
  assert.equal(plan.rows[0].status, 'ready');
  assert.match(plan.rows[0].changeText, /Shot map:/);
  assert.match(plan.rows[0].changeText, /3\.774–4\.838s/);
});

test('batch apply saves selected scenes once and preserves unselected maps and approved source', async () => {
  const c = context();
  const first = scene();
  const second = { ...scene(), id: 'scene2' };
  const beforeSecond = JSON.stringify(second.lyric_cue_map);
  const sourceBefore = JSON.stringify(snapshot());
  const saves = [];
  const histories = [];
  const plan = c.buildApprovedTimingRefreshPlan(batchConfig(c, [first, second]));
  const changed = await c.applyApprovedTimingRefreshPlan({
    ...batchConfig(c, [first, second]),
    plan,
    selectedIds: ['scene1'],
    pushHistory: () => histories.push('history'),
    saveSession: async () => { saves.push('save'); return {}; },
    renderMiniMaxSpeakerAssignmentPanel: () => {}, syncInspector: () => {}, render: () => {},
  });
  assert.deepEqual(changed, ['scene1']);
  assert.equal(first.lyric_cue_map[4].vocal_start, 8.161);
  assert.equal(JSON.stringify(second.lyric_cue_map), beforeSecond);
  assert.equal(saves.length, 1);
  assert.equal(histories.length, 1);
  assert.equal(JSON.stringify(snapshot()), sourceBefore);
});

test('editing a scene after preview aborts the whole apply before saving', async () => {
  const c = context();
  const first = scene();
  const second = { ...scene(), id: 'scene2' };
  const before = JSON.stringify(second.lyric_cue_map);
  const plan = c.buildApprovedTimingRefreshPlan(batchConfig(c, [first, second]));
  first.lyric_cue_map = [];
  let saves = 0;
  await assert.rejects(c.applyApprovedTimingRefreshPlan({
    ...batchConfig(c, [first, second]), plan, selectedIds: ['scene1', 'scene2'],
    pushHistory: () => {}, saveSession: async () => { saves += 1; },
  }), /changed after the timing preview/);
  assert.equal(saves, 0);
  assert.equal(JSON.stringify(second.lyric_cue_map), before);
});

test('a failed batch save rolls every modified scene back', async () => {
  const c = context();
  const first = scene();
  const second = { ...scene(), id: 'scene2' };
  const before = [first, second].map(segment => JSON.stringify({
    cues: segment.lyric_cue_map,
    mode: segment.lyric_performance_mode,
    exact: segment.lyric_shot_word_timing_enabled,
  }));
  const plan = c.buildApprovedTimingRefreshPlan(batchConfig(c, [first, second]));
  await assert.rejects(c.applyApprovedTimingRefreshPlan({
    ...batchConfig(c, [first, second]), plan, selectedIds: ['scene1', 'scene2'],
    pushHistory: () => {}, renderMiniMaxSpeakerAssignmentPanel: () => {}, syncInspector: () => {}, render: () => {},
    saveSession: async () => { throw new Error('save failed'); },
  }), /save failed/);
  assert.deepEqual([first, second].map(segment => JSON.stringify({
    cues: segment.lyric_cue_map,
    mode: segment.lyric_performance_mode,
    exact: segment.lyric_shot_word_timing_enabled,
  })), before);
});

test('batch refresh loads the approved source once and opens review without saving or transcribing', async () => {
  const posts = [];
  let dialog = null;
  const c = context({
    activeProjectFolderForSave: () => '/project',
    createProgressWindow: () => ({ set: () => {}, close: () => {} }),
    postJson: async (url, payload) => {
      posts.push({ url, payload });
      return { snapshot_ready: true, source_snapshot_hash: 'approved-hash', source: snapshot() };
    },
    showApprovedTimingRefreshDialog: options => { dialog = options; },
    applyRefreshedTimingSelection: async () => { throw new Error('not expected'); },
    regenerateRefreshedScenePrompts: async () => { throw new Error('not expected'); },
    miniMaxRefreshApprovedTimingsButton: { disabled: false },
    segmentIndexInfo: () => ({ index: 0 }),
    normalizeVideoType: value => value,
    isInstrumentalLyricText: text => text === '[instrumental]',
    selectedPerformerSubjectsForSegment: () => [{ id: 'singer', name: 'The Misprint' }],
    normalizeLyricCueMapForSegment: segment => segment.lyric_cue_map || [],
    sceneDisplayName: segment => segment.id,
    toast: () => {},
  });
  c.state.segments = [scene()];
  vm.runInContext(functionSource(transcriptionSource, 'currentApprovedTimingRefreshPlan'), c);
  vm.runInContext(functionSource(transcriptionSource, 'refreshApprovedTimingsForAllScenes'), c);
  const plan = await c.refreshApprovedTimingsForAllScenes();
  assert.equal(posts.length, 1);
  assert.equal(posts[0].payload.include_source, true);
  assert.equal(plan.summary.ready, 1);
  assert.equal(dialog.plan, plan);
  assert.equal(c.miniMaxRefreshApprovedTimingsButton.disabled, true);
  dialog.onClose();
  assert.equal(c.miniMaxRefreshApprovedTimingsButton.disabled, false);
});

test('changed-scene prompt regeneration skips auto timing and saves once', async () => {
  const calls = [];
  const saves = [];
  const cleanup = [];
  const first = scene();
  const second = { ...scene(), id: 'scene2', minimax_h3_prompt: 'old two' };
  first.minimax_h3_prompt = 'old one';
  const c = context({
    activeProjectFolderForSave: () => '/project',
    createProgressWindow: () => ({ set: () => {}, close: () => {} }),
    runMiniMaxH3PromptGeneration: async (segment, mode, options) => {
      calls.push({ id: segment.id, options });
      if (segment.id === 'scene2') throw new Error('prompt failed');
      return { prompt: 'new prompt' };
    },
    miniMaxH3ModeForSegment: () => 'reference_to_video',
    pushHistory: () => {}, syncInspector: () => {}, render: () => {},
    saveSession: async () => { saves.push('save'); return {}; },
    postJson: async url => { cleanup.push(url); return {}; },
    sceneDisplayName: segment => segment.id,
    segmentIndexInfo: () => ({ index: 0 }),
  });
  c.state.segments = [first, second];
  loadBatch(c);
  const before = [first, second].map(segment => c.approvedTimingSignatureForSegment(segment, value => value.lyric_cue_map || []));
  vm.runInContext(functionSource(transcriptionSource, 'regenerateRefreshedScenePrompts'), c);
  const result = await c.regenerateRefreshedScenePrompts(['scene1', 'scene2']);
  assert.equal(result.created, 1);
  assert.equal(result.failed, 1);
  assert.equal(first.minimax_h3_prompt, 'new prompt');
  assert.equal(second.minimax_h3_prompt, 'old two');
  assert.ok(calls.every(call => call.options.skipAutoTiming === true));
  assert.equal(saves.length, 1);
  assert.equal(cleanup.length, 1);
  assert.deepEqual([first, second].map(segment => c.approvedTimingSignatureForSegment(segment, value => value.lyric_cue_map || [])), before);
});

test('the Refresh Approved Timings button is exposed and wired', () => {
  const layout = readBuilderModule('minimax_panel_layout.mjs');
  const builder = readBuilderModule('builder.mjs');
  assert.match(layout, /makeButton\("Refresh Approved Timings", "primary"\)/);
  assert.match(builder, /miniMaxRefreshApprovedTimingsButton\.onclick = \(\) => refreshApprovedTimingsForAllScenes\(\)/);
});
