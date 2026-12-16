const { test } = require('node:test');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const fs = require('node:fs');
const path = require('node:path');
const { functionSource, readBuilderModule } = require('./builder_source.cjs');

test('seed hunt isolates scene continuation saves without changing the saved graph', async () => {
  const { isolateSeedHuntGraph } = await import('../web/music_video_builder/seed_hunt_graph.mjs');
  const graph = {
    sampler: { class_type: 'Sampler', inputs: {} },
    save: { class_type: 'VRGDG_MiniMaxH3SaveLatent', inputs: { latent: ['sampler', 0] } },
    draft: { class_type: 'VRGDG_MiniMaxH3SaveDraft', inputs: { latent: ['sampler', 0] } },
  };
  const result = isolateSeedHuntGraph(graph);
  assert.ok(graph.save);
  assert.equal(result.save, undefined);
  assert.ok(result.draft);
  graph.decode = { inputs: { samples: ['save', 0] } };
  assert.deepEqual(isolateSeedHuntGraph(graph).decode.inputs.samples, ['sampler', 0]);
  graph.decode.inputs.samples = ['save', 1];
  assert.throws(() => isolateSeedHuntGraph(graph), /cannot safely isolate/);
});

test('seed ranges are bounded and deterministic', async () => {
  const { seedHuntSeeds } = await import('../web/music_video_builder/seed_hunt_graph.mjs');
  assert.deepEqual(seedHuntSeeds(100, 3), [100, 101, 102]);
  for (const [seed, count] of [[-1, 1], [1, 0], [1, 17], [1.5, 2], [Number.MAX_SAFE_INTEGER, 2]]) {
    assert.throws(() => seedHuntSeeds(seed, count));
  }
});

test('Builder imports the path normalizer used when selecting a seed draft', () => {
  const source = fs.readFileSync(path.join(__dirname, '../web/music_video_builder/builder.mjs'), 'utf8');
  assert.match(source, /import\s*\{[^}]*\bmediaPathKey\b[^}]*\}\s*from\s*["']\.\/timeline_state\.mjs["']/s);
});

test('tool renders sequential previews and chooses only on explicit action', async () => {
  class Element {
    constructor(tag) { this.tag = tag; this.children = []; this.style = {}; this.value = ''; this.isConnected = true; }
    append(...items) { this.children.push(...items); }
    replaceChildren(...items) { this.children = items; }
    setAttribute() {}
    showModal() { this.modal = true; }
    querySelectorAll(tag) { return this.children.flatMap(child => child instanceof Element ? [...(child.tag === tag ? [child] : []), ...child.querySelectorAll(tag)] : []); }
    pause() {}
  }
  const old = global.document;
  global.document = { body: new Element('body'), createElement: tag => new Element(tag) };
  try {
    const { seedHuntSeeds } = await import('../web/music_video_builder/seed_hunt_graph.mjs');
    const sandbox = { makeButton: textContent => Object.assign(new Element('button'), {textContent}), document: global.document, seedHuntSeeds, makeEditorVideoUrl: path => path, Number };
    vm.createContext(sandbox);
    vm.runInContext(functionSource(readBuilderModule('seed_hunt.mjs'), 'createSeedHuntTool'), sandbox);
    const scene = { id: 's1', candidates: [] }, called = [], chosen = [];
    const tool = sandbox.createSeedHuntTool({ context: () => scene, toast() {},
      runOne: async (_scene, seed) => { called.push(seed); scene.candidates.push({seed, videoPath: `/video-${seed}.mp4`}); },
      choose: async item => chosen.push(item.seed) });
    tool.button.onclick();
    const panel = global.document.body.children[0];
    assert.equal(panel.tag, 'dialog');
    assert.ok(panel.modal);
    const button = text => panel.querySelectorAll('button').find(child => child.textContent === text);
    const run = button('Render seed previews');
    await run.onclick();
    assert.deepEqual(called, [1, 2, 3]);
    assert.deepEqual(chosen, []);
    assert.equal(panel.querySelectorAll('video').length, 3);
    await button('Use this draft').onclick();
    assert.deepEqual(chosen, [3]);
  } finally { global.document = old; }
});

test('deleting a draft saves first, only cleans owned files and preserves referenced media', async () => {
  const { discardSeedDraft } = await import('../web/music_video_builder/seed_hunt_cleanup.mjs');
  for (const planId of [undefined, '1-2-3-4']) {
    const base = planId ? '/p/shot_takes/1-2-3-4' : '/p';
    const stem = 'video_0002-seed_hunt_42_20261216_123456-audio';
    const item = { draftId:'a'.repeat(32), videoPath:base+'/rendered_scene_videos/'+stem+'.mp4',
      thumbnailPath:base+'/scene_video_thumbnails/'+stem+'.jpg' };
    const owner = { seed_hunt_candidates:[item] };
    const calls = [];
    const job = { project:'/p', planId, owner, item, segments:[owner],
      save:async () => { assert.equal(owner.seed_hunt_candidates.length, 0); return true; },
      deleteFile:async path => calls.push(path) };
    await assert.rejects(discardSeedDraft({...job,save:async()=>false}), /retained/);
    assert.equal(owner.seed_hunt_candidates[0], item);
    for (const ref of [{video_history:[item.videoPath]}, {minimax_h3_draft:{id:item.draftId}}, {video_path:item.videoPath}]) {
      await discardSeedDraft({...job,segments:[owner,ref]});
      assert.deepEqual(calls, []);
      owner.seed_hunt_candidates.push(item);
    }
    await discardSeedDraft({...job,project:'/elsewhere'});
    assert.deepEqual(calls, []);
    owner.seed_hunt_candidates.push(item);
    await discardSeedDraft(job);
    assert.deepEqual(calls, [item.videoPath,item.thumbnailPath,...['pass1.pt','workflow.json'].map(name=>base+'/minimax_drafts/'+item.draftId+'/'+name)]);
    assert.equal(owner.seed_hunt_candidates.length, 0);
  }
});
