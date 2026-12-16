// Smoke test for the Story Builder window: opens it on a small fake DOM, renders every tab, and saves the scene plan.
import assert from 'node:assert/strict';
import { registerHooks } from 'node:module';
import { test } from 'node:test';

// ComfyUI's own scripts are not available outside the browser.
registerHooks({
  resolve(specifier, context, nextResolve) {
    if (/scripts\/(app|api)\.js$/.test(specifier)) {
      return { url: 'data:text/javascript,export const app = {}; export const api = (globalThis.fakeComfyApi ||= {});', shortCircuit: true };
    }
    return nextResolve(specifier, context);
  },
  // The Builder's .js files are ES modules too.
  load(url, context, nextLoad) {
    if (url.includes('/web/') && url.endsWith('.js')) return { ...nextLoad(url, { ...context, format: 'module' }), format: 'module' };
    return nextLoad(url, context);
  },
});

class FakeElement {
  constructor(tagName) {
    this.tagName = String(tagName).toUpperCase();
    this.children = [];
    this.style = { cssText: '' };
    this.dataset = {};
    this.listeners = {};
    this.value = '';
    this.parent = null;
    this.ownText = '';
  }
  append(...nodes) {
    for (const node of nodes) {
      const child = typeof node === 'string' ? Object.assign(new FakeElement('#text'), { ownText: node }) : node;
      child.parent = this;
      this.children.push(child);
    }
  }
  appendChild(node) { this.append(node); return node; }
  replaceChildren(...nodes) { this.children = []; this.append(...nodes); }
  insertBefore(node) { this.append(node); return node; }
  remove() { if (this.parent) this.parent.children = this.parent.children.filter((child) => child !== this); }
  set textContent(value) { this.children = []; this.ownText = String(value); }
  get textContent() { return this.ownText + this.children.map((child) => child.textContent).join(''); }
  set innerHTML(value) { this.children = []; this.ownText = String(value).replace(/<[^>]+>/g, ' '); }
  get innerHTML() { return this.ownText; }
  get options() { return this.children.filter((child) => child.tagName === 'OPTION'); }
  get selectedOptions() { return this.options.filter((option) => option.value === this.value); }
  addEventListener(name, handler) { (this.listeners[name] ||= []).push(handler); }
  removeEventListener() {}
  setAttribute(name, value) { this[name] = value; }
  querySelector() { return null; }
  querySelectorAll() { return []; }
  closest() { return null; }
  focus() {}
  click() { this.onclick?.(); }
  all() { return [this, ...this.children.flatMap((child) => child.all())]; }
}

globalThis.HTMLElement = FakeElement;
globalThis.document = {
  body: new FakeElement('body'),
  head: new FakeElement('head'),
  createElement: (tag) => new FakeElement(tag),
  createTextNode: (text) => Object.assign(new FakeElement('#text'), { ownText: String(text) }),
  getElementById: () => null,
  addEventListener() {},
};
globalThis.window = globalThis;
globalThis.addEventListener = () => {};
globalThis.dispatchEvent = () => true;
globalThis.localStorage = { getItem: () => null, setItem() {} };

const { createStoryBuilder } = await import('../web/music_video_builder/story_builder.mjs');
const { normalizeBuilderStoryLayer } = await import('../web/music_video_builder/model_settings.mjs');

function project() {
  const segments = Array.from({ length: 6 }, (_, index) => ({
    id: `seg_${index + 1}`, start: index * 5, end: (index + 1) * 5, lyric_text: index === 5 ? '' : `line ${index + 1}`,
    timeline_note: index === 1 ? 'She runs to the porch.' : '', i2v_notes: '', notes: '',
  }));
  const layer = {
    story_flow_version: 2,
    story_book: { title: 'T', premise: 'P', chapters: [
      { id: 'ch_1', title: 'Home', setting_id: 'setting_home', paragraphs: ['Mara packs.'] },
      { id: 'ch_2', title: 'Away', setting_id: 'setting_train', paragraphs: ['Mara rides.'] },
    ] },
    story_book_text: 'Chapter 1: Home\nSetting: Home\n\nMara packs.',
    story_settings: [{ id: 'setting_home', name: 'Home', look: 'Pine.' }, { id: 'setting_train', name: 'Train', look: '' }],
    story_acts: [
      { id: 'act_1', chapter_id: 'ch_1', title: 'Pack', summary: 'Packing.', cast_ids: ['mara'], scene_ids: ['seg_1', 'seg_2', 'seg_3'] },
      { id: 'act_2', chapter_id: 'ch_2', title: 'Ride', summary: 'Riding.', cast_ids: ['mara'], scene_ids: ['seg_4', 'seg_5', 'seg_6'] },
    ],
    story_scene_plan: segments.map((segment, index) => ({
      scene_id: segment.id, act_id: index < 3 ? 'act_1' : 'act_2', story_slice: `slice ${index + 1}`, spot: index < 3 ? 'Kitchen' : 'Sleeper Car',
      mood: 'calm', performance_mode: index === 2 ? 'no_lip_sync' : 'singing', note_sources: [],
    })),
  };
  return {
    segments,
    overlaySegments: [],
    timelineMarkers: [{ id: 'm1', start: 6, end: 12, label: 'Story event', note: 'She finds the letter.' }],
    builderStoryLayer: layer,
    fluxReferenceBuilder: { subjects: [{ id: 'mara', name: 'Mara', reference_type: 'character', image: { path: 'C:/m.png' } }], locations: [], scene_map: {} },
  };
}

function setup(extra = {}) {
  const state = project();
  const calls = { saves: [], hosted: [], storyboard: 0, errors: [], order: [], beats: [], prompts: 0, promptArgs: [], generated: [], defaults: [], progress: [] };
  const builder = createStoryBuilder({
    autoSaveSessionQuiet: async (label) => { calls.saves.push(label); },
    createProgressWindow: () => ({ set(message) { calls.progress.push(message); }, close() {} }),
    createSceneBeats: async (options) => { calls.beats.push(options); state.segments[0].story_beat = 'Mara folds a shirt.'; },
    createVideoPrompts: async (options) => { calls.prompts += 1; calls.promptArgs.push(options); },
    getLlmPayload: () => ({ llm_runner: 'lm_studio' }),
    normalizeBuilderStoryLayer,
    openFluxReferenceBuilderModal: (options) => {
      calls.hosted.push(options.focusedSection);
      assert.ok(options.host instanceof FakeElement, 'the Reference Builder is hosted inside the tab');
      // Like the real one: Save writes back the copy of the cards taken when it opened.
      const copy = JSON.parse(JSON.stringify(state.fluxReferenceBuilder));
      return { save: async () => { calls.order.push('hosted save'); state.fluxReferenceBuilder = copy; }, close() {},
        generateMissingSubjectImages: () => calls.generated.push('characters'),
        generateMissingLocationImages: () => calls.generated.push('locations') };
    },
    openLyricMappingWorkflowModal() {},
    openLyricReviewModal() {},
    // Like the Storyboard loader: the focused Scene Defaults view arrives asynchronously.
    openSceneDefaults: async (options) => {
      assert.ok(options.host instanceof FakeElement, 'Scene Defaults is hosted inside the Song tab');
      calls.defaults.push('open');
      return { save: async () => { calls.defaults.push('save'); }, close: () => { calls.defaults.push('close'); } };
    },
    openStoryboardClassic: () => { calls.storyboard += 1; },
    pushHistory() {},
    referenceBuilderPayload: () => state.fluxReferenceBuilder,
    render() {},
    state,
    storyboardScenePayload: () => state.segments.map((segment) => ({ id: segment.id, lyrics: segment.lyric_text })),
    ...extra,
  });
  return { state, calls, builder };
}

test('each tab offers Story Mode\'s own instructions, and the steps send the project folder', async () => {
  const opened = [];
  const bodies = [];
  const { state, builder } = setup({ projectFolder: () => 'C:/projects/song', openInstructions: (key, segment) => opened.push([key, segment.id]) });
  state.projectVideoEngine = 'minimax_h3';
  state.miniMaxH3Settings = { video_mode: 'reference_to_video' };
  globalThis.fakeComfyApi.fetchApi = async (url, options) => {
    bodies.push(JSON.parse(options.body));
    return { ok: true, json: async () => ({ ok: true, story_layer: {} }) };
  };
  try {
    builder.openStoryBuilder({ tab: 'acts' });
    await tick();
    findButton('Edit Acts Instructions').onclick();
    builder.openStoryBuilder({ tab: 'prompts' });
    await tick();
    findButton('Edit Scene Beat Instructions').onclick();
    findButton('Edit MiniMax Prompt Instructions').onclick();
    assert.deepEqual(opened, [['story_mode_acts', 'seg_1'], ['story_mode_scene_beat', 'seg_1'],
      ['minimax_h3_story_mode_reference_to_video', 'seg_1']]);
    builder.openStoryBuilder({ tab: 'acts' });
    await tick();
    await findButton('Rebuild All Acts').onclick();
    await tick();
    assert.equal(bodies.at(-1)?.project_folder, 'C:/projects/song');
  } finally {
    delete globalThis.fakeComfyApi.fetchApi;
  }
  findButton('Close').onclick();
  await tick();
});

const tick = () => new Promise((resolve) => setTimeout(resolve, 0));
const beatSelector = () => document.body.all().find(node => node['aria-label'] === 'Select scene beat');
function selectBeat(id) {
  const selector = beatSelector();
  selector.value = id;
  selector.onchange();
}
const findButton = (label) => document.body.all().find((node) => node.tagName === 'BUTTON' && node.textContent.trim() === label);

test('every tab renders without an error', async () => {
  const { calls, builder } = setup();
  const originalError = console.error;
  console.error = (...args) => calls.errors.push(args.join(' '));
  try {
    builder.openStoryBuilder();
    await tick();
    for (const tab of ['song', 'cast', 'story', 'acts', 'scenes', 'places', 'prompts']) {
      builder.openStoryBuilder({ tab });
      await tick();
      assert.ok(!document.body.textContent.includes('This tab failed to open'), `${tab} tab failed to render`);
    }
  } finally {
    console.error = originalError;
  }
  assert.deepEqual(calls.errors, []);
  assert.deepEqual(calls.hosted, ['subjects', 'locations']);
  findButton('Open Storyboard').onclick();
  assert.equal(calls.storyboard, 1);
  findButton('Close').onclick();
  await tick();
  assert.equal(document.body.children.length, 0, 'closing removes the window');
});

test('building locations keeps the new cards when the hosted Reference Builder saves its copy', async () => {
  const { state, calls, builder } = setup();
  globalThis.fakeComfyApi.fetchApi = async () => {
    calls.order.push('build');
    return { ok: true, json: async () => ({ ok: true, story_layer: {}, locations: [
      { name: 'Home - Kitchen', description: 'Pine kitchen.', story_setting_id: 'setting_home', story_act_ids: ['act_1'], scene_ids: ['seg_1', 'seg_2'] },
    ] }) };
  };
  try {
    builder.openStoryBuilder({ tab: 'places' });
    await tick();
    await findButton('Build Locations From Story').onclick();
    await tick();
    assert.deepEqual(calls.order.slice(0, 2), ['hosted save', 'build'], 'the hosted builder is saved before the build');
    assert.deepEqual(state.fluxReferenceBuilder.locations.map((card) => card.name), ['Home - Kitchen']);
    assert.equal(state.fluxReferenceBuilder.scene_map.seg_1, state.fluxReferenceBuilder.locations[0].id);
    assert.deepEqual(calls.generated, [], 'building locations never opens the image generator');
    findButton('Close').onclick();
    await tick();
    assert.deepEqual(state.fluxReferenceBuilder.locations.map((card) => card.name), ['Home - Kitchen'], 'closing keeps the cards');
  } finally {
    delete globalThis.fakeComfyApi.fetchApi;
  }
});

test('beats and prompts tab creates beats and prompts and saves edits', async () => {
  const { state, calls, builder } = setup();
  state.projectVideoEngine = 'minimax_h3';
  builder.openStoryBuilder({ tab: 'prompts' });
  await tick();
  assert.equal(findButton('Create Video Prompts').disabled, true, 'prompts need a beat first');
  await findButton('Create Missing Beats').onclick();
  await tick();
  assert.deepEqual(calls.beats, [{ overwrite: false }]);
  assert.equal(findButton('Create Video Prompts').disabled, false);
  await findButton('Create Video Prompts').onclick();
  await tick();
  assert.equal(calls.prompts, 1);
  const boxes = document.body.all().filter((node) => node.tagName === 'TEXTAREA');
  assert.equal(boxes.length, 2, 'only the active scene is mounted');
  assert.equal(boxes[0].value, 'Mara folds a shirt.');
  boxes[1].value = 'Close-up, Mara folds a shirt.';
  await findButton('Save Beats And Prompts').onclick();
  assert.equal(state.segments[0].minimax_h3_prompt, 'Close-up, Mara folds a shirt.');
  assert.equal(state.segments[0].minimax_h3_prompt_origin, 'manual');
  assert.equal(state.segments[1].minimax_h3_prompt_origin, undefined, 'unchanged prompts keep their origin');
  assert.ok(calls.saves.includes('story builder beats and prompts edited'));
  findButton('Close').onclick();
  await tick();
});

test('Reference to Video blocks prompts for scenes with no image and opens the image generator', async () => {
  const { state, calls, builder } = setup();
  state.projectVideoEngine = 'minimax_h3';
  state.miniMaxH3Settings = { video_mode: 'reference_to_video' };
  state.segments[0].story_beat = 'A beat.';
  // Mara has an image and is mapped to scenes 1-3; scenes 4-6 only have an imageless location.
  state.fluxReferenceBuilder.subject_scene_map = { seg_1: ['mara'], seg_2: ['mara'], seg_3: ['mara'] };
  state.fluxReferenceBuilder.locations = [{ id: 'loc_1', name: 'Train - Sleeper Car', story_setting_id: 'setting_train', image: {} }];
  state.fluxReferenceBuilder.scene_map = { seg_4: 'loc_1', seg_5: 'loc_1', seg_6: 'loc_1' };
  builder.openStoryBuilder({ tab: 'prompts' });
  await tick();
  assert.equal(findButton('Create Video Prompts').disabled, true);
  assert.ok(document.body.textContent.includes('Scenes 4-6 have no character or location image'));
  assert.ok(!document.body.textContent.includes('Generate Missing Location Images'), 'location images are made in the Places tab');
  state.fluxReferenceBuilder.locations[0].image = { path: 'C:/car.png' };
  builder.openStoryBuilder({ tab: 'prompts' });
  await tick();
  assert.equal(findButton('Create Video Prompts').disabled, false);
  findButton('Close').onclick();
  await tick();
});

test('the story cast checklist saves who the story is about', async () => {
  const { state, builder } = setup();
  state.fluxReferenceBuilder.subjects.push({ id: 'joe', name: 'Joe', reference_type: 'character', image: {} });
  builder.openStoryBuilder({ tab: 'story' });
  await tick();
  const boxes = document.body.all().filter((node) => node.tagName === 'INPUT' && node.type === 'checkbox');
  assert.equal(boxes.length, 2, 'one tick per character; no option to add new people');
  assert.ok(!document.body.textContent.includes('Find Cast In Story'), 'no scan for other characters');
  const [mara, joe] = boxes;
  assert.equal(mara.checked && joe.checked, true, 'every card is ticked when none were picked');
  const roles = document.body.all().filter((node) => node.tagName === 'SELECT' && node.options.some((option) => option.value === 'love_interest') && node.options.some((option) => option.value === 'main'));
  assert.deepEqual(roles.map((select) => select.value), ['main', 'supporting'], 'the first character is the main character');
  // Make Joe the main character: Mara becomes supporting.
  roles[1].value = 'main';
  await roles[1].onchange();
  assert.equal(state.builderStoryLayer.story_main_cast_id, 'joe');
  assert.deepEqual(state.builderStoryLayer.story_cast_roles, { mara: 'supporting', joe: 'main' });
  assert.equal(roles[0].value, 'supporting');
  roles[0].value = 'love_interest';
  await roles[0].onchange();
  assert.deepEqual(state.builderStoryLayer.story_cast_roles, { mara: 'love_interest', joe: 'main' });
  // A relationship between them.
  await findButton('Add Relationship').onclick();
  assert.deepEqual(state.builderStoryLayer.story_relationships, [{ a: 'mara', b: 'joe', type: 'love_interest', note: '' }]);
  joe.checked = false;
  await joe.onchange();
  assert.deepEqual(state.builderStoryLayer.story_cast_ids, ['mara']);
  assert.equal(state.builderStoryLayer.story_main_cast_id, 'mara', 'an unticked main character hands over to a ticked one');
  mara.checked = false;
  await mara.onchange();
  assert.deepEqual(state.builderStoryLayer.story_cast_ids, ['mara'], 'unticking everyone is refused');
  findButton('Close').onclick();
  await tick();
});

test('a scene cast set with the chips is the user\'s, reaches the scene mapping and keeps the direction', async () => {
  const { state, builder } = setup();
  state.fluxReferenceBuilder.subjects.push({ id: 'joe', name: 'Joe', reference_type: 'character', image: {} });
  state.builderStoryLayer.story_scene_plan[0].cast_ids = ['mara'];
  state.builderStoryLayer.story_scene_plan[0].cast_source = 'story';
  builder.openStoryBuilder({ tab: 'scenes' });
  await tick();
  const joeChips = document.body.all().filter((node) => node.tagName === 'BUTTON' && node.textContent === 'Joe');
  assert.equal(joeChips.length, 6, 'one chip per character per scene');
  joeChips[0].onclick();
  assert.equal(joeChips[0].textContent, '✓ Joe');
  const notes = document.body.all().filter((node) => node.tagName === 'TEXTAREA' && node.placeholder.startsWith('Your direction for this scene'));
  notes[0].value = 'Joe arrives with flowers.';
  await findButton('Save Scene Plan And Notes').onclick();
  const entry = state.builderStoryLayer.story_scene_plan.find((item) => item.scene_id === 'seg_1');
  assert.deepEqual([entry.cast_ids, entry.cast_source, entry.user_note], [['mara', 'joe'], 'manual', 'Joe arrives with flowers.']);
  assert.deepEqual(state.fluxReferenceBuilder.subject_scene_map.seg_1, ['mara', 'joe']);
  const untouched = state.builderStoryLayer.story_scene_plan.find((item) => item.scene_id === 'seg_2');
  assert.equal(untouched.cast_source, '', 'scenes you did not change are not marked as yours');
  findButton('Close').onclick();
  await tick();
});

test('the Song tab hosts Scene Defaults and saves them when you leave it', async () => {
  const { calls, builder } = setup();
  builder.openStoryBuilder({ tab: 'song' });
  await tick();
  assert.ok(document.body.textContent.includes('Scene Defaults'));
  assert.deepEqual(calls.defaults, ['open']);
  builder.openStoryBuilder({ tab: 'story' });
  await tick();
  assert.deepEqual(calls.defaults, ['open', 'save', 'close']);
  findButton('Close').onclick();
  await tick();
});

test('saving the scene plan sets each scene performance and keeps the notes', async () => {
  const { state, calls, builder } = setup();
  builder.openStoryBuilder({ tab: 'scenes' });
  await tick();
  await findButton('Save Scene Plan And Notes').onclick();
  assert.equal(state.segments[2].performance_mode, 'no_lip_sync');
  assert.equal(state.segments[2].lyric_no_lip_sync, true);
  assert.equal(state.segments[0].performance_mode, 'singing');
  assert.equal(state.segments[1].timeline_note, 'She runs to the porch.');
  assert.ok(calls.saves.includes('story builder scene plan edited'));
  findButton('Close').onclick();
  await tick();
});

test('continued scenes become masked continuations, can be ticked by hand and carry a direction', async () => {
  const { state, calls, builder } = setup();
  state.projectVideoEngine = 'minimax_h3';
  state.miniMaxH3Settings = { video_mode: 'reference_to_video', render_pass: 'single', continuity_mode: 'off' };
  builder.openStoryBuilder({ tab: 'scenes' });
  await tick();
  const modeSelect = document.body.all().find((node) => node.tagName === 'SELECT' && node.options.some((option) => option.value === 'location'));
  modeSelect.value = 'location';
  await modeSelect.onchange();
  await tick();
  const masked = (segment) => segment.use_scene_minimax_h3_settings === true
    && segment.minimax_h3_settings.continuity_mode === 'latent_continuation_masked'
    && segment.minimax_h3_settings.location_transition_preset === 'masked'
    && segment.minimax_h3_settings.continuity_prompt_from_last_frame === true;
  // Kitchen is scenes 1-3 (chapter 1), Sleeper Car is scenes 4-6 (chapter 2): a new chapter never continues.
  assert.deepEqual(state.segments.map(masked), [false, true, true, false, true, true]);
  assert.equal(state.builderStoryLayer.story_continuation_mode, 'location');
  assert.ok(document.body.textContent.includes('MASKED: Scene 1 → Scene 2'), 'a visible marker names both scenes');
  assert.ok(document.body.textContent.includes('4 scenes continue from the scene before'));

  // Untick scene 2 by hand, give scene 3 a direction.
  const ticks = document.body.all().filter((node) => node.tagName === 'INPUT' && node.type === 'checkbox'
    && node.parent?.textContent.includes('Continue from'));
  assert.equal(ticks.length, 5, 'every scene but the first can continue');
  ticks[0].checked = false;
  ticks[0].onchange();
  const directions = document.body.all().filter((node) => node.tagName === 'TEXTAREA' && node.placeholder.startsWith('During the continuation'));
  directions[1].value = 'She drops the letter and runs out.';
  await findButton('Save Scene Plan And Notes').onclick();
  await tick();
  assert.deepEqual(state.segments.map(masked), [false, false, true, false, true, true]);
  assert.equal(state.segments[1].story_masked_continuation, undefined, 'the story turned its own change back off');
  assert.equal(state.segments[2].minimax_h3_continuation_direction, 'She drops the letter and runs out.');
  const plan = Object.fromEntries(state.builderStoryLayer.story_scene_plan.map((entry) => [entry.scene_id, entry]));
  assert.deepEqual([plan.seg_2.continues_previous, plan.seg_2.continuation_source], [false, 'manual']);
  assert.deepEqual([plan.seg_3.continues_previous, plan.seg_3.continuation_source], [true, 'auto']);

  // The mode no longer overrides the hand-made choice.
  builder.openStoryBuilder({ tab: 'scenes' });
  await tick();
  assert.equal(state.segments[1].use_scene_minimax_h3_settings, false);

  // Beats & Prompts marks the continued scenes and edits their direction.
  builder.openStoryBuilder({ tab: 'prompts' });
  await tick();
  assert.ok(document.body.textContent.includes('3 scenes are masked continuations'));
  selectBeat("seg_3");
  const promptDirections = document.body.all().filter((node) => node.tagName === 'TEXTAREA' && node.placeholder === 'What happens once the carried-on moment settles.');
  assert.equal(promptDirections.length, 1);
  promptDirections[0].value = 'She sits on the bed.';
  await findButton('Save Beats And Prompts').onclick();
  assert.equal(state.segments[2].minimax_h3_continuation_direction, 'She sits on the bed.');
  assert.ok(calls.saves.includes('story builder continuation directions'));
  findButton('Close').onclick();
  await tick();
});

test('reset scene plan clears the plan and the masked continuations it set', async () => {
  const { state, calls, builder } = setup();
  state.projectVideoEngine = 'minimax_h3';
  state.miniMaxH3Settings = { video_mode: 'reference_to_video', render_pass: 'single', continuity_mode: 'off' };
  builder.openStoryBuilder({ tab: 'scenes' });
  await tick();
  const modeSelect = document.body.all().find((node) => node.tagName === 'SELECT' && node.options.some((option) => option.value === 'location'));
  modeSelect.value = 'location';
  await modeSelect.onchange();
  await tick();
  assert.equal(state.segments[1].story_masked_continuation, true);
  await findButton('Reset Scene Plan').onclick();
  await tick();
  assert.deepEqual(state.builderStoryLayer.story_scene_plan, []);
  assert.equal(state.segments[1].use_scene_minimax_h3_settings, false, 'the masked scene is back to the project settings');
  assert.equal(state.segments[1].timeline_note, 'She runs to the porch.', 'notes are kept');
  assert.ok(calls.saves.includes('story builder scene plan reset'));
  assert.equal(findButton('Reset Scene Plan').disabled, true);
  findButton('Close').onclick();
  await tick();
});

test('the premise saves on its own and nothing is shown as out of date', async () => {
  const { state, calls, builder } = setup();
  builder.openStoryBuilder({ tab: 'story' });
  await tick();
  assert.ok(!document.body.textContent.includes('The story is out of date'));
  const premise = document.body.all().find((node) => node.tagName === 'TEXTAREA' && node.placeholder.startsWith('A son rides'));
  premise.value = 'Mara leaves home for good.';
  const tone = document.body.all().find((node) => node.tagName === 'INPUT' && String(node.placeholder || '').startsWith('Tone, genre'));
  tone.value = '1970s rural Ohio, bittersweet';
  await findButton('Save Premise').onclick();
  assert.equal(state.builderStoryLayer.overall_story_idea, 'Mara leaves home for good.');
  assert.equal(state.builderStoryLayer.story_tone_notes, '1970s rural Ohio, bittersweet');
  assert.ok(calls.saves.includes('story builder premise'));
  { const t = document.body.textContent; const i = t.indexOf('out of date'); assert.ok(i < 0, 'no out-of-date warnings: ' + t.slice(Math.max(0, i - 120), i + 80)); }
  findButton('Close').onclick();
  await tick();
});

test('scenes are grouped in act sections, and Replan asks for a location and story, then replans the act or ticked scenes', async () => {
  const { state, calls, builder } = setup();
  const bodies = [];
  globalThis.fakeComfyApi.fetchApi = async (url, options) => {
    bodies.push(JSON.parse(options.body));
    return { ok: true, json: async () => ({ ok: true, story_layer: { story_scene_plan: state.builderStoryLayer.story_scene_plan } }) };
  };
  try {
    builder.openStoryBuilder({ tab: 'scenes' });
    await tick();
    const text = document.body.textContent;
    assert.ok(text.includes('Chapter 1: Home') && text.includes('Chapter 2: Away'), 'each act is a section under its chapter');
    assert.ok(!findButton('Replan Out-Of-Date Acts (1)'));
    // Replan This Act opens a window for the location and a bit of story, and can replan only the ticked scenes.
    findButton('Replan This Act').onclick();
    const boxes = document.body.all().filter((node) => node.tagName === 'TEXTAREA' && /^(Where it happens|What must happen)/.test(node.placeholder));
    assert.equal(boxes.length, 2, 'a location box and a story box');
    boxes[0].value = 'A rooftop at dusk.';
    boxes[1].value = 'She burns the letter.';
    const mode = document.body.all().find((node) => node.tagName === 'SELECT' && node.options?.some((option) => option.value === 'some'));
    mode.value = 'some';
    mode.onchange();
    const sceneTicks = document.body.all().filter((node) => node.tagName === 'INPUT' && node.type === 'checkbox' && node.parent?.textContent?.startsWith('Scene '));
    sceneTicks[1].checked = true;
    await findButton('Replan').onclick();
    await tick();
    assert.deepEqual(bodies.filter((body) => body.scene_ids).map((body) => [body.act_id, body.scene_ids]), [['act_1', ['seg_2']]], 'only the ticked scene is replanned');
    assert.ok(bodies.some((body) => body.act_id === 'act_1' && !body.scene_ids), 'the act description is rewritten from the new plan');
    assert.deepEqual(calls.beats.at(-1), { overwrite: true, sceneIds: ['seg_2'] }, 'the replanned scene gets a new beat from its new plan');
    const act = state.builderStoryLayer.story_acts[0];
    assert.deepEqual([act.location_note, act.direction], ['A rooftop at dusk.', 'She burns the letter.'], 'the act keeps your words');
  } finally {
    delete globalThis.fakeComfyApi.fetchApi;
  }
  findButton('Close').onclick();
  await tick();
});

test('beats and prompts are redone for ticked scenes or one scene only', async () => {
  const { state, calls, builder } = setup();
  state.projectVideoEngine = 'minimax_h3';
  for (const segment of state.segments) segment.story_beat = `beat of ${segment.id}`;
  builder.openStoryBuilder({ tab: 'prompts' });
  await tick();
  assert.equal(findButton('Redo Beats (0)').disabled, true);
  assert.equal(findButton('Redo Prompts (0)').disabled, true);
  // Changing a plan marks nothing out of date; a scene's own Redo Beat runs just that scene.
  state.builderStoryLayer.story_scene_plan[1].story_slice = 'Mara burns the letter.';
  builder.openStoryBuilder({ tab: 'prompts' });
  await tick();
  assert.ok(!document.body.textContent.includes('OUT OF DATE'));
  assert.equal(findButton('Redo Beats (0)').disabled, true);
  findButton('Next →').click();
  await findButton('Redo Beat').onclick();
  await tick();
  assert.deepEqual(calls.beats.at(-1), { overwrite: true, sceneIds: ['seg_2'] });
  // A ticked scene is added to both buttons.
  builder.openStoryBuilder({ tab: 'prompts' });
  await tick();
  assert.equal(beatSelector().value, 'seg_2');
  selectBeat('seg_3');
  const box = document.body.all().find(node => node.type === 'checkbox');
  box.checked = true;
  box.onchange();
  findButton('← Previous').click();
  assert.match(beatSelector().options[2].textContent, /✓/);
  assert.ok(findButton('Redo Beats (1)'));
  await findButton('Redo Prompts (1)').onclick();
  await tick();
  assert.deepEqual(calls.promptArgs.at(-1), { sceneIds: ['seg_3'], storyMode: true });
  assert.ok(findButton('Redo Prompts (0)'), 'ticks are cleared after a run');
  findButton('Close').onclick();
  await tick();
});

test('planning all scenes runs act by act and says which act and scenes it is on', async () => {
  const { state, calls, builder } = setup();
  const bodies = [];
  globalThis.fakeComfyApi.fetchApi = async (url, options) => {
    bodies.push(JSON.parse(options.body));
    return { ok: true, json: async () => ({ ok: true, story_layer: { story_scene_plan: state.builderStoryLayer.story_scene_plan } }) };
  };
  try {
    builder.openStoryBuilder({ tab: 'scenes' });
    await tick();
    await findButton('Replan All Scenes').onclick();
    await tick();
    assert.deepEqual(bodies.map((body) => [body.act_id, body.unload_after]), [['act_1', false], ['act_2', true]],
      'one call per act, and the model is only let go after the last one');
    const text = calls.progress.join(' | ');
    assert.ok(text.includes('Act 1 of 2: Pack') && text.includes('Act 2 of 2: Ride'));
    assert.ok(text.includes('Scenes 1-3 (3 scenes)') && text.includes('Waiting for the LLM: 0s'));
    assert.ok(text.includes('Planned 2 acts.'));
  } finally {
    delete globalThis.fakeComfyApi.fetchApi;
  }
  findButton('Close').onclick();
  await tick();
});

test('Update Story From This Scene keeps the change and adapts the act', async () => {
  const { state, calls, builder } = setup();
  state.fluxReferenceBuilder.subjects.push({ id: 'joe', name: 'Joe', reference_type: 'character', image: {} });
  const bodies = [];
  globalThis.fakeComfyApi.fetchApi = async (url, options) => {
    const body = JSON.parse(options.body);
    bodies.push([url, body]);
    const layerSent = body.story_layer;
    const plan = layerSent.story_scene_plan.map((entry) => (entry.scene_id === 'seg_2'
      ? { ...entry, story_slice: 'Joe arrives with flowers.', interaction: 'Joe offers the flowers.' } : entry));
    const acts = layerSent.story_acts.map((act) => (act.id === 'act_1' ? { ...act, summary: 'Packing, until Joe arrives.' } : act));
    return { ok: true, json: async () => ({ ok: true, chapter_id: 'ch_1', other_scenes: [{ scene_id: 'seg_3', reason: 'Joe is there now' }],
      story_layer: { story_scene_plan: plan, story_acts: acts, story_book: layerSent.story_book, story_book_text: layerSent.story_book_text } }) };
  };
  try {
    builder.openStoryBuilder({ tab: 'scenes' });
    await tick();
    const joeChips = document.body.all().filter((node) => node.tagName === 'BUTTON' && node.textContent === 'Joe');
    joeChips[1].onclick();
    const notes = document.body.all().filter((node) => node.tagName === 'TEXTAREA' && node.placeholder.startsWith('Your direction for this scene'));
    notes[1].value = 'Joe arrives with flowers.';
    const updates = document.body.all().filter((node) => node.tagName === 'BUTTON' && node.textContent === 'Update Story From This Scene');
    assert.equal(updates.length, 6);
    await updates[1].onclick();
    await tick();
    const [url, sent] = bodies[0];
    assert.ok(url.endsWith('/story_mode/revise_scene'));
    assert.equal(sent.scene_id, 'seg_2');
    const sentEntry = sent.story_layer.story_scene_plan.find((entry) => entry.scene_id === 'seg_2');
    assert.deepEqual([sentEntry.cast_ids, sentEntry.cast_source, sentEntry.user_note], [['joe'], 'manual', 'Joe arrives with flowers.'],
      'your change is saved before the LLM step');
    assert.equal(state.builderStoryLayer.story_acts[0].summary, 'Packing, until Joe arrives.');
    assert.deepEqual(calls.beats, [], 'updating the story writes no beat unless the write-after-plan tickbox is on');
    const redo = document.body.all().filter((node) => node.tagName === 'BUTTON' && node.textContent.startsWith('Save And Redo This Scene'));
    await redo[2].onclick();
    await tick();
    assert.deepEqual(calls.beats.at(-1), { overwrite: true, sceneIds: ['seg_3'] }, 'the per-scene button redoes only that scene');
    assert.deepEqual(state.fluxReferenceBuilder.subject_scene_map.seg_2, ['joe']);
    const text = document.body.textContent;
    assert.ok(!text.includes('out of date'), 'nothing is shown as out of date');
  } finally {
    delete globalThis.fakeComfyApi.fetchApi;
  }
  findButton('Close').onclick();
  await tick();
});

test('each scene in the Scenes tab plays its part of the song, and stops at its end', async () => {
  const { state, builder } = setup();
  state.audioPath = 'C:/song.mp3';
  const played = [];
  let lastAudio = null;
  FakeElement.prototype.play = function play() {
    lastAudio = this;
    played.push(this.currentTime);
    this.paused = false;
    return Promise.resolve();
  };
  FakeElement.prototype.pause = function pause() { this.paused = true; };
  try {
    builder.openStoryBuilder({ tab: 'scenes' });
    await tick();
    const plays = document.body.all().filter((node) => node.tagName === 'BUTTON' && node.textContent === '▶ Play Scene Audio');
    assert.equal(plays.length, 6, 'one player button per scene');
    plays[1].onclick();
    assert.deepEqual(played, [5], 'scene 2 starts at its own start');
    assert.equal(lastAudio.src.includes(encodeURIComponent('C:/song.mp3')), true);
    // At the scene's end (10s) the player stops by itself.
    lastAudio.currentTime = 7;
    lastAudio.ontimeupdate();
    assert.equal(plays[1].textContent, '■ Stop 0:02.0 / 0:05.0');
    lastAudio.currentTime = 10;
    lastAudio.ontimeupdate();
    assert.equal(plays[1].textContent, '▶ Play Scene Audio');
    assert.equal(lastAudio.paused, true);
    plays[1].onclick();
    plays[2].onclick();
    assert.equal(plays[1].textContent, '▶ Play Scene Audio', 'starting scene 3 stops scene 2');
    assert.deepEqual(played, [5, 5, 10]);
    plays[2].onclick();
    assert.equal(plays[2].textContent, '▶ Play Scene Audio', 'a second click stops it');
    findButton('Close').onclick();
    await tick();
  } finally {
    delete FakeElement.prototype.play;
    delete FakeElement.prototype.pause;
  }
});

const placeCards = () => [
  { id: 'loc_k', name: 'Home - Kitchen', description: 'k', story_setting_id: 'setting_home', image: {} },
  { id: 'loc_t', name: 'Train - Sleeper Car', description: 't', story_setting_id: 'setting_train', image: {} },
];
const spotSelects = () => document.body.all().filter((node) => node.tagName === 'SELECT'
  && node.options.some((option) => option.textContent === 'Home - Kitchen'));

test('a scene\'s spot is a list of the location cards and the pick is its mapping', async () => {
  const { state, builder } = setup();
  state.fluxReferenceBuilder.locations = placeCards();
  state.fluxReferenceBuilder.scene_map = { seg_2: 'loc_t' };
  builder.openStoryBuilder({ tab: 'scenes' });
  await tick();
  const selects = spotSelects();
  assert.equal(selects.length, 6, 'one list per scene');
  assert.deepEqual(selects[0].options.map((option) => option.textContent), ['Home - Kitchen', 'Train - Sleeper Car'], 'the cards are the choices');
  assert.equal(selects[0].value, 'loc_k', 'the planned spot Kitchen shows its card');
  assert.equal(selects[1].value, 'loc_t', 'the mapping wins over the planned spot text');
  assert.equal(selects[4].value, 'loc_t');
  selects[0].value = 'loc_t';
  await findButton('Save Scene Plan And Notes').onclick();
  assert.equal(state.fluxReferenceBuilder.scene_map.seg_1, 'loc_t', 'the pick maps the scene');
  assert.equal(state.fluxReferenceBuilder.scene_map.seg_2, 'loc_t', 'a card shown from the mapping stays mapped');
  assert.equal(state.fluxReferenceBuilder.scene_map.seg_3, 'loc_k', 'a card matched from the planned spot is mapped when saved');
  const plan = Object.fromEntries(state.builderStoryLayer.story_scene_plan.map((entry) => [entry.scene_id, entry.spot]));
  assert.deepEqual([plan.seg_1, plan.seg_2, plan.seg_3], ['Sleeper Car', 'Sleeper Car', 'Kitchen'], 'the plan keeps the spot name of the card');
  findButton('Close').onclick();
  await tick();
});

test('a spot with no location card is kept as written until a card is picked', async () => {
  const { state, builder } = setup();
  state.fluxReferenceBuilder.locations = placeCards();
  state.builderStoryLayer.story_scene_plan[0].spot = 'Rooftop';
  builder.openStoryBuilder({ tab: 'scenes' });
  await tick();
  const first = spotSelects()[0];
  assert.equal(first.options[0].textContent, 'Rooftop (no location card yet)');
  await findButton('Save Scene Plan And Notes').onclick();
  assert.equal(state.builderStoryLayer.story_scene_plan[0].spot, 'Rooftop');
  assert.equal(state.fluxReferenceBuilder.scene_map.seg_1, undefined, 'nothing was mapped for it');
  findButton('Close').onclick();
  await tick();
});

test('planning maps every scene to a location card even when the cards lost their story link', async () => {
  const { state, calls, builder } = setup();
  state.builderStoryLayer.story_scene_plan = [];
  state.fluxReferenceBuilder.locations = placeCards().map(({ story_setting_id, ...card }) => card);
  state.builderStoryLayer.story_user_locations = '';
  globalThis.fakeComfyApi.fetchApi = async (url, options) => {
    const body = JSON.parse(options.body);
    if (url.endsWith('/plan')) {
      const mine = { act_1: ['seg_1', 'seg_2', 'seg_3'], act_2: ['seg_4', 'seg_5', 'seg_6'] }[body.act_id] || [];
      return { ok: true, json: async () => ({ ok: true, story_layer: { story_scene_plan: mine.map((id) => ({
        scene_id: id, act_id: body.act_id, story_slice: 's', spot: body.act_id === 'act_1' ? 'Kitchen' : 'Sleeper Car',
        mood: 'm', performance_mode: 'singing', note_sources: [] })) } }) };
    }
    if (url.endsWith('/locations')) {
      calls.order.push(`map only: ${body.map_only}`);
      return { ok: true, json: async () => ({ ok: true, story_layer: {}, locations: [
        { name: 'Home - Kitchen', description: '', story_setting_id: 'setting_home', story_act_ids: ['act_1'], scene_ids: ['seg_1', 'seg_2', 'seg_3'] },
        { name: 'Train - Sleeper Car', description: '', story_setting_id: 'setting_train', story_act_ids: ['act_2'], scene_ids: ['seg_4', 'seg_5', 'seg_6'] },
      ] }) };
    }
    return { ok: true, json: async () => ({ ok: true, story_layer: {} }) };
  };
  try {
    builder.openStoryBuilder({ tab: 'scenes' });
    await tick();
    await findButton('Plan All Scenes').onclick();
    await tick();
    assert.deepEqual(calls.order, ['map only: true'], 'the mapping step ran');
    assert.deepEqual(state.fluxReferenceBuilder.scene_map,
      { seg_1: 'loc_k', seg_2: 'loc_k', seg_3: 'loc_k', seg_4: 'loc_t', seg_5: 'loc_t', seg_6: 'loc_t' });
  } finally {
    delete globalThis.fakeComfyApi.fetchApi;
  }
  findButton('Close').onclick();
  await tick();
});

test('leaving Places after Auto Map changed the mapping makes the plan spots follow it', async () => {
  const holder = {};
  // The hosted Reference Builder's Auto Map moves scene 1 to the train, and that is saved on leaving the tab.
  const { state, builder } = setup({
    openFluxReferenceBuilderModal: () => ({
      save: async () => { holder.state.fluxReferenceBuilder = { ...holder.state.fluxReferenceBuilder, scene_map: { ...holder.state.fluxReferenceBuilder.scene_map, seg_1: 'loc_t' } }; },
      close() {},
    }),
  });
  holder.state = state;
  state.fluxReferenceBuilder.locations = placeCards();
  state.fluxReferenceBuilder.scene_map = { seg_1: 'loc_k', seg_2: 'loc_k', seg_3: 'loc_k', seg_4: 'loc_t', seg_5: 'loc_t', seg_6: 'loc_t' };
  builder.openStoryBuilder({ tab: 'places' });
  await tick();
  builder.openStoryBuilder({ tab: 'scenes' });
  await tick();
  assert.equal(state.builderStoryLayer.story_scene_plan[0].spot, 'Sleeper Car');
  assert.equal(spotSelects()[0].value, 'loc_t');
  findButton('Close').onclick();
  await tick();
});

test('saving the scene plan diffs each mood: changed moods become manual and keep a lock', async () => {
  const { state, builder } = setup();
  const A = `main_${'a'.repeat(64)}`;
  const B = `main_${'b'.repeat(64)}`;
  const C = `main_${'c'.repeat(64)}`;
  const D = `main_${'d'.repeat(64)}`;
  const [one, two, three, four, five, six] = state.builderStoryLayer.story_scene_plan;
  // Unchanged accepted affect mood: source and analysis id stay.
  Object.assign(one, { mood: 'brittle restraint', mood_source: 'affect', affect_suggestion: 'brittle restraint', affect_analysis_id: A });
  // Changed mood with a pending suggestion: manual, and the suggestion's analysis id stays.
  Object.assign(two, { mood: 'calm', mood_source: 'story', affect_suggestion: 'cold resolve', affect_analysis_id: B });
  // Changed mood with no suggestion: manual, and the analysis id is cleared.
  Object.assign(three, { mood: 'calm', mood_source: 'affect', affect_suggestion: '', affect_analysis_id: C });
  // Cleared mood: no source, but the suggestion's analysis id stays while the suggestion exists.
  Object.assign(four, { mood: 'calm', mood_source: 'affect', affect_suggestion: 'tender', affect_analysis_id: D });
  // A locked manual mood is never treated as a new Story mood.
  Object.assign(five, { mood: 'ironic cheer', mood_source: 'manual', mood_locked: true });
  six.mood = '';
  builder.openStoryBuilder({ tab: 'scenes' });
  await tick();
  const moods = document.body.all().filter((node) => node.tagName === 'INPUT' && node.placeholder === 'Mood');
  assert.equal(moods.length, 6, 'one mood field per scene');
  moods[1].value = 'furious';
  moods[2].value = 'tender';
  moods[3].value = '';
  await findButton('Save Scene Plan And Notes').onclick();
  const plan = Object.fromEntries(state.builderStoryLayer.story_scene_plan.map((entry) => [entry.scene_id, entry]));
  assert.deepEqual([plan.seg_1.mood, plan.seg_1.mood_source, plan.seg_1.affect_analysis_id],
    ['brittle restraint', 'affect', A], 'an unchanged mood keeps its source and analysis id');
  assert.deepEqual([plan.seg_2.mood, plan.seg_2.mood_source, plan.seg_2.affect_analysis_id],
    ['furious', 'manual', B], 'a changed mood is the user\'s and keeps the suggestion\'s analysis id');
  assert.deepEqual([plan.seg_3.mood, plan.seg_3.mood_source, plan.seg_3.affect_analysis_id],
    ['tender', 'manual', ''], 'no suggestion leaves no analysis id behind');
  assert.deepEqual([plan.seg_4.mood, plan.seg_4.mood_source, plan.seg_4.affect_analysis_id],
    ['', '', D], 'clearing the mood clears its source; a pending suggestion keeps its analysis id');
  assert.deepEqual([plan.seg_5.mood, plan.seg_5.mood_source, plan.seg_5.mood_locked],
    ['ironic cheer', 'manual', true], 'a lock and its manual source survive a save');
  const normalized = normalizeBuilderStoryLayer(state.builderStoryLayer).story_scene_plan;
  assert.deepEqual([normalized[0].mood_source, normalized[0].mood_locked, normalized[0].affect_analysis_id],
    ['affect', false, A], 'normalizeBuilderStoryLayer keeps the mood metadata');
  findButton('Close').onclick();
  await tick();
});

test('the Scenes tab shows the vocal mode panel with the backend reason when the model is unavailable', async () => {
  const { builder } = setup({ projectFolder: () => 'C:/projects/song' });
  const urls = [];
  globalThis.fakeComfyApi.fetchApi = async (url) => {
    urls.push(String(url));
    if (String(url).includes('/audio_affect/vocal_mode')) {
      return {
        ok: true,
        json: async () => ({
          ok: true,
          enabled: false,
          available: false,
          reason: 'No vocal mode analysis exists yet.',
          provider: { id: 'smad', label: 'SMAD speech/singing', code: 'PROVIDER_UNAVAILABLE', available: false },
          provider_available: false,
          provider_reason: 'No pinned provider manifest was found.',
          analysis_id: '',
          source_fresh: false,
          scenes: [],
        }),
      };
    }
    return { ok: true, json: async () => ({ ok: true }) };
  };
  try {
    builder.openStoryBuilder({ tab: 'scenes' });
    await tick();
    await tick();
    assert.ok(urls.some((url) => url.includes('/audio_affect/vocal_mode?project_folder=')),
      'the panel asks the vocal mode route for this project');
    const text = document.body.textContent;
    assert.ok(text.includes('Vocal mode (measured singing vs. speaking)'), 'the panel is in the Scenes tab');
    assert.ok(text.includes('No pinned provider manifest was found.'), 'the exact reason is visible');
    assert.ok(!text.includes('This tab failed to open'));
    const analyze = findButton('Analyze vocal mode');
    assert.equal(analyze?.disabled, true, 'analysis is disabled without a model');
  } finally {
    delete globalThis.fakeComfyApi.fetchApi;
    findButton('Close').onclick();
    await tick();
  }
});

test('a manual performance picked in the Scenes tab survives normalization as the user\'s own', async () => {
  const { state, builder } = setup();
  builder.openStoryBuilder({ tab: 'scenes' });
  await tick();
  const row = state.builderStoryLayer.story_scene_plan[0];
  assert.equal(row.performance_mode_source, '', 'a story performance starts with no manual source');
  state.builderStoryLayer.story_scene_plan[0] = { ...row, performance_mode: 'speaking', performance_mode_source: 'manual' };
  const normalized = normalizeBuilderStoryLayer(state.builderStoryLayer).story_scene_plan[0];
  assert.deepEqual([normalized.performance_mode, normalized.performance_mode_source], ['speaking', 'manual']);
  findButton('Close').onclick();
  await tick();
});

test('a scene performance override saves even before a plan entry exists', async () => {
  const { state, calls, builder } = setup({ projectFolder: () => 'C:/projects/song' });
  // The timeline scene exists but the plan was never built for it: the panel must not report a save.
  state.builderStoryLayer.story_scene_plan = [];
  const posts = [];
  globalThis.fakeComfyApi.fetchApi = async (url, options) => {
    const target = String(url);
    if (target.includes('/audio_affect/vocal_mode')) {
      return {
        ok: true,
        json: async () => ({
          ok: true, enabled: true, available: true, provider_available: true, provider_reason: '',
          analysis_id: `speech_${'a'.repeat(64)}`, source_fresh: true, reanalyze_reason: '',
          scenes: [{
            scene_id: 'seg_1', basis: 'approved_cues', mode: 'sung', status: 'ok', reason: '',
            confidence: 0.9, coverage: 1, window_count: 4, cue_count: 1, performance_hint: 'singing',
            complete: true, partial: false, binding: 'verified', bound: true,
            cues: [{ cue_id: 'c1', text: 'hold on', start_us: 0, end_us: 4_000_000, mode: 'sung', status: 'ok' }],
          }],
        }),
      };
    }
    if (options?.body) posts.push(JSON.parse(options.body));
    return { ok: true, json: async () => ({ ok: true }) };
  };
  try {
    builder.openStoryBuilder({ tab: 'scenes' });
    await tick();
    await tick();
    const useButton = findButton('Save choice');
    assert.ok(useButton, 'the panel offers the action for the measured scene');
    useButton.onclick();
    await tick();
    await tick();
    assert.ok(calls.saves.includes('story builder vocal mode performance'));
    assert.equal(state.segments.find((segment) => segment.id === 'seg_1').vocal_mode_override, 'singing');
  } finally {
    delete globalThis.fakeComfyApi.fetchApi;
    findButton('Close').onclick();
    await tick();
  }
});


test('Step 7 edits a separate plan, saves a take, then reopens it without changing the scene prompt', async () => {
  const runs = [];
  const { builder, state } = setup({
    shotContext: () => "ctx", shotCues: () => [],
    runSceneShots: async (scene, plan, action, index) => {
      runs.push([scene.id, action, index]);
      const shot = plan.shots[index];
      shot.takes.push({ path: "example.mp4" });
      shot.selected = 0;
    },
  });
  state.projectVideoEngine = "minimax_h3";
  state.miniMaxH3Settings = { video_mode: "reference_to_video" };
  const scene = state.segments[0];
  const source = scene.minimax_h3_prompt = "detailed_description:\n[Shot 1] Start.\n[Shot 2] At 00:02.000, The camera cuts. Finish.";
  builder.openStoryBuilder({ tab: "prompts" });
  await tick();
  try {
    findButton("▸ Generate by shot").click();
    assert.equal(scene.shot_plan, undefined);
    const second = document.body.all().find(n => n.tagName === "BUTTON" && n.textContent.startsWith("Shot 2"));
    await second.onclick();
    const direction = document.body.all().find(n => n.tagName === "TEXTAREA" && n.value === "Finish.");
    direction.value = "Look up.";
    direction.oninput();
    await findButton("Render shot 2").onclick();
    assert.deepEqual(runs, [[scene.id, "one", 1]]);
    assert.equal(scene.shot_plan.shots[1].body, "Look up.");
    assert.equal(scene.shot_plan.shots[1].takes.length, 1);
    assert.equal(scene.minimax_h3_prompt, source);
    builder.openStoryBuilder({ tab: "prompts" });
    await tick();
    assert.ok(findButton("▸ Shots (2)"));
  } finally {
    findButton("Close").onclick();
    await tick();
  }
});

test('Step 7 navigates one scene at a time and saves visited drafts together', async () => {
  const { state, builder } = setup();
  builder.openStoryBuilder({ tab: 'prompts' });
  await tick();
  const pane = () => document.body.all().find(n => n.tagName === 'DETAILS' && n.textContent.includes('Batch tools'));
  assert.equal(pane().open, false);
  for (const title of ['Scene beats', 'Video prompts', 'Redo ticked scenes']) assert.ok(pane().textContent.includes(title));
  pane().open = true;
  pane().ontoggle();
  const beat = () => document.body.all().find(n => n.placeholder === 'No beat yet.');
  assert.equal(findButton('← Previous').disabled, true);
  beat().value = 'First draft';
  for (const handler of beat().listeners.input) handler();
  assert.match(beatSelector().options[0].textContent, /Edited/);
  findButton('Next →').click();
  assert.equal(beatSelector().value, 'seg_2');
  const confirm = window.confirm;
  try {
    window.confirm = () => false;
    await findButton('Close').onclick();
    assert.equal(beatSelector().value, 'seg_2');
  } finally { window.confirm = confirm; }
  beat().value = 'Second draft';
  selectBeat('seg_6');
  assert.equal(findButton('Next →').disabled, true);
  selectBeat('seg_1');
  assert.equal(beat().value, 'First draft');
  await findButton('Save Beats And Prompts').onclick();
  await tick();
  assert.equal(state.segments[1].story_beat, 'Second draft');
  assert.equal(pane().open, true);
  findButton('Close').click();
  await tick();
});

test('Step 7 offers masked continuation after the first shot and persists its context', async () => {
  const { builder, state } = setup({shotContext: () => 'settings', shotCues: () => [], runSceneShots: async () => {}});
  state.projectVideoEngine = 'minimax_h3';
  const scene = state.segments[0];
  scene.minimax_h3_prompt = 'detailed_description:\n[Shot 1] Start.\n[Shot 2] At 00:02.000, The camera cuts. Finish.';
  builder.openStoryBuilder({tab:'prompts'});
  await tick();
  const transition = () => document.body.all().find(n => n['aria-label'] === 'Transition from Shot 1');
  try {
    findButton('▸ Generate by shot').click();
    assert.equal(transition(),undefined);
    await document.body.all().find(n => n.tagName === 'BUTTON' && n.textContent.startsWith('Shot 2')).onclick();
    assert.equal(transition().value,'cut');
    transition().value = 'masked';
    transition().onchange();
    const length = () => document.body.all().find(n => n['aria-label'] === 'Context frames');
    assert.equal(length().value,'39');
    assert.equal(findButton('Render shot 2').disabled,true);
    assert.equal(findButton('Render missing or changed (2)').disabled,false);
    length().value = '90';
    length().onchange();
    assert.match(document.body.textContent,/too short/);
    length().value = '39';
    length().onchange();
    await findButton('Save shots').onclick();
    assert.equal(scene.shot_plan.shots[1].contextFrames,39);
    transition().value = 'cut';
    transition().onchange();
    assert.equal(findButton('Render shot 2').disabled,false);
    await findButton('Save shots').onclick();
    assert.equal(scene.shot_plan.shots[1].contextFrames,0);
  } finally {
    findButton('Close').onclick();
    await tick();
  }
});

test("Build Locations plans only new cards and retains their prompts on a second build", async () => {
  const {state, builder} = setup();
  state.projectVideoEngine = "minimax_h3";
  let count = 0;
  globalThis.fakeComfyApi.fetchApi = async (url, options) => {
    if (url.endsWith("/asset")) {
      count++;
      const body = JSON.parse(options.body);
      assert.equal(body.asset.name, "Kitchen");
      return {ok:true, json:async () => ({ok:true, plan:{overview:"Warm pine",details:{
        north:"Sink",south:"Door",east:"Stove",west:"Tiles",centre:"Table",floor:"Pine",overhead:"Beams"}},
        views:{establishing:"Look north",reverse:"Look south",side:"Look east",detail:"Sink enamel"}})};
    }
    return {ok:true, json:async () => ({ok:true, story_layer:{}, locations:[{name:"Kitchen", description:"Pine kitchen.",scene_ids:["seg_1"]}]})};
  };
  try {
    builder.openStoryBuilder({tab:"places"});
    await tick();
    for (let i=0;i<2;i++) {
      await findButton("Build Locations From Story").onclick();
      await tick();
    }
    assert.equal(count,1);
    const kitchen = state.fluxReferenceBuilder.locations[0];
    assert.equal(kitchen.asset_plan.details.south,"Door");
    assert.equal(kitchen.sheet_views[1].direction,"Look south");
    assert.equal(kitchen.description,"Pine kitchen.");
    assert.equal(state.fluxReferenceBuilder.scene_map.seg_1,kitchen.id);
  } finally { delete globalThis.fakeComfyApi.fetchApi; }
});

test('story development stages edits, persists a draft, then applies the approved book and builds from it', async () => {
  const { builder, state } = setup({ projectFolder: () => '/project' });
  state.projectVideoEngine = 'minimax_h3';
  state.lyricMapper = { source_text: '1\n00:00:00,000 --> 00:00:01,000\nHello' };
  const old = structuredClone(state.builderStoryLayer);
  const requests = [];
  const reply = 'Scene direction. '.repeat(800) + 'End of scene 32.';
  const story = 'Chapter 1: Arrival\nSetting: Pier\n\nMara waits for Tim.';
  globalThis.fakeComfyApi.fetchApi = async (url, options) => {
    const body = JSON.parse(options.body);
    requests.push({ url, body });
    if (url.endsWith('/asset')) {
      const character = body.asset.kind === 'character';
      const details = character ? ['face','hair','build','wardrobe','distinguishing_marks']
        : ['north','south','east','west','centre','floor','overhead'];
      const views = character ? ['portrait','angle','profile','full','rear'] : ['establishing','reverse','side','detail'];
      const fill = keys => Object.fromEntries(keys.map(k => [k, k + ' direction']));
      return { ok: true, json: async () => ({ ok: true, plan: { overview: 'Overview', details: fill(details) }, views: fill(views) }) };
    }
    const data = url.endsWith('/locations') ? { locations: [{ name: 'Pier', description: 'Pine' }] }
      : { reply, story, changes: { premise: 'Departure', cast: 'Mara: brave\nTim: nervous', camera: 'Slow' } };
    return { ok: true, json: async () => ({ ok: true, ...data }) };
  };
  try {
    builder.openStoryDevelopment();
    await findButton('Draft / revise').onclick();
    assert.match(requests[0].body.lyrics, /Hello/);
    assert.equal(requests[0].body.mode, 'draft');
    assert.deepEqual(state.builderStoryLayer, old);
    assert.equal(state.storyDevelopment.story, story);
    assert.equal(state.storyDevelopment.messages.at(-1).text, reply);
    await findButton('Save & close').onclick();
    builder.openStoryDevelopment();
    assert.ok(document.body.textContent.includes(reply));
    findButton('Finalise').onclick();
    await findButton('Approve & apply story').onclick();
    assert.equal(state.builderStoryLayer.overall_story_idea, 'Departure');
    assert.equal(state.builderStoryboardDefaults.camera_guidance, 'Slow');
    assert.deepEqual(state.builderStoryLayer.story_scene_plan, normalizeBuilderStoryLayer(old).story_scene_plan);
    assert.deepEqual(requests[1].body.story_layer.story_scene_plan, []);
    assert.equal(state.fluxReferenceBuilder.locations[0].name, 'Pier');
    assert.equal(state.fluxReferenceBuilder.subjects.length, 2);
    assert.equal(state.fluxReferenceBuilder.subjects[0].image.path, 'C:/m.png');
    assert.equal(state.builderStoryLayer.story_main_cast_id, 'mara');
    assert.deepEqual(requests.slice(2).map(r => r.body.asset.name), ['Tim', 'Pier']);
    assert.equal(state.fluxReferenceBuilder.subjects[1].sheet_views.length, 5);
    assert.equal(state.fluxReferenceBuilder.locations[0].sheet_views.length, 4);
    await findButton('Save & close').onclick();
  } finally { delete globalThis.fakeComfyApi.fetchApi; }
});

test('Story Development requests actual word evidence and applies proposals only after explicit selection', async () => {
  const { builder, state } = setup({
    projectFolder: () => '/project', shotCues: () => [{ type: 'vocal', text: 'line 1', start: 1, end: 2 }],
    shotImages: () => [{ label: 'Mara', kind: 'subject', source_id: 'mara' }],
  });
  state.projectVideoEngine = 'minimax_h3';
  const scene = state.segments[0];
  scene.performance_mode = 'speaking';
  scene.minimax_h3_prompt = 'Original prompt';
  let tool = 'get_word_alignment', evidence, direction;
  const answer = () => document.body.all().find(e => e.placeholder?.startsWith('Describe your idea'));
  const send = async text => {
    answer().value = text;
    await findButton('Send').onclick();
  };
  globalThis.fakeComfyApi.fetchApi = async (url, opts) => {
    const body = JSON.parse(opts.body);
    let result;
    if (url.endsWith('/planner/state')) {
      result = { snapshot_ready: true, source_snapshot_hash: 'current', source: { cues: [
        { text: 'line 1', start_us: 1000000, end_us: 2000000,
          words: [{ text: 'line', start_us: 1000000, end_us: 1550000 }, { text: '1', start_us: 1600000, end_us: 2000000 }] },
      ] } };
    } else if (body.mode === 'shots') {
      direction = body.direction;
      result = { shots: [{ start: 0, body: 'Mara pauses.' }, { start: 72, body: 'The train departs.' }] };
    } else if (body.tool_result) {
      evidence = body.tool_result;
      result = { reply: 'Measured.' };
    } else result = { tool, first: 1, last: 1, reply: 'I will check.' };
    return { ok: true, json: async () => ({ ok: true, ...result }) };
  };
  try {
    builder.openStoryDevelopment();
    await send('When is line 1?');
    assert.deepEqual(evidence.scenes[0].absolute_words, [['line', 1, 1.55], ['1', 1.6, 2]]);
    tool = 'create_shot_plan';
    await send('Plan the departure.');
    assert.equal(direction, 'Plan the departure.');
    assert.equal(scene.shot_plan, undefined);
    assert.equal(state.storyDevelopment.proposals[0].plan.shots.length, 2);
    assert.equal(findButton('Apply selected plans').disabled, true);
    await findButton('Save & close').onclick();
    builder.openStoryDevelopment();
    findButton('Proposed changes (1)').onclick();
    findButton('Select new plans').onclick();
    scene.end = 4;
    await findButton('Apply selected plans').onclick();
    assert.equal(scene.shot_plan, undefined);
    scene.end = 5;
    await findButton('Apply selected plans').onclick();
    assert.match(scene.shot_plan.shots[0].body, /<Subject 1> says <d>\[English\] line 1\.<\/d>/);
    assert.equal(scene.minimax_h3_prompt, 'Original prompt');
    assert.equal(state.storyDevelopment.proposals.length, 0);
    await findButton('Save & close').onclick();
  } finally { delete globalThis.fakeComfyApi.fetchApi; }
});

test('proposals detect words split by cuts, reject stale approval and roll back on save failure', async () => {
  const { createStoryTools, sceneWords } = await import('../web/music_video_builder/story_tools.mjs');
  const scene = { id: 'a', start: 4, end: 9, lyric_text: 'Hold', performance_mode: 'singing' };
  const data = { snapshot_ready: true, source_snapshot_hash: 'yes', source: { cues: [
    { text: 'Hold', start_us: 5000000, end_us: 6500000, words: [{ text: 'Hold', start_us: 5000000, end_us: 6500000 }] },
  ] } };
  assert.match(sceneWords({ ...scene, scene_plan: { source_snapshot_hash: 'no' } }, data).reason, /changed/);
  const tools = createStoryTools({ segments: () => [scene], layer: () => ({}), refs: () => ({}), mini: () => true,
    guard() {}, pushHistory() {}, render() {}, getSnapshot: async () => data,
    shotCues: () => [{ type: 'vocal', text: 'Hold', start: 1, end: 2 }],
    save: async () => { throw Error('Disk full'); } });
  const plan = start => tools.propose(tools.scope(1,1)[0], data, async () => ({ shots: [
    { start: 0, body: 'Hold.' }, { start, body: 'Release.' },
  ] }));
  const bad = await plan(50);
  assert.match(bad.errors.join(' '), /splits/);
  await assert.rejects(tools.apply([bad], {}), /Review/);
  await assert.rejects(tools.apply([await plan(72)], {}), /Disk full/);
  assert.equal(scene.shot_plan, undefined);
});

test('Story Development builds a replacement from whole approved cues and waits for review', async () => {
  let committed, planning, storyPrompt;
  const { state, builder } = setup({
    projectFolder: () => '/project',
    applyScenePlan: async opts => { committed = opts; },
    persistTimingStemSettings: async settings => { state.timingStemSettings = settings; return { ok: true }; },
  });
  state.timingStemSettings = { sceneLengthSettings: { targetSeconds: 8, varianceSeconds: 2 } };
  const original = structuredClone(state.segments);
  globalThis.fakeComfyApi.fetchApi = async (url, opts) => {
    const body = JSON.parse(opts.body);
    let result;
    if (url.endsWith('/planner/state')) result = {
      snapshot_ready: true, source_snapshot_hash: 'srt',
      source: { audio: { duration_us: 12000000 }, cues: [{ text: 'Approved line', start_us: 0, end_us: 10919000 }] },
      settings: { hard_max_us: (8 + state.timingStemSettings.sceneLengthSettings.varianceSeconds) * 1e6, target_us: 8000000 },
    };
    else if (url.endsWith('/plan')) {
      planning = body;
      result = { plan: { plan_id: 'new', hashes: { source_snapshot_hash: 'srt', plan_hash: 'abc' },
        compiled: { scenes: [{ ordinal: 1, start_us: 0, end_us: 12000000, lyric_text: 'Approved line',
          source_fragments: [{ kind: 'whole' }] }] } } };
    } else if (url.endsWith('/apply_preview')) result = { plan_hash: 'abc', replacement: { summary: 'Replace 6 scenes' } };
    else { storyPrompt = body; result = { tool: 'create_scene_plan', first: 0, last: 0 }; }
    return { ok: true, json: async () => ({ ok: true, ...result }) };
  };
  try {
    builder.openStoryDevelopment();
    const answer = document.body.all().find(e => e.placeholder?.startsWith('Describe your idea'));
    answer.value = 'Replan my scenes from the SRT';
    await findButton('Send').onclick();
    assert.match(storyPrompt.approved_srt, /10.919 Approved line/);
    assert.ok(findButton('Propose new timeline'));
    const max = document.body.all().find(e => e.tagName === 'SELECT' && Number(e.value) === 362);
    max.value = '243';
    await max.onchange();
    assert.equal(state.storyDevelopment.shotMaxFrames, 243);
    assert.match(document.body.textContent, /needs 277 frames/);
    assert.equal(state.timingStemSettings.sceneLengthSettings.varianceSeconds, 2);
    await findButton('Propose new timeline').onclick();
    assert.equal(planning.whole_cues, true);
    assert.equal(planning.narrative_scenes, true);
    assert.equal(planning.use_beats, true);
    assert.equal(findButton('Replace timeline').disabled, true);
    assert.deepEqual(state.segments, original);
    assert.equal(committed, undefined);
    const checkbox = document.body.all().find(e => e.tagName === 'LABEL' && e.textContent.includes('Replace the timeline')).children[0];
    checkbox.checked = true;
    checkbox.onchange();
    await findButton('Replace timeline').onclick();
    assert.equal(committed.plan.plan_id, 'new');
    assert.equal(committed.storyReplacement.development.timelineProposal, undefined);
    await findButton('Save & close').onclick();
  } finally { delete globalThis.fakeComfyApi.fetchApi; }
});
