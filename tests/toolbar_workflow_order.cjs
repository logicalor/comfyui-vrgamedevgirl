const assert = require('node:assert/strict');
const vm = require('node:vm');
const { test } = require('node:test');
const { functionSource, readBuilderModule } = require('./builder_source.cjs');

function fixture() {
  const names = [
    'wizardButton', 'autoBuildButton', 'storyboardBuilderButton', 'fluxReferenceBuilderButton',
    'refModsStudioButton', 'refPackStudioButton', 'refModsViewerButton', 'lyricMapperButton', 'gemmaRunnerButton', 'promptOptionsButton',
    'thumbnailButton',
  ];
  // Line Mapping is Singing-only; Timing Stems is also available in Story Mode.
  const singingNames = [
    'wizardButton', 'autoBuildButton', 'fluxReferenceBuilderButton', 'lyricMapperButton', 'timingStemsButton',
    'storyboardBuilderButton', 'refModsStudioButton', 'refPackStudioButton', 'refModsViewerButton', 'gemmaRunnerButton',
    'promptOptionsButton', 'thumbnailButton',
  ];
  const importActions = {
    children: [],
    append(...buttons) {
      for (const button of buttons) {
        this.children = this.children.filter(child => child !== button);
        button.parentElement = this;
        this.children.push(button);
      }
    },
  };
  const state = { videoType: 'singing' };
  const c = vm.createContext({ importActions, state, videoTypeSelect: {} });
  for (const name of new Set([...names, ...singingNames])) {
    const button = { name, parentElement: null, onclick: () => name };
    button.remove = () => {
      if (!button.parentElement) return;
      button.parentElement.children = button.parentElement.children.filter(child => child !== button);
      button.parentElement = null;
    };
    c[name] = button;
  }
  for (const name of ['normalizeVideoType', 'normalizeProjectVideoType']) {
    vm.runInContext(functionSource(readBuilderModule('controls.mjs'), name), c);
  }
  vm.runInContext(functionSource(readBuilderModule('toolbar.mjs'), 'syncWorkflowActionOrder'), c);
  vm.runInContext(readBuilderModule('notification_sounds.mjs'), c);
  c.sync = c.createNotificationSounds({ state, videoTypeSelect: c.videoTypeSelect,
    syncWorkflowActionOrder: c.syncWorkflowActionOrder }).syncVideoTypeControl;
  return { c, state, names, singingNames, order: () => importActions.children.map(button => button.name) };
}

test('Singing workflow starts with Wizard, Auto Build, Ref Builder, Line Mapping, Timing Stems, Story Builder', () => {
  const { c, singingNames, order } = fixture();
  c.sync();
  assert.deepEqual(order(), singingNames);
});

for (const videoType of ['speaking', 'no_lip_sync']) {
  test(`${videoType} keeps its original toolbar order when switching from Singing and back`, () => {
    const { c, state, names, order } = fixture();
    c.sync();
    state.videoType = videoType;
    c.sync();
    assert.deepEqual(order(), names);
    assert.equal(c.videoTypeSelect.value, videoType);
    state.videoType = 'singing';
    c.sync();
    assert.equal(order()[2], 'fluxReferenceBuilderButton');
    assert.equal(order()[3], 'lyricMapperButton');
    assert.equal(order()[4], 'timingStemsButton');
    assert.equal(order()[5], 'storyboardBuilderButton');
  });
}

test('Story Mode includes Timing Stems after Line Mapping', () => {
  const { c, state, order } = fixture();
  state.videoType = 'story';
  c.sync();
  assert.equal(order()[8], 'timingStemsButton');
  state.videoType = 'story_mode';
  c.sync();
  assert.equal(order()[8], 'timingStemsButton');
});

test('loading a project or configuring Wizard updates the order using the existing video-type sync', () => {
  const { c, state, names, singingNames, order } = fixture();
  for (const videoType of ['story_mode', 'speaking', 'singing', 'no_lip_sync', 'singing']) {
    state.videoType = videoType;
    c.sync();
    c.sync();
    const expected = videoType === 'singing' ? singingNames
      : videoType === 'story_mode' ? [...names.slice(0, 8), 'timingStemsButton', ...names.slice(8)] : names;
    assert.deepEqual(order(), expected);
    for (const name of expected) {
      const button = c.importActions.children.find(item => item.name === name);
      assert.equal(button, c[name]);
      assert.equal(button.onclick(), name);
    }
    assert.equal(c.videoTypeSelect.value, videoType === 'story_mode' ? 'story' : videoType);
  }
});
