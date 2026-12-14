const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

class Element {
  constructor(tag) { this.tag = tag; this.style = {}; this.children = []; this.isConnected = true; this.parentElement = null; }
  append(...items) { for (const item of items) { item.parentElement = this; this.children.push(item); } }
  insertAdjacentElement(_, item) { this.inserted = item; item.parentElement = this.parentElement; }
  setAttribute() {}
  removeAttribute(name) { delete this[name]; }
  pause() {}
}

async function main() {
  const source = {segmentId: 'scene-1', videoPath: '/project/source.mp4', projectFolder: '/project'};
  const responses = [];
  const context = {
    document: {createElement: (tag) => new Element(tag), createTextNode: (text) => Object.assign(new Element('#text'), {textContent: text})},
    api: {apiURL: (url) => url},
    postJson: async (url, payload) => {
      responses.push([url, payload]);
      if (url.endsWith('/start')) return {job_id: 'job-1', state: 'queued'};
      return {source_video_path: source.videoPath, output_video_path: '/project/candidate.mp4'};
    },
    getJson: async (url) => url.includes('auto_config') ? {enabled: true} : ({job_id: 'job-1', state: 'complete', message: 'Ready', warnings: ['A shot was skipped']}),
    setTimeout: (callback) => callback(),
    Promise,
  };
  let script = fs.readFileSync(path.join(__dirname, '../web/music_video_builder/taomate_tool.mjs'), 'utf8');
  script = script.replace(/^import .*;\n/gm, '').replace('export function createTaoMateTool', 'function createTaoMateTool');
  vm.runInNewContext(script + '\nthis.createTaoMateTool = createTaoMateTool;', context);
  let applied = 0, sceneOverride;
  const tool = context.createTaoMateTool({getContext: () => source, setSceneOverride: async (value) => { sceneOverride = value; }, applyExisting: async () => { applied++; return {warnings: []}; }});
  const row = new Element('div');
  row.append(tool.button);
  tool.button.onclick();
  const panel = row.inserted;
  const [heading, description, globalLabel, sceneLabel, apply, status, close] = panel.children;
  assert.equal(heading.textContent, 'TaoMate face & lip sync');
  assert.match(description.textContent, /post-processes/);
  await apply.onclick();
  assert.equal(applied, 1);
  assert.match(status.textContent, /finalized result/);
  const sceneSetting = sceneLabel.children[0];
  sceneSetting.value = 'off';
  await sceneSetting.onchange();
  assert.equal(sceneOverride, false);
  close.onclick();
  assert.equal(panel.style.display, 'none');
  tool.button.onclick();
  assert.equal(panel.style.display, 'flex');
  console.log('TaoMate UI state tests passed');
}

main().catch((error) => { console.error(error); process.exitCode = 1; });
