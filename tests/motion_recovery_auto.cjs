const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');

async function main() {
  const code = fs.readFileSync(path.join(__dirname, '../web/music_video_builder/video_render.mjs'), 'utf8');
  const start = code.indexOf('  async function applyAutomaticTaoMate(');
  const end = code.indexOf('\n  async function renderSceneVideoWithProgress', start);
  assert.ok(start >= 0 && end > start);
  const calls = [];
  const context = {
    JSON, Boolean, String,
    projectInput:{value:'/project'}, state:{projectVideoEngine:'minimax_h3'},
    normalizeProjectVideoEngine: (v) => v,
    selectedSegmentVideoPath: (s) => s.video_path,
    activateSegmentVideoPath: (s, path) => { s.video_path = path; calls.push(['select', path]); },
    getJson: async () => ({enabled:true}),
    autoSaveSessionQuiet: async () => true,
    runMotionRecovery: async (_p, _s, path) => { calls.push(['motion', path]); return {didRepair:true, videoPath:'/project/motion.mp4',warnings:[]}; },
    autoTaoMateCandidate: async (_p, _s, path) => { calls.push(['tao', path]); return {videoPath:'/project/tao.mp4',warnings:[],uncoveredVocals:[]}; },
    toast: () => {},
  };
  vm.runInNewContext(code.slice(start, end) + '\nthis.apply = applyAutomaticTaoMate;', context);
  const scene = {id:'s', start:0, end:5, video_path:'/project/original.mp4'};
  await context.apply(scene, null);
  assert.equal(scene.video_path, '/project/tao.mp4');
  assert.deepEqual(calls.filter((c) => c[0] === 'motion' || c[0] === 'tao'), [
    ['motion','/project/original.mp4'], ['tao','/project/motion.mp4'],
  ]);
  calls.length = 0;
  scene.video_path = '/project/taomate_candidates/taomate-old.mp4';
  await context.apply(scene, null);
  assert.deepEqual(calls.filter((c) => c[0] === 'motion' || c[0] === 'tao'), [
    ['motion','/project/taomate_candidates/taomate-old.mp4'], ['tao','/project/motion.mp4'],
  ]);
  calls.length = 0;
  await context.apply(scene, null, {renderPhase:'draft'});
  assert.equal(calls.length, 0);
  scene.video_path='/project/original2.mp4'; scene.motion_recovery_enabled=false;
  await context.apply(scene, null);
  assert.equal(calls.filter((c) => c[0] === 'motion').length, 0);
  console.log('Automatic render stage ordering tests passed');
}
main().catch((error) => { console.error(error); process.exitCode = 1; });
