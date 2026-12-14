const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

async function main() {
  let enabled = false;
  let failed = false;
  let didRepair = true;
  const posts = [];
  const context = {
    Promise, setTimeout: (fn) => fn(),
    getJson: async (url) => url.includes('/config') ? {enabled} :
      failed ? {state:'failed', message:'GPU out of memory'} : {state:'complete', did_repair:didRepair, source_video_path:'/project/pre-taomate.mp4', warnings:[]},
    postJson: async (url, payload) => {
      posts.push([url, payload]);
      return url.endsWith('/start') ? {state:'queued', job_id:'job'} : {output_video_path:'/project/result.mp4'};
    },
  };
  let code = fs.readFileSync(path.join(__dirname, '../web/music_video_builder/motion_recovery.mjs'), 'utf8');
  code = code.replace(/^import .*;\n/gm, '').replace(/export (async function|function) /g, '$1 ');
  vm.runInNewContext(code + '\nthis.run = runMotionRecovery;', context);
  const segment = {id:'scene'};
  assert.equal(await context.run('/project', segment, '/project/source.mp4'), null);
  assert.equal(posts.length, 0);
  segment.motion_recovery_enabled = true;
  const recovered = await context.run('/project', segment, '/project/source.mp4');
  assert.equal(recovered.videoPath, '/project/result.mp4');
  assert.equal(recovered.sourcePath, '/project/pre-taomate.mp4');
  assert.equal(posts[0][1].scene_id, 'scene');
  didRepair = false;
  assert.equal((await context.run('/project', segment, '/project/source.mp4')).didRepair, false);
  failed = true;
  await assert.rejects(context.run('/project', segment, '/project/source.mp4'), /GPU out of memory/);
  segment.motion_recovery_enabled = false; enabled = true;
  assert.equal(await context.run('/project', segment, '/project/source.mp4'), null);
  console.log('Motion Recovery client tests passed');
}
main().catch((error) => { console.error(error); process.exitCode = 1; });
