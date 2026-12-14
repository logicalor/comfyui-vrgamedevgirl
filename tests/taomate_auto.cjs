const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');

async function main() {
  let enabled = true;
  let coverage = [];
  let posts = [];
  const context = {
    Promise,
    setTimeout: (fn) => fn(),
    getJson: async (url) => url.includes('auto_config') ? {enabled} : {state:'complete', uncovered_vocals:coverage, warnings:[]},
    postJson: async (url, data) => {
      posts.push([url, data]);
      return url.endsWith('/start') ? {job_id:'test', state:'queued'} : {source_video_path:'/project/source.mp4', output_video_path:'/project/candidate.mp4'};
    },
  };
  let code = fs.readFileSync(path.join(__dirname, '../web/music_video_builder/taomate_auto.mjs'), 'utf8');
  code = code.replace(/^import .*;\n/gm, '').replace('export async function ', 'async function ');
  vm.runInNewContext(code + '\nthis.run = autoTaoMateCandidate;', context);
  const segment = {lyric_text:'hello', lyric_cue_map:[{type:'vocal', start:1, end:2}]};
  const result = await context.run('/project', segment, '/project/source.mp4');
  assert.equal(result.videoPath, '/project/candidate.mp4');
  assert.equal(posts[0][1].has_lyrics, true);
  coverage = [{missing_frames:[42]}];
  const partial = await context.run('/project', segment, '/project/source.mp4');
  assert.equal(partial.videoPath, '/project/candidate.mp4');
  assert.match(partial.warnings[0], /untreated/);
  posts = [];
  enabled = false;
  assert.equal(await context.run('/project', segment, '/project/source.mp4'), null);
  assert.equal(posts.length, 0);
  segment.taomate_enabled = true;
  assert.equal((await context.run('/project', segment, '/project/source.mp4')).videoPath, '/project/candidate.mp4');
  enabled = true;
  segment.taomate_enabled = false;
  assert.equal(await context.run('/project', segment, '/project/source.mp4'), null);
  console.log('TaoMate auto candidate tests passed');
}

main().catch((error) => { console.error(error); process.exitCode = 1; });
