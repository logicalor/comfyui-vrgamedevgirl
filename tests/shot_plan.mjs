import assert from "node:assert/strict";
import test from "node:test";
import { createShotPlan, currentTake, shotInput, shotRanges, shotSegment, shotStates, takeMatches } from "../web/music_video_builder/shot_plan.mjs";
import { runShotJob, shotHuntSignature } from "../web/music_video_builder/shot_render.mjs";

const scene = { id: "s", start: 0, end: 9.636, video_path: "original.mp4" };
const source = `detailed_description:
An empty corridor.
[Shot 1] Wide view.
[Shot 2] At 00:01.927, The camera cuts. Continuing directly from the previous shot's final moment, Count.
[Shot 3] At 00:03.620, The camera cuts. She speaks at 00:03.774, <d>[English] At the beginning.</d>
[Shot 4] At 00:05.782, The camera cuts. Overhead.
[Shot 5] At 00:07.709, The camera cuts. She says <d>[English] There was a number.</d> in sync with <Audio 1> during 8.161s–8.981s.
overall_soundscape:
Room tone.`;
const cues = [{ type: "vocal", start: 3.774, end: 4.838, text: "At the beginning" },
  { type: "vocal", start: 8.161, end: 9.448, text: "There was a number." }];
const make = () => createShotPlan(scene, source);

test("import retains shared sections, scopes cues and re-times both H3 speech formats", () => {
  const plan = make();
  assert.deepEqual(plan.shots.map(s => s.start), [0,46,87,139,185]);
  assert.equal(plan.shots[1].body, "Count.");
  plan.shots[4].start = 179;
  const last = shotInput(scene, plan, 4, cues);
  assert.match(last.prompt, /corridor\.\n\n\[Shot 1\]/);
  assert.match(last.prompt, /00:00.703/);
  assert.match(last.prompt, /Room tone\.$/);
  assert.doesNotMatch(last.prompt, /beginning|8.981|camera cuts/);
  assert.equal(last.to - last.from, 52);
  assert.match(shotInput(scene, plan, 2, cues).prompt, /00:00.149/);
  plan.shots[2].start = 85;
  const third = shotInput(scene, plan, 2, cues);
  assert.match(third.prompt, /00:00.232/);
  assert.equal(shotSegment(scene, third).lyric_cue_map.length, 1);
  assert.deepEqual(shotInput(scene, plan, 1, cues).cues, []);
  assert.equal(plan.source, source);
});

test("timeline rounding remains contiguous at fractional scene edges", () => {
  const shifted = { ...scene, start: 2.026, end: 11.662 };
  const ranges = shotRanges(shifted, createShotPlan(shifted, source));
  assert.equal(ranges[0].start, shifted.start);
  assert.equal(ranges.at(-1).end, shifted.end);
  for (const [i, r] of ranges.entries()) {
    if (i) assert.equal(ranges[i-1].end, r.start);
    assert.equal(Math.round(r.end * 24) - Math.round(r.start * 24), r.to - r.from);
  }
});

test("rejects ambiguous cuts, overlaps, and partial lines", () => {
  assert.throws(() => createShotPlan(scene, source.replace("At 00:01.927,", "")), /cut time/);
  assert.throws(() => createShotPlan(scene, source.replace("00:01.927", "00:06.500")), /cut order/);
  const plan = make();
  plan.shots[2].start = 94;
  assert.throws(() => shotInput(scene, plan, 1, cues), /vocal phrase/);
  assert.throws(() => shotInput(scene, plan, 2, cues), /vocal phrase/);
});

function fixture() {
  const calls = [], posts = [], snapshots = [];
  const job = { scene, cues, plan: make(), project: "/project", source: { generation:"stem", playback:"song", start: 2 },
    context:"settings1", progress: { set() {} }, check() {}, validate() {},
    save: async () => snapshots.push(structuredClone(job.plan)),
    post: async (route, data) => { posts.push({route, data}); return { final_video_path:"assembly.mp4", shot_latent_ready:true }; },
    renderOne: async (segment, options) => { calls.push({segment, options}); return { path: "v" + calls.length }; },
  };
  return { calls, posts, snapshots, job };
}

test("individual retry keeps old take, batch resumes, assembly uses selected takes and original soundtrack", async () => {
  const { calls, posts, snapshots, job } = fixture();
  job.plan.shots[2].seed = "1";
  await runShotJob({...job, action: "one", index: 2});
  assert.equal(calls[0].options.sourceStartSeconds, 2 + 87/24);
  assert.equal(calls[0].options.seed, 1);
  assert.ok(calls[0].options.shotFolder.startsWith("/project/shot_takes/"));
  assert.equal(calls[0].options.audioPath, "stem");
  assert.equal(scene.video_path, "original.mp4");
  job.plan = JSON.parse(JSON.stringify(snapshots[0]));
  await runShotJob({...job, action:"missing"});
  assert.deepEqual(calls.map(c => c.options.shotNumber), [3,1,2,4,5]);
  await runShotJob({...job, action:"one",index:2});
  const shot = job.plan.shots[2];
  assert.equal(shot.takes.length, 2);
  assert.notEqual(calls[0].options.shotFolder, calls.at(-1).options.shotFolder);
  shot.selected = 0;
  await runShotJob({...job, action:"assemble"});
  assert.deepEqual(posts.at(-1).data.scene_paths, ["v2","v3","v1","v4","v5"]);
  assert.equal(posts.at(-1).data.audio_path, "song");
  assert.equal(posts.at(-1).data.audio_start, 2);
  assert.equal(posts.at(-1).data.scene_timing_items.at(-1).end, 231/24);
  assert.equal(job.plan.assembly.path, "assembly.mp4");
  assert.equal(job.plan.assembly.latentReady, true);
  shot.start--;
  const dirty = job.plan.shots.map((s,i) => !takeMatches(currentTake(s), shotInput(scene, job.plan, i, cues), job.context));
  assert.deepEqual(dirty, [false,true,true,false,false]);
  await assert.rejects(runShotJob({...job,action:"assemble"}), /shot 2/);
  await runShotJob({...job,action:"missing"});
  assert.deepEqual(calls.slice(-2).map(c => c.options.shotNumber), [2,3]);
});

test("preflight before queueing and preserve completed shots on failure", async () => {
  const { calls, snapshots, job } = fixture();
  await assert.rejects(runShotJob({...job, action:"missing",validate(s) { if (s.start>2) throw Error("invalid"); }}), /invalid/);
  assert.equal(calls.length,0);
  await assert.rejects(runShotJob({...job,action:"missing",renderOne(s,o) {
    if (o.shotNumber===2) throw Error("stopped");
    return job.renderOne(s,o);
  }}),/stopped/);
  assert.equal(snapshots.length,1);
  assert.equal(currentTake(snapshots[0].shots[0]).path, "v1");
  job.plan.id = "../bad";
  await assert.rejects(runShotJob({...job,action:"missing"}), /ID/);
});

test("shot seed hunts use the exact local inputs and never replace full takes", async () => {
  const { job, calls, snapshots } = fixture();
  await runShotJob({...job, action:"one", index:2});
  const shot = job.plan.shots[2];
  const original = structuredClone(shot);
  await runShotJob({...job, action:"hunt", index:2, huntSeed:0});
  assert.equal(calls.length, 2);
  assert.equal(calls[1].options.renderPhase, "draft");
  assert.equal(calls[1].options.seedHunt, true);
  assert.equal(calls[1].options.seed, 0);
  assert.equal(calls[1].options.sourceStartSeconds, calls[0].options.sourceStartSeconds);
  assert.deepEqual(calls[1].segment, calls[0].segment);
  const {seed_hunt_candidates, ...rest} = snapshots.at(-1).shots[2];
  assert.deepEqual(rest, original);
  assert.equal(seed_hunt_candidates[0].seed, 0);
  assert.equal(seed_hunt_candidates[0].videoPath, "v2");
  assert.equal(job.plan.shots[1].seed_hunt_candidates, undefined);
  await assert.rejects(runShotJob({...job, action:"hunt", index:2, huntSeed:-1}), /Invalid preview seed/);
});

test("continued runs bind new takes in order, stop at cuts and restore earlier chains", async () => {
  const { job, calls } = fixture();
  const shots = job.plan.shots;
  shots[1].contextFrames = shots[2].contextFrames = 39;
  const states = () => shotStates(scene, job.plan, cues, job.context);
  await assert.rejects(runShotJob({...job,action:"one",index:1}), /Render shot 1 first/);
  await assert.rejects(runShotJob({...job,action:"hunt",index:2,huntSeed:5}), /Render shot 2 first/);
  await runShotJob({...job,action:"missing"});
  assert.deepEqual(calls.map(c=>c.options.continuityInput?.shotPredecessorPath), [undefined,"v1","v2",undefined,undefined]);
  assert.equal(calls[2].options.continuityInput.contextFrames,39);
  assert.equal(calls[2].options.sourceStartSeconds,2 + 87/24);
  assert.equal(states().every(s=>s.ready),true);
  const oldSignature = shotHuntSignature(job.context, states()[1].input);
  await runShotJob({...job,action:"one",index:0});
  assert.deepEqual(states().map(s=>s.ready),[true,false,false,true,true]);
  assert.notEqual(shotHuntSignature(job.context, states()[1].input), oldSignature);
  await assert.rejects(runShotJob({...job,action:"assemble"}),/shot 2/);
  shots[0].selected = 0;
  assert.equal(states().every(s=>s.ready),true);
  shots[0].selected = 1;
  await runShotJob({...job,action:"missing"});
  assert.deepEqual(calls.slice(6).map(c=>c.options.continuityInput.shotPredecessorPath),["v6","v7"]);
  await runShotJob({...job,action:"hunt",index:2,huntSeed:4});
  assert.equal(calls.at(-1).options.continuityInput.shotPredecessorPath,"v7");
  assert.equal(currentTake(shots[2]).path,"v8");
  shots[1].contextFrames = 0;
  assert.deepEqual(states().map(s=>s.ready),[true,false,false,true,true]);
});

test("legacy shots stay usable at cuts, and are refreshed only when needed as a latent source", async () => {
  const { job, calls } = fixture();
  await runShotJob({...job,action:"missing"});
  const shots = job.plan.shots;
  delete currentTake(shots[0]).latentReady;
  await runShotJob({...job,action:"assemble"});
  shots[1].contextFrames = 39;
  const states = shotStates(scene, job.plan, cues, job.context);
  assert.equal(states[0].needsLatent,true);
  assert.equal(states[1].waiting,true);
  await runShotJob({...job,action:"missing"});
  assert.deepEqual(calls.slice(5).map(c=>c.options.shotNumber),[1,2]);
  assert.equal(currentTake(shots[1]).previousPath,"v6");
  assert.equal(shots[0].takes.length,2);
  shots[1].contextFrames = 90;
  await assert.rejects(runShotJob({...job,action:"missing"}),/too short/);
  assert.equal(calls.length,7);
  shots[1].contextFrames = 39;
  currentTake(shots[0]).latentFrames = 22;
  await assert.rejects(runShotJob({...job,action:"one",index:1}),/too short/);
  shots[0].contextFrames = 39;
  assert.throws(()=>shotInput(scene,job.plan,0,cues),/Invalid masked/);
});

test('shot reference filtering survives render preparation and invalidates existing takes and hunts', () => {
  const plan = createShotPlan(scene, source);
  const before = shotInput(scene, plan, 0, []);
  plan.shots[0].filterReferences = true;
  const after = shotInput(scene, plan, 0, []);
  assert.ok(shotSegment(scene, after).shotFilterReferences);
  assert.notEqual(shotHuntSignature('same', before), shotHuntSignature('same', after));
  assert.equal(takeMatches({ ...before, path: 'a', context: 'same' }, after, 'same'), false);
});

test("shot budget includes H3 grid padding and masked context before batch, individual and draft renders", async () => {
  const { job, calls, posts } = fixture();
  job.maxFrames = 73;
  job.plan.shots[1].contextFrames = 39;
  await assert.rejects(runShotJob({...job, action:"missing"}), /90 H3 frames including 39/);
  assert.equal(posts.length, 0);
  await runShotJob({...job, action:"one", index:0});
  for (const action of ["hunt", "one"]) {
    await assert.rejects(runShotJob({...job, action, index:1, huntSeed:2}), /Limit 73/);
  }
  assert.equal(calls.length, 1);
  await runShotJob({...job, maxFrames:90, action:"missing"});
  await runShotJob({...job, maxFrames:39, action:"assemble"});
  assert.equal(calls.length, 5);
});

test("a manual shot cut cannot bisect a protected SRT cue even for a silent performance", async () => {
  const { job, calls } = fixture();
  job.scene = {...scene, scene_plan:{source_fragments:[{start_us:1000000, end_us:2000000, source_cue_id:"a"}]}};
  await assert.rejects(runShotJob({...job, action:"one", index:0}), /splits approved SRT cue a/);
  assert.equal(calls.length, 0);
});
