import { test } from 'node:test';
import assert from 'node:assert/strict';
import { hasTimedVocalCues, protectVocalCuts, timedVocalShot } from '../web/music_video_builder/timed_vocal_shots.mjs';

const cues = [
  { type: 'vocal', text: 'At the beginning', start: 3.774, end: 4.838, vocal_start: 3.82, vocal_end: 4.34 },
  { type: 'vocal', text: 'there was a number.', start: 8.161, end: 9.448, vocal_start: 8.161, vocal_end: 8.981 },
];
const cuts = [0, 1.927, 3.854, 5.782, 7.709, 9.636];
const actor = () => '<Subject 1>';

test('timed speech follows the audio intervals, even across a cut', () => {
  assert.equal(hasTimedVocalCues(cues), true);
  const shots = cuts.slice(0, -1).map((start, i) => timedVocalShot(
    'A camera tracks left. <Subject 1> sings <d>[English] AUTHORITATIVE TIMED LYRIC CUES</d> in sync with <Audio 1>. Dust drifts.',
    cues, start, cuts[i + 1], actor, 'speaking'));
  for (const index of [0, 3]) assert.doesNotMatch(shots[index], /sings|says|speaking|<d>/i);
  assert.match(shots[1], /begins to say <d>\[English\] At the beginning<\/d>.*3\.82s–3\.854s.*continues across the cut/);
  assert.match(shots[2], /continues speaking.*3\.854s–4\.34s/);
  assert.doesNotMatch(shots[2], /<d>|At the beginning/);
  assert.match(shots[4], /says <d>\[English\] there was a number\.<\/d>.*8\.161s–8\.981s/);
  assert.ok(shots.every(shot => !/AUTHORITATIVE|sings/.test(shot)));
  assert.ok(shots.every(shot => shot.includes('A camera tracks left.') && shot.includes('Dust drifts.')));
});

test('sung cues use singing; instrumental cues and exact boundary touches do not vote', () => {
  const rows = [{ type: 'instrumental', start: 0, end: 2 }, { type: 'vocal', text: 'Hello', start: 2, end: 3 }];
  assert.doesNotMatch(timedVocalShot('The camera holds.', rows, 0, 2, actor, 'singing'), /sings|<d>/);
  assert.match(timedVocalShot('The camera holds.', rows, 2, 3, actor, 'singing'), /sings <d>\[English\] Hello<\/d>/);
});

test('Scene 1 cut near speech moves before the vocal interval with a lead-in', () => {
  const result = protectVocalCuts([1.927, 3.854, 5.782, 7.709], cues, 9.636);
  assert.deepEqual(result, [1.927, 3.62, 5.782, 7.709]);
  assert.ok(result.every(cut => cues.every(cue => cut <= cue.vocal_start - 0.199 || cut >= cue.vocal_end + 0.199)));
  const before = timedVocalShot('The camera holds.', cues, result[0], result[1], actor, 'speaking');
  const during = timedVocalShot('The camera holds.', cues, result[1], result[2], actor, 'speaking');
  assert.doesNotMatch(before, /<d>|speaking|says/);
  assert.match(during, /says <d>\[English\] At the beginning<\/d>.*3\.82s–4\.34s/);
  assert.doesNotMatch(during, /continues across the cut/);
});

test('no gap means fewer cuts, not a cut inside a vocal cue', () => {
  assert.deepEqual(protectVocalCuts([2, 4, 6], [{ type: 'vocal', start: 0, end: 8 }], 8), []);
  assert.deepEqual(protectVocalCuts([2, 4], [{ type: 'instrumental', start: 0, end: 8 }], 8), [2, 4]);
  assert.deepEqual(protectVocalCuts([2], [{ type: 'vocal', start: null, end: null }], 8), [2]);
});

test('spoken direction stays before the reaction and restores articulation', () => {
  const result = timedVocalShot('The camera moves. <Subject 1> speaks <d>[English] Wrong.</d>, lips articulating. Afterward the eyes shift toward the lens.',
    cues, 3.62, 5.782, actor, 'speaking');
  assert.match(result, /camera moves\. <Subject 1> says .*At the beginning.*lips and jaw.*Afterward the eyes/);
  assert.doesNotMatch(result, /Wrong/);
  assert.equal(timedVocalShot(result, cues, 3.62, 5.782, actor, 'speaking'), result);
});

test('solo speech removes conflicting poses without silencing the action or changing another face', () => {
  const lines = 'A single light pulses. <Subject 1> holds a pose, lips closed. The brow rises into a closed-mouth knowing asymmetry.';
  const solo = timedVocalShot(lines, cues, 7.709, 9.636, actor, 'speaking');
  assert.match(solo, /single light pulses.*holds a pose\. The brow rises into a knowing asymmetry/);
  assert.doesNotMatch(solo, /closed/);
  const group = timedVocalShot('<Subject 2> listens, lips closed.', cues, 7.709, 9.636, actor, 'speaking');
  assert.match(group, /<Subject 2> listens, lips closed/);
});

test('a single spoken cue retains the acting immediately before and after its dialogue', () => {
  const first = timedVocalShot(
    'The listening pinch holds for a silent beat; <Subject 1> then lifts the chin with level precision and speaks <d>[English] At the beginning.</d> in sync with <Audio 1>, lips and jaw articulating naturally. Afterward the mouth closes, the eyes shift toward the lens.',
    cues, 3.62, 5.782, actor, 'speaking');
  assert.match(first, /listening pinch.*lifts the chin.*<d>.*At the beginning.*<\/d>.*eyes shift/);
  assert.equal(first.match(/<d>/g).length, 1);
  assert.doesNotMatch(first, /mouth closes/);
  const last = timedVocalShot(
    'After a still, closed-mouth beat, <Subject 1> speaks <d>[English] there was a number.</d> in sync with <Audio 1>, lips and jaw clear, then closes the mouth and turns the eyes toward the lens. The brow pinch releases into one raised brow and a small closed-mouth knowing asymmetry.',
    cues, 7.709, 9.636, actor, 'speaking');
  assert.match(last, /After a still beat.*<d>.*there was a number.*<\/d>.*turns the eyes.*raised brow.*knowing asymmetry/);
  assert.doesNotMatch(last, /closes the mouth|closed-mouth/);
  assert.equal(timedVocalShot(last, cues, 7.709, 9.636, actor, 'speaking'), last);
});

test('inline speech leaves camera language and custom delivery intact while enforcing approved words', () => {
  const scene = 'A low angle tracks right. <Subject 3> (S2) taps twice and says <d>[English] Wrong.</d> in sync with <Audio 1>, then looks down. The light dims a beat late.';
  const result = timedVocalShot(scene, cues, 3.62, 5.782, () => '<Subject 3>', 'speaking');
  assert.match(result, /^A low angle tracks right\. <Subject 3> \(S2\) taps twice and speaks at 00:03\.820, <d>\[English\] At the beginning<\/d>.*then looks down\. The light dims a beat late\.$/);
  assert.doesNotMatch(result, /Wrong|\(S1\)/);
  assert.equal(timedVocalShot(result, cues, 3.62, 5.782, () => '<Subject 3>', 'speaking'), result);
});

test('inline timing does not bypass cross-cut and multi-character assignment rules', () => {
  const spoken = '<Subject 1> speaks <d>[English] Wrong.</d> in sync with <Audio 1>.';
  const before = timedVocalShot(spoken, cues, 3.62, 4, actor, 'speaking');
  const after = timedVocalShot(spoken, cues, 4, 5.782, actor, 'speaking');
  assert.match(before, /begins to say.*continues across the cut/);
  assert.match(after, /continues speaking/);
  assert.doesNotMatch(after, /<d>|Wrong/);
  const group = timedVocalShot('<Subject 2> listens, lips closed. ' + spoken, cues, 3.62, 5.782, actor, 'speaking');
  assert.match(group, /<Subject 2> listens, lips closed\. <Subject 1> says/);
  assert.doesNotMatch(group, /\(S1\)|Wrong/);
});
