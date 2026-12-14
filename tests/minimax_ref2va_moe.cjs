const { readBuilderModule, readBuilderSource } = require('./builder_source.cjs');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const { test } = require('node:test');

function fixture() {
  const c = vm.createContext({});
  vm.runInContext(readBuilderModule('minimax_h3.mjs'), c);
  return c;
}
// Objects made inside the vm context have another Object.prototype, so compare through JSON.
const plain = (value) => JSON.parse(JSON.stringify(value));

test('REF2VA writes Reference to Video and the production 2 Pass path', () => {
  const c = fixture();
  const on = plain(c.setMiniMaxH3Ref2VaMoE(c.cloneMiniMaxH3Settings({
    video_mode: 'reference_to_video', render_pass: 'single', two_pass_defaults_version: 1,
    two_pass_pass1_steps: 14, two_pass_pass2_steps: 3, two_pass_pass2_denoise: 0.35,
    ref_image_size: 'max',
  }), true));
  assert.equal(on.experimental_profile, 'ref2va_moe');
  assert.equal(on.video_mode, 'reference_to_video');
  assert.equal(on.render_pass, 'two_pass');
  // Audio mode is the caller's choice: the profile never forces Built-in audio.
  assert.equal(on.audio_mode, 'input_audio');
  // The scene's own pass settings are preserved, not overwritten.
  assert.equal(on.two_pass_pass1_steps, 14);
  assert.equal(on.two_pass_pass2_steps, 3);
  assert.equal(on.two_pass_pass2_denoise, 0.35);
  assert.equal(on.ref_image_size, 'max');
  // The profile sets the files and the required LoRA.
  assert.equal(on.two_pass_lora_name, 'Minimax-H3/minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors');
  assert.equal(on.two_pass_lora_strength, 1);
  assert.equal(on.two_pass_latent_upscaler_name, 'minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors');
  assert.equal(on.two_pass_low_vram_h3, false);
  assert.equal(on.pass2_chunking, 'auto');
  assert.equal(on.use_loras, false);
  assert.equal(on.lora_count, 0);
  assert.deepEqual(on.loras, []);
  assert.equal(on.use_dmad, false);
  assert.equal(on.sigma_pass1_enabled, false);
  assert.equal(on.sigma_pass2_enabled, false);
  assert.equal(on.diffusion_model_name, 'minimax_h3_ref2va_pruned_int8_convrot.safetensors');
  assert.equal(on.video_vae_name, 'minimax_h3_video_vae_int8_convrot.safetensors');
  assert.equal(on.audio_vae_name, 'minimax_h3_audio_vae_fp32.safetensors');
  assert.equal(on.clip_name, 'qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors');
  assert.equal(on.ref2va_moe_backup.video_mode, 'reference_to_video');
  assert.equal(on.ref2va_moe_backup.render_pass, 'single');
});

test('REF2VA preserves the project continuity mode', () => {
  const c = fixture();
  const masked = plain(c.setMiniMaxH3Ref2VaMoE(c.cloneMiniMaxH3Settings({ continuity_mode: 'latent_continuation_masked' }), true));
  assert.equal(masked.continuity_mode, 'latent_continuation_masked');
  const off = plain(c.setMiniMaxH3Ref2VaMoE(c.cloneMiniMaxH3Settings({ continuity_mode: 'off' }), true));
  assert.equal(off.continuity_mode, 'off');
});

test('Turning REF2VA off restores the settings it replaced', () => {
  const c = fixture();
  const before = c.cloneMiniMaxH3Settings({
    video_mode: 'reference_to_video', render_pass: 'single', steps: 17, sampler_name: 'euler',
    scheduler: 'karras', denoise: 0.6, ref_image_size: 'max', diffusion_model_name: 'custom.safetensors',
    two_pass_defaults_version: 1, two_pass_pass1_steps: 9, two_pass_pass2_steps: 7,
    two_pass_lora_name: 'custom-turbo.safetensors', pass2_chunking: 'off',
  });
  const off = plain(c.setMiniMaxH3Ref2VaMoE(c.setMiniMaxH3Ref2VaMoE(before, true), false));
  assert.equal(off.experimental_profile, '');
  assert.deepEqual(off.ref2va_moe_backup, {});
  for (const key of [
    'video_mode', 'render_pass', 'steps', 'sampler_name', 'scheduler', 'denoise', 'ref_image_size',
    'diffusion_model_name', 'two_pass_pass1_steps', 'two_pass_pass2_steps', 'two_pass_lora_name',
    'pass2_chunking',
  ]) {
    assert.equal(off[key], plain(before)[key], key);
  }
});

test('REF2VA and the FL2V INT8 MoE profile are mutually exclusive', () => {
  const c = fixture();
  // FL2V on, then REF2VA on: FL2V is turned off and its backup restored first.
  const int8 = c.setMiniMaxH3Int8MoE(c.cloneMiniMaxH3Settings({ video_mode: 'text_to_video' }), true);
  const ref2va = plain(c.setMiniMaxH3Ref2VaMoE(int8, true));
  assert.equal(ref2va.experimental_profile, 'ref2va_moe');
  assert.equal(ref2va.video_mode, 'reference_to_video');
  assert.deepEqual(ref2va.int8_moe_backup, {});
  // REF2VA on, then FL2V on: REF2VA is turned off first.
  const back = plain(c.setMiniMaxH3Int8MoE(c.setMiniMaxH3Ref2VaMoE(c.cloneMiniMaxH3Settings({}), true), true));
  assert.equal(back.experimental_profile, 'int8_moe');
  assert.equal(back.video_mode, 'image_to_video');
  assert.deepEqual(back.ref2va_moe_backup, {});
  // Turning one off while the other is on must leave the other one alone.
  assert.equal(plain(c.setMiniMaxH3Ref2VaMoE(back, false)).experimental_profile, 'int8_moe');
  const ref = plain(c.setMiniMaxH3Ref2VaMoE(c.cloneMiniMaxH3Settings({}), true));
  assert.equal(plain(c.setMiniMaxH3Int8MoE(ref, false)).experimental_profile, 'ref2va_moe');
});

test('normalizeMiniMaxH3ExperimentalProfile accepts only the two known profiles', () => {
  const c = fixture();
  assert.equal(c.normalizeMiniMaxH3ExperimentalProfile('int8_moe'), 'int8_moe');
  assert.equal(c.normalizeMiniMaxH3ExperimentalProfile(' REF2VA_MOE '), 'ref2va_moe');
  assert.equal(c.normalizeMiniMaxH3ExperimentalProfile(''), '');
  assert.equal(c.normalizeMiniMaxH3ExperimentalProfile('ref2va'), '');
  assert.equal(c.normalizeMiniMaxH3ExperimentalProfile('int8'), '');
  assert.equal(c.normalizeMiniMaxH3ExperimentalProfile(null), '');
  assert.equal(c.isMiniMaxH3Ref2VaMoEProfile({ experimental_profile: 'ref2va_moe' }), true);
  assert.equal(c.isMiniMaxH3Int8MoEProfile({ experimental_profile: 'ref2va_moe' }), false);
});

test('REF2VA keeps whichever audio mode the scene already uses', () => {
  const c = fixture();
  const inputTrack = plain(c.setMiniMaxH3Ref2VaMoE(c.cloneMiniMaxH3Settings({ audio_mode: 'input_audio' }), true));
  assert.equal(inputTrack.audio_mode, 'input_audio');
  const builtIn = plain(c.setMiniMaxH3Ref2VaMoE(c.cloneMiniMaxH3Settings({ audio_mode: 'built_in_audio' }), true));
  assert.equal(builtIn.audio_mode, 'built_in_audio');
  // Built-in is accepted with no track; Input Audio needs one.
  assert.deepEqual(plain(c.miniMaxH3Ref2VaMoEProblems(builtIn)), []);
  assert.ok(plain(c.miniMaxH3Ref2VaMoEProblems(inputTrack)).some((item) => /no source track/.test(item)));
  assert.deepEqual(plain(c.miniMaxH3Ref2VaMoEProblems(inputTrack, { audioPath: '/music/song.wav' })), []);
  // Turning the profile off restores the audio mode it did not change.
  const off = plain(c.setMiniMaxH3Ref2VaMoE(c.setMiniMaxH3Ref2VaMoE(c.cloneMiniMaxH3Settings({ audio_mode: 'built_in_audio' }), true), false));
  assert.equal(off.audio_mode, 'built_in_audio');
});

test('REF2VA preflight is clean for its own settings', () => {
  const c = fixture();
  const on = c.setMiniMaxH3Ref2VaMoE(c.cloneMiniMaxH3Settings({}), true);
  assert.deepEqual(plain(c.miniMaxH3Ref2VaMoEProblems(on, { audioPath: '/music/song.wav' })), []);
});

test('REF2VA preflight also allows the whole-clip opt-out', () => {
  const c = fixture();
  const on = c.setMiniMaxH3Ref2VaMoE(c.cloneMiniMaxH3Settings({ pass2_chunking: 'auto' }), true);
  const off = { ...plain(on), pass2_chunking: 'off' };
  assert.deepEqual(plain(c.miniMaxH3Ref2VaMoEProblems(off, { audioPath: '/music/song.wav' })), []);
});

test('REF2VA preflight allows masked continuity and scene pass settings', () => {
  const c = fixture();
  const on = c.setMiniMaxH3Ref2VaMoE(c.cloneMiniMaxH3Settings({}), true);
  const problems = plain(c.miniMaxH3Ref2VaMoEProblems({
    ...plain(on), continuity_mode: 'latent_continuation_masked',
    two_pass_pass1_steps: 14, two_pass_pass2_steps: 3, two_pass_pass2_denoise: 0.35,
  }, { audioPath: '/music/song.wav' }));
  assert.deepEqual(problems, []);
});

test('REF2VA preflight reports every unsupported setting', () => {
  const c = fixture();
  const on = c.setMiniMaxH3Ref2VaMoE(c.cloneMiniMaxH3Settings({}), true);
  const cases = [
    [{ pipeline: 'refmod' }, /Standard pipeline/],
    [{ video_mode: 'image_to_video' }, /Reference to Video/],
    [{ render_pass: 'single' }, /2 Pass/],
    [{ render_pass: 'three_pass' }, /2 Pass/],
    [{ audio_mode: 'input_audio' }, /no source track/],
    [{ two_pass_lora_name: '[none]' }, /Turbo LoRA/],
    [{ two_pass_lora_name: 'minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors' }, /Turbo LoRA/],
    [{ two_pass_lora_strength: 0.7 }, /strength to 1/],
    [{ use_loras: true, loras: [{ name: 'x.safetensors' }] }, /FFN deltas/],
    [{ use_dmad: true }, /DMAD/],
    [{ sigma_pass1_enabled: true }, /Sigma shift/],
    [{ use_te_speed: true }, /TE-Speed/],
    [{ two_pass_use_te_speed: true }, /TE-Speed/],
    [{ use_feedforward: true }, /Feedforward/],
    [{ use_block_sparse_attention: true }, /Block-sparse/],
    [{ use_fast_vae_decode: true }, /Fast VAE/],
    [{ use_memory_efficient_sage_attention: true }, /Sage Attention/],
    [{ two_pass_low_vram_h3: true }, /Low-VRAM/],
    [{ diffusion_model_name: 'minimax_h3_fl2va_pruned_int8_convrot.safetensors' }, /minimax_h3_ref2va_pruned_int8_convrot/],
    [{ video_vae_name: 'minimax_h3_video_vae_fp16.safetensors' }, /minimax_h3_video_vae_int8_convrot/],
    [{ two_pass_latent_upscaler_name: 'minimax_h3_latent_upscaler_3d_bf16.safetensors' }, /latent upscaler/],
  ];
  for (const [override, expected] of cases) {
    const problems = plain(c.miniMaxH3Ref2VaMoEProblems({ ...plain(on), ...override }));
    assert.ok(problems.some((item) => expected.test(item)), `${JSON.stringify(override)} -> ${problems.join(' | ')}`);
  }
});

test('the default settings carry an empty REF2VA backup', () => {
  const c = fixture();
  const defaults = plain(c.cloneMiniMaxH3Settings({}));
  assert.deepEqual(defaults.ref2va_moe_backup, {});
  assert.equal(defaults.experimental_profile, '');
});

test('the panel, events and render path select the REF2VA profile and its own routes', () => {
  const source = readBuilderSource();
  assert.match(source, /miniMaxRef2vaMoeCheckbox/);
  assert.match(source, /setMiniMaxH3Ref2VaMoE/);
  assert.match(source, /miniMaxH3Ref2VaMoEProblems/);
  assert.match(source, /H3_REF2VA_MOE_ROUTES\.buildPrompt/);
  assert.match(source, /"ref2va_moe"/);
  // REF2VA sends its own (two-pass) render_pass; the FL2V INT8 profile stays single.
  assert.match(source, /render_pass: ref2vaMoe \? miniMaxSettings\.render_pass : "single"/);
  // Isolated latents return to the original project before take collection and
  // the next scene's continuation preflight.
  assert.match(source, /H3_REF2VA_MOE_ROUTES\.syncLatents/);
  assert.match(source, /await options\.syncLatents\(\{ projectFolder, sceneNumber: slotNumber, promptId \}\)/);
});
