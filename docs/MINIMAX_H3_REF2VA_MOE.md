# REF2VA MoE profile in the Video Builder (opt-in, experimental, 2 Pass)

Second opt-in experiment on the isolated `h3-moe-experiment` server (port 8190).
It is **not** the FL2V INT8 MoE profile documented in
`h3-experiment/INTEGRATION.md`, and it is never the default. The two profiles
are mutually exclusive in the panel, and neither can fall back to the other or
to the production w6a8 graph.

## What it is

Reference to Video on the **production 2 Pass structure**, Standard pipeline,
reference images only (no first/last frame, no video references, no reference
video audio), with **either** production audio mode:

```
Pass 1  MiniMaxH3INT8FastLoader  minimax_h3_ref2va_pruned_int8_convrot.safetensors
          -> H3MoEApply          h3_moe_minimax-h3_ref2va_pruned_int8_convrot.safetensors
                                 (non-Turbo; sha256 3675…32da)
          -> no LoRA
          -> res_multistep / simple / 20 steps / denoise 1.0   (scene settings)
        -> MiniMaxH3AVLatentSeparateT8
        -> VRGDG_MiniMaxH3LearnedLatentUpscale (scale 2.0, 3d_conv_v1_bf16)
        -> VRGDG_MiniMaxH3ReplaceUpscaledVideoLatent

Pass 2  MiniMaxH3INT8FastLoader  (same checkpoint)
          -> H3MoEApply          h3_moe_int8_ref2va_turbo4.safetensors
                                 (REF2V 4-step Turbo LoRA folded in at 1.0; sha256 29c8…e376)
          -> LoraLoaderBypassModelOnly
                                 Minimax-H3/minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors @ 1.0
                                 (attention deltas; FFN is baked into the expert)
          -> res_multistep / simple / 2 steps / denoise 0.2    (scene settings)
        -> VAEDecode -> final resize -> VHS_VideoCombine

Audio   Two production modes, both honoured:
        - Built-in MiniMax Audio: generated with Pass 1 (LTXVAudioVAEDecode from
          the pass-1 sampler), carried through Pass 2's preserved AV latent,
          muxed once by the final container.
        - Input Audio: VHS_LoadAudio reads the prepared scene excerpt (trimmed
          by the Builder with the same timing plan as production),
          VRGDG_MiniMaxH3AudioDrive locks it into the pass-1 AV latent with a
          zero denoise mask, the same AUDIO is exposed as ref_audio_0
          (<Audio 1>), and the untouched AUDIO is muxed by the final container.
          The audio wiring is the production
          minimax_audio_driven_builder_latent_upscale_2pass_api.json one; only
          the model/loader nodes differ, and only the file path is staged.
```

The audio mode is the scene's own choice. The profile never flips it: enabling
the experiment sets the files, the required Turbo LoRA and the accelerators this
graph cannot run, and leaves `audio_mode` exactly as the scene/project has it.

The INT8 checkpoint is listed at the root of the isolated model directory, so
the exact `unet_name` has **no** `Minimax-H3/` prefix (the FL2V checkpoint does).

The Pass 2 LoRA uses ComfyUI's `LoraLoaderBypassModelOnly`, not
`LoraLoaderModelOnly`: the INT8 fast loader's README requires the bypass
variant on a quantized INT8 base so the LoRA residual does not rewrite the
quantized weights. The production w6a8 2 Pass keeps `LoraLoaderModelOnly`.

The graph template is
`Workflows/UsedForUIDoNotTouch/minimax_h3_ref2va_moe_2pass_experimental_api.json`.

## Why two expert files

`H3MoEApply` redirects the FFN of blocks 15-34 to MoE experts. The upstream node
documents that a LoRA whose deltas target `mlp.fc1`/`mlp.fc2` of those blocks no
longer applies. The production 2 Pass puts the REF2V 4-step Turbo LoRA on Pass 2
only. Loading it after the MoE would silently lose its FFN contribution in the
20 MoE blocks, which is not the production behaviour.

The upstream converter therefore folds an extra LoRA's FFN deltas into the
experts (`--extra-lora <file>:<strength>`); the FL2V MoE expert was built the
same way with its 8-step Turbo LoRA. This profile uses:

| Pass | Expert file | Metadata `extra_loras` | Purpose |
|---|---|---|---|
| 1 | `h3_moe_minimax-h3_ref2va_pruned_int8_convrot.safetensors` | none | full-denoise generation |
| 2 | `h3_moe_int8_ref2va_turbo4.safetensors` | `minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors@1` | low-denoise refinement |

Both are verified before anything is staged: `layers=15-34`, `num_experts=8`,
`base_file=minimax_h3_ref2va_pruned_int8_convrot.safetensors`, the expected
`extra_loras`, and the pinned sha256. The Pass 1 expert must **not** carry a
folded Turbo LoRA; the Pass 2 expert must not carry the FL2V 8-step one.

### Build the Pass 2 expert (once)

Run it on the isolated server. CPU is used deliberately: the build is a
streaming dequant/requant job and running it on CPU avoids evicting the
production model from the 24 GB GPU. It took ~5.5 minutes and wrote
16,861,190,312 bytes / 1,100 tensors:

```sh
docker exec h3-moe-experiment bash -lc 'cd /workspace/ComfyUI/custom_nodes/ComfyUI-H3-MoE && \
python3 h3_moe_convert.py \
  --base /workspace/ComfyUI/models/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors \
  --init /experiment/h3_moe/init.json \
  --lora /experiment/h3_moe/step-60.safetensors \
  --extra-lora /workspace/ComfyUI/models/loras/Minimax-H3/minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors:1 \
  --first 15 --last 34 --device cpu \
  --out /experiment/h3_moe/h3_moe_int8_ref2va_turbo4.safetensors'

sha256sum /home/shaun/Comfyui/h3-experiment/models/h3_moe/h3_moe_int8_ref2va_turbo4.safetensors
# expected 29c8026bde21a54980732c1488425d5ce3013c96343a87b227c90677c05ae376
```

The converter's self-check against `comfy_kitchen`'s dequantizer reported a
maximum relative difference of `0.00e+00` on this base, and the per-block
requantization worst relative error was `0.0096`. The output metadata records
`extra_loras=…turbo_4step…@1`.

Since the file is now in `/experiment/h3_moe`, ComfyUI lists it in the
`H3MoEApply` enum on the next `/object_info` call (confirmed: the enum contains
`h3_moe_int8_fl2va_turbo8.safetensors`, `h3_moe_int8_ref2va_turbo4.safetensors`,
`h3_moe_minimax-h3_ref2va_pruned_int8_convrot.safetensors`).

## What is honoured, not restricted

- Pass 1 and Pass 2 steps, samplers, schedulers and denoise come from the scene
  settings (defaults 20 / 2, res_multistep / simple, 1.0 / 0.2). Nothing is
  hardcoded to the isolated experiment's 8-step single-pass values, and enabling
  the profile does not overwrite the scene's pass settings, seeds, latent scale
  or resize/CRF; it only sets the files, the required Turbo LoRA and the
  accelerators this graph cannot run.
- Latent Continuation Masked is allowed and is delegated to the production
  `_patch_minimax_h3_latent_continuation` and `_patch_minimax_h3_save_latent`
  unchanged. Scene 1 runs without a predecessor; Scene 2+ without the
  predecessor latent fails with the standard "Render Scene 001 first" message.
  With Input Audio the production rule applies: the Pass 1 apply node selects
  `include_audio=False` (the song is already locked into the latent through the
  Audio Drive mask), exactly as the dense production graph does; Built-in audio
  keeps the predecessor's audio on Pass 1.
- Timing, warm-up, cool-down, source-audio clamping and the leading-silence pad
  are the production `calculate_minimax_h3_timing` rules: Built-in audio pads
  its warm-up, Input Audio clamps to the track and pads only for a masked
  continuation at Scene 2+.
- The learned latent upscale, the final `ImageResizeKJv2` and the RTX-VSR →
  lanczos fallback are the production ones.
- **Sage Attention** (`auto` / `disabled`) is applied as KJNodes patch nodes, not
  as a loader input — `MiniMaxH3INT8FastLoader` has no sage field. With `auto`
  the builder inserts one `PathchSageAttentionKJ` per pass and repoints that
  pass's scheduler/guider to it:

  | Pass | Chain with `auto` | Patch follows |
  |---|---|---|
  | 1 | `1` checkpoint → `20` H3MoEApply → **`230` sage** → `124` scheduler / `126` guider | node `20` |
  | 2 | `1` → `21` H3MoEApply → `207` Turbo LoRA → **`231` sage** → `192` scheduler / `193` guider (+ the chunked Pass 2 node) | node `207` |

  The position is load-bearing: `H3MoEApply` clones the model for the experts and
  `LoraLoaderBypassModelOnly` clones it again for the Turbo LoRA, so a patch
  installed before either clone does not survive onto the branch that pass
  samples. With `disabled` no patch node is inserted and the graph is identical
  to the previous behaviour.

  The isolated image must contain `sageattention-rocm`; `h3-experiment/Dockerfile`
  asserts the version at build time and the builder refuses `auto` on a server
  whose `/object_info` has no `PathchSageAttentionKJ` or offers no `auto` mode.
- Output collection is the production path: the final clip's prefix ends in
  `_stage2`, so the Builder's existing two-pass output selection picks it. With
  Input Audio the Builder's normal trim/restore-audio steps still run, so the
  main project audio stays authoritative for the collected scene.

## Builder drafts (Pass 1 preview)

Render Drafts works on this profile. A draft is a **Pass 1-only preview** on the
non-Turbo expert: the full two-pass graph is built first and then split with the
same production splitter the standard two-pass profile uses
(`runner/minimax_drafts.py`), so the draft cannot drift from the final recipe.

| | Draft | Final |
| --- | --- | --- |
| Model chain | `1` checkpoint → `20` H3MoEApply (Pass 1 expert) [→ `230` sage] | both passes, `21` Turbo4 expert, `207` Turbo LoRA |
| Sampling | Pass 1 only (scene steps/denoise) | Pass 1 + Pass 2 |
| Sage Attention `auto` | Pass 1 patch only | both patches |
| Latent | saved to `<project>/minimax_drafts/<id>/pass1.pt` | — |
| Output | decoded preview, `<prefix>_draft_stage1` | `<prefix>_stage2` |
| Pass 2 work | none: no Turbo4 expert, no turbo LoRA, no latent upscaler, no chunking | all of it |

Drafts are validated by `validate_draft_prompt`: the Pass 1 chain must be exact,
the draft save/decode wiring must be present, the output prefix must end in
`_draft_stage1`, and any Pass 2 node (or the Turbo4 expert, or the Pass 2 Sage
patch) is refused. The two-pass validator rejects a draft graph, so a preview
cannot be queued as a final take and vice versa.

There is **no Pass-2-only finalize phase** for this profile: its final render is
one graph containing both passes. Finalize is refused with that explanation, and
"Render All" always renders the full graph for these scenes instead of trying to
finalize a saved draft.

## Refusals (by design)

Every setting the verified graph does not cover is refused before queueing, with
a message naming the fix. Nothing is substituted.

| Refused | Reason |
|---|---|
| `video_mode` other than `reference_to_video` | this profile is reference conditioning only |
| `render_pass` `single` / `three_pass` | the profile is the production 2 Pass path |
| RefMod pipeline / `refmod_references` | not part of the experiment |
| Input Audio with no source track, or one that cannot be trimmed/staged | Input Audio drives the render, so it needs a readable scene audio path |
| a source excerpt that is not a readable PCM WAV, over the staging size limit or longer than 3 minutes | the proxy validates the staged file instead of trusting an upload |
| reference audio other than the single `<Audio 1>` slot, or any reference audio in Built-in mode | the graph binds exactly the staged track, or none |
| a continuity mode other than Off / Latent Continuation Masked | only the production patch is supported |
| `use_loras` / DMAD / sigma shift / TE-Speed / feedforward / block-sparse / fast VAE / memory-efficient Sage | not in the graph; extra LoRA FFN deltas cannot patch the experts |
| a `sage_attention` mode other than `auto` / `disabled` | only those two have been verified with the MoE experts |
| low-VRAM H3 | different tail, not validated with MoE |
| `pass2_chunking` other than `auto` / `off` | use the supported windowed or whole-clip path |
| any two-pass LoRA other than the REF2V 4-step file, or strength != 1 | the Pass 2 expert has it baked in at 1.0 |
| last frame, video references | reference images only |
| a source audio path on the isolated server outside the staging subfolder | the isolated container can only read its own input directory |
| a different checkpoint, CLIP, video VAE, audio VAE, latent upscaler or expert | the exact files only |
| an expert whose sha256, base, layer range, expert count or `extra_loras` differ | refused before any image is uploaded |

Pass 2 chunking defaults to `auto` when the REF2VA MoE profile is enabled. A rendered clip longer than
`pass2_chunking_min_seconds` (default 8 seconds) uses the production overlapping-window rewrite; shorter clips keep
whole-clip refinement, and `off` always keeps it. The rewrite runs after continuation and latent-save patches. The
build result and queue validator carry/check the same `chunked_pass2` summary and final graph links as the production
path. One 10.125-second, 1024x576 source-audio diagnostic passed sampled-frame articulation/join review and reduced
measured graph time from 55m55.62s to 16m05.67s; full-motion quality and other scenes remain unverified.

Reference images: at least one, at most nine. Only one image is smoke-tested;
more than one is accepted and reported as a warning. `ref_image_size: max` is
accepted and warned. Frame sizes other than 864x480, and warm-up/cool-down
frames, are reported as warnings rather than presented as tested.

## Files

Backend:

- `runner/h3_moe_shared.py` — dependency-free output/history mapping and
  safetensors header + cached sha256 helpers.
- `runner/h3_moe_proxy.py` — the loopback/service-only client for 8190 (queue,
  history, queue status, interrupt, image upload). It also validates and stages
  source audio through the same `/upload/image` endpoint into its own
  `h3_moe_audio_staging` input subfolder: WAV only, PCM/float, mono or stereo,
  non-truncated, ≤24 MiB and ≤180 s, with a unique name and a returned path that
  must be inside `/workspace/ComfyUI/input`. The target server still comes only
  from `VRGDG_H3_MOE_BASE_URL`; a request cannot supply a host or a host path.
- `runner/minimax_ref2va_moe.py` — request validation (both audio modes),
  server/checkpoint/model/both-expert verification (sha256 before staging,
  cached by size/mtime), audio preparation + staging, the two-pass graph
  construction for both audio modes, queue-time graph validation, output prefix,
  and same-take latent synchronization into the original project.
- `runner/minimax_ref2va_moe_routes.py` — the HTTP routes below.
- `runner/routes.py` — registers them next to the FL2V routes; any failure is
  logged with a `[VRGDG]` prefix and never blocks production routes.

Frontend:

- `web/music_video_builder/minimax_h3.mjs` — `MINIMAX_H3_REF2VA_MOE_PROFILE`,
  `setMiniMaxH3Ref2VaMoE` (writes the two-pass settings and backs up what it
  replaced, like DMAD, but leaves `audio_mode` as the scene/project has it),
  `miniMaxH3Ref2VaMoEProblems` (preflight; both audio modes allowed, Input Audio
  requires a source track). Enabling one experimental profile first disables the
  other.
- `web/music_video_builder/comfy_api.mjs` — `H3_REF2VA_MOE_ROUTES`; the existing
  queue/wait/health/interrupt/cache helpers take optional route overrides, so
  their defaults are unchanged.
- `web/music_video_builder/video_render.mjs` — routes the scene through the
  REF2VA build/queue/history/cache-release when the profile is on, sends the
  scene's own `render_pass` (two_pass) and audio mode/path, and reuses the
  existing trim/restore-audio/collect steps. The FL2V profile still sends
  `single`.
- `web/music_video_builder/minimax_panel{,_layout,_events}.mjs` and `builder.mjs`
  — the "Experimental: MiniMax H3 REF2VA MoE" checkbox with its experiment note.
- `minimax/settings_payload.py` + `minimax/h3_settings_defaults.json` —
  `experimental_profile` enum gains `ref2va_moe`; `ref2va_moe_backup` defaults to
  `{}`. The two-pass fields already exist.

## Route contracts

Same JSON envelope and status codes as the FL2V routes: 400 for a refused
setting or graph, 503 for a missing/unreachable experiment server.

| Method | Route | Body / params | Returns |
|---|---|---|---|
| POST | `/vrgdg/workflow_runner/build_minimax_h3_ref2va_moe_prompt` | the standard Builder scene payload plus `render_pass: "two_pass"` and `experimental_profile: "ref2va_moe"`. For Input Audio it also carries `audio_path`, `source_start_seconds` and (optionally) `source_duration_seconds` | build result (`prompt`, `timing`, `post_render_trim`, `output_folder`, ...) plus `experimental_profile`, `experiment_note`, `server` (both experts + hashes + audio staging limits), `audio_mode`, `prepared_audio`, `source_audio` (staged isolated path), `two_pass`, `reference_inputs`, `advanced_settings`, `turbo_settings`, `output_prefix`, `output_host_subdir`, `warnings` |
| GET | `/vrgdg/h3_ref2va_moe/health` | — | node/checkpoint/both-expert/LoRA/upscaler verification report for **both** audio modes (the VHS loader and Audio Drive node included), queue counts, `audio_mode: "both"`, `source_audio_staging`, `output_subfolder`, `experts_dir_mounted` |
| POST | `/vrgdg/h3_ref2va_moe/queue` | `{prompt, client_id}` | the isolated server's `{prompt_id, number}`; the graph is re-validated first |
| GET | `/vrgdg/h3_ref2va_moe/history/{prompt_id}` | — | bare history object with production `fullpath` and prefixed `subfolder` on each video output |
| POST | `/vrgdg/h3_ref2va_moe/sync_latents` | `{experimental_profile, project_folder, scene_number}` | atomically copies the completed final + Pass 1 latent pair and sidecars from the isolated output into the original project for take tracking and masked continuation |
| GET | `/vrgdg/h3_ref2va_moe/queue` | — | `{queue_running, queue_pending}` |
| POST | `/vrgdg/h3_ref2va_moe/interrupt` | — | `{ok}` |
| POST | `/vrgdg/h3_ref2va_moe/free_cache` | — | `{ok, prompt_id}`; submits the `H3MoEFreeCache` graph |

The proxy target comes from `VRGDG_H3_MOE_BASE_URL` and must be one of
`http://h3-moe-experiment:8188`, `http://127.0.0.1:8190`,
`http://localhost:8190`. A request cannot redirect it, and it cannot supply a
host path: source audio is staged into the isolated input directory and the graph
receives only that path.

## Source-audio staging

`VHS_LoadAudio` reads a path on the isolated container's filesystem. The Builder
therefore trims the scene excerpt exactly as production does
(`_trim_minimax_h3_audio_context` → `pcm_s16le`, 44.1 kHz, stereo, into
`<project>/minimax_h3_scene_audio/scene_audio_XXXX.wav`) and stages that file:

1. validated locally: `.wav` only, RIFF/WAVE, PCM or float, 1–2 channels,
   8–192 kHz, non-truncated data chunk, ≤24 MiB, ≤180 s;
2. posted to the isolated server's `/upload/image` with `type=input`,
   `subfolder=h3_moe_audio_staging` and a unique `h3_moe_audio_<token>.wav` name
   (ComfyUI writes the bytes without validating the extension, so step 1 is the
   real gate; traversal in the multipart fields is refused by ComfyUI's own
   `commonpath` check);
3. accepted only when the server returns that subfolder and a plain file name;
   the path handed to the graph is
   `/workspace/ComfyUI/input/h3_moe_audio_staging/<name>`, and the queue-time
   validator refuses any other path.

No extra mount is added for this: the experiment still sees only the shared
models (read-only), its own expert directory and its own output directory.
Production mounts that output directory under its output tree for collection;
the production project tree is never mounted into the experiment.

Staged excerpts are left in the container's input directory: ComfyUI has no API
to delete them, and each is scene-sized (~1.5 MB). Prune them with:

```sh
docker exec h3-moe-experiment sh -c 'rm -f /workspace/ComfyUI/input/h3_moe_audio_staging/*.wav'
```

## Output routing

The isolated output is mounted read-only at
`/workspace/ComfyUI/output/h3_int8_moe_experimental`. This profile writes
`output/h3_ref2va_moe/<project>_<hash>/scene_XXXX/MiniMaxH3Ref2VaMoE_2Pass_scene_XXXX_stage2_00001_.mp4`,
so production paths are
`/workspace/ComfyUI/output/h3_int8_moe_experimental/h3_ref2va_moe/...` and the
`/view` subfolder is `h3_int8_moe_experimental/h3_ref2va_moe/...`. Only plain
relative names are accepted.

## Activation

The isolated server is launched with `--disable-smart-memory` and
`--cache-classic` in `docker-compose.h3-experiment.yml`. The two-pass graph has
separate dynamic model clones; ComfyUI's normal dynamic-memory path deliberately
retains earlier dynamic models, and the first Full HD attempt aborted when Pass 2
requested another 19,995 MB staging with the upscaler and VAEs still cached.
Aggressive offload lets those models leave VRAM between phases.

Classic intermediate caching is also required for a real expert release. The
default RAM-pressure cache retained the `H3MoEApply` model outputs after
`H3MoEFreeCache` cleared its dictionary, so those model objects still referenced
the experts and the next scene reused them. Classic caching evicts those outputs
on the free prompt. An apply → free → apply → free lifecycle test confirmed no
cached apply nodes on the second apply and two expert files released on both
free prompts.

These settings are isolated to the MoE experiment and do not change the
production server's launch flags. They are not, by themselves, evidence that
every output resolution fits.

On ComfyUI 0.45 the native H3 latent-upscaler loader chooses its own device and
precision and ignores the node's `device` / `precision` inputs. Consequently,
`latent_upscaler_device: "cpu"` is not a memory workaround on this server.

Apply the isolated launch configuration with:

```sh
cd /home/shaun/Code/ai-video-builder
docker compose -f docker-compose.h3-experiment.yml up -d --force-recreate h3-moe-experiment
```

The routes are imported when ComfyUI starts, so the production container must be
restarted once after this change (the fork is mounted; a restart re-imports the
module):

```sh
cd /home/shaun/Code/ai-video-builder
docker compose -f docker-compose.builder.yml up -d --force-recreate comfyui-builder
docker exec comfyui-builder curl -s http://localhost:8188/vrgdg/h3_ref2va_moe/health
```

The health route must return `ok: true` with both expert hashes verified. The
first call after a restart computes the two expert sha256 values once (the
cache is in the container's temp directory), so allow a minute or two for it.

## Tests

```sh
cd comfyui-vrgamedevgirl-fork
python3 -m pytest tests/test_minimax_ref2va_moe.py tests/test_minimax_h3_int8_moe.py -q
node tests/minimax_ref2va_moe.cjs
```

Covered: exact two-pass graph contract for **both** audio modes (Built-in: Pass 1
`LTXVAudioVAEDecode` → final container; Input: `VHS_LoadAudio` →
`VRGDG_MiniMaxH3AudioDrive` → sampler latent, `ref_audio_0`, final mux, no node
19), the Input graph's audio wiring compared node-for-node with the production
`minimax_audio_driven_builder_latent_upscale_2pass_api.json`, the production
timing/warm-up/pad rules (`source_start_seconds`, probed duration, pad only for
Built-in or a masked continuation at Scene 2+), Pass 1/Pass 2 structure and the
`_stage2` output prefix, both expert identities (base/layers/experts/
`extra_loras`/sha256) and refusals, the production masked-continuation rule run
against both graphs (Input → `include_audio=False` on both apply nodes; Built-in
→ Pass 1 keeps audio), the production continuation/latent-save patches, every
refusal above, source-audio staging (valid WAV, unique name, own subfolder,
non-WAV/renamed payload/surround/truncated/oversize/over-duration/traversal/
unexpected-subfolder/HTTP failure), queue-time graph validation (swapped experts,
Pass 1 sampling the Turbo model, swapped LoRA/strength, project path in
`audio_file`, both audio paths at once, single-pass and FL2V graphs, production
2-pass graph), output/history routing and traversal, profile exclusivity,
settings twin, and standard-path non-regression.

Frontend (`tests/minimax_ref2va_moe.cjs`): the profile keeps the scene's
`audio_mode` (both directions), the preflight accepts Built-in without a track
and Input Audio only with one, the backup/restore contract, exclusivity with
FL2V, and the render path's route selection.

The synchronization tests also cover nested projects, incomplete/mismatched
latent pairs, preservation of the previous take on failure, profile refusal,
and projects outside the output root. The original continuation and latent-take
suites run inside the Builder container because they require PyTorch.

## Live verification

The earliest runs below used `audio_mode: built_in_audio`, which the profile
forced at the time, so their audio was generated by MiniMax rather than the
project's track. The later Input Audio runs are identified explicitly and use
the production Audio Drive path with the actual project track.

- `GET /vrgdg/h3_ref2va_moe/health` returns `ok: true` with both expected expert
  hashes on the real isolated server.
- Prompt `05c93e68-b1a5-45a7-b65e-f59dfa72b50a` completed the real 2 Pass graph:
  the logs show 20/20 Pass 1 steps, the learned latent upscale, and 2/2 Pass 2
  steps. Execution took 396.40 seconds with `--disable-smart-memory` on the
  isolated server.
- Output: `h3_ref2va_moe/Ref2VaMoEIntegrationSmoke_7336cd7f/scene_0001/MiniMaxH3Ref2VaMoE_2Pass_scene_0001_stage2_00001-audio.mp4`.
  ffprobe verified H.264, 864x480, 124 frames, exactly 24 fps, and stereo AAC at
  32 kHz. Frames 0 / 62 / 123 preserve the reference setting and include the
  requested final head turn; no obvious gross distortion was found in those
  samples. Full-motion stability and audio quality were not assessed.
- Cache-release prompt `e49a3414-9d1d-4cce-b2b4-c98e35ccf999` succeeded and the
  log confirms both cached expert files were released.
- The real `sync_latents` route copied the final and Pass 1 files plus sidecars
  into the original project and accepted their same-take metadata.
- Scene 2 prompt `59bf168a-c3dc-4af2-a989-484cfe351d21` used the real Scene 1
  final and Pass 1 latents with 39-frame Latent Continuation Masked. Both
  continuation nodes protected 12 predecessor tokens, both samplers completed
  20/20 and 2/2, and the raw 175-frame output trimmed/collected to exactly 124
  frames at 864x480 / 24 fps with stereo 32 kHz audio. The collected files are
  `rendered_scene_videos/video_0001-audio.mp4` and `video_0002-audio.mp4` in the
  disposable smoke project.
- Native-resolution outgoing/incoming frames and assembled frames 122-125 were
  inspected. Independent vision review PASSed the sampled 123 -> 124 seam: no
  real reframe or content discontinuity, with only subtle exposure/tint drift.
  This is not a full-motion playback review. Measured loudness was -53.2 LUFS
  for Scene 1 and -52.4 LUFS for Scene 2; audio was not auditioned.
- With `--cache-classic`, a separate apply → free → apply → free lifecycle test
  had no execution-cached apply nodes on the second apply and logged two expert
  files released on both free prompts.
- Input Audio prompt `42412c22-aa8c-40b2-8bc3-60ecea09196a` used the actual
  project track through `VHS_LoadAudio` → `VRGDG_MiniMaxH3AudioDrive`, with the
  locked AV latent feeding Pass 1 and the untouched source AUDIO feeding the
  final container. The raw stage-2 audio is stereo 44.1 kHz and matches the
  source excerpt with normalized correlation **0.9941 at 0.000 s offset**;
  collected/restored audio correlation is **0.9993**. Raw loudness was -26.4
  LUFS. Video is 864x480, 124 frames at 24 fps.
- Input Audio + masked continuation prompt
  `4256b98b-ada4-4498-a73f-097c92f9af0d` loaded the real predecessor latents,
  set `include_audio=False` on both continuation nodes, and used the next track
  excerpt (prepared start 3.541 s, duration 7.291655 s for the 39-frame head plus
  scene and alignment). Raw audio correlation is **0.9952 at 0.000 s offset**.
  The 175-frame raw clip trimmed/collected to 124 frames; sampled seam frames are
  coherent. Both cache releases completed.

The earlier failed prompt `b4cbb61f-770f-41b4-8e33-20dce4b6170e` accidentally
used the 1920x1080 default while the smoke assertions expected 864x480. The
successful retry changed both the output size and the isolated memory flag, so
it does not isolate the crash's root cause. **Full HD is not verified.**

## Remaining live verification

1. **Staging refusals on the real server.** An empty/missing audio path, a
   non-WAV/oversize excerpt and a scene with no track must fail before queueing
   with the documented messages. Valid WAV staging was confirmed live; the
   negative cases currently have automated coverage but not live HTTP coverage.
2. Review full motion, lip sync and audio, and A/B the same scene against the
   production w6a8 2 Pass before treating MoE as a final-quality replacement.
   Waveform correlation proves the source track is present, not lip-sync quality.
3. Test 1920x1080 separately; do not infer it from the 864x480 pass.
4. Confirm cancellation interrupts the isolated server and leaves no queue entry.
5. Multi-reference (2+) and `ref_image_size: max`: run one scene each before
   presenting them as usable.
