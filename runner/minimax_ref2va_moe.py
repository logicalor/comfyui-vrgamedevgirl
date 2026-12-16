"""Opt-in experimental MiniMax H3 REF2VA INT8 MoE two-pass render profile.

This runs the same **2 Pass** structure as the production MiniMax H3 learned-latent
two-pass graph (``_build_minimax_h3_2pass_api_prompt``), on the isolated
``h3-moe-experiment`` container (port 8190), with the REF2VA INT8 checkpoint and
the H3 MoE experts.

The production 2 Pass it preserves:

    Pass 1  base model, full denoise (20 steps by default), no LoRA
      -> MiniMaxH3AVLatentSeparateT8
      -> VRGDG_MiniMaxH3LearnedLatentUpscale (scale 2.0 by default)
      -> VRGDG_MiniMaxH3ReplaceUpscaledVideoLatent
    Pass 2  same model + the REF2V 4-step Turbo LoRA, denoise 0.2 (2 steps by default)
      -> VAEDecode -> final resize -> VHS_VideoCombine

Audio, two modes, both the production 2 Pass behaviour:

* ``built_in_audio`` — MiniMax generates the scene audio with Pass 1, it is
  carried through Pass 2 and decoded once by ``LTXVAudioVAEDecode``.
* ``input_audio`` (the music-video default) — the scene's source track drives
  generation. ``VHS_LoadAudio`` reads the exact scene excerpt the Builder
  trimmed, ``VRGDG_MiniMaxH3AudioDrive`` encodes it into the joint AV latent with
  a zero-denoise mask, the same AUDIO is exposed as ``ref_audio_0`` for
  ``<Audio 1>``, and it is muxed unchanged into the final container. Only the
  model/loader nodes differ from
  ``minimax_audio_driven_builder_latent_upscale_2pass_api.json``.

The isolated container cannot read a project path, so the trimmed PCM WAV is
validated and staged into the isolated server's input directory through the
existing proxy (see ``h3_moe_proxy.upload_audio``); the graph only ever receives
a path inside that staging subfolder.

Why this profile needs **two** expert files
-------------------------------------------
``H3MoEApply`` replaces the FFN of blocks 15-34 with MoE experts, and the
upstream node documents that a LoRA whose deltas target ``mlp.fc1``/``mlp.fc2``
of those blocks then has nothing to patch. The production 2 Pass uses the
REF2V 4-step Turbo LoRA on Pass 2 only. Applying that LoRA after the MoE would
silently lose its FFN contribution in the 20 MoE blocks, so it is not a faithful
2 Pass.

Instead:

* ``PASS1_EXPERT_FILE`` is the existing non-Turbo REF2VA MoE expert (Agnes
  ``step-60`` merged only). It is the correct artifact for Pass 1's full denoise.
* ``PASS2_EXPERT_FILE`` is built from the same base, init and ``step-60`` with
  the REF2V 4-step Turbo LoRA folded into the experts by the upstream converter
  (``--extra-lora ...:1``). This mirrors the FL2V MoE profile, whose expert has
  the 8-step Turbo LoRA baked in. The Turbo LoRA is still loaded as a normal
  LoRA for its attention deltas.

The exact build command is in ``docs/MINIMAX_H3_REF2VA_MOE.md`` and in the
error this module raises when the Pass 2 expert is missing. Nothing is
substituted: a missing or different expert, LoRA, checkpoint or VAE is refused
with the fix in the message.

The graph template is
``Workflows/UsedForUIDoNotTouch/minimax_h3_ref2va_moe_2pass_experimental_api.json``.
"""

import copy
import hashlib
import json
import os
import random
import re
import shutil
import tempfile

from . import h3_moe_proxy
from . import h3_moe_shared
from .api_graph import _fall_back_from_unavailable_rtx_vsr, _load_api_template, _set_api_input
from .minimax_chunked_pass2 import apply_chunked_pass2
from .minimax_inputs import (
    _MINIMAX_H3_ASPECT_RATIOS,
    _minimax_h3_image_paths,
    _probe_media_duration_seconds,
    _trim_minimax_h3_audio_context,
)
from .minimax_patches import (
    _minimax_h3_cooldown_frames,
    _minimax_h3_effective_warmup_frames,
    _minimax_h3_latent_continuation_mode,
    _patch_minimax_h3_latent_continuation,
    _patch_minimax_h3_save_latent,
)
from .paths import _bool_payload, _first_payload_value, _float_payload, _int_payload
from ..minimax.latent_manager import calculate_minimax_h3_timing

PROFILE_ID = "h3_ref2va_moe_experimental"
PROFILE_VALUE = "ref2va_moe"
PROFILE_LABEL = "MiniMax H3 REF2VA MoE 2 Pass (experimental, isolated server)"

CHECKPOINT_NAME = "minimax_h3_ref2va_pruned_int8_convrot.safetensors"
CHECKPOINT_BASENAME = "minimax_h3_ref2va_pruned_int8_convrot.safetensors"

# Pass 1: the existing non-Turbo REF2VA MoE expert (Agnes step-60 merged only).
PASS1_EXPERT_FILE = "h3_moe_minimax-h3_ref2va_pruned_int8_convrot.safetensors"
PASS1_EXPERT_SHA256 = "3675595668141ae648bc9db81cecbeba13bc9f7876e064f5b9efb92417c132da"

# Pass 2: the same expert with the REF2V 4-step Turbo LoRA folded in at strength
# 1.0 (built with h3_moe_convert.py --extra-lora <turbo>:1). Its sha256 is pinned
# below; a different file is refused.
PASS2_EXPERT_FILE = "h3_moe_int8_ref2va_turbo4.safetensors"
PASS2_EXPERT_SHA256 = "29c8026bde21a54980732c1488425d5ce3013c96343a87b227c90677c05ae376"

TURBO_LORA_NAME = "Minimax-H3/minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors"
TURBO_LORA_BASENAME = "minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors"
# Never used by this profile; named so a mixed-up expert/LoRA gets a clear refusal.
FL2V_TURBO_LORA_BASENAME = "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors"

CLIP_NAME = "Minimax-H3/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
VIDEO_VAE_NAME = "minimax_h3_video_vae_int8_convrot.safetensors"
AUDIO_VAE_NAME = "Minimax-H3/minimax_h3_audio_vae_fp32.safetensors"
AUDIO_VAE_BASENAME = "minimax_h3_audio_vae_fp32.safetensors"
LATENT_UPSCALER_NAME = "minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors"

EXPERT_EXPECTED_LAYERS = "15-34"
EXPERT_EXPECTED_EXPERTS = "8"
EXPERT_EXPECTED_BASE = CHECKPOINT_BASENAME

# Production 2 Pass defaults (minimax/h3_settings_defaults.json). Scene settings
# override every one of them; nothing is hardcoded into the graph.
PASS1_STEPS = 20
PASS2_STEPS = 2
PASS1_DENOISE = 1.0
PASS2_DENOISE = 0.2
SAMPLER_NAME = "res_multistep"
SCHEDULER = "simple"
LATENT_SCALE = 2.0
FINAL_WIDTH = 1920
FINAL_HEIGHT = 1080
FPS = 24.0
MAX_REFERENCE_IMAGES = 9

# The only frame size the REF2VA MoE experiment has been reviewed at. Other sizes
# are scene-driven and allowed, but reported, never presented as tested.
VERIFIED_FRAME_SIZE = (864, 480)

OUTPUT_SUBDIR = "h3_ref2va_moe"
TEMPLATE_FILENAME = "minimax_h3_ref2va_moe_2pass_experimental_api.json"

# The classes both audio variants of the two-pass template use. Continuation and
# latent-save patches add theirs at build time; they are allowed too so a
# continuation scene validates. The audio path differs per mode, below.
TEMPLATE_CLASSES = {
    "MiniMaxH3INT8FastLoader", "H3MoEApply", "LoraLoaderBypassModelOnly", "CLIPLoader", "VAELoader",
    "VRGDG_MiniMaxH3ReferenceMediaFromPaths", "MiniMaxH3ReferenceToVideo",
    "PrimitiveInt", "PrimitiveFloat", "PrimitiveStringMultiline", "ComfyMathExpression", "RandomNoise",
    "BasicScheduler", "KSamplerSelect", "BasicGuider", "SamplerCustomAdvanced",
    "MiniMaxH3AVLatentSeparateT8", "VRGDG_MiniMaxH3LearnedLatentUpscale",
    "VRGDG_MiniMaxH3LatentUpscaleModelLoader", "VRGDG_MiniMaxH3ReplaceUpscaledVideoLatent",
    "VAEDecode", "ImageResizeKJv2", "VHS_VideoCombine",
}
# Built-in audio: Pass 1's joint AV latent is decoded once by LTXVAudioVAEDecode.
NATIVE_AUDIO_CLASSES = {"LTXVAudioVAEDecode"}
# Source audio (Audio Drive): VHS_LoadAudio supplies the track and
# VRGDG_MiniMaxH3AudioDrive locks it into the Pass 1 latent.
SOURCE_AUDIO_CLASSES = {"VHS_LoadAudio", "VRGDG_MiniMaxH3AudioDrive"}
AUDIO_MODE_CLASSES = {
    "built_in_audio": NATIVE_AUDIO_CLASSES,
    "input_audio": SOURCE_AUDIO_CLASSES,
}
REQUIRED_CLASSES = {
    mode: TEMPLATE_CLASSES | classes for mode, classes in AUDIO_MODE_CLASSES.items()
}
ALL_REQUIRED_CLASSES = TEMPLATE_CLASSES | NATIVE_AUDIO_CLASSES | SOURCE_AUDIO_CLASSES
PATCH_CLASSES = {
    "VRGDG_MiniMaxH3LoadLatent", "VRGDG_MiniMaxH3ApplyMaskedContinuation", "VRGDG_MiniMaxH3SaveLatent",
}
# Sage Attention is applied as KJNodes patch nodes, not as a loader input:
# MiniMaxH3INT8FastLoader has no sage field. One patch is inserted after the last
# model patch of each pass, because H3MoEApply and the LoRA loader both clone the
# model and only a patch installed downstream of them is on the branch that pass
# actually samples. `disabled` inserts nothing, so the graph is unchanged.
SAGE_PATCH_CLASS = "PathchSageAttentionKJ"
PASS1_SAGE_NODE_ID = "230"
PASS2_SAGE_NODE_ID = "231"
SAGE_ATTENTION_MODES = ("auto", "disabled")
# The sampler-side model consumers of each pass. Pass 1 is fed by the non-Turbo
# MoE clone, Pass 2 by the Turbo LoRA clone; the inserted patch takes the place of
# that producer for every consumer of the pass.
PASS1_MODEL_CONSUMERS = ("124", "126")
PASS2_MODEL_CONSUMERS = ("192", "193")
PASS2_UPSTREAM_CLASS = "LoraLoaderBypassModelOnly"
PASS1_UPSTREAM_CLASS = "H3MoEApply"
CHUNK_CLASS = "VRGDG_MiniMaxH3ChunkedPass2"
WHOLE_PASS2_CLASSES = {
    "MiniMaxH3AVLatentSeparateT8", "VRGDG_MiniMaxH3LearnedLatentUpscale",
    "VRGDG_MiniMaxH3ReplaceUpscaledVideoLatent",
}

# Node IDs of the production input-audio 2 Pass template
# (Workflows/UsedForUIDoNotTouch/minimax_audio_driven_builder_latent_upscale_2pass_api.json).
NATIVE_AUDIO_NODE_ID = "19"
SOURCE_AUDIO_NODE_ID = "171"
AUDIO_DRIVE_NODE_ID = "172"
PASS1_SAMPLER_NODE_ID = "125"
CONDITIONING_NODE_ID = "136"
FINAL_CONTAINER_NODE_ID = "142"
AUDIO_VAE_NODE_ID = "120"

# Nodes the continuation patch and the latent save need, checked before queueing.
CONTINUATION_CLASSES = {
    "VRGDG_MiniMaxH3LoadLatent", "VRGDG_MiniMaxH3ApplyMaskedContinuation", "VRGDG_MiniMaxH3SaveLatent",
}

EXPERIMENT_NOTE = (
    "REF2VA MoE now renders the production 2 Pass structure: Pass 1 full denoise on the non-Turbo expert, "
    "learned latent upscale, Pass 2 refinement on a Turbo4-folded expert plus the REF2V 4-step Turbo LoRA. "
    "Both Built-in MiniMax audio and Input Audio (the production Audio Drive graph) are supported, and the "
    "scene's own audio mode is kept. It is a new experimental configuration; review the clip before relying on it."
)

FREE_CACHE_PROMPT = {
    "1": {"class_type": "RandomNoise", "inputs": {"noise_seed": 42}},
    "2": {"class_type": "H3MoEFreeCache", "inputs": {"anything": ["1", 0]}},
    "3": {"class_type": "PreviewAny", "inputs": {"source": ["2", 0]}},
}

PASS2_BUILD_HINT = (
    "Build it once on the isolated experiment server (CPU is fine and avoids evicting the\n"
    "production model from VRAM; roughly 5-8 minutes, ~17 GB):\n"
    "  docker exec h3-moe-experiment bash -lc 'cd /workspace/ComfyUI/custom_nodes/ComfyUI-H3-MoE && "
    "python3 h3_moe_convert.py "
    "--base /workspace/ComfyUI/models/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors "
    "--init /experiment/h3_moe/init.json --lora /experiment/h3_moe/step-60.safetensors "
    "--extra-lora /workspace/ComfyUI/models/loras/Minimax-H3/"
    f"{TURBO_LORA_BASENAME}:1 --first 15 --last 34 --device cpu "
    f"--out /experiment/h3_moe/{PASS2_EXPERT_FILE}'\n"
    "Then copy its sha256 into runner/minimax_ref2va_moe.py (PASS2_EXPERT_SHA256)."
)


def template_path():
    return os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "Workflows",
        "UsedForUIDoNotTouch",
        TEMPLATE_FILENAME,
    )


# ---------------------------------------------------------------------------
# Request validation: the production 2 Pass configuration only.
# ---------------------------------------------------------------------------

def _basename(value):
    return os.path.basename(str(value or "").strip().replace("\\", "/"))


def _same_model_name(value, expected):
    text = str(value or "").strip()
    if not text:
        return True
    return text == expected or _basename(text) == _basename(expected)


def _safe_number(value, fallback):
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(fallback)


def _as_list(value):
    """Coerce a list-like payload value (list, JSON text or one-per-line) to a list."""
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, dict):
        return list(value.values())
    text = str(value).strip()
    if not text:
        return []
    try:
        parsed = json.loads(text)
    except ValueError:
        parsed = None
    if isinstance(parsed, list):
        return parsed
    return [line.strip() for line in text.splitlines() if line.strip()]


def _continuity_mode(payload):
    """The continuation mode the production patch will apply (off or masked)."""
    return _minimax_h3_latent_continuation_mode(payload)


def _seed_value(payload, key, default):
    try:
        value = int(payload.get(key, default))
    except Exception:
        value = int(default)
    if value < 0:
        value = random.randrange(0, 0xFFFFFFFFFFFFFFFF + 1)
    return min(max(0, value), 0xFFFFFFFFFFFFFFFF)


def _normalize_audio_mode(payload):
    """The audio mode the caller chose, using the production normalization.

    Mirrors ``runner/minimax_workflows.py``: any built-in/native/generated
    spelling means built-in MiniMax audio, everything else (including the
    default) means the caller's own source track. The profile never flips one
    choice into the other.
    """
    raw = str(payload.get("audio_mode") or payload.get("audioMode") or "input_audio")
    normalized = raw.strip().lower().replace("-", "_").replace(" ", "_")
    return (
        "built_in_audio"
        if normalized in {"built_in_audio", "native_audio", "generated_audio"}
        else "input_audio"
    )


def _reject_unsupported(payload):
    """Raise ValueError listing every setting this profile cannot honour."""
    problems = []

    def reject(condition, message):
        if condition:
            problems.append(message)

    profile = str(payload.get("experimental_profile") or "").strip().lower()
    if profile == "int8_moe":
        problems.append(
            "This is the REF2VA MoE profile, not the FL2V INT8 MoE profile. Turn the FL2V INT8 MoE "
            "experimental profile off (they are mutually exclusive) and keep REF2VA MoE selected."
        )
    elif profile != PROFILE_VALUE:
        problems.append(
            f"experimental_profile {profile!r} is not this profile. Select REF2VA MoE (experimental) "
            "in the Video Builder, which sends experimental_profile='ref2va_moe'. Nothing else is substituted."
        )

    video_mode = str(payload.get("video_mode") or payload.get("mode") or "reference_to_video")
    video_mode = video_mode.strip().lower().replace("-", "_").replace(" ", "_")
    reject(
        video_mode != "reference_to_video",
        f"video_mode {video_mode!r} is not supported. The REF2VA MoE profile is Reference to Video only "
        "(reference images, not a first frame).",
    )

    pipeline = str(payload.get("pipeline") or "standard").strip().lower()
    reject(
        pipeline not in {"", "standard"},
        f"pipeline {pipeline!r} is not supported. Switch the project back to the Standard pipeline; "
        "RefMod was not part of this experiment.",
    )
    reject(
        bool(_as_list(payload.get("refmod_references"))),
        "RefMod references are not supported. This profile builds its reference conditioning only from scene images.",
    )

    requested_pass = str(payload.get("render_pass") or "two_pass").strip().lower()
    reject(
        requested_pass != "two_pass",
        f"render_pass {requested_pass!r} is not supported. This profile is the production 2 Pass path: "
        "Pass 1 generates at low resolution, then the learned latent upscale and Pass 2 refine it. Set the "
        "render pass to 2 Pass.",
    )

    continuity = _continuity_mode(payload)
    reject(
        continuity not in {"", "off", "latent_continuation_masked"},
        f"continuity_mode {continuity!r} is not supported. Use Off or Latent Continuation Masked; the "
        "production 2 Pass continuation patch is applied unchanged for the masked mode.",
    )

    # Both audio modes are the production behaviour: Built-in MiniMax audio, or
    # the scene's own track through the Audio Drive graph. The caller's choice is
    # preserved; an input-audio scene must actually name a track.
    audio_mode = _normalize_audio_mode(payload)
    source_audio = str(_first_payload_value(payload, "audio_path", "source_audio_path", default="") or "").strip()
    reject(
        audio_mode == "input_audio" and not source_audio,
        "Audio mode is Input Audio, but no source audio path was supplied. Load or select the project/scene "
        "audio for this render, or set the scene's Audio mode to Built-in MiniMax Audio.",
    )

    reject(
        _bool_payload(payload, "use_loras", False) and bool([
            item for item in (payload.get("loras") if isinstance(payload.get("loras"), list) else [])
            if isinstance(item, dict) and str(item.get("name") or "").strip() not in {"", "[none]"}
        ]),
        "Optional MiniMax LoRAs are not supported. Their FFN deltas for blocks 15-34 cannot patch the MoE "
        "experts, so the profile refuses them instead of rendering a different result.",
    )
    reject(_bool_payload(payload, "use_dmad", False), "DMAD sampling is not supported by the REF2VA MoE profile.")
    reject(
        _bool_payload(payload, "sigma_pass1_enabled", False) or _bool_payload(payload, "sigma_pass2_enabled", False),
        "Sigma shift is not supported by the REF2VA MoE profile.",
    )
    for key, label in (
        ("use_te_speed", "TE-Speed"),
        ("pass1_use_te_speed", "Pass 1 TE-Speed"),
        ("pass2_use_te_speed", "Pass 2 TE-Speed"),
        ("two_pass_use_te_speed", "Two-pass TE-Speed"),
        ("use_feedforward", "Feedforward"),
        ("pass1_use_feedforward", "Pass 1 feedforward"),
        ("pass2_use_feedforward", "Pass 2 feedforward"),
        ("two_pass_use_feedforward", "Two-pass feedforward"),
        ("use_block_sparse_attention", "Block-sparse attention"),
        ("pass1_use_block_sparse_attention", "Pass 1 block-sparse attention"),
        ("pass2_use_block_sparse_attention", "Pass 2 block-sparse attention"),
        ("two_pass_use_block_sparse_attention", "Two-pass block-sparse attention"),
        ("use_fast_vae_decode", "Fast VAE decode"),
        ("two_pass_use_fast_vae_decode", "Two-pass fast VAE decode"),
        ("use_memory_efficient_sage_attention", "Memory-efficient Sage Attention"),
    ):
        reject(_bool_payload(payload, key, False), f"{label} is not part of the REF2VA MoE graph; turn it off.")
    reject(
        _bool_payload(payload, "two_pass_low_vram_h3", False),
        "Low-VRAM H3 two-pass is not supported by the REF2VA MoE profile; it rewrites the graph with a "
        "different upscale/refinement tail that has not been validated with the MoE experts.",
    )
    # Sage Attention is applied as KJNodes patches after each pass's model chain, so
    # it is supported here for auto/disabled only. The other KJ modes are refused
    # rather than silently coerced: they have not been verified against the MoE
    # experts, and a silent substitution would change the numerics being compared.
    sage_attention = str(payload.get("sage_attention") or "auto").strip().lower() or "auto"
    reject(
        sage_attention not in SAGE_ATTENTION_MODES,
        f"sage_attention {sage_attention!r} is not supported by the REF2VA MoE profile. Use "
        f"{' or '.join(SAGE_ATTENTION_MODES)}; the other KJ modes have not been verified with the MoE experts.",
    )
    pass2_chunking = str(payload.get("pass2_chunking") or "off").strip().lower() or "off"
    reject(
        pass2_chunking not in {"off", "auto"},
        f"pass2_chunking {pass2_chunking!r} is not supported. Use 'auto' or 'off'.",
    )
    pass2_chunking_min_seconds = _float_payload(payload, "pass2_chunking_min_seconds", 8.0, 1.0, 15.0)

    reject(
        bool(str(payload.get("last_frame_path") or "").strip()),
        "A last-frame image is not supported. The REF2VA MoE profile conditions on reference images only.",
    )
    reject(
        bool(_as_list(payload.get("video_references"))),
        "Video references are not supported by the REF2VA MoE profile. Use reference images only.",
    )

    ref_image_size = str(payload.get("ref_image_size") or "match").strip().lower()
    reject(
        ref_image_size not in {"match", "max"},
        f"ref_image_size {ref_image_size!r} is not supported. Use 'match' (default) or 'max'.",
    )

    # Pass 1 and Pass 2 still come from the scene, exactly like the standard 2 Pass.
    pass1_steps = _int_payload(payload, "pass1_steps", PASS1_STEPS, 1, 1000)
    pass2_steps = _int_payload(payload, "pass2_steps", PASS2_STEPS, 1, 1000)
    pass1_denoise = _float_payload(payload, "pass1_denoise", PASS1_DENOISE, 0.0, 1.0)
    pass2_denoise = _float_payload(payload, "pass2_denoise", PASS2_DENOISE, 0.0, 1.0)
    pass1_sampler = str(payload.get("pass1_sampler_name") or SAMPLER_NAME).strip() or SAMPLER_NAME
    pass2_sampler = str(payload.get("pass2_sampler_name") or SAMPLER_NAME).strip() or SAMPLER_NAME
    pass1_scheduler = str(payload.get("pass1_scheduler") or SCHEDULER).strip() or SCHEDULER
    pass2_scheduler = str(payload.get("pass2_scheduler") or SCHEDULER).strip() or SCHEDULER

    lora_name = str(_first_payload_value(payload, "two_pass_lora_name", "pass2_lora_name", default="") or "").strip()
    lora_basename = _basename(lora_name)
    reject(
        not lora_basename or lora_basename == "[none]",
        "The REF2V 4-step Turbo LoRA is required by the 2 Pass path. Select "
        f"{TURBO_LORA_NAME} (or the scene's installed copy).",
    )
    reject(
        bool(lora_basename) and lora_basename != TURBO_LORA_BASENAME,
        f"The two-pass LoRA {lora_name!r} is not the REF2V 4-step Turbo LoRA {TURBO_LORA_BASENAME!r}. "
        "The Pass 2 expert is built with that exact LoRA folded in at strength 1.0.",
    )
    lora_strength = _float_payload(payload, "two_pass_lora_strength", 1.0, -10.0, 10.0)
    reject(
        abs(lora_strength - 1.0) > 1e-6,
        f"two_pass_lora_strength {lora_strength!r} is not supported. The Pass 2 expert has the Turbo LoRA baked "
        "in at strength 1.0; change the weight only by rebuilding the expert.",
    )

    for key, expected, label in (
        ("diffusion_model_name", CHECKPOINT_NAME, "diffusion model"),
        ("clip_name", CLIP_NAME, "text encoder"),
        ("video_vae_name", VIDEO_VAE_NAME, "video VAE"),
        ("audio_vae_name", AUDIO_VAE_NAME, "audio VAE"),
        ("latent_upscaler_name", LATENT_UPSCALER_NAME, "latent upscaler"),
    ):
        value = str(payload.get(key) or "").strip()
        reject(
            not _same_model_name(value, expected),
            f"The {label} {value!r} is not the REF2VA MoE file {expected!r}. "
            "The experimental profile never swaps in a different model or loader; select the verified file.",
        )

    if problems:
        raise ValueError(
            f"{PROFILE_LABEL} cannot render these settings:\n- " + "\n- ".join(problems)
            + "\nNothing was queued and the FL2V MoE or standard w6a8 graph was not used as a fallback."
        )
    return {
        "video_mode": video_mode,
        "audio_mode": audio_mode,
        "pipeline": "standard",
        "render_pass": "two_pass",
        "continuity_mode": continuity or "off",
        "sage_attention": sage_attention,
        "ref_image_size": ref_image_size,
        "pass2_chunking": pass2_chunking,
        "pass2_chunking_min_seconds": pass2_chunking_min_seconds,
        "pass1_steps": pass1_steps,
        "pass2_steps": pass2_steps,
        "pass1_denoise": pass1_denoise,
        "pass2_denoise": pass2_denoise,
        "pass1_sampler": pass1_sampler,
        "pass2_sampler": pass2_sampler,
        "pass1_scheduler": pass1_scheduler,
        "pass2_scheduler": pass2_scheduler,
        "lora_name": TURBO_LORA_NAME,
        "lora_strength": lora_strength,
    }


# ---------------------------------------------------------------------------
# Server and expert validation, before anything is queued.
# ---------------------------------------------------------------------------

def _required_combo(node_info, input_name):
    try:
        value = node_info["input"]["required"][input_name]
        return list(value[0]) if isinstance(value, (list, tuple)) and value else []
    except (KeyError, TypeError, IndexError):
        return []


def _enum_has(choices, name):
    return any(_basename(choice) == _basename(name) for choice in choices)


def verify_server(node_info_provider=None, expert_dir=None, expected_pass1_sha256=None,
                  expected_pass2_sha256=None, audio_mode=None, require_chunked_pass2=False,
                  sage_attention=None):
    """Check the isolated server has the exact nodes, models and both experts.

    ``audio_mode`` narrows the required node set to the graph that will be
    queued (Built-in audio decodes Pass 1's audio; Input audio needs the VHS
    loader and the Audio Drive node). ``None`` requires every node either graph
    can use, which is what the health probe reports.

    Both experts are hashed before anything is queued (cached by size/mtime), so a
    partial download or a different build fails with the fix in the message and
    nothing is staged on the isolated server.
    """
    provider = node_info_provider or (lambda: h3_moe_proxy.object_info())
    info = provider()
    if not isinstance(info, dict) or not info:
        raise h3_moe_proxy.H3MoEUnavailable(
            "The isolated H3 server returned no node definitions. Restart the experiment container and try again."
        )

    if audio_mode in REQUIRED_CLASSES:
        required = REQUIRED_CLASSES[audio_mode]
        audio_note = f" for audio_mode={audio_mode!r}"
    else:
        required = ALL_REQUIRED_CLASSES
        audio_note = " for built-in and source audio"
    if require_chunked_pass2:
        required = required | {CHUNK_CLASS}
    missing = sorted((required | CONTINUATION_CLASSES) - set(info))
    if missing:
        raise h3_moe_proxy.H3MoEUnavailable(
            f"The isolated H3 server is missing the experimental nodes this profile needs{audio_note}: "
            + ", ".join(missing)
            + ".\nThese nodes exist only in the experiment image (docker-compose.h3-experiment.yml). "
            "They are not installed in the production server and must not be installed there."
        )

    sage_mode = str(sage_attention or "").strip().lower()
    if sage_mode == "auto":
        patch_info = info.get(SAGE_PATCH_CLASS)
        if not isinstance(patch_info, dict):
            raise h3_moe_proxy.H3MoEUnavailable(
                "The isolated H3 server does not provide the KJNodes Patch Sage Attention node "
                f"({SAGE_PATCH_CLASS}), so sage_attention 'auto' cannot be applied to the REF2VA MoE graph.\n"
                "Set the project's Sage Attention to disabled, or update the isolated image's KJNodes."
            )
        modes = [str(mode).strip().lower() for mode in _required_combo(patch_info, "sage_attention")]
        if modes and "auto" not in modes:
            raise h3_moe_proxy.H3MoEUnavailable(
                f"The isolated H3 server's {SAGE_PATCH_CLASS} does not offer the 'auto' mode "
                f"(available: {', '.join(modes) or '(none)'})."
            )

    checkpoints = _required_combo(info.get("MiniMaxH3INT8FastLoader") or {}, "unet_name")
    if not _enum_has(checkpoints, CHECKPOINT_NAME):
        raise h3_moe_proxy.H3MoEUnavailable(
            f"The REF2VA INT8 checkpoint {CHECKPOINT_NAME!r} is not on the isolated server.\n"
            f"Available: {', '.join(checkpoints) or '(none)'}.\n"
            "This expert only works with that exact checkpoint; nothing was substituted."
        )

    experts = _required_combo(info.get("H3MoEApply") or {}, "experts_file")
    for expert_file, label in ((PASS1_EXPERT_FILE, "Pass 1"), (PASS2_EXPERT_FILE, "Pass 2")):
        if not _enum_has(experts, expert_file):
            extra = f"\n{PASS2_BUILD_HINT}" if expert_file == PASS2_EXPERT_FILE else ""
            raise h3_moe_proxy.H3MoEUnavailable(
                f"The {label} MoE expert {expert_file!r} is not in the isolated expert directory.\n"
                f"Available: {', '.join(experts) or '(none)'}.\n"
                "Place the exact file in VRGDG_H3_MOE_EXPERTS_DIR; the Builder never copies or "
                f"builds an expert automatically.{extra}"
            )

    loras = _required_combo(info.get("LoraLoaderBypassModelOnly") or {}, "lora_name")
    if not _enum_has(loras, TURBO_LORA_BASENAME):
        raise h3_moe_proxy.H3MoEUnavailable(
            f"The REF2V 4-step Turbo LoRA {TURBO_LORA_BASENAME!r} is not on the isolated server.\n"
            "The Pass 2 expert was built with it folded in at strength 1.0 and the graph also applies it "
            "for its attention deltas."
        )

    upscalers = _required_combo(info.get("VRGDG_MiniMaxH3LatentUpscaleModelLoader") or {}, "model_name")
    if not _enum_has(upscalers, LATENT_UPSCALER_NAME):
        raise h3_moe_proxy.H3MoEUnavailable(
            f"The learned latent upscaler {LATENT_UPSCALER_NAME!r} is not on the isolated server.\n"
            f"Available: {', '.join(upscalers) or '(none)'}. Pass 2 needs it."
        )

    vaes = _required_combo(info.get("VAELoader") or {}, "vae_name")
    for vae, label in ((VIDEO_VAE_NAME, "INT8 video VAE"), (AUDIO_VAE_NAME, "fp32 audio VAE")):
        if not _enum_has(vaes, vae):
            raise h3_moe_proxy.H3MoEUnavailable(
                f"The {label} {vae!r} is not on the isolated server.\nAvailable: {', '.join(vaes) or '(none)'}."
            )

    clips = _required_combo(info.get("CLIPLoader") or {}, "clip_name")
    if not _enum_has(clips, CLIP_NAME):
        raise h3_moe_proxy.H3MoEUnavailable(
            f"The MiniMax H3 text encoder {CLIP_NAME!r} is not on the isolated server."
        )

    directory = str(expert_dir if expert_dir is not None else h3_moe_proxy.experts_dir() or "").strip()
    if not directory:
        raise h3_moe_proxy.H3MoEUnavailable(
            "The expert directory is unknown, so the exact expert sha256 cannot be verified before queueing.\n"
            "Set VRGDG_H3_MOE_EXPERTS_DIR (the Builder compose mounts it at /workspace/h3-experiment-experts) "
            "and try again. Nothing was queued."
        )
    pass1 = verify_expert_file(
        os.path.join(directory, PASS1_EXPERT_FILE), expected_sha256=expected_pass1_sha256, turbo=False,
    )
    pass2 = verify_expert_file(
        os.path.join(directory, PASS2_EXPERT_FILE), expected_sha256=expected_pass2_sha256, turbo=True,
    )

    return {
        "server": h3_moe_proxy.base_url(),
        "nodes_present": True,
        "audio_mode": audio_mode or "both",
        "chunked_pass2_node_required": bool(require_chunked_pass2),
        "source_audio_staging": {
            "subfolder": h3_moe_proxy.AUDIO_UPLOAD_SUBFOLDER,
            "isolated_input_root": h3_moe_proxy.ISOLATED_INPUT_ROOT,
            "max_bytes": h3_moe_proxy.MAX_AUDIO_UPLOAD_BYTES,
        },
        "checkpoint": CHECKPOINT_NAME,
        "sage_attention": sage_mode or "disabled",
        "sage_patch_class": SAGE_PATCH_CLASS if sage_mode == "auto" else None,
        "pass1_expert": PASS1_EXPERT_FILE,
        "pass2_expert": PASS2_EXPERT_FILE,
        "turbo_lora": TURBO_LORA_NAME,
        "latent_upscaler": LATENT_UPSCALER_NAME,
        "pass1_expert_sha256_expected": str(expected_pass1_sha256 or PASS1_EXPERT_SHA256).strip().lower(),
        "pass2_expert_sha256_expected": str(expected_pass2_sha256 or PASS2_EXPERT_SHA256).strip().lower(),
        "experts": {"pass1": pass1, "pass2": pass2},
    }


def verify_expert_file(path, expected_sha256=None, *, turbo=False):
    """Check one expert is exactly the expected artifact (metadata, size, sha256).

    ``expected_sha256`` is injectable so the contract can be tested without the
    ~17 GB download. ``turbo`` selects the Pass 2 artifact whose metadata must
    record the REF2V 4-step Turbo LoRA folded in at strength 1.0.
    """
    path = os.path.abspath(str(path or ""))
    if not os.path.isfile(path):
        hint = f"\n{PASS2_BUILD_HINT}" if turbo else ""
        raise h3_moe_proxy.H3MoEUnavailable(
            f"The {'Pass 2 (Turbo4)' if turbo else 'Pass 1'} MoE expert was not found at {path}.\n"
            f"Set VRGDG_H3_MOE_EXPERTS_DIR or mount the isolated expert directory read-only. "
            f"Nothing was queued.{hint}"
        )
    size = os.path.getsize(path)
    expected = str(expected_sha256 or (PASS2_EXPERT_SHA256 if turbo else PASS1_EXPERT_SHA256)).strip().lower()
    try:
        metadata, tensor_count = h3_moe_shared.safetensors_header(path)
    except (h3_moe_shared.SharedHelperError, OSError) as exc:
        raise h3_moe_proxy.H3MoEUnavailable(
            f"The MoE expert {path} is not a readable safetensors file: {exc}"
        ) from exc

    if metadata.get("layers") != EXPERT_EXPECTED_LAYERS or metadata.get("num_experts") != EXPERT_EXPECTED_EXPERTS:
        raise h3_moe_proxy.H3MoEUnavailable(
            "The MoE expert was not built for this graph: expected "
            f"layers={EXPERT_EXPECTED_LAYERS!r} and num_experts={EXPERT_EXPECTED_EXPERTS!r}, got "
            f"(layers={metadata.get('layers')!r}, num_experts={metadata.get('num_experts')!r})."
        )
    if _basename(metadata.get("base_file", "")) != EXPERT_EXPECTED_BASE:
        raise h3_moe_proxy.H3MoEUnavailable(
            f"The expert was built from {metadata.get('base_file')!r}, not {EXPERT_EXPECTED_BASE!r}. "
            "Use the REF2VA expert, not the FL2V one."
        )

    extra_loras = str(metadata.get("extra_loras") or "").strip()
    if turbo:
        if FL2V_TURBO_LORA_BASENAME in extra_loras:
            raise h3_moe_proxy.H3MoEUnavailable(
                "The Pass 2 expert has the FL2V 8-step Turbo LoRA folded in, not the REF2V 4-step one. "
                "Build the REF2VA Turbo4 expert; do not reuse the FL2V expert."
            )
        if TURBO_LORA_BASENAME not in extra_loras or "@1" not in extra_loras:
            raise h3_moe_proxy.H3MoEUnavailable(
                "The Pass 2 expert does not report the REF2V 4-step Turbo LoRA at strength 1.0 "
                f"(extra_loras={extra_loras!r}).\n{PASS2_BUILD_HINT}"
            )
    elif extra_loras not in {"", "none"}:
        raise h3_moe_proxy.H3MoEUnavailable(
            f"The Pass 1 expert reports extra LoRAs ({extra_loras!r}); the Pass 1 artifact must be the plain "
            "non-Turbo REF2VA MoE expert. The Turbo-folded expert belongs on Pass 2 only."
        )

    digest = h3_moe_shared.cached_sha256(path, size)
    if expected and digest != expected:
        raise h3_moe_proxy.H3MoEUnavailable(
            "The MoE expert does not match the expected artifact.\n"
            f"  file:     {path}\n"
            f"  size:     {size} bytes\n"
            f"  sha256:   {digest}\n"
            f"  expected: {expected}\n"
            "A partial download or a different expert build is refused rather than silently used. "
            "Nothing was queued."
        )
    return {
        "expert_hash_verified": bool(expected),
        "expert_size_bytes": size,
        "expert_sha256": digest,
        "expert_tensor_count": tensor_count,
        "expert_metadata": metadata,
        "turbo_folded": turbo,
    }


# ---------------------------------------------------------------------------
# Graph construction.
# ---------------------------------------------------------------------------

def output_prefix(project_folder, scene_number):
    """Output prefix inside the isolated server's output directory.

    The final Pass 2 clip ends in ``_stage2`` so the Builder's existing two-pass
    output selection (which looks for ``stage2``) picks it without a new code path.
    """
    project_name = re.sub(
        r"[^A-Za-z0-9_-]+", "_", os.path.basename(os.path.normpath(project_folder))
    ).strip("_") or "project"
    project_key = hashlib.sha1(os.path.normcase(os.path.abspath(project_folder)).encode("utf-8")).hexdigest()[:8]
    return "/".join([
        OUTPUT_SUBDIR,
        f"{project_name}_{project_key}",
        f"scene_{int(scene_number):04d}",
        f"MiniMaxH3Ref2VaMoE_2Pass_scene_{int(scene_number):04d}_stage2",
    ])


def sync_latents(payload, *, output_root, host_subdir=None):
    """Copy one completed scene's isolated latent pair into its Builder project.

    The isolated server writes ``<project>/latents`` in its own output root. The
    production continuation preflight and take tracking instead read the original
    project folder. Synchronize only after a completed render, and stage every
    file before replacing any destination so a missing/partial remote render
    cannot destroy the predecessor's previously selected take.
    """
    if str(payload.get("experimental_profile") or "").strip().lower() != PROFILE_VALUE:
        raise ValueError("Latent synchronization is only available for the REF2VA MoE profile.")
    output_text = str(output_root or "").strip()
    root = os.path.realpath(output_text)
    project_text = str(payload.get("project_folder") or "").strip().strip('"')
    project = os.path.realpath(project_text)
    if not output_text or not os.path.isdir(root):
        raise FileNotFoundError(f"Production output folder was not found: {root or '(empty)'}")
    if not project_text or not os.path.isdir(project):
        raise FileNotFoundError(f"Project folder was not found: {project or '(empty)'}")
    try:
        inside_project_root = os.path.commonpath([root, project]) == root and project != root
    except ValueError:
        inside_project_root = False
    if not inside_project_root:
        raise ValueError(f"REF2VA MoE latents can only be synchronized inside the output directory: {project}")

    scene_number = _int_payload(payload, "scene_number", 1, 1, 999999)
    relative_project = os.path.relpath(project, root)
    remote_project = h3_moe_shared.production_output_folder(
        relative_project, root, host_subdir or h3_moe_proxy.output_subdir()
    )
    source_dir = os.path.join(remote_project, "latents")
    stem = f"scene_{scene_number:03d}"
    names = (f"{stem}.latent", f"{stem}.latent.json", f"{stem}.pass1.latent", f"{stem}.pass1.latent.json")
    sources = {name: os.path.join(source_dir, name) for name in names}
    missing = [name for name, path in sources.items() if not os.path.isfile(path)]
    if missing:
        raise FileNotFoundError(
            f"The isolated REF2VA MoE render has not produced the complete Scene {scene_number:03d} latent pair "
            f"in {source_dir}; missing {', '.join(missing)}. The previous project latent was left unchanged."
        )

    def metadata(path):
        try:
            with open(path, "r", encoding="utf-8") as handle:
                value = json.load(handle)
        except (OSError, ValueError) as exc:
            raise ValueError(f"Unreadable isolated latent metadata: {path}: {exc}") from exc
        if not isinstance(value, dict):
            raise ValueError(f"Invalid isolated latent metadata: {path}")
        return value

    final_meta = metadata(sources[f"{stem}.latent.json"])
    pass1_meta = metadata(sources[f"{stem}.pass1.latent.json"])
    try:
        same_scene = str(final_meta["scene_number"]) == str(scene_number) == str(pass1_meta["scene_number"])
        same_length = int(final_meta["token_count"]) == int(pass1_meta["token_count"])
        elapsed = float(final_meta["timestamp"]) - float(pass1_meta["timestamp"])
        pass1_marked = str(pass1_meta["pass"]) == "1"
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Incomplete isolated latent metadata for Scene {scene_number:03d}: {exc}") from exc
    if not same_scene or not same_length or not pass1_marked or not 0 <= elapsed < 4 * 3600:
        raise ValueError(
            f"The isolated Scene {scene_number:03d} final and Pass 1 latents do not belong to the same render. "
            "The previous project latent was left unchanged."
        )

    destination_dir = os.path.join(project, "latents")
    os.makedirs(destination_dir, exist_ok=True)
    staged = []
    try:
        for name in names:
            fd, temporary = tempfile.mkstemp(prefix=f".{name}.", suffix=".tmp", dir=destination_dir)
            os.close(fd)
            try:
                shutil.copy2(sources[name], temporary)
            except Exception:
                os.unlink(temporary)
                raise
            staged.append((temporary, os.path.join(destination_dir, name)))
        for temporary, destination in staged:
            os.replace(temporary, destination)
    finally:
        for temporary, _destination in staged:
            if os.path.exists(temporary):
                os.unlink(temporary)

    return {
        "scene_number": scene_number,
        "source_folder": source_dir,
        "destination_folder": destination_dir,
        "files": list(names),
        "pass1_latent_matches": True,
    }


def _template():
    path, prompt = _load_api_template(template_path())
    return path, copy.deepcopy(prompt)


def _staged_image_name(value):
    name = str(value or "").strip().replace("\\", "/")
    if not name or name.startswith("/") or ".." in name.split("/"):
        raise h3_moe_proxy.H3MoEUnavailable(
            f"The isolated H3 server returned an unusable staged image name: {value!r}."
        )
    return name


def _use_source_audio(prompt):
    """Turn the built-in-audio graph into the production Audio Drive graph.

    This is the audio wiring of
    ``Workflows/UsedForUIDoNotTouch/minimax_audio_driven_builder_latent_upscale_2pass_api.json``,
    with only the model/loader nodes left as this profile's MoE ones. It is the
    exact inverse of the production ``_use_minimax_h3_native_audio`` rewire
    (which removes the drive/loader pair and adds the decode); the built-in graph
    is this template unchanged, so only this direction needs a patch.
    ``VHS_LoadAudio`` -> ``VRGDG_MiniMaxH3AudioDrive`` drives the Pass 1 sampler
    from the locked joint AV latent (zero-denoise audio mask), the same AUDIO is
    exposed as ``ref_audio_0`` for ``<Audio 1>``, and the untouched AUDIO is muxed
    by the final container. Pass 1's generated-audio decode is removed, because
    the track is the source rather than generated.

    A non-positive seek/duration reads the whole prepared excerpt, exactly like
    the production graph; the Builder has already sliced the scene context into
    that file.
    """
    for node_id in (SOURCE_AUDIO_NODE_ID, AUDIO_DRIVE_NODE_ID):
        if node_id in prompt:
            raise ValueError(
                "The REF2VA MoE workflow already has an Audio Drive path; refusing to add a second one."
            )
    conditioning = prompt.get(CONDITIONING_NODE_ID)
    sampler = prompt.get(PASS1_SAMPLER_NODE_ID)
    container = prompt.get(FINAL_CONTAINER_NODE_ID)
    audio_vae = prompt.get(AUDIO_VAE_NODE_ID)
    for node, label in (
        (conditioning, "reference conditioning"),
        (sampler, "Pass 1 sampler"),
        (container, "final video container"),
        (audio_vae, "audio VAE loader"),
    ):
        if not isinstance(node, dict):
            raise ValueError(
                f"The REF2VA MoE workflow is missing its {label} node; the source-audio patch cannot be applied."
            )
    if sampler.get("inputs", {}).get("latent_image") != [CONDITIONING_NODE_ID, 1]:
        raise ValueError(
            "The REF2VA MoE workflow's Pass 1 sampler does not read the conditioning node's joint AV latent "
            f"({sampler.get('inputs', {}).get('latent_image')!r}), so the Audio Drive node cannot lock it."
        )
    if str(prompt.get(NATIVE_AUDIO_NODE_ID, {}).get("class_type")) != "LTXVAudioVAEDecode":
        raise ValueError(
            "The REF2VA MoE workflow's Pass 1 audio decode was not found; it is the node the source-audio "
            "patch replaces."
        )
    other_readers = [
        node_id for node_id, node in prompt.items()
        if isinstance(node, dict) and any(
            isinstance(value, list) and len(value) == 2 and str(value[0]) == NATIVE_AUDIO_NODE_ID
            for value in node.get("inputs", {}).values()
        )
        and node_id != FINAL_CONTAINER_NODE_ID
    ]
    if other_readers:
        raise ValueError(
            "The REF2VA MoE workflow uses the generated-audio decode outside the final container "
            f"(nodes: {', '.join(sorted(other_readers))}); the source-audio patch would leave a dangling link."
        )

    prompt[SOURCE_AUDIO_NODE_ID] = {
        "class_type": "VHS_LoadAudio",
        "inputs": {"audio_file": "", "seek_seconds": 0, "duration": 0},
        "_meta": {"title": "BUILDER INPUT - Prepared scene source audio"},
    }
    prompt[AUDIO_DRIVE_NODE_ID] = {
        "class_type": "VRGDG_MiniMaxH3AudioDrive",
        "inputs": {
            "av_latent": [CONDITIONING_NODE_ID, 1],
            "source_audio": [SOURCE_AUDIO_NODE_ID, 0],
            "audio_vae": [AUDIO_VAE_NODE_ID, 0],
        },
        "_meta": {"title": "LOCK SOURCE AUDIO - GENERATE VIDEO ONLY"},
    }
    # The sampler samples the locked AV latent; the same track is the reference
    # audio (<Audio 1>) and the exact audio the final container muxes.
    sampler["inputs"]["latent_image"] = [AUDIO_DRIVE_NODE_ID, 0]
    conditioning.setdefault("inputs", {})["ref_audios.ref_audio_0"] = [SOURCE_AUDIO_NODE_ID, 0]
    container["inputs"]["audio"] = [AUDIO_DRIVE_NODE_ID, 1]
    prompt.pop(NATIVE_AUDIO_NODE_ID, None)
    return prompt


def _model_ref(node):
    """The two-element ``model`` link of an API node, or None."""
    value = (node or {}).get("inputs", {}).get("model")
    return value if isinstance(value, list) and len(value) == 2 else None


def _single_model_source(prompt, consumer_ids, label):
    """The one node feeding every ``model`` input of a pass."""
    sources = set()
    for node_id in consumer_ids:
        node = prompt.get(node_id)
        if not isinstance(node, dict):
            # A patched graph may legitimately drop a consumer (chunked Pass 2
            # replaces whole-clip refinement and removes its guider).
            continue
        ref = _model_ref(node)
        if ref is None:
            raise ValueError(
                f"The REF2VA MoE workflow is missing the {label} model input on node {node_id}; "
                "the model chain cannot be resolved."
            )
        sources.add(str(ref[0]))
    if not sources:
        raise ValueError(
            f"The REF2VA MoE workflow has no {label} sampler-side model consumer; "
            "the model chain cannot be resolved."
        )
    if len(sources) != 1:
        raise ValueError(
            f"The REF2VA MoE workflow's {label} consumers do not share one model source "
            f"({', '.join(sorted(sources))}); a single Sage Attention patch cannot cover them."
        )
    return sources.pop()


def _insert_sage_patch(prompt, source_id, patch_id, label):
    """Insert one Patch Sage Attention node after ``source_id``, repointing its consumers.

    Every node whose ``model`` input is ``[source_id, 0]`` is rewritten to read the
    patch instead, so the override sits on the model object that pass samples. This
    is deliberately a general rewrite: the chunked Pass 2 node and the continuation
    patches are added before this runs, and any of them that samples the pass model
    must move with it.
    """
    consumers = sorted(
        str(node_id) for node_id, node in prompt.items()
        if isinstance(node, dict) and _model_ref(node) == [source_id, 0] and node_id != patch_id
    )
    if not consumers:
        raise ValueError(
            f"The REF2VA MoE workflow has no {label} consumer of node {source_id}, so a Sage Attention "
            "patch would be orphaned. Nothing was queued."
        )
    if patch_id in prompt:
        raise ValueError(f"The REF2VA MoE workflow already contains node {patch_id}; refusing to overwrite it.")
    prompt[patch_id] = {
        "class_type": SAGE_PATCH_CLASS,
        "inputs": {"model": [source_id, 0], "sage_attention": "auto"},
        "_meta": {"title": f"PATCH SAGE ATTENTION - {label}"},
    }
    for node_id in consumers:
        prompt[node_id]["inputs"]["model"] = [patch_id, 0]
    return {"node_id": patch_id, "after": source_id, "consumers": consumers}


def _apply_sage_attention(prompt, mode):
    """Install the Sage Attention patches for ``sage_attention``.

    ``disabled`` inserts nothing — the graph stays byte-identical to the previous
    behaviour. ``auto`` inserts one patch per pass, after that pass's last model
    patch. Any other KJ mode is refused by ``_reject_unsupported`` before this runs.
    """
    if mode == "disabled":
        return {"enabled": False, "mode": "disabled", "pass1": None, "pass2": None}
    if mode != "auto":
        raise ValueError(
            f"sage_attention {mode!r} is not supported by the REF2VA MoE profile. Use auto or disabled."
        )
    pass1_source = _single_model_source(prompt, PASS1_MODEL_CONSUMERS, "Pass 1")
    pass2_source = _single_model_source(prompt, PASS2_MODEL_CONSUMERS, "Pass 2")
    pass1_class = str(prompt.get(pass1_source, {}).get("class_type") or "")
    pass2_class = str(prompt.get(pass2_source, {}).get("class_type") or "")
    if pass1_class != PASS1_UPSTREAM_CLASS:
        raise ValueError(
            f"The REF2VA MoE workflow's Pass 1 model source {pass1_source} is {pass1_class!r}, not "
            f"{PASS1_UPSTREAM_CLASS!r}; the Sage Attention patch would not sit on the MoE branch."
        )
    if pass2_class != PASS2_UPSTREAM_CLASS:
        raise ValueError(
            f"The REF2VA MoE workflow's Pass 2 model source {pass2_source} is {pass2_class!r}, not "
            f"{PASS2_UPSTREAM_CLASS!r}; the Sage Attention patch would not sit after the Turbo LoRA clone."
        )
    pass1 = _insert_sage_patch(prompt, pass1_source, PASS1_SAGE_NODE_ID, "Pass 1")
    pass2 = _insert_sage_patch(prompt, pass2_source, PASS2_SAGE_NODE_ID, "Pass 2")
    return {"enabled": True, "mode": "auto", "pass1": pass1, "pass2": pass2}


def _sage_patch_ids(prompt):
    return sorted(
        str(node_id) for node_id, node in prompt.items()
        if isinstance(node, dict) and node.get("class_type") == SAGE_PATCH_CLASS
    )


def _classify_sage_nodes(prompt, patch_ids):
    """Split the two Sage patches into (pass1_id, pass2_id) and validate their wiring."""
    if len(patch_ids) != 2:
        raise ValueError(
            "The REF2VA MoE workflow must carry either no Sage Attention patch or exactly one per pass; "
            f"it carries {len(patch_ids)} ({', '.join(patch_ids)}). A partial patch covers one pass only."
        )
    classified = {}
    for patch_id in patch_ids:
        node = prompt.get(patch_id, {})
        if node.get("inputs", {}).get("sage_attention") != "auto":
            raise ValueError(
                f"The REF2VA MoE workflow's Sage Attention node {patch_id} selects "
                f"{node.get('inputs', {}).get('sage_attention')!r}; only 'auto' is supported with the MoE experts."
            )
        upstream_ref = _model_ref(node)
        if upstream_ref is None:
            raise ValueError(f"The REF2VA MoE workflow's Sage Attention node {patch_id} has no model input.")
        upstream_id = str(upstream_ref[0])
        upstream_class = str(prompt.get(upstream_id, {}).get("class_type") or "")
        if upstream_class == PASS2_UPSTREAM_CLASS:
            slot = "pass2"
        elif upstream_class == PASS1_UPSTREAM_CLASS:
            slot = "pass1"
        else:
            raise ValueError(
                f"The REF2VA MoE workflow's Sage Attention node {patch_id} follows {upstream_class!r} "
                f"(node {upstream_id}); it must follow the MoE clone (Pass 1) or the Turbo LoRA clone (Pass 2)."
            )
        if slot in classified:
            raise ValueError(
                f"The REF2VA MoE workflow carries two Sage Attention patches for {slot}; exactly one per pass is allowed."
            )
        classified[slot] = patch_id
    if set(classified) != {"pass1", "pass2"}:
        raise ValueError("The REF2VA MoE workflow is missing a Sage Attention patch for one pass.")
    return classified["pass1"], classified["pass2"]


def build_prompt(payload, *, image_uploader=None, audio_uploader=None, node_info_provider=None,
                 expert_dir=None, output_root="", expected_pass1_sha256=None, expected_pass2_sha256=None):
    """Build the experimental REF2VA MoE two-pass graph for one Builder scene.

    Every external dependency (image/audio staging, server node info, expert
    directory, expected hashes, the continuation/latent patches and the RTX-VSR
    fallback) is injectable so the graph contract and every refusal can be tested
    without a GPU, a live server or the expert downloads.
    """
    settings = _reject_unsupported(payload)

    project_text = str(payload.get("project_folder", "") or "").strip().strip('"')
    if not project_text:
        raise ValueError("Project folder is empty.")
    project_folder = os.path.abspath(project_text)
    if not os.path.isdir(project_folder):
        raise FileNotFoundError(f"Project folder was not found: {project_folder}")
    scene_number = _int_payload(payload, "scene_number", 1, 1, 999999)

    video_prompt = str(_first_payload_value(
        payload, "prompt", "video_prompt", "i2v_prompt", "t2v_prompt", default=""
    ) or "").strip()
    if not video_prompt:
        raise ValueError("MiniMax H3 video prompt is empty.")

    timeline_start = _first_payload_value(
        payload, "timeline_start_seconds", "scene_start_seconds", "start", default=0
    )
    timeline_end = _first_payload_value(
        payload, "timeline_end_seconds", "scene_end_seconds", "end", default=None
    )
    if timeline_end is None:
        scene_duration = _first_payload_value(
            payload, "scene_duration_seconds", "scene_duration", "duration", default=None
        )
        if scene_duration is None:
            raise ValueError("MiniMax H3 needs timeline_end_seconds or scene_duration_seconds.")
        try:
            timeline_end = float(timeline_start) + float(scene_duration)
        except (TypeError, ValueError) as exc:
            raise ValueError("MiniMax H3 timeline timing must be numeric.") from exc

    # Same warm-up/cool-down/timing helper as the production 2 Pass. Built-in
    # audio has no source file to run out of, so its warm-up is never cut short;
    # source audio is clamped to what the track actually contains, and a masked
    # continuation still pads its own warm-up so the head can be trimmed off with
    # the audio (production's pad_warmup rule).
    audio_mode = settings["audio_mode"]
    continuity = settings["continuity_mode"]
    source_audio_path = ""
    source_duration = None
    if audio_mode == "input_audio":
        source_audio_path = os.path.abspath(str(_first_payload_value(
            payload, "audio_path", "source_audio_path", default=""
        ) or "").strip().strip('"'))
        if not source_audio_path:
            raise ValueError("MiniMax H3 source audio path is empty.")
        if not os.path.isfile(source_audio_path):
            raise FileNotFoundError(f"MiniMax H3 source audio was not found: {source_audio_path}")
        source_duration = _first_payload_value(
            payload, "source_duration_seconds", "audio_duration_seconds", default=None
        )
        if source_duration is None:
            source_duration = _probe_media_duration_seconds(source_audio_path)
    source_start = _first_payload_value(
        payload, "source_start_seconds", "audio_start_seconds", default=None
    )
    warmup_frames = _minimax_h3_effective_warmup_frames(payload)
    cooldown_frames = _minimax_h3_cooldown_frames(payload)
    timing = calculate_minimax_h3_timing(
        timeline_start,
        timeline_end,
        warmup_frames,
        cooldown_frames,
        source_start_seconds=source_start,
        source_duration_seconds=source_duration,
        shot_max_frames=payload.get("shot_max_frames"),
        pad_warmup=(
            audio_mode == "built_in_audio"
            or (continuity == "latent_continuation_masked" and scene_number > 1)
        ),
    )
    prepared_audio = None
    if audio_mode == "input_audio":
        prepared_audio = _trim_minimax_h3_audio_context(
            source_audio_path,
            project_folder,
            scene_number,
            timing,
        )

    image_paths = _minimax_h3_image_paths(payload)
    if not image_paths:
        raise ValueError(
            "The REF2VA MoE profile needs at least one reference image. Add a reference image to the scene."
        )
    if len(image_paths) > MAX_REFERENCE_IMAGES:
        raise ValueError(f"The REF2VA MoE profile supports at most {MAX_REFERENCE_IMAGES} reference images.")
    resolved_images = []
    for path in image_paths:
        resolved = os.path.abspath(str(path).strip().strip('"'))
        if not os.path.isfile(resolved):
            raise FileNotFoundError(f"A reference image for the REF2VA MoE profile was not found: {resolved}")
        resolved_images.append(resolved)

    aspect_ratio = str(payload.get("aspect_ratio") or "16:9 (Widescreen)").strip()
    if aspect_ratio not in _MINIMAX_H3_ASPECT_RATIOS:
        raise ValueError(f"Unsupported MiniMax H3 aspect ratio: {aspect_ratio}")
    final_width = _int_payload(payload, "final_width", FINAL_WIDTH, 64, 16384)
    final_height = _int_payload(payload, "final_height", FINAL_HEIGHT, 64, 16384)
    latent_scale = _float_payload(payload, "latent_upscale_scale", LATENT_SCALE, 1.0, 8.0)

    pass1_seed = _seed_value(payload, "pass1_seed", _seed_value(payload, "seed", 69))
    pass2_seed = _seed_value(payload, "pass2_seed", _seed_value(payload, "seed", 69))

    # Check the server, the exact checkpoint, both exact experts, the Turbo LoRA,
    # the latent upscaler and the VAEs before anything is staged or queued.
    server = verify_server(
        node_info_provider=node_info_provider,
        expert_dir=expert_dir,
        expected_pass1_sha256=expected_pass1_sha256,
        expected_pass2_sha256=expected_pass2_sha256,
        audio_mode=audio_mode,
        require_chunked_pass2=settings["pass2_chunking"] == "auto",
        sage_attention=settings["sage_attention"],
    )

    uploader = image_uploader or h3_moe_proxy.upload_image
    staged_images = []
    for path in resolved_images:
        staged = _staged_image_name(uploader(path))
        staged_images.append(staged)

    # The isolated server cannot read a project path, so the prepared scene
    # excerpt goes through the proxy's validated WAV staging and the graph only
    # ever sees a path inside that staging subfolder.
    staged_audio = None
    if prepared_audio:
        audio_stager = audio_uploader or h3_moe_proxy.upload_audio
        staged_audio = str(audio_stager(prepared_audio["audio_path"]) or "").strip()
        root = f"{h3_moe_proxy.ISOLATED_INPUT_ROOT}/"
        if not staged_audio.startswith(root) or ".." in staged_audio.split("/"):
            raise h3_moe_proxy.H3MoEUnavailable(
                f"The isolated H3 server returned an unusable staged audio path: {staged_audio!r}. "
                f"Staged source audio must live under {root}."
            )

    workflow_path, prompt = _template()
    if audio_mode == "input_audio":
        _use_source_audio(prompt)
    _set_api_input(prompt, "1", "unet_name", CHECKPOINT_NAME)
    _set_api_input(prompt, "20", "experts_file", PASS1_EXPERT_FILE)
    _set_api_input(prompt, "21", "experts_file", PASS2_EXPERT_FILE)
    _set_api_input(prompt, "207", "lora_name", settings["lora_name"])
    _set_api_input(prompt, "207", "strength_model", 1.0)
    _set_api_input(prompt, "128", "clip_name", CLIP_NAME)
    _set_api_input(prompt, "119", "vae_name", VIDEO_VAE_NAME)
    _set_api_input(prompt, "120", "vae_name", AUDIO_VAE_NAME)
    _set_api_input(prompt, "180", "image_paths", json.dumps(staged_images, ensure_ascii=False))
    _set_api_input(prompt, "180", "video_references", "[]")
    if staged_audio:
        # Non-positive seek/duration reads the whole prepared excerpt, matching
        # the production Audio Drive graph; the Builder already sliced the
        # scene's warm-up, scene body and cool-down into this file.
        _set_api_input(prompt, SOURCE_AUDIO_NODE_ID, "audio_file", staged_audio)
        _set_api_input(prompt, SOURCE_AUDIO_NODE_ID, "seek_seconds", 0)
        _set_api_input(prompt, SOURCE_AUDIO_NODE_ID, "duration", 0)

    _set_api_input(prompt, "138", "value", video_prompt)
    _set_api_input(prompt, "132", "value", float(timing.workflow_duration_input_seconds))
    _set_api_input(prompt, "136", "ref_image_size", settings["ref_image_size"])
    _set_api_input(prompt, "115", "value", final_width)
    _set_api_input(prompt, "184", "value", final_height)
    _set_api_input(prompt, "185", "value", latent_scale)
    _set_api_input(prompt, "188", "model_name", LATENT_UPSCALER_NAME)
    _set_api_input(prompt, "188", "device", str(payload.get("latent_upscaler_device") or "cuda"))
    _set_api_input(prompt, "188", "precision", str(payload.get("latent_upscaler_precision") or "bf16"))
    _set_api_input(prompt, "129", "noise_seed", pass1_seed)
    _set_api_input(prompt, "211", "noise_seed", pass2_seed)
    _set_api_input(prompt, "123", "sampler_name", settings["pass1_sampler"])
    _set_api_input(prompt, "210", "sampler_name", settings["pass2_sampler"])
    _set_api_input(prompt, "124", "scheduler", settings["pass1_scheduler"])
    _set_api_input(prompt, "124", "steps", settings["pass1_steps"])
    _set_api_input(prompt, "124", "denoise", settings["pass1_denoise"])
    _set_api_input(prompt, "190", "value", settings["pass2_steps"])
    _set_api_input(prompt, "191", "value", settings["pass2_denoise"])
    _set_api_input(prompt, "192", "scheduler", settings["pass2_scheduler"])
    _set_api_input(prompt, "183", "upscale_method", str(payload.get("final_resize_method") or "nvidia_rtx_vsr"))
    _set_api_input(prompt, "142", "crf", _int_payload(payload, "output_crf", 19, 0, 100))
    _set_api_input(prompt, "142", "frame_rate", FPS)
    _set_api_input(prompt, "142", "trim_to_audio", False)
    prefix = output_prefix(project_folder, scene_number)
    _set_api_input(prompt, "142", "filename_prefix", prefix)

    # Same tail behaviour as the production 2 Pass: RTX VSR falls back to lanczos
    # when nvidia-vfx is missing, and the latent save/continuation patches are the
    # production ones, unchanged.
    _fall_back_from_unavailable_rtx_vsr(prompt)
    latent_continuation_settings = _patch_minimax_h3_latent_continuation(prompt, payload)
    save_latent_settings = _patch_minimax_h3_save_latent(prompt, payload, timing)
    chunked_pass2 = apply_chunked_pass2(prompt, {
        **payload,
        "pass2_chunking": settings["pass2_chunking"],
        "pass2_chunking_min_seconds": settings["pass2_chunking_min_seconds"],
    }, timing)

    # Last, so every node that samples a pass model already exists and moves with
    # the patch. `disabled` inserts nothing at all.
    sage_settings = _apply_sage_attention(prompt, settings["sage_attention"])

    validate_prompt(prompt)

    output_host_subdir = h3_moe_proxy.output_subdir()
    output_relative_folder = prefix.rsplit("/", 1)[0]
    isolated_output_folder = f"/workspace/ComfyUI/output/{output_relative_folder}"
    production_folder = h3_moe_shared.production_output_folder(
        output_relative_folder, output_root, output_host_subdir
    )

    aligned_width = max(32, int(((final_width / latent_scale) + 31) // 32 * 32))
    aligned_height = max(32, int(((final_height / latent_scale) + 31) // 32 * 32))

    warnings = []
    if (
        settings["pass2_chunking"] == "auto"
        and not chunked_pass2.get("enabled")
        and float(chunked_pass2.get("rendered_seconds") or 0) > settings["pass2_chunking_min_seconds"]
    ):
        warnings.append(
            "Pass 2 chunking was requested but did not activate; the graph uses whole-clip refinement: "
            + str(chunked_pass2.get("reason") or "unknown reason")
        )
    if (final_width, final_height) != VERIFIED_FRAME_SIZE:
        warnings.append(
            f"{final_width}x{final_height} has not been smoke-tested for the REF2VA MoE 2 Pass path; only "
            f"{VERIFIED_FRAME_SIZE[0]}x{VERIFIED_FRAME_SIZE[1]} was used for the single-pass experiment. Review the clip."
        )
    if len(staged_images) > 1:
        warnings.append(
            f"{len(staged_images)} reference images were requested. The smoke test uses one; multi-reference "
            "conditioning exists in the graph but has not been reviewed for this expert."
        )
    if settings["ref_image_size"] == "max":
        warnings.append(
            "ref_image_size 'max' keeps references at a 2048 px short edge. It was not part of the smoke test "
            "and is several times slower."
        )
    if re.search(r"<\s*(picture|image)\s*\d", video_prompt, re.IGNORECASE) is None:
        warnings.append(
            "The prompt does not name a reference with <Picture 1>. The reference image still conditions the "
            "model, but the prompt should say what that picture is."
        )
    if _bool_payload(payload, "easy_cache_bypass", False):
        warnings.append("EasyCache bypass is on; the REF2VA MoE graph has no caching nodes, so it has no effect.")
    if settings["sage_attention"] == "auto":
        warnings.append(
            "Sage Attention auto is applied as a KJNodes patch after each pass's MoE/LoRA chain; "
            "this profile is smoke-tested at 864x480 and other resolutions and long scenes are unreviewed."
        )
    if _bool_payload(payload, "enable_fp16_accumulation", True) is False:
        warnings.append(
            "fp16 accumulation is a production loader option; MiniMaxH3INT8FastLoader has no such input, so it is not used here."
        )
    if audio_mode == "input_audio":
        warnings.append(
            "Input Audio (Audio Drive) is live-verified at 864x480 with source excerpts, including masked "
            "continuation. Full-motion lip sync, other resolutions, and final-quality audio remain unreviewed."
        )

    return {
        "workflow_path": workflow_path,
        "experimental_profile": PROFILE_ID,
        "experimental_profile_value": PROFILE_VALUE,
        "experimental_label": PROFILE_LABEL,
        "experiment_note": EXPERIMENT_NOTE,
        "sage_attention": sage_settings,
        "server": server,
        "prompt": prompt,
        "chunked_pass2": chunked_pass2,
        "used_seed": pass1_seed,
        "audio_mode": settings["audio_mode"],
        "timing": timing.to_dict(),
        "prepared_audio": prepared_audio,
        "source_audio": (
            {
                "isolated_path": staged_audio,
                "staging_subfolder": h3_moe_proxy.AUDIO_UPLOAD_SUBFOLDER,
                "seek_seconds": 0,
                "duration": 0,
            }
            if staged_audio
            else None
        ),
        "post_render_trim": {
            "start": timing.final_trim_start_seconds,
            "duration": timing.final_trim_duration_seconds,
            "frames": timing.final_frame_count,
        },
        "reference_inputs": {
            "image_count": len(staged_images),
            "video_count": 0,
            "video_audio_count": 0,
            "ref_image_size": settings["ref_image_size"],
        },
        "model_settings": {
            "diffusion_model_name": CHECKPOINT_NAME,
            "clip_name": CLIP_NAME,
            "video_vae_name": VIDEO_VAE_NAME,
            "audio_vae_name": AUDIO_VAE_NAME,
            "latent_upscaler_name": LATENT_UPSCALER_NAME,
            "pass1_expert_file": PASS1_EXPERT_FILE,
            "pass1_expert_sha256": PASS1_EXPERT_SHA256,
            "pass2_expert_file": PASS2_EXPERT_FILE,
            "pass2_expert_sha256": PASS2_EXPERT_SHA256,
            "turbo_lora_name": TURBO_LORA_NAME,
            "turbo_lora_strength": 1.0,
        },
        "advanced_settings": {
            "pass1_steps": settings["pass1_steps"],
            "pass2_steps": settings["pass2_steps"],
            "pass1_denoise": settings["pass1_denoise"],
            "pass2_denoise": settings["pass2_denoise"],
            "pass1_sampler_name": settings["pass1_sampler"],
            "pass2_sampler_name": settings["pass2_sampler"],
            "pass1_scheduler": settings["pass1_scheduler"],
            "pass2_scheduler": settings["pass2_scheduler"],
            "width": final_width,
            "height": final_height,
            "pass1_width": aligned_width,
            "pass1_height": aligned_height,
            "latent_upscale_scale": latent_scale,
            "frame_count": int(timing.h3_frame_count),
            "fps": FPS,
            "ref_image_size": settings["ref_image_size"],
            "sage_attention": settings["sage_attention"],
        },
        "lora_settings": {
            "enabled": True,
            "count": 1,
            "loras": [{"name": settings["lora_name"], "strength": 1.0, "apply_to": "pass2"}],
        },
        "turbo_settings": {
            "enabled": True,
            "baked_into_expert": True,
            "lora_name": settings["lora_name"],
            "strength": 1.0,
            "note": (
                "Pass 2 uses the REF2V 4-step Turbo LoRA: its FFN deltas for blocks 15-34 are folded into the "
                "Pass 2 expert at strength 1.0, and the LoRA is loaded normally for its attention deltas."
            ),
        },
        "two_pass": {
            "low_vram_h3": None,
            "pass1_steps": prompt["124"]["inputs"]["steps"],
            "pass2_steps": prompt["190"]["inputs"]["value"],
            "final_width": final_width,
            "final_height": final_height,
            "latent_upscale_scale": latent_scale,
            "pass1_expert": PASS1_EXPERT_FILE,
            "pass2_expert": PASS2_EXPERT_FILE,
            "turbo_lora": TURBO_LORA_NAME,
            "continuity": latent_continuation_settings,
            "chunked_pass2": chunked_pass2,
        },
        "latent_continuation_settings": latent_continuation_settings,
        "save_latent_settings": save_latent_settings,
        "output_folder": production_folder,
        "isolated_output_folder": isolated_output_folder,
        "output_prefix": prefix,
        "output_host_subdir": output_host_subdir,
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# Builder draft phase: Pass 1 only.
# ---------------------------------------------------------------------------

# Nodes the two-pass graph carries for Pass 2 and the refinement tail. A draft is
# a Pass 1 preview, so none of them may appear in a draft graph.
DRAFT_FORBIDDEN_NODES = (
    "21", "207", "190", "191", "192", "193", "181", "182", "188", "189", "194", "231",
)
DRAFT_REQUIRED_NODES = ("1", "20", "124", "125", "126", "draft_save", "draft_decode", "142", "119")
DRAFT_FILENAME_SUFFIX = "_draft_stage1"
# Draft latents land here first: this path exists inside the isolated server and
# is mounted read-only into production, which is what lets the Builder copy the
# file into the project's own draft folder.
ISOLATED_DRAFT_DIR = "/workspace/ComfyUI/output/h3_ref2va_moe/drafts"
PRODUCTION_ISOLATED_OUTPUT = "/workspace/ComfyUI/output/h3_int8_moe_experimental"


def collect_draft_latent(payload):
    """Copy a finished draft's Pass 1 latent into the project's draft folder.

    The isolated server wrote it under its own output tree; production mounts
    that tree read-only, so this is a plain copy. Idempotent: an existing,
    non-empty destination is left alone.
    """
    project = os.path.realpath(str(payload.get("project_folder") or ""))
    draft_id = str(payload.get("draft_id") or "").strip()
    if not project or not os.path.isdir(project):
        raise ValueError("The draft project folder does not exist.")
    if len(draft_id) != 32 or any(c not in "0123456789abcdef" for c in draft_id):
        raise ValueError("Invalid MiniMax draft id.")
    relative = f"h3_ref2va_moe/drafts/{draft_id}/pass1.pt"
    # Older drafts wrote the latent under the isolated server's copy of the
    # project path, because the graph runs there. Keep that location readable so
    # an existing draft can still be completed instead of re-rendered.
    legacy = os.path.join(
        PRODUCTION_ISOLATED_OUTPUT, os.path.basename(project), "minimax_drafts", draft_id, "pass1.pt"
    )
    candidates = [
        os.path.join(PRODUCTION_ISOLATED_OUTPUT, relative),
        os.path.join(ISOLATED_DRAFT_DIR, draft_id, "pass1.pt"),
        legacy,
        os.path.join(project, "minimax_drafts", draft_id, "pass1.pt"),
    ]
    source = next((path for path in candidates if os.path.isfile(path) and os.path.getsize(path) > 0), None)
    if not source:
        raise FileNotFoundError(
            "The draft's Pass 1 latent was not found in the isolated output or the draft folder. "
            "Render the draft again."
        )
    destination = os.path.join(project, "minimax_drafts", draft_id, "pass1.pt")
    if os.path.realpath(source) != os.path.realpath(destination):
        os.makedirs(os.path.dirname(destination), exist_ok=True)
        with open(source, "rb") as src, open(destination + ".tmp", "wb") as dst:
            while True:
                chunk = src.read(1 << 20)
                if not chunk:
                    break
                dst.write(chunk)
        os.replace(destination + ".tmp", destination)
    return {"draft_id": draft_id, "latent_path": destination, "source_path": source,
            "bytes": os.path.getsize(destination)}



def _draft_splitter():
    """The production draft splitter, shared with the standard two-pass profile."""
    from .minimax_drafts import _build_minimax_draft

    return _build_minimax_draft


def build_draft_prompt(payload, *, draft_splitter=None, **kwargs):
    """Build the Builder draft for this profile: the Pass 1 preview only.

    The full two-pass graph is built first (so the draft cannot drift from the
    final recipe), then split with the production draft splitter
    (``runner/minimax_drafts.py``), which is also what the standard two-pass
    profile uses: it saves the Pass 1 latent to the draft folder, decodes it for
    a preview, renames the output ``*_draft_stage1`` and prunes Pass 2 away. The
    result is validated as a Pass 1-only graph before anything is queued.
    """
    splitter = draft_splitter or _draft_splitter()
    built = build_prompt(payload, **kwargs)
    if str(payload.get("sage_attention") or "auto").strip().lower() == "auto":
        sage = built.get("sage_attention") or {}
        if not (sage.get("pass1") or {}).get("node_id"):
            raise ValueError(
                "The REF2VA MoE draft asked for Sage Attention auto but the Pass 1 patch was not applied."
            )
    draft = splitter(built, payload)
    # The graph runs on the isolated server, which cannot write into the
    # production project folder. Save the Pass 1 latent where that server can
    # write (its own output tree, host-visible) and copy it back afterwards with
    # collect_draft_latent(), so the draft folder still ends up complete.
    draft_id = str(draft.get("draft_id") or "")
    isolated_latent = f"{ISOLATED_DRAFT_DIR}/{draft_id}/pass1.pt"
    draft["prompt"]["draft_save"]["inputs"]["checkpoint_path"] = isolated_latent
    draft["draft_latent_isolated_path"] = isolated_latent
    draft["draft_latent_project_path"] = os.path.join(
        os.path.realpath(str(payload["project_folder"])), "minimax_drafts", draft_id, "pass1.pt"
    )
    draft["render_phase"] = "draft"
    draft["draft_pass1_only"] = True
    draft["draft_sage_attention"] = _draft_sage_state(draft["prompt"])
    validate_draft_prompt(draft["prompt"])
    return draft


def _draft_sage_state(prompt):
    """The Sage patch a draft graph carries: none, or the Pass 1 patch only."""
    patch_ids = _sage_patch_ids(prompt)
    if not patch_ids:
        return {"mode": "disabled", "pass1_node_id": None}
    if len(patch_ids) != 1:
        raise ValueError(
            "A REF2VA MoE draft must carry either no Sage Attention patch or only the Pass 1 patch; "
            f"it carries {len(patch_ids)} ({', '.join(patch_ids)})."
        )
    return {"mode": "auto", "pass1_node_id": patch_ids[0]}


def validate_draft_prompt(prompt):
    """Refuse a graph that is not exactly the REF2VA MoE Pass 1 preview.

    Strict on purpose: a draft must not contain any Pass 2 node, the Turbo4
    expert or the Pass 2 Sage patch, and must keep the intended Pass 1 chain and
    the draft save/decode wiring. Shared with the queue route, so an edited
    prompt cannot be queued as a draft.
    """
    if not isinstance(prompt, dict) or not prompt:
        raise ValueError("The REF2VA MoE draft workflow is empty.")

    allowed = ALL_REQUIRED_CLASSES | PATCH_CLASSES | {
        CHUNK_CLASS, SAGE_PATCH_CLASS, "VRGDG_MiniMaxH3SaveDraft",
    }
    classes = [str(node.get("class_type") or "") for node in prompt.values() if isinstance(node, dict)]
    unexpected = sorted(set(classes) - allowed)
    if unexpected:
        raise ValueError(
            "The REF2VA MoE draft contains nodes that are not part of a Pass 1 preview: "
            + ", ".join(unexpected)
        )
    missing = [node_id for node_id in DRAFT_REQUIRED_NODES if node_id not in prompt]
    if missing:
        raise ValueError(
            "The REF2VA MoE draft is missing Pass 1 nodes: " + ", ".join(missing)
        )
    present_forbidden = [node_id for node_id in DRAFT_FORBIDDEN_NODES if node_id in prompt]
    if present_forbidden:
        raise ValueError(
            "The REF2VA MoE draft still contains Pass 2 nodes: " + ", ".join(present_forbidden)
        )
    if any(node.get("class_type") == CHUNK_CLASS for node in prompt.values()):
        raise ValueError("The REF2VA MoE draft must not contain a chunked Pass 2 node.")

    # Pass 1 model chain: checkpoint -> non-Turbo expert [-> Sage Pass 1 patch].
    _require_inputs(prompt, "1", {"unet_name": CHECKPOINT_NAME}, "REF2VA INT8 checkpoint")
    _require_inputs(prompt, "20", {"model": ["1", 0], "experts_file": PASS1_EXPERT_FILE}, "Pass 1 non-Turbo expert")
    sage = _draft_sage_state(prompt)
    if sage["mode"] == "auto":
        _require_inputs(prompt, sage["pass1_node_id"], {"model": ["20", 0], "sage_attention": "auto"},
                        "Pass 1 Sage Attention patch")
        pass1_model_ref = [sage["pass1_node_id"], 0]
    else:
        pass1_model_ref = ["20", 0]
    _require_inputs(prompt, "124", {"model": pass1_model_ref}, "Pass 1 scheduler model")
    _require_inputs(prompt, "126", {"model": pass1_model_ref}, "Pass 1 guider model")

    # The Turbo4 expert must not be referenced by any node, however it is reached.
    for node in prompt.values():
        if str(node.get("inputs", {}).get("experts_file") or "") == PASS2_EXPERT_FILE:
            raise ValueError(
                f"The REF2VA MoE draft references the Pass 2 expert {PASS2_EXPERT_FILE!r}; a draft is Pass 1 only."
            )

    # Draft save/decode wiring: the preview is the Pass 1 sampler output.
    _require_latent(prompt, "draft_save", "latent", ["125", 0], (), "draft latent save")
    if str(prompt["draft_save"].get("class_type")) != "VRGDG_MiniMaxH3SaveDraft":
        raise ValueError("The REF2VA MoE draft has no draft latent save node.")
    checkpoint = str(prompt["draft_save"].get("inputs", {}).get("checkpoint_path") or "").replace("\\", "/")
    # Either the project's own draft folder (the standard layout) or this
    # profile's isolated staging folder, which is copied back into the project.
    in_project_draft = "/minimax_drafts/" in checkpoint
    in_isolated_stage = checkpoint.startswith(f"{ISOLATED_DRAFT_DIR}/")
    if not checkpoint.endswith("/pass1.pt") or not (in_project_draft or in_isolated_stage):
        raise ValueError(
            f"The REF2VA MoE draft saves its latent outside a draft folder: {checkpoint!r}."
        )
    _require_inputs(prompt, "draft_decode", {"samples": ["draft_save", 0], "vae": ["119", 0]}, "draft preview decode")
    _require_inputs(prompt, "142", {"images": ["draft_decode", 0], "frame_rate": FPS}, "draft video container")
    prefix = str(prompt["142"].get("inputs", {}).get("filename_prefix") or "")
    if not prefix.endswith(DRAFT_FILENAME_SUFFIX):
        raise ValueError(
            f"The REF2VA MoE draft output prefix {prefix!r} does not end with {DRAFT_FILENAME_SUFFIX!r}, "
            "so a preview could be collected as a final take."
        )
    if not prefix.startswith(f"{OUTPUT_SUBDIR}/"):
        raise ValueError(f"The REF2VA MoE draft output prefix must start with {OUTPUT_SUBDIR}/: {prefix!r}.")

    # Audio and conditioning paths must be the ones the final two-pass graph uses.
    audio_mode = prompt_audio_mode(prompt)
    if audio_mode == "input_audio":
        _require_inputs(prompt, "142", {"audio": [AUDIO_DRIVE_NODE_ID, 1]}, "draft video container audio")
        _require_inputs(prompt, AUDIO_DRIVE_NODE_ID, {
            "av_latent": [CONDITIONING_NODE_ID, 1],
            "source_audio": [SOURCE_AUDIO_NODE_ID, 0],
            "audio_vae": [AUDIO_VAE_NODE_ID, 0],
        }, "draft Audio Drive lock")
    else:
        _require_inputs(prompt, "142", {"audio": [NATIVE_AUDIO_NODE_ID, 0]}, "draft video container audio")
        # The saved-latent patch may sit between the sampler and the audio decode.
        _require_latent(
            prompt, NATIVE_AUDIO_NODE_ID, "samples", ["125", 0],
            {"VRGDG_MiniMaxH3SaveLatent", "VRGDG_MiniMaxH3ApplyMaskedContinuation"},
            "draft native audio decode",
        )
    reference = prompt.get(CONDITIONING_NODE_ID, {})
    if reference.get("class_type") != "MiniMaxH3ReferenceToVideo":
        raise ValueError(
            f"The REF2VA MoE draft conditioning node is {reference.get('class_type')!r}, "
            "not MiniMaxH3ReferenceToVideo."
        )
    _require_inputs(prompt, "119", {"vae_name": VIDEO_VAE_NAME}, "INT8 video VAE")
    return True


def _underlying_latent(prompt, reference, pass_through_classes):
    """Resolve one level through a pass-through save/apply node the patches add."""
    if isinstance(reference, list) and len(reference) == 2:
        node = prompt.get(str(reference[0]))
        if isinstance(node, dict) and node.get("class_type") in pass_through_classes:
            inner = node.get("inputs", {}).get("latent")
            if isinstance(inner, list):
                return inner
    return reference


def _require_latent(prompt, node_id, field, expected, pass_through_classes, label):
    value = prompt.get(node_id, {}).get("inputs", {}).get(field)
    if _underlying_latent(prompt, value, pass_through_classes) != expected:
        raise ValueError(
            f"The REF2VA MoE workflow's {label} is wrong: node {node_id} {field} is {value!r}, "
            f"expected {expected!r}."
        )


def prompt_audio_mode(prompt):
    """The audio mode a built graph carries, derived from its own nodes.

    Built-in audio decodes Pass 1's generated audio (``LTXVAudioVAEDecode``);
    source audio drives the latent through ``VHS_LoadAudio`` +
    ``VRGDG_MiniMaxH3AudioDrive``. A graph with both, or with neither, is not one
    of the two production audio variants.
    """
    classes = {
        str(node.get("class_type") or "")
        for node in (prompt or {}).values()
        if isinstance(node, dict)
    }
    has_drive = bool(classes & SOURCE_AUDIO_CLASSES)
    has_native = bool(classes & NATIVE_AUDIO_CLASSES)
    if has_drive and has_native:
        raise ValueError(
            "The REF2VA MoE workflow carries both an Audio Drive path and a generated-audio decode; "
            "it must be exactly one audio mode."
        )
    if has_drive:
        return "input_audio"
    if has_native:
        return "built_in_audio"
    raise ValueError(
        "The REF2VA MoE workflow has no audio path: it needs either the Built-in MiniMax audio decode "
        "(LTXVAudioVAEDecode) or the Audio Drive pair (VHS_LoadAudio + VRGDG_MiniMaxH3AudioDrive)."
    )


def validate_prompt(prompt):
    """Refuse a graph that is not exactly the experimental REF2VA MoE two-pass graph."""
    if not isinstance(prompt, dict) or not prompt:
        raise ValueError("The REF2VA MoE workflow is empty.")

    allowed = ALL_REQUIRED_CLASSES | PATCH_CLASSES | {CHUNK_CLASS, SAGE_PATCH_CLASS}
    classes = [str(node.get("class_type") or "") for node in prompt.values() if isinstance(node, dict)]
    unexpected = sorted(set(classes) - allowed)
    if unexpected:
        raise ValueError(
            "The REF2VA MoE workflow contains nodes that are not part of the experimental graph: "
            + ", ".join(unexpected)
            + ". Nothing was queued."
        )
    chunk_ids = sorted(
        str(node_id) for node_id, node in prompt.items()
        if isinstance(node, dict) and node.get("class_type") == CHUNK_CLASS
    )
    if len(chunk_ids) > 1:
        raise ValueError("The REF2VA MoE workflow contains more than one chunked Pass 2 node.")
    chunk_id = chunk_ids[0] if chunk_ids else None
    audio_mode = prompt_audio_mode(prompt)
    required = REQUIRED_CLASSES[audio_mode]
    if chunk_id:
        required = (required - WHOLE_PASS2_CLASSES) | {CHUNK_CLASS}
    missing = sorted(required - set(classes))
    if missing:
        raise ValueError(
            f"The REF2VA MoE workflow is missing required nodes for audio_mode={audio_mode!r}: "
            + ", ".join(missing)
        )

    save_classes = {"VRGDG_MiniMaxH3SaveLatent"}
    apply_classes = {"VRGDG_MiniMaxH3ApplyMaskedContinuation"}

    # Sage Attention, if present, sits between each pass's model chain and its
    # sampler-side consumers. Exactly two (one per pass) or none.
    sage_ids = _sage_patch_ids(prompt)
    if sage_ids:
        sage_pass1_id, sage_pass2_id = _classify_sage_nodes(prompt, sage_ids)
        pass1_model_ref = [sage_pass1_id, 0]
        pass2_model_ref = [sage_pass2_id, 0]
    else:
        pass1_model_ref = ["20", 0]
        pass2_model_ref = ["207", 0]

    # Pass 1 model path: base -> non-Turbo expert [-> Sage patch].
    _require_inputs(prompt, "1", {"unet_name": CHECKPOINT_NAME}, "REF2VA INT8 checkpoint")
    _require_inputs(prompt, "20", {"model": ["1", 0], "experts_file": PASS1_EXPERT_FILE}, "Pass 1 non-Turbo expert")
    if sage_ids:
        _require_inputs(prompt, sage_pass1_id, {"model": ["20", 0]}, "Pass 1 Sage Attention patch")
        _require_inputs(prompt, sage_pass2_id, {"model": ["207", 0]}, "Pass 2 Sage Attention patch")
    _require_inputs(prompt, "124", {"model": pass1_model_ref}, "Pass 1 scheduler model")
    _require_inputs(prompt, "126", {"model": pass1_model_ref}, "Pass 1 guider model")
    _require_latent(
        prompt, PASS1_SAMPLER_NODE_ID, "latent_image",
        [CONDITIONING_NODE_ID, 1] if audio_mode == "built_in_audio" else [AUDIO_DRIVE_NODE_ID, 0],
        apply_classes, "Pass 1 sampler latent",
    )

    # Pass 2 model path: base -> Turbo4 expert -> bypass Turbo LoRA. The bypass
    # variant is required on a quantized INT8 base (the INT8 loader's README).
    _require_inputs(prompt, "21", {"model": ["1", 0], "experts_file": PASS2_EXPERT_FILE}, "Pass 2 Turbo4 expert")
    if prompt.get("207", {}).get("class_type") != "LoraLoaderBypassModelOnly":
        raise ValueError(
            "The REF2VA MoE workflow's Pass 2 LoRA node is "
            f"{prompt.get('207', {}).get('class_type')!r}, not LoraLoaderBypassModelOnly. "
            "A quantized INT8 base must use the bypass loader."
        )
    _require_inputs(prompt, "207", {"model": ["21", 0], "lora_name": TURBO_LORA_NAME, "strength_model": 1.0},
                    "Pass 2 Turbo LoRA")
    _require_inputs(prompt, "192", {"model": pass2_model_ref}, "Pass 2 scheduler model")

    # The whole-clip tail and the chunked tail share the same pass-2 model,
    # scheduler, sampler, scale and seed. The chunk node additionally receives
    # its own timing-stripped Reference-to-Video conditioning and the preserved
    # pass-1 AV latent. The latent-save patch may sit in front of either output.
    pass2_decode_source = ["194", 0]
    if chunk_id:
        for old_node_id in ("181", "182", "189", "193", "194", "211"):
            if old_node_id in prompt:
                raise ValueError(
                    f"The REF2VA MoE chunked workflow still contains whole-clip Pass 2 node {old_node_id}."
                )
        _require_latent(prompt, chunk_id, "latent", ["125", 0], save_classes, "chunked Pass 2 first-pass latent")
        _require_inputs(prompt, chunk_id, {
            "model": pass2_model_ref,
            "upscale_model": ["188", 0],
            "sampler": ["210", 0],
            "sigmas": ["192", 0],
            "scale": ["185", 0],
            "chunk_seconds": 3.0,
            "overlap_seconds": 1.6,
            "overlap_mode": "locked",
            "tail_trim_seconds": 0.7,
            "max_window_tokens": 0,
            "upscale": "per_window",
        }, "chunked Pass 2")
        chunk_inputs = prompt[chunk_id].get("inputs", {})
        if not isinstance(chunk_inputs.get("seed"), int) or not 0 <= chunk_inputs["seed"] <= 0xFFFFFFFFFFFFFFFF:
            raise ValueError("The REF2VA MoE chunked Pass 2 seed is invalid.")
        encode_ref = chunk_inputs.get("conditioning")
        encode_id = str(encode_ref[0]) if isinstance(encode_ref, list) and len(encode_ref) == 2 else ""
        encode = prompt.get(encode_id, {})
        if encode_id == CONDITIONING_NODE_ID or encode.get("class_type") != "MiniMaxH3ReferenceToVideo":
            raise ValueError("The REF2VA MoE chunked Pass 2 needs its own Reference-to-Video conditioning node.")
        _require_inputs(prompt, encode_id, {
            "clip": ["128", 0],
            "vae": ["119", 0],
            "audio_vae": ["120", 0],
            "ref_images.ref_image_0": ["180", 0],
        }, "chunked Pass 2 conditioning")
        prompt_ref = encode.get("inputs", {}).get("prompt")
        prompt_node_id = str(prompt_ref[0]) if isinstance(prompt_ref, list) and len(prompt_ref) == 2 else ""
        prompt_node = prompt.get(prompt_node_id, {})
        if prompt_node.get("class_type") != "PrimitiveStringMultiline" or not isinstance(
            prompt_node.get("inputs", {}).get("value"), str
        ):
            raise ValueError("The REF2VA MoE chunked Pass 2 prompt is not a plain text node.")
        if audio_mode == "input_audio":
            _require_inputs(prompt, encode_id, {
                "ref_audios.ref_audio_0": [SOURCE_AUDIO_NODE_ID, 0],
            }, "chunked Pass 2 reference audio")
        elif any(str(key).startswith("ref_audios") for key in encode.get("inputs", {})):
            raise ValueError("The REF2VA MoE built-in-audio chunked conditioning must not carry reference audio.")
        head_ref = chunk_inputs.get("head_latent")
        if head_ref is not None:
            head_id = str(head_ref[0]) if isinstance(head_ref, list) and len(head_ref) == 2 else ""
            if prompt.get(head_id, {}).get("class_type") != "VRGDG_MiniMaxH3LoadLatent":
                raise ValueError("The REF2VA MoE chunked continuation head does not come from Load Latent.")
            if "head_vae" in chunk_inputs and chunk_inputs["head_vae"] != ["119", 0]:
                raise ValueError("The REF2VA MoE chunked continuation head does not use the INT8 video VAE.")
        pass2_decode_source = [chunk_id, 0]
    else:
        _require_inputs(prompt, "193", {"model": pass2_model_ref}, "Pass 2 guider model")
        _require_latent(prompt, "181", "av_latent", ["125", 0], save_classes, "Pass 1 AV latent split")
        _require_inputs(prompt, "182", {"scale": ["185", 0], "upscale_model": ["188", 0]}, "learned latent upscale")
        _require_latent(prompt, "182", "latent", ["181", 0], save_classes, "learned latent upscale input")
        _require_latent(prompt, "189", "original_av_latent", ["125", 0], save_classes, "Pass 2 latent restore")
        _require_inputs(prompt, "189", {"upscaled_video_latent": ["182", 0]}, "Pass 2 latent restore")
        _require_latent(prompt, "194", "latent_image", ["189", 0], apply_classes, "Pass 2 sampler latent")

    # Decode and the final container. The audio path depends on the mode:
    # Built-in decodes Pass 1's generated audio; source audio is driven into the
    # Pass 1 latent and muxed unchanged from the Audio Drive node.
    _require_latent(prompt, "122", "samples", pass2_decode_source, save_classes, "Pass 2 video decode")
    _require_inputs(prompt, "122", {"vae": ["119", 0]}, "Pass 2 video decode")
    _require_inputs(prompt, "183", {"image": ["122", 0]}, "final resize")
    if audio_mode == "built_in_audio":
        if str(prompt.get(NATIVE_AUDIO_NODE_ID, {}).get("class_type")) != "LTXVAudioVAEDecode":
            raise ValueError(
                "The REF2VA MoE workflow's Pass 1 audio decode node is "
                f"{prompt.get(NATIVE_AUDIO_NODE_ID, {}).get('class_type')!r}, not LTXVAudioVAEDecode."
            )
        _require_latent(prompt, NATIVE_AUDIO_NODE_ID, "samples", ["125", 0], save_classes, "Pass 1 native audio decode")
        _require_inputs(prompt, NATIVE_AUDIO_NODE_ID, {"audio_vae": [AUDIO_VAE_NODE_ID, 0]}, "Pass 1 native audio decode")
        _require_inputs(
            prompt, FINAL_CONTAINER_NODE_ID,
            {"images": ["183", 0], "audio": [NATIVE_AUDIO_NODE_ID, 0], "frame_rate": FPS},
            "video container",
        )
    else:
        if str(prompt.get(SOURCE_AUDIO_NODE_ID, {}).get("class_type")) != "VHS_LoadAudio":
            raise ValueError(
                "The REF2VA MoE workflow's source-audio node is "
                f"{prompt.get(SOURCE_AUDIO_NODE_ID, {}).get('class_type')!r}, not VHS_LoadAudio."
            )
        if str(prompt.get(AUDIO_DRIVE_NODE_ID, {}).get("class_type")) != "VRGDG_MiniMaxH3AudioDrive":
            raise ValueError(
                "The REF2VA MoE workflow's audio lock node is "
                f"{prompt.get(AUDIO_DRIVE_NODE_ID, {}).get('class_type')!r}, not VRGDG_MiniMaxH3AudioDrive."
            )
        _require_inputs(
            prompt, SOURCE_AUDIO_NODE_ID,
            {"seek_seconds": 0, "duration": 0},
            "source audio loader",
        )
        audio_file = str(prompt.get(SOURCE_AUDIO_NODE_ID, {}).get("inputs", {}).get("audio_file") or "").strip()
        input_root = f"{h3_moe_proxy.ISOLATED_INPUT_ROOT}/"
        if not audio_file.startswith(input_root) or ".." in audio_file.split("/"):
            raise ValueError(
                "The REF2VA MoE source audio loader does not read a staged file inside "
                f"{input_root}: {audio_file!r}. The isolated server cannot read project paths."
            )
        _require_inputs(
            prompt, AUDIO_DRIVE_NODE_ID,
            {
                "av_latent": [CONDITIONING_NODE_ID, 1],
                "source_audio": [SOURCE_AUDIO_NODE_ID, 0],
                "audio_vae": [AUDIO_VAE_NODE_ID, 0],
            },
            "Audio Drive lock",
        )
        _require_latent(
            prompt, PASS1_SAMPLER_NODE_ID, "latent_image", [AUDIO_DRIVE_NODE_ID, 0],
            apply_classes, "Pass 1 source-audio latent",
        )
        if any(str(node_id) == NATIVE_AUDIO_NODE_ID for node_id in prompt):
            raise ValueError(
                "The REF2VA MoE source-audio workflow still carries the generated-audio decode node 19. "
                "The source track replaces it."
            )
        _require_inputs(
            prompt, FINAL_CONTAINER_NODE_ID,
            {"images": ["183", 0], "audio": [AUDIO_DRIVE_NODE_ID, 1], "frame_rate": FPS},
            "video container",
        )

    # Model files.
    _require_inputs(prompt, "128", {"type": "minimax", "device": "cpu"}, "CPU text encoder")
    _require_inputs(prompt, "119", {"vae_name": VIDEO_VAE_NAME}, "INT8 video VAE")
    audio_vae = prompt.get("120", {}).get("inputs", {}).get("vae_name")
    if _basename(audio_vae) != AUDIO_VAE_BASENAME:
        raise ValueError(f"The REF2VA MoE workflow's audio VAE is {audio_vae!r}, not {AUDIO_VAE_NAME!r}.")
    _require_inputs(prompt, "188", {"model_name": LATENT_UPSCALER_NAME}, "learned latent upscaler")

    # Step counts stay scene-driven, but must be sane.
    pass1_steps = prompt.get("124", {}).get("inputs", {}).get("steps")
    pass2_steps = prompt.get("190", {}).get("inputs", {}).get("value")
    for label, value in (("Pass 1", pass1_steps), ("Pass 2", pass2_steps)):
        if not isinstance(value, int) or not 1 <= value <= 1000:
            raise ValueError(f"The REF2VA MoE workflow's {label} step count is invalid: {value!r}.")
    for label, node_id, field in (("Pass 1", "124", "denoise"), ("Pass 2", "191", "value")):
        value = prompt.get(node_id, {}).get("inputs", {}).get(field)
        if not isinstance(value, (int, float)) or not 0.0 <= float(value) <= 1.0:
            raise ValueError(f"The REF2VA MoE workflow's {label} denoise is invalid: {value!r}.")

    reference = prompt.get("136", {})
    if reference.get("class_type") != "MiniMaxH3ReferenceToVideo":
        raise ValueError(
            f"The REF2VA MoE workflow's conditioning node is {reference.get('class_type')!r}, not "
            "MiniMaxH3ReferenceToVideo."
        )
    reference_inputs = reference.get("inputs", {})
    banned_inputs = ["first_frame", "last_frame", "ref_videos", "ref_video_audios"]
    if audio_mode == "built_in_audio":
        # Generated audio needs no reference audio; the production built-in graph
        # has none, and a stray one would condition the model on another track.
        banned_inputs.append("ref_audios")
    for banned in banned_inputs:
        if any(str(key) == banned or str(key).startswith(f"{banned}.") for key in reference_inputs):
            raise ValueError(
                f"The REF2VA MoE workflow must not carry a {banned!r} input. This profile renders from "
                "reference images only."
            )
    if audio_mode == "input_audio":
        # The production Audio Drive graph exposes the same track as <Audio 1>.
        if reference_inputs.get("ref_audios.ref_audio_0") != [SOURCE_AUDIO_NODE_ID, 0]:
            raise ValueError(
                "The REF2VA MoE source-audio workflow does not expose the staged track as ref_audio_0 "
                f"(got {reference_inputs.get('ref_audios.ref_audio_0')!r}), so the prompt could not use <Audio 1>."
            )
        extra_ref_audio = sorted(
            str(key) for key in reference_inputs
            if str(key).startswith("ref_audios.") and str(key) != "ref_audios.ref_audio_0"
        )
        if extra_ref_audio:
            raise ValueError(
                "The REF2VA MoE source-audio workflow carries reference audio slots beyond ref_audio_0: "
                + ", ".join(extra_ref_audio)
            )
    if reference_inputs.get("vae") != ["119", 0] or reference_inputs.get("audio_vae") != ["120", 0]:
        raise ValueError("The REF2VA MoE workflow's reference conditioning does not read the INT8 video and fp32 audio VAEs.")
    if reference_inputs.get("ref_image_size") not in {"match", "max"}:
        raise ValueError(
            f"The REF2VA MoE workflow's ref_image_size is {reference_inputs.get('ref_image_size')!r}."
        )
    if reference_inputs.get("ref_images.ref_image_0") != ["180", 0]:
        raise ValueError("The REF2VA MoE workflow does not take its first reference image from the media loader (node 180).")

    prompt_text = str(reference_inputs.get("prompt") or "").strip()
    if not prompt_text:
        raise ValueError("The REF2VA MoE workflow has no video prompt.")
    for field in ("width", "height"):
        value = reference_inputs.get(field)
        if not isinstance(value, list) or len(value) != 2:
            raise ValueError(f"The REF2VA MoE workflow's {field} must be linked to the aligned first-pass size.")

    length = prompt.get("131", {}).get("inputs", {})
    if not isinstance(length.get("values.a"), list):
        raise ValueError("The REF2VA MoE workflow's frame length is not linked to the duration input.")

    media_inputs = prompt.get("180", {}).get("inputs", {})
    try:
        staged_images = json.loads(media_inputs.get("image_paths") or "[]")
        staged_videos = json.loads(media_inputs.get("video_references") or "[]")
    except (TypeError, ValueError) as exc:
        raise ValueError("The REF2VA MoE workflow's reference media is not valid JSON.") from exc
    if not isinstance(staged_images, list) or not staged_images:
        raise ValueError("The REF2VA MoE workflow has no staged reference image.")
    if len(staged_images) > MAX_REFERENCE_IMAGES:
        raise ValueError("The REF2VA MoE workflow has too many reference images.")
    for name in staged_images:
        if not isinstance(name, str) or not name.strip() or name.startswith("/") or ".." in name.split("/"):
            raise ValueError(f"The REF2VA MoE workflow's staged image name is unusable: {name!r}.")
    if staged_videos:
        raise ValueError("The REF2VA MoE workflow must not queue video references.")

    prefix = str(prompt.get("142", {}).get("inputs", {}).get("filename_prefix") or "").strip()
    if not prefix or prefix.startswith("/") or ".." in prefix.split("/"):
        raise ValueError(f"The REF2VA MoE workflow's output prefix is invalid: {prefix!r}.")
    if not prefix.startswith(f"{OUTPUT_SUBDIR}/") or not prefix.endswith("_stage2"):
        raise ValueError(
            f"The REF2VA MoE workflow's output prefix must start with {OUTPUT_SUBDIR}/ and end with _stage2."
        )
    return True


def _require_inputs(prompt, node_id, expected, label):
    inputs = prompt.get(node_id, {}).get("inputs", {})
    for name, value in expected.items():
        if inputs.get(name) != value:
            raise ValueError(
                f"The REF2VA MoE workflow's {label} is wrong: node {node_id} {name} is {inputs.get(name)!r}, "
                f"expected {value!r}."
            )


def free_cache_prompt():
    """The verified cache-release graph, submitted after a successful render."""
    return copy.deepcopy(FREE_CACHE_PROMPT)
