"""Opt-in experimental REF2VA MoE two-pass profile: graph contract, refusals, routing.

These tests never start a server, a GPU job, an LLM or a render. The isolated
server, image upload, expert files, continuation patches and timing plan are
injected, so every branch can be exercised on a machine without ComfyUI, torch
or the experiment container.
"""

import ast
import copy
import hashlib
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "runner" / "minimax_ref2va_moe.py"
SHARED_PATH = ROOT / "runner" / "h3_moe_shared.py"
PROXY_PATH = ROOT / "runner" / "h3_moe_proxy.py"
FL2V_MODULE_PATH = ROOT / "runner" / "minimax_int8_moe.py"
TEMPLATE_PATH = ROOT / "Workflows" / "UsedForUIDoNotTouch" / "minimax_h3_ref2va_moe_2pass_experimental_api.json"
SINGLE_TEMPLATE_PATH = ROOT / "Workflows" / "UsedForUIDoNotTouch" / "minimax_h3_ref2va_moe_experimental_api.json"
FL2V_TEMPLATE_PATH = ROOT / "Workflows" / "UsedForUIDoNotTouch" / "minimax_h3_int8_moe_experimental_api.json"
PATCHES_PATH = ROOT / "runner" / "minimax_patches.py"
PRODUCTION_2PASS_TEMPLATE_PATH = (
    ROOT / "Workflows" / "UsedForUIDoNotTouch" / "minimax_audio_driven_builder_latent_upscale_2pass_api.json"
)
sys.path.insert(0, str(ROOT.parent))
apply_chunked_pass2 = importlib.import_module(
    f"{ROOT.name}.runner.minimax_chunked_pass2"
).apply_chunked_pass2
build_minimax_draft = importlib.import_module(
    f"{ROOT.name}.runner.minimax_drafts"
)._build_minimax_draft

ISOLATED_INPUT_ROOT = "/workspace/ComfyUI/input"
STAGED_AUDIO = f"{ISOLATED_INPUT_ROOT}/h3_moe_audio_staging/h3_moe_audio_0123456789ab.wav"

PASS1_EXPERT = "h3_moe_minimax-h3_ref2va_pruned_int8_convrot.safetensors"
PASS2_EXPERT = "h3_moe_int8_ref2va_turbo4.safetensors"
TURBO_LORA = "Minimax-H3/minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors"
UPSCALER = "minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors"
BASE_MODEL = "minimax_h3_ref2va_pruned_int8_convrot.safetensors"
BASE_METADATA = {
    "h3_moe": "shared_e8t1",
    "layers": "15-34",
    "num_experts": "8",
    "lora_merged": "step-60",
    "lora_scale": "1.0",
    "base_file": BASE_MODEL,
}


class H3MoEUnavailable(RuntimeError):
    pass


def _set_input(prompt, node_id, input_name, value):
    node = prompt.get(str(node_id))
    if not isinstance(node, dict):
        raise KeyError(f"API prompt node {node_id} was not found.")
    node.setdefault("inputs", {})[input_name] = value


def _load_template(_path):
    return str(TEMPLATE_PATH), copy.deepcopy(json.loads(TEMPLATE_PATH.read_text(encoding="utf-8")))


def _first(payload, *keys, default=None):
    for key in keys:
        if key in payload and payload.get(key) is not None:
            return payload.get(key)
    return default


def _int(payload, key, default, minimum=1, maximum=16384):
    try:
        value = int(payload.get(key, default))
    except Exception:
        value = default
    return max(minimum, min(maximum, value))


def _float(payload, key, default, minimum=-100.0, maximum=100.0):
    try:
        value = float(payload.get(key, default))
    except Exception:
        value = default
    return max(minimum, min(maximum, value))


def _bool(payload, key, default=False):
    value = payload.get(key, default)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def _image_paths(payload):
    raw = _first(payload, "image_paths", "reference_images", "images", default=[])
    if isinstance(raw, str):
        raw = json.loads(raw or "[]")
    paths = [
        str(item.get("path") if isinstance(item, dict) else item).strip()
        for item in (raw if isinstance(raw, list) else [])
        if str(item if not isinstance(item, dict) else item.get("path") or "").strip()
    ]
    if len(paths) > 9:
        raise ValueError(f"MiniMax H3 supports at most 9 reference images; received {len(paths)}.")
    return paths


def _frame_size(megapixels, aspect_ratio="16:9 (Widescreen)"):
    parts = str(aspect_ratio or "16:9").split(":")
    ratio_w = int(parts[0]) if parts and parts[0].strip().isdigit() else 16
    ratio_h = int(parts[1]) if len(parts) > 1 and parts[1].strip().isdigit() else 9
    scale = math.sqrt(float(megapixels) * 1048576 / (ratio_w * ratio_h))
    return (
        int(math.floor(ratio_w * scale / 32 + 0.5)) * 32,
        int(math.floor(ratio_h * scale / 32 + 0.5)) * 32,
    )


class _Timing:
    def __init__(self, **values):
        self.__dict__.update(values)

    def to_dict(self):
        return dict(self.__dict__)


def _timing(timeline_start, timeline_end, warmup_frames=0, cooldown_frames=0,
            source_start_seconds=None, source_duration_seconds=None, pad_warmup=False, **_kwargs):
    scene = float(timeline_end) - float(timeline_start)
    if scene <= 0:
        raise ValueError("timeline_end_seconds must be greater than timeline_start_seconds.")
    requested_warmup = float(warmup_frames) / 24.0
    source_start = float(timeline_start if source_start_seconds is None else source_start_seconds)
    available_warmup = min(requested_warmup, source_start)
    actual_warmup = requested_warmup if pad_warmup else available_warmup
    context_duration = actual_warmup + scene + float(cooldown_frames or 0) / 24.0
    context_frames = int(math.ceil(context_duration * 24))
    h3_frames = max(5, context_frames + (5 - context_frames % 17) % 17)
    return _Timing(
        workflow_duration_input_seconds=context_frames / 24,
        h3_frame_count=h3_frames,
        final_trim_start_seconds=actual_warmup,
        final_trim_duration_seconds=scene,
        final_frame_count=max(1, int(math.floor(timeline_end * 24 + 0.5) - math.floor(timeline_start * 24 + 0.5))),
        actual_warmup_seconds=actual_warmup,
        audio_trim_start_seconds=source_start - available_warmup,
        audio_trim_duration_seconds=actual_warmup + scene,
        audio_leading_padding_seconds=actual_warmup - available_warmup,
        context_frames=context_frames,
    )


def _probe_duration(_path):
    return 300.0


def _trim_audio(source_path, project_folder, scene_number, timing):
    target = os.path.join(project_folder, "minimax_h3_scene_audio", f"scene_audio_{int(scene_number):04d}.wav")
    os.makedirs(os.path.dirname(target), exist_ok=True)
    with open(target, "wb") as handle:
        handle.write(b"scene-audio-stub")
    return {
        "audio_path": target,
        "start": timing.audio_trim_start_seconds,
        "duration": timing.audio_trim_duration_seconds,
        "format": "pcm_s16le_wav",
    }


def _continuity_mode(payload):
    mode = str(payload.get("continuity_mode") or "").strip().lower().replace("-", "_").replace(" ", "_")
    if mode in {"latent", "latent_continuation", "continuation", "latent_masked", "latent_masked_av"}:
        return "latent_continuation_masked"
    return mode


def _warmup(payload):
    return int(payload.get("pre_frames") or payload.get("warmup_frames") or 0)


def _cooldown(payload):
    return int(payload.get("tail_loss_frames") or payload.get("cooldown_frames") or 0)


ASPECT_RATIOS = {
    "1:1 (Square)", "2:3 (Portrait Photo)", "3:2 (Photo)", "3:4 (Portrait Standard)",
    "4:3 (Standard)", "9:16 (Portrait Widescreen)", "16:9 (Widescreen)", "21:9 (Ultrawide)",
}


def _proxy_stub(**overrides):
    def _unreachable(*_args, **_kwargs):
        raise H3MoEUnavailable("stub")

    namespace = types.SimpleNamespace(
        H3MoEUnavailable=H3MoEUnavailable,
        base_url=lambda: "http://h3-moe-experiment:8188",
        output_subdir=lambda: os.environ.get("VRGDG_H3_MOE_OUTPUT_SUBDIR", "h3_int8_moe_experimental"),
        experts_dir=lambda: "",
        upload_image=_unreachable,
        upload_audio=_unreachable,
        object_info=_unreachable,
        queue_prompt=_unreachable,
        history=_unreachable,
        queue_state=_unreachable,
        interrupt=_unreachable,
        AUDIO_UPLOAD_SUBFOLDER="h3_moe_audio_staging",
        ISOLATED_INPUT_ROOT="/workspace/ComfyUI/input",
        MAX_AUDIO_UPLOAD_BYTES=24 * 1024 * 1024,
    )
    for key, value in overrides.items():
        setattr(namespace, key, value)
    return namespace


class _ExecNamespace:
    def __init__(self, globals_dict):
        object.__setattr__(self, "_globals", globals_dict)

    def __getattr__(self, name):
        try:
            return object.__getattribute__(self, "_globals")[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def __setattr__(self, name, value):
        object.__getattribute__(self, "_globals")[name] = value


def load_shared_module():
    spec = importlib.util.spec_from_file_location("h3_moe_shared_under_test", SHARED_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_module(proxy=None, shared=None, continuation_patch=None, save_latent_patch=None):
    tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"), filename=str(MODULE_PATH))
    body = [node for node in tree.body if not isinstance(node, (ast.Import, ast.ImportFrom))]
    namespace = {
        "copy": copy,
        "hashlib": __import__("hashlib"),
        "json": json,
        "os": os,
        "random": __import__("random"),
        "re": __import__("re"),
        "shutil": __import__("shutil"),
        "tempfile": tempfile,
        "__file__": str(MODULE_PATH),
        "h3_moe_proxy": proxy or _proxy_stub(),
        "h3_moe_shared": shared or load_shared_module(),
        "apply_chunked_pass2": apply_chunked_pass2,
        "_load_api_template": _load_template,
        "_set_api_input": _set_input,
        "_fall_back_from_unavailable_rtx_vsr": lambda prompt: [],
        "_minimax_h3_cooldown_frames": _cooldown,
        "_minimax_h3_effective_warmup_frames": _warmup,
        "_minimax_h3_latent_continuation_mode": _continuity_mode,
        "_patch_minimax_h3_latent_continuation": continuation_patch or (
            lambda prompt, payload: {"enabled": False, "reason": "stub"}
        ),
        "_patch_minimax_h3_save_latent": save_latent_patch or (
            lambda prompt, payload, timing: {"enabled": False, "reason": "stub"}
        ),
        "_MINIMAX_H3_ASPECT_RATIOS": ASPECT_RATIOS,
        "_minimax_h3_image_paths": _image_paths,
        "_probe_media_duration_seconds": _probe_duration,
        "_trim_minimax_h3_audio_context": _trim_audio,
        "_bool_payload": _bool,
        "_first_payload_value": _first,
        "_float_payload": _float,
        "_int_payload": _int,
        "calculate_minimax_h3_timing": _timing,
        "frame_size": _frame_size,
    }
    exec(compile(ast.Module(body=body, type_ignores=[]), str(MODULE_PATH), "exec"), namespace)
    return _ExecNamespace(namespace)


def load_fl2v_module(proxy=None):
    tree = ast.parse(FL2V_MODULE_PATH.read_text(encoding="utf-8"), filename=str(FL2V_MODULE_PATH))
    body = [node for node in tree.body if not isinstance(node, (ast.Import, ast.ImportFrom))]
    namespace = {
        "copy": copy,
        "hashlib": __import__("hashlib"),
        "json": json,
        "os": os,
        "re": __import__("re"),
        "struct": __import__("struct"),
        "__file__": str(FL2V_MODULE_PATH),
        "h3_moe_proxy": proxy or _proxy_stub(),
        "_load_api_template": lambda _path: (
            str(FL2V_TEMPLATE_PATH),
            copy.deepcopy(json.loads(FL2V_TEMPLATE_PATH.read_text(encoding="utf-8"))),
        ),
        "_set_api_input": _set_input,
        "_minimax_h3_image_paths": _image_paths,
        "_bool_payload": _bool,
        "_first_payload_value": _first,
        "_float_payload": _float,
        "_int_payload": _int,
        "calculate_minimax_h3_timing": _timing,
        "frame_size": _frame_size,
    }
    exec(compile(ast.Module(body=body, type_ignores=[]), str(FL2V_MODULE_PATH), "exec"), namespace)
    return _ExecNamespace(namespace)


def node_info_with(
    experts=(PASS1_EXPERT, PASS2_EXPERT),
    checkpoints=(BASE_MODEL,),
    classes=None,
    loras=(TURBO_LORA,),
    upscalers=(UPSCALER,),
):
    template = json.loads(TEMPLATE_PATH.read_text(encoding="utf-8"))
    base_classes = {node["class_type"] for node in template.values()} | {
        "VRGDG_MiniMaxH3LoadLatent", "VRGDG_MiniMaxH3ApplyMaskedContinuation", "VRGDG_MiniMaxH3SaveLatent",
        "VRGDG_MiniMaxH3ChunkedPass2", "VHS_LoadAudio", "VRGDG_MiniMaxH3AudioDrive",
    }
    info = {name: {"input": {"required": {}}} for name in (classes or base_classes)}
    info["MiniMaxH3INT8FastLoader"] = {"input": {"required": {"unet_name": [list(checkpoints)]}}}
    info["H3MoEApply"] = {"input": {"required": {"experts_file": [list(experts)]}}}
    info["LoraLoaderBypassModelOnly"] = {"input": {"required": {"lora_name": [list(loras)]}}}
    info["VRGDG_MiniMaxH3LatentUpscaleModelLoader"] = {"input": {"required": {"model_name": [list(upscalers)]}}}
    info["VAELoader"] = {"input": {"required": {"vae_name": [[
        "minimax_h3_video_vae_int8_convrot.safetensors",
        "Minimax-H3/minimax_h3_audio_vae_fp32.safetensors",
    ]]}}}
    info["CLIPLoader"] = {"input": {"required": {"clip_name": [[
        "Minimax-H3/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
    ]]}}}
    # The isolated server runs the same KJNodes as production, so the Sage
    # Attention patch node and its "auto" mode are available there.
    info["PathchSageAttentionKJ"] = {"input": {"required": {
        "model": ["MODEL"],
        "sage_attention": [["disabled", "auto", "sageattn_qk_int8_pv_fp16_cuda"]],
    }}}
    return info


VALID_PAYLOAD = {
    "project_folder": "",
    "scene_number": 3,
    "experimental_profile": "ref2va_moe",
    "video_mode": "reference_to_video",
    "audio_mode": "built_in_audio",
    "pipeline": "standard",
    "render_pass": "two_pass",
    "continuity_mode": "off",
    "prompt": "<Picture 1> breathes and blinks once.",
    "timeline_start_seconds": 4.0,
    "timeline_end_seconds": 9.0,
    "seed": 7,
    "aspect_ratio": "16:9 (Widescreen)",
    "megapixels": 0.4147,
    "final_width": 864,
    "final_height": 480,
    "latent_upscale_scale": 2.0,
    "latent_upscaler_name": UPSCALER,
    "pass1_steps": 20,
    "pass1_denoise": 1.0,
    "pass1_sampler_name": "res_multistep",
    "pass1_scheduler": "simple",
    "pass1_seed": 7,
    "pass2_steps": 2,
    "pass2_denoise": 0.2,
    "pass2_sampler_name": "res_multistep",
    "pass2_scheduler": "simple",
    "pass2_seed": 11,
    "two_pass_lora_name": TURBO_LORA,
    "two_pass_lora_strength": 1.0,
    "two_pass_low_vram_h3": False,
    "pass2_chunking": "off",
    "pass2_chunking_min_seconds": 8,
    "final_resize_method": "nvidia_rtx_vsr",
    "output_crf": 19,
    "diffusion_model_name": BASE_MODEL,
    "clip_name": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
    "video_vae_name": "minimax_h3_video_vae_int8_convrot.safetensors",
    "audio_vae_name": "minimax_h3_audio_vae_fp32.safetensors",
    "use_turbo_lora": False,
    "use_loras": False,
    "lora_count": 0,
    "loras": [],
    "use_dmad": False,
    "sigma_pass1_enabled": False,
    "sigma_pass2_enabled": False,
    "use_te_speed": False,
    "use_feedforward": False,
    "use_block_sparse_attention": False,
    "use_fast_vae_decode": False,
    "use_memory_efficient_sage_attention": False,
    "sage_attention": "auto",
    "last_frame_path": "",
    "video_references": [],
    "ref_image_size": "match",
    "image_paths": [],
    "pre_frames": 0,
    "tail_loss_frames": 0,
}


def _write_expert(path, metadata):
    header = {"__metadata__": metadata}
    header.update({f"t{i}": {} for i in range(4)})
    blob = json.dumps(header).encode("utf-8")
    with open(path, "wb") as handle:
        handle.write(len(blob).to_bytes(8, "little") + blob)
    with open(path, "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


class _Workspace(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.project = os.path.join(self.tmp.name, "My Project")
        os.makedirs(self.project, exist_ok=True)
        self.image = os.path.join(self.project, "reference_0003.png")
        with open(self.image, "wb") as handle:
            handle.write(b"\x89PNG\r\n\x1a\n" + b"0" * 64)
        # The source track the Builder would have trimmed for this scene. The
        # runner only checks that the path exists; trimming and staging are
        # injected, so a placeholder WAV is enough here.
        self.audio = os.path.join(self.project, "source_track.wav")
        with open(self.audio, "wb") as handle:
            handle.write(b"RIFF" + (36).to_bytes(4, "little") + b"WAVE" + b"0" * 64)
        # Fake experts plus their real sha256, so both hash checks are exercised
        # without the ~17 GB downloads. They are injected as the expected hashes.
        self.expert_dir = os.path.join(self.tmp.name, "experts")
        os.makedirs(self.expert_dir, exist_ok=True)
        self.pass1_path = os.path.join(self.expert_dir, PASS1_EXPERT)
        self.pass2_path = os.path.join(self.expert_dir, PASS2_EXPERT)
        self.pass1_sha256 = _write_expert(self.pass1_path, dict(BASE_METADATA))
        self.pass2_sha256 = _write_expert(self.pass2_path, {
            **BASE_METADATA, "extra_loras": "minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors@1",
        })

    def payload(self, **overrides):
        payload = copy.deepcopy(VALID_PAYLOAD)
        payload["project_folder"] = self.project
        payload["image_paths"] = [self.image]
        payload.update(overrides)
        return payload

    def source_payload(self, **overrides):
        """The same scene, driven by its own track (the music-video default)."""
        payload = self.payload(
            audio_mode="input_audio",
            audio_path=self.audio,
            source_start_seconds=4.0,
            source_duration_seconds=300.0,
        )
        payload.update(overrides)
        return payload

    @staticmethod
    def stage_audio(_path):
        return STAGED_AUDIO

    def build(self, mod, payload, uploader=None, node_info=None, **kwargs):
        kwargs.setdefault("audio_uploader", self.stage_audio)
        return mod.build_prompt(
            payload,
            image_uploader=uploader or (lambda path: "h3_int8_moe_staging/staged.png"),
            node_info_provider=(lambda: node_info or node_info_with()),
            expert_dir=self.expert_dir,
            expected_pass1_sha256=self.pass1_sha256,
            expected_pass2_sha256=self.pass2_sha256,
            output_root=self.tmp.name,
            **kwargs,
        )


class GraphContractTests(_Workspace):
    def test_builds_exactly_the_two_pass_graph(self):
        mod = load_module()
        built = self.build(mod, self.payload())
        prompt = built["prompt"]

        # Pass 1: base -> non-Turbo expert, full denoise, no LoRA.
        self.assertEqual(prompt["1"]["class_type"], "MiniMaxH3INT8FastLoader")
        self.assertEqual(prompt["1"]["inputs"]["unet_name"], mod.CHECKPOINT_NAME)
        self.assertEqual(prompt["20"]["class_type"], "H3MoEApply")
        self.assertEqual(prompt["20"]["inputs"]["model"], ["1", 0])
        self.assertEqual(prompt["20"]["inputs"]["experts_file"], PASS1_EXPERT)
        # Sage Attention auto sits between each pass's last model clone and its
        # sampler-side consumers; disabled leaves these two links untouched.
        self.assertEqual(prompt["230"]["class_type"], "PathchSageAttentionKJ")
        self.assertEqual(prompt["230"]["inputs"], {"model": ["20", 0], "sage_attention": "auto"})
        self.assertEqual(prompt["124"]["inputs"]["model"], ["230", 0])
        self.assertEqual(prompt["126"]["inputs"]["model"], ["230", 0])
        self.assertEqual(prompt["124"]["inputs"]["steps"], 20)
        self.assertEqual(prompt["124"]["inputs"]["denoise"], 1.0)
        self.assertEqual(prompt["123"]["inputs"]["sampler_name"], "res_multistep")
        self.assertEqual(prompt["125"]["inputs"]["latent_image"], ["136", 1])

        # Pass 2: base -> Turbo4 expert -> Turbo LoRA, low denoise.
        self.assertEqual(prompt["21"]["class_type"], "H3MoEApply")
        self.assertEqual(prompt["21"]["inputs"]["model"], ["1", 0])
        self.assertEqual(prompt["21"]["inputs"]["experts_file"], PASS2_EXPERT)
        self.assertEqual(prompt["207"]["class_type"], "LoraLoaderBypassModelOnly")
        self.assertEqual(prompt["207"]["inputs"]["model"], ["21", 0])
        self.assertEqual(prompt["207"]["inputs"]["lora_name"], TURBO_LORA)
        self.assertEqual(prompt["207"]["inputs"]["strength_model"], 1.0)
        self.assertEqual(prompt["231"]["class_type"], "PathchSageAttentionKJ")
        self.assertEqual(prompt["231"]["inputs"], {"model": ["207", 0], "sage_attention": "auto"})
        self.assertEqual(prompt["192"]["inputs"]["model"], ["231", 0])
        self.assertEqual(prompt["193"]["inputs"]["model"], ["231", 0])
        self.assertEqual(prompt["190"]["inputs"]["value"], 2)
        self.assertEqual(prompt["191"]["inputs"]["value"], 0.2)
        self.assertEqual(prompt["210"]["inputs"]["sampler_name"], "res_multistep")

        # Learned latent upscale between the passes, preserving the pass-1 AV latent.
        self.assertEqual(prompt["181"]["class_type"], "MiniMaxH3AVLatentSeparateT8")
        self.assertEqual(prompt["181"]["inputs"]["av_latent"], ["125", 0])
        self.assertEqual(prompt["182"]["class_type"], "VRGDG_MiniMaxH3LearnedLatentUpscale")
        self.assertEqual(prompt["182"]["inputs"]["latent"], ["181", 0])
        self.assertEqual(prompt["182"]["inputs"]["scale"], ["185", 0])
        self.assertEqual(prompt["188"]["inputs"]["model_name"], UPSCALER)
        self.assertEqual(prompt["189"]["inputs"]["original_av_latent"], ["125", 0])
        self.assertEqual(prompt["189"]["inputs"]["upscaled_video_latent"], ["182", 0])
        self.assertEqual(prompt["194"]["inputs"]["latent_image"], ["189", 0])

        # Decode, native audio from Pass 1, final container.
        self.assertEqual(prompt["122"]["inputs"]["samples"], ["194", 0])
        self.assertEqual(prompt["19"]["class_type"], "LTXVAudioVAEDecode")
        self.assertEqual(prompt["19"]["inputs"]["samples"], ["125", 0])
        self.assertEqual(prompt["142"]["inputs"]["images"], ["183", 0])
        self.assertEqual(prompt["142"]["inputs"]["audio"], ["19", 0])

        # Reference bindings and model files.
        self.assertEqual(prompt["136"]["class_type"], "MiniMaxH3ReferenceToVideo")
        self.assertEqual(prompt["136"]["inputs"]["vae"], ["119", 0])
        self.assertEqual(prompt["136"]["inputs"]["audio_vae"], ["120", 0])
        self.assertEqual(prompt["136"]["inputs"]["ref_images.ref_image_0"], ["180", 0])
        self.assertEqual(prompt["136"]["inputs"]["ref_image_size"], "match")
        self.assertNotIn("first_frame", prompt["136"]["inputs"])
        self.assertNotIn("last_frame", prompt["136"]["inputs"])
        self.assertFalse(any(str(key).startswith("ref_videos") for key in prompt["136"]["inputs"]))
        self.assertFalse(any(str(key).startswith("ref_audios") for key in prompt["136"]["inputs"]))
        self.assertEqual(prompt["128"]["inputs"]["device"], "cpu")
        self.assertEqual(prompt["119"]["inputs"]["vae_name"], "minimax_h3_video_vae_int8_convrot.safetensors")
        self.assertEqual(prompt["120"]["inputs"]["vae_name"], "Minimax-H3/minimax_h3_audio_vae_fp32.safetensors")
        self.assertEqual(json.loads(prompt["180"]["inputs"]["image_paths"]), ["h3_int8_moe_staging/staged.png"])
        self.assertEqual(json.loads(prompt["180"]["inputs"]["video_references"]), [])
        self.assertEqual(prompt["138"]["inputs"]["value"], "<Picture 1> breathes and blinks once.")

        # No FL2V checkpoint, expert or loRA anywhere.
        text = json.dumps(prompt)
        self.assertNotIn("fl2va", text)
        self.assertNotIn("turbo8", text)
        self.assertNotIn("DiffusionModelLoaderKJ", text)

        # Result reporting.
        self.assertEqual(built["experimental_profile"], "h3_ref2va_moe_experimental")
        self.assertEqual(built["experimental_profile_value"], "ref2va_moe")
        self.assertEqual(built["two_pass"]["pass1_steps"], 20)
        self.assertEqual(built["two_pass"]["pass2_steps"], 2)
        self.assertEqual(built["two_pass"]["pass1_expert"], PASS1_EXPERT)
        self.assertEqual(built["two_pass"]["pass2_expert"], PASS2_EXPERT)
        self.assertEqual(built["two_pass"]["latent_upscale_scale"], 2.0)
        self.assertTrue(built["turbo_settings"]["enabled"])
        self.assertTrue(built["turbo_settings"]["baked_into_expert"])
        self.assertEqual(built["server"]["pass1_expert"], PASS1_EXPERT)
        self.assertEqual(built["server"]["pass2_expert"], PASS2_EXPERT)
        self.assertTrue(built["server"]["experts"]["pass1"]["expert_hash_verified"])
        self.assertTrue(built["server"]["experts"]["pass2"]["expert_hash_verified"])
        self.assertEqual(built["server"]["experts"]["pass2"]["expert_sha256"], self.pass2_sha256)
        self.assertTrue(built["server"]["experts"]["pass2"]["turbo_folded"])
        self.assertEqual(built["post_render_trim"]["duration"], 5.0)
        self.assertIn("2 Pass", built["experiment_note"])

        # Final clip carries _stage2 so the Builder's existing two-pass selection picks it.
        self.assertTrue(prompt["142"]["inputs"]["filename_prefix"].startswith("h3_ref2va_moe/"))
        self.assertTrue(prompt["142"]["inputs"]["filename_prefix"].endswith("_stage2"))

    def test_auto_chunks_a_long_source_audio_scene_and_validates(self):
        mod = load_module()
        built = self.build(mod, self.source_payload(
            timeline_end_seconds=14.0,
            pass2_chunking="auto",
            pass2_chunking_min_seconds=8,
        ))
        decision = built["chunked_pass2"]
        self.assertTrue(decision["enabled"])
        self.assertEqual(decision["windows"], 6)
        self.assertEqual(decision["rendered_seconds"], 10.125)
        prompt = built["prompt"]
        chunk_id = decision["chunk_node_id"]
        self.assertEqual(prompt[chunk_id]["class_type"], "VRGDG_MiniMaxH3ChunkedPass2")
        self.assertEqual(prompt[chunk_id]["inputs"]["model"], ["231", 0])
        self.assertEqual(prompt[chunk_id]["inputs"]["sigmas"], ["192", 0])
        self.assertEqual(prompt[chunk_id]["inputs"]["upscale_model"], ["188", 0])
        self.assertEqual(prompt[chunk_id]["inputs"]["scale"], ["185", 0])
        self.assertEqual(prompt["122"]["inputs"]["samples"], [chunk_id, 0])
        for old_node_id in ("181", "182", "189", "193", "194", "211"):
            self.assertNotIn(old_node_id, prompt)
        encode_id = decision["encode_node_id"]
        self.assertEqual(prompt[encode_id]["class_type"], "MiniMaxH3ReferenceToVideo")
        self.assertEqual(prompt[encode_id]["inputs"]["ref_audios.ref_audio_0"], ["171", 0])
        self.assertEqual(prompt[encode_id]["inputs"]["ref_images.ref_image_0"], ["180", 0])
        self.assertEqual(prompt["142"]["inputs"]["audio"], ["172", 1])
        self.assertIs(built["two_pass"]["chunked_pass2"], decision)
        self.assertTrue(mod.validate_prompt(prompt))

    def test_auto_keeps_a_short_scene_on_the_whole_clip_pass(self):
        mod = load_module()
        built = self.build(mod, self.payload(pass2_chunking="auto"))
        self.assertFalse(built["chunked_pass2"]["enabled"])
        self.assertIn("not longer than 8", built["chunked_pass2"]["reason"])
        self.assertNotIn("VRGDG_MiniMaxH3ChunkedPass2", {
            node.get("class_type") for node in built["prompt"].values()
        })
        self.assertTrue(mod.validate_prompt(built["prompt"]))

    def test_auto_requires_the_chunk_node_before_staging(self):
        mod = load_module()
        info = node_info_with()
        info.pop("VRGDG_MiniMaxH3ChunkedPass2")
        with self.assertRaises(H3MoEUnavailable) as caught:
            self.build(mod, self.payload(timeline_end_seconds=14.0, pass2_chunking="auto"), node_info=info)
        self.assertIn("VRGDG_MiniMaxH3ChunkedPass2", str(caught.exception))

    def test_scene_pass_settings_are_honoured_not_hardcoded(self):
        mod = load_module()
        built = self.build(mod, self.payload(
            pass1_steps=14, pass1_sampler_name="euler", pass1_scheduler="beta",
            pass2_steps=3, pass2_denoise=0.35, pass2_sampler_name="sa_solver", pass2_scheduler="karras",
        ))
        prompt = built["prompt"]
        self.assertEqual(prompt["124"]["inputs"]["steps"], 14)
        self.assertEqual(prompt["123"]["inputs"]["sampler_name"], "euler")
        self.assertEqual(prompt["124"]["inputs"]["scheduler"], "beta")
        self.assertEqual(prompt["190"]["inputs"]["value"], 3)
        self.assertEqual(prompt["191"]["inputs"]["value"], 0.35)
        self.assertEqual(prompt["210"]["inputs"]["sampler_name"], "sa_solver")
        self.assertEqual(prompt["192"]["inputs"]["scheduler"], "karras")

    def test_multiple_reference_images_are_staged_and_reported(self):
        mod = load_module()
        second = os.path.join(self.project, "reference_0003b.png")
        with open(second, "wb") as handle:
            handle.write(b"\x89PNG\r\n\x1a\n" + b"1" * 64)
        seen = []

        def uploader(path):
            seen.append(path)
            return f"staging/{os.path.basename(path)}"

        built = self.build(mod, self.payload(image_paths=[self.image, second]), uploader=uploader)
        self.assertEqual(
            json.loads(built["prompt"]["180"]["inputs"]["image_paths"]),
            ["staging/reference_0003.png", "staging/reference_0003b.png"],
        )
        self.assertEqual(len(seen), 2)
        self.assertTrue(any("reference images were requested" in item for item in built["warnings"]))

    def test_other_scene_sizes_are_reported_not_silently_trusted(self):
        mod = load_module()
        built = self.build(mod, self.payload(final_width=1920, final_height=1080))
        self.assertTrue(any("has not been smoke-tested" in item for item in built["warnings"]))

    def test_prompt_without_a_picture_tag_is_reported(self):
        mod = load_module()
        built = self.build(mod, self.payload(prompt="She breathes."))
        self.assertTrue(any("<Picture 1>" in item for item in built["warnings"]))

    def test_masked_continuity_is_delegated_to_the_production_patch(self):
        calls = []

        def continuation(prompt, payload):
            calls.append((prompt, payload))
            # Mimic the production patch inserting its nodes.
            prompt["9210"] = {"class_type": "VRGDG_MiniMaxH3LoadLatent", "inputs": {}}
            prompt["9211"] = {
                "class_type": "VRGDG_MiniMaxH3ApplyMaskedContinuation",
                "inputs": {"latent": ["136", 1], "context_latent": ["9210", 0]},
            }
            prompt["125"]["inputs"]["latent_image"] = ["9211", 0]
            return {"enabled": True, "mode": "latent_continuation_masked", "predecessor_scene": 2}

        mod = load_module(continuation_patch=continuation)
        built = self.build(
            mod,
            self.payload(scene_number=3, continuity_mode="latent_continuation_masked"),
        )
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][1]["scene_number"], 3)
        self.assertTrue(built["two_pass"]["continuity"]["enabled"])
        self.assertIn("9211", built["prompt"])
        self.assertEqual(built["prompt"]["125"]["inputs"]["latent_image"], ["9211", 0])

    def test_the_production_latent_save_rewiring_validates(self):
        # The production save patch inserts SaveLatent nodes and re-points the
        # final decode and the pass-1 taps through them. The queue-time validator
        # must accept that exact rewiring.
        def save_patch(prompt, payload, timing):
            prompt["9850"] = {
                "class_type": "VRGDG_MiniMaxH3SaveLatent",
                "inputs": {"latent": ["194", 0]},
            }
            prompt["9851"] = {
                "class_type": "VRGDG_MiniMaxH3SaveLatent",
                "inputs": {"latent": ["125", 0], "pass1": True},
            }
            prompt["122"]["inputs"]["samples"] = ["9850", 0]
            for node in prompt.values():
                if node.get("class_type") == "VRGDG_MiniMaxH3SaveLatent":
                    continue
                for name, value in list(node.get("inputs", {}).items()):
                    if value == ["125", 0]:
                        node["inputs"][name] = ["9851", 0]
            return {"enabled": True, "save_node_id": "9850", "pass1_save_node_id": "9851"}

        mod = load_module(save_latent_patch=save_patch)
        built = self.build(mod, self.payload())
        prompt = built["prompt"]
        self.assertEqual(prompt["122"]["inputs"]["samples"], ["9850", 0])
        self.assertEqual(prompt["181"]["inputs"]["av_latent"], ["9851", 0])
        self.assertEqual(prompt["189"]["inputs"]["original_av_latent"], ["9851", 0])
        self.assertEqual(prompt["19"]["inputs"]["samples"], ["9851", 0])
        self.assertTrue(mod.validate_prompt(prompt))
        self.assertTrue(built["save_latent_settings"]["enabled"])

    def test_chunking_preserves_the_production_latent_save_rewiring(self):
        def save_patch(prompt, payload, timing):
            prompt["9850"] = {
                "class_type": "VRGDG_MiniMaxH3SaveLatent",
                "inputs": {"latent": ["194", 0]},
            }
            prompt["9851"] = {
                "class_type": "VRGDG_MiniMaxH3SaveLatent",
                "inputs": {"latent": ["125", 0], "pass1": True},
            }
            prompt["122"]["inputs"]["samples"] = ["9850", 0]
            for node in prompt.values():
                if node.get("class_type") == "VRGDG_MiniMaxH3SaveLatent":
                    continue
                for name, value in list(node.get("inputs", {}).items()):
                    if value == ["125", 0]:
                        node["inputs"][name] = ["9851", 0]
            return {"enabled": True, "save_node_id": "9850", "pass1_save_node_id": "9851"}

        mod = load_module(save_latent_patch=save_patch)
        built = self.build(mod, self.payload(timeline_end_seconds=14.0, pass2_chunking="auto"))
        prompt = built["prompt"]
        chunk_id = built["chunked_pass2"]["chunk_node_id"]
        self.assertEqual(prompt[chunk_id]["inputs"]["latent"], ["9851", 0])
        self.assertEqual(prompt["9850"]["inputs"]["latent"], [chunk_id, 0])
        self.assertEqual(prompt["122"]["inputs"]["samples"], ["9850", 0])
        self.assertTrue(mod.validate_prompt(prompt))

    def test_the_graph_satisfies_the_production_continuation_preconditions(self):
        # _patch_minimax_h3_latent_continuation_masked needs exactly one Pass 1
        # sampler, at most one Pass 2 sampler reading the replace node, and a
        # conditioning node that exposes the video VAE. This is that shape.
        mod = load_module()
        prompt = self.build(mod, self.payload())["prompt"]
        replace_ids = {
            str(node_id) for node_id, node in prompt.items()
            if node.get("class_type") == "VRGDG_MiniMaxH3ReplaceUpscaledVideoLatent"
        }
        samplers = {
            str(node_id): node for node_id, node in prompt.items()
            if node.get("class_type") == "SamplerCustomAdvanced"
        }
        second = {
            sid for sid, node in samplers.items()
            if isinstance(node.get("inputs", {}).get("latent_image"), list)
            and str(node["inputs"]["latent_image"][0]) in replace_ids
        }
        first = set(samplers) - second
        self.assertEqual(len(samplers), 2)
        self.assertEqual(len(first), 1)
        self.assertEqual(len(second), 1)
        self.assertEqual(prompt["136"]["inputs"]["vae"], ["119", 0])


def load_production_masked_continuation():
    """The production ``_patch_minimax_h3_latent_continuation_masked`` alone.

    ``runner/minimax_patches.py`` imports PyTorch transitively, so the function
    is extracted with only its latent-manager and settings helpers stubbed. That
    lets the production ``include_audio`` rule be asserted against the graph this
    profile builds without a GPU.
    """
    tree = ast.parse(PATCHES_PATH.read_text(encoding="utf-8"), filename=str(PATCHES_PATH))
    function = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_patch_minimax_h3_latent_continuation_masked"
    )

    class _SceneLatentManager:
        @staticmethod
        def latent_exists(project_folder, scene_number):
            return True

        @staticmethod
        def get_path(project_folder, scene_number):
            return os.path.join(project_folder, "latents", f"scene_{int(scene_number):03d}.latent")

        @staticmethod
        def get_latent_info(project_folder, scene_number):
            return {"token_count": 62, "tail_padding_frames": 0}

        @staticmethod
        def pass1_latent_matches(project_folder, scene_number):
            return False

    namespace = {
        "os": os,
        "math": math,
        "SceneLatentManager": _SceneLatentManager,
        "plan_masked_context": lambda token_count, tail, context_frames: {
            "context_frames": int(context_frames), "lost_tail_frames": 0,
        },
        "_minimax_h3_latent_context_frames_setting": lambda payload: 39,
        "_minimax_h3_effective_warmup_frames": _warmup,
        "_int_payload": _int,
        "_MMH3_CONDITIONING_CLASSES": {
            "MiniMaxH3ReferenceToVideo", "MiniMaxH3ImageToVideo", "VRGDG_MiniMaxH3ImageReferenceToVideo",
        },
        "_MMH3_LATENT_MASKED_MODE": "latent_continuation_masked",
    }
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(PATCHES_PATH), "exec"), namespace)
    return namespace["_patch_minimax_h3_latent_continuation_masked"]


class SourceAudioGraphTests(_Workspace):
    def test_input_audio_wires_the_production_audio_drive_path(self):
        mod = load_module()
        built = self.build(mod, self.source_payload())
        prompt = built["prompt"]

        self.assertEqual(built["audio_mode"], "input_audio")
        # Pass 1's generated-audio decode is replaced by the source track.
        self.assertNotIn("19", prompt)
        self.assertEqual(prompt["171"]["class_type"], "VHS_LoadAudio")
        self.assertEqual(prompt["171"]["inputs"], {"audio_file": STAGED_AUDIO, "seek_seconds": 0, "duration": 0})
        self.assertEqual(prompt["172"]["class_type"], "VRGDG_MiniMaxH3AudioDrive")
        self.assertEqual(prompt["172"]["inputs"], {
            "av_latent": ["136", 1],
            "source_audio": ["171", 0],
            "audio_vae": ["120", 0],
        })
        # The sampler samples the locked AV latent, the same AUDIO is <Audio 1>,
        # and the untouched AUDIO is what the container muxes.
        self.assertEqual(prompt["125"]["inputs"]["latent_image"], ["172", 0])
        self.assertEqual(prompt["136"]["inputs"]["ref_audios.ref_audio_0"], ["171", 0])
        self.assertEqual(prompt["142"]["inputs"]["audio"], ["172", 1])
        # The rest of the two-pass structure is untouched.
        self.assertEqual(prompt["181"]["inputs"]["av_latent"], ["125", 0])
        self.assertEqual(prompt["189"]["inputs"]["original_av_latent"], ["125", 0])
        self.assertEqual(prompt["194"]["inputs"]["latent_image"], ["189", 0])
        self.assertEqual(prompt["20"]["inputs"]["experts_file"], PASS1_EXPERT)
        self.assertEqual(prompt["21"]["inputs"]["experts_file"], PASS2_EXPERT)

        self.assertTrue(mod.validate_prompt(prompt))
        self.assertEqual(built["source_audio"]["isolated_path"], STAGED_AUDIO)
        self.assertEqual(built["source_audio"]["seek_seconds"], 0)
        self.assertEqual(
            built["prepared_audio"]["audio_path"],
            os.path.join(self.project, "minimax_h3_scene_audio", "scene_audio_0003.wav"),
        )
        self.assertTrue(any("Input Audio (Audio Drive) is live-verified at 864x480" in item
                            for item in built["warnings"]))

    def test_audio_wiring_matches_the_production_input_audio_template(self):
        mod = load_module()
        prompt = self.build(mod, self.source_payload())["prompt"]
        production = json.loads(PRODUCTION_2PASS_TEMPLATE_PATH.read_text(encoding="utf-8"))

        for node_id in ("171", "172"):
            self.assertEqual(prompt[node_id]["class_type"], production[node_id]["class_type"])
        self.assertEqual(prompt["172"]["inputs"], production["172"]["inputs"])
        self.assertEqual(prompt["125"]["inputs"]["latent_image"], production["125"]["inputs"]["latent_image"])
        self.assertEqual(
            prompt["136"]["inputs"]["ref_audios.ref_audio_0"],
            production["136"]["inputs"]["ref_audios.ref_audio_0"],
        )
        self.assertEqual(prompt["142"]["inputs"]["audio"], production["142"]["inputs"]["audio"])
        self.assertEqual(prompt["142"]["inputs"]["trim_to_audio"], production["142"]["inputs"]["trim_to_audio"])
        self.assertNotIn("19", production)
        # Only the loader/LoRA/expert nodes differ.
        self.assertEqual(set(prompt) - set(production), {"1", "20", "21", "230", "231"})
        self.assertEqual(set(production) - set(prompt), {"141", "208"})

    def test_source_audio_timing_uses_the_production_warmup_rules(self):
        mod = load_module()
        original = mod.calculate_minimax_h3_timing
        calls = []

        def record(*args, **kwargs):
            calls.append(kwargs)
            return original(*args, **kwargs)

        mod.calculate_minimax_h3_timing = record

        self.build(mod, self.source_payload())
        self.assertEqual(calls[-1]["source_start_seconds"], 4.0)
        self.assertEqual(calls[-1]["source_duration_seconds"], 300.0)
        self.assertFalse(calls[-1]["pad_warmup"])

        self.build(mod, self.payload(pre_frames=24))
        self.assertIsNone(calls[-1]["source_duration_seconds"])
        self.assertTrue(calls[-1]["pad_warmup"])

        self.build(mod, self.source_payload(scene_number=3, continuity_mode="latent_continuation_masked"))
        self.assertTrue(calls[-1]["pad_warmup"])

    def test_built_in_audio_graph_is_unchanged(self):
        mod = load_module()
        staged = []
        built = self.build(
            mod, self.payload(),
            audio_uploader=lambda path: staged.append(path) or STAGED_AUDIO,
        )
        prompt = built["prompt"]
        self.assertEqual(built["audio_mode"], "built_in_audio")
        self.assertNotIn("171", prompt)
        self.assertNotIn("172", prompt)
        self.assertEqual(prompt["19"]["class_type"], "LTXVAudioVAEDecode")
        self.assertEqual(prompt["19"]["inputs"]["samples"], ["125", 0])
        self.assertEqual(prompt["142"]["inputs"]["audio"], ["19", 0])
        self.assertFalse(any(str(key).startswith("ref_audios") for key in prompt["136"]["inputs"]))
        self.assertIsNone(built["prepared_audio"])
        self.assertIsNone(built["source_audio"])
        self.assertEqual(staged, [])
        self.assertTrue(mod.validate_prompt(prompt))

    def test_the_callers_audio_mode_is_preserved_not_forced(self):
        mod = load_module()
        default_mode = self.build(mod, self.source_payload(audio_mode=""))
        self.assertEqual(default_mode["audio_mode"], "input_audio")
        self.assertIn("171", default_mode["prompt"])
        built_in = self.build(mod, self.payload(audio_mode="native_audio"))
        self.assertEqual(built_in["audio_mode"], "built_in_audio")
        self.assertIn("19", built_in["prompt"])

    def test_a_staged_path_outside_the_input_root_is_refused(self):
        mod = load_module()
        with self.assertRaises(H3MoEUnavailable) as caught:
            self.build(mod, self.source_payload(), audio_uploader=lambda path: "/home/shaun/song.wav")
        self.assertIn("unusable staged audio path", str(caught.exception))

    def test_the_validator_refuses_a_project_path_for_the_source_track(self):
        mod = load_module()
        prompt = self.build(mod, self.source_payload())["prompt"]
        mod._set_api_input(prompt, "171", "audio_file", "/home/shaun/song.wav")
        with self.assertRaises(ValueError) as caught:
            mod.validate_prompt(prompt)
        self.assertIn("cannot read project paths", str(caught.exception))

    def test_the_validator_refuses_both_audio_paths_in_one_graph(self):
        mod = load_module()
        prompt = self.build(mod, self.source_payload())["prompt"]
        prompt["19"] = {
            "class_type": "LTXVAudioVAEDecode",
            "inputs": {"samples": ["125", 0], "audio_vae": ["120", 0]},
        }
        with self.assertRaises(ValueError) as caught:
            mod.validate_prompt(prompt)
        self.assertIn("exactly one audio mode", str(caught.exception))

    def test_the_validator_refuses_a_sampler_that_ignores_the_audio_drive(self):
        mod = load_module()
        prompt = self.build(mod, self.source_payload())["prompt"]
        prompt["125"]["inputs"]["latent_image"] = ["136", 1]
        with self.assertRaises(ValueError) as caught:
            mod.validate_prompt(prompt)
        self.assertIn("Pass 1 sampler latent", str(caught.exception))


class MaskedContinuationAudioTests(_Workspace):
    def test_source_audio_continuation_sets_include_audio_false(self):
        mod = load_module()
        payload = self.source_payload(scene_number=3, continuity_mode="latent_continuation_masked")
        prompt = self.build(mod, payload)["prompt"]
        settings = load_production_masked_continuation()(prompt, payload)
        self.assertTrue(settings["enabled"])
        self.assertFalse(settings["include_audio"])
        apply_node = prompt[settings["apply_node_id"]]
        self.assertFalse(apply_node["inputs"]["include_audio"])
        self.assertEqual(apply_node["inputs"]["latent"], ["172", 0])
        self.assertFalse(prompt[settings["second_pass_apply_node_id"]]["inputs"]["include_audio"])

    def test_built_in_continuation_keeps_the_predecessor_audio(self):
        mod = load_module()
        payload = self.payload(scene_number=3, continuity_mode="latent_continuation_masked")
        prompt = self.build(mod, payload)["prompt"]
        settings = load_production_masked_continuation()(prompt, payload)
        self.assertTrue(settings["enabled"])
        self.assertTrue(settings["include_audio"])
        self.assertTrue(prompt[settings["apply_node_id"]]["inputs"]["include_audio"])
        self.assertFalse(prompt[settings["second_pass_apply_node_id"]]["inputs"]["include_audio"])


def _wav_file(path, *, seconds=1.0, rate=44100, channels=2, bits=16, fmt_tag=1, declare_delta=0):
    frame_bytes = max(1, channels * bits // 8)
    payload_size = int(seconds * rate) * frame_bytes
    declared = payload_size + declare_delta
    header = (
        b"RIFF" + (36 + declared).to_bytes(4, "little") + b"WAVE"
        + b"fmt " + (16).to_bytes(4, "little")
        + fmt_tag.to_bytes(2, "little") + channels.to_bytes(2, "little") + rate.to_bytes(4, "little")
        + (rate * frame_bytes).to_bytes(4, "little") + frame_bytes.to_bytes(2, "little") + bits.to_bytes(2, "little")
        + b"data" + declared.to_bytes(4, "little")
    )
    with open(path, "wb") as handle:
        handle.write(header + b"\x00" * payload_size)
    return path


class _FakeResponse:
    def __init__(self, payload, status=200):
        self._payload = payload
        self.status = status

    def read(self):
        return self._payload

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


def load_proxy_module():
    spec = importlib.util.spec_from_file_location("h3_moe_proxy_under_test", PROXY_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ProxyAudioStagingTests(unittest.TestCase):
    """The staging path: validated WAV, unique name, own subfolder only."""

    STAGED_NAME = "h3_moe_audio_deadbeef0001.wav"

    def setUp(self):
        self.mod = load_proxy_module()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def opener(self, captured, payload=None, status=200):
        body = json.dumps(payload if payload is not None else {
            "name": self.STAGED_NAME,
            "subfolder": self.mod.AUDIO_UPLOAD_SUBFOLDER,
            "type": "input",
        }).encode("utf-8")

        def open_request(request, timeout=None):
            captured.append(request)
            return _FakeResponse(body, status)

        return open_request

    def valid_wav(self, name="scene.wav"):
        return _wav_file(os.path.join(self.tmp.name, name), seconds=2.0)

    def test_valid_wav_is_staged_into_its_own_subfolder(self):
        captured = []
        staged = self.mod.upload_audio(self.valid_wav(), opener=self.opener(captured))
        self.assertEqual(
            staged, f"{self.mod.ISOLATED_INPUT_ROOT}/{self.mod.AUDIO_UPLOAD_SUBFOLDER}/{self.STAGED_NAME}"
        )
        self.assertEqual(len(captured), 1)
        request = captured[0]
        self.assertTrue(request.full_url.endswith("/upload/image"))
        self.assertTrue(request.full_url.startswith(self.mod.base_url()))
        body = request.data
        self.assertIn(b'name="type"\r\n\r\ninput', body)
        self.assertIn(f'name="subfolder"\r\n\r\n{self.mod.AUDIO_UPLOAD_SUBFOLDER}'.encode("utf-8"), body)
        self.assertIn(b'name="overwrite"\r\n\r\ntrue', body)
        self.assertIn(b'filename="h3_moe_audio_', body)
        self.assertIn(b".wav\"", body)
        self.assertIn(b"Content-Type: audio/wav", body)

    def test_each_upload_gets_a_unique_name(self):
        captured = []
        self.mod.upload_audio(self.valid_wav(), opener=self.opener(captured))
        self.mod.upload_audio(self.valid_wav(), opener=self.opener(captured))
        names = [
            request.data.split(b'filename="')[1].split(b'"')[0]
            for request in captured
        ]
        self.assertEqual(len(names), 2)
        self.assertNotEqual(names[0], names[1])

    def test_non_wav_is_refused(self):
        path = os.path.join(self.tmp.name, "scene.mp3")
        with open(path, "wb") as handle:
            handle.write(b"ID3" + b"0" * 64)
        with self.assertRaises(self.mod.H3MoEUnavailable) as caught:
            self.mod.upload_audio(path)
        self.assertIn("uncompressed WAV only", str(caught.exception))

    def test_missing_file_is_refused(self):
        with self.assertRaises(self.mod.H3MoEUnavailable) as caught:
            self.mod.upload_audio(os.path.join(self.tmp.name, "missing.wav"))
        self.assertIn("was not found", str(caught.exception))

    def test_oversize_audio_is_refused(self):
        path = self.valid_wav()
        original = self.mod.MAX_AUDIO_UPLOAD_BYTES
        self.mod.MAX_AUDIO_UPLOAD_BYTES = 1024
        self.addCleanup(setattr, self.mod, "MAX_AUDIO_UPLOAD_BYTES", original)
        with self.assertRaises(self.mod.H3MoEUnavailable) as caught:
            self.mod.upload_audio(path)
        self.assertIn("staging limit", str(caught.exception))

    def test_non_wav_payload_renamed_to_wav_is_refused(self):
        path = os.path.join(self.tmp.name, "fake.wav")
        with open(path, "wb") as handle:
            handle.write(b"not a riff file" + b"0" * 128)
        with self.assertRaises(self.mod.H3MoEUnavailable) as caught:
            self.mod.upload_audio(path)
        self.assertIn("not a RIFF/WAVE", str(caught.exception))

    def test_compressed_wav_format_is_refused(self):
        path = _wav_file(os.path.join(self.tmp.name, "compressed.wav"), fmt_tag=0x0055)
        with self.assertRaises(self.mod.H3MoEUnavailable) as caught:
            self.mod.upload_audio(path)
        self.assertIn("not uncompressed PCM/float WAV", str(caught.exception))

    def test_surround_audio_is_refused(self):
        path = _wav_file(os.path.join(self.tmp.name, "surround.wav"), channels=6)
        with self.assertRaises(self.mod.H3MoEUnavailable) as caught:
            self.mod.upload_audio(path)
        self.assertIn("only mono or stereo", str(caught.exception))

    def test_truncated_audio_is_refused(self):
        path = _wav_file(os.path.join(self.tmp.name, "truncated.wav"), declare_delta=100000)
        with self.assertRaises(self.mod.H3MoEUnavailable) as caught:
            self.mod.upload_audio(path)
        self.assertIn("truncated", str(caught.exception))

    def test_audio_longer_than_the_staging_limit_is_refused(self):
        path = _wav_file(os.path.join(self.tmp.name, "long.wav"), seconds=250.0, rate=8000, channels=1, bits=8)
        with self.assertRaises(self.mod.H3MoEUnavailable) as caught:
            self.mod.upload_audio(path)
        self.assertIn("Audio Drive staging limit", str(caught.exception))

    def test_a_traversing_staged_name_is_refused(self):
        captured = []
        opener = self.opener(captured, payload={
            "name": "../../evil.wav",
            "subfolder": self.mod.AUDIO_UPLOAD_SUBFOLDER,
            "type": "input",
        })
        with self.assertRaises(self.mod.H3MoEUnavailable) as caught:
            self.mod.upload_audio(self.valid_wav(), opener=opener)
        self.assertIn("unusable staged audio file name", str(caught.exception))

    def test_an_unexpected_subfolder_is_refused(self):
        captured = []
        opener = self.opener(captured, payload={
            "name": self.STAGED_NAME,
            "subfolder": "somewhere_else",
            "type": "input",
        })
        with self.assertRaises(self.mod.H3MoEUnavailable) as caught:
            self.mod.upload_audio(self.valid_wav(), opener=opener)
        self.assertIn("not 'h3_moe_audio_staging'", str(caught.exception))

    def test_http_error_is_reported(self):
        captured = []
        with self.assertRaises(self.mod.H3MoEUnavailable) as caught:
            self.mod.upload_audio(self.valid_wav(), opener=self.opener(captured, status=500))
        self.assertIn("HTTP 500", str(caught.exception))

    def test_isolated_input_path_refuses_traversal(self):
        with self.assertRaises(self.mod.H3MoEUnavailable):
            self.mod.isolated_input_path("../etc", "x.wav")
        with self.assertRaises(self.mod.H3MoEUnavailable):
            self.mod.isolated_input_path("staging", "../x.wav")


class RefusalTests(_Workspace):
    CASES = [
        ("image_to_video", {"video_mode": "image_to_video"}, "Reference to Video only"),
        ("text_to_video", {"video_mode": "text_to_video"}, "Reference to Video only"),
        ("image_reference", {"video_mode": "image_reference_to_video"}, "Reference to Video only"),
        ("single_pass", {"render_pass": "single"}, "2 Pass"),
        ("three_pass", {"render_pass": "three_pass"}, "2 Pass"),
        ("refmod", {"pipeline": "refmod"}, "Standard pipeline"),
        ("continuity", {"continuity_mode": "exact_start_frame"}, "continuity_mode"),
        ("input_audio_without_track", {"audio_mode": "input_audio", "audio_path": ""}, "no source audio path"),
        ("extra_lora", {"use_loras": True, "loras": [{"name": "x.safetensors", "strength": 1}]}, "FFN deltas"),
        ("dmad", {"use_dmad": True}, "DMAD"),
        ("sigma", {"sigma_pass1_enabled": True}, "Sigma shift"),
        ("te_speed", {"use_te_speed": True}, "TE-Speed"),
        ("two_pass_te_speed", {"two_pass_use_te_speed": True}, "TE-Speed"),
        ("feedforward", {"use_feedforward": True}, "Feedforward"),
        ("block_sparse", {"use_block_sparse_attention": True}, "Block-sparse"),
        ("fast_vae", {"use_fast_vae_decode": True}, "Fast VAE"),
        ("memory_sage", {"use_memory_efficient_sage_attention": True}, "Sage Attention"),
        ("low_vram", {"two_pass_low_vram_h3": True}, "Low-VRAM"),
        ("invalid_chunking", {"pass2_chunking": "always"}, "not supported"),
        ("last_frame", {"last_frame_path": "/tmp/x.png"}, "last-frame"),
        ("video_refs", {"video_references": [{"path": "/tmp/x.mp4"}]}, "Video references"),
        ("bad_ref_size", {"ref_image_size": "huge"}, "ref_image_size"),
        ("int8_profile", {"experimental_profile": "int8_moe"}, "mutually exclusive"),
        ("missing_profile", {"experimental_profile": ""}, "ref2va_moe"),
        ("no_lora", {"two_pass_lora_name": ""}, "Turbo LoRA is required"),
        ("none_lora", {"two_pass_lora_name": "[none]"}, "Turbo LoRA is required"),
        ("fl2v_lora", {"two_pass_lora_name": "Minimax-H3/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors"}, "not the REF2V 4-step"),
        ("lora_strength", {"two_pass_lora_strength": 0.7}, "strength 1.0"),
        ("wrong_checkpoint_fl2v", {"diffusion_model_name": "minimax_h3_fl2va_pruned_int8_convrot.safetensors"}, "not the REF2VA MoE file"),
        ("wrong_vae", {"video_vae_name": "minimax_h3_video_vae_fp16.safetensors"}, "not the REF2VA MoE file"),
        ("wrong_clip", {"clip_name": "other_clip.safetensors"}, "not the REF2VA MoE file"),
        ("wrong_audio_vae", {"audio_vae_name": "other_audio_vae.safetensors"}, "not the REF2VA MoE file"),
        ("wrong_upscaler", {"latent_upscaler_name": "minimax_h3_latent_upscaler_3d_bf16.safetensors"}, "not the REF2VA MoE file"),
    ]

    def test_unsupported_settings_are_refused_with_a_reason(self):
        mod = load_module()
        for name, override, expected in self.CASES:
            with self.subTest(name):
                with self.assertRaises(ValueError) as caught:
                    self.build(mod, self.payload(**override))
                message = str(caught.exception)
                self.assertIn(expected, message)
                self.assertIn("Nothing was queued", message)

    def test_no_reference_image_is_refused(self):
        mod = load_module()
        with self.assertRaises(ValueError) as caught:
            self.build(mod, self.payload(image_paths=[]))
        self.assertIn("at least one reference image", str(caught.exception))

    def test_too_many_reference_images_are_refused(self):
        mod = load_module()
        with self.assertRaises(ValueError) as caught:
            self.build(mod, self.payload(image_paths=[self.image] * 10))
        self.assertIn("at most 9", str(caught.exception))

    def test_prompt_is_required(self):
        mod = load_module()
        with self.assertRaises(ValueError) as caught:
            self.build(mod, self.payload(prompt="  "))
        self.assertIn("prompt is empty", str(caught.exception))

    def test_input_audio_needs_a_source_track_file(self):
        mod = load_module()
        missing = os.path.join(self.tmp.name, "missing.wav")
        with self.assertRaises(FileNotFoundError) as caught:
            self.build(mod, self.source_payload(audio_path=missing))
        self.assertIn("source audio was not found", str(caught.exception))


class ServerValidationTests(_Workspace):
    def test_missing_nodes_are_refused(self):
        mod = load_module()
        info = node_info_with(classes={"MiniMaxH3INT8FastLoader", "H3MoEApply"})
        with self.assertRaises(H3MoEUnavailable) as caught:
            self.build(mod, self.payload(), node_info=info)
        message = str(caught.exception)
        self.assertIn("missing the experimental nodes", message)
        self.assertIn("must not be installed there", message)

    def test_missing_checkpoint_is_refused(self):
        mod = load_module()
        info = node_info_with(checkpoints=("minimax_h3_fl2va_pruned_int8_convrot.safetensors",))
        with self.assertRaises(H3MoEUnavailable) as caught:
            self.build(mod, self.payload(), node_info=info)
        self.assertIn("minimax_h3_ref2va_pruned_int8_convrot.safetensors", str(caught.exception))

    def test_missing_turbo_lora_is_refused(self):
        mod = load_module()
        info = node_info_with(loras=("other.safetensors",))
        with self.assertRaises(H3MoEUnavailable) as caught:
            self.build(mod, self.payload(), node_info=info)
        self.assertIn("Turbo LoRA", str(caught.exception))

    def test_missing_latent_upscaler_is_refused(self):
        mod = load_module()
        info = node_info_with(upscalers=("other.safetensors",))
        with self.assertRaises(H3MoEUnavailable) as caught:
            self.build(mod, self.payload(), node_info=info)
        self.assertIn("learned latent upscaler", str(caught.exception))

    def test_missing_expert_directory_is_refused(self):
        mod = load_module()
        with self.assertRaises(H3MoEUnavailable) as caught:
            mod.build_prompt(
                self.payload(),
                image_uploader=lambda path: "staging/x.png",
                node_info_provider=lambda: node_info_with(),
                expert_dir="",
                output_root=self.tmp.name,
            )
        self.assertIn("sha256 cannot be verified", str(caught.exception))

    def test_missing_pass1_expert_is_refused_before_staging(self):
        mod = load_module()
        uploads = []

        def uploader(path):
            uploads.append(path)
            return "staging/x.png"

        os.remove(self.pass1_path)
        with self.assertRaises(H3MoEUnavailable) as caught:
            self.build(mod, self.payload(), uploader=uploader)
        self.assertIn("Pass 1", str(caught.exception))
        self.assertEqual(uploads, [], "the experts must be verified before any image is staged")

    def test_missing_pass2_expert_is_refused_with_the_build_command(self):
        mod = load_module()
        uploads = []

        def uploader(path):
            uploads.append(path)
            return "staging/x.png"

        os.remove(self.pass2_path)
        with self.assertRaises(H3MoEUnavailable) as caught:
            self.build(mod, self.payload(), uploader=uploader)
        message = str(caught.exception)
        self.assertIn("Pass 2", message)
        self.assertIn("h3_moe_convert.py", message)
        self.assertIn("--extra-lora", message)
        self.assertEqual(uploads, [])

    def test_wrong_expert_hash_is_refused_before_staging(self):
        mod = load_module()
        uploads = []

        def uploader(path):
            uploads.append(path)
            return "staging/x.png"

        with self.assertRaises(H3MoEUnavailable) as caught:
            mod.build_prompt(
                self.payload(),
                image_uploader=uploader,
                node_info_provider=lambda: node_info_with(),
                expert_dir=self.expert_dir,
                expected_pass1_sha256=self.pass1_sha256,
                expected_pass2_sha256="0" * 64,
                output_root=self.tmp.name,
            )
        message = str(caught.exception)
        self.assertIn("does not match the expected artifact", message)
        self.assertIn("Nothing was queued", message)
        self.assertEqual(uploads, [])

    def test_expert_identity_reports_the_real_sha256(self):
        mod = load_module()
        identity = mod.verify_expert_file(self.pass1_path, expected_sha256=self.pass1_sha256, turbo=False)
        self.assertTrue(identity["expert_hash_verified"])
        self.assertEqual(identity["expert_sha256"], self.pass1_sha256)
        self.assertEqual(identity["expert_metadata"]["base_file"], BASE_MODEL)
        self.assertFalse(identity["turbo_folded"])

    def test_pass1_expert_may_not_carry_a_folded_turbo_lora(self):
        mod = load_module()
        _write_expert(self.pass1_path, {
            **BASE_METADATA, "extra_loras": "minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors@1",
        })
        with self.assertRaises(H3MoEUnavailable) as caught:
            mod.verify_expert_file(self.pass1_path, expected_sha256="", turbo=False)
        self.assertIn("plain non-Turbo", str(caught.exception))

    def test_pass2_expert_requires_the_turbo_lora_metadata(self):
        mod = load_module()
        _write_expert(self.pass2_path, dict(BASE_METADATA))
        with self.assertRaises(H3MoEUnavailable) as caught:
            mod.verify_expert_file(self.pass2_path, expected_sha256="", turbo=True)
        self.assertIn("does not report the REF2V 4-step Turbo LoRA", str(caught.exception))

    def test_pass2_expert_refuses_the_fl2v_turbo_lora(self):
        mod = load_module()
        _write_expert(self.pass2_path, {
            **BASE_METADATA, "extra_loras": "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors@1",
        })
        with self.assertRaises(H3MoEUnavailable) as caught:
            mod.verify_expert_file(self.pass2_path, expected_sha256="", turbo=True)
        self.assertIn("FL2V 8-step", str(caught.exception))

    def test_expert_from_the_wrong_base_is_refused(self):
        mod = load_module()
        _write_expert(self.pass2_path, {
            **BASE_METADATA,
            "base_file": "minimax_h3_fl2va_pruned_int8_convrot.safetensors",
            "extra_loras": "minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors@1",
        })
        with self.assertRaises(H3MoEUnavailable) as caught:
            mod.verify_expert_file(self.pass2_path, expected_sha256="", turbo=True)
        self.assertIn("not 'minimax_h3_ref2va_pruned_int8_convrot.safetensors'", str(caught.exception))

    def test_expert_missing_from_the_node_enum_is_refused(self):
        mod = load_module()
        info = node_info_with(experts=(PASS1_EXPERT,))
        with self.assertRaises(H3MoEUnavailable) as caught:
            self.build(mod, self.payload(), node_info=info)
        message = str(caught.exception)
        self.assertIn(PASS2_EXPERT, message)
        self.assertIn("never copies or builds an expert automatically", message)


class PromptValidationTests(_Workspace):
    def _built_prompt(self, mod):
        return self.build(mod, self.payload())["prompt"]

    def test_the_validator_accepts_the_graph_the_builder_produces(self):
        mod = load_module()
        self.assertTrue(mod.validate_prompt(self._built_prompt(mod)))

    def test_the_validator_refuses_a_chunk_node_on_the_wrong_model(self):
        mod = load_module()
        built = self.build(mod, self.payload(timeline_end_seconds=14.0, pass2_chunking="auto"))
        prompt = built["prompt"]
        chunk_id = built["chunked_pass2"]["chunk_node_id"]
        mod._set_api_input(prompt, chunk_id, "model", ["20", 0])
        with self.assertRaises(ValueError) as caught:
            mod.validate_prompt(prompt)
        self.assertIn("chunked Pass 2", str(caught.exception))

    def test_the_validator_refuses_a_swapped_pass1_expert(self):
        mod = load_module()
        prompt = self._built_prompt(mod)
        mod._set_api_input(prompt, "20", "experts_file", PASS2_EXPERT)
        with self.assertRaises(ValueError) as caught:
            mod.validate_prompt(prompt)
        self.assertIn("Pass 1 non-Turbo expert", str(caught.exception))

    def test_the_validator_refuses_a_swapped_pass2_expert(self):
        mod = load_module()
        prompt = self._built_prompt(mod)
        mod._set_api_input(prompt, "21", "experts_file", PASS1_EXPERT)
        with self.assertRaises(ValueError) as caught:
            mod.validate_prompt(prompt)
        self.assertIn("Pass 2 Turbo4 expert", str(caught.exception))

    def test_the_validator_refuses_pass1_sampling_with_the_turbo_model(self):
        mod = load_module()
        prompt = self._built_prompt(mod)
        mod._set_api_input(prompt, "124", "model", ["207", 0])
        with self.assertRaises(ValueError) as caught:
            mod.validate_prompt(prompt)
        self.assertIn("Pass 1 scheduler model", str(caught.exception))

    def test_the_validator_refuses_a_swapped_lora(self):
        mod = load_module()
        prompt = self._built_prompt(mod)
        mod._set_api_input(prompt, "207", "lora_name", "other.safetensors")
        with self.assertRaises(ValueError) as caught:
            mod.validate_prompt(prompt)
        self.assertIn("Pass 2 Turbo LoRA", str(caught.exception))

    def test_the_validator_refuses_a_lora_strength_other_than_one(self):
        mod = load_module()
        prompt = self._built_prompt(mod)
        mod._set_api_input(prompt, "207", "strength_model", 0.7)
        with self.assertRaises(ValueError) as caught:
            mod.validate_prompt(prompt)
        self.assertIn("Pass 2 Turbo LoRA", str(caught.exception))

    def test_the_validator_refuses_the_single_pass_moe_graph(self):
        mod = load_module()
        prompt = self._built_prompt(mod)
        prompt["99"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": ["20", 0], "lora_name": "x.safetensors", "strength_model": 1.0},
        }
        with self.assertRaises(ValueError) as caught:
            mod.validate_prompt(prompt)
        self.assertIn("not part of the experimental graph", str(caught.exception))

    def test_the_validator_refuses_the_fl2v_graph(self):
        mod = load_module()
        fl2v = json.loads(FL2V_TEMPLATE_PATH.read_text(encoding="utf-8"))
        with self.assertRaises(ValueError) as caught:
            mod.validate_prompt(fl2v)
        self.assertIn("not part of the experimental graph", str(caught.exception))

    def test_the_validator_refuses_the_single_pass_ref2va_graph(self):
        mod = load_module()
        single = json.loads(SINGLE_TEMPLATE_PATH.read_text(encoding="utf-8"))
        with self.assertRaises(ValueError) as caught:
            mod.validate_prompt(single)
        self.assertIn("not part of the experimental graph", str(caught.exception))

    def test_the_validator_refuses_the_production_two_pass_graph(self):
        mod = load_module()
        production = json.loads(PRODUCTION_2PASS_TEMPLATE_PATH.read_text(encoding="utf-8"))
        with self.assertRaises(ValueError) as caught:
            mod.validate_prompt(production)
        self.assertIn("not part of the experimental graph", str(caught.exception))

    def test_the_validator_refuses_an_image_to_video_node(self):
        mod = load_module()
        prompt = self._built_prompt(mod)
        prompt["136"]["class_type"] = "MiniMaxH3ImageToVideo"
        with self.assertRaises(ValueError) as caught:
            mod.validate_prompt(prompt)
        message = str(caught.exception)
        self.assertIn("MiniMaxH3ImageToVideo", message)

    def test_the_validator_refuses_queued_video_references(self):
        mod = load_module()
        prompt = self._built_prompt(mod)
        mod._set_api_input(prompt, "180", "video_references", json.dumps(["/tmp/x.mp4"]))
        with self.assertRaises(ValueError) as caught:
            mod.validate_prompt(prompt)
        self.assertIn("video references", str(caught.exception).lower())

    def test_the_validator_refuses_a_last_frame_input(self):
        mod = load_module()
        prompt = self._built_prompt(mod)
        prompt["136"]["inputs"]["last_frame"] = ["180", 1]
        with self.assertRaises(ValueError) as caught:
            mod.validate_prompt(prompt)
        self.assertIn("last_frame", str(caught.exception))

    def test_the_validator_refuses_an_output_prefix_without_stage2(self):
        mod = load_module()
        prompt = self._built_prompt(mod)
        prompt["142"]["inputs"]["filename_prefix"] = "h3_ref2va_moe/p/scene_0003/final"
        with self.assertRaises(ValueError) as caught:
            mod.validate_prompt(prompt)
        self.assertIn("_stage2", str(caught.exception))


class OutputRoutingTests(unittest.TestCase):
    def setUp(self):
        self.shared = load_shared_module()

    def test_isolated_output_maps_under_the_mounted_host_subfolder(self):
        path = self.shared.production_output_path(
            "h3_ref2va_moe/proj_abcd1234/scene_0003", "MiniMaxH3Ref2VaMoE_2Pass_scene_0003_stage2_00001_.mp4",
            "/workspace/ComfyUI/output", "h3_int8_moe_experimental",
        )
        self.assertEqual(
            path,
            "/workspace/ComfyUI/output/h3_int8_moe_experimental/h3_ref2va_moe/proj_abcd1234/scene_0003/"
            "MiniMaxH3Ref2VaMoE_2Pass_scene_0003_stage2_00001_.mp4",
        )
        self.assertEqual(
            self.shared.view_subfolder("h3_ref2va_moe/proj/scene_0003", "h3_int8_moe_experimental"),
            "h3_int8_moe_experimental/h3_ref2va_moe/proj/scene_0003",
        )

    def test_traversal_is_refused(self):
        with self.assertRaises(ValueError):
            self.shared.production_output_path("../../etc", "x.mp4", "/output", "host")
        with self.assertRaises(ValueError):
            self.shared.production_output_path("", "../x.mp4", "/output", "host")
        with self.assertRaises(ValueError):
            self.shared.production_output_folder("..", "/output", "host")

    def test_history_is_annotated_for_the_mounted_output_only(self):
        payload = {
            "pid-1": {"outputs": {"142": {"gifs": [{
                "filename": "ref2va_stage2_00001_.mp4", "subfolder": "h3_ref2va_moe/p/scene_0003", "type": "output",
            }]}}},
            "other": {"outputs": {"142": {"gifs": [{"filename": "a.mp4", "subfolder": "", "type": "output"}]}}},
        }
        result = self.shared.annotate_history(payload, "pid-1", "/workspace/ComfyUI/output", "h3_int8_moe_experimental")
        item = result["pid-1"]["outputs"]["142"]["gifs"][0]
        self.assertEqual(
            item["fullpath"],
            "/workspace/ComfyUI/output/h3_int8_moe_experimental/h3_ref2va_moe/p/scene_0003/ref2va_stage2_00001_.mp4",
        )
        self.assertEqual(item["subfolder"], "h3_int8_moe_experimental/h3_ref2va_moe/p/scene_0003")
        self.assertNotIn("fullpath", result["other"]["outputs"]["142"]["gifs"][0])


class LatentSynchronizationTests(unittest.TestCase):
    def setUp(self):
        self.mod = load_module()
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.project = self.root / "nested" / "project"
        self.project.mkdir(parents=True)
        self.remote = self.root / "mounted-experiment" / "nested" / "project" / "latents"
        self.remote.mkdir(parents=True)
        self.payload = {
            "experimental_profile": "ref2va_moe",
            "project_folder": str(self.project),
            "scene_number": 3,
        }
        self.names = (
            "scene_003.latent", "scene_003.latent.json",
            "scene_003.pass1.latent", "scene_003.pass1.latent.json",
        )
        self.write_remote()

    def tearDown(self):
        self.tmp.cleanup()

    def write_remote(self, *, final_timestamp=110, pass1_timestamp=100, token_count=37):
        (self.remote / "scene_003.latent").write_bytes(b"new-final")
        (self.remote / "scene_003.pass1.latent").write_bytes(b"new-pass1")
        (self.remote / "scene_003.latent.json").write_text(json.dumps({
            "scene_number": "3", "token_count": str(token_count), "timestamp": str(final_timestamp),
        }), encoding="utf-8")
        (self.remote / "scene_003.pass1.latent.json").write_text(json.dumps({
            "scene_number": "3", "token_count": str(token_count), "timestamp": str(pass1_timestamp), "pass": "1",
        }), encoding="utf-8")

    def sync(self):
        return self.mod.sync_latents(
            self.payload, output_root=str(self.root), host_subdir="mounted-experiment"
        )

    def test_completed_two_pass_latents_sync_to_the_original_project(self):
        result = self.sync()
        destination = self.project / "latents"
        self.assertEqual((destination / "scene_003.latent").read_bytes(), b"new-final")
        self.assertEqual((destination / "scene_003.pass1.latent").read_bytes(), b"new-pass1")
        self.assertEqual(result["files"], list(self.names))
        self.assertTrue(result["pass1_latent_matches"])
        self.assertEqual(list(destination.glob("*.tmp")), [])

    def test_missing_remote_file_leaves_the_previous_take_untouched(self):
        destination = self.project / "latents"
        destination.mkdir()
        for name in self.names:
            (destination / name).write_bytes(b"previous-" + name.encode())
        (self.remote / "scene_003.pass1.latent").unlink()
        with self.assertRaises(FileNotFoundError):
            self.sync()
        for name in self.names:
            self.assertEqual((destination / name).read_bytes(), b"previous-" + name.encode())

    def test_mismatched_pass_latents_are_refused_without_copying(self):
        self.write_remote(final_timestamp=110, pass1_timestamp=100, token_count=37)
        metadata = json.loads((self.remote / "scene_003.pass1.latent.json").read_text(encoding="utf-8"))
        metadata["token_count"] = "38"
        (self.remote / "scene_003.pass1.latent.json").write_text(json.dumps(metadata), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "same render"):
            self.sync()
        self.assertFalse((self.project / "latents" / "scene_003.latent").exists())

    def test_projects_outside_the_output_root_are_refused(self):
        with tempfile.TemporaryDirectory() as outside:
            self.payload["project_folder"] = outside
            with self.assertRaisesRegex(ValueError, "inside the output directory"):
                self.sync()

    def test_another_profile_cannot_sync_through_this_route_helper(self):
        self.payload["experimental_profile"] = "int8_moe"
        with self.assertRaisesRegex(ValueError, "only available"):
            self.sync()


class RouteContractTests(unittest.TestCase):
    def test_ref2va_routes_are_registered_without_touching_fl2v_routes(self):
        routes = (ROOT / "runner" / "minimax_ref2va_moe_routes.py").read_text(encoding="utf-8")
        for path in (
            "/vrgdg/workflow_runner/build_minimax_h3_ref2va_moe_prompt",
            "/vrgdg/h3_ref2va_moe/health",
            "/vrgdg/h3_ref2va_moe/queue",
            "/vrgdg/h3_ref2va_moe/history/{prompt_id}",
            "/vrgdg/h3_ref2va_moe/sync_latents",
            "/vrgdg/h3_ref2va_moe/interrupt",
            "/vrgdg/h3_ref2va_moe/free_cache",
        ):
            with self.subTest(path):
                self.assertIn(path, routes)
        fl2v_routes = (ROOT / "runner" / "minimax_int8_moe_routes.py").read_text(encoding="utf-8")
        for path in (
            "/vrgdg/workflow_runner/build_minimax_h3_int8_moe_prompt",
            "/vrgdg/h3_int8_moe/health",
            "/vrgdg/h3_int8_moe/queue",
            "/vrgdg/h3_int8_moe/history/{prompt_id}",
            "/vrgdg/h3_int8_moe/interrupt",
            "/vrgdg/h3_int8_moe/free_cache",
        ):
            with self.subTest(path):
                self.assertIn(path, fl2v_routes)
        registration = (ROOT / "runner" / "routes.py").read_text(encoding="utf-8")
        self.assertIn("_ensure_h3_moe_routes()", registration)
        self.assertIn("_ensure_h3_ref2va_moe_routes()", registration)


class ProfileExclusivityAndRegressionTests(_Workspace):
    def test_the_fl2v_module_refuses_a_ref2va_payload(self):
        fl2v = load_fl2v_module()
        with self.assertRaises(ValueError) as caught:
            fl2v.build_prompt(
                self.payload(experimental_profile="", video_mode="reference_to_video"),
                image_uploader=lambda path: "staging/x.png",
                node_info_provider=lambda: node_info_with(
                    experts=("h3_moe_int8_fl2va_turbo8.safetensors",),
                    checkpoints=("Minimax-H3/minimax_h3_fl2va_pruned_int8_convrot.safetensors",),
                ),
                expert_dir=self.expert_dir,
                output_root=self.tmp.name,
            )
        self.assertIn("Image to Video only", str(caught.exception))

    def test_the_fl2v_template_keeps_its_own_files_and_turbo_lora(self):
        text = FL2V_TEMPLATE_PATH.read_text(encoding="utf-8")
        self.assertIn("minimax_h3_fl2va_pruned_int8_convrot.safetensors", text)
        self.assertIn("h3_moe_int8_fl2va_turbo8.safetensors", text)
        self.assertIn("LoraLoaderBypassModelOnly", text)
        self.assertNotIn("h3_ref2va_moe", text)

    def test_the_ref2va_module_refuses_the_fl2v_profile_value(self):
        mod = load_module()
        with self.assertRaises(ValueError) as caught:
            self.build(mod, self.payload(experimental_profile="int8_moe"))
        self.assertIn("mutually exclusive", str(caught.exception))

    def test_the_production_two_pass_template_is_never_named_by_the_experiment(self):
        production = PRODUCTION_2PASS_TEMPLATE_PATH.read_text(encoding="utf-8")
        for name in ("H3MoEApply", "MiniMaxH3INT8FastLoader", "h3_ref2va_moe", "ref2va_moe_experimental"):
            with self.subTest(name):
                self.assertNotIn(name, production)
        # Its loader and pass structure stay the production ones.
        self.assertIn("DiffusionModelLoaderKJ", production)
        self.assertIn("LoraLoaderModelOnly", production)

    def test_the_experimental_template_never_names_the_single_pass_moe_graph(self):
        text = TEMPLATE_PATH.read_text(encoding="utf-8")
        self.assertIn("MiniMaxH3INT8FastLoader", text)
        self.assertIn(PASS1_EXPERT, text)
        self.assertIn(PASS2_EXPERT, text)
        self.assertIn("LoraLoaderBypassModelOnly", text)
        self.assertIn("VRGDG_MiniMaxH3LearnedLatentUpscale", text)
        self.assertNotIn("fl2va", text)
        self.assertNotIn("turbo8", text)

    def test_the_settings_twin_accepts_the_new_profile_and_backup(self):
        source = (ROOT / "minimax" / "settings_payload.py").read_text(encoding="utf-8")
        self.assertIn('"experimental_profile": ("", "int8_moe", "ref2va_moe")', source)
        defaults = json.loads((ROOT / "minimax" / "h3_settings_defaults.json").read_text(encoding="utf-8"))
        self.assertEqual(defaults["experimental_profile"], "")
        self.assertIn("ref2va_moe_backup", defaults)

    def test_the_standard_graph_builder_still_refuses_any_experimental_profile(self):
        source = (ROOT / "runner" / "minimax_workflows.py").read_text(encoding="utf-8")
        self.assertIn('if str(payload.get("experimental_profile") or "").strip():', source)
        self.assertNotIn("minimax_ref2va_moe", source)


class SageAttentionGraphTests(_Workspace):
    """Sage Attention is a patch after each pass's model chain, never a loader input."""

    def test_auto_patches_each_pass_after_its_last_model_clone(self):
        mod = load_module()
        built = self.build(mod, self.payload(sage_attention="auto"))
        prompt = built["prompt"]

        # Pass 1: 1 -> 20 (MoE) -> 230 (sage) -> 124/126.
        self.assertEqual(prompt["230"]["class_type"], "PathchSageAttentionKJ")
        self.assertEqual(prompt["230"]["inputs"]["model"], ["20", 0])
        self.assertEqual(prompt["230"]["inputs"]["sage_attention"], "auto")
        self.assertEqual(prompt["124"]["inputs"]["model"], ["230", 0])
        self.assertEqual(prompt["126"]["inputs"]["model"], ["230", 0])

        # Pass 2: 1 -> 21 (MoE) -> 207 (Turbo LoRA) -> 231 (sage) -> 192/193.
        self.assertEqual(prompt["231"]["class_type"], "PathchSageAttentionKJ")
        self.assertEqual(prompt["231"]["inputs"]["model"], ["207", 0])
        self.assertEqual(prompt["231"]["inputs"]["sage_attention"], "auto")
        self.assertEqual(prompt["192"]["inputs"]["model"], ["231", 0])
        self.assertEqual(prompt["193"]["inputs"]["model"], ["231", 0])

        self.assertTrue(mod.validate_prompt(prompt))
        self.assertEqual(built["sage_attention"]["mode"], "auto")
        self.assertTrue(built["sage_attention"]["enabled"])
        self.assertEqual(built["sage_attention"]["pass1"]["after"], "20")
        self.assertEqual(built["sage_attention"]["pass2"]["after"], "207")
        self.assertEqual(built["advanced_settings"]["sage_attention"], "auto")

    def test_disabled_inserts_no_patch_and_keeps_the_previous_graph(self):
        mod = load_module()
        built = self.build(mod, self.payload(sage_attention="disabled"))
        prompt = built["prompt"]

        self.assertEqual([node_id for node_id, node in prompt.items()
                          if node.get("class_type") == "PathchSageAttentionKJ"], [])
        self.assertEqual(prompt["124"]["inputs"]["model"], ["20", 0])
        self.assertEqual(prompt["126"]["inputs"]["model"], ["20", 0])
        self.assertEqual(prompt["192"]["inputs"]["model"], ["207", 0])
        self.assertEqual(prompt["193"]["inputs"]["model"], ["207", 0])
        self.assertTrue(mod.validate_prompt(prompt))
        self.assertFalse(built["sage_attention"]["enabled"])
        self.assertEqual(built["advanced_settings"]["sage_attention"], "disabled")

    def test_auto_differs_from_disabled_only_by_the_two_patch_nodes(self):
        mod = load_module()
        disabled = self.build(mod, self.payload(sage_attention="disabled"))["prompt"]
        auto = self.build(mod, self.payload(sage_attention="auto"))["prompt"]

        self.assertEqual(set(auto) - set(disabled), {"230", "231"})
        self.assertEqual(set(disabled) - set(auto), set())
        moved = {
            node_id for node_id in disabled
            if disabled[node_id].get("inputs", {}).get("model") != auto[node_id].get("inputs", {}).get("model")
        }
        self.assertEqual(moved, {"124", "126", "192", "193"})
        for node_id in disabled:
            if node_id in moved:
                continue
            self.assertEqual(disabled[node_id], auto[node_id], node_id)

    def test_auto_chunked_pass2_node_moves_with_the_pass2_patch(self):
        mod = load_module()
        built = self.build(mod, self.payload(timeline_end_seconds=14.0, pass2_chunking="auto",
                                             sage_attention="auto"))
        prompt = built["prompt"]
        chunk_id = built["chunked_pass2"]["chunk_node_id"]
        self.assertEqual(prompt[chunk_id]["inputs"]["model"], ["231", 0])
        self.assertEqual(prompt["231"]["inputs"]["model"], ["207", 0])
        self.assertTrue(mod.validate_prompt(prompt))


class SageAttentionRefusalTests(_Workspace):
    def test_unverified_modes_are_refused(self):
        mod = load_module()
        for mode in ("sageattn_qk_int8_pv_fp16_cuda", "sageattn3", "bogus"):
            with self.assertRaises(ValueError) as caught:
                self.build(mod, self.payload(sage_attention=mode))
            message = str(caught.exception)
            self.assertIn("is not supported by the REF2VA MoE profile", message)
            self.assertIn("auto or disabled", message)
            self.assertIn("Nothing was queued", message)

    def test_missing_sage_node_is_refused_when_auto(self):
        mod = load_module()
        info = node_info_with()
        info.pop("PathchSageAttentionKJ")
        with self.assertRaises(H3MoEUnavailable) as caught:
            self.build(mod, self.payload(sage_attention="auto"), node_info=info)
        message = str(caught.exception)
        self.assertIn("PathchSageAttentionKJ", message)
        self.assertIn("sage_attention 'auto'", message)

    def test_missing_sage_node_is_fine_when_disabled(self):
        mod = load_module()
        info = node_info_with()
        info.pop("PathchSageAttentionKJ")
        built = self.build(mod, self.payload(sage_attention="disabled"), node_info=info)
        self.assertFalse(built["sage_attention"]["enabled"])
        self.assertTrue(mod.validate_prompt(built["prompt"]))

    def test_sage_node_without_auto_mode_is_refused(self):
        mod = load_module()
        info = node_info_with()
        info["PathchSageAttentionKJ"] = {"input": {"required": {"sage_attention": [["disabled"]]}}}
        with self.assertRaises(H3MoEUnavailable) as caught:
            self.build(mod, self.payload(sage_attention="auto"), node_info=info)
        self.assertIn("does not offer the 'auto' mode", str(caught.exception))


class SageAttentionValidationTests(_Workspace):
    def _auto_prompt(self, mod):
        return self.build(mod, self.payload(sage_attention="auto"))["prompt"]

    def test_the_validator_refuses_a_partial_patch(self):
        mod = load_module()
        prompt = self._auto_prompt(mod)
        prompt.pop("231")
        prompt["192"]["inputs"]["model"] = ["207", 0]
        prompt["193"]["inputs"]["model"] = ["207", 0]
        with self.assertRaises(ValueError) as caught:
            mod.validate_prompt(prompt)
        self.assertIn("either no Sage Attention patch or exactly one per pass", str(caught.exception))

    def test_the_validator_refuses_a_patch_on_the_wrong_branch(self):
        mod = load_module()
        # Pass 1 patch re-hung after the Pass 2 LoRA clone.
        prompt = self._auto_prompt(mod)
        prompt["230"]["inputs"]["model"] = ["207", 0]
        with self.assertRaises(ValueError) as caught:
            mod.validate_prompt(prompt)
        self.assertIn("two Sage Attention patches for pass2", str(caught.exception))

    def test_the_validator_refuses_a_non_auto_mode(self):
        mod = load_module()
        prompt = self._auto_prompt(mod)
        prompt["231"]["inputs"]["sage_attention"] = "sageattn_qk_int8_pv_fp16_cuda"
        with self.assertRaises(ValueError) as caught:
            mod.validate_prompt(prompt)
        self.assertIn("only 'auto' is supported with the MoE experts", str(caught.exception))

    def test_the_validator_refuses_a_consumer_that_skips_the_patch(self):
        mod = load_module()
        prompt = self._auto_prompt(mod)
        prompt["126"]["inputs"]["model"] = ["20", 0]
        with self.assertRaises(ValueError) as caught:
            mod.validate_prompt(prompt)
        self.assertIn("Pass 1 guider model", str(caught.exception))


class DraftGraphTests(_Workspace):
    """The Builder draft phase is a Pass 1-only preview on the non-Turbo expert."""

    def draft(self, mod, payload, **kwargs):
        return mod.build_draft_prompt(
            payload,
            draft_splitter=build_minimax_draft,
            image_uploader=kwargs.pop("uploader", lambda path: "h3_int8_moe_staging/staged.png"),
            audio_uploader=self.stage_audio,
            node_info_provider=lambda: kwargs.pop("node_info", None) or node_info_with(),
            expert_dir=self.expert_dir,
            expected_pass1_sha256=self.pass1_sha256,
            expected_pass2_sha256=self.pass2_sha256,
            output_root=self.tmp.name,
        )

    @unittest.skipUnless(shutil.which('node'), 'Node.js required for seed-hunt graph integration')
    def test_seed_hunt_preview_passes_isolated_queue_validator(self):
        mod = load_module()
        for audio_mode in ('input_audio', 'built_in_audio'):
            built = self.draft(mod, self.payload(sage_attention='disabled', audio_mode=audio_mode, audio_path=self.audio))
            module = (ROOT / 'web/music_video_builder/seed_hunt_graph.mjs').as_uri()
            script = f'''import {{isolateSeedHuntGraph}} from {json.dumps(module)};
let data = ""; for await (const chunk of process.stdin) data += chunk;
console.log(JSON.stringify(isolateSeedHuntGraph(JSON.parse(data))));'''
            run = subprocess.run(['node', '--input-type=module', '-e', script], input=json.dumps(built['prompt']),
                                 text=True, capture_output=True, check=True)
            graph = json.loads(run.stdout)
            self.assertFalse(any(node.get('class_type') == 'VRGDG_MiniMaxH3SaveLatent' for node in graph.values()))
            self.assertTrue(mod.validate_draft_prompt(graph))

    def test_draft_is_the_pass1_preview_only(self):
        mod = load_module()
        built = self.draft(mod, self.payload(sage_attention="disabled"))
        prompt = built["prompt"]

        self.assertEqual(built["render_phase"], "draft")
        self.assertTrue(built["draft_pass1_only"])
        self.assertEqual(len(built["draft_id"]), 32)
        # Pass 1 chain, untouched.
        self.assertEqual(prompt["1"]["inputs"]["unet_name"], mod.CHECKPOINT_NAME)
        self.assertEqual(prompt["20"]["inputs"]["experts_file"], PASS1_EXPERT)
        self.assertEqual(prompt["124"]["inputs"]["model"], ["20", 0])
        self.assertEqual(prompt["126"]["inputs"]["model"], ["20", 0])
        self.assertEqual(prompt["124"]["inputs"]["steps"], 20)
        # Draft save/decode and the preview naming.
        self.assertEqual(prompt["draft_save"]["class_type"], "VRGDG_MiniMaxH3SaveDraft")
        self.assertEqual(prompt["draft_save"]["inputs"]["latent"], ["125", 0])
        self.assertTrue(prompt["draft_save"]["inputs"]["checkpoint_path"].endswith("pass1.pt"))
        self.assertEqual(prompt["draft_decode"]["inputs"]["samples"], ["draft_save", 0])
        self.assertEqual(prompt["142"]["inputs"]["images"], ["draft_decode", 0])
        self.assertTrue(prompt["142"]["inputs"]["filename_prefix"].endswith("_draft_stage1"))
        # Every Pass 2 node and the refine tail are gone.
        for node_id in ("21", "207", "190", "191", "192", "193", "181", "182", "188", "189", "194", "231"):
            self.assertNotIn(node_id, prompt, node_id)
        classes = {node.get("class_type") for node in prompt.values()}
        self.assertNotIn(mod.CHUNK_CLASS, classes)
        self.assertEqual(built["draft_sage_attention"], {"mode": "disabled", "pass1_node_id": None})
        self.assertTrue(mod.validate_draft_prompt(prompt))

    def test_draft_keeps_only_the_pass1_sage_patch_when_auto(self):
        mod = load_module()
        built = self.draft(mod, self.payload(sage_attention="auto"))
        prompt = built["prompt"]

        self.assertIn("230", prompt)
        self.assertEqual(prompt["230"]["inputs"], {"model": ["20", 0], "sage_attention": "auto"})
        self.assertEqual(prompt["124"]["inputs"]["model"], ["230", 0])
        self.assertEqual(prompt["126"]["inputs"]["model"], ["230", 0])
        self.assertNotIn("231", prompt)
        self.assertEqual(built["draft_sage_attention"], {"mode": "auto", "pass1_node_id": "230"})
        self.assertTrue(mod.validate_draft_prompt(prompt))

    def test_draft_keeps_the_input_audio_drive_path(self):
        mod = load_module()
        built = self.draft(mod, self.source_payload(sage_attention="disabled"))
        prompt = built["prompt"]
        self.assertEqual(prompt["142"]["inputs"]["audio"], ["172", 1])
        self.assertEqual(prompt["172"]["inputs"]["source_audio"], ["171", 0])
        self.assertEqual(prompt["172"]["inputs"]["av_latent"], ["136", 1])
        self.assertNotIn("19", prompt)
        self.assertTrue(mod.validate_draft_prompt(prompt))

    def test_draft_keeps_the_built_in_audio_decode(self):
        mod = load_module()
        prompt = self.draft(mod, self.payload(sage_attention="disabled"))["prompt"]
        self.assertEqual(prompt["142"]["inputs"]["audio"], ["19", 0])
        self.assertEqual(prompt["19"]["inputs"]["samples"], ["125", 0])
        self.assertNotIn("171", prompt)
        self.assertNotIn("172", prompt)

    def test_the_two_pass_validator_rejects_a_draft_graph(self):
        mod = load_module()
        prompt = self.draft(mod, self.payload())["prompt"]
        with self.assertRaises(ValueError):
            mod.validate_prompt(prompt)

    def test_draft_validator_rejects_a_pass2_expert_or_node(self):
        mod = load_module()
        prompt = self.draft(mod, self.payload())["prompt"]
        prompt["207"] = {"class_type": "LoraLoaderBypassModelOnly",
                         "inputs": {"model": ["20", 0], "lora_name": TURBO_LORA, "strength_model": 1.0}}
        with self.assertRaises(ValueError) as caught:
            mod.validate_draft_prompt(prompt)
        self.assertIn("Pass 2 nodes", str(caught.exception))

        # Any node that reaches the Turbo4 expert is refused, even on a fresh id.
        prompt = self.draft(mod, self.payload())["prompt"]
        prompt["240"] = {"class_type": "H3MoEApply",
                         "inputs": {"model": ["20", 0], "experts_file": PASS2_EXPERT}}
        with self.assertRaises(ValueError) as caught:
            mod.validate_draft_prompt(prompt)
        self.assertIn("Pass 2 expert", str(caught.exception))

    def test_draft_validator_rejects_a_final_style_output_name(self):
        mod = load_module()
        prompt = self.draft(mod, self.payload())["prompt"]
        prompt["142"]["inputs"]["filename_prefix"] = prompt["142"]["inputs"]["filename_prefix"].replace(
            "_draft_stage1", "_stage2")
        with self.assertRaises(ValueError) as caught:
            mod.validate_draft_prompt(prompt)
        self.assertIn("_draft_stage1", str(caught.exception))

    def test_draft_validator_rejects_a_missing_draft_save(self):
        mod = load_module()
        prompt = self.draft(mod, self.payload())["prompt"]
        prompt["142"]["inputs"]["images"] = ["125", 0]
        prompt.pop("draft_decode")
        prompt.pop("draft_save")
        with self.assertRaises(ValueError) as caught:
            mod.validate_draft_prompt(prompt)
        self.assertIn("missing Pass 1 nodes", str(caught.exception))

    def test_final_graph_is_unchanged_by_the_draft_work(self):
        mod = load_module()
        final = self.build(mod, self.payload(sage_attention="auto"))["prompt"]
        # The final graph still has both passes, both Sage patches and no draft nodes.
        self.assertIn("21", final)
        self.assertIn("207", final)
        self.assertEqual(final["231"]["inputs"]["model"], ["207", 0])
        self.assertNotIn("draft_save", final)
        self.assertNotIn("draft_decode", final)
        self.assertTrue(mod.validate_prompt(final))

    def test_route_dispatches_and_validates_by_phase(self):
        # The routes module needs ComfyUI's server, so assert on its source: the
        # build route must pick the draft builder and the queue route must pick
        # the draft validator when the phase says draft.
        source = (ROOT / "runner" / "minimax_ref2va_moe_routes.py").read_text(encoding="utf-8")
        self.assertIn("build_draft_prompt", source)
        self.assertIn("validate_draft_prompt", source)
        self.assertIn('_render_phase(payload) == "draft"', source)
        self.assertIn('phase = str((payload or {}).get("render_phase") or "full")', source)


if __name__ == "__main__":
    unittest.main()
