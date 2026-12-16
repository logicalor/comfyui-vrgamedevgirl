"""Opt-in experimental MiniMax H3 INT8 MoE render profile (isolated server only).

``research/reports/minimax-h3-int8-moe-experiment-2026-12-09.md`` documents exactly
one working configuration on the isolated ``h3-moe-experiment`` container:

    MiniMaxH3INT8FastLoader  Minimax-H3/minimax_h3_fl2va_pruned_int8_convrot.safetensors
      -> H3MoEApply          h3_moe_int8_fl2va_turbo8.safetensors
      -> LoraLoaderBypassModelOnly  Minimax-H3/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors @ 1.0
      -> res_multistep / simple / 8 steps / denoise 1.0
      -> CPU text encoder, INT8 video VAE, fp32 audio VAE, built-in MiniMax audio

Nothing else has been verified. This module therefore refuses every other model,
loader, pass count, sampler, step count, LoRA, audio mode and continuity mode
instead of substituting something. The production w6a8 graphs stay in
``minimax_workflows.py`` and are never touched here.

The graph template is the verified experiment graph, kept as
``Workflows/UsedForUIDoNotTouch/minimax_h3_int8_moe_experimental_api.json``
(byte-identical to ``h3-experiment/workflows/moe-int8-turbo8.json``).
"""

import copy
import hashlib
import json
import os
import re
import struct

from . import h3_moe_proxy
from .api_graph import _load_api_template, _set_api_input
from .minimax_inputs import _minimax_h3_image_paths
from .paths import _bool_payload, _first_payload_value, _float_payload, _int_payload
from ..minimax.latent_manager import calculate_minimax_h3_timing
from ..minimax.resolution import frame_size

PROFILE_ID = "h3_int8_moe_experimental"
PROFILE_LABEL = "MiniMax H3 INT8 MoE (experimental, isolated server)"

CHECKPOINT_NAME = "Minimax-H3/minimax_h3_fl2va_pruned_int8_convrot.safetensors"
CHECKPOINT_BASENAME = "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
EXPERT_FILE = "h3_moe_int8_fl2va_turbo8.safetensors"
TURBO_LORA_NAME = "Minimax-H3/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors"
TURBO_LORA_BASENAME = "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors"
CLIP_NAME = "Minimax-H3/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
CLIP_BASENAME = "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
VIDEO_VAE_NAME = "minimax_h3_video_vae_int8_convrot.safetensors"
AUDIO_VAE_NAME = "Minimax-H3/minimax_h3_audio_vae_fp32.safetensors"
AUDIO_VAE_BASENAME = "minimax_h3_audio_vae_fp32.safetensors"

STEPS = 8
SAMPLER_NAME = "res_multistep"
SCHEDULER = "simple"
DENOISE = 1.0
FPS = 24.0

# The only frame size that has been verified. Other scene sizes are allowed (they
# are scene-driven) but reported as a warning, never silently presented as tested.
VERIFIED_FRAME_SIZE = (864, 480)

OUTPUT_SUBDIR = "h3_int8_moe"
TEMPLATE_FILENAME = "minimax_h3_int8_moe_experimental_api.json"

EXPERT_EXPECTED_BYTES = 16861190312
EXPERT_EXPECTED_TENSORS = 1100
EXPERT_EXPECTED_LAYERS = "15-34"
EXPERT_EXPECTED_EXPERTS = "8"
EXPERT_EXPECTED_BASE = CHECKPOINT_BASENAME

# Everything the template uses. A prompt that names any other class was not built
# by this module and is refused at queue time.
TEMPLATE_CLASSES = {
    "MiniMaxH3INT8FastLoader", "H3MoEApply", "LoraLoaderBypassModelOnly", "CLIPLoader",
    "VAELoader", "LoadImage", "MiniMaxH3ImageToVideo", "RandomNoise", "BasicScheduler",
    "KSamplerSelect", "BasicGuider", "SamplerCustomAdvanced", "VAEDecode", "VAEDecodeAudio",
    "CreateVideo", "SaveVideo",
}

FREE_CACHE_PROMPT = {
    "1": {"class_type": "RandomNoise", "inputs": {"noise_seed": 42}},
    "2": {"class_type": "H3MoEFreeCache", "inputs": {"anything": ["1", 0]}},
    "3": {"class_type": "PreviewAny", "inputs": {"source": ["2", 0]}},
}


def template_path():
    return os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "Workflows",
        "UsedForUIDoNotTouch",
        TEMPLATE_FILENAME,
    )


# ---------------------------------------------------------------------------
# Request validation: only the verified configuration is accepted.
# ---------------------------------------------------------------------------

def _basename(value):
    return os.path.basename(str(value or "").strip().replace("\\", "/"))


def _same_model_name(value, expected):
    text = str(value or "").strip()
    if not text:
        return True
    return text == expected or _basename(text) == _basename(expected)


def _reject_unsupported(payload):
    """Raise ValueError listing every setting the verified profile cannot honour."""
    problems = []

    def reject(condition, message):
        if condition:
            problems.append(message)

    video_mode = str(payload.get("video_mode") or payload.get("mode") or "text_to_video").strip().lower()
    reject(
        video_mode != "image_to_video",
        f"video_mode {video_mode!r} is not supported. The verified INT8 MoE profile is Image to Video only.",
    )
    pipeline = str(payload.get("pipeline") or "standard").strip().lower()
    reject(
        pipeline not in {"", "standard"},
        f"pipeline {pipeline!r} is not supported. Switch the project back to the Standard pipeline; "
        "RefMod was not part of the verified INT8 MoE run.",
    )

    requested_pass = str(payload.get("render_pass") or "single").strip().lower()
    reject(
        requested_pass != "single",
        f"render_pass {requested_pass!r} is not supported. The verified INT8 MoE profile is a single pass; "
        "two_pass and three_pass were never run with the MoE expert.",
    )

    continuity = str(payload.get("continuity_mode") or "off").strip().lower()
    reject(
        continuity not in {"", "off"},
        f"continuity_mode {continuity!r} is not supported. Masked latent continuation was never verified with MoE.",
    )

    audio_mode = str(payload.get("audio_mode") or "input_audio").strip().lower()
    reject(
        audio_mode != "built_in_audio",
        "audio_mode 'input_audio' is not supported. The verified INT8 MoE run used Built-in MiniMax audio "
        "(no Audio Drive path exists in that graph). Set the scene's Audio mode to Built-in MiniMax Audio.",
    )

    steps = _first_payload_value(payload, "steps", "pass1_steps", default=None)
    reject(
        steps not in (None, "", STEPS) and int(_safe_number(steps, -1)) != STEPS,
        f"steps {steps!r} is not supported. The FL2V eight-step Turbo LoRA in the expert is trained for {STEPS} steps.",
    )
    sampler = str(_first_payload_value(payload, "sampler_name", "pass1_sampler_name", default="") or "").strip()
    reject(
        bool(sampler) and sampler != SAMPLER_NAME,
        f"sampler {sampler!r} is not supported. The verified configuration is {SAMPLER_NAME}.",
    )
    scheduler = str(_first_payload_value(payload, "scheduler", "pass1_scheduler", default="") or "").strip()
    reject(
        bool(scheduler) and scheduler != SCHEDULER,
        f"scheduler {scheduler!r} is not supported. The verified configuration is {SCHEDULER}.",
    )
    denoise = _first_payload_value(payload, "denoise", "pass1_denoise", default=None)
    reject(
        denoise not in (None, "") and abs(_safe_number(denoise, -1) - DENOISE) > 1e-6,
        f"denoise {denoise!r} is not supported. The verified configuration runs denoise {DENOISE}.",
    )

    reject(
        _bool_payload(payload, "use_turbo_lora", False),
        "Use Turbo LoRA is on. The eight-step Turbo LoRA is already baked into the expert and applied by "
        "LoraLoaderBypassModelOnly; loading a second one is not the verified configuration.",
    )
    loras = payload.get("loras")
    active_loras = [
        item for item in (loras if isinstance(loras, list) else [])
        if isinstance(item, dict) and str(item.get("name") or "").strip() not in {"", "[none]"}
    ]
    reject(
        _bool_payload(payload, "use_loras", False) and bool(active_loras),
        "Optional MiniMax LoRAs are on. The verified INT8 MoE run used only the baked eight-step Turbo LoRA; "
        "turn the LoRA area off.",
    )
    reject(_bool_payload(payload, "use_dmad", False), "DMAD sampling is not supported by the INT8 MoE experiment.")
    reject(
        _bool_payload(payload, "sigma_pass1_enabled", False) or _bool_payload(payload, "sigma_pass2_enabled", False),
        "Sigma shift is not supported by the INT8 MoE experiment.",
    )
    for key, label in (
        ("use_te_speed", "TE-Speed"),
        ("use_feedforward", "Feedforward"),
        ("use_block_sparse_attention", "Block-sparse attention"),
        ("use_fast_vae_decode", "Fast VAE decode"),
        ("use_memory_efficient_sage_attention", "Memory-efficient Sage Attention"),
        ("two_pass_use_feedforward", "Two-pass feedforward"),
        ("two_pass_use_block_sparse_attention", "Two-pass block-sparse attention"),
        ("two_pass_use_fast_vae_decode", "Two-pass fast VAE decode"),
    ):
        reject(_bool_payload(payload, key, False), f"{label} is not part of the verified INT8 MoE graph; turn it off.")

    reject(
        bool(str(payload.get("last_frame_path") or "").strip()),
        "A last-frame image is not supported. The verified INT8 MoE run used a single first frame (FL2V, no FLF).",
    )
    video_references = payload.get("video_references")
    reject(
        bool(isinstance(video_references, list) and video_references),
        "Video references are not supported by the verified INT8 MoE graph.",
    )

    for key, expected, label in (
        ("diffusion_model_name", CHECKPOINT_NAME, "diffusion model"),
        ("clip_name", CLIP_NAME, "text encoder"),
        ("video_vae_name", VIDEO_VAE_NAME, "video VAE"),
        ("audio_vae_name", AUDIO_VAE_NAME, "audio VAE"),
    ):
        value = str(payload.get(key) or "").strip()
        reject(
            not _same_model_name(value, expected),
            f"The {label} {value!r} is not the verified INT8 MoE file {expected!r}. "
            "The experimental profile never swaps in a different model or loader; select the verified file.",
        )

    if problems:
        raise ValueError(
            f"{PROFILE_LABEL} cannot render these settings:\n- " + "\n- ".join(problems)
            + "\nNothing was queued and the standard w6a8 graph was not used as a fallback."
        )
    return {
        "video_mode": video_mode,
        "audio_mode": audio_mode,
        "pipeline": "standard",
        "render_pass": "single",
        "continuity_mode": "off",
    }


def _safe_number(value, fallback):
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(fallback)


# ---------------------------------------------------------------------------
# Server and expert validation, before anything is queued.
# ---------------------------------------------------------------------------

def _required_combo(node_info, input_name):
    try:
        value = node_info["input"]["required"][input_name]
        return list(value[0]) if isinstance(value, (list, tuple)) and value else []
    except (KeyError, TypeError, IndexError):
        return []


def verify_server(node_info_provider=None, expert_dir=None):
    """Check the isolated server has the exact nodes, checkpoint, LoRA and expert.

    Returns a dict with the checks that were performed, so the caller can show
    what was verified. Raises :class:`h3_moe_proxy.H3MoEUnavailable` (an
    actionable message) when anything is missing or different.
    """
    provider = node_info_provider or (lambda: h3_moe_proxy.object_info())
    info = provider()
    if not isinstance(info, dict) or not info:
        raise h3_moe_proxy.H3MoEUnavailable(
            "The isolated H3 server returned no node definitions. Restart the experiment container and try again."
        )

    missing = sorted(TEMPLATE_CLASSES - set(info))
    if missing:
        raise h3_moe_proxy.H3MoEUnavailable(
            "The isolated H3 server is missing the experimental nodes this profile needs: "
            + ", ".join(missing)
            + ".\nThese nodes exist only in the experiment image (docker-compose.h3-experiment.yml). "
            "They are not installed in the production server and must not be installed there."
        )

    loader = info.get("MiniMaxH3INT8FastLoader") or {}
    checkpoints = _required_combo(loader, "unet_name")
    if CHECKPOINT_NAME not in checkpoints:
        raise h3_moe_proxy.H3MoEUnavailable(
            f"The INT8 checkpoint {CHECKPOINT_NAME!r} is not on the isolated server.\n"
            f"Available: {', '.join(checkpoints) or '(none)'}.\n"
            "The INT8 MoE expert only works with this exact checkpoint; nothing was substituted."
        )

    moe = info.get("H3MoEApply") or {}
    experts = _required_combo(moe, "experts_file")
    if EXPERT_FILE not in experts:
        raise h3_moe_proxy.H3MoEUnavailable(
            f"The MoE expert {EXPERT_FILE!r} is not in the isolated expert directory.\n"
            f"Available: {', '.join(experts) or '(none)'}.\n"
            "Rebuild it from the exact INT8 checkpoint, or free disk/RAM first. "
            "The Builder never copies or builds an expert automatically."
        )

    bypass = info.get("LoraLoaderBypassModelOnly") or {}
    bypass_loras = _required_combo(bypass, "lora_name")
    if not any(_basename(name) == TURBO_LORA_BASENAME for name in bypass_loras):
        raise h3_moe_proxy.H3MoEUnavailable(
            f"The eight-step Turbo LoRA {TURBO_LORA_NAME!r} is not on the isolated server.\n"
            "The expert was built with it baked in at strength 1.0 and the verified graph also applies it "
            "through LoraLoaderBypassModelOnly. Install the exact file; no other LoRA is substituted."
        )

    report = {
        "server": h3_moe_proxy.base_url(),
        "nodes_present": True,
        "checkpoint": CHECKPOINT_NAME,
        "expert": EXPERT_FILE,
        "turbo_lora": TURBO_LORA_NAME,
        "expert_hash_verified": False,
    }
    directory = str(expert_dir if expert_dir is not None else h3_moe_proxy.experts_dir() or "").strip()
    if directory:
        identity = verify_expert_file(os.path.join(directory, EXPERT_FILE))
        report.update(identity)
    return report


def verify_expert_file(path):
    """Check the expert file's size, safetensors header and identity metadata.

    A sha256 is computed once per (path, size, mtime) and cached next to the temp
    directory; the file is ~16.9 GB, so it is never read on every render.
    """
    path = os.path.abspath(str(path or ""))
    if not os.path.isfile(path):
        raise h3_moe_proxy.H3MoEUnavailable(
            f"The expert file was not found at {path}.\n"
            "Set VRGDG_H3_MOE_EXPERTS_DIR or mount the isolated expert directory read-only."
        )
    size = os.path.getsize(path)
    if size != EXPERT_EXPECTED_BYTES:
        raise h3_moe_proxy.H3MoEUnavailable(
            f"The expert file {path} is {size} bytes; the verified expert is {EXPERT_EXPECTED_BYTES} bytes. "
            "This is a different build, so it is refused rather than silently used."
        )
    metadata, tensor_count = _safetensors_header(path)
    if tensor_count != EXPERT_EXPECTED_TENSORS:
        raise h3_moe_proxy.H3MoEUnavailable(
            f"The expert file has {tensor_count} tensors; the verified expert has {EXPERT_EXPECTED_TENSORS}."
        )
    if metadata.get("layers") != EXPERT_EXPECTED_LAYERS or metadata.get("num_experts") != EXPERT_EXPECTED_EXPERTS:
        raise h3_moe_proxy.H3MoEUnavailable(
            "The expert file's MoE layout does not match the verified build "
            f"(layers={metadata.get('layers')!r}, num_experts={metadata.get('num_experts')!r})."
        )
    if _basename(metadata.get("base_file", "")) != EXPERT_EXPECTED_BASE:
        raise h3_moe_proxy.H3MoEUnavailable(
            f"The expert was built from {metadata.get('base_file')!r}, not {EXPERT_EXPECTED_BASE!r}. "
            "It cannot be used with the verified INT8 checkpoint."
        )
    extra_loras = str(metadata.get("extra_loras") or "")
    if TURBO_LORA_BASENAME not in extra_loras or "@1" not in extra_loras:
        raise h3_moe_proxy.H3MoEUnavailable(
            f"The expert does not report the eight-step Turbo LoRA at strength 1.0 (extra_loras={extra_loras!r})."
        )
    return {
        "expert_hash_verified": True,
        "expert_size_bytes": size,
        "expert_sha256": _cached_sha256(path, size),
        "expert_metadata": {
            "layers": metadata.get("layers"),
            "num_experts": metadata.get("num_experts"),
            "base_file": metadata.get("base_file"),
            "extra_loras": extra_loras,
        },
    }


def _safetensors_header(path):
    with open(path, "rb") as handle:
        raw_length = handle.read(8)
        if len(raw_length) != 8:
            raise h3_moe_proxy.H3MoEUnavailable(f"The expert file {path} is not a safetensors file.")
        header_length = struct.unpack("<Q", raw_length)[0]
        if header_length <= 0 or header_length > 64 * 1024 * 1024:
            raise h3_moe_proxy.H3MoEUnavailable(f"The expert file {path} has an invalid safetensors header.")
        try:
            header = json.loads(handle.read(header_length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise h3_moe_proxy.H3MoEUnavailable(f"The expert file header could not be read: {exc}") from exc
    metadata = header.pop("__metadata__", {}) if isinstance(header, dict) else {}
    return {str(key): str(value) for key, value in (metadata or {}).items()}, len(header)


def _cached_sha256(path, size):
    """sha256 of the expert, cached by path/size/mtime so it is read once."""
    import tempfile
    import time

    cache_path = os.path.join(
        tempfile.gettempdir(), f"vrgdg_h3_moe_expert_{hashlib.sha1(path.encode('utf-8')).hexdigest()[:12]}.json"
    )
    stamp = f"{size}:{int(os.path.getmtime(path))}"
    try:
        with open(cache_path, "r", encoding="utf-8") as handle:
            cached = json.load(handle)
        if cached.get("stamp") == stamp and cached.get("sha256"):
            return str(cached["sha256"])
    except (OSError, ValueError):
        pass
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    value = digest.hexdigest()
    try:
        with open(cache_path, "w", encoding="utf-8") as handle:
            json.dump({"stamp": stamp, "sha256": value, "written": time.time()}, handle)
    except OSError:
        pass
    return value


# ---------------------------------------------------------------------------
# Graph construction.
# ---------------------------------------------------------------------------

def output_prefix(project_folder, scene_number):
    """Output prefix inside the isolated server's output directory."""
    project_name = re.sub(
        r"[^A-Za-z0-9_-]+", "_", os.path.basename(os.path.normpath(project_folder))
    ).strip("_") or "project"
    project_key = hashlib.sha1(os.path.normcase(os.path.abspath(project_folder)).encode("utf-8")).hexdigest()[:8]
    return "/".join([
        OUTPUT_SUBDIR,
        f"{project_name}_{project_key}",
        f"scene_{int(scene_number):04d}",
        f"MiniMaxH3Int8MoE_scene_{int(scene_number):04d}",
    ])


def production_output_path(subfolder, filename, output_root, host_subdir=None):
    """Map an isolated-server output item to the production container's path.

    The isolated output directory is mounted read-only inside the production
    container at ``<production output>/<host_subdir>``. Only plain relative
    names are accepted, so a served path can never escape that directory.
    """
    root = os.path.abspath(str(output_root or ""))
    if not root:
        raise ValueError("The production output directory is unknown.")
    relative = str(subfolder or "").strip().replace("\\", "/").strip("/")
    name = str(filename or "").strip().replace("\\", "/")
    parts = [part for part in relative.split("/") if part]
    if any(part in {".", ".."} for part in parts):
        raise ValueError(f"Refusing an output subfolder with traversal: {subfolder!r}")
    if not name or "/" in name or name in {".", ".."}:
        raise ValueError(f"Refusing an output filename: {filename!r}")
    host = str(host_subdir or h3_moe_proxy.output_subdir()).strip().strip("/")
    return os.path.join(root, *host.split("/"), *parts, name)


def production_output_folder(subfolder, output_root, host_subdir=None):
    """The production path of an isolated output subfolder (no filename)."""
    root = os.path.abspath(str(output_root or ""))
    if not root:
        raise ValueError("The production output directory is unknown.")
    relative = str(subfolder or "").strip().replace("\\", "/").strip("/")
    parts = [part for part in relative.split("/") if part]
    if any(part in {".", ".."} for part in parts):
        raise ValueError(f"Refusing an output subfolder with traversal: {subfolder!r}")
    host = str(host_subdir or h3_moe_proxy.output_subdir()).strip().strip("/")
    return os.path.join(root, *host.split("/"), *parts)


def view_subfolder(subfolder, host_subdir=None):
    """The subfolder value the production ``/view`` route needs for an isolated output."""
    relative = str(subfolder or "").strip().replace("\\", "/").strip("/")
    host = str(host_subdir or h3_moe_proxy.output_subdir()).strip().strip("/")
    return f"{host}/{relative}" if relative else host


def annotate_history(history_payload, prompt_id, output_root, host_subdir=None):
    """Add production ``fullpath``/``subfolder`` to isolated output items.

    The isolated ``SaveVideo`` node returns only ``filename``/``subfolder``.
    The Builder needs a real path to trim and collect the clip, so the mounted
    production path is derived here for each output item, keyed by prompt ID.
    Other prompt IDs in the payload are left untouched.
    """
    if not isinstance(history_payload, dict):
        return history_payload
    root = history_payload.get(str(prompt_id))
    if not isinstance(root, dict):
        return history_payload
    outputs = root.get("outputs")
    if not isinstance(outputs, dict):
        return history_payload
    for output in outputs.values():
        if not isinstance(output, dict):
            continue
        for key in ("images", "gifs", "videos", "animated"):
            items = output.get(key)
            if not isinstance(items, list):
                continue
            for item in items:
                if not isinstance(item, dict) or not str(item.get("filename") or "").endswith((".mp4", ".webm", ".mov", ".mkv", ".m4v")):
                    continue
                try:
                    item["fullpath"] = production_output_path(
                        item.get("subfolder", ""), item.get("filename", ""), output_root, host_subdir
                    )
                except ValueError:
                    continue
                item["subfolder"] = view_subfolder(item.get("subfolder", ""), host_subdir)
    return history_payload


def _template():
    path, prompt = _load_api_template(template_path())
    return path, copy.deepcopy(prompt)


def build_prompt(payload, *, image_uploader=None, node_info_provider=None, expert_dir=None, output_root=""):
    """Build the verified INT8 MoE graph for one Builder scene.

    ``image_uploader`` and ``node_info_provider`` are injectable so the graph
    contract and every refusal can be tested without a GPU or a live server.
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

    # Same precedence as _minimax_h3_effective_warmup_frames / _minimax_h3_cooldown_frames
    # in the production builder, so the frame count and trim match.
    warmup_frames = _int_payload(payload, "warmup_frames", 0, 0, 240) or _int_payload(payload, "pre_frames", 0, 0, 240)
    cooldown_frames = _int_payload(payload, "cooldown_frames", 0, 0, 240) or _int_payload(payload, "tail_loss_frames", 0, 0, 240)
    timing = calculate_minimax_h3_timing(
        timeline_start,
        timeline_end,
        warmup_frames,
        cooldown_frames,
        # Built-in audio is the only accepted audio mode; the standard builder pads
        # warm-up in that mode, so the frame count matches the production graph.
        shot_max_frames=payload.get("shot_max_frames"),
        pad_warmup=True,
    )

    image_paths = _minimax_h3_image_paths(payload)
    if len(image_paths) != 1:
        raise ValueError(
            f"The verified INT8 MoE profile renders from exactly one first-frame image; got {len(image_paths)}. "
            "Image + Reference to Video and multi-reference scenes are not supported."
        )
    source_image = os.path.abspath(image_paths[0])
    if not os.path.isfile(source_image):
        raise FileNotFoundError(f"The scene image for the INT8 MoE profile was not found: {source_image}")

    aspect_ratio = str(payload.get("aspect_ratio") or "16:9 (Widescreen)").strip()
    megapixels = _float_payload(payload, "megapixels", 0.9, 0.1, 16.0)
    width, height = frame_size(megapixels, aspect_ratio)

    seed_value = payload.get("seed", 69)
    try:
        seed = int(seed_value)
    except (TypeError, ValueError):
        seed = 69
    if seed < 0:
        seed = 0
    seed = min(seed, 0xFFFFFFFFFFFFFFFF)

    # Check the server, the exact checkpoint, the Turbo LoRA and the expert
    # before anything is staged or queued, so a wrong environment fails with the
    # fix in the message and nothing is left behind on the isolated server.
    server = verify_server(node_info_provider=node_info_provider, expert_dir=expert_dir)

    uploader = image_uploader or h3_moe_proxy.upload_image
    staged_image = uploader(source_image)
    if not str(staged_image or "").strip():
        raise h3_moe_proxy.H3MoEUnavailable("The isolated H3 server did not return an uploaded image name.")

    workflow_path, prompt = _template()
    _set_api_input(prompt, "1", "unet_name", CHECKPOINT_NAME)
    _set_api_input(prompt, "20", "experts_file", EXPERT_FILE)
    _set_api_input(prompt, "2", "lora_name", TURBO_LORA_NAME)
    _set_api_input(prompt, "2", "strength_model", 1.0)
    _set_api_input(prompt, "6", "image", staged_image)
    _set_api_input(prompt, "8", "prompt", video_prompt)
    _set_api_input(prompt, "8", "width", width)
    _set_api_input(prompt, "8", "height", height)
    _set_api_input(prompt, "8", "length", int(timing.h3_frame_count))
    _set_api_input(prompt, "9", "noise_seed", seed)
    _set_api_input(prompt, "10", "steps", STEPS)
    _set_api_input(prompt, "10", "scheduler", SCHEDULER)
    _set_api_input(prompt, "10", "denoise", DENOISE)
    _set_api_input(prompt, "11", "sampler_name", SAMPLER_NAME)
    _set_api_input(prompt, "16", "fps", FPS)
    prefix = output_prefix(project_folder, scene_number)
    _set_api_input(prompt, "17", "filename_prefix", prefix)

    validate_prompt(prompt)

    output_host_subdir = h3_moe_proxy.output_subdir()
    output_relative_folder = prefix.rsplit("/", 1)[0]
    isolated_output_folder = f"/workspace/ComfyUI/output/{output_relative_folder}"
    production_folder = production_output_folder(output_relative_folder, output_root, output_host_subdir)

    warnings = []
    if (width, height) != VERIFIED_FRAME_SIZE:
        warnings.append(
            f"{width}x{height} has not been verified for INT8 MoE; only {VERIFIED_FRAME_SIZE[0]}x{VERIFIED_FRAME_SIZE[1]} "
            "was measured (864x480, 124 frames, 8 steps). Review the clip before relying on it."
        )
    if warmup_frames or cooldown_frames:
        warnings.append(
            f"{warmup_frames} warm-up and {cooldown_frames} cool-down frames were never run with the MoE expert; "
            "the verified run used 0 and 0."
        )
    if _bool_payload(payload, "easy_cache_bypass", False):
        warnings.append("EasyCache bypass is on; the INT8 MoE graph has no caching nodes, so it has no effect.")
    if str(payload.get("sage_attention") or "auto").strip().lower() not in {"auto", "disabled"}:
        warnings.append(
            f"Sage Attention {payload.get('sage_attention')!r} only applies to the production loader; "
            "MiniMaxH3INT8FastLoader has no Sage Attention input, so it is not used here."
        )
    if _bool_payload(payload, "enable_fp16_accumulation", True) is False:
        warnings.append(
            "fp16 accumulation is a production loader option; MiniMaxH3INT8FastLoader has no such input, so it is not used here."
        )

    return {
        "workflow_path": workflow_path,
        "experimental_profile": PROFILE_ID,
        "experimental_label": PROFILE_LABEL,
        "server": server,
        "prompt": prompt,
        "used_seed": seed,
        "audio_mode": settings["audio_mode"],
        "timing": timing.to_dict(),
        "post_render_trim": {
            "start": timing.final_trim_start_seconds,
            "duration": timing.final_trim_duration_seconds,
            "frames": timing.final_frame_count,
        },
        "reference_inputs": {"image_count": 1, "video_count": 0, "video_audio_count": 0},
        "model_settings": {
            "diffusion_model_name": CHECKPOINT_NAME,
            "clip_name": CLIP_NAME,
            "video_vae_name": VIDEO_VAE_NAME,
            "audio_vae_name": AUDIO_VAE_NAME,
            "expert_file": EXPERT_FILE,
        },
        "advanced_settings": {
            "steps": STEPS,
            "sampler_name": SAMPLER_NAME,
            "scheduler": SCHEDULER,
            "denoise": DENOISE,
            "width": width,
            "height": height,
            "frame_count": int(timing.h3_frame_count),
            "fps": FPS,
        },
        "lora_settings": {"enabled": False, "count": 0, "loras": []},
        "turbo_settings": {
            "enabled": True,
            "baked_into_expert": True,
            "lora_name": TURBO_LORA_NAME,
            "strength": 1.0,
        },
        "output_folder": production_folder,
        "isolated_output_folder": isolated_output_folder,
        "output_prefix": prefix,
        "output_host_subdir": output_host_subdir,
        "warnings": warnings,
    }


def validate_prompt(prompt):
    """Refuse a graph that is not exactly the verified INT8 MoE configuration."""
    if not isinstance(prompt, dict) or not prompt:
        raise ValueError("The INT8 MoE workflow is empty.")

    classes = [str(node.get("class_type") or "") for node in prompt.values() if isinstance(node, dict)]
    unexpected = sorted(set(classes) - TEMPLATE_CLASSES)
    if unexpected:
        raise ValueError(
            "The INT8 MoE workflow contains nodes that are not part of the verified graph: "
            + ", ".join(unexpected)
            + ". Nothing was queued."
        )
    missing = sorted(TEMPLATE_CLASSES - set(classes))
    if missing:
        raise ValueError("The INT8 MoE workflow is missing verified nodes: " + ", ".join(missing))

    _require_inputs(prompt, "1", {"unet_name": CHECKPOINT_NAME}, "INT8 checkpoint")
    _require_inputs(prompt, "20", {"experts_file": EXPERT_FILE}, "MoE expert")
    _require_inputs(prompt, "2", {"lora_name": TURBO_LORA_NAME, "strength_model": 1.0}, "eight-step Turbo LoRA")
    _require_inputs(prompt, "3", {"type": "minimax", "device": "cpu"}, "CPU text encoder")
    _require_inputs(prompt, "4", {"vae_name": VIDEO_VAE_NAME}, "INT8 video VAE")
    audio_vae = prompt.get("5", {}).get("inputs", {}).get("vae_name")
    if _basename(audio_vae) != AUDIO_VAE_BASENAME:
        raise ValueError(f"The INT8 MoE workflow's audio VAE is {audio_vae!r}, not {AUDIO_VAE_NAME!r}.")
    _require_inputs(prompt, "10", {"steps": STEPS, "scheduler": SCHEDULER, "denoise": DENOISE}, "sampler schedule")
    _require_inputs(prompt, "11", {"sampler_name": SAMPLER_NAME}, "sampler")
    _require_inputs(prompt, "16", {"fps": FPS}, "video frame rate")

    for node_id, expected in (("10", ["2", 0]), ("12", ["2", 0])):
        model_ref = prompt.get(node_id, {}).get("inputs", {}).get("model")
        if list(model_ref or []) != expected:
            raise ValueError(
                f"Node {node_id} does not read the model from the bypass LoRA (expected {expected}, got {model_ref!r})."
            )

    prompt_text = str(prompt.get("8", {}).get("inputs", {}).get("prompt") or "").strip()
    if not prompt_text:
        raise ValueError("The INT8 MoE workflow has no video prompt.")
    for field in ("width", "height"):
        value = prompt.get("8", {}).get("inputs", {}).get(field)
        if not isinstance(value, int) or value < 32 or value % 32:
            raise ValueError(f"The INT8 MoE workflow's {field} must be a multiple of 32; got {value!r}.")
    length = prompt.get("8", {}).get("inputs", {}).get("length")
    if not isinstance(length, int) or length < 5:
        raise ValueError(f"The INT8 MoE workflow's frame length is invalid: {length!r}.")
    first_frame = prompt.get("8", {}).get("inputs", {}).get("first_frame")
    if list(first_frame or []) != ["6", 0]:
        raise ValueError("The INT8 MoE workflow must take its first frame from the uploaded scene image (node 6).")
    image_name = str(prompt.get("6", {}).get("inputs", {}).get("image") or "").strip()
    if not image_name:
        raise ValueError("The INT8 MoE workflow has no staged scene image.")
    prefix = str(prompt.get("17", {}).get("inputs", {}).get("filename_prefix") or "").strip()
    if not prefix or prefix.startswith("/") or ".." in prefix.split("/"):
        raise ValueError(f"The INT8 MoE workflow's output prefix is invalid: {prefix!r}.")
    return True


def _require_inputs(prompt, node_id, expected, label):
    inputs = prompt.get(node_id, {}).get("inputs", {})
    for name, value in expected.items():
        if inputs.get(name) != value:
            raise ValueError(
                f"The INT8 MoE workflow's {label} is wrong: node {node_id} {name} is {inputs.get(name)!r}, expected {value!r}."
            )


def free_cache_prompt():
    """The verified cache-release graph, submitted after a successful render."""
    return copy.deepcopy(FREE_CACHE_PROMPT)
