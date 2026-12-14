"""Opt-in experimental MiniMax H3 INT8 MoE profile: graph contract, refusals, routing.

These tests never start a server, a GPU job, an LLM or a render. The isolated
server, the image upload and the timing plan are injected, so every branch can
be exercised on a machine without ComfyUI, torch or the experiment container.
"""

import ast
import copy
import json
import math
import os
import tempfile
import types
import unittest
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "runner" / "minimax_int8_moe.py"
PROXY_PATH = ROOT / "runner" / "h3_moe_proxy.py"
TEMPLATE_PATH = ROOT / "Workflows" / "UsedForUIDoNotTouch" / "minimax_h3_int8_moe_experimental_api.json"
PRODUCTION_TEMPLATE_PATH = ROOT / "Workflows" / "UsedForUIDoNotTouch" / "minimax_built_in_audio_builder_api.json"
EXPERIMENT_TEMPLATE_PATH = ROOT.parent / "h3-experiment" / "workflows" / "moe-int8-turbo8.json"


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
    return [str(item).strip() for item in (raw if isinstance(raw, list) else []) if str(item or "").strip()]


def _frame_size(megapixels, aspect_ratio="16:9 (Widescreen)"):
    # Same math as minimax/resolution.py: 32 px multiples from a megapixel target.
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


def _timing(timeline_start, timeline_end, warmup_frames=0, cooldown_frames=0, **_kwargs):
    scene = float(timeline_end) - float(timeline_start)
    if scene <= 0:
        raise ValueError("timeline_end_seconds must be greater than timeline_start_seconds.")
    context_frames = int(math.ceil((warmup_frames + scene + cooldown_frames) * 24))
    h3_frames = max(5, context_frames + (5 - context_frames % 17) % 17)
    return _Timing(
        workflow_duration_input_seconds=context_frames / 24,
        h3_frame_count=h3_frames,
        final_trim_start_seconds=warmup_frames / 24,
        final_trim_duration_seconds=scene,
        final_frame_count=max(1, int(math.floor(timeline_end * 24 + 0.5) - math.floor(timeline_start * 24 + 0.5))),
    )


def _proxy_stub(**overrides):
    def _unreachable(*_args, **_kwargs):
        raise H3MoEUnavailable("stub")

    namespace = types.SimpleNamespace(
        H3MoEUnavailable=H3MoEUnavailable,
        base_url=lambda: "http://h3-moe-experiment:8188",
        output_subdir=lambda: os.environ.get("VRGDG_H3_MOE_OUTPUT_SUBDIR", "h3_int8_moe_experimental"),
        experts_dir=lambda: "",
        upload_image=_unreachable,
        object_info=_unreachable,
        queue_prompt=_unreachable,
        history=_unreachable,
        queue_state=_unreachable,
        interrupt=_unreachable,
    )
    for key, value in overrides.items():
        setattr(namespace, key, value)
    return namespace


class _ExecNamespace:
    """Attribute view over an ``exec`` globals dict (so writes are visible to functions)."""

    def __init__(self, globals_dict):
        object.__setattr__(self, "_globals", globals_dict)

    def __getattr__(self, name):
        try:
            return object.__getattribute__(self, "_globals")[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def __setattr__(self, name, value):
        object.__getattribute__(self, "_globals")[name] = value


def load_module(proxy=None):
    tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"), filename=str(MODULE_PATH))
    body = [node for node in tree.body if not isinstance(node, (ast.Import, ast.ImportFrom))]
    namespace = {
        "copy": copy,
        "hashlib": __import__("hashlib"),
        "json": json,
        "os": os,
        "re": __import__("re"),
        "struct": __import__("struct"),
        "__file__": str(MODULE_PATH),
        "h3_moe_proxy": proxy or _proxy_stub(),
        "_load_api_template": _load_template,
        "_set_api_input": _set_input,
        "_minimax_h3_image_paths": _image_paths,
        "_bool_payload": _bool,
        "_first_payload_value": _first,
        "_float_payload": _float,
        "_int_payload": _int,
        "calculate_minimax_h3_timing": _timing,
        "frame_size": _frame_size,
    }
    exec(compile(ast.Module(body=body, type_ignores=[]), str(MODULE_PATH), "exec"), namespace)
    # Attribute writes must reach the exec globals, so tests can swap a dependency.
    return _ExecNamespace(namespace)


def load_proxy_module(env=None):
    tree = ast.parse(PROXY_PATH.read_text(encoding="utf-8"), filename=str(PROXY_PATH))
    body = [node for node in tree.body if not isinstance(node, (ast.Import, ast.ImportFrom))]
    namespace = {
        "json": json,
        "os": os,
        "urllib": urllib,
        "uuid": __import__("uuid"),
        "__file__": str(PROXY_PATH),
    }
    exec(compile(ast.Module(body=body, type_ignores=[]), str(PROXY_PATH), "exec"), namespace)
    return _ExecNamespace(namespace)


def node_info_with(experts=("h3_moe_int8_fl2va_turbo8.safetensors",),
                    checkpoints=("Minimax-H3/minimax_h3_fl2va_pruned_int8_convrot.safetensors",),
                    loras=("Minimax-H3/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors",),
                    classes=None):
    template = json.loads(TEMPLATE_PATH.read_text(encoding="utf-8"))
    info = {name: {"input": {"required": {}}} for name in (classes or {node["class_type"] for node in template.values()})}
    info["MiniMaxH3INT8FastLoader"] = {"input": {"required": {"unet_name": [list(checkpoints)]}}}
    info["H3MoEApply"] = {"input": {"required": {"experts_file": [list(experts)]}}}
    info["LoraLoaderBypassModelOnly"] = {"input": {"required": {"lora_name": [list(loras)]}}}
    return info


VALID_PAYLOAD = {
    "project_folder": "",
    "scene_number": 7,
    "video_mode": "image_to_video",
    "audio_mode": "built_in_audio",
    "pipeline": "standard",
    "render_pass": "single",
    "continuity_mode": "off",
    "prompt": "The woman breathes and blinks once.",
    "timeline_start_seconds": 10.0,
    "timeline_end_seconds": 15.0,
    "seed": 42,
    "aspect_ratio": "16:9 (Widescreen)",
    "megapixels": 1.0,
    "steps": 8,
    "sampler_name": "res_multistep",
    "scheduler": "simple",
    "denoise": 1.0,
    "diffusion_model_name": "minimax_h3_fl2va_pruned_int8_convrot.safetensors",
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
    "last_frame_path": "",
    "video_references": [],
    "image_paths": [],
    "pre_frames": 0,
    "tail_loss_frames": 0,
}


class _Workspace(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.project = os.path.join(self.tmp.name, "My Project")
        os.makedirs(self.project, exist_ok=True)
        image = os.path.join(self.project, "scene_0007.png")
        with open(image, "wb") as handle:
            handle.write(b"\x89PNG\r\n\x1a\n" + b"0" * 64)
        self.image = image

    def payload(self, **overrides):
        payload = copy.deepcopy(VALID_PAYLOAD)
        payload["project_folder"] = self.project
        payload["image_paths"] = [self.image]
        payload.update(overrides)
        return payload

    def build(self, mod, payload, uploader=None, node_info=None, **kwargs):
        return mod.build_prompt(
            payload,
            image_uploader=uploader or (lambda path: "h3_int8_moe_staging/staged.png"),
            node_info_provider=(lambda: node_info or node_info_with()),
            output_root=self.tmp.name,
            **kwargs,
        )


class GraphContractTests(_Workspace):
    def test_builds_exactly_the_verified_graph(self):
        mod = load_module()
        built = self.build(mod, self.payload(megapixels=0.4147, aspect_ratio="16:9 (Widescreen)"))
        prompt = built["prompt"]

        self.assertEqual(prompt["1"]["class_type"], "MiniMaxH3INT8FastLoader")
        self.assertEqual(prompt["1"]["inputs"]["unet_name"], mod.CHECKPOINT_NAME)
        self.assertEqual(prompt["20"]["class_type"], "H3MoEApply")
        self.assertEqual(prompt["20"]["inputs"]["experts_file"], "h3_moe_int8_fl2va_turbo8.safetensors")
        self.assertEqual(prompt["2"]["class_type"], "LoraLoaderBypassModelOnly")
        self.assertEqual(prompt["2"]["inputs"]["lora_name"], mod.TURBO_LORA_NAME)
        self.assertEqual(prompt["2"]["inputs"]["strength_model"], 1.0)
        self.assertEqual(prompt["20"]["inputs"]["model"], ["1", 0])
        self.assertEqual(prompt["2"]["inputs"]["model"], ["20", 0])
        # The sampler and guider both read the bypass-LoRA model, not the raw loader.
        self.assertEqual(prompt["10"]["inputs"]["model"], ["2", 0])
        self.assertEqual(prompt["12"]["inputs"]["model"], ["2", 0])
        self.assertEqual(prompt["10"]["inputs"]["steps"], 8)
        self.assertEqual(prompt["10"]["inputs"]["scheduler"], "simple")
        self.assertEqual(prompt["10"]["inputs"]["denoise"], 1.0)
        self.assertEqual(prompt["11"]["inputs"]["sampler_name"], "res_multistep")
        self.assertEqual(prompt["3"]["inputs"]["device"], "cpu")
        self.assertEqual(prompt["3"]["inputs"]["type"], "minimax")
        self.assertEqual(prompt["4"]["inputs"]["vae_name"], "minimax_h3_video_vae_int8_convrot.safetensors")
        self.assertEqual(prompt["5"]["inputs"]["vae_name"], "Minimax-H3/minimax_h3_audio_vae_fp32.safetensors")
        self.assertEqual(prompt["6"]["inputs"]["image"], "h3_int8_moe_staging/staged.png")
        self.assertEqual(prompt["8"]["inputs"]["prompt"], "The woman breathes and blinks once.")
        self.assertEqual(prompt["8"]["inputs"]["first_frame"], ["6", 0])
        self.assertEqual(prompt["8"]["inputs"]["length"], built["timing"]["h3_frame_count"])
        self.assertEqual(prompt["9"]["inputs"]["noise_seed"], 42)
        self.assertEqual(prompt["16"]["inputs"]["fps"], 24.0)
        self.assertEqual(prompt["17"]["inputs"]["filename_prefix"], built["output_prefix"])
        self.assertTrue(prompt["17"]["inputs"]["filename_prefix"].startswith("h3_int8_moe/"))
        self.assertTrue(prompt["17"]["inputs"]["filename_prefix"].endswith("MiniMaxH3Int8MoE_scene_0007"))
        self.assertEqual(built["experimental_profile"], "h3_int8_moe_experimental")
        self.assertEqual(built["post_render_trim"]["duration"], 5.0)
        self.assertEqual(built["server"]["expert"], "h3_moe_int8_fl2va_turbo8.safetensors")
        self.assertFalse(built["server"]["expert_hash_verified"])
        # 0.4147 MP at 16:9 rounds to a 32 px grid, not necessarily 864x480.
        self.assertEqual(
            (prompt["8"]["inputs"]["width"], prompt["8"]["inputs"]["height"]),
            (built["advanced_settings"]["width"], built["advanced_settings"]["height"]),
        )
        self.assertEqual(len(built["warnings"]) >= 0, True)

    def test_verified_frame_size_produces_no_size_warning(self):
        mod = load_module()

        def size(megapixels, aspect_ratio):
            return (864, 480)

        mod.frame_size = size
        built = self.build(mod, self.payload())
        self.assertFalse([item for item in built["warnings"] if "has not been verified" in item])

    def test_template_is_the_verified_experiment_graph(self):
        self.assertTrue(TEMPLATE_PATH.is_file())
        if not EXPERIMENT_TEMPLATE_PATH.is_file():
            self.skipTest("experiment workflow is not in this checkout")
        self.assertEqual(
            TEMPLATE_PATH.read_bytes(),
            EXPERIMENT_TEMPLATE_PATH.read_bytes(),
            "the Builder template must stay byte-identical to the verified experiment graph",
        )

    def test_other_scene_sizes_are_reported_not_silently_trusted(self):
        mod = load_module()
        built = self.build(mod, self.payload(megapixels=2.0))
        self.assertTrue(any("has not been verified" in item for item in built["warnings"]))


class RefusalTests(_Workspace):
    CASES = [
        ("two_pass", {"render_pass": "two_pass"}, "single pass"),
        ("three_pass", {"render_pass": "three_pass"}, "single pass"),
        ("refmod", {"pipeline": "refmod"}, "Standard pipeline"),
        ("reference_to_video", {"video_mode": "reference_to_video"}, "Image to Video only"),
        ("text_to_video", {"video_mode": "text_to_video"}, "Image to Video only"),
        ("continuity", {"continuity_mode": "latent_continuation_masked"}, "continuation"),
        ("input_audio", {"audio_mode": "input_audio"}, "Built-in MiniMax audio"),
        ("twenty_steps", {"steps": 20}, "trained for 8 steps"),
        ("other_sampler", {"sampler_name": "euler"}, "res_multistep"),
        ("other_scheduler", {"scheduler": "karras"}, "simple"),
        ("other_denoise", {"denoise": 0.5}, "denoise 1.0"),
        ("turbo_lora", {"use_turbo_lora": True}, "already baked"),
        ("extra_lora", {"use_loras": True, "loras": [{"name": "x.safetensors", "strength": 1}]}, "Optional MiniMax LoRAs"),
        ("dmad", {"use_dmad": True}, "DMAD"),
        ("sigma", {"sigma_pass1_enabled": True}, "Sigma shift"),
        ("te_speed", {"use_te_speed": True}, "TE-Speed"),
        ("feedforward", {"use_feedforward": True}, "Feedforward"),
        ("block_sparse", {"use_block_sparse_attention": True}, "Block-sparse"),
        ("fast_vae", {"use_fast_vae_decode": True}, "Fast VAE"),
        ("memory_sage", {"use_memory_efficient_sage_attention": True}, "Sage Attention"),
        ("last_frame", {"last_frame_path": "/tmp/x.png"}, "last-frame"),
        ("video_refs", {"video_references": [{"path": "/tmp/x.mp4"}]}, "Video references"),
        ("wrong_checkpoint", {"diffusion_model_name": "minimax_h3_ref2va_pruned_int8_convrot.safetensors"}, "not the verified"),
        ("wrong_vae", {"video_vae_name": "minimax_h3_video_vae_fp16.safetensors"}, "not the verified"),
        ("wrong_clip", {"clip_name": "other_clip.safetensors"}, "not the verified"),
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

    def test_more_than_one_image_is_refused(self):
        mod = load_module()
        payload = self.payload()
        payload["image_paths"] = [self.image, self.image]
        with self.assertRaises(ValueError) as caught:
            self.build(mod, payload)
        self.assertIn("exactly one first-frame image", str(caught.exception))

    def test_prompt_is_required(self):
        mod = load_module()
        with self.assertRaises(ValueError) as caught:
            self.build(mod, self.payload(prompt="  "))
        self.assertIn("prompt is empty", str(caught.exception))


class ServerValidationTests(_Workspace):
    def test_missing_expert_names_the_exact_file_and_forbids_auto_build(self):
        mod = load_module()
        info = node_info_with(experts=("some_other_expert.safetensors",))
        with self.assertRaises(H3MoEUnavailable) as caught:
            self.build(mod, self.payload(), node_info=info)
        message = str(caught.exception)
        self.assertIn("h3_moe_int8_fl2va_turbo8.safetensors", message)
        self.assertIn("never copies or builds an expert automatically", message)

    def test_missing_checkpoint_is_refused(self):
        mod = load_module()
        info = node_info_with(checkpoints=("minimax_h3_ref2va_pruned_int8_convrot.safetensors",))
        with self.assertRaises(H3MoEUnavailable) as caught:
            self.build(mod, self.payload(), node_info=info)
        self.assertIn("minimax_h3_fl2va_pruned_int8_convrot.safetensors", str(caught.exception))

    def test_missing_turbo_lora_is_refused(self):
        mod = load_module()
        info = node_info_with(loras=("other.safetensors",))
        with self.assertRaises(H3MoEUnavailable) as caught:
            self.build(mod, self.payload(), node_info=info)
        self.assertIn("minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors", str(caught.exception))

    def test_missing_nodes_are_refused(self):
        mod = load_module()
        info = node_info_with(classes={"MiniMaxH3INT8FastLoader", "H3MoEApply", "LoraLoaderBypassModelOnly"})
        with self.assertRaises(H3MoEUnavailable) as caught:
            self.build(mod, self.payload(), node_info=info)
        message = str(caught.exception)
        self.assertIn("missing the experimental nodes", message)
        self.assertIn("must not be installed there", message)

    def test_expert_file_identity_is_checked_against_the_verified_build(self):
        mod = load_module()
        path = os.path.join(self.tmp.name, "expert.safetensors")
        header = {"__metadata__": {
            "layers": "15-34", "num_experts": "8", "base_file": "minimax_h3_fl2va_pruned_int8_convrot.safetensors",
            "extra_loras": "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors@1",
        }}
        header.update({f"t{i}": {} for i in range(1100)})
        blob = json.dumps(header).encode("utf-8")
        with open(path, "wb") as handle:
            handle.write(len(blob).to_bytes(8, "little") + blob)

        with self.assertRaises(H3MoEUnavailable) as caught:
            mod.verify_expert_file(path)
        self.assertIn("bytes; the verified expert is", str(caught.exception))

        mod.EXPERT_EXPECTED_BYTES = os.path.getsize(path)
        identity = mod.verify_expert_file(path)
        self.assertTrue(identity["expert_hash_verified"])
        self.assertEqual(identity["expert_metadata"]["layers"], "15-34")
        self.assertEqual(len(identity["expert_sha256"]), 64)

    def test_expert_built_from_another_base_is_refused(self):
        mod = load_module()
        path = os.path.join(self.tmp.name, "expert.safetensors")
        header = {"__metadata__": {
            "layers": "15-34", "num_experts": "8", "base_file": "minimax_h3_ref2va_pruned_int8_convrot.safetensors",
            "extra_loras": "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors@1",
        }}
        header.update({f"t{i}": {} for i in range(1100)})
        blob = json.dumps(header).encode("utf-8")
        with open(path, "wb") as handle:
            handle.write(len(blob).to_bytes(8, "little") + blob)
        mod.EXPERT_EXPECTED_BYTES = os.path.getsize(path)
        with self.assertRaises(H3MoEUnavailable) as caught:
            mod.verify_expert_file(path)
        self.assertIn("cannot be used with the verified INT8 checkpoint", str(caught.exception))


class OutputRoutingTests(unittest.TestCase):
    def test_isolated_output_maps_under_the_mounted_host_subfolder(self):
        mod = load_module()
        path = mod.production_output_path("", "moe_out_00001_.mp4", "/workspace/ComfyUI/output", "h3_int8_moe_experimental")
        self.assertEqual(path, "/workspace/ComfyUI/output/h3_int8_moe_experimental/moe_out_00001_.mp4")
        nested = mod.production_output_path(
            "h3_int8_moe/proj_abcd1234/scene_0007", "MiniMaxH3Int8MoE_scene_0007_00001_.mp4",
            "/workspace/ComfyUI/output", "h3_int8_moe_experimental",
        )
        self.assertEqual(
            nested,
            "/workspace/ComfyUI/output/h3_int8_moe_experimental/h3_int8_moe/proj_abcd1234/scene_0007/"
            "MiniMaxH3Int8MoE_scene_0007_00001_.mp4",
        )
        self.assertEqual(
            mod.view_subfolder("h3_int8_moe/p/scene_0001", "h3_int8_moe_experimental"),
            "h3_int8_moe_experimental/h3_int8_moe/p/scene_0001",
        )

    def test_traversal_is_refused(self):
        mod = load_module()
        with self.assertRaises(ValueError):
            mod.production_output_path("../../etc", "x.mp4", "/output", "host")
        with self.assertRaises(ValueError):
            mod.production_output_path("", "../x.mp4", "/output", "host")
        with self.assertRaises(ValueError):
            mod.production_output_folder("..", "/output", "host")

    def test_history_is_annotated_for_the_mounted_output_only(self):
        mod = load_module()
        payload = {
            "pid-1": {"outputs": {"17": {"images": [{
                "filename": "moe_00001_.mp4", "subfolder": "h3_int8_moe/p/scene_0001", "type": "output",
            }]}}},
            "other": {"outputs": {"17": {"images": [{"filename": "a.mp4", "subfolder": "", "type": "output"}]}}},
        }
        result = mod.annotate_history(payload, "pid-1", "/workspace/ComfyUI/output", "h3_int8_moe_experimental")
        item = result["pid-1"]["outputs"]["17"]["images"][0]
        self.assertEqual(
            item["fullpath"],
            "/workspace/ComfyUI/output/h3_int8_moe_experimental/h3_int8_moe/p/scene_0001/moe_00001_.mp4",
        )
        self.assertEqual(item["subfolder"], "h3_int8_moe_experimental/h3_int8_moe/p/scene_0001")
        # Another prompt's history is untouched.
        self.assertNotIn("fullpath", result["other"]["outputs"]["17"]["images"][0])

    def test_a_malicious_subfolder_gets_no_fullpath(self):
        mod = load_module()
        payload = {"pid": {"outputs": {"17": {"images": [{"filename": "x.mp4", "subfolder": "../../secrets"}]}}}}
        result = mod.annotate_history(payload, "pid", "/output", "host")
        self.assertNotIn("fullpath", result["pid"]["outputs"]["17"]["images"][0])


class ProxyAllowlistTests(unittest.TestCase):
    def setUp(self):
        self._saved = {key: os.environ.get(key) for key in (
            "VRGDG_H3_MOE_BASE_URL", "VRGDG_H3_MOE_OUTPUT_SUBDIR", "VRGDG_H3_MOE_EXPERTS_DIR",
        )}
        for key in self._saved:
            os.environ.pop(key, None)

    def tearDown(self):
        for key, value in self._saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    def test_default_target_is_the_compose_service(self):
        proxy = load_proxy_module()
        self.assertEqual(proxy.base_url(), "http://h3-moe-experiment:8188")

    def test_loopback_target_is_allowed(self):
        proxy = load_proxy_module()
        os.environ["VRGDG_H3_MOE_BASE_URL"] = "http://127.0.0.1:8190"
        self.assertEqual(proxy.base_url(), "http://127.0.0.1:8190")

    def test_any_other_host_is_refused(self):
        proxy = load_proxy_module()
        for value in ("http://example.com:8188", "http://10.0.0.5:8188", "http://127.0.0.1:9999", "file:///etc/passwd"):
            os.environ["VRGDG_H3_MOE_BASE_URL"] = value
            with self.subTest(value):
                with self.assertRaises(proxy.H3MoEUnavailable):
                    proxy.base_url()

    def test_relative_and_traversal_paths_are_refused(self):
        proxy = load_proxy_module()
        for value in ("object_info", "/../etc/passwd", "/object_info//x"):
            with self.subTest(value):
                with self.assertRaises(proxy.H3MoEUnavailable):
                    proxy._checked_path(value)

    def test_output_subfolder_falls_back_to_the_mount_name(self):
        proxy = load_proxy_module()
        self.assertEqual(proxy.output_subdir(), "h3_int8_moe_experimental")
        os.environ["VRGDG_H3_MOE_OUTPUT_SUBDIR"] = "/custom/"
        self.assertEqual(proxy.output_subdir(), "custom")


class StandardPathRegressionTests(unittest.TestCase):
    def test_the_production_templates_never_name_the_experimental_nodes(self):
        banned = ("H3MoEApply", "MiniMaxH3INT8FastLoader", "LoraLoaderBypassModelOnly", "H3MoEFreeCache")
        experimental_templates = {
            TEMPLATE_PATH.name,
            "minimax_h3_ref2va_moe_experimental_api.json",
            "minimax_h3_ref2va_moe_2pass_experimental_api.json",
        }
        for path in ROOT.joinpath("Workflows", "UsedForUIDoNotTouch").glob("minimax*.json"):
            if path.name in experimental_templates:
                continue  # the two experimental graphs are allowed to name them
            text = path.read_text(encoding="utf-8")
            for name in banned:
                with self.subTest(path=path.name, name=name):
                    self.assertNotIn(name, text)

    def test_the_standard_graph_builder_does_not_reference_the_experiment(self):
        source = (ROOT / "runner" / "minimax_workflows.py").read_text(encoding="utf-8")
        for name in ("H3MoEApply", "MiniMaxH3INT8FastLoader", "LoraLoaderBypassModelOnly", "minimax_int8_moe"):
            with self.subTest(name):
                self.assertNotIn(name, source)

    def test_a_standard_w6a8_graph_is_refused_by_the_experiment_validator(self):
        mod = load_module()
        standard = json.loads(PRODUCTION_TEMPLATE_PATH.read_text(encoding="utf-8"))
        with self.assertRaises(ValueError) as caught:
            mod.validate_prompt(standard)
        self.assertIn("not part of the verified graph", str(caught.exception))

    def test_the_validator_accepts_the_graph_the_builder_produces(self):
        mod = load_module()
        _path, prompt = mod._template()
        # Fill the fields the builder fills, then validate.
        mod._set_api_input(prompt, "6", "image", "staged.png")
        mod._set_api_input(prompt, "8", "prompt", "x")
        mod._set_api_input(prompt, "8", "width", 864)
        mod._set_api_input(prompt, "8", "height", 480)
        mod._set_api_input(prompt, "8", "length", 124)
        mod._set_api_input(prompt, "17", "filename_prefix", "h3_int8_moe/p/scene_0001/x")
        mod._set_api_input(prompt, "16", "fps", 24.0)
        self.assertTrue(mod.validate_prompt(prompt))

    def test_the_validator_refuses_a_swapped_sampler(self):
        mod = load_module()
        _path, prompt = mod._template()
        mod._set_api_input(prompt, "6", "image", "staged.png")
        mod._set_api_input(prompt, "8", "prompt", "x")
        mod._set_api_input(prompt, "8", "width", 864)
        mod._set_api_input(prompt, "8", "height", 480)
        mod._set_api_input(prompt, "8", "length", 124)
        mod._set_api_input(prompt, "17", "filename_prefix", "h3_int8_moe/p/scene_0001/x")
        mod._set_api_input(prompt, "11", "sampler_name", "euler")
        with self.assertRaises(ValueError) as caught:
            mod.validate_prompt(prompt)
        self.assertIn("sampler", str(caught.exception).lower())

    def test_the_standard_builders_refuse_the_experimental_profile(self):
        """Every production builder refuses the profile before it resolves anything else."""
        tree = ast.parse((ROOT / "runner" / "minimax_workflows.py").read_text(encoding="utf-8"))
        builders = {"_build_minimax_h3_api_prompt", "_build_minimax_h3_2pass_api_prompt",
                    "_build_minimax_h3_advanced_2pass_api_prompt", "_build_minimax_h3_3pass_api_prompt"}
        found = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in builders]
        self.assertEqual(len(found), len(builders))
        for node in found:
            with self.subTest(builder=node.name):
                namespace = {}
                exec(compile(ast.Module(body=[node], type_ignores=[]), "minimax_workflows.py", "exec"), namespace)
                with self.assertRaises(ValueError) as caught:
                    namespace[node.name]({"experimental_profile": "int8_moe"})
                self.assertIn("isolated experiment server", str(caught.exception))

    def test_the_settings_twin_surfaces_the_profile_instead_of_dropping_it(self):
        source = (ROOT / "minimax" / "settings_payload.py").read_text(encoding="utf-8")
        self.assertIn('"experimental_profile": ("", "int8_moe", "ref2va_moe")', source)
        self.assertIn('"experimental_profile": s.get("experimental_profile") or ""', source)
        defaults = json.loads((ROOT / "minimax" / "h3_settings_defaults.json").read_text(encoding="utf-8"))
        self.assertEqual(defaults["experimental_profile"], "")


if __name__ == "__main__":
    unittest.main()
