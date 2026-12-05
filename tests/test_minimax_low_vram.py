"""Graph-level checks for the opt-in low-VRAM H3 refinement path."""
import importlib.util
import json
import unittest
import importlib
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("minimax_low_vram", ROOT / "runner" / "minimax_low_vram.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class LowVramGraphTests(unittest.TestCase):
    def graph(self):
        path = ROOT / "Workflows" / "UsedForUIDoNotTouch" / "minimax_audio_driven_builder_latent_upscale_2pass_api.json"
        return json.loads(path.read_text())

    def test_graph_preserves_latent_save_order_and_reaches_refiner(self):
        graph = self.graph()
        # Simulate Builder's first-pass and final latent auto-save patches.
        graph["9851"] = {"class_type": "VRGDG_MiniMaxH3SaveLatent", "inputs": {"latent": ["125", 0], "pass1": True}}
        graph["189"]["inputs"]["original_av_latent"] = ["9851", 0]
        graph["9850"] = {"class_type": "VRGDG_MiniMaxH3SaveLatent", "inputs": {"latent": ["194", 0]}}
        graph["122"]["inputs"]["samples"] = ["9850", 0]
        # Existing sigma-shift IDs must never be overwritten.
        graph["9401"] = {"class_type": "ExistingSigmaShift", "inputs": {}}
        graph["9402"] = {"class_type": "ExistingSigmaShift", "inputs": {}}
        result = module.apply_low_vram_h3(graph, "model.safetensors", 2.0)
        up = graph[result["upscaler"]]
        self.assertEqual(up["inputs"]["av_latent"], ["9851", 0])
        self.assertEqual(graph["9851"]["inputs"]["latent"], ["125", 0])
        self.assertEqual(graph["9850"]["inputs"]["latent"], [result["cleanup"], 0])
        self.assertEqual(graph[result["cleanup"]]["inputs"]["anything"], ["194", 0])
        self.assertEqual(graph["122"]["inputs"]["samples"], ["9850", 0])
        self.assertEqual(graph[graph["194"]["inputs"]["noise"][0]]["class_type"], "DisableNoise")
        self.assertNotIn("device", graph["128"]["inputs"])
        conditioning_cleanup = result["conditioning_cleanup"]
        self.assertEqual(graph[conditioning_cleanup]["inputs"]["anything"], ["136", 0])
        self.assertEqual(graph["126"]["inputs"]["conditioning"], [conditioning_cleanup, 0])
        cond = graph["193"]["inputs"]["conditioning"]
        self.assertEqual(graph[cond[0]]["class_type"], "MiniMaxH3ConditioningUpscale")
        self.assertEqual(graph[cond[0]]["inputs"]["conditioning"], [conditioning_cleanup, 0])
        self.assertNotEqual(graph[conditioning_cleanup]["inputs"]["anything"], [conditioning_cleanup, 0])
        self.assertEqual(graph["9401"]["class_type"], "ExistingSigmaShift")
        self.assertEqual(graph["9402"]["class_type"], "ExistingSigmaShift")
        for node in graph.values():
            for value in node.get("inputs", {}).values():
                if isinstance(value, list) and len(value) == 2 and isinstance(value[0], str) and isinstance(value[1], int):
                    self.assertIn(value[0], graph)

    def test_masked_continuation_is_reapplied_after_noise(self):
        graph = self.graph()
        graph["9700"] = {"class_type": "VRGDG_MiniMaxH3LoadLatent", "inputs": {"scene_number": 1}}
        graph["9701"] = {"class_type": "VRGDG_MiniMaxH3ApplyMaskedContinuation", "inputs": {
            "latent": ["172", 0], "context_latent": ["9700", 0], "include_audio": False,
        }}
        graph["125"]["inputs"]["latent_image"] = ["9701", 0]
        graph["9851"] = {"class_type": "VRGDG_MiniMaxH3SaveLatent", "inputs": {"latent": ["125", 0], "pass1": True}}
        graph["189"]["inputs"]["original_av_latent"] = ["9851", 0]
        graph["9702"] = {"class_type": "VRGDG_MiniMaxH3ApplyMaskedContinuation", "inputs": {
            "latent": ["189", 0], "context_latent": ["9700", 0], "include_audio": False, "vae": ["119", 0],
        }}
        graph["194"]["inputs"]["latent_image"] = ["9702", 0]
        graph["9850"] = {"class_type": "VRGDG_MiniMaxH3SaveLatent", "inputs": {"latent": ["194", 0]}}
        graph["122"]["inputs"]["samples"] = ["9850", 0]

        result = module.apply_low_vram_h3(graph, "model.safetensors", 2.0)
        self.assertEqual(result["masked_continuation_node_id"], "9702")
        self.assertEqual(graph[result["upscaler"]]["inputs"]["av_latent"], ["9851", 0])
        self.assertEqual(graph["125"]["inputs"]["latent_image"], ["9701", 0])
        self.assertEqual(graph["9701"]["inputs"]["latent"], ["172", 0])
        joined = graph["9702"]["inputs"]["latent"]
        self.assertEqual(graph[joined[0]]["class_type"], "LTXVConcatAVLatent")
        self.assertEqual(graph["194"]["inputs"]["latent_image"], ["9702", 0])
        self.assertEqual(graph["9702"]["inputs"]["context_latent"], ["9700", 0])
        self.assertEqual(graph["9702"]["inputs"]["vae"], ["119", 0])
        self.assertFalse(graph["9702"]["inputs"]["include_audio"])
        self.assertEqual(graph["9850"]["inputs"]["latent"], [result["cleanup"], 0])
        self.assertNotIn("189", graph)
        for node in graph.values():
            for value in node.get("inputs", {}).values():
                if isinstance(value, list) and len(value) == 2 and isinstance(value[0], str) and isinstance(value[1], int):
                    self.assertIn(value[0], graph)

    def test_direct_decode_without_save(self):
        graph = self.graph()
        result = module.apply_low_vram_h3(graph, "model.safetensors", 2.0)
        self.assertEqual(graph["122"]["inputs"]["samples"], [result["cleanup"], 0])
        self.assertEqual(graph[result["upscaler"]]["inputs"]["av_latent"], ["125", 0])


class BuilderAdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(ROOT.parent))
        try:
            cls.workflows = importlib.import_module(f"{ROOT.name}.runner.minimax_workflows")
        except ModuleNotFoundError as exc:
            raise unittest.SkipTest(f"ComfyUI dependencies unavailable: {exc}")

    def test_actual_adapter_saves_both_latents_and_keeps_low_vram_opt_in(self):
        workflows = self.workflows
        mappings = {name: object() for name in (
            "MiniMaxH3LearnedLatentUpscaleT8Advanced", "MiniMaxH3AVLatentSeparateT8",
            "MiniMaxH3ConditioningUpscale", "MiniMaxH3AddNoise", "MiniMaxH3ShiftSigmas",
            "LTXVConcatAVLatent", "DisableNoise", "VRAMCleanup",
        )}
        with tempfile.TemporaryDirectory() as folder:
            audio = Path(folder) / "audio.wav"
            audio.touch()
            payload = {"project_folder": folder, "audio_path": str(audio), "prompt": "Original prompt",
                       "scene_number": 1, "scene_duration_seconds": 3.0, "source_duration_seconds": 3.0,
                       "two_pass_low_vram_h3": True, "two_pass_use_te_speed": True,
                       "pass2_chunking": "off", "ref_image_size": "match", "latent_upscale_scale": 2.0}
            with patch.object(workflows, "_require_model_choice"), \
                 patch.object(workflows, "_clean_lora_name", side_effect=lambda name: name), \
                 patch.object(workflows, "_trim_minimax_h3_audio_context", return_value={"audio_path": str(audio)}), \
                 patch.object(workflows, "_get_comfy_node_mappings", return_value=mappings), \
                 patch.object(workflows, "_fall_back_from_unavailable_rtx_vsr"):
                result = workflows._build_minimax_h3_2pass_api_prompt(payload)
                standard = workflows._build_minimax_h3_2pass_api_prompt({**payload, "two_pass_low_vram_h3": False})
            self.assertIsNone(standard["two_pass"]["low_vram_h3"])
            self.assertIn("189", standard["prompt"])
            self.assertIn("9211", standard["prompt"])
            self.assertNotIn("9600", standard["prompt"])
            graph = result["prompt"]
            self.assertTrue(result["save_latent_settings"]["enabled"])
            first = result["save_latent_settings"]["pass1_save_node_id"]
            self.assertIsNotNone(first)
            self.assertEqual(graph[result["two_pass"]["low_vram_h3"]["upscaler"]]["inputs"]["av_latent"], [first, 0])
            self.assertNotIn("device", graph["128"]["inputs"])
            conditioning_cleanup = result["two_pass"]["low_vram_h3"]["conditioning_cleanup"]
            self.assertEqual(graph[conditioning_cleanup]["inputs"]["anything"], ["136", 0])
            self.assertEqual(graph["126"]["inputs"]["conditioning"], [conditioning_cleanup, 0])
            self.assertEqual(graph["138"]["inputs"]["value"], "Original prompt")
            self.assertEqual(graph["136"]["inputs"]["ref_image_size"], "match")
            self.assertEqual(result["two_pass"]["low_vram_h3"]["shared_te_speed"], "208")
            self.assertNotIn("9211", graph)
            self.assertEqual(graph["207"]["inputs"]["model"], ["208", 0])
            self.assertEqual(graph["192"]["inputs"]["model"], ["207", 0])
            self.assertEqual(graph["193"]["inputs"]["model"], ["207", 0])
            for node in graph.values():
                for value in node.get("inputs", {}).values():
                    if isinstance(value, list) and len(value) == 2 and isinstance(value[0], str) and isinstance(value[1], int):
                        self.assertIn(value[0], graph)

    def test_real_adapter_preserves_masked_continuation_and_timing(self):
        torch = importlib.import_module("torch")
        manager = importlib.import_module(f"{ROOT.name}.minimax.latent_manager").SceneLatentManager
        workflows = self.workflows
        mappings = {name: object() for name in (
            "MiniMaxH3LearnedLatentUpscaleT8Advanced", "MiniMaxH3AVLatentSeparateT8",
            "MiniMaxH3ConditioningUpscale", "MiniMaxH3AddNoise", "MiniMaxH3ShiftSigmas",
            "LTXVConcatAVLatent", "DisableNoise", "VRAMCleanup",
        )}
        with tempfile.TemporaryDirectory() as folder:
            audio = Path(folder) / "audio.wav"
            audio.touch()
            manager.save_pass1_latent(folder, 1, {
                "video": torch.zeros(1, 24, 22, 18, 32), "audio": torch.zeros(1, 32, 2, 122),
            }, tail_padding_frames=1)
            manager.save_latent(folder, 1, {
                "video": torch.zeros(1, 24, 22, 36, 64), "audio": torch.zeros(1, 32, 2, 122),
            }, metadata={"tail_padding_frames": 1})
            payload = {
                "project_folder": folder, "audio_path": str(audio), "prompt": "Scene two",
                "scene_number": 2, "timeline_start_seconds": 3.02, "timeline_end_seconds": 4.5,
                "source_start_seconds": 3.02, "source_duration_seconds": 5.0,
                "continuity_mode": "latent_continuation_masked", "latent_context_frames": 39,
                "two_pass_low_vram_h3": True, "two_pass_use_te_speed": True,
                "pass2_chunking": "off", "ref_image_size": "match", "latent_upscale_scale": 2.0,
            }
            with patch.object(workflows, "_require_model_choice"), \
                 patch.object(workflows, "_clean_lora_name", side_effect=lambda name: name), \
                 patch.object(workflows, "_trim_minimax_h3_audio_context", return_value={"audio_path": str(audio)}), \
                 patch.object(workflows, "_get_comfy_node_mappings", return_value=mappings), \
                 patch.object(workflows, "_fall_back_from_unavailable_rtx_vsr"):
                result = workflows._build_minimax_h3_2pass_api_prompt(payload)
                standard = workflows._build_minimax_h3_2pass_api_prompt({**payload, "two_pass_low_vram_h3": False})
            self.assertEqual(result["timing"], standard["timing"])
            continuation = result["latent_continuation_settings"]
            second = continuation["second_pass_apply_node_id"]
            self.assertEqual(result["two_pass"]["low_vram_h3"]["masked_continuation_node_id"], second)
            graph = result["prompt"]
            joined = graph[second]["inputs"]["latent"]
            self.assertEqual(graph[joined[0]]["class_type"], "LTXVConcatAVLatent")
            self.assertEqual(graph["194"]["inputs"]["latent_image"], [second, 0])
            self.assertEqual(graph[second]["inputs"]["context_latent"], [continuation["load_node_id"], 0])
            self.assertFalse(graph[second]["inputs"]["include_audio"])
            self.assertEqual(graph["125"]["inputs"]["latent_image"], [continuation["apply_node_id"], 0])
            first = result["save_latent_settings"]["pass1_save_node_id"]
            self.assertEqual(graph[result["two_pass"]["low_vram_h3"]["upscaler"]]["inputs"]["av_latent"], [first, 0])
            self.assertNotIn("189", graph)
            for node in graph.values():
                for value in node.get("inputs", {}).values():
                    if isinstance(value, list) and len(value) == 2 and isinstance(value[0], str) and isinstance(value[1], int):
                        self.assertIn(value[0], graph)

    def test_unsupported_combination_is_explicit(self):
        with self.assertRaisesRegex(ValueError, "windows"):
            self.workflows._build_minimax_h3_2pass_api_prompt({"two_pass_low_vram_h3": True, "pass2_chunking": "auto"})

    def test_max_reference_size_is_rejected_explicitly(self):
        with self.assertRaisesRegex(ValueError, "Reference image size"):
            self.workflows._build_minimax_h3_2pass_api_prompt({
                "two_pass_low_vram_h3": True, "pass2_chunking": "off", "ref_image_size": "max",
            })

    def test_missing_dependencies_fail_clearly(self):
        with patch.object(self.workflows, "_get_comfy_node_mappings", return_value={}):
            with self.assertRaisesRegex(ValueError, "MiniMaxH3AddNoise"):
                self.workflows._build_minimax_h3_2pass_api_prompt({
                    "two_pass_low_vram_h3": True, "pass2_chunking": "off", "ref_image_size": "match",
                })


if __name__ == "__main__":
    unittest.main()
