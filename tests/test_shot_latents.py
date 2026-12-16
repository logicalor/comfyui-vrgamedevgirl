import importlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT.parent) not in sys.path:
    sys.path.insert(0, str(ROOT.parent))
shots = importlib.import_module(f"{ROOT.name}.minimax.shot_latents")
manager = shots.SceneLatentManager


class ShotLatents(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.plan = self.root / "shot_takes" / "1-2-3-4"
        self.plan.mkdir(parents=True)

    def take(self, number, passes=2):
        folder = self.plan / "takes" / f"1-2-3-{number}"
        video = folder / "rendered_scene_videos" / "video_0005.mp4"
        video.parent.mkdir(parents=True)
        video.write_bytes(bytes([number]))
        tensor = torch.full((1, 4, 17, 4, 4), float(number))
        if passes == 2:
            manager.save_pass1_latent(str(folder), 5, tensor, 10)
        manager.save_latent(str(folder), 5, tensor + 10, metadata={"tail_padding_frames": 10})
        shots.record_take(video, 5, passes == 2)
        return video

    def test_assemblies_keep_their_own_final_take_after_reselection_and_move(self):
        old = self.take(1)
        new = self.take(2)
        a, b = self.plan / "shot_assembly.mp4", self.plan / "shot_assembly_2.mp4"
        a.write_bytes(b"first")
        b.write_bytes(b"second")
        self.assertTrue(shots.bind_assembly(a, old))
        self.assertTrue(shots.bind_assembly(b, new))
        for assembly, expected in [(b, 2), (a, 1)]:
            folder, slot = shots.resolve_assembly(self.root, assembly)
            self.assertEqual(slot, 5)
            self.assertEqual(manager.load_latent(folder, slot)["video"].mean().item(), 10 + expected)
            self.assertEqual(manager.load_latent(folder, slot, pass1=True)["video"].mean().item(), expected)
            self.assertFalse((Path(folder) / "latents/scene_005.takes").exists())
        self.assertFalse((self.root / "latents").exists())
        moved = self.root / "copy"
        moved.mkdir()
        (self.root / "shot_takes").rename(moved / "shot_takes")
        self.assertEqual(shots.resolve_assembly(moved, moved / a.relative_to(self.root))[1], 5)

    def test_no_fallback_to_wrong_or_missing_take(self):
        a = self.plan / "shot_assembly.mp4"
        a.write_bytes(b"assembly")
        self.assertFalse(shots.bind_assembly(a, self.plan / "legacy.mp4"))
        with self.assertRaisesRegex(ValueError, "last shot"):
            shots.resolve_assembly(self.root, a)
        take = self.take(1)
        self.assertTrue(shots.bind_assembly(a, take))
        a.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            shots.resolve_assembly(self.root, a)
        a.write_bytes(b"assembly")
        Path(manager.get_pass1_path(str(take.parent.parent), 5)).unlink()
        with self.assertRaises(ValueError):
            shots.resolve_assembly(self.root, a)
        self.assertFalse(shots.bind_assembly(a, take))

    def test_single_pass_and_changed_take(self):
        take = self.take(3, 1)
        a = self.plan / "shot_assembly.mp4"
        a.write_bytes(b"assembly")
        self.assertTrue(shots.bind_assembly(a, take))
        folder, slot = shots.resolve_assembly(self.root, a)
        self.assertFalse(manager.pass1_latent_matches(folder, slot))
        take.write_bytes(b"replaced")
        self.assertFalse(shots.bind_assembly(a, take))

    def test_shot_source_is_bound_to_the_plan_and_selected_take_for_full_and_seed_runs(self):
        first, second = self.take(1), self.take(2)
        target = self.plan / "takes" / "1-2-3-3"
        target.mkdir()
        for folder in (self.plan, target):
            for take in (first, second):
                payload = {"shot_predecessor_path": str(take), "scene_number": 6}
                self.assertEqual(shots.resolve_shot_source(folder, payload), (str(take.parent.parent), 5))
        for wrong in [self.plan.parent / "9-9-9-9", self.root, second.parent.parent]:
            with self.assertRaisesRegex(ValueError, "previous shot"):
                shots.resolve_shot_source(wrong, payload)
        second.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "previous shot"):
            shots.resolve_shot_source(target, payload)

    @unittest.skipUnless((ROOT.parents[1] / "folder_paths.py").exists(), "ComfyUI graph dependencies required")
    def test_mixed_pack_masked_shot_and_seed_draft(self):
        with mock.patch.object(sys, "path", [str(ROOT.parents[1]), *sys.path]):
            patches = importlib.import_module(f"{ROOT.name}.runner.minimax_patches")
            runner = importlib.import_module(f"{ROOT.name}.runner.minimax_refmod")
            drafts = importlib.import_module(f"{ROOT.name}.runner.minimax_drafts")
        take = self.take(1)
        location = self.root / "corridor.png"
        location.touch()
        pack = {"name": "packs/character/Hero", "parts": [
            {"id": "face", "kind": "image", "members": [0, 1, 2, 3], "tokens": 1024}]}
        payload = {"project_folder": str(self.plan), "scene_number": 6, "shot_predecessor_path": str(take),
                   "continuity_mode": "latent_continuation_masked", "pipeline": "refmod",
                   "timeline_start_seconds": 10, "timeline_end_seconds": 12, "refmod_references": [
                       {"name": pack["name"], "pack": True, "parts": ["face"]},
                       {"image_path": str(location), "name": "hall", "label": "<Picture 5>"}]}
        for two_pass in (False, True):
            suffix = "_latent_upscale_2pass" if two_pass else ""
            graph = json.loads((ROOT / "Workflows/UsedForUIDoNotTouch" /
                                f"minimax_audio_driven_builder{suffix}_api.json").read_text())
            patches._patch_minimax_h3_latent_continuation(graph, payload)
            with mock.patch.object(runner, "find_pack", return_value=pack):
                summary = runner.apply_refmod_pipeline(graph, payload)
            self.assertEqual(summary["labels"], [f"<Picture {i}>" for i in range(1, 6)] + ["<Audio 1>"])
            def count(kind):
                return sum(n["class_type"] == kind for n in graph.values())
            self.assertEqual(count("VRGDG_MiniMaxH3ApplyMaskedContinuation"), 2 if two_pass else 1)
            loader = next(n["inputs"] for n in graph.values() if n["class_type"] == "VRGDG_RefPackSceneLoader")
            self.assertEqual(loader["vae"], graph["136"]["inputs"]["vae"])
            self.assertEqual(json.loads(loader["references"])[1]["image_path"], str(location))
            if two_pass:
                graph = drafts._build_minimax_draft({"prompt": graph, "two_pass": {},
                    "timing": {"h3_frame_count": 48}, "post_render_trim": {"duration": 2}}, payload)["prompt"]
                self.assertEqual(count("VRGDG_MiniMaxH3ApplyMaskedContinuation"), 1)
                self.assertEqual(count("MiniMaxH3RefModTextEncode"), 1)
                self.assertEqual(count("VRGDG_RefPackSceneLoader"), 1)
                self.assertIn("draft_save", graph)
