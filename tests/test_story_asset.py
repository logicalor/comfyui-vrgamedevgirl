import importlib
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))
module = importlib.import_module(f"{ROOT.name}.storyboard.story_asset")


class AssetPlanTest(unittest.TestCase):
    def plan(self, asset, transform=lambda value: None):
        def answer(payload, instruction, **kwargs):
            self.instruction = instruction
            def make(schema):
                return {k: k if v["type"] == "string" else make(v) for k, v in schema["properties"].items()}
            value = make(kwargs["json_schema"])
            transform(value)
            return json.dumps(value), {}
        with patch.object(module, "_run", side_effect=answer):
            return module.plan_story_asset({"asset": asset})

    def test_spatial(self):
        asset = {"kind":"location", "name":"Hall", "description":"Pine panels"}
        result = self.plan(asset)
        self.assertIn("Pine panels", self.instruction)
        self.assertEqual(set(result["views"]), {"establishing", "reverse", "side", "detail"})
        self.assertIn("south", result["plan"]["details"])
        result["plan"]["details"]["south"] = "Emerald exit doors"
        second = self.plan(dict(asset, views_only=True, plan=result["plan"]))
        self.assertEqual(result["plan"], second["plan"])
        self.assertIn("Emerald exit doors", self.instruction)

    def test_cast(self):
        asset = {"kind":"character", "name":"River"}
        self.assertEqual(set(self.plan(asset)["views"]), {"portrait", "angle", "full", "rear", "profile"})
        self.assertIn("right", self.plan(dict(asset, legacy_right=True))["views"])

    def test_incomplete(self):
        asset = {"kind":"location", "name":"Kitchen"}
        with self.assertRaises(ValueError):
            self.plan(asset, lambda data: data["views"].pop("side"))
        with self.assertRaises(ValueError):
            self.plan(asset, lambda data: data["views"].update(reverse=data["views"]["side"]))
        with self.assertRaises(ValueError):
            self.plan(dict(asset, views_only=True))
