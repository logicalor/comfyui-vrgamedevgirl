"""Builder cleanup reports an execution-worker request, not completed cleanup."""

import importlib
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))
media = types.ModuleType(f"{ROOT.name}.builder.media")
media._pil_image_to_data_url = lambda *_args, **_kwargs: ""
with patch.dict(sys.modules, {media.__name__: media}):
    runner = importlib.import_module(f"{ROOT.name}.llm.builder_runner")


class WorkerCleanupTests(unittest.TestCase):
    def invoke(self, response):
        request = Mock(return_value=response)
        module = types.ModuleType(f"{ROOT.name}.core.system_routes")
        module._request_memory_cleanup = request
        with patch.dict(sys.modules, {module.__name__: module}):
            result = runner._clear_builder_memory_direct()
        request.assert_called_once_with()
        return result

    def test_success_describes_a_request_not_completed_cleanup(self):
        result = self.invoke({"ok": True, "cleanup_id": 42, "gguf_models_unloaded": 2})
        self.assertEqual(result["status"], "requested")
        self.assertEqual(result["cleanup_id"], 42)
        self.assertEqual(result["gguf_models_unloaded"], 2)
        self.assertFalse(result["cuda_cache_cleared"])
        self.assertIn("requested", result["message"])

    def test_failed_request_raises(self):
        with self.assertRaisesRegex(RuntimeError, "queue unavailable"):
            self.invoke({"ok": False, "error": "queue unavailable"})


if __name__ == "__main__":
    unittest.main()
