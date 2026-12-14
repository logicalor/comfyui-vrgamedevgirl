"""The refresh route exposes only validated, approval-bound timing."""

import os
import unittest

from test_scene_plan_store import PlannerSourceTestCase
from builder.approved_timing_state import get_approved_timing_state


class ApprovedTimingStateTests(PlannerSourceTestCase):
    def test_valid_snapshot_is_opt_in_and_hash_is_stable(self):
        small = get_approved_timing_state({"project_folder": self.project})
        full = get_approved_timing_state({"project_folder": self.project, "include_source": True})
        self.assertTrue(full["snapshot_ready"])
        self.assertNotIn("source", small)
        self.assertEqual(small["source_snapshot_hash"], full["source_snapshot_hash"])
        self.assertEqual(len(full["source"]["cues"]), 2)

    def test_stale_approval_does_not_return_source(self):
        manifest = self.manifest()
        manifest["approval"]["stale"] = True
        self.save_manifest(manifest)
        result = get_approved_timing_state({"project_folder": self.project, "include_source": True})
        self.assertFalse(result["snapshot_ready"])
        self.assertEqual(result["blocking_reason"]["code"], "APPROVAL_STALE")
        self.assertNotIn("source", result)

    def test_no_approval_is_reported_for_fallback(self):
        empty = os.path.join(self._tmp.name, "empty")
        os.makedirs(os.path.join(empty, "project_audio"))
        result = get_approved_timing_state({"project_folder": empty})
        self.assertFalse(result["snapshot_ready"])
        self.assertEqual(result["blocking_reason"]["code"], "NO_APPROVAL")
        self.assertFalse(result["approval"]["exists"])


if __name__ == "__main__":
    unittest.main()
