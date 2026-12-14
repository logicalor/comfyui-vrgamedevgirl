"""Strict LLM selection validation: cut IDs only, no narrative fields, no repair."""

import copy
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
TESTS = ROOT / "tests"
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))

import scene_plan_fixtures as fx  # noqa: E402
from builder import scene_plan_compiler as compiler  # noqa: E402
from builder import scene_plan_snapshot as contracts  # noqa: E402


class SelectionValidationTests(unittest.TestCase):
    def setUp(self):
        self.snapshot = fx.make_source_snapshot(fx.basic_song(), duration_seconds=20.0)
        self.catalog = compiler.build_legal_catalog(self.snapshot, fx.settings())
        self.cut_a = fx.cut_id_at_seconds(self.catalog, 3.2)
        self.cut_b = fx.cut_id_at_seconds(self.catalog, 8.7)

    def assert_invalid(self, selection):
        with self.assertRaises(contracts.ScenePlanError) as caught:
            compiler.validate_selection(selection, self.catalog)
        self.assertEqual(caught.exception.code, "LLM_INVALID")
        return caught.exception

    def test_a_valid_selection_is_returned_as_a_clean_cut_id_copy(self):
        selection = {"cut_ids": [self.cut_a, self.cut_b]}
        before = copy.deepcopy(selection)
        clean = compiler.validate_selection(selection, self.catalog)
        self.assertEqual(clean, selection)
        self.assertIsNot(clean["cut_ids"], selection["cut_ids"])
        self.assertEqual(selection, before)

    def test_an_empty_cut_list_is_valid(self):
        selection = {"cut_ids": []}
        self.assertEqual(compiler.validate_selection(selection, self.catalog), selection)

    def test_unknown_and_terminal_cut_ids_are_rejected(self):
        error = self.assert_invalid({"cut_ids": ["cut_999999999999"]})
        self.assertEqual(error.details["cut_id"], "cut_999999999999")
        error = self.assert_invalid({"cut_ids": ["cut_start"]})
        self.assertEqual(error.details["cut_id"], "cut_start")
        error = self.assert_invalid({"cut_ids": ["cut_end"]})
        self.assertEqual(error.details["cut_id"], "cut_end")

    def test_duplicate_and_unordered_ids_are_rejected_not_repaired(self):
        self.assert_invalid({"cut_ids": [self.cut_a, self.cut_a]})
        error = self.assert_invalid({"cut_ids": [self.cut_b, self.cut_a]})
        self.assertEqual(error.details["index"], 1)

    def test_non_string_and_empty_cut_ids_are_rejected(self):
        self.assert_invalid({"cut_ids": [123]})
        self.assert_invalid({"cut_ids": [""]})
        self.assert_invalid({"cut_ids": [True]})

    def test_scenes_intent_rationale_and_substitute_narrative_fields_are_rejected(self):
        for payload in (
            {"cut_ids": [], "scenes": []},
            {"cut_ids": [], "intent": "open"},
            {"cut_ids": [], "rationale": "because"},
            {"cut_ids": [], "narrative": "story"},
            {"cut_ids": [], "purpose": "meaning"},
        ):
            error = self.assert_invalid(payload)
            self.assertIn("Story Builder", str(error))

    def test_timestamp_like_keys_are_rejected_anywhere(self):
        for key in ("start", "end", "time", "timestamp", "seconds", "duration"):
            error = self.assert_invalid({"cut_ids": [], key: 1})
            self.assertEqual(error.details["field"], key)
            error = self.assert_invalid({"cut_ids": [], "scenes": [{key: 1}]})
            self.assertEqual(error.details["field"], key)

    def test_malformed_containers_are_rejected(self):
        self.assert_invalid(None)
        self.assert_invalid([])
        self.assert_invalid({"cut_ids": "nope"})
        self.assert_invalid({"cut_ids": {}})

    def test_validation_never_sorts_or_deduplicates(self):
        selection = {"cut_ids": [self.cut_b, self.cut_a]}
        before = copy.deepcopy(selection)
        with self.assertRaises(contracts.ScenePlanError):
            compiler.validate_selection(selection, self.catalog)
        self.assertEqual(selection, before)


if __name__ == "__main__":
    unittest.main()
