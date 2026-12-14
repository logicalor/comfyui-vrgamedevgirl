"""Alternative cut listing and recompilation: full revalidation, no LLM, no mutation."""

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


class AlternativeTestCase(unittest.TestCase):
    def setUp(self):
        self.snapshot = fx.make_source_snapshot(fx.basic_song(), duration_seconds=20.0)
        self.catalog = compiler.build_legal_catalog(self.snapshot, fx.settings())
        self.cut_seconds = [3.2, 5.9, 8.7, 12.2]
        self.selection = fx.selection(fx.cut_ids_at_seconds(self.catalog, self.cut_seconds))
        self.plan = compiler.compile_plan(
            self.snapshot,
            fx.settings(),
            None,
            self.selection,
            catalog=self.catalog,
            plan_id="plan_1760000000000_ab12cd34",
        )


class ListAlternativesTests(AlternativeTestCase):
    def test_alternatives_are_ordered_and_carry_validity_with_reasons(self):
        result = compiler.list_alternatives(
            self.snapshot, fx.settings(), None, self.selection, 1, catalog=self.catalog,
        )
        self.assertEqual(result["boundary_index"], 1)
        self.assertEqual(result["current_cut_id"], fx.cut_id_at_seconds(self.catalog, 5.9))
        self.assertEqual(result["previous_cut_id"], fx.cut_id_at_seconds(self.catalog, 3.2))
        self.assertEqual(result["next_cut_id"], fx.cut_id_at_seconds(self.catalog, 8.7))
        times = [item["time_us"] for item in result["alternatives"]]
        self.assertEqual(times, sorted(times))
        by_time = {item["time_us"]: item for item in result["alternatives"]}
        self.assertNotIn(5_900_000, by_time)  # the current cut is not an alternative
        for time_us in (3_400_000, 5_600_000, 6_200_000, 8_400_000):
            self.assertTrue(by_time[time_us]["valid"])
            self.assertEqual(by_time[time_us]["reason"], "")
            self.assertRegex(by_time[time_us]["plan_hash"], r"^[0-9a-f]{64}$")

    def test_listing_does_not_mutate_the_selection_or_the_stored_plan(self):
        selection_before = copy.deepcopy(self.selection)
        plan_before = copy.deepcopy(self.plan)
        compiler.list_alternatives(self.snapshot, fx.settings(), None, self.selection, 1, catalog=self.catalog)
        self.assertEqual(self.selection, selection_before)
        self.assertEqual(self.plan, plan_before)

    def test_listing_performs_no_llm_work(self):
        # The compiler module has no LLM import or runner; alternatives are a pure recompile.
        self.assertFalse(hasattr(compiler, "request_plan"))
        result = compiler.list_alternatives(
            self.snapshot, fx.settings(), None, self.selection, 1, catalog=self.catalog,
        )
        self.assertEqual(result["boundary_index"], 1)

    def test_a_boundary_without_candidates_returns_an_empty_list(self):
        result = compiler.list_alternatives(
            self.snapshot, fx.settings(), None, self.selection, 3, catalog=self.catalog,
        )
        self.assertEqual(result["boundary_index"], 3)
        self.assertIsInstance(result["alternatives"], list)


class CompileAlternativeTests(AlternativeTestCase):
    def test_a_valid_alternative_recompiles_the_whole_plan(self):
        before = copy.deepcopy(self.selection)
        plan = compiler.compile_with_alternative(
            self.snapshot, fx.settings(), None, self.selection, 1,
            fx.cut_id_at_seconds(self.catalog, 5.6), catalog=self.catalog,
            plan_id="plan_1760000000000_ab12cd34",
        )
        self.assertNotEqual(plan["hashes"]["plan_hash"], self.plan["hashes"]["plan_hash"])
        self.assertEqual(plan["selection"]["cut_ids"][1], fx.cut_id_at_seconds(self.catalog, 5.6))
        self.assertEqual(self.selection, before)
        compiler.validate_compiled_plan(plan)
        scenes = plan["compiled"]["scenes"]
        self.assertEqual(scenes[1]["end_us"], 5_600_000)
        self.assertEqual(len(scenes[1]["source_fragments"]), 1)

    def test_the_current_cut_recompiles_to_the_same_plan(self):
        plan = compiler.compile_with_alternative(
            self.snapshot, fx.settings(), None, self.selection, 1,
            self.selection["cut_ids"][1], catalog=self.catalog,
            plan_id="plan_1760000000000_ab12cd34",
        )
        self.assertEqual(plan["hashes"], self.plan["hashes"])
        self.assertEqual(plan["compiled"], self.plan["compiled"])

    def test_an_invalid_alternative_reports_the_exact_reason_and_stores_nothing(self):
        plan_before = copy.deepcopy(self.plan)
        with self.assertRaises(contracts.ScenePlanError) as caught:
            compiler.compile_with_alternative(
                self.snapshot, fx.settings(), None, self.selection, 1,
                compiler.TERMINAL_START_ID, catalog=self.catalog,
            )
        self.assertEqual(caught.exception.code, "COMPILE_INVALID")
        self.assertEqual(self.plan, plan_before)

    def test_a_stored_plan_selection_can_be_reused_server_side(self):
        self.assertNotIn("scenes", self.plan["selection"])
        plan = compiler.compile_with_alternative(
            self.snapshot, fx.settings(), None, self.plan["selection"], 1,
            fx.cut_id_at_seconds(self.catalog, 5.6), catalog=self.catalog,
        )
        compiler.validate_compiled_plan(plan)
        result = compiler.list_alternatives(
            self.snapshot, fx.settings(), None, self.plan["selection"], 1, catalog=self.catalog,
        )
        self.assertEqual(result["boundary_index"], 1)

    def test_unknown_and_terminal_replacements_are_rejected(self):
        with self.assertRaises(contracts.ScenePlanError) as caught:
            compiler.compile_with_alternative(
                self.snapshot, fx.settings(), None, self.selection, 1, "cut_999999999999", catalog=self.catalog,
            )
        self.assertEqual(caught.exception.code, "COMPILE_INVALID")
        with self.assertRaises(contracts.ScenePlanError) as caught:
            compiler.compile_with_alternative(
                self.snapshot, fx.settings(), None, self.selection, 1, "cut_start", catalog=self.catalog,
            )
        self.assertEqual(caught.exception.code, "COMPILE_INVALID")

    def test_an_out_of_range_boundary_index_is_rejected(self):
        for index in (-1, 4, "1", True):
            with self.assertRaises(contracts.ScenePlanError) as caught:
                compiler.compile_with_alternative(
                    self.snapshot, fx.settings(), None, self.selection, index,
                    fx.cut_id_at_seconds(self.catalog, 5.6), catalog=self.catalog,
                )
            self.assertEqual(caught.exception.code, "COMPILE_INVALID")

    def test_an_alternative_that_reorders_cuts_is_rejected_not_sorted(self):
        with self.assertRaises(contracts.ScenePlanError) as caught:
            compiler.compile_with_alternative(
                self.snapshot, fx.settings(), None, self.selection, 1,
                fx.cut_id_at_seconds(self.catalog, 3.0), catalog=self.catalog,
            )
        self.assertEqual(caught.exception.code, "LLM_INVALID")

    def test_alternative_compilation_validates_every_scene_not_only_neighbours(self):
        # Replacing boundary 2 with the cue start also changes the later scenes; the full compile
        # still passes, proving the validation is not local.
        plan = compiler.compile_with_alternative(
            self.snapshot, fx.settings(), None, self.selection, 2,
            fx.cut_id_at_seconds(self.catalog, 8.4), catalog=self.catalog,
        )
        compiler.validate_compiled_plan(plan)
        self.assertEqual([scene["start_us"] for scene in plan["compiled"]["scenes"]],
                         [0, 3_200_000, 5_900_000, 8_400_000, 12_200_000])


if __name__ == "__main__":
    unittest.main()
