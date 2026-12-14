"""Architecture §9 invariants: one failing fixture per invariant plus 100-run determinism."""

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


def valid_plan():
    snapshot = fx.make_source_snapshot(fx.basic_song(), duration_seconds=20.0)
    catalog = compiler.build_legal_catalog(snapshot, fx.settings())
    plan = compiler.compile_plan(
        snapshot,
        fx.settings(),
        None,
        fx.selection(fx.cut_ids_at_seconds(catalog, [3.2, 5.9, 8.7, 12.2])),
        catalog=catalog,
        plan_id="plan_1760000000000_ab12cd34",
    )
    return snapshot, catalog, plan


class InvariantPassTests(unittest.TestCase):
    def test_a_valid_plan_passes_every_check(self):
        _, _, plan = valid_plan()
        self.assertTrue(compiler.validate_compiled_plan(plan))

    def test_three_cue_scene_absorbed_gap_split_and_edge_plans_all_validate(self):
        snapshot, catalog, plan = valid_plan()
        compiler.validate_compiled_plan(plan)

        # 3 cues in one scene.
        grouped = compiler.compile_plan(
            snapshot, fx.settings(), None,
            fx.selection(fx.cut_ids_at_seconds(catalog, [8.7, 12.2])), catalog=catalog,
        )
        compiler.validate_compiled_plan(grouped)

        # Absorbed inter-cue gap in one scene.
        gap_cues = [
            fx.cue(1.0, 3.0, "one", [fx.word(1.0, 1.8, "one")]),
            fx.cue(3.4, 5.6, "two", [fx.word(3.4, 4.3, "two")]),
        ]
        gap_snapshot = fx.make_source_snapshot(gap_cues, duration_seconds=9.5)
        gap_plan = compiler.compile_plan(
            gap_snapshot, fx.settings(), None,
            {"cut_ids": []},
        )
        compiler.validate_compiled_plan(gap_plan)

        # Long-cue split.
        data = fx.long_split_cue()
        split_snapshot = fx.make_source_snapshot(data["cues"], duration_seconds=data["duration_seconds"])
        split_catalog = compiler.build_legal_catalog(split_snapshot, fx.settings())
        split_plan = compiler.compile_plan(
            split_snapshot, fx.settings(), None,
            fx.selection(fx.cut_ids_at_seconds(split_catalog, [8.25, 17.25])), catalog=split_catalog,
        )
        compiler.validate_compiled_plan(split_plan)

        # Lyric-free lead-in and lead-out.
        edge_plan = compiler.compile_plan(
            snapshot, fx.settings(), None,
            fx.selection(fx.cut_ids_at_seconds(catalog, [0.5, 3.2, 8.7, 12.2])), catalog=catalog,
        )
        compiler.validate_compiled_plan(edge_plan)

    def test_one_hundred_compilations_are_deeply_identical(self):
        snapshot, catalog, first = valid_plan()
        selection = fx.selection(fx.cut_ids_at_seconds(catalog, [3.2, 5.9, 8.7, 12.2]))
        for _ in range(99):
            again = compiler.compile_plan(
                snapshot, fx.settings(), None, selection,
                catalog=catalog, plan_id="plan_1760000000000_ab12cd34",
            )
            self.assertEqual(again, first)
            self.assertEqual(again["hashes"], first["hashes"])
            self.assertEqual(
                [scene["scene_id"] for scene in again["compiled"]["scenes"]],
                [scene["scene_id"] for scene in first["compiled"]["scenes"]],
            )


class InvariantFailureTests(unittest.TestCase):
    def setUp(self):
        self.snapshot, self.catalog, self.plan = valid_plan()

    def tampered(self):
        return copy.deepcopy(self.plan)

    def assert_code(self, plan, code):
        with self.assertRaises(contracts.ScenePlanError) as caught:
            compiler.validate_compiled_plan(plan)
        self.assertEqual(caught.exception.code, code)
        return caught.exception

    def test_1_source_freshness_is_checked_against_the_expected_hash(self):
        with self.assertRaises(contracts.ScenePlanError) as caught:
            compiler.validate_compiled_plan(self.plan, expected_source_snapshot_hash="0" * 64)
        self.assertEqual(caught.exception.code, "SOURCE_CHANGED")

    def test_2_contiguity_rejects_a_shifted_scene_boundary(self):
        plan = self.tampered()
        plan["compiled"]["scenes"][1]["start_us"] += 1
        self.assert_code(plan, "COMPILE_INVALID")

    def test_2_contiguity_rejects_a_zero_duration_scene(self):
        plan = self.tampered()
        plan["compiled"]["scenes"][1]["end_us"] = plan["compiled"]["scenes"][1]["start_us"]
        plan["compiled"]["scenes"][1]["duration_us"] = 0
        self.assert_code(plan, "COMPILE_INVALID")

    def test_10_compilation_is_preview_only(self):
        plan = valid_plan()[2]
        self.assertEqual(plan["status"], "fresh")
        self.assertIsNone(plan["applied_at_ms"])
        self.assertIsNone(plan["applied_session_revision"])

    def test_3_ordered_legal_cuts_reject_a_reordered_boundary_list(self):
        plan = self.tampered()
        plan["compiled"]["boundaries"][0], plan["compiled"]["boundaries"][1] = (
            plan["compiled"]["boundaries"][1],
            plan["compiled"]["boundaries"][0],
        )
        self.assert_code(plan, "COMPILE_INVALID")

    def test_4_exact_accountability_rejects_a_dropped_word(self):
        plan = self.tampered()
        plan["compiled"]["scenes"][0]["source_fragments"][0]["source_word_ids"].pop()
        self.assert_code(plan, "COMPILE_INVALID")

    def test_scene_word_containment_rejects_a_word_outside_its_scene(self):
        plan = self.tampered()
        plan["source_snapshot"]["cues"][0]["words"][0]["start_us"] = -1_000_000
        self.assert_code(plan, "COMPILE_INVALID")

    def test_scene_validation_rejects_a_sub_millisecond_scene(self):
        plan = self.tampered()
        first = plan["compiled"]["scenes"][0]
        second = plan["compiled"]["scenes"][1]
        first["end_us"] = 500
        first["duration_us"] = 500
        second["start_us"] = 500
        second["duration_us"] = int(second["end_us"]) - 500
        self.assert_code(plan, "SCENE_TOO_SHORT")

    def test_5_no_unintended_edits_reject_changed_fragment_text(self):
        plan = self.tampered()
        plan["compiled"]["scenes"][0]["source_fragments"][0]["text"] = "rewritten lyric"
        self.assert_code(plan, "COMPILE_INVALID")

    def test_5_no_unintended_edits_reject_a_duplicate_word(self):
        plan = self.tampered()
        first = plan["compiled"]["scenes"][0]["source_fragments"][0]
        duplicate = copy.deepcopy(first)
        duplicate["fragment_id"] = "f_c0001_copy"
        plan["compiled"]["scenes"][1]["source_fragments"].append(duplicate)
        self.assert_code(plan, "COMPILE_INVALID")

    def test_6_instrumental_scene_must_carry_the_canonical_marker(self):
        plan = self.tampered()
        plan["compiled"]["scenes"][1]["source_fragments"] = []
        plan["compiled"]["scenes"][1]["lyric_cue_map"] = []
        plan["compiled"]["scenes"][1]["lyric_text"] = ""
        self.assert_code(plan, "COMPILE_INVALID")

    def test_7_relative_mapping_is_recomputed(self):
        plan = self.tampered()
        plan["compiled"]["scenes"][0]["lyric_cue_map"][0]["start_us"] += 1
        self.assert_code(plan, "COMPILE_INVALID")

    def test_9_duration_notices_are_honest(self):
        cue = fx.cue(0.0, 9.5, "nine", [fx.word(0.1, 9.4, "nine")])
        snapshot = fx.make_source_snapshot([cue], duration_seconds=9.5)
        plan = compiler.compile_plan(
            snapshot, fx.settings(), None,
            {"cut_ids": []},
        )
        plan = copy.deepcopy(plan)
        plan["compiled"]["scenes"][0]["notices"] = []
        self.assert_code(plan, "COMPILE_INVALID")

    def test_9_hard_maximum_is_enforced(self):
        plan = self.tampered()
        plan["planning_input"]["settings"]["hard_max_us"] = 1
        self.assert_code(plan, "HARD_MAX_EXCEEDED")

    def test_a_boundary_inside_a_word_is_rejected_even_if_the_catalog_was_altered(self):
        catalog = copy.deepcopy(self.catalog)
        fake = {
            "cut_id": "cut_000001500000",
            "time_us": 1_500_000,
            "kinds": ["gap"],
            "terminal": False,
            "provenance": {
                "cue_ids": [],
                "edges": [],
                "gap_id": "fake",
                "before_word_id": None,
                "after_word_id": None,
                "beat_indexes": [],
            },
        }
        catalog["cuts"].append(fake)
        catalog["cuts"].sort(key=lambda cut: cut["time_us"])
        cut_ids = ["cut_000001500000"] + fx.cut_ids_at_seconds(catalog, [3.2, 5.9, 8.7, 12.2])
        with self.assertRaises(contracts.ScenePlanError) as caught:
            compiler.compile_plan(
                self.snapshot, fx.settings(), None, fx.selection(cut_ids), catalog=catalog,
            )
        self.assertEqual(caught.exception.code, "COMPILE_INVALID")
        self.assertIn("recorded word", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
