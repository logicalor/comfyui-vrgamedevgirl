"""Legal-cut catalog: terminal cuts, cue edges, gap anchors, oversized word gaps and beats."""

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


def times(catalog):
    return [cut["time_us"] for cut in catalog["cuts"]]


def cuts_at(catalog, time_us):
    return [cut for cut in catalog["cuts"] if cut["time_us"] == time_us]


class SettingsTests(unittest.TestCase):
    def test_seconds_nested_and_canonical_microsecond_settings_normalize(self):
        seconds = compiler.normalize_scene_settings({"minSeconds": 1.5, "targetSeconds": 7.25, "varianceSeconds": 0.75})
        self.assertEqual(seconds, {"min_us": 1_500_000, "target_us": 7_250_000, "variance_us": 750_000, "hard_max_us": 8_000_000})
        nested = compiler.normalize_scene_settings({"sceneLengthSettings": {"minSeconds": 2, "targetSeconds": 9, "varianceSeconds": 1}})
        self.assertEqual(nested["hard_max_us"], 10_000_000)
        canonical = compiler.normalize_scene_settings({"min_us": 1_000_000, "target_us": 8_000_000, "variance_us": 2_000_000})
        self.assertEqual(canonical["hard_max_us"], 10_000_000)
        defaults = compiler.normalize_scene_settings(None)
        self.assertEqual((defaults["min_us"], defaults["target_us"], defaults["hard_max_us"]), (1_000_000, 8_000_000, 10_000_000))

    def test_a_supplied_hard_max_that_disagrees_is_rejected(self):
        with self.assertRaises(contracts.ScenePlanError) as caught:
            compiler.normalize_scene_settings({"target_us": 8_000_000, "variance_us": 2_000_000, "hard_max_us": 9_000_000})
        self.assertEqual(caught.exception.code, "COMPILE_INVALID")


class CatalogShapeTests(unittest.TestCase):
    def test_terminal_cuts_are_fixed_and_internal_ids_are_time_derived(self):
        snapshot = fx.make_source_snapshot(fx.basic_song(), duration_seconds=20.0)
        catalog = compiler.build_legal_catalog(snapshot, fx.settings())
        self.assertEqual([cut["cut_id"] for cut in catalog["terminal_cuts"]], ["cut_start", "cut_end"])
        self.assertEqual([cut["time_us"] for cut in catalog["terminal_cuts"]], [0, 20_000_000])
        self.assertTrue(all(cut["terminal"] for cut in catalog["terminal_cuts"]))
        self.assertEqual(times(catalog), sorted(times(catalog)))
        for cut in catalog["cuts"]:
            self.assertFalse(cut["terminal"])
            self.assertEqual(cut["cut_id"], f"cut_{cut['time_us']:012d}")
            self.assertGreater(cut["time_us"], 0)
            self.assertLess(cut["time_us"], catalog["duration_us"])

    def test_cue_edges_and_five_gap_anchors(self):
        cues = [
            fx.cue(0.5, 2.0, "one", [fx.word(0.5, 1.9, "one")]),
            fx.cue(11.0, 13.0, "two", [fx.word(11.0, 12.9, "two")]),
        ]
        snapshot = fx.make_source_snapshot(cues, duration_seconds=20.0)
        catalog = compiler.build_legal_catalog(snapshot, fx.settings(1.0, 3.0, 2.0))
        available = set(times(catalog))
        for seconds in (0.5, 2.0, 11.0, 13.0):
            self.assertIn(contracts.seconds_to_us(seconds), available)
        # Gap 2.0 -> 11.0 with min 1, target 3: 3, 5, 6.5, 8, 10.
        for seconds in (3.0, 5.0, 6.5, 8.0, 10.0):
            self.assertIn(contracts.seconds_to_us(seconds), available)
        self.assertTrue(all("gap" in cut["kinds"] for cut in cuts_at(catalog, 6_500_000)))

    def test_cue_edge_strictly_inside_a_recorded_word_is_omitted(self):
        cues = [
            fx.cue(0.5, 2.0, "one", [fx.word(1.5, 2.4, "one")]),
            fx.cue(2.0, 3.0, "two", [fx.word(2.0, 2.9, "two")]),
        ]
        snapshot = fx.make_source_snapshot(cues, duration_seconds=4.0)
        catalog = compiler.build_legal_catalog(snapshot, fx.settings())
        self.assertNotIn(2_000_000, times(catalog))

    def test_any_positive_source_cue_overlap_is_rejected(self):
        snapshot = fx.make_source_snapshot(fx.basic_song(), duration_seconds=20.0)
        broken = copy.deepcopy(snapshot)
        broken["cues"][1]["start_us"] = broken["cues"][0]["end_us"] - 1
        with self.assertRaises(contracts.ScenePlanError) as caught:
            compiler.build_legal_catalog(broken, fx.settings())
        self.assertEqual(caught.exception.code, "CUE_OVERLAP")
        self.assertEqual(caught.exception.details["overlap_us"], 1)

    def test_catalog_is_deterministic_and_ids_are_stable_across_the_beat_toggle(self):
        snapshot = fx.make_source_snapshot(fx.basic_song(), duration_seconds=20.0)
        plain = compiler.build_legal_catalog(snapshot, fx.settings())
        again = compiler.build_legal_catalog(snapshot, fx.settings())
        self.assertEqual(plain, again)
        self.assertEqual(plain["catalog_hash"], again["catalog_hash"])
        with_beats = compiler.build_legal_catalog(snapshot, fx.settings(), [3_200_000, 12_000_000])
        plain_ids = {cut["cut_id"] for cut in plain["cuts"]}
        beat_ids = {cut["cut_id"] for cut in with_beats["cuts"]}
        self.assertTrue(plain_ids.issubset(beat_ids))
        for cut in with_beats["cuts"]:
            self.assertEqual(cut["cut_id"], f"cut_{cut['time_us']:012d}")


class OversizedCueTests(unittest.TestCase):
    def test_word_gap_cuts_exist_only_for_oversized_complete_cues(self):
        long_cues = fx.long_split_cue()["cues"]
        long_snapshot = fx.make_source_snapshot(long_cues, duration_seconds=26.0)
        long_catalog = compiler.build_legal_catalog(long_snapshot, fx.settings())
        word_gap_cuts = [cut for cut in long_catalog["cuts"] if "word_gap" in cut["kinds"]]
        self.assertEqual(len(word_gap_cuts), 9)
        self.assertTrue(all(cut["provenance"]["before_word_id"] for cut in word_gap_cuts))
        self.assertTrue(all(cut["provenance"]["after_word_id"] for cut in word_gap_cuts))

        short_snapshot = fx.make_source_snapshot(fx.basic_song(), duration_seconds=20.0)
        short_catalog = compiler.build_legal_catalog(short_snapshot, fx.settings())
        self.assertFalse(any("word_gap" in cut["kinds"] for cut in short_catalog["cuts"]))

    def test_full_word_gap_interval_allows_a_cut_at_the_hard_max_reach(self):
        words = [fx.word(0.0, 9.0, "early"), fx.word(12.0, 19.5, "late")]
        cues = [fx.cue(0.0, 19.5, "early late", words)]
        snapshot = fx.make_source_snapshot(cues, duration_seconds=20.0)
        catalog = compiler.build_legal_catalog(snapshot, fx.settings())
        cut_id = fx.cut_id_at_seconds(catalog, 10.0)
        self.assertTrue(cut_id)
        cut = next(item for item in catalog["cuts"] if item["cut_id"] == cut_id)
        self.assertIn("word_gap", cut["kinds"])
        plan = compiler.compile_plan(
            snapshot, fx.settings(), None,
            fx.selection([cut_id]), catalog=catalog,
        )
        compiler.validate_compiled_plan(plan)
        self.assertEqual([scene["duration_us"] for scene in plan["compiled"]["scenes"]], [10_000_000, 10_000_000])

    def test_interior_gap_includes_hard_max_feasible_cut_window(self):
        cues = [
            fx.cue(0.5, 2.0, "first", [fx.word(0.5, 1.5, "first")]),
            fx.cue(12.0, 20.5, "second", [fx.word(12.0, 20.0, "second")]),
        ]
        snapshot = fx.make_source_snapshot(cues, duration_seconds=20.5)
        catalog = compiler.build_legal_catalog(snapshot, fx.settings(), use_beats=False)
        first_cut = fx.cut_id_at_seconds(catalog, 0.5)
        feasible_cut = fx.cut_id_at_seconds(catalog, 10.5)
        self.assertTrue(first_cut)
        self.assertTrue(feasible_cut)
        plan = compiler.compile_plan(
            snapshot, fx.settings(), None,
            fx.selection([first_cut, feasible_cut]), catalog=catalog,
        )
        compiler.validate_compiled_plan(plan)
        self.assertEqual(len(plan["compiled"]["scenes"]), 3)
        self.assertTrue(all(scene["duration_us"] <= 10_000_000 for scene in plan["compiled"]["scenes"]))

    def test_sub_millisecond_scenes_are_rejected_but_exactly_one_ms_is_allowed(self):
        for first_end in (0.0001, 0.0002):
            cues = [fx.cue(0.0, first_end, "a"), fx.cue(first_end, 0.01, "b")]
            snapshot = fx.make_source_snapshot(cues, duration_seconds=0.01)
            catalog = compiler.build_legal_catalog(snapshot, fx.settings())
            cut_id = fx.cut_id_at_seconds(catalog, first_end)
            with self.assertRaises(contracts.ScenePlanError) as caught:
                compiler.compile_plan(snapshot, fx.settings(), None, fx.selection([cut_id]), catalog=catalog)
            self.assertEqual(caught.exception.code, "SCENE_TOO_SHORT")
            self.assertEqual(caught.exception.details["minimum_us"], 1000)

        cues = [fx.cue(0.0, 0.001, "a"), fx.cue(0.001, 0.01, "b")]
        snapshot = fx.make_source_snapshot(cues, duration_seconds=0.01)
        catalog = compiler.build_legal_catalog(snapshot, fx.settings())
        cut_id = fx.cut_id_at_seconds(catalog, 0.001)
        plan = compiler.compile_plan(snapshot, fx.settings(), None, fx.selection([cut_id]), catalog=catalog)
        compiler.validate_compiled_plan(plan)
        self.assertEqual([scene["duration_us"] for scene in plan["compiled"]["scenes"]], [1000, 9000])
        self.assertEqual(plan["compiled"]["scenes"][0]["end_us"], plan["compiled"]["scenes"][1]["start_us"])
        self.assertEqual(plan["compiled"]["scenes"][-1]["end_us"], plan["compiled"]["duration_us"])

    def test_a_single_word_gap_cannot_be_reused_or_leave_a_gap_only_fragment(self):
        # One 29 s gap cannot supply two 10 s cuts; the middle 10-20 piece would contain no word.
        cues = [fx.cue(0.0, 30.0, "a b", [fx.word(0.0, 1.0, "a"), fx.word(29.0, 30.0, "b")])]
        snapshot = fx.make_source_snapshot(cues, duration_seconds=30.0)
        with self.assertRaises(contracts.ScenePlanError) as caught:
            compiler.build_legal_catalog(snapshot, fx.settings())
        self.assertEqual(caught.exception.code, "UNSUPPORTED_SPLIT")
        self.assertIn("constraining_start_us", caught.exception.details)

    def test_an_oversized_cue_without_words_cannot_be_planned(self):
        cues = [fx.cue(0.5, 24.5, "wordless", [])]
        snapshot = fx.make_source_snapshot(cues, duration_seconds=26.0)
        with self.assertRaises(contracts.ScenePlanError) as caught:
            compiler.build_legal_catalog(snapshot, fx.settings())
        self.assertEqual(caught.exception.code, "UNSUPPORTED_SPLIT")
        self.assertEqual(caught.exception.details["words_status"], "none")

    def test_an_oversized_cue_with_ambiguous_words_cannot_be_planned(self):
        words = [fx.word(0.5, 2.0, "wrong"), fx.word(3.0, 4.5, "text"), fx.word(6.0, 7.5, "here")]
        cues = [fx.cue(0.5, 24.5, "a completely different line", words)]
        snapshot = fx.make_source_snapshot(cues, duration_seconds=26.0)
        self.assertEqual(snapshot["cues"][0]["words_status"], "ambiguous")
        with self.assertRaises(contracts.ScenePlanError) as caught:
            compiler.build_legal_catalog(snapshot, fx.settings())
        self.assertEqual(caught.exception.code, "UNSUPPORTED_SPLIT")
        self.assertEqual(caught.exception.details["words_status"], "ambiguous")

    def test_an_oversized_cue_with_an_unbridgeable_word_is_rejected(self):
        # A single 12 s word inside a 24 s cue leaves no legal cut before the hard maximum.
        words = [fx.word(0.5, 12.5, "huge"), fx.word(13.0, 24.0, "tail")]
        cues = [fx.cue(0.5, 24.5, "huge tail", words)]
        snapshot = fx.make_source_snapshot(cues, duration_seconds=26.0)
        with self.assertRaises(contracts.ScenePlanError) as caught:
            compiler.build_legal_catalog(snapshot, fx.settings())
        self.assertEqual(caught.exception.code, "UNSUPPORTED_SPLIT")
        self.assertIn("constraining_start_us", caught.exception.details)


class BeatTests(unittest.TestCase):
    BEATS = [
        500_000,    # lead-in
        1_400_000,  # strictly inside a word -> ignored
        2_500_000,  # inside a non-oversized cue but not a word gap -> ignored
        3_000_000,  # exact cue edge -> merged
        3_200_000,  # interior gap -> new beat cut
        15_000_000, # lead-out
    ]

    def test_beats_are_legal_only_at_edges_gaps_and_approved_word_gaps(self):
        snapshot = fx.make_source_snapshot(fx.basic_song(), duration_seconds=20.0)
        catalog = compiler.build_legal_catalog(snapshot, fx.settings(), self.BEATS)
        self.assertEqual(times(catalog), sorted(times(catalog)))
        for time_us in (500_000, 3_000_000, 3_200_000, 15_000_000):
            cut = cuts_at(catalog, time_us)[0]
            self.assertIn("beat", cut["kinds"])
        for time_us in (1_400_000, 2_500_000):
            self.assertFalse(cuts_at(catalog, time_us))
        edge = cuts_at(catalog, 3_000_000)[0]
        self.assertIn("cue_edge", edge["kinds"])
        self.assertEqual(edge["provenance"]["beat_indexes"], [3])

    def test_a_beat_inside_an_oversized_cue_word_gap_is_legal(self):
        snapshot = fx.make_source_snapshot(fx.long_split_cue()["cues"], duration_seconds=26.0)
        catalog = compiler.build_legal_catalog(snapshot, fx.settings(), [11_000_000])
        cut = cuts_at(catalog, 11_000_000)[0]
        self.assertIn("beat", cut["kinds"])
        self.assertEqual(cut["provenance"]["cue_ids"], ["c0001"])
        self.assertEqual(cut["provenance"]["before_word_id"], "c0001:w0004")
        self.assertEqual(cut["provenance"]["after_word_id"], "c0001:w0005")

    def test_disabling_beats_ignores_supplied_beats_and_changes_the_catalog(self):
        snapshot = fx.make_source_snapshot(fx.basic_song(), duration_seconds=20.0)
        enabled = compiler.build_legal_catalog(snapshot, fx.settings(), self.BEATS)
        disabled = compiler.build_legal_catalog(snapshot, fx.settings(), self.BEATS, use_beats=False)
        self.assertFalse(disabled["use_beats"])
        self.assertFalse(any("beat" in cut["kinds"] for cut in disabled["cuts"]))
        self.assertNotEqual(enabled["catalog_hash"], disabled["catalog_hash"])
        self.assertTrue(any("beat" in cut["kinds"] for cut in enabled["cuts"]))

    def test_no_beats_still_leaves_a_complete_srt_only_catalog(self):
        snapshot = fx.make_source_snapshot(fx.basic_song(), duration_seconds=20.0)
        catalog = compiler.build_legal_catalog(snapshot, fx.settings(), [])
        self.assertTrue(catalog["use_beats"])
        self.assertTrue(any("cue_edge" in cut["kinds"] for cut in catalog["cuts"]))
        self.assertTrue(any("gap" in cut["kinds"] for cut in catalog["cuts"]))


class AnchorFeasibilityTests(unittest.TestCase):
    def setUp(self):
        self.cues = [
            fx.cue(0.5, 2.0, "one", [fx.word(0.5, 1.9, "one")]),
            fx.cue(11.0, 13.0, "two", [fx.word(11.0, 12.9, "two")]),
        ]
        self.snapshot = fx.make_source_snapshot(self.cues, duration_seconds=20.0)
        self.settings = fx.settings(1.0, 8.0, 2.0)
        self.catalog = compiler.build_legal_catalog(self.snapshot, self.settings)

    def test_the_gap_anchor_set_contains_the_only_feasible_cut(self):
        self.assertIn(10_000_000, times(self.catalog))
        good = fx.selection([fx.cut_id_at_seconds(self.catalog, 10.0)])
        plan = compiler.compile_plan(self.snapshot, self.settings, None, good, catalog=self.catalog)
        self.assertEqual([scene["duration_us"] for scene in plan["compiled"]["scenes"]], [10_000_000, 10_000_000])

    def test_the_single_midpoint_would_be_infeasible(self):
        self.assertIn(6_500_000, times(self.catalog))
        bad = fx.selection([fx.cut_id_at_seconds(self.catalog, 6.5)])
        with self.assertRaises(contracts.ScenePlanError) as caught:
            compiler.compile_plan(self.snapshot, self.settings, None, bad, catalog=self.catalog)
        self.assertEqual(caught.exception.code, "HARD_MAX_EXCEEDED")


class CatalogImmutabilityTests(unittest.TestCase):
    def test_building_the_catalog_does_not_mutate_the_snapshot_or_settings(self):
        snapshot = fx.make_source_snapshot(fx.basic_song(), duration_seconds=20.0)
        settings = fx.settings()
        before_snapshot = copy.deepcopy(snapshot)
        before_settings = copy.deepcopy(settings)
        compiler.build_legal_catalog(snapshot, settings, [1_000_000, 3_200_000])
        self.assertEqual(snapshot, before_snapshot)
        self.assertEqual(settings, before_settings)


if __name__ == "__main__":
    unittest.main()
