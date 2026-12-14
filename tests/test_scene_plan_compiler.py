"""Scene compilation: shared boundaries, fragments, cue maps, notices and determinism."""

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


def compile_basic(seconds, settings=None, **kwargs):
    snapshot = fx.make_source_snapshot(fx.basic_song(), duration_seconds=20.0)
    catalog = compiler.build_legal_catalog(snapshot, settings or fx.settings())
    plan = compiler.compile_plan(
        snapshot,
        settings or fx.settings(),
        None,
        fx.selection(fx.cut_ids_at_seconds(catalog, seconds)),
        catalog=catalog,
        plan_id="plan_1760000000000_ab12cd34",
        **kwargs,
    )
    return snapshot, catalog, plan


class ContiguityTests(unittest.TestCase):
    def test_scenes_cover_the_audio_with_identical_shared_boundaries(self):
        _, _, plan = compile_basic([3.2, 5.9, 8.7, 12.2])
        scenes = plan["compiled"]["scenes"]
        self.assertEqual(scenes[0]["start_us"], 0)
        self.assertEqual(scenes[-1]["end_us"], 20_000_000)
        for index, scene in enumerate(scenes):
            self.assertGreater(scene["duration_us"], 0)
            if index:
                self.assertEqual(scenes[index - 1]["end_us"], scene["start_us"])
                self.assertEqual(scenes[index - 1]["end_cut_id"], scene["start_cut_id"])
        self.assertEqual([scene["ordinal"] for scene in scenes], [1, 2, 3, 4, 5])

    def test_scene_ids_are_deterministic_from_plan_id_and_ordinal(self):
        _, _, plan = compile_basic([3.2, 5.9, 8.7, 12.2])
        self.assertEqual(
            [scene["scene_id"] for scene in plan["compiled"]["scenes"]][:3],
            ["seg_p_ab12cd34_001", "seg_p_ab12cd34_002", "seg_p_ab12cd34_003"],
        )


class MicrosecondBoundaryTests(unittest.TestCase):
    def test_shared_boundaries_are_exact_at_microsecond_times_and_non_integral_duration(self):
        cues = [
            fx.cue(1.234567, 3.456789, "one", [fx.word(1.234567, 3.4, "one")]),
            fx.cue(4.000001, 6.789012, "two", [fx.word(4.000001, 6.7, "two")]),
        ]
        snapshot = fx.make_source_snapshot(cues, duration_us=10_000_001)
        catalog = compiler.build_legal_catalog(snapshot, fx.settings())
        plan = compiler.compile_plan(
            snapshot, fx.settings(), None,
            fx.selection([fx.cut_id_at_seconds(catalog, 3.456789)]), catalog=catalog,
        )
        scenes = plan["compiled"]["scenes"]
        self.assertEqual(scenes[0]["start_us"], 0)
        self.assertEqual(scenes[0]["end_us"], 3_456_789)
        self.assertEqual(scenes[1]["start_us"], 3_456_789)
        self.assertEqual(scenes[-1]["end_us"], 10_000_001)
        self.assertEqual(scenes[0]["end_cut_id"], scenes[1]["start_cut_id"])


class MultiCueAndGapTests(unittest.TestCase):
    def test_three_cues_can_share_one_scene_without_changing_their_times(self):
        _, _, plan = compile_basic([8.7, 12.2])
        first = plan["compiled"]["scenes"][0]
        self.assertEqual(len(first["source_fragments"]), 3)
        self.assertEqual(len(first["lyric_cue_map"]), 3)
        self.assertEqual(first["lyric_text"], "first line\nsecond line\nthird line")
        rows = first["lyric_cue_map"]
        self.assertEqual([row["start"] for row in rows], [1.0, 3.4, 6.2])
        self.assertEqual([row["end"] for row in rows], [3.0, 5.6, 8.4])
        self.assertEqual([row["source_cue_id"] for row in rows], ["c0001", "c0002", "c0003"])

    def test_compiled_scenes_have_neutral_labels_and_no_planner_narrative(self):
        _, _, plan = compile_basic([3.2, 5.9, 8.7, 12.2])
        for scene in plan["compiled"]["scenes"]:
            self.assertEqual(scene["label"], f"Scene {scene['ordinal']}")
            self.assertNotIn("intent", scene)
            self.assertNotIn("rationale", scene)
        self.assertEqual(plan["selection"], {"cut_ids": plan["selection"]["cut_ids"]})

    def test_an_inter_cue_gap_is_absorbed_without_moving_the_next_cue(self):
        cues = [
            fx.cue(1.0, 3.0, "one", [fx.word(1.0, 1.8, "one"), fx.word(2.0, 2.9, "one")]),
            fx.cue(3.4, 5.6, "two", [fx.word(3.4, 4.3, "two"), fx.word(4.5, 5.5, "two")]),
        ]
        snapshot = fx.make_source_snapshot(cues, duration_seconds=9.5)
        plan = compiler.compile_plan(
            snapshot,
            fx.settings(),
            None,
            {"cut_ids": []},
        )
        scene = plan["compiled"]["scenes"][0]
        self.assertEqual([row["start"] for row in scene["lyric_cue_map"]], [1.0, 3.4])
        self.assertEqual([row["end"] for row in scene["lyric_cue_map"]], [3.0, 5.6])

    def test_relative_mapping_uses_the_compiled_scene_start(self):
        cues = [
            fx.cue(0.5, 2.0, "one", [fx.word(0.5, 1.9, "one")]),
            fx.cue(12.0, 14.0, "two", [fx.word(12.0, 13.9, "two")]),
        ]
        snapshot = fx.make_source_snapshot(cues, duration_seconds=20.0)
        catalog = compiler.build_legal_catalog(snapshot, fx.settings(1.0, 8.0, 2.0))
        plan = compiler.compile_plan(
            snapshot,
            fx.settings(1.0, 8.0, 2.0),
            None,
            fx.selection([fx.cut_id_at_seconds(catalog, 10.0)]),
            catalog=catalog,
        )
        scene = plan["compiled"]["scenes"][1]
        self.assertEqual(scene["start_us"], 10_000_000)
        row = scene["lyric_cue_map"][0]
        self.assertEqual((row["start"], row["end"]), (2.0, 4.0))
        self.assertEqual((row["start_us"], row["end_us"]), (2_000_000, 4_000_000))
        self.assertEqual((row["vocal_start"], row["vocal_end"]), (2.0, 3.9))


class SplitCueTests(unittest.TestCase):
    def setUp(self):
        data = fx.long_split_cue()
        self.snapshot = fx.make_source_snapshot(data["cues"], duration_seconds=data["duration_seconds"])
        self.catalog = compiler.build_legal_catalog(self.snapshot, fx.settings())
        self.plan = compiler.compile_plan(
            self.snapshot,
            fx.settings(),
            None,
            fx.selection(fx.cut_ids_at_seconds(self.catalog, [8.25, 17.25])),
            catalog=self.catalog,
        )

    def test_fragments_are_disjoint_exhaustive_and_in_order(self):
        fragments = [
            fragment
            for scene in self.plan["compiled"]["scenes"]
            for fragment in scene["source_fragments"]
        ]
        self.assertEqual([fragment["kind"] for fragment in fragments], ["fragment", "fragment", "fragment"])
        self.assertEqual([fragment["fragment_id"] for fragment in fragments], ["f_c0001_p1", "f_c0001_p2", "f_c0001_p3"])
        combined = [word_id for fragment in fragments for word_id in fragment["source_word_ids"]]
        self.assertEqual(combined, [f"c0001:w{index:04d}" for index in range(1, 9)])
        self.assertEqual(
            [fragment["text"] for fragment in fragments],
            ["one two three", "four five six", "seven eight"],
        )
        for fragment in fragments:
            self.assertEqual(fragment["original_cue_start_us"], 500_000)
            self.assertEqual(fragment["original_cue_end_us"], 24_500_000)

    def test_split_cue_map_keeps_scene_relative_word_times(self):
        rows = [
            row
            for scene in self.plan["compiled"]["scenes"]
            for row in scene["lyric_cue_map"]
        ]
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[0]["source_word_ids"], ["c0001:w0001", "c0001:w0002", "c0001:w0003"])
        self.assertEqual(rows[1]["source_word_ids"], ["c0001:w0004", "c0001:w0005", "c0001:w0006"])
        self.assertEqual(rows[2]["source_word_ids"], ["c0001:w0007", "c0001:w0008"])
        first_scene_start = self.plan["compiled"]["scenes"][0]["start_us"]
        self.assertEqual(rows[0]["start_us"], 500_000 - first_scene_start)
        self.assertEqual(rows[0]["words"][0]["start_us"], 500_000 - first_scene_start)


class NoticeAndDurationTests(unittest.TestCase):
    def test_below_min_and_above_target_notices_are_emitted_honestly(self):
        cues = [
            fx.cue(0.5, 1.0, "short", [fx.word(0.5, 0.9, "short")]),
            fx.cue(1.2, 3.0, "longer", [fx.word(1.2, 2.9, "longer")]),
        ]
        snapshot = fx.make_source_snapshot(cues, duration_seconds=4.0)
        catalog = compiler.build_legal_catalog(snapshot, fx.settings())
        plan = compiler.compile_plan(
            snapshot,
            fx.settings(),
            None,
            fx.selection(fx.cut_ids_at_seconds(catalog, [0.5, 1.0, 3.0])),
            catalog=catalog,
        )
        scenes = plan["compiled"]["scenes"]
        self.assertEqual([notice["code"] for notice in scenes[1]["notices"]], ["below_min"])
        self.assertEqual(scenes[1]["duration_us"], 500_000)
        self.assertNotIn("below_min", [notice["code"] for notice in scenes[2]["notices"]])

    def test_a_scene_above_target_but_within_hard_max_is_legal_with_a_notice(self):
        cue = fx.cue(0.0, 9.5, "nine five", [fx.word(0.1, 9.4, "nine")])
        snapshot = fx.make_source_snapshot([cue], duration_seconds=9.5)
        plan = compiler.compile_plan(
            snapshot,
            fx.settings(),
            None,
            {"cut_ids": []},
        )
        self.assertEqual([notice["code"] for notice in plan["compiled"]["scenes"][0]["notices"]], ["above_target"])

    def test_exact_hard_maximum_is_legal(self):
        cue = fx.cue(0.0, 10.0, "ten", [fx.word(0.1, 9.9, "ten")])
        snapshot = fx.make_source_snapshot([cue], duration_seconds=10.0)
        plan = compiler.compile_plan(
            snapshot,
            fx.settings(),
            None,
            {"cut_ids": []},
        )
        self.assertEqual(plan["compiled"]["scenes"][0]["duration_us"], 10_000_000)

    def test_a_scene_above_hard_max_rejects_the_whole_plan(self):
        # Each cue is below the hard maximum; keeping both in one scene is not.
        cues = [
            fx.cue(0.0, 5.9, "one", [fx.word(0.1, 5.8, "one")]),
            fx.cue(6.0, 11.9, "two", [fx.word(6.1, 11.8, "two")]),
        ]
        snapshot = fx.make_source_snapshot(cues, duration_seconds=12.0)
        with self.assertRaises(contracts.ScenePlanError) as caught:
            compiler.compile_plan(
                snapshot,
                fx.settings(),
                None,
                {"cut_ids": []},
            )
        self.assertEqual(caught.exception.code, "HARD_MAX_EXCEEDED")
        self.assertEqual(caught.exception.details["duration_us"], 12_000_000)


class EdgeSceneTests(unittest.TestCase):
    def test_lyric_free_lead_in_and_lead_out_are_marked_instrumental(self):
        _, _, plan = compile_basic([0.5, 3.2, 8.7, 12.2])
        scenes = plan["compiled"]["scenes"]
        self.assertEqual(scenes[0]["source_fragments"], [])
        self.assertEqual(scenes[0]["lyric_text"], compiler.INSTRUMENTAL_LYRIC_TEXT)
        self.assertEqual(scenes[0]["lyric_cue_map"], [])
        self.assertEqual(scenes[0]["scene_kind"], "instrumental")
        self.assertIn("instrumental_scene", [notice["code"] for notice in scenes[0]["notices"]])
        self.assertEqual(scenes[-1]["source_fragments"], [])
        self.assertEqual(scenes[-1]["lyric_text"], compiler.INSTRUMENTAL_LYRIC_TEXT)
        for scene in scenes[1:-1]:
            self.assertTrue(scene["source_fragments"])

    def test_an_intentional_instrumental_interior_scene_is_allowed(self):
        _, catalog, _ = compile_basic([3.2, 5.9, 8.7, 12.2])
        snapshot = fx.make_source_snapshot(fx.basic_song(), duration_seconds=20.0)
        # 3.0 is a cue edge and 3.2 the current boundary; selecting both leaves a gap-only interior.
        cut_ids = [fx.cut_id_at_seconds(catalog, 3.0), fx.cut_id_at_seconds(catalog, 3.2),
                   fx.cut_id_at_seconds(catalog, 5.9), fx.cut_id_at_seconds(catalog, 8.7),
                   fx.cut_id_at_seconds(catalog, 12.2)]
        plan = compiler.compile_plan(snapshot, fx.settings(), None, fx.selection(cut_ids), catalog=catalog)
        compiler.validate_compiled_plan(plan)
        scene = plan["compiled"]["scenes"][1]
        self.assertEqual(scene["source_fragments"], [])
        self.assertEqual(scene["lyric_text"], compiler.INSTRUMENTAL_LYRIC_TEXT)
        self.assertEqual(scene["lyric_cue_map"], [])
        self.assertEqual(scene["scene_kind"], "instrumental")
        self.assertEqual(scene["label"], "Scene 2")
        self.assertNotIn("intent", scene)
        self.assertNotIn("rationale", scene)
        self.assertIn("instrumental_scene", [notice["code"] for notice in scene["notices"]])

    def test_instrumental_scene_notice_points_to_story_builder(self):
        _, catalog, _ = compile_basic([3.2, 5.9, 8.7, 12.2])
        snapshot = fx.make_source_snapshot(fx.basic_song(), duration_seconds=20.0)
        cut_ids = [fx.cut_id_at_seconds(catalog, 3.0), fx.cut_id_at_seconds(catalog, 3.2),
                   fx.cut_id_at_seconds(catalog, 5.9), fx.cut_id_at_seconds(catalog, 8.7),
                   fx.cut_id_at_seconds(catalog, 12.2)]
        plan = compiler.compile_plan(snapshot, fx.settings(), None, fx.selection(cut_ids), catalog=catalog)
        notice = next(item for item in plan["compiled"]["scenes"][1]["notices"] if item["code"] == "instrumental_scene")
        self.assertIn("Story Builder", notice["message"])


class RepeatedLyricTests(unittest.TestCase):
    def test_repeated_text_is_kept_per_cue_not_merged_by_text(self):
        cues = [
            fx.cue(1.0, 3.0, "la la", [fx.word(1.0, 1.8, "la"), fx.word(2.0, 2.9, "la")]),
            fx.cue(3.4, 5.4, "la la", [fx.word(3.4, 4.2, "la"), fx.word(4.4, 5.3, "la")]),
        ]
        snapshot = fx.make_source_snapshot(cues, duration_seconds=6.0)
        catalog = compiler.build_legal_catalog(snapshot, fx.settings())
        plan = compiler.compile_plan(
            snapshot,
            fx.settings(),
            None,
            fx.selection([fx.cut_id_at_seconds(catalog, 3.2)]),
            catalog=catalog,
        )
        rows = [row for scene in plan["compiled"]["scenes"] for row in scene["lyric_cue_map"]]
        self.assertEqual([row["source_cue_id"] for row in rows], ["c0001", "c0002"])
        self.assertEqual([row["source_word_ids"] for row in rows], [["c0001:w0001", "c0001:w0002"], ["c0002:w0001", "c0002:w0002"]])


class DeterminismAndImmutabilityTests(unittest.TestCase):
    def test_identical_input_produces_deeply_identical_plans_and_hashes(self):
        snapshot = fx.make_source_snapshot(fx.basic_song(), duration_seconds=20.0)
        catalog = compiler.build_legal_catalog(snapshot, fx.settings())
        selection = fx.selection(fx.cut_ids_at_seconds(catalog, [3.2, 5.9, 8.7, 12.2]))
        first = compiler.compile_plan(snapshot, fx.settings(), None, selection, catalog=catalog, plan_id="plan_1_abcd1234")
        second = compiler.compile_plan(snapshot, fx.settings(), None, selection, catalog=catalog, plan_id="plan_1_abcd1234")
        self.assertEqual(first, second)
        self.assertEqual(first["hashes"], second["hashes"])

    def test_compilation_does_not_mutate_the_snapshot_selection_or_catalog(self):
        snapshot = fx.make_source_snapshot(fx.basic_song(), duration_seconds=20.0)
        catalog = compiler.build_legal_catalog(snapshot, fx.settings())
        selection = fx.selection(fx.cut_ids_at_seconds(catalog, [3.2, 5.9, 8.7, 12.2]))
        before = (copy.deepcopy(snapshot), copy.deepcopy(selection), copy.deepcopy(catalog))
        compiler.compile_plan(snapshot, fx.settings(), None, selection, catalog=catalog)
        self.assertEqual((snapshot, selection, catalog), before)

    def test_a_catalog_built_inside_the_compiler_produces_the_same_plan(self):
        snapshot = fx.make_source_snapshot(fx.basic_song(), duration_seconds=20.0)
        catalog = compiler.build_legal_catalog(snapshot, fx.settings())
        selection = fx.selection(fx.cut_ids_at_seconds(catalog, [3.2, 5.9, 8.7, 12.2]))
        direct = compiler.compile_plan(snapshot, fx.settings(), None, selection, catalog=catalog)
        implicit = compiler.compile_plan(snapshot, fx.settings(), None, selection)
        self.assertEqual(direct["hashes"], implicit["hashes"])
        self.assertEqual(direct["compiled"], implicit["compiled"])

    def test_the_compiler_module_has_no_file_io_randomness_or_wall_clock_imports(self):
        source = Path(compiler.__file__).read_text(encoding="utf-8")
        for forbidden in ("import time", "import random", "import os", "from time", "open("):
            self.assertNotIn(forbidden, source)

    def test_context_and_generation_metadata_do_not_change_compiled_hashes(self):
        snapshot = fx.make_source_snapshot(fx.basic_song(), duration_seconds=20.0)
        catalog = compiler.build_legal_catalog(snapshot, fx.settings())
        selection = fx.selection(fx.cut_ids_at_seconds(catalog, [3.2, 5.9, 8.7, 12.2]))
        plain = compiler.compile_plan(snapshot, fx.settings(), None, selection, catalog=catalog)
        guided = compiler.compile_plan(
            snapshot, fx.settings(), None, selection, catalog=catalog,
            context=compiler.build_plan_context("Keep the chorus in one shot", "n" * 64),
            generation={"runner": "fake", "created_at_ms": 123, "duration_ms": 7},
        )
        self.assertNotEqual(plain["context"], guided["context"])
        self.assertNotEqual(plain["generation"], guided["generation"])
        self.assertEqual(plain["compiled"], guided["compiled"])
        self.assertEqual(plain["hashes"], guided["hashes"])

    def test_plan_hash_is_independent_of_the_plan_id_and_generation_metadata(self):
        snapshot = fx.make_source_snapshot(fx.basic_song(), duration_seconds=20.0)
        catalog = compiler.build_legal_catalog(snapshot, fx.settings())
        selection = fx.selection(fx.cut_ids_at_seconds(catalog, [3.2, 5.9, 8.7, 12.2]))
        one = compiler.compile_plan(snapshot, fx.settings(), None, selection, catalog=catalog, plan_id="plan_1_aaaaaaaa")
        two = compiler.compile_plan(snapshot, fx.settings(), None, selection, catalog=catalog, plan_id="plan_2_bbbbbbbb")
        self.assertNotEqual(one["plan_id"], two["plan_id"])
        self.assertNotEqual(one["compiled"]["scenes"][0]["scene_id"], two["compiled"]["scenes"][0]["scene_id"])
        self.assertEqual(one["hashes"], two["hashes"])
        self.assertEqual(one["compiled"]["boundaries"], two["compiled"]["boundaries"])

    def test_compiled_output_hash_payload_contains_no_floats(self):
        _, _, plan = compile_basic([3.2, 5.9, 8.7, 12.2])
        payload = compiler._compiled_hash_payload(plan["compiled"], plan["compiler_version"])
        contracts.canonical_json(payload)
        self.assertEqual(compiler.compiled_output_hash(plan), plan["hashes"]["compiled_output_hash"])


if __name__ == "__main__":
    unittest.main()
