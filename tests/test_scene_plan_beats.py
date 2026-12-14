"""Planner-owned beat cache: identity-bound reuse, analysis fallback and toggle behaviour."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
TESTS = ROOT / "tests"
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))

import scene_plan_fixtures as fx  # noqa: E402
from builder import scene_plan_compiler as compiler  # noqa: E402
from builder import scene_plan_store as store  # noqa: E402


class BeatCacheTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.project = os.path.join(self._tmp.name, "project")
        os.makedirs(os.path.join(self.project, "project_audio"), exist_ok=True)
        self.audio = fx.write_wav(os.path.join(self.project, "project_audio", "project_audio.wav"), 20.0)
        self.session_path = os.path.join(self.project, "vrgdg_builder_session.json")
        with open(self.session_path, "w", encoding="utf-8") as handle:
            json.dump({
                "audio_path": self.audio,
                "builder_save_revision": 1,
                "beat_markers": [1.5, 4.0, 8.0],
            }, handle)
        store.clear_audio_hash_cache()
        store.clear_beat_cache(self.project)

    def tearDown(self):
        store.clear_audio_hash_cache()


class BeatAnalysisTests(BeatCacheTestCase):
    def test_analysis_is_cached_and_reused_only_for_the_same_audio_identity(self):
        result = {"beats": [0.5, 1.0, 1.5], "tempo_bpm": 120.0, "source": "mock-analysis"}
        with patch.object(store, "_analyze_beats", return_value=result) as analyze:
            first = store.load_planning_beats(self.project)
            second = store.load_planning_beats(self.project)
        self.assertEqual(analyze.call_count, 1)
        self.assertEqual(first["beat_status"], "used")
        self.assertEqual(first["beats_us"], [500_000, 1_000_000, 1_500_000])
        self.assertFalse(first["cached"])
        self.assertEqual(second["beat_status"], "cached")
        self.assertTrue(second["cached"])
        self.assertEqual(second["beats_us"], first["beats_us"])
        with open(store.beat_cache_path(self.project), "r", encoding="utf-8") as handle:
            cache = json.load(handle)
        self.assertEqual(cache["schema_version"], 1)
        self.assertEqual(cache["audio_sha256"], first["audio_sha256"])
        self.assertEqual(cache["duration_us"], 20_000_000)
        self.assertEqual(cache["beats_us"], [500_000, 1_000_000, 1_500_000])
        self.assertEqual(cache["source"], "mock-analysis")

    def test_a_changed_audio_content_or_duration_forces_analysis(self):
        result = {"beats": [0.5], "tempo_bpm": 100.0, "source": "mock-analysis"}
        with patch.object(store, "_analyze_beats", return_value=result) as analyze:
            store.load_planning_beats(self.project)
            fx.write_wav(self.audio, 20.0, value=b"\x09\x00\x0a\x00")
            store.clear_audio_hash_cache()
            store.load_planning_beats(self.project)
            self.assertEqual(analyze.call_count, 2)
            cache = store.load_beat_cache(self.project)
            cache["duration_us"] += 1
            store.save_beat_cache(self.project, cache)
            store.load_planning_beats(self.project)
            self.assertEqual(analyze.call_count, 3)

    def test_session_beat_markers_are_not_used_as_the_cache(self):
        result = {"beats": [0.25], "tempo_bpm": 90.0, "source": "mock-analysis"}
        with patch.object(store, "_analyze_beats", return_value=result) as analyze:
            loaded = store.load_planning_beats(self.project)
        self.assertEqual(analyze.call_count, 1)
        self.assertEqual(loaded["beats_us"], [250_000])
        self.assertNotEqual(loaded["beats_us"], [1_500_000, 4_000_000, 8_000_000])

    def test_analysis_exception_is_nonblocking(self):
        with patch.object(store, "_analyze_beats", side_effect=RuntimeError("no librosa")):
            result = store.load_planning_beats(self.project)
        self.assertEqual(result["beat_status"], "unavailable")
        self.assertEqual(result["beats_us"], [])
        self.assertIn("Beat analysis failed", result["warning"])
        self.assertFalse(os.path.isfile(store.beat_cache_path(self.project)))

    def test_empty_analysis_is_nonblocking_and_not_cached(self):
        with patch.object(store, "_analyze_beats", return_value={"beats": [], "tempo_bpm": None}):
            result = store.load_planning_beats(self.project)
        self.assertEqual(result["beat_status"], "unavailable")
        self.assertEqual(result["beats_us"], [])
        self.assertIn("no beats", result["warning"])
        self.assertFalse(os.path.isfile(store.beat_cache_path(self.project)))

    def test_a_cache_write_failure_still_uses_the_analysis(self):
        with patch.object(store, "_analyze_beats", return_value={"beats": [0.5, 1.0]}):
            with patch.object(store, "save_beat_cache", side_effect=OSError("read-only")):
                result = store.load_planning_beats(self.project)
        self.assertEqual(result["beat_status"], "used")
        self.assertEqual(result["beats_us"], [500_000, 1_000_000])
        self.assertIn("could not be cached", result["warning"])

    def test_a_corrupt_cache_is_ignored_and_rebuilt(self):
        os.makedirs(os.path.dirname(store.beat_cache_path(self.project)), exist_ok=True)
        with open(store.beat_cache_path(self.project), "w", encoding="utf-8") as handle:
            handle.write("{bad json")
        with patch.object(store, "_analyze_beats", return_value={"beats": [0.5]}) as analyze:
            result = store.load_planning_beats(self.project)
        self.assertEqual(analyze.call_count, 1)
        self.assertEqual(result["beat_status"], "used")
        self.assertEqual(result["beats_us"], [500_000])

    def test_the_disabled_toggle_skips_analysis_and_caching(self):
        with patch.object(store, "_analyze_beats") as analyze:
            result = store.load_planning_beats(self.project, use_beats=False)
        self.assertEqual(analyze.call_count, 0)
        self.assertEqual(result["beat_status"], "disabled")
        self.assertEqual(result["beats_us"], [])
        self.assertFalse(os.path.isfile(store.beat_cache_path(self.project)))

    def test_analysis_false_returns_unknown_without_running_analysis(self):
        with patch.object(store, "_analyze_beats") as analyze:
            result = store.load_planning_beats(self.project, analyze=False)
        self.assertEqual(analyze.call_count, 0)
        self.assertEqual(result["beat_status"], "unknown")
        self.assertIn("No identity-bound", result["warning"])


class BeatToggleTests(BeatCacheTestCase):
    def test_the_toggle_is_recorded_in_the_planning_input_hash(self):
        snapshot = fx.make_source_snapshot(fx.basic_song(), duration_seconds=20.0)
        beats_catalog = compiler.build_legal_catalog(snapshot, fx.settings(), [3_000_000], use_beats=True)
        plain_catalog = compiler.build_legal_catalog(snapshot, fx.settings(), [], use_beats=False)
        cuts = [3.2, 5.9, 8.7, 12.2]
        with_beats = compiler.compile_plan(
            snapshot,
            fx.settings(),
            [3_000_000],
            fx.selection(fx.cut_ids_at_seconds(beats_catalog, cuts)),
            catalog=beats_catalog,
        )
        without = compiler.compile_plan(
            snapshot,
            fx.settings(),
            [],
            fx.selection(fx.cut_ids_at_seconds(plain_catalog, cuts)),
            catalog=plain_catalog,
        )
        self.assertTrue(with_beats["planning_input"]["use_beats"])
        self.assertFalse(without["planning_input"]["use_beats"])
        self.assertNotEqual(with_beats["hashes"]["planning_input_hash"], without["hashes"]["planning_input_hash"])


class BeatCatalogTests(BeatCacheTestCase):
    def test_cached_beats_feed_the_legal_cut_catalog_legally(self):
        result = {"beats": [1.4, 3.0, 3.2], "tempo_bpm": 120.0, "source": "mock-analysis"}
        with patch.object(store, "_analyze_beats", return_value=result):
            beat_result = store.load_planning_beats(self.project)
        snapshot = fx.make_source_snapshot(fx.basic_song(), duration_seconds=20.0)
        catalog = compiler.build_legal_catalog(snapshot, fx.settings(), beat_result["beats_us"])
        kinds = {cut["time_us"]: cut["kinds"] for cut in catalog["cuts"]}
        self.assertIn("beat", kinds[3_000_000])   # exact cue edge, merged
        self.assertIn("beat", kinds[3_200_000])   # interior gap, new beat cut
        self.assertNotIn(1_400_000, kinds)        # strictly inside a recorded word
        self.assertFalse(any("beat" in cut["kinds"] for cut in catalog["cuts"] if cut["time_us"] == 1_400_000))

    def test_cached_beats_can_land_in_an_oversized_cue_word_gap(self):
        snapshot = fx.make_source_snapshot(fx.long_split_cue()["cues"], duration_seconds=26.0)
        catalog = compiler.build_legal_catalog(snapshot, fx.settings(), [11_000_000])
        cut = next(cut for cut in catalog["cuts"] if cut["time_us"] == 11_000_000)
        self.assertIn("beat", cut["kinds"])
        self.assertEqual(cut["provenance"]["before_word_id"], "c0001:w0004")
        self.assertEqual(cut["provenance"]["after_word_id"], "c0001:w0005")


if __name__ == "__main__":
    unittest.main()
