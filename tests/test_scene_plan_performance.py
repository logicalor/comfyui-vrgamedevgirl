"""Compiler performance target: p95 compile and alternative recompile <= 1 s over 30 runs.

Pure Python; no LLM, audio analysis, file I/O, browser or render. The fixture is a synthetic
120-cue song with wide gaps so the catalog has several legal alternatives per boundary.
"""

import sys
import time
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

TARGET_SECONDS = 1.0
RUNS = 30


def p95(samples):
    ordered = sorted(samples)
    return ordered[int(0.95 * (len(ordered) - 1))]


def large_song(count=120):
    cues = []
    for index in range(count):
        start = index * 6 + 1
        cues.append(fx.cue(
            start,
            start + 2,
            f"line {index}",
            [fx.word(start, start + 0.8, "one"), fx.word(start + 1.0, start + 1.9, "two")],
        ))
    duration = count * 6 + 4
    return cues, duration


class PerformanceTests(unittest.TestCase):
    def setUp(self):
        cues, duration = large_song()
        self.snapshot = fx.make_source_snapshot(cues, duration_seconds=duration)
        self.settings = fx.settings(1.0, 8.0, 2.0)
        self.catalog = compiler.build_legal_catalog(self.snapshot, self.settings)
        cut_seconds = [index * 6 + 4 for index in range(len(cues) - 1)]
        cut_seconds.append((len(cues) - 1) * 6 + 4)  # lead-out anchor after the final cue
        self.selection = fx.selection(fx.cut_ids_at_seconds(self.catalog, cut_seconds))
        # Warm up code paths once before timing.
        self.plan = compiler.compile_plan(
            self.snapshot, self.settings, None, self.selection, catalog=self.catalog,
        )

    def test_p95_initial_compilation_is_within_one_second(self):
        samples = []
        for _ in range(RUNS):
            started = time.perf_counter()
            compiler.compile_plan(
                self.snapshot, self.settings, None, self.selection, catalog=self.catalog,
            )
            samples.append(time.perf_counter() - started)
        self.assertLess(p95(samples), TARGET_SECONDS, f"p95={p95(samples):.3f}s samples={samples}")

    def test_p95_alternative_recompile_is_within_one_second(self):
        replacement = fx.cut_id_at_seconds(self.catalog, 5.0)
        samples = []
        for _ in range(RUNS):
            started = time.perf_counter()
            plan = compiler.compile_with_alternative(
                self.snapshot, self.settings, None, self.selection, 0, replacement, catalog=self.catalog,
            )
            samples.append(time.perf_counter() - started)
            self.assertTrue(plan["compiled"]["scenes"])
        self.assertLess(p95(samples), TARGET_SECONDS, f"p95={p95(samples):.3f}s samples={samples}")

    def test_alternatives_listing_is_bounded_for_a_representative_boundary(self):
        started = time.perf_counter()
        result = compiler.list_alternatives(
            self.snapshot, self.settings, None, self.selection, 0, catalog=self.catalog,
        )
        elapsed = time.perf_counter() - started
        self.assertGreater(len(result["alternatives"]), 0)
        self.assertLess(elapsed, 2.0, f"listing took {elapsed:.3f}s")


if __name__ == "__main__":
    unittest.main()
