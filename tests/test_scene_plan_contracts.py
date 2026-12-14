"""Canonical planner contracts: integer microseconds, canonical JSON, hashing and SRT time parsing.

Pure unit tests; no ComfyUI, aiohttp, torch, network, LLM or audio is needed.
"""

import hashlib
import subprocess
import sys
import unittest
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from builder import scene_plan_snapshot as contracts  # noqa: E402


class SecondsToMicrosecondsTests(unittest.TestCase):
    def test_golden_values(self):
        self.assertEqual(contracts.seconds_to_us(0), 0)
        self.assertEqual(contracts.seconds_to_us(0.001), 1000)
        self.assertEqual(contracts.seconds_to_us(1.234567), 1234567)
        self.assertEqual(contracts.seconds_to_us(183.45), 183450000)
        # str() keeps the intended decimal; binary floats would otherwise add noise.
        self.assertEqual(contracts.seconds_to_us(0.1 + 0.2), 300000)
        self.assertEqual(contracts.seconds_to_us(Decimal("0.0000005")), 1)

    def test_round_half_up_at_the_microsecond(self):
        self.assertEqual(contracts.seconds_to_us(Decimal("0.0000004")), 0)
        self.assertEqual(contracts.seconds_to_us(Decimal("0.0000005")), 1)
        self.assertEqual(contracts.seconds_to_us(Decimal("-0.0000005")), -1)

    def test_non_finite_and_boolean_values_are_rejected(self):
        for value in (float("nan"), float("inf"), float("-inf"), True, None, "not a time"):
            with self.assertRaises(ValueError):
                contracts.seconds_to_us(value)

    def test_optional_seconds(self):
        self.assertIsNone(contracts.optional_seconds_to_us(None))
        self.assertIsNone(contracts.optional_seconds_to_us(""))
        self.assertEqual(contracts.optional_seconds_to_us("1.5"), 1500000)


class DisplayAndSrtTimeTests(unittest.TestCase):
    def test_display_seconds_are_derived(self):
        self.assertEqual(contracts.us_to_display_seconds(1234567), "1.234567")
        self.assertEqual(contracts.us_to_display_seconds(1234000), "1.234000")
        self.assertEqual(contracts.us_to_display_seconds(0), "0.000000")
        self.assertEqual(contracts.us_to_display_seconds(1234567, 3), "1.235")
        self.assertEqual(contracts.us_to_display_seconds(1234000, 3), "1.234")

    def test_srt_times_parse_exactly_and_format_with_milliseconds(self):
        self.assertEqual(contracts.srt_time_to_us("00:00:00,000"), 0)
        self.assertEqual(contracts.srt_time_to_us("00:00:00,001"), 1000)
        self.assertEqual(contracts.srt_time_to_us("00:00:01,234"), 1234000)
        self.assertEqual(contracts.srt_time_to_us("01:02:03,004"), 3723004000)
        self.assertEqual(contracts.us_to_srt_time(1234000), "00:00:01,234")
        self.assertEqual(contracts.us_to_srt_time(1234500), "00:00:01,235")
        with self.assertRaises(ValueError):
            contracts.srt_time_to_us("1.234")

    def test_canonical_srt_parsing_preserves_source_order(self):
        text = (
            "1\n00:00:00,500 --> 00:00:02,000\nfirst line\n\n"
            "2\n00:00:02,200 --> 00:00:03,800\nsecond line\n"
        )
        cues = contracts.parse_srt_cues_canonical(text)
        self.assertEqual([cue["start_us"] for cue in cues], [500000, 2200000])
        self.assertEqual(cues[0]["text"], "first line")
        # The canonical parser does not sort; order is part of the contract.
        unsorted = "1\n00:00:02,000 --> 00:00:03,000\nlate\n\n2\n00:00:00,000 --> 00:00:01,000\nearly\n"
        self.assertEqual(
            [cue["start_us"] for cue in contracts.parse_srt_cues_canonical(unsorted)],
            [2000000, 0],
        )


class CanonicalJsonTests(unittest.TestCase):
    def test_sorted_compact_utf8(self):
        self.assertEqual(contracts.canonical_json({"b": 1, "a": "é"}), '{"a":"é","b":1}')
        self.assertEqual(contracts.canonical_json({"a": [1, True, None]}), '{"a":[1,true,null]}')

    def test_floats_are_rejected(self):
        with self.assertRaises(contracts.CanonicalJsonError):
            contracts.canonical_json({"value": 1.5})
        with self.assertRaises(contracts.CanonicalJsonError):
            contracts.canonical_json([Decimal("1.5")])
        with self.assertRaises(contracts.CanonicalJsonError):
            contracts.canonical_json({"a": [1, {"b": 2.0}]})
        with self.assertRaises(contracts.CanonicalJsonError):
            contracts.canonical_json({1: "non-string key"})

    def test_nan_is_rejected(self):
        with self.assertRaises(ValueError):
            contracts.canonical_json({"value": float("nan")})

    def test_sha256_is_lowercase_hex_of_the_canonical_bytes(self):
        self.assertEqual(
            contracts.sha256_canonical({"a": 1}),
            hashlib.sha256(b'{"a":1}').hexdigest(),
        )
        digest = contracts.sha256_canonical({"b": [1, 2], "a": "é"})
        self.assertRegex(digest, r"^[0-9a-f]{64}$")

    def test_hash_is_stable_across_processes(self):
        value = {"b": [1, 2, {"z": "é"}], "a": "text", "n": None}
        expected = contracts.sha256_canonical(value)
        script = (
            "import sys\n"
            f"sys.path.insert(0, {str(ROOT)!r})\n"
            "from builder.scene_plan_snapshot import sha256_canonical\n"
            f"print(sha256_canonical({value!r}))\n"
        )
        output = subprocess.check_output([sys.executable, "-c", script], text=True).strip()
        self.assertEqual(output, expected)


if __name__ == "__main__":
    unittest.main()
