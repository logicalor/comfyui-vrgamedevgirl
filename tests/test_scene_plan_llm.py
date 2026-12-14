"""Planner prompt construction, strict response parsing and one preflighted request."""

import json
import sys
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
from builder import scene_plan_llm as planner_llm  # noqa: E402
from builder import scene_plan_snapshot as contracts  # noqa: E402


def basic_catalog():
    snapshot = fx.make_source_snapshot(fx.basic_song(), duration_seconds=20.0)
    catalog = compiler.build_legal_catalog(snapshot, fx.settings(), [3_000_000], use_beats=True)
    return snapshot, catalog


class PromptBuilderTests(unittest.TestCase):
    def test_the_prompt_is_deterministic_and_hashed(self):
        snapshot, catalog = basic_catalog()
        first = planner_llm.build_planner_prompt(snapshot, catalog, guidance="keep the chorus together")
        second = planner_llm.build_planner_prompt(snapshot, catalog, guidance="keep the chorus together")
        self.assertEqual(first["instruction"], second["instruction"])
        self.assertEqual(first["prompt_sha256"], second["prompt_sha256"])
        self.assertEqual(first["prompt_sha256"], contracts.sha256_text(first["instruction"]))

    def test_it_contains_the_full_approved_cue_word_and_cut_context(self):
        snapshot, catalog = basic_catalog()
        prompt = planner_llm.build_planner_prompt(snapshot, catalog)["instruction"]
        self.assertIn("MAIN AUDIO: duration=20.000000s; cue_count=4", prompt)
        self.assertIn("c0001", prompt)
        self.assertIn("first line", prompt)
        self.assertIn("c0001:w0001", prompt)
        self.assertIn("1.000000s-1.800000s", prompt)
        self.assertIn("LEGAL CUT CATALOG", prompt)
        self.assertIn(fx.cut_id_at_seconds(catalog, 3.2), prompt)
        self.assertIn("DURATION SETTINGS", prompt)
        self.assertIn("hard max=10.000000s", prompt)
        self.assertIn("RESPONSE CONTRACT", prompt)
        self.assertIn('"cut_ids"', prompt)
        self.assertIn("cut_end", prompt)

    def test_full_guidance_is_never_truncated(self):
        snapshot, catalog = basic_catalog()
        guidance = "OPENING\n" + ("keep this exact guidance line\n" * 1200) + "CLOSING"
        prompt = planner_llm.build_planner_prompt(snapshot, catalog, guidance=guidance)["instruction"]
        self.assertIn(guidance, prompt)
        self.assertIn("CLOSING", prompt)
        self.assertGreater(len(prompt), len(guidance))

    def test_timeline_notes_and_beat_metadata_are_included(self):
        snapshot, catalog = basic_catalog()
        notes = [
            {"label": "chorus", "note": "hold on the wide shot", "start": 4.0, "end": 8.0},
            {"label": "bridge", "note": "cut to close", "start": 50.0},
        ]
        result = planner_llm.build_planner_prompt(
            snapshot,
            catalog,
            timeline_notes=notes,
            beat_metadata={"use_beats": True, "beat_status": "cached", "beats_us": [3_000_000], "warning": ""},
        )
        self.assertIn("hold on the wide shot", result["instruction"])
        self.assertIn("bridge", result["instruction"])
        self.assertIn("status=cached; count=1", result["instruction"])
        self.assertIn("beat-aligned cuts are marked", result["instruction"])

    def test_disabled_beat_metadata_is_stated(self):
        snapshot, catalog = basic_catalog()
        prompt = planner_llm.build_planner_prompt(
            snapshot,
            catalog,
            beat_metadata={"use_beats": False, "beats_us": []},
        )["instruction"]
        self.assertIn("MUSICAL BEATS: disabled", prompt)

    def test_missing_words_are_explicit(self):
        snapshot = fx.make_source_snapshot(
            [fx.cue(0.5, 2.0, "wordless line", [])],
            duration_seconds=4.0,
        )
        catalog = compiler.build_legal_catalog(snapshot, fx.settings())
        prompt = planner_llm.build_planner_prompt(snapshot, catalog)["instruction"]
        self.assertIn("WORDS: none", prompt)
        self.assertIn("plan this cue only as a whole cue", prompt)

    def test_ambiguous_words_block_a_word_level_split(self):
        cues = [fx.cue(0.5, 2.0, "two words", [fx.word(0.5, 1.0, "two"), fx.word(1.1, 3.0, "words")])]
        snapshot = fx.make_source_snapshot(cues, duration_seconds=4.0)
        self.assertEqual(snapshot["cues"][0]["words_status"], "ambiguous")
        catalog = compiler.build_legal_catalog(snapshot, fx.settings())
        prompt = planner_llm.build_planner_prompt(snapshot, catalog)["instruction"]
        self.assertIn("ambiguous or incomplete", prompt)
        self.assertIn("do not request a word-level split", prompt)

    def test_no_story_builder_material_is_emitted(self):
        snapshot, catalog = basic_catalog()
        prompt = planner_llm.build_planner_prompt(snapshot, catalog)["instruction"]
        for forbidden in ("story_theme", "story_arc", "story_beats", "story_brief", "image_prompt", "video_prompt", "render"):
            self.assertNotIn(forbidden, prompt.lower())

    def test_required_budget_uses_the_maximum_possible_scene_count(self):
        data = fx.long_split_cue()
        snapshot = fx.make_source_snapshot(data["cues"], duration_seconds=data["duration_seconds"])
        catalog = compiler.build_legal_catalog(snapshot, fx.settings())
        result = planner_llm.build_planner_prompt(snapshot, catalog)
        # 8 recorded words for the oversized cue + 2 possible edge scenes.
        self.assertEqual(result["max_scenes"], 10)
        self.assertEqual(result["required_output_tokens"], planner_llm.required_response_tokens(snapshot, catalog))
        self.assertEqual(result["response_json_tokens"], result["required_output_tokens"])
        serialized = planner_llm.max_serialized_response_chars(10)
        self.assertGreaterEqual(result["required_output_tokens"] * planner_llm.RESPONSE_CHARS_PER_TOKEN, serialized)
        self.assertLess(result["required_output_tokens"], 10 * 90)
        self.assertNotIn("scenes", json.dumps(result["response_schema"]))

        basic_snapshot, basic_catalog_data = basic_catalog()
        basic_result = planner_llm.build_planner_prompt(basic_snapshot, basic_catalog_data)
        self.assertEqual(basic_result["max_scenes"], 6)  # 4 cues + 2 edges

    def test_budget_no_longer_reserves_worst_case_unicode_escapes(self):
        # ~74 max scenes produced the reported 339219-token reservation under the old 12x escape rule.
        count = 74
        budget = planner_llm.required_response_tokens_for_scene_count(count)
        self.assertLess(budget, 262144)
        self.assertLess(budget, 339219 // 4)
        self.assertGreaterEqual(budget * planner_llm.RESPONSE_CHARS_PER_TOKEN, planner_llm.max_serialized_response_chars(count))

    def test_budget_covers_only_cut_ids_and_structural_json(self):
        count = 10
        worst = {"cut_ids": ["cut_000000000000"] * (count - 1)}
        encoded = json.dumps(worst, separators=(",", ":"), ensure_ascii=False)
        self.assertLessEqual(len(encoded), planner_llm.max_serialized_response_chars(count))
        budget = planner_llm.required_response_tokens_for_scene_count(count)
        self.assertGreaterEqual(budget * planner_llm.RESPONSE_CHARS_PER_TOKEN, len(encoded))
        self.assertLess(budget, 10 * 90)

    def test_response_schema_is_cut_ids_only(self):
        self.assertEqual(planner_llm.RESPONSE_SCHEMA["required"], ["cut_ids"])
        self.assertNotIn("scenes", planner_llm.RESPONSE_SCHEMA["properties"])
        prompt = planner_llm.build_planner_prompt(*basic_catalog())["instruction"]
        self.assertIn("Do not return scenes, labels, intent, rationale", prompt)

    def test_prompt_states_the_utf8_encoding_contract(self):
        snapshot, catalog = basic_catalog()
        prompt = planner_llm.build_planner_prompt(snapshot, catalog)["instruction"]
        self.assertIn("ordinary UTF-8 JSON", prompt)
        self.assertIn("never use \\uXXXX escapes", prompt)


class ResponseParsingTests(unittest.TestCase):
    def setUp(self):
        self.snapshot, self.catalog = basic_catalog()
        self.cut_ids = fx.cut_ids_at_seconds(self.catalog, [3.2, 5.9, 8.7, 12.2])
        self.selection = fx.selection(self.cut_ids)

    def parse(self, text):
        return planner_llm.parse_plan_response(text, self.catalog)

    def assert_invalid(self, text):
        with self.assertRaises(contracts.ScenePlanError) as caught:
            self.parse(text)
        self.assertEqual(caught.exception.code, "LLM_INVALID")
        return caught.exception

    def test_a_valid_object_is_returned_as_a_selection(self):
        self.assertEqual(self.parse(json.dumps(self.selection)), self.selection)
        fenced = "```json\n" + json.dumps(self.selection) + "\n```"
        self.assertEqual(self.parse(fenced), self.selection)

    def test_prose_outside_the_object_is_rejected(self):
        self.assert_invalid("Here is the plan:\n" + json.dumps(self.selection))
        self.assert_invalid(json.dumps(self.selection) + "\nHope this helps.")

    def test_malformed_json_and_non_object_roots_are_rejected(self):
        for text in ("", "{bad json", "[]", "null", '"text"', "123"):
            error = self.assert_invalid(text)
            self.assertIn("excerpt", error.details)
            self.assertLessEqual(len(error.details["excerpt"]), planner_llm.MAX_DIAGNOSTIC_EXCERPT)

    def test_duplicate_keys_and_non_finite_numbers_are_rejected(self):
        self.assert_invalid('{"cut_ids":[],"cut_ids":[]}')
        self.assert_invalid('{"cut_ids":[NaN]}')

    def test_raw_non_ascii_and_standard_json_escapes_are_valid_string_content(self):
        catalog = {"cuts": [{"cut_id": "café\\path", "time_us": 1}], "terminal_cuts": []}
        selection = {"cut_ids": ["café\\path"]}
        encoded = json.dumps(selection, ensure_ascii=False)
        self.assertEqual(planner_llm.parse_plan_response(encoded, catalog), selection)
        self.assertEqual(planner_llm._response_encoding_error('{"cut_ids":["café 日本語 😀"]}'), "")

    def test_gratuitous_unicode_escapes_are_rejected(self):
        error = self.assert_invalid(r'{"cut_ids":["caf\u00e9"]}')
        self.assertEqual(error.details["field"], "response_encoding")
        self.assertIn("uXXXX", str(error))

    def test_escaped_control_and_surrogate_pairs_are_rejected(self):
        for text in (
            r'{"cut_ids":["bad\u0000"]}',
            r'{"cut_ids":["bad\ud83d\ude00"]}',
        ):
            error = self.assert_invalid(text)
            self.assertEqual(error.details["field"], "response_encoding")

    def test_tool_call_arguments_still_reject_unknown_and_terminal_cut_ids(self):
        for arguments in ('{"cut_ids": ["cut_999999999999"]}', '{"cut_ids": ["cut_start"]}', '{"cut_ids": ["cut_end"]}'):
            error = self.assert_invalid(arguments)
            self.assertEqual(error.code, "LLM_INVALID")

    def test_narrative_fields_are_rejected_by_the_parser(self):
        for payload in (
            {"cut_ids": [], "scenes": [{"intent": "a", "rationale": "b"}]},
            {"cut_ids": [], "scenes": []},
            {"cut_ids": [], "intent": "open"},
            {"cut_ids": [], "rationale": "because"},
            {"cut_ids": [], "narrative": "arc"},
        ):
            error = self.assert_invalid(json.dumps(payload))
            self.assertIn("Story Builder", str(error))

    def test_timestamp_and_unknown_keys_are_rejected(self):
        self.assert_invalid(json.dumps({"cut_ids": [], "start": 1}))
        self.assert_invalid(json.dumps({"cut_ids": [], "model": "x"}))

    def test_diagnostics_are_bounded_and_hashed(self):
        error = self.assert_invalid("{bad json " + ("x" * 5000))
        self.assertEqual(len(error.details["excerpt"]), planner_llm.MAX_DIAGNOSTIC_EXCERPT)
        self.assertRegex(error.details["response_sha256"], r"^[0-9a-f]{64}$")
        self.assertEqual(error.details["response_length"], len("{bad json " + ("x" * 5000)))

    def test_a_valid_parsed_selection_compiles(self):
        parsed = self.parse(json.dumps(self.selection))
        plan = compiler.compile_plan(self.snapshot, fx.settings(), None, parsed, catalog=self.catalog)
        compiler.validate_compiled_plan(plan)


class BuilderContextOverflow(ValueError):
    def __init__(self, message):
        super().__init__(message)
        self.prompt_tokens = 900
        self.response_json_tokens = 54
        self.reasoning_reserve_tokens = 32768
        self.required_output_tokens = 8246
        self.context_limit = 1024
        self.runner_label = "Fake runner"
        self.measurement_method = "estimate"


class RequestPlanTests(unittest.TestCase):
    def setUp(self):
        self.snapshot, self.catalog = basic_catalog()
        self.cut_ids = fx.cut_ids_at_seconds(self.catalog, [3.2, 5.9, 8.7, 12.2])
        self.selection = fx.selection(self.cut_ids)
        self.prompt = planner_llm.build_planner_prompt(self.snapshot, self.catalog)

    def test_one_successful_request_returns_the_parsed_selection(self):
        calls = []

        def fake(payload, prompt, required, **kwargs):
            calls.append((payload, prompt, required, kwargs))
            return json.dumps(self.selection), {"runner": "fake", "measurement": {"prompt_tokens": 42}}

        with patch.object(planner_llm, "_run_preflighted", side_effect=fake):
            result = planner_llm.request_plan(
                {"text_runner": "fake"},
                self.prompt,
                self.prompt["required_output_tokens"],
                catalog=self.catalog,
            )
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][1], self.prompt["instruction"])
        self.assertEqual(calls[0][2], self.prompt["required_output_tokens"])
        self.assertEqual(result["selection"], self.selection)
        self.assertEqual(result["measurement"], {"prompt_tokens": 42})
        self.assertEqual(result["response_sha256"], contracts.sha256_text(json.dumps(self.selection)))

    def test_one_malformed_response_is_not_retried(self):
        calls = []

        def fake(payload, prompt, required, **kwargs):
            calls.append(1)
            return "not json", {"runner": "fake"}

        with patch.object(planner_llm, "_run_preflighted", side_effect=fake):
            with self.assertRaises(contracts.ScenePlanError) as caught:
                planner_llm.request_plan({"text_runner": "fake"}, self.prompt, 100, catalog=self.catalog)
        self.assertEqual(caught.exception.code, "LLM_INVALID")
        self.assertEqual(len(calls), 1)

    def test_a_blocking_preflight_raises_context_overflow_without_a_retry(self):
        calls = []

        def fake(payload, prompt, required, **kwargs):
            calls.append(1)
            raise BuilderContextOverflow("prompt does not fit")

        with patch.object(planner_llm, "_run_preflighted", side_effect=fake):
            with self.assertRaises(contracts.ScenePlanError) as caught:
                planner_llm.request_plan({"text_runner": "fake"}, self.prompt, 1200, catalog=self.catalog)
        error = caught.exception
        self.assertEqual(error.code, "CONTEXT_OVERFLOW")
        self.assertEqual(error.details["prompt_tokens"], 900)
        self.assertEqual(error.details["response_json_tokens"], 54)
        self.assertEqual(error.details["reasoning_reserve_tokens"], 32768)
        self.assertEqual(error.details["required_output_tokens"], 8246)
        self.assertEqual(error.details["context_limit"], 1024)
        self.assertEqual(len(calls), 1)

    def test_an_invalid_tool_call_is_a_clear_llm_invalid_with_one_request(self):
        calls = []

        class OwnServerToolCallError(ValueError):
            pass

        def fake(payload, prompt, required, **kwargs):
            calls.append(1)
            raise OwnServerToolCallError("The own server called the wrong function ['other']; expected 'select_scene_cuts'.")

        with patch.object(planner_llm, "_run_preflighted", side_effect=fake):
            with self.assertRaises(contracts.ScenePlanError) as caught:
                planner_llm.request_plan(
                    {"text_runner": "own_server"},
                    self.prompt,
                    self.prompt["required_output_tokens"],
                    catalog=self.catalog,
                    json_schema=planner_llm.RESPONSE_SCHEMA,
                )
        self.assertEqual(caught.exception.code, "LLM_INVALID")
        self.assertEqual(caught.exception.details["field"], "tool_call")
        self.assertIn("select_scene_cuts", str(caught.exception))
        self.assertEqual(len(calls), 1)

    def test_provider_errors_are_redacted_and_not_retried(self):
        calls = []

        def fake(payload, prompt, required, **kwargs):
            calls.append(1)
            raise RuntimeError("provider rejected api key sk-super-secret")

        with patch.object(planner_llm, "_run_preflighted", side_effect=fake):
            with self.assertRaises(contracts.ScenePlanError) as caught:
                planner_llm.request_plan(
                    {"text_runner": "llm_api", "llm_api_key": "sk-super-secret"},
                    self.prompt,
                    100,
                    catalog=self.catalog,
                )
        self.assertEqual(caught.exception.code, "LLM_FAILED")
        self.assertIn("[redacted]", str(caught.exception))
        self.assertNotIn("sk-super-secret", str(caught.exception))
        self.assertEqual(len(calls), 1)

    def test_a_requested_selection_compiles_end_to_end(self):
        with patch.object(
            planner_llm,
            "_run_preflighted",
            return_value=(json.dumps(self.selection), {"runner": "fake", "measurement": {}}),
        ):
            result = planner_llm.request_plan({"text_runner": "fake"}, self.prompt, 100, catalog=self.catalog)
        plan = compiler.compile_plan(self.snapshot, fx.settings(), None, result["selection"], catalog=self.catalog)
        compiler.validate_compiled_plan(plan)


if __name__ == "__main__":
    unittest.main()
