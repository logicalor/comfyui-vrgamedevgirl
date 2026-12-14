"""Strict planner preflight: measured context budgets, exact/estimated token paths, no retry."""

import importlib
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def _load_builder_runner():
    stubbed_folder = "folder_paths" not in sys.modules
    stubbed_server = "server" not in sys.modules
    if stubbed_folder:
        sys.modules["folder_paths"] = types.SimpleNamespace(
            get_output_directory=lambda: tempfile.gettempdir(),
            get_input_directory=lambda: tempfile.gettempdir(),
            get_temp_directory=lambda: tempfile.gettempdir(),
            get_folder_paths=lambda *args, **kwargs: [],
        )
    if stubbed_server:
        sys.modules["server"] = types.SimpleNamespace(PromptServer=type("PromptServer", (), {}))
    package_name = "vrgdg_epic4_preflight"
    if package_name not in sys.modules:
        package = types.ModuleType(package_name)
        package.__path__ = [str(ROOT)]
        sys.modules[package_name] = package
    try:
        return importlib.import_module(f"{package_name}.llm.builder_runner")
    finally:
        if stubbed_folder:
            sys.modules.pop("folder_paths", None)
        if stubbed_server:
            sys.modules.pop("server", None)


runner = _load_builder_runner()


class FakeModel:
    def __init__(self, token_count=100, context=4096):
        self.token_count = token_count
        self.context = context

    def tokenize(self, data):
        return list(range(self.token_count))

    def n_ctx(self):
        return self.context


class FakeLocalLlm:
    MISSING_MODEL_OPTION = "missing"

    def __init__(self, model):
        self.model = model
        self.unloaded = 0
        self.pipeline_calls = []

    def _resolve_dropdown_path(self, value, missing):
        return f"/fake/{value}"

    def _load_gguf_model(self, **kwargs):
        return self.model

    def _unload_gguf_model(self, **kwargs):
        self.unloaded += 1

    def _run_gguf_text_pipeline(self, **kwargs):
        self.pipeline_calls.append(kwargs)
        return '{"cut_ids": []}'


class PreflightMeasurementTests(unittest.TestCase):
    def test_lm_studio_uses_the_conservative_estimate_and_context_limit(self):
        measurement = runner.measure_builder_prompt(
            {"text_runner": "lm_studio", "lmstudio_context_limit": 4096},
            "x" * 3000,
            1000,
        )
        self.assertEqual(measurement["runner"], "lm_studio")
        self.assertEqual(measurement["measurement_method"], "estimate")
        self.assertEqual(measurement["prompt_tokens"], 1001)
        self.assertEqual(measurement["context_limit"], 4096)
        self.assertEqual(measurement["response_json_tokens"], 1000)
        self.assertEqual(measurement["reasoning_reserve_tokens"], 0)
        self.assertEqual(measurement["required_output_tokens"], 1000)
        self.assertTrue(measurement["fits"])

    def test_prompt_budget_overflow_is_measured_before_any_request(self):
        with self.assertRaises(runner.BuilderContextOverflow) as caught:
            runner.measure_builder_prompt(
                {"text_runner": "lm_studio", "lmstudio_context_limit": 1024},
                "x" * 3000,
                1000,
            )
        error = caught.exception
        self.assertEqual(error.prompt_tokens, 1001)
        self.assertEqual(error.required_output_tokens, 1000)
        self.assertEqual(error.context_limit, 1024)
        self.assertEqual(error.measurement_method, "estimate")

    def test_response_budget_overflow_names_the_required_budget(self):
        with self.assertRaises(runner.BuilderContextOverflow) as caught:
            runner.measure_builder_prompt(
                {"text_runner": "lm_studio", "lmstudio_context_limit": 4096},
                "x" * 300,
                5000,
            )
        self.assertEqual(caught.exception.required_output_tokens, 5000)
        self.assertIn("response budget", str(caught.exception))

    def test_exact_gguf_tokenizer_path_is_used(self):
        llm = FakeLocalLlm(FakeModel(token_count=200, context=4096))
        payload = {"text_runner": "builtin", "model_file": "fake.gguf", "n_ctx": 4096}
        with patch.object(runner, "_builder_local_llm", return_value=llm):
            with patch.object(runner, "_builder_local_model_file", return_value="fake.gguf"):
                measurement = runner.measure_builder_prompt(payload, "prompt text", 1000)
        self.assertEqual(measurement["measurement_method"], "tokenizer")
        self.assertEqual(measurement["prompt_tokens"], 200)
        self.assertEqual(measurement["context_limit"], 4096)
        self.assertEqual(measurement["reasoning_reserve_tokens"], 0)
        self.assertEqual(measurement["required_output_tokens"], 1000)
        self.assertEqual(llm.unloaded, 1)

    def test_gguf_overflow_is_measured_without_running_generation(self):
        llm = FakeLocalLlm(FakeModel(token_count=5000, context=4096))
        payload = {"text_runner": "builtin", "model_file": "fake.gguf", "n_ctx": 4096}
        with patch.object(runner, "_builder_local_llm", return_value=llm):
            with patch.object(runner, "_builder_local_model_file", return_value="fake.gguf"):
                with self.assertRaises(runner.BuilderContextOverflow):
                    runner.measure_builder_prompt(payload, "prompt text", 1000)
        self.assertEqual(llm.pipeline_calls, [])
        self.assertEqual(llm.unloaded, 1)

    def test_owned_server_output_limit_is_a_preflight_overflow(self):
        reserve = runner.OWN_SERVER_REASONING_RESERVE_TOKENS
        with self.assertRaises(runner.BuilderContextOverflow) as caught:
            runner.measure_builder_prompt(
                {
                    "text_runner": "own_server",
                    "own_server_url": "http://localhost:8000/v1",
                    "own_server_model": "model",
                    "own_server_output_token_limit": 100,
                },
                "prompt",
                500,
            )
        self.assertEqual(caught.exception.output_limit, 100)
        self.assertEqual(caught.exception.response_json_tokens, 500)
        self.assertEqual(caught.exception.reasoning_reserve_tokens, reserve)
        self.assertEqual(caught.exception.required_output_tokens, 500 + reserve)

    def test_own_server_measurement_reports_exact_json_and_reasoning_reserve(self):
        reserve = runner.OWN_SERVER_REASONING_RESERVE_TOKENS
        measurement = runner.measure_builder_prompt(
            {
                "text_runner": "own_server",
                "own_server_url": "http://localhost:8000/v1",
                "own_server_model": "model",
                "own_server_output_token_limit": 50000,
            },
            "prompt",
            700,
        )
        self.assertEqual(measurement["runner"], "own_server")
        self.assertEqual(measurement["response_json_tokens"], 700)
        self.assertEqual(measurement["reasoning_reserve_tokens"], reserve)
        self.assertEqual(measurement["required_output_tokens"], 700 + reserve)

    def test_reasoning_reserve_is_only_applied_to_own_server(self):
        reserve = runner.OWN_SERVER_REASONING_RESERVE_TOKENS
        self.assertEqual(reserve, 32768)
        self.assertEqual(
            runner.planner_runner_budget({"text_runner": "own_server"}, 700),
            {
                "runner": "own_server",
                "response_json_tokens": 700,
                "reasoning_reserve_tokens": reserve,
                "required_output_tokens": 700 + reserve,
            },
        )
        for runner_name in ("lm_studio", "llm_api", "builtin", "qwen_local"):
            budget = runner.planner_runner_budget({"text_runner": runner_name}, 700)
            self.assertEqual(budget["response_json_tokens"], 700)
            self.assertEqual(budget["reasoning_reserve_tokens"], 0)
            self.assertEqual(budget["required_output_tokens"], 700)

    def test_hosted_api_estimates_without_an_invented_context_limit(self):
        measurement = runner.measure_builder_prompt({"text_runner": "llm_api"}, "x" * 300, 1000)
        self.assertEqual(measurement["measurement_method"], "estimate")
        self.assertIsNone(measurement["context_limit"])
        self.assertIsNone(measurement["output_limit"])


class PreflightRequestTests(unittest.TestCase):
    def test_lm_studio_request_is_single_and_uses_the_required_budget(self):
        text = '{"cut_ids": []}'
        payload = {"text_runner": "lm_studio", "lmstudio_context_limit": 4096}
        with patch.object(runner, "_run_lm_studio_text", return_value=text) as call:
            result, info = runner.run_builder_text_llm_preflighted(payload, "x" * 30, 500)
        self.assertEqual(call.call_count, 1)
        self.assertEqual(call.call_args.kwargs["max_new_tokens"], 500)
        self.assertEqual(result, text)
        self.assertEqual(info["measurement"]["required_output_tokens"], 500)

    def test_lm_studio_overflow_makes_zero_runner_calls(self):
        payload = {"text_runner": "lm_studio", "lmstudio_context_limit": 512}
        with patch.object(runner, "_run_lm_studio_text") as call:
            with self.assertRaises(runner.BuilderContextOverflow):
                runner.run_builder_text_llm_preflighted(payload, "x" * 3000, 2000)
        self.assertEqual(call.call_count, 0)

    def test_owned_server_provider_overflow_is_surfaced_without_retry(self):
        payload = {
            "text_runner": "own_server",
            "own_server_url": "http://localhost:8000/v1",
            "own_server_model": "model",
            "own_server_output_token_limit": 50000,
        }
        with patch.object(
            runner,
            "_own_server_request_json",
            side_effect=RuntimeError("max_tokens exceeds the context; at most 100 here"),
        ) as request:
            with self.assertRaises(RuntimeError):
                runner.run_builder_text_llm_preflighted(payload, "prompt", 500)
        self.assertEqual(request.call_count, 1)

    def test_hosted_api_receives_the_measured_required_budget(self):
        text = '{"cut_ids": []}'
        payload = {"text_runner": "llm_api", "llm_api_key": "key", "llm_api_provider": "openai", "llm_api_model": "m"}
        with patch.object(runner, "_run_llm_api_text", return_value=(text, {})) as call:
            runner.run_builder_text_llm_preflighted(payload, "prompt", 777)
        self.assertEqual(call.call_count, 1)
        self.assertEqual(call.call_args.kwargs["max_new_tokens"], 777)

    def test_own_server_compatibility_retry_is_disabled_in_strict_mode(self):
        payload = {
            "text_runner": "own_server",
            "own_server_url": "http://localhost:8000/v1",
            "own_server_model": "model",
            "own_server_output_token_limit": 50000,
        }
        with patch.object(
            runner,
            "_own_server_request_json",
            side_effect=RuntimeError("max_tokens unknown/unsupported 400"),
        ) as request:
            with self.assertRaises(RuntimeError):
                runner.run_builder_text_llm_preflighted(payload, "prompt", 500)
        self.assertEqual(request.call_count, 1)

    def test_hosted_api_provider_error_has_no_second_request(self):
        payload = {"text_runner": "llm_api", "llm_api_key": "key", "llm_api_provider": "openai", "llm_api_model": "m"}
        with patch.object(runner, "_run_llm_api_text", side_effect=RuntimeError("provider overflow")) as call:
            with self.assertRaises(RuntimeError):
                runner.run_builder_text_llm_preflighted(payload, "prompt", 500)
        self.assertEqual(call.call_count, 1)

    def test_own_server_strict_request_sends_the_json_budget_plus_reasoning_reserve(self):
        reserve = runner.OWN_SERVER_REASONING_RESERVE_TOKENS
        payload = {
            "text_runner": "own_server",
            "own_server_url": "http://localhost:8000/v1",
            "own_server_model": "model",
            "own_server_output_token_limit": 50000,
        }
        response = {"choices": [{"message": {"content": '{"cut_ids": []}'}}]}
        with patch.object(runner, "_own_server_request_json", return_value=response) as request:
            text, info = runner.run_builder_text_llm_preflighted(payload, "prompt", 777)
        self.assertEqual(request.call_count, 1)
        self.assertEqual(request.call_args.kwargs["body"]["max_tokens"], 777 + reserve)
        self.assertEqual(text, '{"cut_ids": []}')
        self.assertEqual(info["measurement"]["response_json_tokens"], 777)
        self.assertEqual(info["measurement"]["reasoning_reserve_tokens"], reserve)
        self.assertEqual(info["measurement"]["required_output_tokens"], 777 + reserve)

    def test_own_server_output_limit_below_the_reserved_total_makes_zero_requests(self):
        payload = {
            "text_runner": "own_server",
            "own_server_url": "http://localhost:8000/v1",
            "own_server_model": "model",
            "own_server_output_token_limit": 700 + runner.OWN_SERVER_REASONING_RESERVE_TOKENS - 1,
        }
        with patch.object(runner, "_own_server_request_json") as request:
            with self.assertRaises(runner.BuilderContextOverflow):
                runner.run_builder_text_llm_preflighted(payload, "prompt", 700)
        self.assertEqual(request.call_count, 0)

    def test_own_server_budget_is_never_lowered_to_the_configured_output_limit(self):
        reserve = runner.OWN_SERVER_REASONING_RESERVE_TOKENS
        payload = {
            "text_runner": "own_server",
            "own_server_url": "http://localhost:8000/v1",
            "own_server_model": "model",
            "own_server_output_token_limit": 777 + reserve + 5000,
        }
        response = {"choices": [{"message": {"content": '{"cut_ids": []}'}}]}
        with patch.object(runner, "_own_server_request_json", return_value=response) as request:
            runner.run_builder_text_llm_preflighted(payload, "prompt", 777)
        self.assertEqual(request.call_count, 1)
        self.assertEqual(request.call_args.kwargs["body"]["max_tokens"], 777 + reserve)

    def test_hosted_provider_receives_max_tokens_from_the_runner(self):
        calls = []

        class FakeMulti:
            def generate_text(self, **kwargs):
                calls.append(kwargs)
                return ('text', 'openai', 'm', 'ok', None)

        fake_api = types.ModuleType(runner.__package__ + ".api")
        fake_api.VRGDG_LLM_Multi = FakeMulti
        with patch.dict(sys.modules, {fake_api.__name__: fake_api}):
            text, info = runner._run_llm_api_text(
                {"llm_api_key": "key", "llm_api_provider": "openai", "llm_api_model": "m"},
                "prompt",
                max_new_tokens=777,
            )
        self.assertEqual(text, "text")
        self.assertEqual(calls[0]["max_tokens"], 777)
        self.assertEqual(info["used_provider"], "openai")

    def test_gguf_pipeline_receives_the_exact_required_budget_once(self):
        llm = FakeLocalLlm(FakeModel(token_count=100, context=4096))
        payload = {"text_runner": "builtin", "model_file": "fake.gguf", "n_ctx": 4096}
        with patch.object(runner, "_builder_local_llm", return_value=llm):
            with patch.object(runner, "_builder_local_model_file", return_value="fake.gguf"):
                text, info = runner.run_builder_text_llm_preflighted(payload, "prompt", 700)
        self.assertEqual(len(llm.pipeline_calls), 1)
        self.assertEqual(llm.pipeline_calls[0]["max_new_tokens"], 700)
        self.assertIn('"cut_ids"', text)
        self.assertEqual(info["measurement"]["measurement_method"], "tokenizer")
        self.assertEqual(llm.unloaded, 1)


class OwnServerToolCallTests(unittest.TestCase):
    """Strict own_server planning uses a required function call, not response_format."""

    SCHEMA = {
        "type": "object",
        "additionalProperties": False,
        "required": ["cut_ids"],
        "properties": {"cut_ids": {"type": "array", "items": {"type": "string"}}},
    }
    TOOL = runner.OWN_SERVER_PLANNER_TOOL_NAME

    def payload(self, output_limit=60000):
        return {
            "text_runner": "own_server",
            "own_server_url": "http://localhost:8000/v1",
            "own_server_model": "model",
            "own_server_output_token_limit": output_limit,
        }

    def tool_response(self, arguments, name=None, content=None):
        return {
            "choices": [{
                "message": {
                    "content": content,
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": name or self.TOOL, "arguments": arguments},
                    }],
                },
            }],
        }

    def test_request_carries_the_required_tool_and_no_response_format(self):
        response = self.tool_response('{"cut_ids": []}')
        with patch.object(runner, "_own_server_request_json", return_value=response) as request:
            text, info = runner.run_builder_text_llm_preflighted(
                self.payload(), "prompt", 700, json_schema=self.SCHEMA,
            )
        body = request.call_args.kwargs["body"]
        self.assertEqual(request.call_count, 1)
        self.assertEqual(body["tools"], [{
            "type": "function",
            "function": {
                "name": self.TOOL,
                "description": runner.OWN_SERVER_PLANNER_TOOL_DESCRIPTION,
                "parameters": self.SCHEMA,
            },
        }])
        self.assertEqual(body["tool_choice"], {"type": "function", "function": {"name": self.TOOL}})
        self.assertNotIn("response_format", body)
        self.assertEqual(body["max_tokens"], 700 + runner.OWN_SERVER_REASONING_RESERVE_TOKENS)
        self.assertEqual(text, '{"cut_ids": []}')
        self.assertEqual(info["response_mode"], "tool_call")
        self.assertEqual(info["tool_name"], self.TOOL)

    def test_tool_call_arguments_string_is_returned_for_strict_parsing(self):
        response = self.tool_response('{"cut_ids":["cut_000000000001"]}')
        with patch.object(runner, "_own_server_request_json", return_value=response):
            text, _info = runner.run_builder_text_llm_preflighted(
                self.payload(), "prompt", 100, json_schema=self.SCHEMA,
            )
        self.assertEqual(text, '{"cut_ids":["cut_000000000001"]}')

    def test_legacy_function_call_with_null_content_is_accepted(self):
        response = {
            "choices": [{
                "message": {
                    "content": None,
                    "function_call": {"name": self.TOOL, "arguments": '{"cut_ids": []}'},
                },
            }],
        }
        with patch.object(runner, "_own_server_request_json", return_value=response) as request:
            text, _info = runner.run_builder_text_llm_preflighted(
                self.payload(), "prompt", 100, json_schema=self.SCHEMA,
            )
        self.assertEqual(request.call_count, 1)
        self.assertEqual(text, '{"cut_ids": []}')

    def test_object_arguments_are_serialized_as_compact_json(self):
        response = self.tool_response({"cut_ids": []})
        with patch.object(runner, "_own_server_request_json", return_value=response):
            text, _info = runner.run_builder_text_llm_preflighted(
                self.payload(), "prompt", 100, json_schema=self.SCHEMA,
            )
        self.assertEqual(text, '{"cut_ids":[]}')

    def test_identical_duplicate_calls_are_tolerated(self):
        call = {"function": {"name": self.TOOL, "arguments": '{"cut_ids": []}'}}
        response = {"choices": [{"message": {"content": None, "tool_calls": [call, dict(call)]}}]}
        with patch.object(runner, "_own_server_request_json", return_value=response):
            text, _info = runner.run_builder_text_llm_preflighted(
                self.payload(), "prompt", 100, json_schema=self.SCHEMA,
            )
        self.assertEqual(text, '{"cut_ids": []}')

    def test_wrong_tool_name_is_a_clear_error(self):
        response = self.tool_response('{"cut_ids": []}', name="other_tool")
        with patch.object(runner, "_own_server_request_json", return_value=response) as request:
            with self.assertRaises(runner.OwnServerToolCallError) as caught:
                runner.run_builder_text_llm_preflighted(self.payload(), "prompt", 100, json_schema=self.SCHEMA)
        self.assertEqual(request.call_count, 1)
        self.assertIn("wrong function", str(caught.exception))
        self.assertIn("other_tool", str(caught.exception))

    def test_missing_tool_call_does_not_fall_back_to_content(self):
        response = {"choices": [{"message": {"content": '{"cut_ids": []}'}}]}
        with patch.object(runner, "_own_server_request_json", return_value=response) as request:
            with self.assertRaises(runner.OwnServerToolCallError) as caught:
                runner.run_builder_text_llm_preflighted(self.payload(), "prompt", 100, json_schema=self.SCHEMA)
        self.assertEqual(request.call_count, 1)
        self.assertIn("no function call", str(caught.exception))

    def test_multiple_conflicting_tool_calls_are_rejected(self):
        response = {"choices": [{"message": {"content": None, "tool_calls": [
            {"function": {"name": self.TOOL, "arguments": '{"cut_ids": []}'}},
            {"function": {"name": self.TOOL, "arguments": '{"cut_ids":["cut_000000000001"]}'}},
        ]}}]}
        with patch.object(runner, "_own_server_request_json", return_value=response) as request:
            with self.assertRaises(runner.OwnServerToolCallError) as caught:
                runner.run_builder_text_llm_preflighted(self.payload(), "prompt", 100, json_schema=self.SCHEMA)
        self.assertEqual(request.call_count, 1)
        self.assertIn("conflicting", str(caught.exception))

    def test_malformed_json_arguments_are_rejected(self):
        response = self.tool_response('{"cut_ids": [')
        with patch.object(runner, "_own_server_request_json", return_value=response) as request:
            with self.assertRaises(runner.OwnServerToolCallError) as caught:
                runner.run_builder_text_llm_preflighted(self.payload(), "prompt", 100, json_schema=self.SCHEMA)
        self.assertEqual(request.call_count, 1)
        self.assertIn("not valid JSON", str(caught.exception))

    def test_empty_arguments_are_rejected(self):
        response = self.tool_response("   ")
        with patch.object(runner, "_own_server_request_json", return_value=response):
            with self.assertRaises(runner.OwnServerToolCallError):
                runner.run_builder_text_llm_preflighted(self.payload(), "prompt", 100, json_schema=self.SCHEMA)

    def test_non_planner_own_server_request_stays_text_only(self):
        response = {"choices": [{"message": {"content": "plain reply"}}]}
        with patch.object(runner, "_own_server_request_json", return_value=response) as request:
            text, info = runner.run_builder_text_llm_preflighted(self.payload(), "prompt", 100)
        body = request.call_args.kwargs["body"]
        self.assertNotIn("tools", body)
        self.assertNotIn("tool_choice", body)
        self.assertNotIn("response_format", body)
        self.assertEqual(text, "plain reply")
        self.assertNotIn("response_mode", info)


if __name__ == "__main__":
    unittest.main()
