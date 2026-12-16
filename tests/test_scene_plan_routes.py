"""Planner route registration, async offload, preview/alternative/apply contracts and guards."""

import asyncio
import concurrent.futures
import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from aiohttp import web

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
TESTS = ROOT / "tests"
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))

import scene_plan_fixtures as fx  # noqa: E402
from builder import scene_plan_routes as routes  # noqa: E402
from builder import scene_plan_snapshot as contracts  # noqa: E402
from builder import scene_plan_store as store  # noqa: E402
from builder import timing_stems  # noqa: E402


class FakeRoutes:
    def __init__(self):
        self.handlers = {}

    def post(self, path):
        def decorator(function):
            self.handlers[path] = function
            return function

        return decorator


class FakeServer:
    def __init__(self):
        self.routes = FakeRoutes()


class RouteRegistrationTests(unittest.IsolatedAsyncioTestCase):
    def test_routes_are_registered_once_on_the_existing_namespace(self):
        server = FakeServer()
        routes.register_scene_plan_routes(server)
        registered = set(server.routes.handlers)
        self.assertEqual(registered, {routes.ROUTE_PREFIX + suffix for suffix in routes.ROUTES})
        routes.register_scene_plan_routes(server)
        self.assertEqual(len(server.routes.handlers), 7)
        for path in registered:
            self.assertTrue(path.startswith("/vrgdg/music_builder/timing_stems/planner"))
            self.assertEqual(server.routes.handlers[path].__name__.startswith("vrgdg_scene_planner_"), True)

    def test_builder_routes_registers_the_planner_once(self):
        source = (ROOT / "builder" / "routes.py").read_text(encoding="utf-8")
        self.assertIn("from .scene_plan_routes import register_scene_plan_routes", source)
        self.assertIn("register_scene_plan_routes(server_instance)", source)

    async def test_every_handler_offloads_to_thread_and_wraps_success(self):
        server = FakeServer()
        routes.register_scene_plan_routes(server)
        handler = server.routes.handlers[routes.ROUTE_PREFIX + "/state"]

        class Request:
            async def json(self):
                return {"project_folder": "/tmp/project"}

        async def fake_thread(operation, payload):
            self.assertEqual(operation, routes.state_operation)
            self.assertEqual(payload["project_folder"], "/tmp/project")
            return {"snapshot_ready": True}

        with patch.object(routes.asyncio, "to_thread", side_effect=fake_thread) as offload:
            response = await handler(Request())
        self.assertEqual(offload.call_count, 1)
        self.assertEqual(response.status, 200)
        body = json.loads(response.text)
        self.assertTrue(body["ok"])
        self.assertTrue(body["snapshot_ready"])

    async def test_errors_use_stable_codes_and_sanitized_messages(self):
        server = FakeServer()
        routes.register_scene_plan_routes(server)
        handler = server.routes.handlers[routes.ROUTE_PREFIX + "/plan"]

        class Request:
            async def json(self):
                return {"project_folder": "/tmp/project", "llm_api_key": "sk-secret-value"}

        with patch.object(
            routes.asyncio,
            "to_thread",
            side_effect=contracts.ScenePlanError("PLAN_STALE", "plan changed with sk-secret-value", field="plan_hash"),
        ):
            response = await handler(Request())
        self.assertEqual(response.status, 409)
        body = json.loads(response.text)
        self.assertEqual(body["code"], "PLAN_STALE")
        self.assertEqual(body["details"]["field"], "plan_hash")
        self.assertNotIn("sk-secret-value", body["error"])

        with patch.object(routes.asyncio, "to_thread", side_effect=RuntimeError("provider sk-secret-value")):
            response = await handler(Request())
        self.assertEqual(response.status, 500)
        body = json.loads(response.text)
        self.assertEqual(body["code"], "INTERNAL_ERROR")
        self.assertNotIn("sk-secret-value", body["error"])


class PlannerRouteFlowTests(unittest.TestCase):
    CUT_SECONDS = [3.2, 5.9, 8.7, 12.2]

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        info = fx.make_approved_project(self._tmp.name, fx.basic_song(), duration_seconds=20.0)
        self.project = info["project"]
        self.main_audio = info["main_audio"]
        self.stem = info["stem"]
        self.approval = info["approval"]
        fx.update_session(
            self.project,
            timing_stem_settings={"sceneLengthSettings": fx.settings()},
            timeline_markers=[],
            segments=[],
            builder_save_revision=1,
        )
        self.snapshot = store.load_planned_source(self.project)
        audio = self.snapshot["audio"]
        store.save_beat_cache(self.project, {
            "schema_version": 1,
            "audio_sha256": audio["content_sha256"],
            "duration_us": audio["duration_us"],
            "beats_us": [3_000_000],
            "tempo_bpm": 120.0,
            "source": "test",
            "created_at_ms": 1760000000000,
        })
        self.runner_calls = []
        runner_patch = patch.object(routes, "_build_runner_payload", return_value={"text_runner": "fake"})
        runner_patch.start()
        self.addCleanup(runner_patch.stop)

    def fake_request(self, catalog, text=None):
        self.runner_calls.append(catalog.get("catalog_hash"))
        selection = fx.selection(fx.cut_ids_at_seconds(catalog, self.CUT_SECONDS))
        return {
            "selection": selection,
            "response_sha256": "r" * 64,
            "measurement": {"prompt_tokens": 123, "measurement_method": "fake"},
            "runner": {"runner": "fake", "used_model": "fake.gguf"},
        }

    def plan(self, guidance="", use_beats=True):
        with patch.object(routes, "_request_plan", side_effect=lambda payload, prompt, required, catalog: self.fake_request(catalog)):
            return routes.plan_operation({
                "project_folder": self.project,
                "expected_save_revision": 1,
                "guidance": guidance,
                "use_beats": use_beats,
            })

    def plan_payload(self, plan, **extra):
        values = {
            "project_folder": self.project,
            "plan_id": plan["plan_id"],
            "plan_hash": plan["hashes"]["plan_hash"],
            "source_snapshot_hash": plan["hashes"]["source_snapshot_hash"],
            "planning_input_hash": plan["hashes"]["planning_input_hash"],
            "expected_save_revision": store.session_save_revision(store.read_builder_session(self.project)),
            "confirm": True,
        }
        values.update(extra)
        return values

    def protected_bytes(self):
        paths = [
            self.approval["srt_path"],
            self.approval["word_snapshot_path"],
            self.stem["file_path"],
            self.main_audio,
            os.path.join(self.project, "vrgdg_builder_session.json"),
            os.path.join(self.project, "builder_segments.srt"),
        ]
        return {path: open(path, "rb").read() for path in paths if os.path.isfile(path)}

    def test_narrative_scenes_can_span_the_song_without_changing_traditional_settings(self):
        before = self.protected_bytes()
        for options in ({}, {"pacing_target_us": 18_000_000}):
            with patch.object(routes, "_request_plan", return_value={"selection": {"cut_ids": []}}) as request:
                report = routes.plan_operation({"project_folder": self.project, "expected_save_revision": 1,
                                                "narrative_scenes": True, "use_beats": False, **options})
                if not options:
                    self.assertTrue(request.call_args.args[-1]["narrative_scenes"])
                    self.assertNotIn("hard maximum", str(request.call_args.args[1]))
            plan = report["plan"]
            self.assertEqual(len(plan["compiled"]["scenes"]), 1)
            self.assertEqual(plan["compiled"]["scenes"][0]["end_us"], 20_000_000)
            preview = routes.apply_preview_operation(self.plan_payload(plan, use_beats=False))
            self.assertEqual(preview["scene_count"], 1)
            applied = routes.apply_operation(self.plan_payload(plan, use_beats=False))
            self.assertEqual(applied["scene_count"], 1)
            self.assertEqual(len(applied["scenes"][0]["scene_plan"]["source_fragments"]), 4)
            self.assertEqual(self.protected_bytes(), before)

    def test_whole_srt_preview_replaces_grouping_without_rewriting_source_or_session(self):
        before = self.protected_bytes()
        with patch.object(routes, "_request_plan", side_effect=AssertionError("unexpected LLM")):
            report = routes.plan_operation({"project_folder": self.project, "expected_save_revision": 1,
                                            "whole_cues": True, "fewest_scenes": True, "use_beats": False})
        scenes = report["plan"]["compiled"]["scenes"]
        self.assertEqual(scenes[0]["start_us"], 0)
        self.assertEqual(scenes[-1]["end_us"], 20000000)
        fragments = [f for scene in scenes for f in scene["source_fragments"]]
        self.assertEqual(len(fragments), 4)
        self.assertTrue(all(f["kind"] == "whole" for f in fragments))
        preview = routes.apply_preview_operation(self.plan_payload(report["plan"], use_beats=False))
        self.assertEqual(preview["scene_count"], len(scenes))
        self.assertEqual(self.protected_bytes(), before)

    def test_whole_cues_exclude_word_gaps_and_reject_excessive_durations(self):
        source = {"cues": [{"start_us": 10, "end_us": 50}]}
        catalog = {"cuts": [{"time_us": v} for v in (10, 25, 50)], "settings": {"hard_max_us": 40}, "duration_us": 60}
        self.assertEqual([c["time_us"] for c in routes._whole_cue_choices(source, catalog)["cuts"]], [10, 50])
        catalog["settings"]["hard_max_us"] = 39
        with self.assertRaises(contracts.ScenePlanError):
            routes._whole_cue_choices(source, catalog)

    def test_state_exposes_approved_words_only_when_explicitly_requested(self):
        before = self.protected_bytes()
        ordinary = routes.state_operation({"project_folder": self.project})
        self.assertNotIn("source", ordinary)
        result = routes.state_operation({"project_folder": self.project, "include_source": True})
        self.assertTrue(result["snapshot_ready"])
        self.assertEqual(result["source"], self.snapshot)
        self.assertEqual(result["source_snapshot_hash"], contracts.source_snapshot_hash(self.snapshot))
        self.assertTrue(result["source"]["cues"][0]["words"])
        self.assertEqual(self.protected_bytes(), before)

    def test_state_plan_alternatives_and_apply_preview_flow(self):
        initial = routes.state_operation({"project_folder": self.project})
        self.assertTrue(initial["snapshot_ready"])
        self.assertTrue(initial["approval"]["has_word_snapshot"])
        self.assertIsNone(initial["current_plan"])
        self.assertEqual(initial["beats"]["beat_status"], "cached")

        report = self.plan(guidance="keep the chorus in one shot")
        plan = report["plan"]
        self.assertEqual(report["revision"], 1)
        self.assertEqual(report["scene_count"], 5)
        self.assertEqual(store.load_plan_index(self.project)["current_plan_id"], plan["plan_id"])
        self.assertTrue(os.path.isfile(store._plan_file_path(self.project, plan["plan_id"])))
        self.assertTrue(report["response_sha256"])
        self.assertNotIn("response_excerpt", report)  # routes return no raw response

        state = routes.state_operation({"project_folder": self.project})
        self.assertEqual(state["current_plan"]["plan_id"], plan["plan_id"])
        self.assertEqual(state["current_plan"]["freshness"]["status"], "fresh")
        self.assertEqual(state["current_plan"]["status"], "fresh")

        # Soft Timeline Notes drift stays visible without changing the plan status or blocking apply.
        fx.update_session(self.project, timeline_markers=[{"label": "chorus", "note": "hold"}])
        soft_state = routes.state_operation({"project_folder": self.project})
        self.assertEqual(soft_state["current_plan"]["freshness"]["status"], "fresh")
        self.assertIn("timeline_notes", [item["field"] for item in soft_state["current_plan"]["freshness"]["soft_changes"]])

        alternatives = routes.alternatives_operation({
            "project_folder": self.project,
            "plan_id": plan["plan_id"],
            "boundary_index": 1,
        })
        self.assertEqual(alternatives["plan_id"], plan["plan_id"])
        self.assertTrue(alternatives["alternatives"])
        self.assertTrue(any(item["valid"] for item in alternatives["alternatives"]))
        self.assertEqual(len(self.runner_calls), 1)  # alternatives made no LLM request

        preview = routes.apply_preview_operation({
            "project_folder": self.project,
            "plan_id": plan["plan_id"],
            "expected_save_revision": 1,
        })
        self.assertEqual(preview["scene_count"], 5)
        self.assertEqual(preview["replacement"]["existing_scene_count"], 0)
        self.assertFalse(preview["confirmation"]["required"])
        self.assertEqual(preview["catalog_hash"], plan["planning_input"]["catalog_hash"])

    def test_valid_alternative_creates_a_new_revision_and_invalid_preserves_the_current_plan(self):
        plan = self.plan()["plan"]
        old_index = store.load_plan_index(self.project)
        result = routes.alternative_operation({
            "project_folder": self.project,
            "plan_id": plan["plan_id"],
            "boundary_index": 1,
            "cut_id": fx.cut_id_at_seconds(self._catalog_for(plan), 5.6),
        })
        self.assertEqual(result["revision"], 2)
        self.assertNotEqual(result["plan_hash"], plan["hashes"]["plan_hash"])
        self.assertEqual(store.load_plan_index(self.project)["current_plan_id"], result["plan_id"])
        self.assertEqual(store.load_plan(self.project, plan["plan_id"])["plan_id"], plan["plan_id"])

        before = store.load_plan_index(self.project)
        with self.assertRaises(contracts.ScenePlanError) as caught:
            routes.alternative_operation({
                "project_folder": self.project,
                "plan_id": result["plan_id"],
                "boundary_index": 1,
                "cut_id": "cut_start",
            })
        self.assertEqual(caught.exception.code, "COMPILE_INVALID")
        after = store.load_plan_index(self.project)
        self.assertEqual(before, after)
        self.assertEqual(store.current_plan(self.project)["plan_id"], result["plan_id"])

    def _catalog_for(self, plan):
        from builder import scene_plan_compiler as compiler
        snapshot = store.load_planned_source(self.project)
        settings = plan["planning_input"]["settings"]
        beats = store.load_planning_beats(self.project, analyze=False)["beats_us"]
        return compiler.build_legal_catalog(snapshot, settings, beats, use_beats=plan["planning_input"]["use_beats"])

    def test_apply_returns_compiled_scenes_and_a_token_without_touching_the_session(self):
        plan = self.plan()["plan"]
        before = self.protected_bytes()
        response = routes.apply_operation(self.plan_payload(plan))
        self.assertEqual(response["scene_count"], 5)
        self.assertEqual(response["scenes"][0]["source"], "scene_plan")
        self.assertEqual(response["scenes"][0]["lyric_performance_mode"], "cue_map")
        self.assertFalse(response["scenes"][0]["lyric_shot_word_timing_enabled"])
        self.assertNotIn("intent", response["scenes"][0])
        self.assertNotIn("rationale", response["scenes"][0])
        self.assertNotIn("intent", response["scenes"][0]["scene_plan"])
        self.assertNotIn("rationale", response["scenes"][0]["scene_plan"])
        self.assertEqual(response["scenes"][0]["scene_plan"]["plan_id"], plan["plan_id"])
        token_path = os.path.join(store._tokens_folder(self.project), f"{response['apply_token']}.json")
        self.assertTrue(os.path.isfile(token_path))
        self.assertEqual(store.session_save_revision(store.read_builder_session(self.project)), 1)
        for path, data in before.items():
            self.assertEqual(open(path, "rb").read(), data, path)

    def test_replacement_confirmation_requires_acknowledgement_and_preview_counts_records(self):
        plan = self.plan()["plan"]
        fx.update_session(
            self.project,
            builder_save_revision=2,
            segments=[{
                "id": "seg_old",
                "start": 0,
                "end": 2,
                "i2v_prompt": "old prompt",
                "video_path": "/tmp/old.mp4",
                "minimax_h3_draft": {"id": "draft-1"},
            }],
            overlay_segments=[{"id": "overlay-1", "label": "logo"}],
        )
        preview = routes.apply_preview_operation({
            "project_folder": self.project,
            "plan_id": plan["plan_id"],
            "expected_save_revision": 2,
        })
        replacement = preview["replacement"]
        self.assertEqual(replacement["existing_scene_count"], 1)
        self.assertEqual(replacement["populated_scene_count"], 1)
        self.assertEqual(replacement["rendered_video_count"], 1)
        self.assertEqual(replacement["active_draft_count"], 1)
        self.assertEqual(replacement["overlay_count"], 1)
        self.assertTrue(preview["confirmation"]["required"])
        self.assertTrue(preview["confirmation"]["acknowledge_replace"])
        self.assertTrue(preview["confirmation"]["acknowledge_overlays"])

        with self.assertRaises(contracts.ScenePlanError) as caught:
            routes.apply_operation(self.plan_payload(plan, expected_save_revision=2, confirm=True, acknowledge_replace=False))
        self.assertEqual(caught.exception.code, "APPLY_CONFIRMATION_REQUIRED")
        with self.assertRaises(contracts.ScenePlanError) as caught:
            routes.apply_operation(self.plan_payload(plan, expected_save_revision=2, confirm=True, acknowledge_replace=True, acknowledge_overlays=False))
        self.assertEqual(caught.exception.code, "APPLY_CONFIRMATION_REQUIRED")
        self.assertIn("acknowledge_overlays", caught.exception.details["required"])
        response = routes.apply_operation(self.plan_payload(plan, expected_save_revision=2, confirm=True, acknowledge_replace=True, acknowledge_overlays=True))
        self.assertEqual(response["replacement"]["existing_scene_count"], 1)
        self.assertEqual(response["overlays_to_clear"], 1)
        self.assertTrue(os.path.isfile(os.path.join(store._tokens_folder(self.project), f"{response['apply_token']}.json")))

    def test_current_guidance_and_beat_toggle_are_not_substituted_from_the_plan(self):
        plan = self.plan(guidance="original")["plan"]
        state = routes.state_operation({
            "project_folder": self.project,
            "guidance": "changed",
            "use_beats": True,
        })
        self.assertEqual(state["current_plan"]["freshness"]["status"], "fresh")
        self.assertIn("guidance", [item["field"] for item in state["current_plan"]["freshness"]["soft_changes"]])

        toggled = routes.state_operation({
            "project_folder": self.project,
            "guidance": "original",
            "use_beats": False,
        })
        self.assertEqual(toggled["current_plan"]["freshness"]["status"], "stale")
        self.assertIn("use_beats", [item["field"] for item in toggled["current_plan"]["freshness"]["hard_changes"]])

        with self.assertRaises(contracts.ScenePlanError) as caught:
            routes.apply_preview_operation({
                "project_folder": self.project,
                "plan_id": plan["plan_id"],
                "expected_save_revision": 1,
                "guidance": "original",
                "use_beats": False,
            })
        self.assertEqual(caught.exception.code, "PLAN_STALE")
        with self.assertRaises(contracts.ScenePlanError) as caught:
            routes.apply_operation(self.plan_payload(plan, guidance="original", use_beats=False))
        self.assertEqual(caught.exception.code, "PLAN_STALE")

    def test_source_and_session_errors_are_stable_codes(self):
        # A stale approval blocks state and planning.
        manifest = timing_stems.load_manifest(self.project)
        manifest["approval"]["stale"] = True
        manifest["approval"]["stale_reason"] = "stem changed"
        timing_stems._save_manifest(self.project, manifest)
        state = routes.state_operation({"project_folder": self.project})
        self.assertFalse(state["snapshot_ready"])
        self.assertEqual(state["blocking_reason"]["code"], "APPROVAL_STALE")

        # A legacy approval has no word snapshot and asks for re-approval.
        manifest = timing_stems.load_manifest(self.project)
        manifest["approval"].pop("stale", None)
        manifest["approval"].pop("word_snapshot_path", None)
        manifest["approval"].pop("word_snapshot_sha256", None)
        timing_stems._save_manifest(self.project, manifest)
        state = routes.state_operation({"project_folder": self.project})
        self.assertEqual(state["blocking_reason"]["code"], "APPROVAL_SNAPSHOT_MISSING")
        self.assertIn("re-approve", state["blocking_reason"]["error"].lower())

    def test_plan_response_and_generation_report_json_budget_reasoning_reserve_and_total(self):
        reserve = 32768

        def fake(payload, prompt, required, catalog):
            self.assertEqual(int(required), int(prompt["required_output_tokens"]))
            selection = fx.selection(fx.cut_ids_at_seconds(catalog, self.CUT_SECONDS))
            return {
                "selection": selection,
                "response_sha256": "r" * 64,
                "measurement": {
                    "prompt_tokens": 123,
                    "measurement_method": "fake",
                    "response_json_tokens": int(prompt["required_output_tokens"]),
                    "reasoning_reserve_tokens": reserve,
                    "required_output_tokens": int(prompt["required_output_tokens"]) + reserve,
                },
                "runner": {"runner": "own_server", "used_model": "ergo"},
            }

        with patch.object(routes, "_request_plan", side_effect=fake):
            result = routes.plan_operation({
                "project_folder": self.project,
                "expected_save_revision": 1,
                "guidance": "",
                "use_beats": True,
            })
        self.assertEqual(result["reasoning_reserve_tokens"], reserve)
        self.assertEqual(result["required_output_tokens"], result["response_json_tokens"] + reserve)
        stored = store.load_plan(self.project, result["plan_id"])
        self.assertEqual(stored["generation"]["response_json_tokens"], result["response_json_tokens"])
        self.assertEqual(stored["generation"]["reasoning_reserve_tokens"], reserve)
        self.assertEqual(stored["generation"]["required_output_tokens"], result["required_output_tokens"])

    def test_source_change_during_planning_and_context_overflow_store_no_plan(self):
        def mutate_settings(payload, prompt, required, catalog):
            session = store.read_builder_session(self.project)
            session["timing_stem_settings"] = {"sceneLengthSettings": {"minSeconds": 2, "targetSeconds": 8, "varianceSeconds": 2}}
            fx.update_session(self.project, timing_stem_settings=session["timing_stem_settings"])
            return self.fake_request(catalog)

        with patch.object(routes, "_request_plan", side_effect=mutate_settings):
            with self.assertRaises(contracts.ScenePlanError) as caught:
                routes.plan_operation({"project_folder": self.project, "expected_save_revision": 1})
        self.assertEqual(caught.exception.code, "SOURCE_CHANGED_DURING_PLANNING")
        self.assertEqual(store.load_plan_index(self.project)["plans"], [])

        def overflow(payload, prompt, required, catalog):
            raise contracts.ScenePlanError(
                "CONTEXT_OVERFLOW",
                "measured prompt does not fit",
                prompt_tokens=900,
                required_output_tokens=1200,
                context_limit=1024,
            )

        with patch.object(routes, "_request_plan", side_effect=overflow):
            with self.assertRaises(contracts.ScenePlanError) as caught:
                routes.plan_operation({"project_folder": self.project, "expected_save_revision": 1})
        self.assertEqual(caught.exception.code, "CONTEXT_OVERFLOW")
        self.assertEqual(store.load_plan_index(self.project)["plans"], [])

    def test_duplicate_planning_operations_are_guarded(self):
        started = threading.Event()
        release = threading.Event()

        def blocking(payload, prompt, required, catalog):
            started.set()
            release.wait(3)
            return self.fake_request(catalog)

        with patch.object(routes, "_request_plan", side_effect=blocking):
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(routes.plan_operation, {
                    "project_folder": self.project,
                    "expected_save_revision": 1,
                })
                self.assertTrue(started.wait(3))
                with self.assertRaises(contracts.ScenePlanError) as caught:
                    routes.plan_operation({"project_folder": self.project, "expected_save_revision": 1})
                self.assertEqual(caught.exception.code, "PLANNING_IN_PROGRESS")
                release.set()
                self.assertEqual(future.result(5)["scene_count"], 5)

    def test_plan_and_state_do_not_mutate_protected_sources(self):
        before = self.protected_bytes()
        self.plan()
        routes.state_operation({"project_folder": self.project})
        after = self.protected_bytes()
        self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
