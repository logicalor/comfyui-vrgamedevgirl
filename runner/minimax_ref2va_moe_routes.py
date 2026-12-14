"""Routes for the opt-in experimental MiniMax H3 REF2VA MoE profile.

Everything here is a thin, validated bridge between the Builder and the
isolated ``h3-moe-experiment`` server (port 8190). The FL2V INT8 MoE routes
(``minimax_int8_moe_routes``) and the production w6a8 graphs are untouched;
these routes never fall back to them.
"""

import asyncio
import os

import folder_paths
from aiohttp import web
from server import PromptServer

from . import h3_moe_proxy
from . import h3_moe_shared
from . import minimax_ref2va_moe

_H3_REF2VA_MOE_ROUTES_REGISTERED = False


def _output_root():
    """The production ComfyUI output directory (the isolated output is mounted under it)."""
    return os.path.abspath(folder_paths.get_output_directory())


def _json_error(error, status):
    return web.json_response({"ok": False, "error": str(error)}, status=status)


def _status_for(error):
    return 503 if isinstance(error, h3_moe_proxy.H3MoEUnavailable) else 400


def _render_phase(payload):
    phase = str((payload or {}).get("render_phase") or "full").strip().lower()
    return "draft" if phase == "draft" else "full"


def _build_prompt(payload):
    if _render_phase(payload) == "draft":
        return minimax_ref2va_moe.build_draft_prompt(payload, output_root=_output_root())
    return minimax_ref2va_moe.build_prompt(payload, output_root=_output_root())


def _health():
    report = minimax_ref2va_moe.verify_server()
    try:
        queue = h3_moe_proxy.queue_state()
    except h3_moe_proxy.H3MoEUnavailable:
        queue = {}
    return {
        **report,
        "profile": minimax_ref2va_moe.PROFILE_ID,
        "profile_value": minimax_ref2va_moe.PROFILE_VALUE,
        "label": minimax_ref2va_moe.PROFILE_LABEL,
        "experiment_note": minimax_ref2va_moe.EXPERIMENT_NOTE,
        "queue_running": len(queue.get("queue_running") or []),
        "queue_pending": len(queue.get("queue_pending") or []),
        "output_subfolder": h3_moe_proxy.output_subdir(),
        "experts_dir_mounted": bool(h3_moe_proxy.experts_dir()),
    }


def _queue(payload):
    prompt = payload.get("prompt") if isinstance(payload, dict) else None
    # Refuse anything that is not exactly the experimental graph. The prompt
    # comes back from the build route, so this only catches a caller that edited it.
    # A draft is validated as a Pass 1 preview, so a final graph cannot be queued
    # as a draft (or the other way round).
    if _render_phase(payload) == "draft":
        minimax_ref2va_moe.validate_draft_prompt(prompt)
    else:
        minimax_ref2va_moe.validate_prompt(prompt)
    data = h3_moe_proxy.queue_prompt(prompt, client_id=str((payload or {}).get("client_id") or ""))
    if not str((data or {}).get("prompt_id") or "").strip():
        raise h3_moe_proxy.H3MoEUnavailable(
            "The isolated H3 server accepted the workflow but returned no prompt_id; nothing can be tracked."
        )
    return data


def _history(prompt_id):
    data = h3_moe_proxy.history(prompt_id)
    return h3_moe_shared.annotate_history(
        data, prompt_id, _output_root(), h3_moe_proxy.output_subdir()
    )


def _collect_draft_latent(payload):
    return minimax_ref2va_moe.collect_draft_latent(payload)


def _sync_latents(payload):
    return minimax_ref2va_moe.sync_latents(
        payload, output_root=_output_root(), host_subdir=h3_moe_proxy.output_subdir()
    )


def _ensure_h3_ref2va_moe_routes():
    global _H3_REF2VA_MOE_ROUTES_REGISTERED
    if _H3_REF2VA_MOE_ROUTES_REGISTERED:
        return
    server_instance = getattr(PromptServer, "instance", None)
    if server_instance is None:
        return

    @server_instance.routes.post("/vrgdg/workflow_runner/build_minimax_h3_ref2va_moe_prompt")
    async def vrgdg_workflow_runner_build_minimax_h3_ref2va_moe_prompt(request):
        try:
            payload = await request.json()
        except Exception:
            return _json_error("Invalid JSON body.", 400)
        try:
            result = await asyncio.to_thread(_build_prompt, payload)
        except Exception as exc:
            return _json_error(exc, _status_for(exc))
        return web.json_response({"ok": True, **result})

    @server_instance.routes.get("/vrgdg/h3_ref2va_moe/health")
    async def vrgdg_h3_ref2va_moe_health(request):
        try:
            result = await asyncio.to_thread(_health)
        except Exception as exc:
            return _json_error(exc, _status_for(exc))
        return web.json_response({"ok": True, **result})

    @server_instance.routes.post("/vrgdg/h3_ref2va_moe/queue")
    async def vrgdg_h3_ref2va_moe_queue(request):
        try:
            payload = await request.json()
        except Exception:
            return _json_error("Invalid JSON body.", 400)
        try:
            result = await asyncio.to_thread(_queue, payload)
        except Exception as exc:
            return _json_error(exc, _status_for(exc))
        return web.json_response({"ok": True, **result})

    @server_instance.routes.get("/vrgdg/h3_ref2va_moe/history/{prompt_id}")
    async def vrgdg_h3_ref2va_moe_history(request):
        prompt_id = str(request.match_info.get("prompt_id") or "").strip()
        try:
            result = await asyncio.to_thread(_history, prompt_id)
        except Exception as exc:
            return _json_error(exc, _status_for(exc))
        # Mirrors ComfyUI's own /history/{prompt_id}: the bare object keyed by
        # prompt ID, which is what the Builder's wait loop reads.
        return web.json_response(result)

    @server_instance.routes.post("/vrgdg/h3_ref2va_moe/collect_draft_latent")
    async def vrgdg_h3_ref2va_moe_collect_draft_latent(request):
        try:
            payload = await request.json()
        except Exception:
            return _json_error("Invalid JSON body.", 400)
        try:
            result = await asyncio.to_thread(_collect_draft_latent, payload)
        except Exception as exc:
            return _json_error(exc, _status_for(exc))
        return web.json_response({"ok": True, **result})

    @server_instance.routes.post("/vrgdg/h3_ref2va_moe/sync_latents")
    async def vrgdg_h3_ref2va_moe_sync_latents(request):
        try:
            payload = await request.json()
        except Exception:
            return _json_error("Invalid JSON body.", 400)
        try:
            result = await asyncio.to_thread(_sync_latents, payload)
        except Exception as exc:
            return _json_error(exc, _status_for(exc))
        return web.json_response({"ok": True, **result})

    @server_instance.routes.get("/vrgdg/h3_ref2va_moe/queue")
    async def vrgdg_h3_ref2va_moe_queue_state(request):
        try:
            result = await asyncio.to_thread(h3_moe_proxy.queue_state)
        except Exception as exc:
            return _json_error(exc, _status_for(exc))
        return web.json_response({"ok": True, **result})

    @server_instance.routes.post("/vrgdg/h3_ref2va_moe/interrupt")
    async def vrgdg_h3_ref2va_moe_interrupt(request):
        try:
            await asyncio.to_thread(h3_moe_proxy.interrupt)
        except Exception as exc:
            return _json_error(exc, _status_for(exc))
        return web.json_response({"ok": True})

    @server_instance.routes.post("/vrgdg/h3_ref2va_moe/free_cache")
    async def vrgdg_h3_ref2va_moe_free_cache(request):
        def release():
            return h3_moe_proxy.queue_prompt(
                minimax_ref2va_moe.free_cache_prompt(), client_id="vrgdg-h3-ref2va-moe-free"
            )

        try:
            result = await asyncio.to_thread(release)
        except Exception as exc:
            return _json_error(exc, _status_for(exc))
        return web.json_response({"ok": True, "prompt_id": str((result or {}).get("prompt_id") or "")})

    _H3_REF2VA_MOE_ROUTES_REGISTERED = True
