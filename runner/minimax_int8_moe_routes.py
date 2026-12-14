"""Routes for the opt-in experimental MiniMax H3 INT8 MoE profile.

Everything here is a thin, validated bridge between the Builder and the
isolated ``h3-moe-experiment`` server (port 8190). The production server keeps
its own graphs; these routes never fall back to them.
"""

import asyncio
import os

import folder_paths
from aiohttp import web
from server import PromptServer

from . import h3_moe_proxy
from . import minimax_int8_moe

_H3_MOE_ROUTES_REGISTERED = False


def _output_root():
    """The production ComfyUI output directory (the isolated output is mounted under it)."""
    return os.path.abspath(folder_paths.get_output_directory())


def _json_error(error, status):
    return web.json_response({"ok": False, "error": str(error)}, status=status)


def _status_for(error):
    return 503 if isinstance(error, h3_moe_proxy.H3MoEUnavailable) else 400


def _build_prompt(payload):
    return minimax_int8_moe.build_prompt(payload, output_root=_output_root())


def _health():
    report = minimax_int8_moe.verify_server()
    try:
        queue = h3_moe_proxy.queue_state()
    except h3_moe_proxy.H3MoEUnavailable:
        queue = {}
    return {
        **report,
        "profile": minimax_int8_moe.PROFILE_ID,
        "label": minimax_int8_moe.PROFILE_LABEL,
        "queue_running": len(queue.get("queue_running") or []),
        "queue_pending": len(queue.get("queue_pending") or []),
        "output_subfolder": h3_moe_proxy.output_subdir(),
        "experts_dir_mounted": bool(h3_moe_proxy.experts_dir()),
    }


def _queue(payload):
    prompt = payload.get("prompt") if isinstance(payload, dict) else None
    # Refuse anything that is not exactly the verified graph. The prompt comes
    # back from the build route, so this only catches a caller that edited it.
    minimax_int8_moe.validate_prompt(prompt)
    data = h3_moe_proxy.queue_prompt(prompt, client_id=str((payload or {}).get("client_id") or ""))
    if not str((data or {}).get("prompt_id") or "").strip():
        raise h3_moe_proxy.H3MoEUnavailable(
            "The isolated H3 server accepted the workflow but returned no prompt_id; nothing can be tracked."
        )
    return data


def _history(prompt_id):
    data = h3_moe_proxy.history(prompt_id)
    return minimax_int8_moe.annotate_history(
        data, prompt_id, _output_root(), h3_moe_proxy.output_subdir()
    )


def _ensure_h3_moe_routes():
    global _H3_MOE_ROUTES_REGISTERED
    if _H3_MOE_ROUTES_REGISTERED:
        return
    server_instance = getattr(PromptServer, "instance", None)
    if server_instance is None:
        return

    @server_instance.routes.post("/vrgdg/workflow_runner/build_minimax_h3_int8_moe_prompt")
    async def vrgdg_workflow_runner_build_minimax_h3_int8_moe_prompt(request):
        try:
            payload = await request.json()
        except Exception:
            return _json_error("Invalid JSON body.", 400)
        try:
            result = await asyncio.to_thread(_build_prompt, payload)
        except Exception as exc:
            return _json_error(exc, _status_for(exc))
        return web.json_response({"ok": True, **result})

    @server_instance.routes.get("/vrgdg/h3_int8_moe/health")
    async def vrgdg_h3_int8_moe_health(request):
        try:
            result = await asyncio.to_thread(_health)
        except Exception as exc:
            return _json_error(exc, _status_for(exc))
        return web.json_response({"ok": True, **result})

    @server_instance.routes.post("/vrgdg/h3_int8_moe/queue")
    async def vrgdg_h3_int8_moe_queue(request):
        try:
            payload = await request.json()
        except Exception:
            return _json_error("Invalid JSON body.", 400)
        try:
            result = await asyncio.to_thread(_queue, payload)
        except Exception as exc:
            return _json_error(exc, _status_for(exc))
        return web.json_response({"ok": True, **result})

    @server_instance.routes.get("/vrgdg/h3_int8_moe/history/{prompt_id}")
    async def vrgdg_h3_int8_moe_history(request):
        prompt_id = str(request.match_info.get("prompt_id") or "").strip()
        try:
            result = await asyncio.to_thread(_history, prompt_id)
        except Exception as exc:
            return _json_error(exc, _status_for(exc))
        # Mirrors ComfyUI's own /history/{prompt_id}: the bare object keyed by
        # prompt ID, which is what the Builder's wait loop reads.
        return web.json_response(result)

    @server_instance.routes.get("/vrgdg/h3_int8_moe/queue")
    async def vrgdg_h3_int8_moe_queue_state(request):
        try:
            result = await asyncio.to_thread(h3_moe_proxy.queue_state)
        except Exception as exc:
            return _json_error(exc, _status_for(exc))
        return web.json_response({"ok": True, **result})

    @server_instance.routes.post("/vrgdg/h3_int8_moe/interrupt")
    async def vrgdg_h3_int8_moe_interrupt(request):
        try:
            await asyncio.to_thread(h3_moe_proxy.interrupt)
        except Exception as exc:
            return _json_error(exc, _status_for(exc))
        return web.json_response({"ok": True})

    @server_instance.routes.post("/vrgdg/h3_int8_moe/free_cache")
    async def vrgdg_h3_int8_moe_free_cache(request):
        def release():
            return h3_moe_proxy.queue_prompt(minimax_int8_moe.free_cache_prompt(), client_id="vrgdg-h3-moe-free")

        try:
            result = await asyncio.to_thread(release)
        except Exception as exc:
            return _json_error(exc, _status_for(exc))
        return web.json_response({"ok": True, "prompt_id": str((result or {}).get("prompt_id") or "")})

    _H3_MOE_ROUTES_REGISTERED = True
