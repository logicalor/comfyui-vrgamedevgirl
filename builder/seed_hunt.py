"""Best-effort shared GPU queue preflight for seed preview renders."""
import asyncio
from aiohttp import web

from ..post_process.taomate_jobs import _ensure_other_queues_idle, _request


def require_idle():
    _ensure_other_queues_idle()
    queue = _request('/queue')
    if not isinstance(queue, dict) or not all(isinstance(queue.get(key), list) for key in ('queue_running', 'queue_pending')):
        raise RuntimeError('Cannot verify the TaoMate queue; seed hunt was not submitted.')
    if queue.get('queue_running') or queue.get('queue_pending'):
        raise RuntimeError('TaoMate is busy. Wait for its queue before seed hunting.')
    # A preflight is not a GPU reservation. A different client can enqueue later.


def register_seed_hunt_routes(server):
    @server.routes.post('/vrgdg/seed_hunt/preflight')
    async def preflight(_request):
        try:
            await asyncio.to_thread(require_idle)
            return web.json_response({'ok': True})
        except Exception as exc:
            return web.json_response({'ok': False, 'error': str(exc)}, status=400)
