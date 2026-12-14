"""Opt-in, isolated TaoMate jobs. Never promote a candidate automatically."""
import json
import math
import os
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

from aiohttp import web

from .taomate_timeline import TaoMateTimelineError, _audio_hash, _run, _sha256, _video_metadata, assemble_candidate
from ..core.atomic_write import atomic_write_json

SERVICE = 'http://taomate-fvsr:8188'
OUTPUT_ROOT = Path('/workspace/ComfyUI/output')
_jobs = {}
_lock = threading.Lock()
_registered = False


def vocal_coverage(cues, intervals, frame_count, *, has_lyrics=False):
    """Conservatively check whether every frame touched by a vocal cue was restored."""
    if not isinstance(cues, list):
        raise TaoMateTimelineError('Vocal cue map is missing or invalid.')
    vocal = [cue for cue in cues if isinstance(cue, dict) and cue.get('type') == 'vocal']
    if has_lyrics and not vocal:
        raise TaoMateTimelineError('Scene has lyrics but no timed vocal cues; automatic selection is unsafe.')
    covered = set()
    for item in intervals:
        covered.update(range(item['start_frame'], item['end_frame']))
    uncovered = []
    for cue in vocal:
        try:
            start = float(cue.get('vocal_start', cue.get('start')))
            end = float(cue.get('vocal_end', cue.get('end')))
        except (TypeError, ValueError) as exc:
            raise TaoMateTimelineError('Vocal cue is missing valid timing.') from exc
        if not math.isfinite(start) or not math.isfinite(end) or start < 0 or end <= start or end > frame_count / 24 + .001:
            raise TaoMateTimelineError('Vocal cue timing is outside the scene.')
        first = max(0, math.floor(start * 24))
        last = min(frame_count, math.ceil(end * 24))
        missing = [frame for frame in range(first, last) if frame not in covered]
        if missing:
            uncovered.append({'text': str(cue.get('text') or ''), 'start': start, 'end': end,
                              'missing_frames': missing})
    return uncovered


def _inside(path, root):
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def validate_source(project_folder, video_path, output_root=OUTPUT_ROOT):
    root = Path(output_root).resolve()
    project = Path(str(project_folder or '')).resolve()
    source = Path(str(video_path or '')).resolve()
    if not project.is_dir() or not _inside(project, root) or project == root:
        raise TaoMateTimelineError('Choose an existing project inside the Builder output folder.')
    if not source.is_file() or not _inside(source, project):
        raise TaoMateTimelineError('The selected video must be a file inside the selected project.')
    return project, source


def auto_enabled(project):
    config = Path(project) / 'taomate_auto.json'
    if not config.is_file():
        return False
    data = json.loads(config.read_text())
    return data.get('enabled') is True and data.get('mode') == 'auto_select'


def scene_auto_enabled(project, segment):
    override = segment.get('taomate_enabled')
    return override if isinstance(override, bool) else auto_enabled(project)


def auto_scene_inputs(project, scene_id):
    project = Path(project).resolve()
    session = json.loads((project / 'vrgdg_builder_session.json').read_text(encoding='utf-8-sig'))
    matches = [s for s in session.get('segments', []) if str(s.get('id') or '') == str(scene_id)]
    if len(matches) != 1:
        raise TaoMateTimelineError('Scene was not found uniquely in the saved project.')
    segment = matches[0]
    audio = Path(str(session.get('audio_path') or '')).resolve()
    if not audio.is_file() or not _inside(audio, project):
        raise TaoMateTimelineError('The original project full-mix audio is not available inside the project.')
    if 'stem' in audio.name.lower() or 'timing_stem' in str(audio).lower():
        raise TaoMateTimelineError('A timing stem cannot be used as TaoMate audio.')
    start = float(segment.get('start'))
    if not math.isfinite(start) or start < 0:
        raise TaoMateTimelineError('Scene start time is invalid.')
    return segment, audio, start


def run_auto_job(project, source, segment):
    """Run a project-authorized job; never return a candidate with unknown vocal coverage."""
    segment, audio, scene_start = auto_scene_inputs(project, segment.get('id'))
    cues = segment.get('lyric_cue_map') or []
    has_lyrics = bool(str(segment.get('lyric_text') or '').strip()) and not segment.get('lyric_instrumental') and not segment.get('lyric_no_lip_sync')
    job = start_job(project, source, cues, has_lyrics, audio, scene_start)
    job_id = job['job_id']
    while True:
        with _lock:
            result = dict(_jobs.get(job_id) or {})
        if result.get('state') in ('complete', 'failed'):
            break
        time.sleep(3)
    if result.get('state') != 'complete':
        raise RuntimeError('TaoMate could not process the scene: ' + str(result.get('message') or 'unknown error'))
    if not isinstance(result.get('uncovered_vocals'), list):
        raise RuntimeError('TaoMate vocal coverage could not be verified; original take retained.')
    if _sha256(source) != result['source_sha256'] or _sha256(result['output_video_path']) != result['output_sha256']:
        raise RuntimeError('TaoMate source or candidate changed; original take retained.')
    return result


def detect_shots(source, frame_count):
    """Use the same 240x135 mean-gray cut criterion as TaoMate's tracker.

    This is a heuristic, not proof of shot identity. Ambiguous and very short
    spans are retained unchanged, with a warning in the job report.
    """
    import cv2
    import numpy as np
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise TaoMateTimelineError('Could not decode scene for shot detection.')
    cuts, previous, index = [], None, 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (240, 135)).astype(np.float32)
            if previous is not None and float(np.abs(gray - previous).mean()) > 20.0:
                cuts.append(index)
            previous = gray
            index += 1
    finally:
        capture.release()
    if index != frame_count:
        raise TaoMateTimelineError(f'Shot detector decoded {index} frames, expected {frame_count}.')
    boundaries = [0, *cuts, frame_count]
    return [(a, b) for a, b in zip(boundaries, boundaries[1:]) if a < b]


def _request(path, payload=None, timeout=30):
    body = None if payload is None else json.dumps(payload).encode('utf-8')
    request = urllib.request.Request(SERVICE + path, data=body, headers={'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f'TaoMate service rejected the request: {exc.read().decode("utf-8", "replace")[:1500]}') from exc
    except urllib.error.URLError as exc:
        raise RuntimeError('TaoMate service is unavailable. Start the isolated TaoMate service and try again.') from exc


def _ensure_other_queues_idle():
    """Conservative preflight; this is not a machine-wide GPU reservation."""
    targets = [('Builder', 'http://127.0.0.1:8188/queue')]
    h3 = os.environ.get('VRGDG_H3_MOE_BASE_URL', '').strip().rstrip('/')
    if h3:
        targets.append(('H3 experiment', h3 + '/queue'))
    for label, url in targets:
        try:
            with urllib.request.urlopen(url, timeout=5) as response:
                queue = json.load(response)
        except Exception as exc:
            raise RuntimeError(f'Cannot verify the {label} queue is idle; no TaoMate work was submitted.') from exc
        if queue.get('queue_running') or queue.get('queue_pending'):
            raise RuntimeError(f'{label} is busy. Wait until its queue is idle before running TaoMate.')


def _graph(clip, prefix):
    model = '/taomate-assets/models'
    detector = model + '/face_yolov8n.pt'
    return {
        '1': {'class_type': 'TaoMateModelLoader', 'inputs': {'model': '(root)', 'local_directory': model, 'budget_gib': 15.0}},
        '2': {'class_type': 'TaoMatePrepareVideo', 'inputs': {'video_path': str(clip), 'audio_path': '', 'crop_mode': 'yolo_face',
              'roi_x': 0, 'roi_y': 0, 'roi_side': 512, 'max_frames': 0, 'detector_path': detector, 'crop_scale': .8}},
        '3': {'class_type': 'TaoMateGPENReference', 'inputs': {'first_crop': ['2', 1], 'model': ['1', 0], 'gpen_repo': '/taomate-assets/GPEN', 'seed': 42}},
        '9': {'class_type': 'TaoMateSingleFaceGuard', 'inputs': {'video': ['2', 0], 'detector_path': detector}},
        '4': {'class_type': 'TaoMateRestore', 'inputs': {'model': ['1', 0], 'video': ['9', 0], 'reference': ['3', 0],
              'seed': 42, 'steps': 10, 'noise': .8, 'shift': 5., 'audio_cfg': 4., 'ref_cfg': 1.7}},
        '5': {'class_type': 'TaoMateSaveVideo', 'inputs': {'result': ['4', 0], 'filename_prefix': prefix}},
    }


def _extract(source, clip, start, end, full_mix=None, scene_start=0):
    command = ['ffmpeg', '-v', 'error', '-n', '-i', str(source)]
    if full_mix is not None:
        command.extend(['-i', str(full_mix)])
    audio_index = 1 if full_mix is not None else 0
    offset = scene_start if full_mix is not None else 0
    command.extend(['-filter_complex',
          f'[0:v]trim=start_frame={start}:end_frame={end},setpts=PTS-STARTPTS[v];'
          f'[{audio_index}:a]atrim=start={offset + start / 24:.12f}:end={offset + end / 24:.12f},asetpts=PTS-STARTPTS[a]',
          '-map', '[v]', '-map', '[a]', '-c:v', 'libx264', '-crf', '16', '-pix_fmt', 'yuv420p',
          '-c:a', 'pcm_s16le', str(clip)])
    _run(command)


def _wait(prompt_id, timeout=1800):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        history = _request('/history/' + prompt_id)
        record = history.get(prompt_id)
        if record:
            status = record.get('status', {})
            if status.get('completed') and status.get('status_str') == 'success':
                return record
            for kind, detail in status.get('messages', []):
                if kind == 'execution_error':
                    node = str(detail.get('node_id', ''))
                    message = str(detail.get('exception_message', 'TaoMate failed'))
                    # Face uncertainty, missing face, and suspected missed cuts
                    # leave the entire shot unchanged, visibly reported.
                    if node == '9' or (node == '2' and any(x in message for x in ('No valid face track', 'No tracked face found', 'Possible shot cuts'))):
                        return {'skipped': message}
                    raise RuntimeError(f'TaoMate failed at node {node}: {message}')
            raise RuntimeError(f'TaoMate did not complete successfully: {status}')
        time.sleep(5)
    raise RuntimeError(f'TaoMate did not finish in time. Prompt {prompt_id} may still be running; check the service before retrying.')


def _work(job_id, project, source, cues=None, has_lyrics=False, full_mix=None, scene_start=0):
    def update(**values):
        with _lock:
            _jobs[job_id].update(values)
    try:
        update(state='running', message='Checking source and detecting shots…')
        source_hash = _sha256(source)
        mix_hash = _sha256(full_mix) if full_mix is not None else None
        meta = _video_metadata(source)
        if full_mix is not None:
            info = json.loads(_run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'json', str(full_mix)]))
            duration = float(info.get('format', {}).get('duration') or 0)
            if not math.isfinite(duration) or duration + .01 < scene_start + meta['frames'] / 24:
                raise TaoMateTimelineError('Project full-mix audio does not cover the whole scene.')
        shots = detect_shots(source, meta['frames'])
        queue = _request('/queue')
        if queue.get('queue_running') or queue.get('queue_pending'):
            raise RuntimeError('The TaoMate service is busy; wait for the existing job to finish.')
        # All job paths are within the shared output mount; never write a take.
        job_root = OUTPUT_ROOT / '.taomate-jobs'
        if not _inside(job_root.resolve(), OUTPUT_ROOT.resolve()):
            raise RuntimeError('TaoMate job directory escapes the Builder output folder.')
        job_dir = job_root / job_id
        job_dir.mkdir(parents=True, exist_ok=False)
        intervals, warnings = [], []
        for index, (start, end) in enumerate(shots):
            update(message=f'Checking shot {index + 1} of {len(shots)}…', shot=index + 1, shot_count=len(shots))
            if end - start < 12 or end - start > 357:
                warnings.append(f'Frames {start}–{end - 1}: shot too short or longer than the validated 14.88-second limit; unchanged.')
                continue
            for attempt in range(2):
                actual_start = start + (9 if attempt else 0)
                suffix = '-retry' if attempt else ''
                clip = job_dir / f'shot-{index:03d}{suffix}.mkv'
                _extract(source, clip, actual_start, end, full_mix, scene_start)
                prefix = f'.taomate-jobs/{job_id}/restored-{index:03d}{suffix}'
                graph = _graph(clip, prefix)
                (job_dir / f'graph-{index:03d}{suffix}.json').write_text(json.dumps(graph, indent=2))
                update(message=f'Restoring shot {index + 1} of {len(shots)}…')
                _ensure_other_queues_idle()
                queue = _request('/queue')
                if queue.get('queue_running') or queue.get('queue_pending'):
                    raise RuntimeError('The TaoMate service became busy; this shot was not submitted.')
                response = _request('/prompt', {'prompt': graph, 'client_id': 'builder-taomate-' + job_id})
                prompt_id = str(response.get('prompt_id') or '')
                if not prompt_id:
                    raise RuntimeError('TaoMate service returned no prompt ID; check the service before retrying.')
                (job_dir / f'submission-{index:03d}{suffix}.json').write_text(json.dumps(response, indent=2))
                try:
                    record = _wait(prompt_id)
                except RuntimeError as exc:
                    if not attempt and end - start >= 21 and str(exc).startswith('TaoMate failed at node 3:'):
                        warnings.append(f'Frames {start}–{start + 8}: first reference failed; retry began nine frames later, these frames are unchanged.')
                        continue
                    raise
                (job_dir / f'history-{index:03d}{suffix}.json').write_text(json.dumps(record, indent=2))
                break
            if 'skipped' in record:
                warnings.append(f'Frames {actual_start}–{end - 1}: {record["skipped"]}')
                continue
            paths = record.get('outputs', {}).get('5', {}).get('text', [])
            if len(paths) != 1:
                raise RuntimeError('TaoMate did not report exactly one output video.')
            restored = Path(paths[0]).resolve()
            if not restored.is_file() or not _inside(restored, job_dir.resolve()):
                raise RuntimeError('TaoMate returned an unexpected output path.')
            intervals.append({'start_frame': actual_start, 'end_frame': end, 'video_path': str(restored)})
        if not intervals:
            raise RuntimeError('No shots could be safely processed. ' + ' '.join(warnings))
        uncovered = None if cues is None else vocal_coverage(cues, intervals, meta['frames'], has_lyrics=has_lyrics)
        if _sha256(source) != source_hash:
            raise RuntimeError('The source video changed during processing; no candidate was created.')
        if full_mix is not None and _sha256(full_mix) != mix_hash:
            raise RuntimeError('The project full-mix audio changed during processing; no candidate was created.')
        candidate_dir = project / 'taomate_candidates'
        candidate_dir.mkdir(exist_ok=True)
        if not _inside(candidate_dir.resolve(), project.resolve()):
            raise RuntimeError('Candidate directory escapes the selected project.')
        candidate = candidate_dir / f'taomate-{job_id}.mp4'
        update(message='Building a separate 24 fps candidate with the original audio…')
        result = assemble_candidate(source, intervals, candidate)
        if result['source_sha256'] != source_hash or result['audio_sha256'] != _audio_hash(source):
            raise RuntimeError('Source validation changed during assembly; do not accept this candidate.')
        report = {'result': result, 'intervals': intervals, 'warnings': warnings, 'shots': shots, 'uncovered_vocals': uncovered}
        (job_dir / 'report.json').write_text(json.dumps(report, indent=2))
        update(state='complete', message='Candidate ready for review.', output_video_path=str(candidate),
               source_video_path=str(source), source_sha256=source_hash, output_sha256=_sha256(candidate),
               warnings=warnings, intervals=intervals, uncovered_vocals=uncovered)
    except Exception as exc:
        update(state='failed', message=str(exc))


def start_job(project_folder, video_path, cues=None, has_lyrics=False, full_mix=None, scene_start=0):
    project, source = validate_source(project_folder, video_path)
    _video_metadata(source)
    # Fail early rather than create an untrackable job if the service is down.
    info = _request('/object_info/TaoMateSingleFaceGuard')
    if 'TaoMateSingleFaceGuard' not in info:
        raise RuntimeError('The TaoMate service is missing the single-face safety guard; rebuild the isolated service.')
    with _lock:
        if any(job.get('state') in ('queued', 'running') for job in _jobs.values()):
            raise RuntimeError('A TaoMate job is already running.')
        job_id = uuid.uuid4().hex
        _jobs[job_id] = {'job_id': job_id, 'state': 'queued', 'message': 'Preparing…', 'source_video_path': str(source)}
    threading.Thread(target=_work, args=(job_id, project, source, cues, has_lyrics, full_mix, scene_start), daemon=True).start()
    return dict(_jobs[job_id])


def register_taomate_routes(server):
    global _registered
    if _registered or server is None:
        return

    @server.routes.get('/vrgdg/taomate/auto_config')
    async def auto_config(request):
        try:
            root = OUTPUT_ROOT.resolve()
            project = Path(request.query.get('project_folder', '')).resolve()
            if not project.is_dir() or project == root or not _inside(project, root):
                return web.json_response({'ok': True, 'enabled': False})
            return web.json_response({'ok': True, 'enabled': auto_enabled(project)})
        except Exception as exc:
            return web.json_response({'ok': False, 'error': str(exc)}, status=400)

    @server.routes.post('/vrgdg/taomate/auto_config')
    async def set_auto_config(request):
        try:
            payload = await request.json()
            project = Path(str(payload.get('project_folder') or '')).resolve()
            root = OUTPUT_ROOT.resolve()
            if not project.is_dir() or project == root or not _inside(project, root):
                raise ValueError('Project must be inside the Builder output directory.')
            if not isinstance(payload.get('enabled'), bool):
                raise ValueError('enabled must be true or false.')
            atomic_write_json(str(project / 'taomate_auto.json'), {'enabled': payload['enabled'], 'mode': 'auto_select'})
            return web.json_response({'ok': True, 'enabled': payload['enabled']})
        except Exception as exc:
            return web.json_response({'ok': False, 'error': str(exc)}, status=400)

    @server.routes.post('/vrgdg/taomate/start')
    async def start(request):
        import asyncio
        try:
            payload = await request.json()
            project, source = validate_source(payload.get('project_folder'), payload.get('video_path'))
            if payload.get('automatic') is True:
                segment, audio, start_time = auto_scene_inputs(project, payload.get('scene_id'))
                if not scene_auto_enabled(project, segment):
                    raise ValueError('TaoMate is disabled for this scene.')
                cues = segment.get('lyric_cue_map') or []
                has_lyrics = bool(str(segment.get('lyric_text') or '').strip()) and not segment.get('lyric_instrumental') and not segment.get('lyric_no_lip_sync')
                if (payload.get('vocal_cues') != cues or bool(payload.get('has_lyrics')) != bool(has_lyrics)
                    or payload.get('scene_start') != segment.get('start') or payload.get('scene_end') != segment.get('end')):
                    raise ValueError('Scene timing or cues differ from the saved project. Save and retry.')
                result = await asyncio.to_thread(start_job, project, source, cues, has_lyrics, audio, start_time)
            else:
                result = await asyncio.to_thread(start_job, project, source, payload.get('vocal_cues'), bool(payload.get('has_lyrics')))
            return web.json_response({'ok': True, **result})
        except Exception as exc:
            return web.json_response({'ok': False, 'error': str(exc)}, status=400)

    @server.routes.get('/vrgdg/taomate/status/{job_id}')
    async def status(request):
        job_id = request.match_info['job_id']
        with _lock:
            job = dict(_jobs.get(job_id) or {})
        if not job:
            return web.json_response({'ok': False, 'error': 'Job not found; the Builder may have restarted.'}, status=404)
        return web.json_response({'ok': True, **job})

    @server.routes.get('/vrgdg/taomate/preview/{job_id}')
    async def preview(request):
        with _lock:
            job = dict(_jobs.get(request.match_info['job_id']) or {})
        path = Path(job.get('output_video_path') or '')
        if job.get('state') != 'complete' or not path.is_file():
            return web.json_response({'ok': False, 'error': 'Candidate is not ready.'}, status=404)
        return web.FileResponse(path, headers={'Cache-Control': 'no-store'})

    @server.routes.post('/vrgdg/taomate/verify/{job_id}')
    async def verify(request):
        import asyncio
        with _lock:
            job = dict(_jobs.get(request.match_info['job_id']) or {})
        if job.get('state') != 'complete':
            return web.json_response({'ok': False, 'error': 'Candidate is not ready.'}, status=404)
        try:
            source, output = Path(job['source_video_path']), Path(job['output_video_path'])
            source_hash, output_hash = await asyncio.gather(asyncio.to_thread(_sha256, source), asyncio.to_thread(_sha256, output))
            if source_hash != job['source_sha256'] or output_hash != job['output_sha256']:
                raise ValueError('Source or candidate changed after processing; run TaoMate again.')
            return web.json_response({'ok': True, 'source_video_path': str(source), 'output_video_path': str(output)})
        except Exception as exc:
            return web.json_response({'ok': False, 'error': str(exc)}, status=400)

    _registered = True
