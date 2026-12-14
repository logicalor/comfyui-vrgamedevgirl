"""Non-destructive, opt-in T8 motion recovery for existing Builder scenes.

T8 operates on the native H3 clock. The job pads a copy to that clock, runs
the T8 graph, trims back to the source clock, and copies the source audio.
The project full mix, not a timing stem, seeds the expanded AV pass.
"""
import json
import math
import os
import re
import secrets
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

from aiohttp import web

from ..core.atomic_write import atomic_write_json
from .taomate_jobs import OUTPUT_ROOT, _inside, auto_scene_inputs, validate_source
from .taomate_timeline import _audio_hash, _run, _sha256, _video_metadata

SERVICE = 'http://127.0.0.1:8188'
_jobs = {}
_lock = threading.Lock()
_registered = False


def native_length(count):
    if not isinstance(count, int) or isinstance(count, bool) or count < 1:
        raise ValueError('Scene must contain at least one frame.')
    return 5 + 17 * max(0, (count - 5 + 16) // 17)


def enabled(project, segment):
    override = segment.get('motion_recovery_enabled')
    if isinstance(override, bool):
        return override
    path = Path(project) / 'motion_recovery.json'
    return json.loads(path.read_text()).get('enabled') is True if path.is_file() else False


def resolve_source(project, selected, segment):
    """Resolve a TaoMate output to its verified, original input, without changing selection."""
    project = Path(project).resolve()
    selected = Path(selected).resolve()
    candidate_dir = (project / 'taomate_candidates').resolve()
    if not _inside(selected, candidate_dir):
        return selected, None
    match = re.fullmatch(r'taomate-([0-9a-f]{32})\.mp4', selected.name)
    message = 'Cannot verify the pre-TaoMate source for this take. The selected take was not changed.'
    if not match:
        raise ValueError(message + ' This take has no matching TaoMate job record.')
    report_path = OUTPUT_ROOT / '.taomate-jobs' / match.group(1) / 'report.json'
    try:
        result = json.loads(report_path.read_text(encoding='utf-8')).get('result') or {}
        if Path(result.get('output_video_path') or '').resolve() != selected:
            raise ValueError('job output does not match selected take')
        expected_hash = str(result.get('source_sha256') or '')
        if not re.fullmatch(r'[0-9a-f]{64}', expected_hash):
            raise ValueError('job has no source hash')
        possible = [result.get('source_video_path')]
        possible.extend(segment.get('video_history') or [])
        possible.extend(segment.get('video_backup_paths') or [])
        seen = set()
        for item in possible:
            if not item:
                continue
            candidate = Path(str(item)).resolve()
            if candidate in seen:
                continue
            seen.add(candidate)
            if not _inside(candidate, project) or _inside(candidate, candidate_dir) or not candidate.is_file():
                continue
            try:
                if _sha256(candidate) == expected_hash:
                    return candidate, expected_hash
            except OSError:
                continue
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError(message + ' The TaoMate job record is missing or invalid.') from exc
    raise ValueError(message + ' Its recorded input was changed or is no longer in the project history.')


def _request(base, path, payload=None, timeout=15):
    body = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(base + path, data=body, headers={'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f'ComfyUI rejected motion recovery: {exc.read().decode("utf-8", "replace")[:3000]}') from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f'Cannot reach {base}; motion recovery was not submitted.') from exc


def ensure_queues_idle():
    targets = [('Builder', SERVICE), ('TaoMate', os.environ.get('VRGDG_TAOMATE_BASE_URL', 'http://taomate-fvsr:8188'))]
    experiment = os.environ.get('VRGDG_H3_MOE_BASE_URL', '').strip().rstrip('/')
    if experiment:
        targets.append(('H3 experiment', experiment))
    for name, base in targets:
        queue = _request(base.rstrip('/'), '/queue')
        if queue.get('queue_running') or queue.get('queue_pending'):
            raise RuntimeError(f'{name} queue is busy; wait until all ComfyUI queues are idle.')


def _model_name(category, name):
    """Resolve a saved basename only if it identifies exactly one installed file."""
    import folder_paths
    choices = folder_paths.get_filename_list(category)
    if name in choices:
        return name
    matches = [item for item in choices if os.path.basename(item) == name]
    if len(matches) == 1:
        return matches[0]
    raise ValueError(f'Selected {category} model {name!r} is missing or ambiguous; select the installed path in video settings.')


def build_graph(clip, audio, prefix, meta, padded_frames, settings, prompt, resolve=_model_name):
    """Build the T8 graph; source frames and audio remain independent."""
    width = (meta['width'] + 31) // 32 * 32
    height = (meta['height'] + 31) // 32 * 32
    model = resolve('diffusion_models', str(settings.get('diffusion_model_name') or ''))
    clip_name = resolve('text_encoders', str(settings.get('clip_name') or ''))
    video_vae = resolve('vae', str(settings.get('video_vae_name') or ''))
    audio_vae = resolve('vae', str(settings.get('audio_vae_name') or ''))
    graph = {}
    def node(key, kind, **inputs):
        graph[str(key)] = {'class_type': kind, 'inputs': inputs}
        return [str(key), 0]
    node(1, 'VHS_LoadVideoPath', video=str(clip), force_rate=0, custom_width=0, custom_height=0,
         frame_load_cap=0, skip_first_frames=0, select_every_nth=1, format='None')
    node(2, 'VHS_LoadAudio', audio_file=str(audio), seek_seconds=0, duration=0)
    node(3, 'VAELoader', vae_name=video_vae)
    node(4, 'VAELoader', vae_name=audio_vae)
    node(5, 'VAEEncode', pixels=['1', 0], vae=['3', 0])
    node(6, 'EmptyMiniMaxH3LatentAV', width=width, height=height, length=padded_frames)
    node(7, 'MiniMaxH3AVLatentSeparateT8', av_latent=['6', 0])
    node(8, 'MiniMaxH3AVLatentBuilderT8Advanced', video_latent=['5', 0], audio_latent=['7', 1])
    node(9, 'MiniMaxH3MotionOverloadAnalyzeT8Advanced', av_latent=['8', 0], frames=['1', 0],
         mode='auto_conservative_exp', manual_ranges='', overload_threshold=3.5,
         minimum_profile_contrast=2.0, minimum_residual_motion=.01, max_hold=3,
         bridge_tokens=2, minimum_hot_frames=5, fps=24.0)
    node(10, 'MiniMaxH3MotionRetimingPrepareT8Advanced', frames=['1', 0], motion_plan=['9', 0],
         video_vae=['3', 0], audio_vae=['4', 0], source_audio=['2', 0], audio_seed_mode='follow_original_0p5')
    node(11, 'DiffusionModelLoaderKJ', model_name=model, weight_dtype='default', compute_dtype='default',
         patch_cublaslinear=False, sage_attention=str(settings.get('sage_attention') or 'auto'),
         enable_fp16_accumulation=bool(settings.get('enable_fp16_accumulation', True)))
    model_ref = ['11', 0]
    # Keep the user's pass-2 model stack and order. Never substitute a different model.
    loras = []
    multi_pass = str(settings.get('render_pass') or '') in ('two_pass', 'three_pass')
    if multi_pass:
        name = str(settings.get('two_pass_lora_name') or '')
        if name and name != '[none]':
            loras.append((name, float(settings.get('two_pass_lora_strength', 1))))
    if settings.get('use_loras') or settings.get('use_custom_loras'):
        for item in (settings.get('loras') or [])[:int(settings.get('lora_count') or 0)]:
            if isinstance(item, dict) and (not multi_pass or str(item.get('apply_to') or item.get('applyTo') or 'pass1') in ('both', 'pass2')):
                name = str(item.get('name') or item.get('lora_name') or item.get('loraName') or '')
                if name and name != '[none]':
                    loras.append((name, float(item.get('strength', 1))))
    if not multi_pass and settings.get('use_turbo_lora'):
        name = str(settings.get('turbo_lora_name') or '')
        if name and name != '[none]':
            loras.append((name, float(settings.get('turbo_lora_strength', 1))))
    for index, (name, strength) in enumerate(loras):
        model_ref = node(30 + index, 'LoraLoaderModelOnly', model=model_ref,
                         lora_name=resolve('loras', name), strength_model=strength)
    settings_prefix = 'advanced_two_pass_pass2_' if settings.get('render_pass') == 'three_pass' else 'two_pass_pass2_'
    steps = int((settings.get(settings_prefix + 'steps') if multi_pass else settings.get('steps')) or 20)
    sampler = str((settings.get(settings_prefix + 'sampler') if multi_pass else settings.get('sampler_name')) or 'res_multistep')
    scheduler = str((settings.get(settings_prefix + 'scheduler') if multi_pass else settings.get('scheduler')) or 'simple')
    node(12, 'MiniMaxH3DualClockSamplerT8', model=model_ref, av_latent=['10', 0], steps=steps,
         shift_video=float(settings.get('sigma_pass2_video') or 12),
         shift_audio=float(settings.get('sigma_pass2_audio') or 3), sampler_name=sampler, scheduler=scheduler)
    node(13, 'MiniMaxH3MotionRecoveryComposerT8Advanced', av_latent=['10', 0], sigmas=['12', 2],
         motion_plan=['10', 3], mode='apply_exp', denoise_fraction=.48, minimum_second_pass_nfe=1)
    node(14, 'CLIPLoader', clip_name=clip_name, type='minimax', device='default')
    node(15, 'MiniMaxH3AudioConditioningT8', clip=['14', 0], video_vae=['3', 0], audio_vae=['4', 0],
         prompt=str(prompt or 'Preserve the original scene and its motion.') + '\nUse <Video 1> as the visual and motion reference; preserve its scene, identity, and composition.', width=width, height=height,
         length=padded_frames, task_type='auto', audio_mode='lock_source', audio_denoise_strength=0.0,
         add_source_as_reference=True, prompt_primary_audio_ordinal=1, strict_prompt_tags=False,
         ref_image_size='match', reference_video_policy='model_minimum', drive_audio=['2', 0],
         **{'ref_videos.ref_video_0': ['1', 0]})
    node(16, 'BasicGuider', model=['12', 0], conditioning=['15', 0])
    seed = int(settings.get('seed', 69))
    if seed < 0:
        seed = secrets.randbits(64)
    node(17, 'RandomNoise', noise_seed=seed)
    node(18, 'SamplerCustomAdvanced', noise=['17', 0], guider=['16', 0], sampler=['12', 1],
         sigmas=['13', 1], latent_image=['13', 0])
    node(19, 'MiniMaxH3AVDecodeT8', av_latent=['18', 0], video_vae=['3', 0], audio_vae=['4', 0])
    node(20, 'MiniMaxH3MotionRecoverAVT8Advanced', generated_frames=['19', 0], generated_audio=['19', 1],
         pass1_audio=['2', 0], motion_plan=['13', 2], audio_mode='pass1_original', pass1_mix=.8)
    node(21, 'MiniMaxH3MotionAutoGateT8Advanced', should_repair=['9', 2], baseline_frames=['1', 0],
         baseline_audio=['2', 0], motion_plan=['9', 0], repaired_frames=['20', 0], repaired_audio=['20', 1])
    node(22, 'VHS_VideoCombine', images=['21', 0], frame_rate=24, loop_count=0, filename_prefix=prefix,
         format='video/h264-mp4', pix_fmt='yuv420p', crf=16, save_metadata=False,
         trim_to_audio=False, pingpong=False, save_output=True)
    node(23, 'VRGDG_MotionRecoveryReport', did_repair=['21', 2], report=['21', 3])
    return graph


def analysis_graph(graph):
    result = {key: value for key, value in graph.items() if key in {str(n) for n in range(1, 10)}}
    result['23'] = {'class_type': 'VRGDG_MotionRecoveryReport', 'inputs': {'did_repair': ['9', 2], 'report': ['9', 4]}}
    return result


def window_graph(graph, job_id, index, budget=209):
    """Run one signed T8 window; collector must complete before publication."""
    import copy
    result = copy.deepcopy(graph)
    result['40'] = {'class_type': 'MiniMaxH3MotionSegmentPlanT8Advanced', 'inputs': {
        'frames': ['1', 0], 'baseline_audio': ['2', 0], 'motion_plan': ['9', 0],
        'max_expanded_frames': budget, 'window_index': index, 'handle_frames': 12, 'coverage': 'hot_ranges_only'}}
    result['10']['inputs'].update(frames=['40', 0], motion_plan=['40', 1], source_audio=['40', 4])
    result['15']['inputs']['ref_videos.ref_video_0'] = ['40', 0]
    result['20']['inputs']['pass1_audio'] = ['40', 4]
    result['41'] = {'class_type': 'MiniMaxH3MotionWindowCollectT8Advanced', 'inputs': {
        'baseline_frames': ['1', 0], 'baseline_audio': ['2', 0], 'recovered_segment': ['20', 0],
        'recovered_audio': ['20', 1], 'window_plan': ['13', 2], 'run_name': 'vrgdg_' + job_id,
        'store_dir': '', 'write_window': True, 'store_dtype': 'float32_exact', 'feather_frames': 6}}
    result['21']['inputs'].update(repaired_frames=['41', 0], repaired_audio=['41', 1])
    result['24'] = {'class_type': 'VRGDG_MotionRecoveryReport', 'inputs': {'did_repair': ['41', 2], 'report': ['41', 4]}}
    return result


def _report(record, node_id):
    report = (record.get('outputs') or {}).get(node_id) or {}
    flags = report.get('did_repair')
    if not isinstance(flags, list) or len(flags) != 1 or not isinstance(flags[0], bool):
        raise RuntimeError(f'T8 did not report a valid decision at node {node_id}; the source was retained.')
    try:
        detail = json.loads(report.get('report', ['{}'])[0])
    except (TypeError, ValueError, IndexError) as exc:
        raise RuntimeError('T8 returned an invalid motion report; the source was retained.') from exc
    return flags[0], detail


def _submit(graph, job_id):
    ensure_queues_idle()
    submitted = _request(SERVICE, '/prompt', {'prompt': graph, 'client_id': 'vrgdg-motion-' + job_id})
    prompt_id = submitted.get('prompt_id')
    if not prompt_id:
        raise RuntimeError(f'ComfyUI did not accept the motion graph: {submitted}')
    return prompt_id


def _wait(prompt_id):
    deadline = time.monotonic() + 7200
    while time.monotonic() < deadline:
        record = _request(SERVICE, '/history/' + prompt_id).get(prompt_id)
        if record:
            status = record.get('status') or {}
            if status.get('completed') and status.get('status_str') == 'success':
                return record
            for kind, detail in status.get('messages', []):
                if kind == 'execution_error':
                    raise RuntimeError(f"Motion recovery node {detail.get('node_id')}: {detail.get('exception_message')}")
            raise RuntimeError(f'Motion recovery did not complete: {status}')
        time.sleep(4)
    raise RuntimeError(f'Motion recovery timed out; ComfyUI prompt {prompt_id} may still be running. Check its queue before retrying.')


def _work(job_id, project, source, segment, mix, start, settings, expected_source_hash=None, selected=None, selected_hash=None):
    def update(**values):
        with _lock:
            _jobs[job_id].update(values)
    try:
        update(state='running', message='Checking scene and original full-mix audio…')
        source_hash, mix_hash = _sha256(source), _sha256(mix)
        if expected_source_hash and source_hash != expected_source_hash:
            raise RuntimeError('The pre-TaoMate source changed before processing; the selected take was retained.')
        if selected_hash and _sha256(selected) != selected_hash:
            raise RuntimeError('The selected take changed before processing; no result was selected.')
        meta = _video_metadata(source)
        if meta['width'] % 2 or meta['height'] % 2:
            raise ValueError('Motion recovery requires even video dimensions for H.264 output.')
        mix_info = json.loads(_run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'json', str(mix)]))
        if float(mix_info.get('format', {}).get('duration') or 0) + .01 < start + meta['frames'] / 24:
            raise ValueError('The original full mix does not cover the entire scene.')
        padded = native_length(meta['frames'])
        directory = OUTPUT_ROOT / '.motion-recovery-jobs' / job_id
        directory.mkdir(parents=True, exist_ok=False)
        clip, audio = directory / 'source.mkv', directory / 'full-mix.wav'
        width, height = (meta['width'] + 31) // 32 * 32, (meta['height'] + 31) // 32 * 32
        _run(['ffmpeg', '-v', 'error', '-n', '-i', str(source), '-an', '-vf',
              f'pad={width}:{height}:0:0:color=black,tpad=stop_mode=clone:stop={padded-meta["frames"]}',
              '-frames:v', str(padded), '-c:v', 'ffv1', str(clip)])
        _run(['ffmpeg', '-v', 'error', '-n', '-ss', str(start), '-i', str(mix), '-vn',
              '-af', f'apad,atrim=duration={padded / 24:.12f},asetpts=PTS-STARTPTS',
              '-ac', '2', '-ar', '32000', '-c:a', 'pcm_s16le', str(audio)])
        prefix = f'.motion-recovery-jobs/{job_id}/result'
        graph = build_graph(clip, audio, prefix, meta, padded, settings, segment.get('minimax_h3_prompt'))
        ranges = str(segment.get('motion_recovery_ranges') or '').strip()
        if ranges:
            graph['9']['inputs'].update(mode='manual_ranges', manual_ranges=ranges)
        update(message='Checking ComfyUI queues before T8 motion analysis…')
        prompt_id = _submit(analysis_graph(graph), job_id)
        update(message='Analyzing scene motion…', prompt_id=prompt_id)
        repair, analysis = _report(_wait(prompt_id), '23')
        if _sha256(source) != source_hash or _sha256(mix) != mix_hash or (selected_hash and _sha256(selected) != selected_hash):
            raise RuntimeError('The scene or original full mix changed during processing; the source was retained.')
        if not repair:
            update(state='complete', did_repair=False, output_video_path=str(source), source_sha256=source_hash,
                   output_sha256=source_hash, warnings=['T8 detected no motion requiring recovery; no new take was created.'],
                   message='No motion recovery needed; the selected take remains unchanged.')
            return
        selected = analysis.get('selected_ranges') or []
        if not any(isinstance(item, dict) and int(item.get('start_frame', meta['frames'])) < meta['frames'] for item in selected):
            update(state='complete', did_repair=False, output_video_path=str(source), source_sha256=source_hash,
                   output_sha256=source_hash, warnings=['T8 selected only padding outside the scene; the original was retained.'],
                   message='No source frames selected; the selected take remains unchanged.')
            return
        index = 0
        seen = set()
        while True:
            if index in seen:
                raise RuntimeError('T8 window collection made no progress; the source was retained.')
            seen.add(index)
            update(message=f'Refining motion window {index + 1}…')
            prompt_id = _submit(window_graph(graph, job_id, index), job_id)
            update(prompt_id=prompt_id)
            record = _wait(prompt_id)
            complete, collection = _report(record, '24')
            if complete:
                break
            missing = collection.get('missing_windows')
            if not isinstance(missing, list) or not missing or any(not isinstance(x, int) or x < 0 for x in missing):
                raise RuntimeError('T8 did not identify missing windows; the source was retained.')
            index = missing[0]
        output = (record.get('outputs') or {}).get('22') or {}
        gifs = output.get('gifs') or []
        if not gifs:
            raise RuntimeError('T8 completed without an output video; the source was retained.')
        item = gifs[-1]
        rendered = (OUTPUT_ROOT / str(item.get('subfolder') or '') / str(item.get('filename') or '')).resolve()
        if not _inside(rendered, directory.resolve()) or not rendered.is_file():
            raise RuntimeError('T8 output was not found inside this job; the source was retained.')
        candidate_dir = project / 'motion_recovery_candidates'
        candidate_dir.mkdir(exist_ok=True)
        if not _inside(candidate_dir.resolve(), project.resolve()):
            raise RuntimeError('Motion recovery output directory escapes the project.')
        candidate = candidate_dir / f'motion-{job_id}.mp4'
        temp = directory / 'validated.mp4'
        update(message='Restoring the original frame clock and soundtrack…')
        _run(['ffmpeg', '-v', 'error', '-n', '-i', str(rendered), '-i', str(source), '-map', '0:v:0', '-map', '1:a:0',
              '-vf', f'crop={meta["width"]}:{meta["height"]}:0:0,trim=end_frame={meta["frames"]},setpts=N/(24*TB)',
              '-c:v', 'libx264', '-crf', '16', '-pix_fmt', 'yuv420p', '-c:a', 'copy', '-fps_mode', 'cfr', str(temp)])
        if _video_metadata(temp) != meta or _audio_hash(temp) != _audio_hash(source):
            raise RuntimeError('Recovered scene did not retain the source frame clock, dimensions, or audio.')
        if _sha256(source) != source_hash or _sha256(mix) != mix_hash or (selected_hash and _sha256(selected) != selected_hash):
            raise RuntimeError('The scene or full mix changed during validation; the source was retained.')
        os.link(temp, candidate)
        spans = [f"{item.get('start_frame')}–{min(int(item.get('end_frame', 0)), meta['frames'] - 1)}" for item in selected
                 if isinstance(item, dict) and int(item.get('start_frame', meta['frames'])) < meta['frames']]
        warnings = ['Motion recovery is experimental; inspect moving faces and cuts.',
                    'T8 targeted frames ' + (', '.join(spans) or '(none within the scene)') + '; frames between targets and in window handles may also change.',
                    'Recovery uses the selected model, pass LoRAs, source video and full-mix audio; original image references and render-time model patches are not reapplied.']
        if settings.get('experimental_profile'):
            warnings.append('The experimental render profile is not applied to this separate T8 post-process.')
        update(state='complete', did_repair=True, message='Motion recovery complete.', output_video_path=str(candidate),
               source_sha256=source_hash, output_sha256=_sha256(candidate),
               warnings=warnings, report={'analysis': analysis, 'collection': collection})
    except Exception as exc:
        update(state='failed', message=str(exc))


def start_job(project, source, scene_id):
    project, selected = validate_source(project, source)
    segment, mix, start = auto_scene_inputs(project, scene_id)
    if not enabled(project, segment):
        raise ValueError('Motion Recovery is off for this scene.')
    session = json.loads((project / 'vrgdg_builder_session.json').read_text(encoding='utf-8-sig'))
    if str(session.get('video_engine') or '').lower() != 'minimax_h3':
        raise ValueError('Motion Recovery is available for MiniMax H3 scenes.')
    from ..minimax.settings_payload import minimax_h3_settings_for_scene
    settings = minimax_h3_settings_for_scene(session, segment)
    source, expected_source_hash = resolve_source(project, selected, segment)
    if _video_metadata(source) != _video_metadata(selected):
        raise ValueError('The pre-TaoMate source no longer matches the selected take frame clock or dimensions.')
    selected_hash = _sha256(selected) if selected != source else None
    with _lock:
        if any(job.get('state') in ('queued', 'running') for job in _jobs.values()):
            raise RuntimeError('A Motion Recovery job is already running.')
        job_id = uuid.uuid4().hex
        _jobs[job_id] = {'job_id': job_id, 'state': 'queued', 'message': 'Preparing motion recovery…',
                         'source_video_path': str(source), 'selected_video_path': str(selected),
                         'selected_sha256': selected_hash}
    threading.Thread(target=_work, args=(job_id, project, source, segment, mix, start, settings, expected_source_hash, selected, selected_hash), daemon=True).start()
    return dict(_jobs[job_id])


def run_auto_job(project, source, segment):
    job = start_job(project, source, segment.get('id'))
    while True:
        with _lock:
            result = dict(_jobs.get(job['job_id']) or {})
        if result.get('state') in ('complete', 'failed'):
            break
        time.sleep(3)
    if result.get('state') != 'complete':
        raise RuntimeError('Motion Recovery failed: ' + str(result.get('message') or 'unknown error'))
    if _sha256(result['source_video_path']) != result['source_sha256'] or _sha256(result['output_video_path']) != result['output_sha256']:
        raise RuntimeError('Motion Recovery source or result changed; original take retained.')
    if result.get('selected_sha256') and _sha256(result['selected_video_path']) != result['selected_sha256']:
        raise RuntimeError('The selected take changed during Motion Recovery; no result was selected.')
    return result


def register_motion_recovery_routes(server):
    global _registered
    if _registered or server is None:
        return

    def project_path(value):
        root = OUTPUT_ROOT.resolve()
        project = Path(str(value or '')).resolve()
        if not project.is_dir() or project == root or not _inside(project, root):
            raise ValueError('Project must be inside the Builder output directory.')
        return project

    @server.routes.get('/vrgdg/motion_recovery/config')
    async def get_config(request):
        try:
            return web.json_response({'ok': True, 'enabled': enabled(project_path(request.query.get('project_folder')), {})})
        except Exception as exc:
            return web.json_response({'ok': False, 'error': str(exc)}, status=400)

    @server.routes.post('/vrgdg/motion_recovery/config')
    async def set_config(request):
        try:
            payload = await request.json()
            project = project_path(payload.get('project_folder'))
            if not isinstance(payload.get('enabled'), bool):
                raise ValueError('enabled must be true or false.')
            atomic_write_json(str(project / 'motion_recovery.json'), {'enabled': payload['enabled']})
            return web.json_response({'ok': True, 'enabled': payload['enabled']})
        except Exception as exc:
            return web.json_response({'ok': False, 'error': str(exc)}, status=400)

    @server.routes.post('/vrgdg/motion_recovery/start')
    async def start(request):
        import asyncio
        try:
            data = await request.json()
            result = await asyncio.to_thread(start_job, data.get('project_folder'), data.get('video_path'), data.get('scene_id'))
            return web.json_response({'ok': True, **result})
        except Exception as exc:
            return web.json_response({'ok': False, 'error': str(exc)}, status=400)

    @server.routes.get('/vrgdg/motion_recovery/status/{job_id}')
    async def status(request):
        with _lock:
            job = dict(_jobs.get(request.match_info['job_id']) or {})
        if not job:
            return web.json_response({'ok': False, 'error': 'Job not found; the Builder may have restarted.'}, status=404)
        return web.json_response({'ok': True, **job})

    @server.routes.post('/vrgdg/motion_recovery/verify/{job_id}')
    async def verify(request):
        import asyncio
        with _lock:
            job = dict(_jobs.get(request.match_info['job_id']) or {})
        try:
            if job.get('state') != 'complete':
                raise ValueError('Motion Recovery job is not complete.')
            source, output = Path(job['source_video_path']), Path(job['output_video_path'])
            hashes = await asyncio.gather(asyncio.to_thread(_sha256, source), asyncio.to_thread(_sha256, output))
            if hashes != [job['source_sha256'], job['output_sha256']]:
                raise ValueError('Scene or output changed during processing; retry.')
            if job.get('selected_sha256') and await asyncio.to_thread(_sha256, Path(job['selected_video_path'])) != job['selected_sha256']:
                raise ValueError('The selected take changed during processing; retry.')
            return web.json_response({'ok': True, 'output_video_path': str(output)})
        except Exception as exc:
            return web.json_response({'ok': False, 'error': str(exc)}, status=400)

    _registered = True
