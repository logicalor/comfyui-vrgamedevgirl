"""Frame-accurate, non-destructive assembly for TaoMate candidates.

The restoration service emits 25 fps; the Builder scene is currently required
to be constant-rate 24 fps. An interval is expressed in source frame indices,
with an exclusive end. The original soundtrack is copied, never retimed.
"""

import hashlib
import json
import math
import os
import subprocess
import tempfile
from pathlib import Path


class TaoMateTimelineError(ValueError):
    pass


def is_project_candidate(project, path):
    """Recognize an existing candidate without trusting paths outside a project."""
    if not str(path or '').strip():
        return False
    candidate = Path(path).resolve()
    project_root = Path(project).resolve()
    for directory, prefix in (('taomate_candidates', 'taomate-'), ('motion_recovery_candidates', 'motion-')):
        root = (project_root / directory).resolve()
        if root == project_root:
            continue
        try:
            root.relative_to(project_root)
            candidate.relative_to(root)
        except ValueError:
            continue
        return candidate.is_file() and candidate.name.startswith(prefix) and candidate.suffix.lower() == '.mp4'
    return False


def _run(command):
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if result.returncode:
        message = result.stderr.decode('utf-8', 'replace').strip()
        raise TaoMateTimelineError(message[-4000:] or f'{command[0]} failed')
    return result.stdout


def _probe(path):
    raw = _run(['ffprobe', '-v', 'error', '-count_frames', '-show_streams', '-of', 'json', str(path)])
    return json.loads(raw)['streams']


def _sha256(path):
    result = hashlib.sha256()
    with open(path, 'rb') as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def _audio_hash(path):
    result = _run(['ffmpeg', '-v', 'error', '-i', str(path), '-map', '0:a:0', '-f', 'hash', '-hash', 'sha256', '-'])
    return result.decode('ascii').strip().removeprefix('SHA256=')


def _video_metadata(path):
    streams = _probe(path)
    videos = [stream for stream in streams if stream.get('codec_type') == 'video']
    audio = [stream for stream in streams if stream.get('codec_type') == 'audio']
    if len(videos) != 1 or len(audio) != 1:
        raise TaoMateTimelineError('Expected one video stream and one original audio stream.')
    video = videos[0]
    if video.get('avg_frame_rate') != '24/1' or video.get('r_frame_rate') != '24/1':
        raise TaoMateTimelineError('Only constant 24 fps source videos are supported for now.')
    for stream in (video, audio[0]):
        start = float(stream.get('start_time') or 0)
        if not math.isfinite(start) or abs(start) > 0.001:
            raise TaoMateTimelineError('Source video and audio must start at timestamp zero.')
    count = int(video.get('nb_read_frames') or 0)
    if count <= 0:
        raise TaoMateTimelineError('Could not establish the source frame count.')
    raw = _run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
                'frame=best_effort_timestamp_time', '-of', 'csv=p=0', str(path)])
    try:
        timestamps = [float(line.split(',')[0]) for line in raw.decode('ascii').splitlines() if line.strip()]
    except (ValueError, UnicodeError) as exc:
        raise TaoMateTimelineError('Could not verify source frame timestamps.') from exc
    if len(timestamps) != count or any(not math.isfinite(t) or abs(t - i / 24) > .001 for i, t in enumerate(timestamps)):
        raise TaoMateTimelineError('Source frame timestamps are not constant 24 fps from zero.')
    return {'width': int(video['width']), 'height': int(video['height']), 'frames': count}


def _validate_intervals(intervals, count):
    if not isinstance(intervals, list) or not intervals:
        raise TaoMateTimelineError('At least one restored interval is required.')
    previous_end = 0
    result = []
    for item in intervals:
        if not isinstance(item, dict):
            raise TaoMateTimelineError('Invalid restored interval.')
        start, end = item.get('start_frame'), item.get('end_frame')
        if isinstance(start, bool) or isinstance(end, bool) or not isinstance(start, int) or not isinstance(end, int):
            raise TaoMateTimelineError('Frame boundaries must be integers.')
        if start < previous_end or start < 0 or end <= start or end > count:
            raise TaoMateTimelineError('Intervals must be ordered, non-overlapping, and within the source.')
        path = Path(str(item.get('video_path') or '')).resolve()
        if not path.is_file():
            raise TaoMateTimelineError(f'Restored video not found: {path}')
        result.append({'start_frame': start, 'end_frame': end, 'video_path': path})
        previous_end = end
    return result


def assemble_candidate(source, intervals, output):
    """Assemble a new candidate and validate timing/audio before publication.

    No source or existing output is overwritten. FFmpeg re-encodes video and
    performs nearest-frame 25→24 fps conversion; perceptual sync and identity
    still require user review. Callers must validate project paths and ensure
    restoration files belong to their own job before invoking this function.
    """
    source = Path(source).resolve()
    output = Path(output).resolve()
    if not source.is_file():
        raise TaoMateTimelineError('Source video does not exist.')
    if output == source or output.exists():
        raise TaoMateTimelineError('Candidate path already exists or equals the source.')
    if output.suffix.lower() != '.mp4' or not output.parent.is_dir():
        raise TaoMateTimelineError('Candidate must be an MP4 in an existing directory.')
    meta = _video_metadata(source)
    items = _validate_intervals(intervals, meta['frames'])
    source_hash = _sha256(source)
    source_audio_hash = _audio_hash(source)
    parts = []
    cursor = 0
    for index, item in enumerate(items, start=1):
        if cursor < item['start_frame']:
            parts.append(('source', 0, cursor, item['start_frame']))
        parts.append(('restore', index, 0, item['end_frame'] - item['start_frame']))
        cursor = item['end_frame']
    if cursor < meta['frames']:
        parts.append(('source', 0, cursor, meta['frames']))
    original_count = sum(part[0] == 'source' for part in parts)
    filters = []
    if original_count > 1:
        filters.append(f'[0:v]split={original_count}' + ''.join(f'[o{i}]' for i in range(original_count)))
    original_index = 0
    labels = []
    for index, (kind, input_index, start, end) in enumerate(parts):
        label = f'p{index}'
        labels.append(f'[{label}]')
        if kind == 'source':
            reference = '[0:v]' if original_count == 1 else f'[o{original_index}]'
            original_index += 1
            filters.append(f'{reference}trim=start_frame={start}:end_frame={end},setpts=N/(24*TB)[{label}]')
        else:
            streams = _probe(items[input_index - 1]['video_path'])
            video = next((s for s in streams if s.get('codec_type') == 'video'), None)
            if not video or int(video.get('width', 0)) != meta['width'] or int(video.get('height', 0)) != meta['height']:
                raise TaoMateTimelineError('Restored segment dimensions do not match the source.')
            if video.get('avg_frame_rate') != '25/1' or video.get('r_frame_rate') != '25/1' or abs(float(video.get('start_time') or 0)) > .001:
                raise TaoMateTimelineError('Restored segments must be 25 fps and start at timestamp zero.')
            filters.append(f'[{input_index}:v]fps=fps=24:start_time=0:round=near,trim=end_frame={end},setpts=N/(24*TB)[{label}]')
    filters.append(''.join(labels) + f'concat=n={len(parts)}:v=1:a=0[out]')
    fd, temp_name = tempfile.mkstemp(prefix='.taomate-candidate-', suffix='.mp4', dir=output.parent)
    os.close(fd)
    temp = Path(temp_name)
    try:
        command = ['ffmpeg', '-v', 'error', '-y', '-i', str(source)]
        for item in items:
            command.extend(['-i', str(item['video_path'])])
        command.extend(['-filter_complex', ';'.join(filters), '-map', '[out]', '-map', '0:a:0',
                        '-c:v', 'libx264', '-crf', '16', '-preset', 'medium', '-pix_fmt', 'yuv420p',
                        '-c:a', 'copy', '-fps_mode', 'cfr', '-movflags', '+faststart', str(temp)])
        _run(command)
        output_meta = _video_metadata(temp)
        if output_meta != meta:
            raise TaoMateTimelineError(f'Output frame count or dimensions changed: {output_meta} vs {meta}')
        if _audio_hash(temp) != source_audio_hash:
            raise TaoMateTimelineError('Decoded output audio does not match the source.')
        if _sha256(source) != source_hash:
            raise TaoMateTimelineError('Source changed during processing; candidate was not published.')
        os.link(temp, output)  # atomic, fails instead of overwriting an existing candidate
        return {'output_video_path': str(output), 'source_video_path': str(source),
                'source_sha256': source_hash, 'audio_sha256': source_audio_hash,
                'frame_count': meta['frames'], 'fps': 24, 'interval_count': len(items)}
    finally:
        temp.unlink(missing_ok=True)
