import importlib
import json
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
package = types.ModuleType('taomate_test_package')
package.__path__ = [str(ROOT)]
sys.modules[package.__name__] = package
jobs = importlib.import_module('taomate_test_package.post_process.taomate_jobs')


class TaoMateJobTests(unittest.TestCase):
    def test_vocal_coverage_checks_every_touched_frame(self):
        cues = [{'type': 'vocal', 'text': 'word', 'vocal_start': 3.82, 'vocal_end': 4.34}]
        intervals = [{'start_frame': 49, 'end_frame': 104}]
        missed = jobs.vocal_coverage(cues, intervals, 231, has_lyrics=True)
        self.assertEqual(missed[0]['missing_frames'], [104])
        intervals[0]['end_frame'] = 105
        self.assertEqual(jobs.vocal_coverage(cues, intervals, 231, has_lyrics=True), [])

    def test_vocal_coverage_fails_closed_on_missing_or_invalid_timing(self):
        with self.assertRaises(jobs.TaoMateTimelineError):
            jobs.vocal_coverage([], [], 240, has_lyrics=True)
        with self.assertRaises(jobs.TaoMateTimelineError):
            jobs.vocal_coverage([{'type': 'vocal', 'start': 2, 'end': float('nan')}], [], 240)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.project = self.root / 'project'
        self.project.mkdir()
        self.source = self.project / 'scene.mp4'
        subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'testsrc2=s=64x64:r=24:d=2',
                        '-f', 'lavfi', '-i', 'sine=frequency=440:sample_rate=44100:duration=2',
                        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-shortest', str(self.source)], check=True)

    def tearDown(self):
        self.tmp.cleanup()

    def test_source_must_be_inside_selected_project(self):
        self.assertEqual(jobs.validate_source(self.project, self.source, self.root), (self.project, self.source))
        with self.assertRaises(jobs.TaoMateTimelineError):
            jobs.validate_source(self.project, self.root / 'outside.mp4', self.root)
        with self.assertRaises(jobs.TaoMateTimelineError):
            jobs.validate_source(self.root, self.source, self.root)

    def test_extracted_clip_has_correct_frames_and_audio(self):
        clip = self.root / 'clip.mkv'
        jobs._extract(self.source, clip, 12, 36)
        meta = jobs._video_metadata(clip)
        self.assertEqual(meta['frames'], 24)
        self.assertTrue(jobs._audio_hash(clip))

    def test_auto_inputs_use_project_full_mix_and_scene_offset(self):
        mix = self.project / 'project_audio.wav'
        subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'sine=frequency=880:duration=3', str(mix)], check=True)
        session = {'audio_path': str(mix), 'segments': [{'id': 's2', 'start': 1.0}]}
        (self.project / 'vrgdg_builder_session.json').write_text(json.dumps(session))
        segment, audio, offset = jobs.auto_scene_inputs(self.project, 's2')
        self.assertEqual(audio, mix)
        self.assertEqual(offset, 1.0)
        clip = self.root / 'fullmix.mkv'
        jobs._extract(self.source, clip, 0, 24, audio, offset)
        self.assertNotEqual(jobs._audio_hash(clip), jobs._audio_hash(self.source))
        self.assertEqual(segment['id'], 's2')

    def test_auto_inputs_refuse_timing_stem(self):
        stem = self.project / 'timing_stem.wav'
        stem.write_bytes(b'fixture')
        (self.project / 'vrgdg_builder_session.json').write_text(json.dumps({'audio_path': str(stem), 'segments': [{'id': 's', 'start': 0}]}))
        with self.assertRaisesRegex(jobs.TaoMateTimelineError, 'timing stem'):
            jobs.auto_scene_inputs(self.project, 's')

    def test_scene_override_wins_over_project_setting(self):
        config = self.project / 'taomate_auto.json'
        config.write_text(json.dumps({'enabled': True, 'mode': 'auto_select'}))
        self.assertTrue(jobs.scene_auto_enabled(self.project, {}))
        self.assertFalse(jobs.scene_auto_enabled(self.project, {'taomate_enabled': False}))
        config.write_text(json.dumps({'enabled': False, 'mode': 'auto_select'}))
        self.assertFalse(jobs.scene_auto_enabled(self.project, {}))
        self.assertTrue(jobs.scene_auto_enabled(self.project, {'taomate_enabled': True}))

    def test_graph_uses_original_clip_audio_and_guard(self):
        graph = jobs._graph('/shared/clip.mkv', '.taomate-jobs/id/out')
        self.assertEqual(graph['2']['inputs']['audio_path'], '')
        self.assertEqual(graph['9']['class_type'], 'TaoMateSingleFaceGuard')
        self.assertEqual(graph['4']['inputs']['video'], ['9', 0])
        self.assertEqual(graph['5']['inputs']['result'], ['4', 0])

    def test_ambiguous_guard_failure_is_reported_as_skipped(self):
        response = {'prompt': {'status': {'status_str': 'error', 'messages': [
            ['execution_error', {'node_id': '9', 'exception_message': 'Two faces'}],
        ]}}}
        with mock.patch.object(jobs, '_request', return_value=response):
            self.assertEqual(jobs._wait('prompt'), {'skipped': 'Two faces'})

    def test_model_failure_is_not_misreported_as_a_skip(self):
        response = {'prompt': {'status': {'status_str': 'error', 'messages': [
            ['execution_error', {'node_id': '4', 'exception_message': 'out of memory'}],
        ]}}}
        with mock.patch.object(jobs, '_request', return_value=response):
            with self.assertRaisesRegex(RuntimeError, 'out of memory'):
                jobs._wait('prompt')

    def test_work_creates_candidate_and_preserves_audio(self):
        result = {}
        def fake_request(path, payload=None, timeout=30):
            if path == '/queue':
                return {'queue_running': [], 'queue_pending': []}
            if path == '/prompt':
                clip = payload['prompt']['2']['inputs']['video_path']
                destination = self.root / (payload['prompt']['5']['inputs']['filename_prefix'] + '_result.mp4')
                subprocess.run(['ffmpeg', '-v', 'error', '-i', clip, '-vf', 'fps=25', '-an',
                                '-c:v', 'libx264', '-pix_fmt', 'yuv420p', str(destination)], check=True)
                result['path'] = str(destination)
                return {'prompt_id': 'test-prompt'}
            raise AssertionError(path)
        def fake_wait(_):
            return {'outputs': {'5': {'text': [result['path']]}}}
        with mock.patch.object(jobs, 'OUTPUT_ROOT', self.root), mock.patch.object(jobs, '_request', side_effect=fake_request), \
             mock.patch.object(jobs, '_wait', side_effect=fake_wait), mock.patch.object(jobs, '_ensure_other_queues_idle'), \
             mock.patch.object(jobs, 'detect_shots', return_value=[(0, 24), (24, 48)]):
            jobs._jobs['test'] = {'state': 'queued'}
            try:
                jobs._work('test', self.project, self.source)
                self.assertEqual(jobs._jobs['test']['state'], 'complete', jobs._jobs['test'])
                candidate = Path(jobs._jobs['test']['output_video_path'])
                self.assertTrue(candidate.is_file())
                self.assertEqual(jobs._audio_hash(candidate), jobs._audio_hash(self.source))
                self.assertEqual(jobs._video_metadata(candidate)['frames'], 48)
            finally:
                jobs._jobs.pop('test', None)

    def test_failed_reference_retries_without_covering_initial_frames(self):
        result = {}
        def fake_request(path, payload=None, timeout=30):
            if path == '/queue':
                return {'queue_running': [], 'queue_pending': []}
            if path == '/prompt':
                clip = payload['prompt']['2']['inputs']['video_path']
                destination = self.root / (payload['prompt']['5']['inputs']['filename_prefix'] + '_result.mp4')
                subprocess.run(['ffmpeg', '-v', 'error', '-i', clip, '-vf', 'fps=25', '-an', '-c:v', 'libx264', str(destination)], check=True)
                result['path'] = str(destination)
                return {'prompt_id': 'prompt'}
            raise AssertionError(path)
        calls = []
        def fake_wait(_):
            calls.append(1)
            if len(calls) == 1:
                raise RuntimeError('TaoMate failed at node 3: reference failed')
            return {'outputs': {'5': {'text': [result['path']]}}}
        cues = [{'type': 'vocal', 'vocal_start': 0.1, 'vocal_end': 0.4}]
        with mock.patch.object(jobs, 'OUTPUT_ROOT', self.root), mock.patch.object(jobs, '_request', side_effect=fake_request), \
             mock.patch.object(jobs, '_wait', side_effect=fake_wait), mock.patch.object(jobs, '_ensure_other_queues_idle'), \
             mock.patch.object(jobs, 'detect_shots', return_value=[(0, 48)]):
            jobs._jobs['retry'] = {'state': 'queued'}
            try:
                jobs._work('retry', self.project, self.source, cues, True)
                job = jobs._jobs['retry']
                self.assertEqual(job['state'], 'complete', job)
                self.assertEqual(job['intervals'][0]['start_frame'], 9)
                self.assertTrue(job['uncovered_vocals'])
                self.assertTrue(job['warnings'])
            finally:
                jobs._jobs.pop('retry', None)


if __name__ == '__main__':
    unittest.main()
