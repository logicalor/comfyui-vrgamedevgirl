import importlib
import hashlib
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

root = Path(__file__).resolve().parents[1]
pkg = types.ModuleType('motion_test_package')
pkg.__path__ = [str(root)]
sys.modules[pkg.__name__] = pkg
motion = importlib.import_module('motion_test_package.post_process.motion_recovery')
timeline = importlib.import_module('motion_test_package.post_process.taomate_timeline')


class MotionRecoveryTests(unittest.TestCase):
    def test_native_padding_never_discards_frames(self):
        for frames in range(1, 500):
            n = motion.native_length(frames)
            self.assertGreaterEqual(n, frames)
            self.assertEqual((n - 5) % 17, 0)
            self.assertLess(n - frames, 17)

    def test_override_and_project_default(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertFalse(motion.enabled(d, {}))
            (Path(d) / 'motion_recovery.json').write_text(json.dumps({'enabled': True}))
            self.assertTrue(motion.enabled(d, {}))
            self.assertFalse(motion.enabled(d, {'motion_recovery_enabled': False}))
            self.assertTrue(motion.enabled(d, {'motion_recovery_enabled': True}))
            (Path(d) / 'motion_recovery.json').write_text(json.dumps({'enabled': 'false'}))
            self.assertFalse(motion.enabled(d, {}))

    def test_graph_keeps_selected_model_and_lora_order_and_audio(self):
        settings = {'diffusion_model_name': 'unfamiliar.safetensors', 'clip_name': 'clip',
                    'video_vae_name': 'video', 'audio_vae_name': 'audio', 'render_pass': 'two_pass',
                    'two_pass_lora_name': 'turbo', 'two_pass_lora_strength': .8, 'use_loras': True,
                    'lora_count': 2, 'loras': [{'name': 'a', 'apply_to': 'both', 'strength': .4},
                                               {'name': 'b', 'apply_to': 'pass2', 'strength': .6}],
                    'two_pass_pass2_steps': 4, 'two_pass_pass2_sampler': 'euler', 'two_pass_pass2_scheduler': 'simple'}
        graph = motion.build_graph('/input.mkv', '/full-mix.wav', '.motion/x',
                                   {'width': 1024, 'height': 576}, 243, settings, 'test',
                                   resolve=lambda category, name: name)
        self.assertEqual(graph['11']['inputs']['model_name'], 'unfamiliar.safetensors')
        self.assertEqual([graph[str(i)]['inputs']['lora_name'] for i in (30, 31, 32)], ['turbo', 'a', 'b'])
        self.assertEqual(graph['32']['inputs']['model'], ['31', 0])
        self.assertEqual(graph['12']['inputs']['model'], ['32', 0])
        self.assertEqual(graph['10']['inputs']['source_audio'], ['2', 0])
        self.assertEqual(graph['20']['inputs']['audio_mode'], 'pass1_original')
        self.assertEqual(graph['21']['inputs']['baseline_frames'], ['1', 0])
        self.assertEqual(graph['22']['inputs']['images'], ['21', 0])
        self.assertEqual(graph['22']['inputs']['filename_prefix'], '.motion/x')
        window = motion.window_graph(graph, 'unique', 3)
        self.assertEqual(window['40']['inputs']['window_index'], 3)
        self.assertEqual(window['10']['inputs']['motion_plan'], ['40', 1])
        self.assertEqual(window['15']['inputs']['ref_videos.ref_video_0'], ['40', 0])
        self.assertEqual(window['21']['inputs']['repaired_frames'], ['41', 0])
        self.assertEqual(window['24']['inputs']['did_repair'], ['41', 2])
        self.assertNotIn('40', graph)
        analysis = motion.analysis_graph(graph)
        self.assertNotIn('10', analysis)
        self.assertEqual(analysis['23']['inputs']['did_repair'], ['9', 2])

    def test_missing_or_invalid_report_fails_closed(self):
        with self.assertRaisesRegex(RuntimeError, 'decision'):
            motion._report({'outputs': {}}, '24')
        with self.assertRaisesRegex(RuntimeError, 'invalid motion report'):
            motion._report({'outputs': {'24': {'did_repair': [True], 'report': ['bad']}}}, '24')

    def test_failures_do_not_masquerade_as_skipped(self):
        record = {'id': {'status': {'messages': [['execution_error', {'node_id': '18', 'exception_message': 'OOM'}]]}}}
        with mock.patch.object(motion, '_request', return_value=record):
            with self.assertRaisesRegex(RuntimeError, 'OOM'):
                motion._wait('id')

    def test_busy_other_queue_prevents_submission(self):
        def request(base, path, payload=None, timeout=15):
            return {'queue_running': ['other job'] if 'taomate' in base else [], 'queue_pending': []}
        with mock.patch.object(motion, '_request', side_effect=request):
            with self.assertRaisesRegex(RuntimeError, 'TaoMate queue is busy'):
                motion.ensure_queues_idle()

    def test_unknown_model_is_delegated_but_bad_shapes_raise(self):
        settings = {'diffusion_model_name': 'unknown-model', 'clip_name': 'unknown-clip',
                    'video_vae_name': 'video', 'audio_vae_name': 'audio', 'render_pass': 'single',
                    'steps': 7, 'sampler_name': 'euler', 'scheduler': 'simple'}
        graph = motion.build_graph('/clip', '/mix', '.motion/fixture', {'width': 64, 'height': 64}, 39,
                                   settings, '', resolve=lambda category, name: name)
        self.assertEqual(graph['11']['inputs']['model_name'], 'unknown-model')
        self.assertEqual(graph['12']['inputs']['steps'], 7)
        with self.assertRaises(ValueError):
            motion.native_length(0)

    def test_candidate_persistence_recognizes_only_project_files(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d) / 'motion_recovery_candidates'
            folder.mkdir()
            video = folder / 'motion-abc.mp4'
            video.touch()
            self.assertTrue(timeline.is_project_candidate(d, video))
            self.assertFalse(timeline.is_project_candidate(d, folder / 'other.mp4'))

    def test_candidate_directory_symlink_cannot_escape_project(self):
        with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as other:
            folder = Path(d) / 'motion_recovery_candidates'
            folder.symlink_to(other, target_is_directory=True)
            video = Path(other) / 'motion-abc.mp4'
            video.touch()
            self.assertFalse(timeline.is_project_candidate(d, video))

    def test_taomate_source_is_found_and_hash_verified(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            project = root / 'project'; project.mkdir()
            candidates = project / 'taomate_candidates'; candidates.mkdir()
            selected = candidates / ('taomate-' + 'a' * 32 + '.mp4'); selected.write_bytes(b'tao')
            source = project / 'original.mp4'; source.write_bytes(b'original')
            digest = hashlib.sha256(b'original').hexdigest()
            report = root / '.taomate-jobs' / ('a' * 32); report.mkdir(parents=True)
            (report / 'report.json').write_text(json.dumps({'result': {'output_video_path': str(selected),
                'source_video_path': str(source), 'source_sha256': digest}}))
            with mock.patch.object(motion, 'OUTPUT_ROOT', root):
                self.assertEqual(motion.resolve_source(project, selected, {}), (source, digest))
                backup = project / 'backup.mp4'; backup.write_bytes(b'original')
                source.write_bytes(b'replaced')
                self.assertEqual(motion.resolve_source(project, selected, {'video_history': [str(backup)]}), (backup, digest))
                backup.write_bytes(b'also replaced')
                with self.assertRaisesRegex(ValueError, 'changed or is no longer'):
                    motion.resolve_source(project, selected, {'video_history': [str(backup)]})

    def test_taomate_without_matching_job_is_not_guessed(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); folder = root / 'taomate_candidates'; folder.mkdir()
            take = folder / ('taomate-' + 'b' * 32 + '.mp4'); take.touch()
            with mock.patch.object(motion, 'OUTPUT_ROOT', root):
                with self.assertRaisesRegex(ValueError, 'selected take was not changed'):
                    motion.resolve_source(root, take, {})


if __name__ == '__main__':
    unittest.main()
