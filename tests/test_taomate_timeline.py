import importlib.util
import subprocess
import tempfile
import unittest
from pathlib import Path


MODULE = Path(__file__).resolve().parents[1] / 'post_process' / 'taomate_timeline.py'
spec = importlib.util.spec_from_file_location('taomate_timeline', MODULE)
timeline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(timeline)


class TaoMateTimelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.source = self.root / 'source.mp4'
        self.restored = self.root / 'restored.mp4'
        subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'testsrc2=s=64x64:r=24:d=2',
                        '-f', 'lavfi', '-i', 'sine=frequency=440:sample_rate=44100:duration=2',
                        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-shortest', str(self.source)], check=True)
        subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'color=red:s=64x64:r=25:d=1',
                        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', str(self.restored)], check=True)

    def tearDown(self):
        self.tmp.cleanup()

    def test_candidate_preserves_frame_count_and_original_audio(self):
        output = self.root / 'candidate.mp4'
        before = timeline._sha256(self.source)
        data = timeline.assemble_candidate(self.source, [{'start_frame': 12, 'end_frame': 36, 'video_path': str(self.restored)}], output)
        self.assertEqual(data['frame_count'], 48)
        self.assertEqual(timeline._video_metadata(output)['frames'], 48)
        self.assertEqual(timeline._audio_hash(output), timeline._audio_hash(self.source))
        self.assertEqual(before, timeline._sha256(self.source))

    def test_rejects_overlap_and_preserves_source(self):
        before = timeline._sha256(self.source)
        with self.assertRaises(timeline.TaoMateTimelineError):
            timeline.assemble_candidate(self.source, [
                {'start_frame': 1, 'end_frame': 12, 'video_path': str(self.restored)},
                {'start_frame': 11, 'end_frame': 20, 'video_path': str(self.restored)},
            ], self.root / 'out.mp4')
        self.assertEqual(before, timeline._sha256(self.source))
        self.assertFalse((self.root / 'out.mp4').exists())

    def test_refuses_overwrite(self):
        output = self.root / 'existing.mp4'
        output.write_bytes(b'keep')
        with self.assertRaises(timeline.TaoMateTimelineError):
            timeline.assemble_candidate(self.source, [{'start_frame': 0, 'end_frame': 10, 'video_path': str(self.restored)}], output)
        self.assertEqual(output.read_bytes(), b'keep')

    def test_short_restoration_fails_without_publishing(self):
        output = self.root / 'short.mp4'
        with self.assertRaises(timeline.TaoMateTimelineError):
            timeline.assemble_candidate(self.source, [{'start_frame': 0, 'end_frame': 48, 'video_path': str(self.restored)}], output)
        self.assertFalse(output.exists())


if __name__ == '__main__':
    unittest.main()
