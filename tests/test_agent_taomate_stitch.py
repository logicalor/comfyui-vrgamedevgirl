import importlib
import pathlib
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))
video = importlib.import_module(f'{ROOT.name}.agent_api.orchestrator.video_orchestrator')


class TaoMateStitchGuardTests(unittest.TestCase):
    def test_unverified_or_changed_timing_stops_stitch(self):
        with tempfile.TemporaryDirectory() as temp:
            scene = pathlib.Path(temp) / 'scene.mp4'
            scene.touch()
            segment = {'id': 'one', 'video_path': str(scene), 'start': 0, 'end': 1,
                       'lyric_text': 'hello', 'lyric_cue_map': []}
            with patch.object(video, 'auto_enabled', return_value=True), patch.object(video, 'scene_auto_enabled', return_value=True):
                with self.assertRaisesRegex(video.ValidationError, 'not verified'):
                    video.build_stitch_payload(temp, {'segments': [segment]})
                segment['taomate_auto'] = {'video_path': str(scene), 'timing': [0, 2, [], 'hello', None, None]}
                with self.assertRaisesRegex(video.ValidationError, 'not verified'):
                    video.build_stitch_payload(temp, {'segments': [segment]})


if __name__ == '__main__':
    unittest.main()
