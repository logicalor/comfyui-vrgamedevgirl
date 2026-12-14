import importlib.util
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock


MODULE = Path(__file__).resolve().parents[2] / 'taomate-service' / 'face_guard' / '__init__.py'
spec = importlib.util.spec_from_file_location('taomate_face_guard', MODULE)
guard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard)


class FaceGuardTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.detector = Path(self.tmp.name) / 'detector.pt'
        self.detector.write_bytes(b'fixture')
        self.video = types.SimpleNamespace(scene_paths=['one.png', 'two.png'], valid=[True, True])

    def tearDown(self):
        self.tmp.cleanup()

    def run_guard(self, counts):
        counts = iter(counts)
        class YOLO:
            def __init__(self, _): pass
            def predict(self, *args, **kwargs):
                return [types.SimpleNamespace(boxes=[object()] * next(counts))]
        fake_cv2 = types.SimpleNamespace(imread=lambda _: object())
        with mock.patch.dict(sys.modules, {'ultralytics': types.SimpleNamespace(YOLO=YOLO), 'cv2': fake_cv2}):
            return guard.TaoMateSingleFaceGuard().check(self.video, str(self.detector))

    def test_all_single_faces_pass_through(self):
        self.assertIs(self.run_guard([1, 1])[0], self.video)

    def test_multiple_or_no_faces_fail_safely(self):
        for count in (0, 2):
            with self.subTest(count=count), self.assertRaises(ValueError):
                self.run_guard([1, count])

    def test_incomplete_tracking_fails_before_inference(self):
        self.video.valid = [True, False]
        with self.assertRaisesRegex(ValueError, 'missing or uncertain'):
            self.run_guard([1, 1])


if __name__ == '__main__':
    unittest.main()
