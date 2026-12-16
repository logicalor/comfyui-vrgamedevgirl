import importlib
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
package = types.ModuleType('seed_hunt_test_package')
package.__path__ = [str(ROOT)]
sys.modules[package.__name__] = package
seed_hunt = importlib.import_module('seed_hunt_test_package.builder.seed_hunt')


class SeedHuntPreflightTests(unittest.TestCase):
    def test_idle_and_busy_taomate(self):
        with mock.patch.object(seed_hunt, '_ensure_other_queues_idle') as others, \
             mock.patch.object(seed_hunt, '_request', return_value={'queue_running': [], 'queue_pending': []}):
            seed_hunt.require_idle()
            others.assert_called_once()
        with mock.patch.object(seed_hunt, '_ensure_other_queues_idle'), \
             mock.patch.object(seed_hunt, '_request', return_value={'queue_running': ['busy'], 'queue_pending': []}):
            with self.assertRaisesRegex(RuntimeError, 'TaoMate is busy'):
                seed_hunt.require_idle()
        with mock.patch.object(seed_hunt, '_ensure_other_queues_idle'), \
             mock.patch.object(seed_hunt, '_request', return_value={}):
            with self.assertRaisesRegex(RuntimeError, 'Cannot verify'):
                seed_hunt.require_idle()

    def test_failed_other_queue_check_is_not_ignored(self):
        with mock.patch.object(seed_hunt, '_ensure_other_queues_idle', side_effect=RuntimeError('unknown queue')):
            with self.assertRaisesRegex(RuntimeError, 'unknown queue'):
                seed_hunt.require_idle()
