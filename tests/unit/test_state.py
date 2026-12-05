"""Tests for state."""

import json
import os
import subprocess
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from deepseek_colab import state


class StateTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.directory = Path(temp.name)
        self.addCleanup(temp.cleanup)
        self.use_patch(patch.object(state, 'STATE', self.directory))
        self.use_patch(patch.object(state, 'LOCK', self.directory / 'serve.lock'))

    def use_patch(self, override):
        override.start()
        self.addCleanup(override.stop)

    def test_lock_stale_and_busy(self):
        self.assertIsNone(state.take_lock({'port': 1}))
        self.assertEqual(state.take_lock({'port': 2})['pid'], os.getpid())
        state.release_lock()
        self.assertFalse(os.path.exists(state.LOCK))
        p = subprocess.Popen(['true'])
        p.wait()
        with open(state.LOCK, 'w') as f:
            json.dump({'pid': p.pid, 'start': '1', 'port': 9}, f)
        self.assertIsNone(state.take_lock({'port': 3}))
        state.release_lock()
        open(state.LOCK, 'w').close()
        self.assertTrue(state.take_lock({'port': 4})['busy'])
        os.utime(state.LOCK, (time.time() - 60, time.time() - 60))
        self.assertIsNone(state.take_lock({'port': 5}))
        state.release_lock()
