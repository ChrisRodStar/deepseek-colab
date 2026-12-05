"""Tests for logging."""

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from deepseek_colab import logging as app_logging


class LoggingTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.directory = Path(temp.name)
        self.addCleanup(temp.cleanup)

    def use_patch(self, override):
        override.start()
        self.addCleanup(override.stop)

    def test_log_redaction_and_rotation(self):
        key = 'sk-test-secret'
        self.use_patch(patch.object(app_logging, 'api_key', return_value=key))
        self.use_patch(patch.object(app_logging, 'LOG', str(self.directory / 'llm.log')))
        app_logging.log('leak %s and Authorization: Bearer abc123' % key, echo=False)
        text = Path(app_logging.LOG).read_text()
        self.assertNotIn(key, text)
        self.assertNotIn('abc123', text)
        with open(app_logging.LOG, 'a') as f:
            f.write('x' * 1100000)
        app_logging.log('after rotation', echo=False)
        self.assertTrue(os.path.exists(app_logging.LOG + '.1'))
        self.assertLess(os.path.getsize(app_logging.LOG), 1000)
