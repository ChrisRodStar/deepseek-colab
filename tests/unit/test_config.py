"""Tests for config."""

import os
import unittest
from unittest.mock import patch

from deepseek_colab import model_profiles, vm_bundle


class ConfigTests(unittest.TestCase):
    def setUp(self):
        self.use_patch(patch.dict(os.environ, {}, clear=True))

    def use_patch(self, override):
        override.start()
        self.addCleanup(override.stop)

    def test_images_and_context_pick_a_measured_layout(self):
        cases = {('0', '262144'): ("CTX='524288'", "MMPROJ='0'", "MOE_CACHE_MIB='70430'", "DMA='0'"),
                 ('1', '64K'): ("CTX='131072'", "MMPROJ='1'", "MOE_CACHE_MIB='70430'", "DMA='0'"),
                 ('0', '32k'): ("CTX='65536'", "MMPROJ='0'", "MOE_CACHE_MIB='74231'", "DMA='1'"),
                 ('0', '131072'): ("CTX='262144'", "UBATCH='3072'", "MMPROJ='0'", "DMA='1'")}
        try:
            for (images, context), want in cases.items():
                os.environ['LLM_IMAGES'], os.environ['LLM_CONTEXT'] = images, context
                envs = vm_bundle.boot_env()
                for w in want:
                    self.assertIn(w, envs, (images, context))
        finally:
            del os.environ['LLM_IMAGES'], os.environ['LLM_CONTEXT']
        self.assertEqual([model_profiles.context_value(v) for v in ('300000', '5000', '262K', 'abc', '4095')], [None, 5120, 262144, None, None])
