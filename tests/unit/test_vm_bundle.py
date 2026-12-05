"""Tests for vm bundle."""

import os
import tarfile
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from deepseek_colab import config, vm_bundle
from deepseek_colab.errors import StartError


class VmBundleTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.directory = Path(temp.name)
        self.addCleanup(temp.cleanup)
        self.use_patch(patch.dict(os.environ, {}, clear=True))
        self.use_patch(patch.dict(config.SETTINGS, config.DEFAULTS, clear=True))
        key = self.directory / 'api_key'
        key.write_text('sk-test-key\n')
        self.use_patch(patch.object(vm_bundle, 'KEY_FILE', key))

    def use_patch(self, override):
        override.start()
        self.addCleanup(override.stop)

    def test_vm_files_in_sync(self):
        self.assertEqual(vm_bundle.missing_vm_files(), [])

    def test_bundle_lf_and_modes(self):
        original_vm = Path(vm_bundle.VM_DIR)
        vm = self.directory / 'vmcrlf'
        files = vm_bundle.vm_files()
        for f in files:
            os.makedirs(os.path.dirname(os.path.join(vm, f)), exist_ok=True)
            with open(original_vm / f, 'rb') as a, open(os.path.join(vm, f), 'wb') as b:
                b.write(a.read().replace(b'\n', b'\r\n'))
        with patch.object(vm_bundle, 'VM_DIR', vm), patch.object(vm_bundle, 'hf_token', return_value=''):
            path = self.directory / 'bundle.tgz'
            vm_bundle.build_bundle(path)
            with tarfile.open(path) as t:
                names = {m.name: m.mode for m in t.getmembers()}
                body = {m.name: t.extractfile(m).read() for m in t.getmembers()}
        self.assertEqual(sorted(names), sorted(['vm/' + f for f in files] + ['secrets/key']))
        self.assertIn('vm/patches/series', names)
        self.assertFalse([n for n, b in body.items() if b'\r' in b])
        self.assertEqual({names[n] for n in names if not n.startswith('vm/')}, {0o600})
        self.assertEqual(os.stat(path).st_mode & 0o777, 0o600)
        self.assertEqual(body['vm/boot.sh'], (original_vm / 'boot.sh').read_bytes())

    def test_boot_env(self):
        os.environ['LLM_BOOT_ENV'] = 'DRAFT=0 X_A=1'
        try:
            envs = vm_bundle.boot_env()
            self.assertIn("CTX='524288'", envs)
            self.assertIn("MMPROJ='1'", envs)
            self.assertIn("DRAFT='0' X_A='1'", envs)
            os.environ['LLM_PROFILE'] = 'fast'
            self.assertIn("CTX='262144' UBATCH='3072' MMPROJ='0'", vm_bundle.boot_env())
            del os.environ['LLM_PROFILE']
            self.assertIn("(%s setsid nohup bash vm/boot.sh" % envs, vm_bundle.boot_cmd(envs))
            os.environ['LLM_BOOT_ENV'] = "A=it's"
            self.assertRaises(StartError, vm_bundle.boot_env)
            os.environ['LLM_BOOT_ENV'] = 'NOEQUALS'
            self.assertRaises(StartError, vm_bundle.boot_env)
        finally:
            del os.environ['LLM_BOOT_ENV']
