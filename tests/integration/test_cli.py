"""CLI behavior through the real launcher and fake Colab."""

import json
import os
import unittest

from tests import support
from tests.support import Case, procs_with, read


setUpModule = support.setUpModule
tearDownModule = support.tearDownModule


class CLITests(unittest.TestCase):
    def test_setup_outputs(self):
        key_file = os.path.join(support.BASE_STATE, 'api_key')
        ssh_key = os.path.join(support.BASE_STATE, 'id_ed25519')
        self.assertRegex(read(key_file), r'^sk-ds41-[0-9a-f]{48}\n$')
        self.assertEqual(os.stat(key_file).st_mode & 0o777, 0o600)
        self.assertTrue(os.path.exists(ssh_key))
        cfg = json.loads(read(os.path.join(support.BASE_STATE, 'opencode.json')))['providers']['ds41']
        self.assertEqual(cfg['settings']['baseURL'], 'http://127.0.0.1:18080/v1')
        self.assertEqual((cfg['settings']['headerTimeout'], cfg['settings']['chunkTimeout']), (1800000, 900000))
        self.assertEqual(cfg['package'], '@opencode/ai/providers/openai-compatible')
        self.assertEqual(cfg['models']['ds41-max']['limit']['context'], 262144)
        self.assertEqual(cfg['models']['ds41']['capabilities']['input'], ['text', 'image'])
        self.assertEqual(cfg['models']['ds41']['compatibility']['reasoningField'], 'reasoning_content')

    def test_06_up_status_down_foreground(self):
        c = Case(self)
        p = c.serve()
        r = c.llm('up')
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        for line in ('Starting a Colab G4 GPU', 'G4 GPU allocated', 'model downloaded (138 GB)', 'model loaded onto the GPU',
                     'warmup answer done', 'Ready after 0:', 'Base URL   http://127.0.0.1:%d/v1' % c.port, 'API key    ' + c.key):
            self.assertIn(line, r.stdout)
        self.assertNotIn('\x1b[', r.stdout)
        again = c.llm('up')
        self.assertIn('The GPU is already running', again.stdout)
        self.assertNotIn('Starting a Colab G4 GPU', again.stdout)
        self.assertEqual(c.llm('ask', 'hi').stdout.strip(), 'ok')
        st = c.llm('status')
        self.assertRegex(st.stdout, r'GPU +ready, idle 0:\d\d of 10 minutes, 1 request served, ran 0:\d\d, about 0\.\d\d compute units')
        self.assertRegex(st.stdout, r'Colab +session %s running,' % c.name)
        r = c.llm('down')
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn('Stopped · the GPU ran 0:', r.stdout)
        self.assertIsNone(c.session_json())
        c.assert_all_stopped(self)
        self.assertIsNone(p.poll())
        self.assertEqual(c.health_status(), 503)

    def test_07_up_detached_then_down(self):
        c = Case(self)
        r = c.llm('up', '--fast')
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn('131,072 tokens per request · image input off · about 118.7 tok/s', r.stdout)
        lock = json.loads(read(os.path.join(c.state, 'serve.lock')))
        self.assertEqual((lock['detached'], lock['choice']), (True, [False, 131072]))
        self.assertEqual(json.loads(read(c.res('boot_check.json')))['env']['CTX'], '262144')
        self.assertNotEqual(c.llm('up').returncode, 0)
        self.assertEqual(c.req().status, 200)
        r = c.llm('down')
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        c.wait(lambda: not procs_with(c.dir, '--detached'), 10)
        self.assertFalse(os.path.exists(os.path.join(c.state, 'serve.lock')))
        c.assert_all_stopped(self)

    def test_07b_opencode_launcher(self):
        c = Case(self)
        self.assertIn('not running', c.llm('opencode').stderr)
        fake = os.path.join(c.dir, 'bin')
        os.makedirs(fake)
        with open(os.path.join(fake, 'opencode'), 'w') as f:
            f.write('#!/bin/sh\necho "config=$OPENCODE_CONFIG args=$*"\n')
        os.chmod(os.path.join(fake, 'opencode'), 0o755)
        c.env['PATH'] = fake + os.pathsep + c.env['PATH']
        self.assertEqual(c.llm('up', '--fast').returncode, 0)
        r = c.llm('opencode', '/some/project')
        self.assertEqual(r.stdout.strip(), 'config=%s args=/some/project' % os.path.join(c.state, 'opencode.json'))
        cfg = json.loads(read(os.path.join(c.state, 'opencode.json')))['providers']['ds41']
        self.assertEqual((cfg['settings']['baseURL'], cfg['models']['ds41']['limit']['context']), ('http://127.0.0.1:%d/v1' % c.port, 131072))
        self.assertEqual(c.llm('down').returncode, 0)
        c.wait(lambda: not procs_with(c.dir, '--detached'), 10)
        c.assert_all_stopped(self)

    def test_07c_saved_settings(self):
        c = Case(self)
        del c.env['LLM_IDLE_MIN'], c.env['LLM_MAX_HOURS']
        with open(os.path.join(c.state, 'settings.json'), 'w') as f:
            json.dump({'images': False, 'context': 131072, 'effort': 'high', 'idle_min': 7, 'max_hours': 2, 'uncensor': False}, f)
        r = c.llm('up')
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn('ds41 (effort high)', r.stdout)
        self.assertIn('stops after 7 minutes without requests', r.stdout)
        env = json.loads(read(c.res('boot_check.json')))['env']
        self.assertEqual((env['CTX'], env['UNCENSOR']), ('262144', '0'))
        msgs = [{'role': 'user', 'content': 'hi'}]
        self.assertEqual([json.loads(c.req(body={'model': m, 'messages': msgs}).raw)['effort'] for m in ('ds41', 'ds41-max')], ['high', 'max'])
        self.assertIn('hard stop 2 h', c.llm('settings').stderr)
        self.assertEqual(c.llm('down').returncode, 0)
        c.wait(lambda: not procs_with(c.dir, '--detached'), 10)
        c.assert_all_stopped(self)
