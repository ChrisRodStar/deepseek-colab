"""SessionLifecycle behavior through the real launcher and fake Colab."""

import json
import os
import signal
import subprocess
import time
import unittest

from tests import support
from tests.support import FAKE_COLAB, Case


setUpModule = support.setUpModule
tearDownModule = support.tearDownModule


class SessionLifecycleTests(unittest.TestCase):
    def test_03b_busy_pool_message_and_wait(self):
        # a full G4 pool answers 503: the error must say so, blame neither the plan nor the balance, and never wait on a plan error
        c = Case(self, FAKE_NEW_BUSY='2')
        c.serve()
        r = c.llm('up')
        self.assertNotEqual(r.returncode, 0)
        self.assertIn('no G4 GPU free right now', r.stdout)
        self.assertIn('nothing was charged', r.stdout)
        self.assertIn('up --wait 30', r.stdout)
        self.assertNotIn('no G4 GPU from Colab (none free', r.stdout)
        self.assertEqual(len(c.calls('new')), 2)
        self.assertEqual(c.sessions(), {})
        self.assertEqual(c.req().status, 503)
        # with --wait the allocator is asked again until a machine frees up, and the wait is visible in the live line
        c = Case(self, FAKE_NEW_BUSY='2', FAKE_BOOT_S='1.5')
        c.env['LLM_WAIT_GAP'] = '1'
        r = c.llm('up', '--wait', '1', timeout=90)
        self.assertIn('waiting up to 1 minute for a free machine', r.stdout)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn('Ready after', r.stdout)
        self.assertGreaterEqual(len(c.calls('new')), 3)
        self.assertEqual(c.req().status, 200)
        self.assertEqual(c.llm('down').returncode, 0)
        c.assert_all_stopped(self)

    def test_04_idle_stop_and_restart(self):
        c = Case(self, LLM_IDLE_MIN='0.05')
        c.serve()
        r = c.req()
        self.assertEqual((r.status, r.content()), (200, 'ok'))
        t_end = time.time()
        c.wait(lambda: c.sessions() == {}, 20)
        self.assertGreater(time.time() - t_end, 2.5)
        self.assertIn('idle', c.log())
        c.assert_all_stopped(self)
        self.assertEqual(c.health_status(), 503)
        r = c.req(stream=True)
        self.assertEqual((r.status, r.content()), (200, 'ok'))
        self.assertEqual(len(c.calls('new')), 2)

    def test_08_lock_blocks_second_serve(self):
        c = Case(self)
        p = c.serve()
        r = c.llm('serve', timeout=20)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn('already running', r.stderr)
        os.kill(p.pid, signal.SIGKILL)
        p.wait(10)
        self.assertTrue(os.path.exists(os.path.join(c.state, 'serve.lock')))
        c.serve()
        self.assertEqual(c.health_status(), 503)

    def test_09_watchdog_stops_vm_when_proxy_dies(self):
        c = Case(self, LLM_IDLE_MIN='0.05')
        p = c.serve()
        self.assertEqual(c.req().status, 200)
        os.kill(p.pid, signal.SIGKILL)
        t_kill = time.time()
        c.wait(lambda: c.sessions() == {}, 20)
        self.assertGreater(time.time() - t_kill, 2.5)
        self.assertIn('proxy gone', c.log())
        r = c.llm('down')
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIsNone(c.session_json())
        c.assert_all_stopped(self)

    def test_10_watchdog_hard_cap(self):
        c = Case(self, LLM_MAX_HOURS='0.0025')
        p = c.serve()
        self.assertEqual(c.req().status, 200)
        t0 = c.session_json()['t0']
        os.kill(p.pid, signal.SIGKILL)
        c.wait(lambda: c.sessions() == {}, 25)
        self.assertGreater(time.time(), t0 + 9)
        self.assertIn('watchdog %s: hard stop' % c.name, c.log())
        self.assertEqual(c.llm('down').returncode, 0)
        c.assert_all_stopped(self)

    def test_11_proxy_hard_cap(self):
        c = Case(self, LLM_MAX_HOURS='0.0025')
        p = c.serve()
        self.assertEqual(c.req().status, 200)
        c.wait(lambda: c.sessions() == {}, 25)
        c.wait(lambda: 'stopping the VM (hard stop' in c.log(), 10)
        c.wait(lambda: c.session_json() is None, 10)
        c.assert_all_stopped(self)
        self.assertIsNone(p.poll())

    def test_12_vm_lost_no_tunnel_respawn(self):
        c = Case(self)
        c.serve()
        self.assertEqual(c.req().status, 200)
        r = subprocess.run(FAKE_COLAB.split() + ['stop', '-s', c.name], env=c.env, capture_output=True, text=True, timeout=20)
        self.assertEqual(r.returncode, 0)
        c.wait(lambda: c.session_json() is None, 20)
        c.assert_all_stopped(self)
        self.assertEqual(len(c.lines('ssh_calls.log')), 1)
        r = c.req(stream=True)
        self.assertEqual((r.status, r.content()), (200, 'ok'))
        self.assertEqual(len(c.calls('new')), 2)

    def test_13_sigterm_stops_vm(self):
        c = Case(self)
        p = c.serve()
        self.assertEqual(c.req().status, 200)
        p.send_signal(signal.SIGTERM)
        p.wait(20)
        self.assertEqual(c.sessions(), {})
        self.assertIsNone(c.session_json())
        c.assert_all_stopped(self)
        self.assertFalse(os.path.exists(os.path.join(c.state, 'serve.lock')))

    def test_16_failed_boot_keeps_the_g4_and_up_resumes_it(self):
        # a failed boot must not stop the G4: the next `up` adopts it and retries only the failed step
        c = Case(self, LLM_BOOT_ENV='FAKE_MODE=failonce', FAKE_BOOT_S='1')
        c.serve()
        r = c.req(timeout=120)
        self.assertEqual(r.status, 503)
        self.assertIn('FAILED', json.loads(r.data[-1] if r.data else r.raw)['error']['message'])
        c.wait(lambda: (c.session_json() or {}).get('resume') == 1, 15)
        self.assertEqual(len(c.sessions()), 1)  # the G4 is still there
        c.wait(lambda: 'kept for resume' in c.log(), 10)
        r = c.llm('up', timeout=120)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn('Resuming the Colab G4 GPU', r.stdout)
        self.assertEqual(c.req().status, 200)
        self.assertEqual(len(c.calls('new')), 1)  # no second G4 was allocated
        c.llm('down')
        c.assert_all_stopped(self)

    def test_17_resume_gives_up_after_the_retry_budget(self):
        # a session that keeps failing is stopped for good once LLM_RESUME_TRIES is spent
        c = Case(self, LLM_BOOT_ENV='FAKE_MODE=fail', FAKE_BOOT_S='1', LLM_RESUME_TRIES='1')
        c.serve()
        self.assertEqual(c.req(timeout=120).status, 503)
        c.wait(lambda: (c.session_json() or {}).get('resume') == 1, 15)
        self.assertNotEqual(c.llm('up', timeout=120).returncode, 0)
        c.wait(lambda: c.sessions() == {} and c.session_json() is None, 20)
        self.assertEqual(len(c.calls('new')), 1)
        self.assertGreaterEqual(len(c.calls('stop')), 1)
        c.assert_all_stopped(self)

    def test_retained_gpu_survives_proxy_exit_and_is_adopted_by_new_up(self):
        c = Case(self, LLM_BOOT_ENV='FAKE_MODE=failonce', FAKE_BOOT_S='1')
        proxy = c.serve()
        self.assertEqual(c.req(timeout=120).status, 503)
        c.wait(lambda: 'kept for resume' in c.log(), 10)

        proxy.send_signal(signal.SIGTERM)
        self.assertEqual(proxy.wait(20), 0)
        self.assertEqual(list(c.sessions()), [c.name])

        result = c.llm('up', timeout=120)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(c.req().status, 200)
        self.assertEqual(len(c.calls('new')), 1)
        self.assertEqual(c.llm('down').returncode, 0)
        c.assert_all_stopped(self)
