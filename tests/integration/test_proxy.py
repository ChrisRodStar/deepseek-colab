"""Proxy behavior through the real launcher and fake Colab."""

import json
import os
import threading
import unittest

from tests import support
from tests.support import HF_SECRET, Case, procs_with, read


setUpModule = support.setUpModule
tearDownModule = support.tearDownModule


class ProxyTests(unittest.TestCase):
    def test_01_stream_first_request(self):
        c = Case(self, FAKE_BOOT_S='6')
        c.serve()
        self.assertEqual(c.health_status(), 503)
        self.assertEqual(c.req(stream=True, auth=False).status, 401)
        self.assertEqual(c.calls('new'), [])
        r = c.req(stream=True)
        self.assertEqual(r.status, 200)
        self.assertLess(r.t_headers, 1.0)
        self.assertTrue(r.chunks[0][1].startswith(b': starting gpu vm (0 s)'), r.chunks[0])
        self.assertLess(r.chunks[0][0], 1.0)
        self.assertIn(': starting gpu vm (5 s)', r.comments)
        self.assertLess(r.raw.index(b': starting gpu vm (5 s)'), r.raw.index(b'data: '))
        self.assertEqual(r.content(), 'ok')
        self.assertEqual(r.data[-1], '[DONE]')
        self.assertLess(c.lines('ssh_calls.log')[0]['t'], float(read(c.res('first_token_at'))))
        self.assertTrue(c.assert_no_forward_before_gate(self))
        order = [a[0] for a in c.calls() if a[0] in ('usage', 'new', 'upload')]
        self.assertEqual(order[:3], ['usage', 'new', 'upload'])
        self.assertEqual(len(c.calls('new')), 1)
        self.assertEqual(len(procs_with(c.dir, '_watchdog')), 1)
        check = json.loads(read(c.res('boot_check.json')))
        self.assertEqual(check['missing'], [])
        self.assertEqual(check['crlf'], [])
        self.assertEqual((check['secrets'], check['secret_modes']), (['key'], ['0o600']))
        self.assertEqual((check['env']['CTX'], check['env']['MMPROJ']), ('524288', '1'))
        r2 = c.req()
        self.assertEqual((r2.status, r2.content()), (200, 'ok'))
        self.assertLess(r2.t_headers, 2.0)
        self.assertEqual(len(c.calls('new')), 1)
        self.assertNotIn(c.key, c.log())

    def test_02_nonstream_held(self):
        c = Case(self, FAKE_BOOT_S='3')
        c.serve()
        r = c.req(stream=False)
        self.assertEqual((r.status, r.content()), (200, 'ok'))
        self.assertGreaterEqual(r.t0 + r.t_headers, c.gate_at())
        self.assertEqual(r.comments, [])

    def test_02b_models_local_and_auth(self):
        c = Case(self)
        c.serve()
        r = c.req(method='GET', path='/v1/models')
        self.assertEqual(r.status, 200)
        data = json.loads(r.raw)['data']
        self.assertEqual([m['id'] for m in data], ['ds41', 'ds41-max'])
        self.assertEqual((data[0]['context_length'], data[0]['image_input']), (262144, True))
        self.assertEqual(c.req(method='GET', path='/v1/models', auth=False).status, 401)
        self.assertEqual(c.req(host='evil.example:%d' % c.port).status, 403)
        self.assertEqual(c.calls('new'), [])
        msgs = [{'role': 'user', 'content': 'hi'}]
        efforts = [json.loads(c.req(body={'model': m, 'messages': msgs, **x}).raw)['effort']
                   for m, x in (('ds41-max', {}), ('ds41', {}), ('ds41-max', {'reasoning_effort': 'low'}))]
        self.assertEqual(efforts, ['max', None, 'low'])

    def test_03_boot_failure(self):
        c = Case(self, LLM_BOOT_ENV='FAKE_MODE=fail X_EXTRA=1', FAKE_BOOT_S='1')
        c.serve()
        out = {}
        ts = [threading.Thread(target=lambda k=k: out.__setitem__(k, c.req(stream=k == 'sse'))) for k in ('sse', 'json')]
        [t.start() for t in ts]
        [t.join(60) for t in ts]
        sse, js = out['sse'], out['json']
        self.assertEqual(sse.status, 200)
        self.assertTrue(sse.comments)
        err = json.loads(sse.data[-1])['error']
        self.assertEqual(err['code'], 503)
        self.assertIn('FAILED', err['message'])
        self.assertEqual(js.status, 503)
        self.assertIn('FAILED', json.loads(js.raw)['error']['message'])
        again = c.req(stream=False)
        self.assertEqual(again.status, 503)
        self.assertLess(again.t_headers, 1.0)
        self.assertEqual(len(c.calls('new')), 1)
        env = json.loads(read(c.res('boot_check.json')))['env']
        self.assertEqual((env['FAKE_MODE'], env['X_EXTRA'], env['CTX'], env['UBATCH']), ('fail', '1', '524288', '2048'))
        self.assertEqual(c.llm('down').returncode, 0)
        c.assert_all_stopped(self)

    def test_05_concurrent(self):
        c = Case(self, FAKE_BOOT_S='2')
        c.serve()
        out = {}
        kinds = ('sse1', 'sse2', 'json')
        ts = [threading.Thread(target=lambda k=k: out.__setitem__(k, c.req(stream=k.startswith('sse')))) for k in kinds]
        [t.start() for t in ts]
        [t.join(60) for t in ts]
        self.assertEqual([(out[k].status, out[k].content()) for k in kinds], [(200, 'ok')] * 3)
        self.assertEqual(len(c.calls('new')), 1)
        ts = [threading.Thread(target=lambda k=k: out.__setitem__(k, c.req(stream=True))) for k in ('a', 'b')]
        [t.start() for t in ts]
        [t.join(30) for t in ts]
        self.assertEqual([(out[k].status, out[k].content(), out[k].comments) for k in 'ab'], [(200, 'ok', [])] * 2)

    def test_14_request_during_boot_held_until_gate(self):
        c = Case(self, FAKE_BOOT_S='4')
        c.serve()
        out = {}
        t = threading.Thread(target=lambda: out.__setitem__('sse', c.req(stream=True)))
        t.start()
        c.wait(lambda: c.lines('ssh_calls.log'), 15)
        c.wait(lambda: [f for f in c.lines('fwd.log') if not f['ok']], 15)
        self.assertFalse(os.path.exists(c.res('gate_open_at')))
        js = c.req(stream=False)
        t.join(60)
        gate, sse = c.gate_at(), out['sse']
        self.assertEqual((sse.status, sse.content(), js.status, js.content()), (200, 'ok', 200, 'ok'))
        first_data = min(t0 for t0, d in sse.chunks if b'data: ' in d)
        self.assertGreaterEqual(sse.t0 + first_data, gate)
        self.assertGreaterEqual(js.t0 + js.t_headers, gate)
        self.assertGreaterEqual(len(c.assert_no_forward_before_gate(self)), 3)
        self.assertNotIn('open failed', c.log())

    def test_15_hf_token_reaches_the_vm_only(self):
        c = Case(self, HF_TOKEN=HF_SECRET)
        c.serve()
        self.assertEqual(c.req().status, 200)
        check = json.loads(read(c.res('boot_check.json')))
        self.assertEqual((check['secrets'], check['secret_modes']), (['hf_hdr', 'key'], ['0o600']))
        self.assertNotIn(HF_SECRET, c.log())
