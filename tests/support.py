"""Offline CLI, Colab, and proxy fixtures for integration tests."""
import http.client
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time

sys.dont_write_bytecode = True
TESTS = os.path.dirname(os.path.abspath(__file__))
FAKES = os.path.join(TESTS, 'fakes')
ROOT = os.path.dirname(TESTS)
LLM = os.path.join(ROOT, 'llm.py')
VM_DIR = os.path.join(ROOT, 'vm')
PY = sys.executable
FAKE_COLAB = '%s -B %s' % (PY, os.path.join(FAKES, 'fake_colab.py'))
FAKE_SSH = '%s -B %s' % (PY, os.path.join(FAKES, 'fake_ssh.py'))
HF_SECRET = 'hf_FAKE0123456789'
TMP, BASE_STATE, COUNTER = None, None, [0]


def clean_env():
    env = {k: v for k, v in os.environ.items() if not k.startswith(('LLM_', 'FAKE_')) and k not in ('HF_TOKEN', 'CTX', 'MMPROJ')}
    env['PATH'] = os.pathsep.join(p for p in env.get('PATH', '').split(os.pathsep) if '.local/bin' not in p)
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    return env


def kill_matching(token):
    """Kills every process of this user whose environment mentions token (the per-run temp dir)."""
    for d in os.listdir('/proc'):
        if not d.isdigit() or int(d) == os.getpid():
            continue
        try:
            with open('/proc/%s/environ' % d, 'rb') as f:
                if token.encode() in f.read():
                    os.kill(int(d), signal.SIGKILL)
        except OSError:
            pass


def procs_with(token, word):
    out = []
    for d in os.listdir('/proc'):
        if not d.isdigit():
            continue
        try:
            with open('/proc/%s/environ' % d, 'rb') as f:
                env = f.read()
            with open('/proc/%s/cmdline' % d, 'rb') as f:
                cmd = f.read()
            with open('/proc/%s/stat' % d) as f:
                zombie = f.read().rsplit(')', 1)[1].split()[0] == 'Z'
        except OSError:
            continue
        if token.encode() in env and word.encode() in cmd and not zombie:
            out.append(int(d))
    return out


def read(path):
    with open(path, errors='replace') as f:
        return f.read()


def setUpModule():
    global TMP, BASE_STATE
    root = os.environ.get('LLM_TEST_TMP')
    if root:
        os.makedirs(root, exist_ok=True)
    TMP = tempfile.mkdtemp(prefix='run-', dir=root)
    BASE_STATE = os.path.join(TMP, 'state0')
    os.makedirs(os.path.join(TMP, 'fake0'))
    env = dict(clean_env(), LLM_STATE=BASE_STATE, HOME=os.path.join(TMP, 'home'), LLM_COLAB=FAKE_COLAB, FAKE_COLAB_DIR=os.path.join(TMP, 'fake0'))
    r = subprocess.run([PY, '-B', LLM, 'setup'], env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and 'Setup done' in r.stdout, r.stdout + r.stderr


def tearDownModule():
    kill_matching(TMP)
    shutil.rmtree(TMP, ignore_errors=True)


class Resp:
    def __init__(self, status, t0, t_headers, chunks, headers):
        self.status, self.t0, self.t_headers, self.chunks, self.headers = status, t0, t_headers, chunks, headers
        self.raw = b''.join(c for t, c in chunks)
        self.lines = self.raw.decode('utf-8', 'replace').split('\n')
        self.comments = [l for l in self.lines if l.startswith(':')]
        self.data = [l[6:] for l in self.lines if l.startswith('data: ')]

    def content(self):
        if not self.data:
            return json.loads(self.raw)['choices'][0]['message']['content']
        out = ''
        for d in self.data:
            if d != '[DONE]':
                for ch in json.loads(d).get('choices', []):
                    out += ch['delta'].get('content') or ''
        return out


class Case:
    def __init__(self, test, **env):
        COUNTER[0] += 1
        n = COUNTER[0]
        self.dir = tempfile.mkdtemp(prefix='%s-' % test.id().split('.')[-1], dir=TMP)
        self.state, self.fake = os.path.join(self.dir, 'state'), os.path.join(self.dir, 'fake')
        shutil.copytree(BASE_STATE, self.state)
        os.makedirs(self.fake)
        self.port, self.vm_port, self.name = 28100 + 3 * n, 28101 + 3 * n, 'case%d' % n
        assert self.port + 2 < 28500
        self.env = dict(clean_env(), LLM_STATE=self.state, LLM_COLAB=FAKE_COLAB, LLM_SSH_CMD=FAKE_SSH, LLM_SESSION=self.name,
                        LLM_PORT=str(self.port), LLM_TUNNEL_PORT=str(28500 + 5 * n), LLM_POLL_S='0.3', LLM_IDLE_MIN='10',
                        LLM_MAX_HOURS='1', LLM_VM_DIR=VM_DIR, FAKE_COLAB_DIR=self.fake, FAKE_VM_PORT=str(self.vm_port),
                        FAKE_VM_INNER_PORT=str(self.vm_port + 1),
                        FAKE_BOOT_S='1.5', HOME=os.path.join(self.dir, 'home'))
        self.env.update(env)
        assert 'fake_colab.py' in self.env['LLM_COLAB'] and 'fake_ssh.py' in self.env['LLM_SSH_CMD']
        assert all(28000 <= int(self.env[k]) <= 28999 for k in ('LLM_PORT', 'LLM_TUNNEL_PORT', 'FAKE_VM_PORT', 'FAKE_VM_INNER_PORT'))
        self.key = read(os.path.join(self.state, 'api_key')).strip()
        self.procs, self.outs = [], []
        test.addCleanup(self.cleanup)

    def cleanup(self):
        for p in self.procs:
            if p.poll() is None:
                p.send_signal(signal.SIGTERM)
        for p in self.procs:
            try:
                p.wait(15)
            except subprocess.TimeoutExpired:
                pass
        kill_matching(self.dir)
        for f in self.outs:
            f.close()

    def llm(self, *args, timeout=60):
        return subprocess.run([PY, '-B', LLM] + list(args), env=self.env, capture_output=True, text=True, timeout=timeout)

    def serve(self):
        out = open(os.path.join(self.dir, 'serve%d.out' % len(self.procs)), 'w')
        self.outs.append(out)
        p = subprocess.Popen([PY, '-B', LLM, 'serve'], env=self.env, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
        self.procs.append(p)
        self.wait(lambda: self.health_status() is not None or p.poll() is not None, 10)
        assert p.poll() is None, read(out.name)
        return p

    def health_status(self):
        try:
            return self.req(method='GET', path='/health', timeout=3).status
        except OSError:
            return None

    def req(self, stream=False, path='/v1/chat/completions', auth=True, method='POST', body=None, timeout=60, host=None):
        conn = http.client.HTTPConnection('127.0.0.1', self.port, timeout=timeout)
        headers = {'Content-Type': 'application/json'}
        if host:
            headers['Host'] = host
        if auth:
            headers['Authorization'] = 'Bearer ' + self.key
        if method == 'POST' and body is None:
            body = {'model': 'ds41', 'messages': [{'role': 'user', 'content': 'Hello World!'}], 'stream': stream}
        t0 = time.time()
        conn.request(method, path, body=json.dumps(body).encode() if body is not None else None, headers=headers)
        r = conn.getresponse()
        th, chunks = time.time() - t0, []
        while True:
            d = r.read1(65536)
            if not d:
                break
            chunks.append((time.time() - t0, d))
        conn.close()
        return Resp(r.status, t0, th, chunks, dict(r.getheaders()))

    def wait(self, fn, timeout, step=0.1):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if fn():
                return time.time() - t0
            time.sleep(step)
        raise AssertionError('condition not met in %.0f s' % timeout)

    def lines(self, f):
        try:
            with open(os.path.join(self.fake, f)) as fh:
                return [json.loads(l) for l in fh if l.strip()]
        except FileNotFoundError:
            return []

    def calls(self, cmd=None):
        return [c['argv'] for c in self.lines('calls.log') if cmd is None or c['argv'][0] == cmd]

    def sessions(self):
        try:
            with open(os.path.join(self.fake, 'sessions.json')) as f:
                return json.load(f)
        except (OSError, ValueError):
            return {}

    def session_json(self):
        try:
            with open(os.path.join(self.state, 'session.json')) as f:
                return json.load(f)
        except (OSError, ValueError):
            return None

    def res(self, f):
        return os.path.join(self.fake, 'vms', self.name, 'content', 'res', f)

    def log(self):
        text = ''
        for f in [os.path.join(self.state, 'llm.log')] + [os.path.join(self.dir, x) for x in os.listdir(self.dir) if x.endswith('.out')]:
            if os.path.exists(f):
                text += read(f)
        return text

    def gate_at(self):
        return float(read(self.res('gate_open_at')))

    def assert_no_forward_before_gate(self, test):
        fwd, gate = self.lines('fwd.log'), self.gate_at()
        test.assertTrue([f for f in fwd if f['ok']])
        test.assertEqual([f for f in fwd if f['ok'] and f['t'] < gate], [])
        return [f for f in fwd if not f['ok'] and f['t'] < gate]

    def assert_all_stopped(self, test):
        test.assertEqual(self.sessions(), {})
        self.wait(lambda: not procs_with(self.dir, '_watchdog') and not procs_with(self.dir, 'fake_ssh.py'), 10)
        test.assertEqual(self.lines('violations.log'), [])
