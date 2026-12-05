"""Google Colab CLI setup and remote runtime operations."""

import glob
import json
import os
import re
import shutil
import subprocess
import sys

from .config import NAME
from .console import command_hint, confirm, minutes
from .logging import log
from .processes import CHILD_ENV, IS_WIN, run, split_cmd


COLAB_CLI = 'google-colab-cli==0.8.0'
G4_CU_PER_HOUR = 8.9
PATCHED = [False]


def colab_cmd():
    if os.environ.get('LLM_COLAB'):
        return split_cmd(os.environ['LLM_COLAB']) + ['--auth', 'oauth2']
    exe = shutil.which('colab') or os.path.join(os.path.expanduser('~'), '.local', 'bin', 'colab.exe' if IS_WIN else 'colab')
    return [exe, '--auth', 'oauth2']


def colab_ssh_py():
    """Absolute path to the installed colab_cli/commands/ssh.py, or None when the CLI is not installed."""
    home = os.path.expanduser('~')
    roots = [os.path.join(home, '.local', 'share', 'uv', 'tools'),
             os.path.join(home, '.local', 'pipx', 'venvs'),
             os.path.join(home, '.local', 'lib')]
    appdata = os.environ.get('APPDATA')
    if appdata:
        roots.append(os.path.join(appdata, 'Python'))
    exe = (COLAB[0] if COLAB and COLAB[0] else '') or shutil.which('colab') or ''
    if exe and os.path.exists(exe):
        venv = os.path.dirname(os.path.dirname(os.path.realpath(exe)))
        if os.path.exists(os.path.join(venv, 'pyvenv.cfg')):  # a real venv (uv/pipx/venv), not a system prefix
            roots.insert(0, venv)
    for root in roots:
        if root and os.path.isdir(root):
            hits = glob.glob(os.path.join(root, '**', 'colab_cli', 'commands', 'ssh.py'), recursive=True)
            if hits:
                return hits[0]
    return None


def patch_colab_ssh():
    """Apply the googlecolab/google-colab-cli#320 workaround to the installed CLI.

    Since 2026-12-02 the Colab runtime rejects the /colab/ssh WebSocket upgrade with HTTP 403
    whenever it carries an Origin header, and websocket-client sends one by default, so
    `colab ssh --proxy-mode` fails on every fresh runtime while `colab exec` still works. The
    one-line upstream fix (PR #325) adds suppress_origin=True; until a release ships it, patch
    the installed file in place. Idempotent and best-effort: never fatal."""
    if PATCHED[0]:
        return True
    PATCHED[0] = True
    path = colab_ssh_py()
    if not path:
        return False
    try:
        with open(path, encoding='utf-8') as f:
            src = f.read()
    except OSError as e:
        log('cannot read %s to apply the Colab SSH 403 fix: %s' % (path, e), echo=False)
        return False
    if 'suppress_origin' in src:  # already fixed, or a release that includes PR #325
        return True
    # 0.8.0/main: ws.connect(url, header=header); 0.7.x: ws.connect(url, header=[f"{_PUBKEY_HEADER}: {pubkey}"])
    patched = re.sub(r'(ws\.connect\([^\n]*)(\))', r'\1, suppress_origin=True\2', src, count=1)
    if patched == src:
        log('Colab SSH 403 fix: no ws.connect(header=header) call found in %s; if ssh fails with 403, '
            'apply googlecolab/google-colab-cli#325 by hand' % path, echo=False)
        return False
    try:
        with open(path, 'w', encoding='utf-8') as f:
            f.write(patched)
    except OSError as e:
        log('cannot patch %s (Colab SSH may fail with 403): %s' % (path, e), echo=False)
        return False
    log('applied the Colab SSH 403 workaround (suppress_origin) to %s' % path)
    return True


COLAB = colab_cmd()


def run_colab(args, timeout=120, input=None):
    return run(COLAB + args, timeout, input)


def run_remote(cmd, timeout=100):
    code = ('import subprocess\nr = subprocess.run(%s, shell=True, capture_output=True, text=True, timeout=%d)\n'
            'print(r.stdout[-20000:] + r.stderr[-4000:])\n') % (json.dumps(cmd), timeout)
    return run_colab(['exec', '-s', NAME, '--timeout', str(timeout + 20)], timeout + 40, code)


def compute_usage():
    rc, out = run_colab(['usage'], 90)
    bal = re.search(r'balance: ([0-9.]+)', out)
    rate = re.search(r'rate: ([0-9.]+)', out)
    return (float(bal.group(1)) if bal else None), (float(rate.group(1)) if rate else None)


def session_alive(name=NAME):
    rc, out = run_colab(['sessions'], 90)
    return ('[%s]' % name) in out


# A failed `colab new` says either that the G4 pool is out of machines (an HTTP 503 from the assign endpoint, which is
# temporary and costs nothing) or that this account may not have one (a plan, quota or login problem). The two need
# different answers, so the raw output is classified before it becomes an error message.
BUSY_RE = re.compile(r'Service Unavailable|temporarily unavailable|\b50[234]\b|RESOURCE_EXHAUSTED|Too Many Requests|\b429\b', re.I)
PLAN_RE = re.compile(r'compute unit|quota|permission|not entitled|upgrade|Colab Pro|subscription|\b40[123]\b', re.I)


def no_gpu_reason(out):
    """'busy' when Colab's G4 pool is full (temporary), 'plan' when the account or plan is the problem, else 'unknown'."""
    if PLAN_RE.search(out or '') and not BUSY_RE.search(out or ''):
        return 'plan'
    return 'busy' if BUSY_RE.search(out or '') else 'unknown'


def sanitize_output(text):
    """Strips ANSI escapes and Unicode box-drawing noise from CLI output and collapses it to one line."""
    text = re.sub(r'\x1b\[[0-9;]*[A-Za-z]', '', text or '')
    text = ''.join(ch for ch in text if not 0x2500 <= ord(ch) <= 0x257F)  # box drawing (rich panels)
    return re.sub(r'\s+', ' ', text).strip()


def no_gpu_message(out, wait_min=0.0):
    why, tail = no_gpu_reason(out), sanitize_output(out)[-200:]
    if why == 'busy':
        msg = 'Colab has no G4 GPU free right now (the allocator answered HTTP 503); nothing was charged.'
        if wait_min:
            return msg + ' The G4 pool was still full after %s; try again later.' % minutes(wait_min)
        return msg + ' This is capacity, not your plan or your balance: retry in 15-30 minutes, or queue with: %s up --wait 30' % command_hint()
    if why == 'plan':
        return 'your Colab plan cannot start a G4 GPU (compute units, entitlement or login): ' + (tail or 'check your balance and plan')
    return 'no G4 GPU from Colab: ' + (tail or 'the allocator gave no reason')


def vm_timeline():
    return run_remote('cat /content/res/timeline.txt 2>/dev/null; ls /content/res/READY 2>/dev/null', 40)


def install_colab():
    """Installs the pinned Colab CLI with uv (installing uv first if needed) or pipx; returns True when it is installed."""
    home_bin = os.path.join(os.path.expanduser('~'), '.local', 'bin')
    uv = shutil.which('uv') or next((p for p in (os.path.join(home_bin, 'uv.exe' if IS_WIN else 'uv'),) if os.path.exists(p)), None)
    pipx = shutil.which('pipx')
    tool = 'uv' if uv or not pipx else 'pipx'
    print("Google's Colab CLI is not installed yet. llm.py uses it to start and stop the GPU.", flush=True)
    if not confirm('Install %s with %s%s?' % (COLAB_CLI, tool, ' (installs uv first)' if tool == 'uv' and not uv else '')):
        return False
    print('Installing...', end=' ', flush=True)
    if tool == 'uv' and not uv:
        rc, out = run(['powershell', '-ExecutionPolicy', 'ByPass', '-c', 'irm https://astral.sh/uv/install.ps1 | iex'] if IS_WIN
                      else ['sh', '-c', 'curl -LsSf https://astral.sh/uv/install.sh | sh'], 900)
        if rc != 0:
            print('failed:\n' + out[-2000:], flush=True)
            return False
        uv = shutil.which('uv') or os.path.join(home_bin, 'uv.exe' if IS_WIN else 'uv')
    rc, out = run([uv, 'tool', 'install', COLAB_CLI] if tool == 'uv' else [pipx, 'install', COLAB_CLI], 900)
    print('done.' if rc == 0 else 'failed:\n' + out[-2000:], flush=True)
    return rc == 0


def colab_present():
    return bool(os.environ.get('LLM_COLAB')) or os.path.exists(COLAB[0]) or bool(shutil.which(COLAB[0]))


def colab_login():
    """Runs the CLI's one-time Google login in this terminal and hides the balance lines it prints afterwards."""
    hide = (b'Current balance', b'Usage rate', b'Active assignments')
    p = subprocess.Popen(COLAB + ['usage'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=dict(CHILD_ENV, PYTHONUNBUFFERED='1'))
    buf = b''
    while True:
        chunk = os.read(p.stdout.fileno(), 4096)
        if not chunk:
            break
        *lines, buf = (buf + chunk).split(b'\n')
        keep = [l + b'\n' for l in lines if not l.lstrip().startswith(hide)]
        # a line without newline is the code prompt, unless it may still turn into a hidden line
        if buf and not any(h.startswith(buf.lstrip()) for h in hide):
            keep, buf = keep + [buf], b''
        sys.stdout.flush()
        sys.stdout.buffer.write(b''.join(keep))
        sys.stdout.buffer.flush()
    p.wait()
