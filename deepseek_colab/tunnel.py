"""SSH forwarding between the local proxy and the Colab VM."""

import http.client
import os
import re
import socket

from . import colab
from .config import NAME, SSH_KEY, TUNNEL_PORT
from .credentials import api_key
from .errors import StartError
from .http_client import http_call
from .logging import log
from .processes import IS_WIN, find_tool, join_cmd, split_cmd


VM_PORT = 18080
SAW_403 = [False]


def ssh_cmd(port, win=IS_WIN):
    proxy = join_cmd(colab.COLAB + ['ssh', '--proxy-mode', '-s', NAME, '-i', SSH_KEY], win).replace('%', '%%')
    base = split_cmd(os.environ['LLM_SSH_CMD'], win) if os.environ.get('LLM_SSH_CMD') else [find_tool('ssh')]
    null = 'NUL' if win else '/dev/null'
    return base + ['-N', '-F', null, '-o', 'ProxyCommand=' + proxy, '-o', 'User=root', '-i', SSH_KEY, '-o', 'IdentitiesOnly=yes',
                   '-o', 'StrictHostKeyChecking=no', '-o', 'UserKnownHostsFile=' + null, '-o', 'LogLevel=ERROR', '-o', 'BatchMode=yes',
                   '-o', 'ServerAliveInterval=20', '-o', 'ServerAliveCountMax=3', '-o', 'ExitOnForwardFailure=yes',
                   '-L', '127.0.0.1:%d:127.0.0.1:%d' % (port, VM_PORT), NAME]


def pick_port():
    for p in (range(TUNNEL_PORT, TUNNEL_PORT + 50) if TUNNEL_PORT else [0]):
        s = socket.socket()
        try:
            s.bind(('127.0.0.1', p))
            return s.getsockname()[1]
        except OSError:
            continue
        finally:
            s.close()
    raise StartError('no free local port for the tunnel')


def tunnel_health(port, timeout=10):
    try:
        conn, r = http_call(port, 'GET', '/health', headers={'Authorization': 'Bearer ' + api_key()}, timeout=timeout)
        ok = r.status == 200 and b'ok' in r.read()
        conn.close()
        return ok
    except (OSError, http.client.HTTPException):
        return False


def drain_tunnel_stderr(p, on_create=None):
    for raw in p.stderr:
        line = raw.decode('utf-8', 'replace').strip()
        if line and not re.search(r'open failed: connect failed', line):
            log('tunnel: ' + line[-300:], echo=False)
            if not SAW_403[0] and re.search(r'Forbidden \(HTTP 403\)', line):
                SAW_403[0] = True
                log('tunnel: Colab refused the SSH upgrade with HTTP 403 (google-colab-cli #320). llm.py applies '
                    'the suppress_origin fix to the installed CLI; if it still fails, update it: '
                    'uv tool upgrade google-colab-cli', echo=False)
            if on_create and re.search(r'\[colab\] Creating (runtime|session)', line):
                on_create()
