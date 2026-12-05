"""Local API and SSH credentials and the Hugging Face token."""

import os
import secrets
import sys
from functools import lru_cache

from .config import HF_TOKEN_FILE, KEY_FILE, SSH_KEY
from .processes import find_tool, run


@lru_cache(maxsize=1)
def api_key():
    with open(KEY_FILE) as key:
        return key.read().strip()


def hf_token():
    """Hugging Face token for faster downloads: $HF_TOKEN, else the git-ignored state/hf_token written by setup."""
    if os.environ.get('HF_TOKEN'):
        return os.environ['HF_TOKEN'].strip()
    try:
        with open(HF_TOKEN_FILE) as f:
            return f.read().strip()
    except OSError:
        return ''



def ensure_credentials():
    """Create the local credential files used by the proxy and the VM bundle."""
    if not os.path.exists(KEY_FILE):
        fd = os.open(KEY_FILE, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, 'O_BINARY', 0), 0o600)
        with os.fdopen(fd, 'wb') as f:
            f.write(('sk-ds41-' + secrets.token_hex(24) + '\n').encode())
    if not os.path.exists(SSH_KEY):
        rc, out = run([find_tool('ssh-keygen'), '-q', '-t', 'ed25519', '-N', '', '-C', 'llm-ds41', '-f', SSH_KEY], 30)
        if rc:
            sys.exit('ssh-keygen failed: ' + out)
    if not os.path.exists(HF_TOKEN_FILE) and os.environ.get('HF_TOKEN'):
        fd = os.open(HF_TOKEN_FILE, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, 'O_BINARY', 0), 0o600)
        with os.fdopen(fd, 'wb') as f:
            f.write((os.environ['HF_TOKEN'].strip() + '\n').encode())
