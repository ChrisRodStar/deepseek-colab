"""Local paths, saved settings, and environment overrides."""

import json
import os


ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
STATE = os.path.abspath(os.environ.get('LLM_STATE') or os.path.join(ROOT, 'state'))
KEY_FILE, SSH_KEY = os.path.join(STATE, 'api_key'), os.path.join(STATE, 'id_ed25519')
HF_TOKEN_FILE = os.path.join(STATE, 'hf_token')
SESSION, LOCK, LOG = (os.path.join(STATE, f) for f in ('session.json', 'serve.lock', 'llm.log'))
SETTINGS_FILE = os.path.join(STATE, 'settings.json')
VM_DIR = os.path.abspath(os.environ.get('LLM_VM_DIR') or os.path.join(ROOT, 'vm'))
DEFAULTS = {'images': True, 'context': 262144, 'effort': '50', 'idle_min': 10, 'max_hours': 6, 'uncensor': True}


def load_settings():
    try:
        with open(SETTINGS_FILE) as f:
            saved = json.load(f)
    except (OSError, ValueError):
        saved = {}
    return dict(DEFAULTS, **{k: v for k, v in saved.items() if k in DEFAULTS}) if isinstance(saved, dict) else dict(DEFAULTS)


SETTINGS = load_settings()
NAME = os.environ.get('LLM_SESSION', 'llm-ds41')
PORT = int(os.environ.get('LLM_PORT', '18080'))
BIND = os.environ.get('LLM_BIND', '127.0.0.1')
HOST = BIND if BIND not in ('', '0.0.0.0', '::') else '127.0.0.1'
LOOPBACK = BIND in ('127.0.0.1', 'localhost', '::1')
IDLE_MIN = float(os.environ.get('LLM_IDLE_MIN') or SETTINGS['idle_min'])
MAX_HOURS = float(os.environ.get('LLM_MAX_HOURS') or SETTINGS['max_hours'])
MIN_BALANCE = float(os.environ.get('LLM_MIN_BALANCE', '5'))
TUNNEL_PORT = int(os.environ.get('LLM_TUNNEL_PORT', '0'))
POLL_S = float(os.environ.get('LLM_POLL_S', '15'))
HEALTH_S = min(1.0, POLL_S)
WAIT_MIN = float(os.environ.get('LLM_WAIT_MIN') or 0)  # --wait: how long to keep asking Colab for a G4 while its pool is full
WAIT_GAP = float(os.environ.get('LLM_WAIT_GAP') or 120)  # seconds between those tries (tests shorten it)
RESUME_TRIES = max(1, int(os.environ.get('LLM_RESUME_TRIES') or 3))  # re-runs of `up` that adopt the same G4 after a failed boot
