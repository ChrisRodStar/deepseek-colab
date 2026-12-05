"""OpenCode configuration and launcher."""

import json
import os
import shutil
import subprocess
import sys

from .config import HOST, KEY_FILE, PORT, STATE
from .console import command_hint
from .model_profiles import model_efforts, profile
from .processes import IS_WIN
from .state import serve_running


def write_opencode(port=PORT):
    info = profile()
    capabilities = {'tools': True, 'input': ['text', 'image'] if info['MMPROJ'] == '1' else ['text'], 'output': ['text'],
                    'reasoning': {'supported': True}}
    models = {m: {'name': 'DeepSeek-V4.1-Flash uncensored, reasoning effort %s' % e,
                  'settings': {'reasoningEffort': e}, 'compatibility': {'reasoningField': 'reasoning_content'},
                  'capabilities': capabilities, 'limit': {'context': int(info['CTX']) // 2, 'output': 32768}}
              for m, e in model_efforts()}
    cfg = {'$schema': 'https://opencode.ai/config.json',
           'providers': {'ds41': {'name': 'DeepSeek-V4.1-Flash on Colab',
                                  'package': '@opencode/ai/providers/openai-compatible',
                                  'settings': {'baseURL': 'http://%s:%d/v1' % (HOST, port), 'apiKey': '{file:%s}' % KEY_FILE.replace('\\', '/'),
                                              'headerTimeout': 1800000, 'chunkTimeout': 900000},
                                  'models': models}},
           'model': 'ds41/ds41'}
    with open(os.path.join(STATE, 'opencode.json'), 'w') as f:
        json.dump(cfg, f, indent=2)


def find_opencode():
    for p in (shutil.which('opencode'), os.path.join(os.path.expanduser('~'), '.opencode', 'bin', 'opencode.exe' if IS_WIN else 'opencode')):
        if p and os.path.exists(p):
            return p
    return None


def cmd_opencode(args):
    held = serve_running()
    if not held:
        sys.exit('The endpoint is not running. Start it first: %s up' % command_hint())
    exe = find_opencode()
    if not exe:
        sys.exit('opencode is not installed. Get it from https://opencode.ai, then run this again.')
    if held.get('choice'):
        os.environ.pop('LLM_PROFILE', None)
        os.environ['LLM_IMAGES'], os.environ['LLM_CONTEXT'] = '1' if held['choice'][0] else '0', str(held['choice'][1])
    write_opencode(held['port'])
    sys.exit(subprocess.call([exe] + args, env=dict(os.environ, OPENCODE_CONFIG=os.path.join(STATE, 'opencode.json'))))
