"""Model aliases and measured GPU memory layouts."""

import os
import sys

from .config import SETTINGS


# the two GPU memory layouts measured on the G4: 'default' fits images and 262K per request, 'fast' text only up to 131K
LAYOUTS = {'default': {'UBATCH': '2048', 'MOE_CACHE_MIB': '70430', 'DYN': '110', 'DMA': '0', 'SPEED': '105.6'},
           'fast': {'UBATCH': '3072', 'MOE_CACHE_MIB': '74231', 'DYN': '166', 'DMA': '1', 'SPEED': '118.7'}}
CONTEXTS = {'32k': 32768, '64k': 65536, '128k': 131072, '131k': 131072, '256k': 262144, '262k': 262144}


def context_value(text):
    """Tokens per request: 32K, 64K, 131K, 262K or a number from 4096 to 262144 (rounded up to 256); None otherwise."""
    t = str(text).strip().lower().replace(',', '')
    if t in CONTEXTS:
        return CONTEXTS[t]
    return -(-int(t) // 256) * 256 if t.isdigit() and 4096 <= int(t) <= 262144 else None


def short_context(n):
    return next((k.upper() for k, v in CONTEXTS.items() if v == n and k not in ('128k', '256k')), '{:,}'.format(n))


def choice():
    """Image input and context per request in effect: LLM_PROFILE or --fast presets, then LLM_IMAGES and LLM_CONTEXT, then the settings."""
    images, context = bool(SETTINGS['images']), context_value(SETTINGS['context']) or 262144
    preset = os.environ.get('LLM_PROFILE')
    if preset:
        if preset not in LAYOUTS:
            sys.exit('unknown LLM_PROFILE %r (use default or fast)' % preset)
        images, context = (True, 262144) if preset == 'default' else (False, 131072)
    if os.environ.get('LLM_IMAGES'):
        images = os.environ['LLM_IMAGES'] == '1'
    if os.environ.get('LLM_CONTEXT'):
        context = context_value(os.environ['LLM_CONTEXT']) or sys.exit('LLM_CONTEXT must be 4096-262144 tokens, or 32K, 64K, 131K, 262K')
    return images, context


def layout(images, context):
    return 'fast' if not images and context <= 131072 else 'default'


def describe(images, context):
    return '%s context · image input %s' % (short_context(context), 'on' if images else 'off')


def model_efforts():
    return (('ds41', str(SETTINGS['effort'])), ('ds41-max', 'max'))


def profile():
    """Boot values for the chosen images and context; CTX is the total of the 2 request slots."""
    images, context = choice()
    lay = LAYOUTS[layout(images, context)]
    return {'CTX': str(2 * context), 'UBATCH': lay['UBATCH'], 'MMPROJ': '1' if images else '0', 'MOE_CACHE_MIB': lay['MOE_CACHE_MIB'],
            'DYN': lay['DYN'], 'DMA': lay['DMA']}
