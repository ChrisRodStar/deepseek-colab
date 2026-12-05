"""Local log output, rotation, and credential redaction."""

import os
import re
import threading
import time

from .config import LOG
from .credentials import api_key


ECHO = [True]
_log_lock = threading.Lock()


def redact(text):
    text = re.sub(r'(Bearer\s+)\S+', r'\1***', text)
    try:
        return text.replace(api_key(), '***') if api_key() else text
    except OSError:
        return text


def log(msg, echo=None):
    msg = redact(msg)
    with _log_lock:
        try:
            if os.path.getsize(LOG) > 1000000:
                os.replace(LOG, LOG + '.1')
        except OSError:
            pass
        try:
            with open(LOG, 'a', encoding='utf-8') as f:
                f.write(time.strftime('%Y-%m-%dT%H:%M:%S ') + msg + '\n')
        except OSError:
            pass
    if ECHO[0] if echo is None else echo:
        print(msg, flush=True)
