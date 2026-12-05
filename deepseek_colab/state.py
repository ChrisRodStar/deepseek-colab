"""Session records and the exclusive local server lock."""

import json
import os
import threading
import time

from .config import LOCK, NAME, RESUME_TRIES, SESSION, STATE
from .processes import alive, kill_rec, me


def remove(path):
    # Windows refuses to delete a file another process has open for a moment (the watchdog reads session.json)
    for k in range(30):
        try:
            os.remove(path)
            return
        except FileNotFoundError:
            return
        except PermissionError:
            time.sleep(0.1)


def read_bytes(path):
    try:
        with open(path, 'rb') as f:
            return f.read()
    except OSError:
        return None


def read_lock():
    raw = read_bytes(LOCK)
    if raw is None:
        return None
    try:
        return json.loads(raw)
    except ValueError:
        try:
            young = time.time() - os.path.getmtime(LOCK) < 5
        except OSError:
            return None
        return {'pid': None, 'busy': True} if young else {'pid': None}


def take_lock(info):
    """Creates the serve lock with O_EXCL; returns None when taken, else the record of the live holder."""
    os.makedirs(STATE, exist_ok=True)
    for attempt in range(5):
        try:
            fd = os.open(LOCK, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            raw, held = read_bytes(LOCK), read_lock()
            if held and (held.get('busy') or alive(held)):
                return held
            if read_bytes(LOCK) == raw:
                try:
                    os.remove(LOCK)
                except OSError:
                    time.sleep(0.2)
            continue
        with os.fdopen(fd, 'w') as f:
            json.dump(dict(info, **me()), f)
        return None
    return read_lock() or {'pid': None, 'busy': True}


def release_lock():
    held = read_lock()
    if held and held.get('pid') == os.getpid():
        remove(LOCK)


def serve_running():
    held = read_lock()
    return held if held and held.get('port') and alive(held) else None


def load_session():
    for k in range(5):
        try:
            with open(SESSION) as f:
                return json.load(f)
        except FileNotFoundError:
            return None
        except (OSError, ValueError):
            time.sleep(0.1)
    return None


def save_session(s):
    tmp = '%s.%d.%d.tmp' % (SESSION, os.getpid(), threading.get_ident())
    with open(tmp, 'w') as f:
        json.dump(s, f, indent=1)
    for k in range(30):
        try:
            os.replace(tmp, SESSION)
            return
        except PermissionError:
            time.sleep(0.1)
    os.replace(tmp, SESSION)


def cleanup_local(s):
    kill_rec(s.get('tunnel'))
    kill_rec(s.get('watchdog'))
    remove(SESSION)


def can_resume_session(session, owned=False):
    """Check the local record for a remaining retry and a compatible owner."""
    return bool(
        session
        and session.get('name') == NAME
        and not session.get('stopping')
        and session.get('resume', 0) < RESUME_TRIES
        and (owned or not alive(session.get('serve')))
    )
