"""Detached GPU deadline and orphan cleanup process."""

import os
import sys
import time

from .colab import run_colab, session_alive
from . import config
from .config import NAME, RESUME_TRIES, ROOT, SESSION
from .logging import log
from .processes import alive, kill_rec, proc_start, spawn_detached
from .state import can_resume_session, load_session


def spawn_watchdog(t0):
    # the grace lets the proxy's own hard stop (wipes secrets, logs the cost) go first; the watchdog is the backstop
    deadline = t0 + config.MAX_HOURS * 3600 + min(120.0, config.MAX_HOURS * 180)
    p = spawn_detached([sys.executable, os.path.join(ROOT, 'llm.py'), '_watchdog', NAME, repr(t0), repr(deadline)])
    return {'pid': p.pid, 'start': proc_start(p.pid)}


def run_watchdog(name, t0, deadline):
    """Detached guard: stops the VM at the hard deadline, or after LLM_IDLE_MIN once the proxy process is gone."""
    poll, orphan = max(1.0, min(30.0, config.IDLE_MIN * 6)), None
    while os.path.exists(SESSION):
        s = load_session()
        if s is not None and (s.get('name') != name or abs(s.get('t0', 0) - t0) > 1e-3):
            return
        now, why = time.time(), None
        if now >= deadline:
            why = 'hard stop after %.2f h' % config.MAX_HOURS
        elif s is not None:
            orphan = None if alive(s.get('serve')) else (orphan or now)
            grace = config.IDLE_MIN * 60 * (RESUME_TRIES + 1) if can_resume_session(s) else config.IDLE_MIN * 60
            if orphan and now - orphan >= grace:
                why = 'proxy gone for %.1f min' % (grace / 60)
        if why:
            log('watchdog %s: %s, stopping the VM' % (name, why))
            kill_rec((s or {}).get('tunnel'))
            for k in range(3):
                run_colab(['stop', '-s', name], 120)
                if not session_alive(name):
                    break
                time.sleep(5)
            log('watchdog %s: session %s' % (name, 'STILL ACTIVE' if session_alive(name) else 'stopped'))
            return
        time.sleep(max(0.2, min(poll, deadline - now)))
