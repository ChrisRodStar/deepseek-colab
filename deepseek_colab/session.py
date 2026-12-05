"""Allocate, resume, monitor, and stop a Colab GPU session."""

import os
import re
import subprocess
import threading
import time

from .colab import (
    G4_CU_PER_HOUR,
    compute_usage,
    no_gpu_message,
    no_gpu_reason,
    patch_colab_ssh,
    run_colab,
    run_remote,
    sanitize_output,
    session_alive,
    vm_timeline,
)
from . import config
from .config import (
    HEALTH_S,
    KEY_FILE,
    MIN_BALANCE,
    NAME,
    POLL_S,
    RESUME_TRIES,
    SESSION,
    SSH_KEY,
    STATE,
    VM_DIR,
    WAIT_GAP,
)
from .console import command_hint, mmss
from .errors import StartError
from .logging import log
from .model_profiles import choice, describe
from .processes import CHILD_ENV, CHILD_FLAGS, IS_WIN, alive, kill_rec, kill_tree, me, proc_start
from .state import can_resume_session, cleanup_local, load_session, save_session
from . import tunnel
from .tunnel import drain_tunnel_stderr, pick_port, ssh_cmd, tunnel_health
from .vm_bundle import boot_cmd, boot_env, build_bundle, missing_vm_files
from .watchdog import spawn_watchdog


BOOT_TIMEOUT, FAIL_COOLDOWN, KEEPALIVE_S = 1500, 60, 5
STEPS = (('encoder', r'image encoder fetched', 'image encoder downloaded (1 GB)'),
         ('patch', r'uncensor patch fetched', 'uncensored tensors downloaded (1.7 GB)'),
         ('draft', r'draft fetched', 'draft model downloaded (8 GB)'),
         ('model', r'backbone fetched', 'model downloaded (138 GB)'),
         ('build', r'llama\.cpp built', 'llama.cpp built'),
         ('loaded', r'healthy', 'model loaded onto the GPU'),
         ('pinned', r'pin: ', 'RAM freed, cold experts pinned'),
         ('engram', r'engram done', 'Engram table loaded (110 GB)'),
         ('warm', r'first token', 'warmup answer done'))
LATER = (('loaded', 'loading the model onto the GPU'), ('pinned', 'freeing RAM and pinning experts'),
         ('engram', 'loading the Engram table (110 GB)'), ('warm', 'warming up'))
stop_details = {}


def mark_resume(s, err):
    """Records a failed boot on s so the next `up` adopts the still-running G4 instead of allocating a new one."""
    s['resume'] = s.get('resume', 0) + 1
    s['resume_err'] = str(err)[:200]
    s.pop('serve', None)  # this serve process is going away; a fresh `up` becomes the owner
    save_session(s)


def stop_cloud(s, reason):
    """Kills the tunnel, wipes secrets on the VM, stops it and logs the cost; returns True if it is still running."""
    s = s or {'name': NAME}
    kill_rec(s.get('tunnel'))
    if session_alive():
        run_remote('rm -rf /content/secrets; echo CLEANED', 30)
        for attempt in range(3):
            run_colab(['stop', '-s', NAME], 120)
            if not session_alive():
                break
            time.sleep(5)
    still = session_alive()
    bal, rate = compute_usage()
    # Colab books usage minutes late, so the cost comes from the running time, not from the balance
    ran = time.time() - s['t0'] if s.get('t0') else None
    cu = ran / 3600 * G4_CU_PER_HOUR if ran is not None else None
    log('down (%s): session %s, balance %s CU%s' % (reason, 'STILL ACTIVE, run: llm.py down' if still else 'stopped', bal,
                                                  ', ran %s, about %.2f CU' % (mmss(ran), cu) if ran is not None else ''))
    stop_details['stopped'] = (cu, ran)
    if still:
        s['stopping'] = True
        save_session(s)
    else:
        cleanup_local(s)
    return still


class SessionManager:
    """VM lifecycle inside serve: start on demand, hold waiters, keep the tunnel up, stop on idle, hard cap or request."""

    def __init__(self):
        self.cond = threading.Condition()
        self.state, self.steps, self.attempt, self.errors, self.begun = 'off', [], 0, {}, 0.0
        self.fail_until, self.fail_msg, self.stop_reason = 0.0, '', None
        self.active, self.last_activity, self.served = 0, time.time(), 0
        self.tunnel, self.port, self.tunnel_ok, self.repairing = None, None, False, False
        self.sess = None
        self.closing = False
        self.retained = False
        self.last_retry = 0.0
        self.tlock, self.no_tunnel, self.last_stop = threading.Lock(), False, None
        self.wait_s, self.detail = None, None  # --wait budget in minutes (None: use WAIT_MIN) and the current line while waiting

    def ready(self):
        return self.state == 'ready' and self.tunnel_ok

    def enter(self):
        with self.cond:
            if self.ready():
                self.active += 1
                return True
        return False

    def leave(self, served=1):
        with self.cond:
            self.active -= 1
            self.served += served
            self.last_activity = time.time()

    def acquire(self, on_tick=None, every=KEEPALIVE_S, *, retry_retained=False):
        """Waits until the VM serves requests and counts the caller as active; returns None or an error message."""
        t0 = time.time()
        tick, mine = t0 + every, None
        while True:
            with self.cond:
                if self.ready():
                    self.active += 1
                    return None
                if mine is not None and mine in self.errors:
                    return self.errors[mine]
                cooling_down = time.time() < self.fail_until
                if mine is None and self.state in ('off', 'stopping') and cooling_down:
                    if not (retry_retained and (self.retained or self.state == 'stopping')):
                        return self.fail_msg
                if self.state == 'off':
                    if self.closing:
                        return 'proxy is shutting down'
                    self._begin(True)
                if self.state == 'starting':
                    mine = self.attempt
                self.cond.wait(max(0.05, tick - time.time()))
            if time.time() >= tick:
                tick += every
                if on_tick:
                    on_tick(int(time.time() - t0))

    def wait_off(self, on_tick=None, limit=900, every=KEEPALIVE_S):
        t0 = time.time()
        tick = t0 + every
        while time.time() - t0 < limit:
            with self.cond:
                if self.state == 'off':
                    return os.path.exists(SESSION)
                self.cond.wait(max(0.05, tick - time.time()))
            if time.time() >= tick:
                tick += every
                if on_tick:
                    on_tick(int(time.time() - t0))
        return True

    def adopt(self):
        with self.cond:
            if self.state == 'off':
                self._begin(False)

    def _begin(self, new):
        self.attempt += 1
        self.retained = False
        self.state, self.steps, self.stop_reason, self.no_tunnel, self.begun = 'starting', [], None, False, time.time()
        self.detail = None
        threading.Thread(target=self._run_start, args=(self.attempt, new), daemon=True).start()

    def _check_stop(self):
        if self.stop_reason:
            raise StartError('start cancelled (%s)' % self.stop_reason)

    def _run_start(self, attempt, new):
        try:
            ok, err = self._start(new), None
        except StartError as e:
            ok, err = False, str(e)
        except Exception as e:
            ok, err = False, 'internal error: %r' % e
        with self.cond:
            if ok and not self.stop_reason:
                self.state, self.tunnel_ok, self.last_activity = 'ready', True, time.time()
                self.cond.notify_all()
                return
            if ok:
                err = 'start cancelled (%s)' % self.stop_reason
            if err is None:
                self.state = 'off'
                self.cond.notify_all()
                return
            self.errors[attempt], self.fail_msg, self.fail_until = err, err, time.time() + FAIL_COOLDOWN
            self.state = 'stopping'
            self.cond.notify_all()
        log('start failed: ' + err)
        s = self.sess or load_session()
        # Keep the G4 alive after a failed boot so the next `up` resumes on it (skipping the ~6 min allocation and the
        # downloads already on the VM). stop_cloud wipes the VM's secrets, so a resumable session must not go through it.
        if can_resume_session(s, owned=True) and session_alive():
            with self.tlock:
                self.no_tunnel = True
                self._kill_tunnel()
            with self.cond:
                if not self.stop_reason:
                    mark_resume(s, err)
                    self.retained = True
                    self.state, self.tunnel_ok = 'off', False
                    log('session %s kept for resume (try %d/%d); run %s up again to continue where it failed'
                        % (NAME, s['resume'], RESUME_TRIES, command_hint()), echo=False)
                    self.cond.notify_all()
                    return
        self._stop(self.stop_reason or 'start failed')

    def request_stop(self, reason, only_idle=False):
        with self.cond:
            if only_idle and not (self.state == 'ready' and self.active == 0 and
                                  time.time() - self.last_activity > config.IDLE_MIN * 60):
                return
            if self.state == 'starting':
                self.stop_reason = reason
                return
            if self.state == 'stopping':
                self.stop_reason = reason
                return
            if self.state == 'off' and not os.path.exists(SESSION):
                return
            self.retained = False
            self.state = 'stopping'
            self.cond.notify_all()
        log('stopping the VM (%s)' % reason)
        threading.Thread(target=self._stop, args=(reason,), daemon=True).start()

    def _stop(self, reason):
        with self.tlock:
            self.no_tunnel = True
            self._kill_tunnel()
        try:
            stop_cloud(load_session(), reason)
            cu, ran = stop_details.get('stopped', (None, None))
            self.last_stop = {'reason': reason, 'cu': cu, 'ran': ran, 'at': time.time()}
        except Exception as e:
            log('stop failed: %r' % e)
        with self.cond:
            self.state, self.tunnel_ok, self.sess = 'off', False, None
            self.cond.notify_all()

    def _stage(self, s, key, t0):
        s['stages'][key] = round(time.time() - t0, 1)
        save_session(s)

    def activity(self):
        """What the start is doing now, derived from the steps done so far."""
        done = {key for key, at, label in self.steps}
        if 'allocated' not in done and self.detail:
            return self.detail
        if 'allocated' not in done:
            return 'allocating a G4 GPU'
        if 'uploaded' not in done:
            return 'uploading the boot files'
        todo = [w for k, w in (('model', 'downloading the model'), ('build', 'building llama.cpp')) if k not in done]
        rest = [w for k, w in LATER if k not in done]
        todo = [] if len(rest) < len(LATER) else todo
        return ' and '.join(todo) if todo else rest[0] if rest else 'opening the endpoint'

    def _start(self, new):
        patch_colab_ssh()  # self-heal the colab ssh 403 bug (#320) before any tunnel is spawned
        s = load_session()
        if session_alive():
            resume = bool(s and s.get('resume') and can_resume_session(s))
            if resume:
                log('resuming session %s (try %d/%d) after: %s'
                    % (NAME, s['resume'], RESUME_TRIES, s.get('resume_err') or 'a failed boot'), echo=False)
            else:
                log('session %s is running, adopting it' % NAME)
            s = s or {'name': NAME, 'started': time.strftime('%Y-%m-%dT%H:%M:%S'), 't0': time.time(), 'stages': {}}
            s.pop('stopping', None)
            s['serve'] = me()
            if not alive(s.get('watchdog')):
                s['watchdog'] = spawn_watchdog(s['t0'])
            save_session(s)
            self.sess = s
            if resume:
                # re-upload the bundle and re-run boot.sh on the same box: downloads skip by size and the build is
                # incremental, so it picks up at the failed step (see vm/boot.sh)
                s = self._launch_resume(s)
                self._await_ready(s, adopted=False)
                s.pop('resume', None)
                s.pop('resume_err', None)
                save_session(s)
            else:
                self.steps += [('allocated', time.time(), None), ('uploaded', time.time(), None)]
                self._await_ready(s, adopted=True)
        elif not new:
            if s:
                cleanup_local(s)
                log('cleaned up state of the stopped session %s' % NAME)
            return False
        else:
            if s:
                cleanup_local(s)
            s = self._launch()
            self._await_ready(s, adopted=False)
        return True

    def _allocate(self):
        """Creates the G4 session; with a --wait budget it keeps asking while Colab's pool is full instead of giving up."""
        wait = max(0.0, self.wait_s if self.wait_s is not None else config.WAIT_MIN) * 60
        start = time.time()
        deadline = start + wait if wait else None
        gap, attempt, out = max(1.0, WAIT_GAP), 0, ''
        while True:
            attempt += 1
            rc, out = run_colab(['new', '-s', NAME, '--gpu', 'G4'], 300)
            if rc == 0 and 'READY' in out:
                self.detail = None
                return
            log('allocation attempt %d failed: %s' % (attempt, sanitize_output(out)[-300:]))
            self._check_stop()
            if no_gpu_reason(out) == 'plan':
                break  # a plan or login problem: waiting for machines will not fix it
            if deadline is None:
                if attempt >= 2:
                    break  # no --wait: two quick tries, as before
                continue
            if time.time() + gap >= deadline:
                break
            self._pause(gap, 'the G4 pool is full')
            gap = min(300.0, gap * 1.5)
        raise StartError(no_gpu_message(out, (time.time() - start) / 60.0 if deadline else 0.0))

    def _pause(self, secs, label):
        """Sleeps between allocation attempts in one-second slices, so down, Ctrl+C and the hard stop still work."""
        end = time.time() + secs
        while time.time() < end:
            self._check_stop()
            self.detail = '%s, next try in %s' % (label, mmss(end - time.time()))
            time.sleep(min(1.0, max(0.05, end - time.time())))
        self.detail = label

    def _launch(self):
        envs = boot_env()
        try:
            missing = missing_vm_files()
        except OSError as e:
            raise StartError('cannot read vm/ (LLM_VM_DIR %s): %s' % (VM_DIR, e))
        if missing:
            raise StartError('vm/ is incomplete, missing: ' + ', '.join(missing))
        for p in (KEY_FILE, SSH_KEY):
            if not os.path.exists(p):
                raise StartError('missing %s; run: python3 llm.py setup' % p)
        bal, rate = compute_usage()
        if bal is None:
            raise StartError('the Colab CLI cannot read your balance (login expired?); run: python3 llm.py setup')
        if bal < MIN_BALANCE:
            raise StartError('Colab balance %.2f compute units is below LLM_MIN_BALANCE %.0f' % (bal, MIN_BALANCE))
        self._check_stop()
        t0 = time.time()
        s = {'name': NAME, 'started': time.strftime('%Y-%m-%dT%H:%M:%S'), 'balance_start': bal, 't0': t0, 'stages': {}, 'serve': me(),
             'choice': list(choice())}
        save_session(s)
        s['watchdog'] = spawn_watchdog(t0)
        save_session(s)
        self.sess = s
        log('up: %s, balance %.2f CU, hard stop after %.1f h, idle stop after %.1f min' % (describe(*choice()), bal, config.MAX_HOURS, config.IDLE_MIN))
        self._allocate()
        self._stage(s, 'allocated', t0)
        log('G4 allocated after %.0f s' % s['stages']['allocated'])
        self.steps.append(('allocated', time.time(), 'G4 GPU allocated'))
        return self._upload_and_boot(s, t0, envs)

    def _launch_resume(self, s):
        """Re-runs the upload + boot on a kept G4 after a failed boot, so it continues at the failed step."""
        self._check_stop()
        t0 = s.get('t0') or time.time()
        log('resuming on the kept G4: re-running the boot (downloads and build continue where they stopped)')
        return self._upload_and_boot(s, t0, boot_env())

    def _upload_and_boot(self, s, t0, envs):
        bundle = os.path.join(STATE, 'bundle.tgz')
        try:
            build_bundle(bundle)
            rc, out = run_colab(['upload', '-s', NAME, bundle, '/content/bundle.tgz'], 120)
        finally:
            try:
                os.remove(bundle)
            except OSError:
                pass
        if rc != 0 or 'Upload failed' in out:
            raise StartError('bundle upload failed: ' + (sanitize_output(out)[-200:] or 'no detail'))
        self._check_stop()
        rc, out = run_remote(boot_cmd(envs), 60)
        if 'BOOT_STARTED' not in out:
            raise StartError('boot start failed: ' + (sanitize_output(out)[-300:] or 'no detail'))
        self._stage(s, 'boot_started', t0)
        self.steps.append(('uploaded', time.time(), None))
        log('boot started on the GPU VM after %.0f s; ready in about 4 minutes' % s['stages']['boot_started'])
        return s

    def _await_ready(self, s, adopted):
        """Ready when /health answers through the tunnel: the VM opens port 18080 only after the warmup, so the tunnel can open at once."""
        t0, seen, fails, spawns, next_tl, box = time.time(), 0, 0, 0, time.time(), None
        base = s.get('t0', t0) + s.get('stages', {}).get('boot_started', 0)
        kill_rec(s.get('tunnel'))
        while time.time() - t0 < BOOT_TIMEOUT:
            # a timeline read can take a minute while the VM builds, so it runs beside the health check
            if box is None and time.time() >= next_tl:
                next_tl, box = time.time() + POLL_S, []
                threading.Thread(target=lambda b=box: b.append(vm_timeline()), daemon=True).start()
            if box:
                (rc, out), box = box[0], None
                if rc != 0:
                    log('vm timeline read failed (rc %d)' % rc, echo=False)
                lines = [l for l in out.splitlines() if re.match(r'^\d+s ', l)]
                if adopted and rc == 0 and not lines:
                    raise StartError('running session %s has no boot timeline' % NAME)
                adopted, fails = False, (0 if rc == 0 else fails + 1)
                if fails >= 5 and not session_alive():
                    raise StartError('the VM disappeared during boot')
                seen = self._take(lines, seen, base)
                bad = [l for l in lines if re.search(r'FAILED|died|GUARD', l)]
                if bad:
                    raise StartError('boot failed on VM: ' + bad[0])
            if self.tunnel is None or self.tunnel.poll() is not None:
                # never respawn the bridge for a session colab no longer lists: proxy-mode would create a new one
                if spawns and (spawns >= 5 or not session_alive()):
                    if tunnel.SAW_403[0]:
                        raise StartError('Colab refused the SSH tunnel with HTTP 403 (google-colab-cli #320); llm.py '
                                         'tried to apply the suppress_origin fix. Update the CLI once a release with '
                                         'PR #325 is out: uv tool upgrade google-colab-cli')
                    raise StartError('tunnel kept failing or the VM disappeared during boot')
                self._kill_tunnel()
                self._spawn_tunnel(s)
                spawns += 1
            elif tunnel_health(self.port, timeout=5):
                rc, out = vm_timeline()
                self._take([l for l in out.splitlines() if re.match(r'^\d+s ', l)], seen, base)
                self._stage(s, 'endpoint_ready', s.get('t0', t0))
                log('READY after %.0f s (stages %s)' % (time.time() - s.get('t0', t0), s['stages']))
                return
            self._check_stop()
            time.sleep(HEALTH_S)
        raise StartError('boot did not finish in %d min' % (BOOT_TIMEOUT // 60))

    def _take(self, lines, seen, base):
        """Logs the new timeline lines and records the known ones as steps, timed by the VM clock."""
        for l in lines[seen:]:
            log('  vm ' + l)
            m = re.match(r'^(\d+)s \S+ (.*)$', l)
            for key, rx, label in STEPS if m else ():
                if re.match(rx, m.group(2)):
                    self.steps.append((key, min(base + int(m.group(1)), time.time()), label))
        return max(seen, len(lines))

    def _spawn_tunnel(self, s):
        port = pick_port()
        with self.tlock:
            # a ProxyCommand started after colab stop would auto-create a fresh session, so never spawn during a stop
            if self.no_tunnel:
                raise StartError('stop in progress')
            try:
                p = subprocess.Popen(ssh_cmd(port), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                                     env=CHILD_ENV, creationflags=CHILD_FLAGS, start_new_session=not IS_WIN)
            except OSError as e:
                raise StartError('cannot run ssh: %s' % e)
            self.tunnel, self.port = p, port
        threading.Thread(target=drain_tunnel_stderr, args=(p, self._auto_created), daemon=True).start()
        s['tunnel'] = {'pid': p.pid, 'start': proc_start(p.pid), 'port': port}
        save_session(s)

    def _auto_created(self):
        log('ALERT: colab ssh --proxy-mode created a new session %s because it did not exist; stopping it' % NAME)
        threading.Thread(target=run_colab, args=(['stop', '-s', NAME], 120), daemon=True).start()
        self.request_stop('tunnel created a session')

    def _kill_tunnel(self):
        p, self.tunnel = self.tunnel, None
        if p and p.poll() is None:
            kill_tree(p.pid)
            try:
                p.wait(10)
            except subprocess.TimeoutExpired:
                kill_tree(p.pid, hard=True)

    def _tunnel_up(self, s):
        self._spawn_tunnel(s)
        t1 = time.time()
        while time.time() - t1 < 60:
            if tunnel_health(self.port):
                return True
            if self.tunnel is None or self.tunnel.poll() is not None:
                break
            self._check_stop()
            time.sleep(1)
        self._kill_tunnel()
        return False

    def _repair(self):
        try:
            log('tunnel exited, checking the session')
            s = self.sess or load_session() or {'name': NAME}
            reason = 'session gone'
            if session_alive():
                reason = 'tunnel failed 3 times'
                for attempt in range(3):
                    if self.state != 'ready':
                        return
                    if self._tunnel_up(s):
                        with self.cond:
                            self.tunnel_ok = True
                            self.cond.notify_all()
                        log('tunnel restored')
                        return
            log('gpu vm unreachable (%s)' % reason)
            self.request_stop(reason)
        except Exception as e:
            log('tunnel repair failed: %r' % e)
            self.request_stop('tunnel repair failed')
        finally:
            self.repairing = False

    def tunnel_failed(self):
        """Called after an upstream connect error; returns True once a dead tunnel has been replaced."""
        p = self.tunnel
        if p is None or p.poll() is None:
            return False
        self._start_repair()
        t0 = time.time()
        with self.cond:
            while self.state == 'ready' and not self.tunnel_ok and time.time() - t0 < 90:
                self.cond.wait(1)
            return self.ready()

    def _start_repair(self):
        with self.cond:
            if self.state != 'ready' or self.repairing:
                return
            self.repairing, self.tunnel_ok = True, False
        threading.Thread(target=self._repair, daemon=True).start()

    def monitor(self):
        while True:
            time.sleep(0.5)
            now = time.time()
            with self.cond:
                st, s, p, retained = self.state, self.sess, self.tunnel, self.retained
            if (retained or st in ('starting', 'ready')) and s and now > s.get('t0', now) + config.MAX_HOURS * 3600:
                self.request_stop('hard stop after %.2f h' % config.MAX_HOURS)
            elif st == 'ready':
                self.request_stop('idle %.1f min' % config.IDLE_MIN, only_idle=True)
                if p is not None and p.poll() is not None:
                    self._start_repair()
            elif st == 'off' and not retained and os.path.exists(SESSION) and now - self.last_retry > 60:
                self.last_retry = now
                self.request_stop('retrying the stop')

    def shutdown(self):
        with self.cond:
            self.closing = True
            retained = self.retained
            busy = self.state != 'off' or os.path.exists(SESSION)
        if retained:
            log('proxy exiting: leaving the kept G4 for the next up to resume', echo=False)
            return
        if busy:
            log('proxy exiting: stopping the VM first (Ctrl+C again leaves it to the watchdog)')
            self.request_stop('proxy exit')
            self.wait_off()

    def status(self):
        with self.cond:
            s = self.sess or {}
            state = 'ready (tunnel reconnecting)' if self.state == 'ready' and not self.tunnel_ok else self.state
            ran = time.time() - s['t0'] if s.get('t0') and self.state != 'off' else None
            return {'state': state, 'stage': self.activity() if self.state == 'starting' else '', 'session': NAME, 'active': self.active,
                    'served': self.served, 'ran': ran, 'cu': ran / 3600 * G4_CU_PER_HOUR if ran is not None else None,
                    'last_stop': self.last_stop, 'idle_s': round(time.time() - self.last_activity), 'idle_stop_min': config.IDLE_MIN, 'max_hours': config.MAX_HOURS,
                    'started': s.get('started'), 'stages': s.get('stages'), 'last_error': self.fail_msg or None, 'pid': os.getpid()}
